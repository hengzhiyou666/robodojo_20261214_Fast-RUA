"""End-to-end action contracts with analytic observations and ideal gripper feedback.

Use the real managed dispatcher, paired preflight, X5 IK, and confirmation
guards. Replace image acquisition and physics only. No layouts are loaded.
"""
from dataclasses import replace
import json
import os
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rua_harness.geometry import homogeneous
from rua_harness.kernel.host import CallFailed
from rua_harness.motion import ik
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.object_tools import ObjectTools

from test_relation_planning import _BASE, _BOTTOM, _TABLE, _block, _receiver, _thing


def _project_masks(item, cloud):
    """Give both objects distinct silhouettes in shared synthetic camera frames."""
    x, y, z = cloud.xyz_m.T
    for cam, mask in item.masks.items():
        # Orthographic views at 2 mm per pixel, with the wrist tilted about X.
        vertical = y if cam == "head" else .8 * y + .6 * (z - _TABLE)
        u = np.rint((x + .28) * 500).astype(int)
        v = np.rint((.06 - vertical) * 500).astype(int)
        pixels = np.zeros((128, 128), bool)
        pixels[v, u] = True
        rows, cols = np.nonzero(pixels)
        item.masks[cam] = replace(mask, pixels=pixels, area=len(rows),
                                  box=(int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())),
                                  centroid=(float(cols.mean()), float(rows.mean())))


class SpatialTransferTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RUA_GRASPGENX_ROOT="", RUA_DA3_ROOT="", RUA_ANYPLACE_ENABLED="0"))
        self.source = _thing(2, _BOTTOM, (.05, .026, .05), grip_yaw=0.)
        self.cloud = _receiver("slot")
        self.target = _thing(3, _BASE, (.108, .082, self.cloud.top_z - _TABLE), grip_yaw=30.)
        self.source_cloud = _block()
        _project_masks(self.source, self.source_cloud)
        _project_masks(self.target, self.cloud)
        self.moved = self.held = self.block_feed = False
        self.events, self.moves, self.grips = [], [], []
        arms = {a: NS(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in ROBODOJO.arms}
        self.chain = arm_chain("left", ROBODOJO)
        self.arm = arms["left"]
        snap = NS(seq=3, step=4, step_limit=1000, arms=arms)
        driver = NS(now=snap, chains={a: arm_chain(a, ROBODOJO) for a in arms},
                    grasp_pose=lambda arm: self.chain.grasp_pose(self.arm.joints),
                    holding=lambda arm: arm == "left" and self.held, squeezing=lambda arm: False)
        self.host = NS(rig=ROBODOJO, snap=snap, driver=driver, dispatch=self.dispatch,
                       log=self.events.append, _things=lambda: [self.source, self.target])
        self.manager = Manipulation(self.host)
        self.api = ObjectTools(NS(host=self.host, manipulation=self.manager, dispatch=self.manager.dispatch))
        for mod in ("support", "grasp_planner"):
            self.enterContext(patch(f"rua_harness.xpl.{mod}.observe", return_value=(NS(name="left_wrist"), None, {})))
        self.enterContext(patch("rua_harness.xpl.support.view_geometry", return_value={"visible": True}))
        self.enterContext(patch("rua_harness.xpl.grasp_planner.wrist_scene", return_value=object()))
        self.enterContext(patch("rua_harness.vision.placement_cloud.placement_cloud",
                                side_effect=lambda host, obj, **kw: self.cloud if obj.id == 3 else self.source_cloud))

    def dispatch(self, name, args, kw):
        if name == "measure":
            item = args[0]
            if self.moved and self.held and item.id == 3:
                item = replace(item, top=item.top + .012)
            return item
        if name == "gripper":
            self.grips.append(args[1])
            self.held = args[1] == "close"
            return NS(width_m=.026 if self.held else .089, holding=self.held, opening=.3 if self.held else 1.)
        if name == "goto":
            pose = homogeneous(rotation_of(kw["pitch"], kw["yaw"], kw["roll"]), args[1])
            if self.block_feed and self.held and abs(kw["yaw"] - 30) < 1 and args[1][2] < _TABLE + .065:
                raise CallFailed("Blocked", "contact interrupted feed")
            s = ik.refine(self.chain, pose, self.arm.joints, iterations=40)
            self.assertTrue(s.reached and s.clear)
            path, why = ik.line_path(self.chain, self.arm.joints, s.q, pose)
            self.assertIsNotNone(path, why)
            self.arm.joints = path.waypoints[-1].copy()
            actual = self.chain.grasp_pose(self.arm.joints)
            self.moves.append((actual.copy(), self.held))
            return NS(blocked=False, dropped=False, at=actual[:3, 3])
        if name == "wait":
            self.host.snap.step += args[0]
            return args[0]
        self.assertEqual(name, "look")

    def run_tool(self, name="pick_and_place", **extra):
        return json.loads(self.api.call(name, dict(arm="left", source_id=2, destination_id=3,
                                                    relation="slot", **extra)))

    def test_combination_compensates_offset_and_confirms_before_retreat(self):
        outcome = self.run_tool()
        self.assertEqual(outcome["status"], "released_unverified")
        self.assertIsNone(outcome["relation_verified"])
        self.assertEqual(self.grips, ["close", "open"])
        release = self.manager.last_release
        self.assertEqual(release["relation"], "slot")
        np.testing.assert_allclose(release["xy"], self.cloud.opening.center_xy, atol=.002)
        self.assertEqual(release["target"], 3)
        self.assertFalse(self.moves[-1][1])
        self.assertFalse(self.manager.carries)
        self.assertGreaterEqual(sum(e["kind"] == "placement_preflight" for e in self.events), 2)

    def test_separate_lift_and_insert(self):
        self.run_tool("pick_object")
        self.assertTrue(self.held)
        public = self.manager.context_state()
        self.assertNotIn("payload", json.dumps(public))
        result = json.loads(self.api.call("align_and_insert", {"arm": "left", "destination_id": "3"}))
        self.assertEqual(result["relation"], "slot")
        self.assertEqual(result["planner"], "geometry")

    def test_new_height_after_pick_does_not_release(self):
        self.moved = True
        with self.assertRaisesRegex(CallFailed, "Destination"):
            self.run_tool()
        self.assertTrue(self.held)
        self.assertEqual(self.grips, ["close"])

    def test_failed_feed_keeps_load(self):
        self.block_feed = True
        with self.assertRaisesRegex(CallFailed, "interrupted feed"):
            self.run_tool()
        self.assertEqual(self.grips, ["close"])
        self.assertEqual(self.manager.carries["left"].status, "interrupted")
        self.assertIsNone(self.manager.last_release)

    def test_unclear_aperture_never_picks(self):
        self.cloud = _receiver("solid")
        with self.assertRaisesRegex(CallFailed, "opening"):
            self.run_tool()
        self.assertEqual(self.grips, [])
        self.assertEqual(self.moves, [])

    def test_inspect_schema_and_charged_wait(self):
        meta = json.loads(self.api.call("measure_object", dict(object_id=3, features=True)))
        self.assertGreater(meta["features"]["opening"]["max_descent_m"], 0)
        result = json.loads(self.api.call("observe_scene", {"wait_steps": "7"}))
        self.assertEqual(result["step"] - result["before_step"], 7)
        for n in (False, 0, "51", 100):
            with self.assertRaises(CallFailed):
                self.api.call("observe_scene", {"wait_steps": n})
        self.host.snap.step_limit = 12
        with self.assertRaises(CallFailed):
            self.api.call("observe_scene", {"wait_steps": 2})
        self.assertEqual(self.host.snap.step, 11)
