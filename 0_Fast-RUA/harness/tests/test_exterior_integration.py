"""Managed object tools with synthetic feedback, real X5 geometry and IK."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.kernel.host import CallFailed
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pinch import plan_pinch
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.vision.cloud import GraspScene, ObjectCloud
from rua_harness.vision.pinch_proposals import PinchEvidence
from rua_harness.xpl.manipulation import Manipulation


class ExteriorIntegration(TestCase):
    def setUp(self):
        rig = ROBODOJO
        self.z = rig.table_z
        self.events, self.moves = [], []
        self.hand = np.eye(4)
        self.drift = 0.
        self.mask = SimpleNamespace(cam="right_wrist", seq=4, robot_share=0.)
        self.item = Thing(8, "part", True, (.163, .006, self.z + .010), self.z + .020,
                          (.068, .043, .020), grip_yaw=-74., err_mm=2., on_z=self.z,
                          seq=4, step=6, views=["head", "right_wrist"], masks={"right_wrist": self.mask})
        arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in rig.arms}
        driver = SimpleNamespace(chains={a: arm_chain(a, rig) for a in arms}, now=SimpleNamespace(arms=arms),
                                 grasp_pose=lambda arm: self.hand, squeezing=lambda arm: False, holding=lambda arm: True)
        snap = SimpleNamespace(seq=4, step=6, instruction="Lift the object by at least 6 cm. Finish holding it.")
        self.host = SimpleNamespace(rig=rig, driver=driver, snap=snap, log=self.events.append, dispatch=self.dispatch)
        self.robot = Manipulation(self.host)
        self.enterContext(patch.dict("os.environ", RUA_GRASPGENX_ROOT="fixture", RUA_DA3_ROOT=""))
        self.enterContext(patch("rua_harness.xpl.grasp_planner.observe",
                                return_value=(SimpleNamespace(name=self.mask.cam), None, {})))
        self.scene = self.enterContext(patch("rua_harness.xpl.grasp_planner.wrist_scene"))
        self.scene.side_effect = ValueError("synthetic offline case")

    def dispatch(self, name, args, kwargs):
        if name == "measure":
            return self.item
        self.moves.append(name)
        if name == "goto":
            self.hand[:3, :3] = rotation_of(kwargs["pitch"], kwargs["yaw"], kwargs["roll"])
            self.hand[:3, 3] = args[1]
            if len(self.moves) == 2:
                self.hand[2, 3] -= self.drift
            return SimpleNamespace(at=tuple(self.hand[:3, 3]), dropped=False, blocked=False)
        if name == "gripper":
            return SimpleNamespace(width_m=.043, holding=True)

    def pick(self, requested):
        prior = replace(self.item, masks={}, size=(.068, .043, .05), top=self.z + .05)
        return self.robot.dispatch("pick_object", ("right", prior), {"lift_height_m": requested})

    def test_model_can_win_and_only_fresh_wrist_supplies_the_cloud(self):
        self.scene.side_effect = None
        item = self.item
        points = np.tile([*item.center[:2], item.top], (121, 1))
        points[:, 0] += np.linspace(-.012, .012, len(points))
        bg = np.array([[.18, .17, self.z]])
        self.scene.return_value = GraspScene(ObjectCloud(points, None, 1., 512, 512, .001, .003), bg)
        grasp = np.eye(4)
        grasp[:3, :3] = rotation_of(90., 16., 0.)
        grasp[:3, 3] = (*item.center[:2], item.top + self.host.rig.grasp_reach)
        pre = grasp.copy()
        pre[2, 3] += .06
        pool = dict(grasp_world=grasp[None], pregrasp_world=pre[None], risk=np.array([0.]),
                    confidence=np.array([.98]), occupied_voxels=np.array([0]))
        with patch("rua_harness.vision.pinch_proposals.generate", return_value=pool) as worker:
            result = self.pick(.04)
        self.scene.assert_called_once_with(self.host, self.mask)
        worker.assert_called_once_with(points, bg, timeout=40)
        event = next(e for e in self.events if e["kind"] == "pinch_candidates")
        self.assertEqual(event["selected"], "graspgenx")
        self.assertGreaterEqual(result["pad_overlap_m"], .0075)
        self.assertAlmostEqual(result["gripper_lift_m"], .07)
        self.assertEqual(self.moves.count("gripper"), 1)
        self.assertIn("right", self.robot.carries)

    def test_achieved_pose_rechecked_before_closing_on_thin_object(self):
        self.drift = .003
        with self.assertRaisesRegex(CallFailed, "Unsafe exterior contact"):
            self.pick(.06)
        self.assertNotIn("gripper", self.moves)
        self.assertFalse(self.robot.carries)

    def test_background_refusal_asks_for_visual_review_and_advances_view(self):
        evidence = PinchEvidence()
        with (patch.object(evidence, "clear", return_value=False),
              patch("rua_harness.xpl.grasp_planner.pinch_proposals", return_value=evidence)):
            with self.assertRaisesRegex(CallFailed, "Review the wrist and head views"):
                self.pick(.06)
        self.assertEqual(self.robot.state.view_index("right"), 1)
        self.assertNotIn("gripper", self.moves)
        self.assertFalse(self.robot.carries)

    def test_revise_unreachable_lift_without_losing_the_arm(self):
        for _ in range(2):
            with self.assertRaisesRegex(CallFailed, "reachable"):
                self.pick(.8)
        with self.assertRaisesRegex(CallFailed, "Repeated"):
            self.pick(.8001)
        self.assertFalse(self.moves)
        self.assertEqual(self.pick(.06)["status"], "lifted_unverified")

    def test_stale_mask_before_network(self):
        provider = Mock()
        self.mask.seq -= 1
        with self.assertRaisesRegex(ValueError, "Remeasure"):
            plan_pinch(self.host, "right", self.item, None, evidence_provider=provider)
        provider.assert_not_called()

    def test_real_ik_can_choose_inclined_and_side_approaches(self):
        for height, family in ((.026, "inclined"), (.14, "side")):
            with self.subTest(family=family):
                part = replace(self.item, size=(.068, .043, height), top=self.z + height,
                               center_xyz=(*self.item.center[:2], self.z + height / 2))
                path = plan_pinch(self.host, "right", part, None, min_lift_m=.1)
                self.assertEqual(self.events[-1]["selected"], family)
                self.assertGreater(path.lift[2] - path.grasp[2], .1)
