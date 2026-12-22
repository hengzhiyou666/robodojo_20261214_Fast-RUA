"""Layered RGB source measurements and real X5 planning, without moving a robot."""
from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.motion.chain import arm_chain
from rua_harness.motion.grasp_geometry import TABLE_MARGIN_M, table_clearance
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Mask, Thing
from rua_harness.xpl.grasp_planner import GraspPlanner
from rua_harness.xpl.rim_vision import initial, wrist_scene
from rua_harness.xpl.source_support import contact_frame, verify_support


def part(key, floor, size, on="table"):
    masks = {}
    for cam in ("head", "left_wrist"):
        pixels = np.zeros((16, 16), bool)
        pixels[3 * key:3 * key + 3] = True
        masks[cam] = Mask(key, cam, "part", .95, pixels, (0, 3 * key, 15, 3 * key + 2),
                          (7.5, 3 * key + 1), 48, seq=2)
    return Thing(key, "part", True, (-.23, -.13, floor + size[2] / 2), floor + size[2], size,
                 on=on, on_z=floor, grip_yaw=15., seq=2, step=5, err_mm=1., views=list(masks), masks=masks)


class TestSourceSupport(TestCase):
    def setUp(self):
        rig = ROBODOJO
        self.z = rig.table_z
        self.base = part(1, self.z, (.06, .055, .04))
        self.item = part(2, self.base.top, (.05, .04, .05), "Thing#1")
        self.goal = (-.04, -.13, self.z)
        self.records = {1: self.base, 2: self.item}
        arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in rig.arms}
        driver = SimpleNamespace(chains={a: arm_chain(a, rig) for a in arms}, now=SimpleNamespace(arms=arms))
        self.host = SimpleNamespace(rig=rig, driver=driver, snap=SimpleNamespace(seq=2, step=5),
                                    _things=lambda: self.records.values(), log=Mock(),
                                    dispatch=Mock(side_effect=self.dispatch))
        self.planner = GraspPlanner(self.host)
        self.enterContext(patch.dict("os.environ", RUA_DA3_ROOT="", RUA_GRASPGENX_ROOT=""))
        self.enterContext(patch("rua_harness.xpl.grasp_planner.observe",
                                return_value=(SimpleNamespace(name="left_wrist"), None, {})))

    def dispatch(self, name, args, options):
        self.assertEqual(name, "measure")
        self.assertEqual(options["cams"], ["head", "left_wrist"])
        return self.records[args[0].id]

    def prepare(self, **options):
        item, shape = self.planner.locate(self.records[2])
        return self.planner.prepare("left", item, shape, self.goal, mode="auto", view_index=0, **options)

    def test_raised_pinch_can_descend_to_table_with_correct_release_offset(self):
        result = self.prepare()
        self.assertEqual(result.mode, "pinch")
        self.assertEqual(result.measurement.on, "Thing#1")
        self.assertEqual(result.geometry.support_z, self.base.top)
        self.assertIs(self.host.rig, ROBODOJO)
        self.assertEqual([call.args[1][0].id for call in self.host.dispatch.call_args_list], [2, 1])
        rig, local = contact_frame(self.host.rig, result.measurement, result.geometry.support_z)
        self.assertAlmostEqual(rig.table_z, self.base.top)
        self.assertAlmostEqual(local.top - rig.table_z, self.item.size[2])
        p = result.path
        self.assertGreater(table_clearance(rig, [p.grasp], [rotation_of(*p.angles)])[0], TABLE_MARGIN_M)
        self.assertAlmostEqual(p.place[2] - p.grasp[2], self.z - self.base.top + .0065)

    def test_rim_path_and_placement_filter_use_local_plane(self):
        vessel = part(2, self.base.top, (.14, .14, .07), "Thing#1")
        self.records[2] = replace(vessel, round=True, grip_yaw=None)
        approve = Mock(side_effect=[False, True])
        fitted = initial(self.host, vessel)
        with patch("rua_harness.xpl.grasp_planner.refine", return_value=(fitted, vessel.masks["left_wrist"])):
            result = self.prepare(accept_path=approve)
        self.assertEqual(approve.call_count, 2)
        self.assertEqual(approve.call_args.args, (result.path, None, result.geometry, result.support))
        self.assertEqual(result.mode, "rim")
        self.assertAlmostEqual(result.path.place[2] - result.path.grasp[2], self.z - self.base.top + .0065)

    def test_every_layer_is_remeasured_and_a_lower_goal_must_be_clear(self):
        layer = part(3, self.item.top, (.035, .03, .025), "Thing#2")
        _, support = verify_support(self.host, layer, "left", self.goal)
        self.assertEqual([obj.id for obj in support.layers], [2, 1])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            verify_support(self.host, layer, "left", (-.184, -.13, self.z))
        self.records[1] = replace(self.base, warning="partial")
        with self.assertRaises(ValueError):
            verify_support(self.host, layer, "left", self.goal)

    def test_no_lift_on_a_guess_held_stale_merged_or_inconsistent_measurement(self):
        for source in [replace(self.item, on="held by right"), replace(self.item, on="something at z 0.805"),
                       replace(self.item, on="Thing#2"), replace(self.item, on="Thing#9"),
                       replace(self.item, on_z=None), replace(self.item, on_z=self.z + .02),
                       replace(self.item, warning="hidden"), replace(self.item, masks={})]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                verify_support(self.host, source, "left", None)
        for changes in [dict(seq=1), dict(step=4), dict(err_mm=10.), dict(masks=self.item.masks),
                        dict(views=["head"]), dict(center_xyz=(-.18, -.13, self.z + .02)),
                        dict(on="Thing#2"), dict(on_z=self.z + .01)]:
            self.records[1] = replace(self.base, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.prepare()

    def test_low_hand_must_stay_clear_of_the_source_stack_after_lifting(self):
        _, support = verify_support(self.host, self.item, "left", self.goal)
        chain = SimpleNamespace(rig=self.host.rig, grasp_pose=lambda pose: pose)
        hand = np.eye(4)
        hand[:3, :3] = rotation_of(90., 0., 0.)
        hand[:3, 3] = (*self.base.center[:2], self.z + .03)
        self.assertFalse(support.clear(chain, [hand]))
        hand[0, 3] = self.goal[0]
        self.assertTrue(support.clear(chain, [hand]))
        self.goal = (*self.goal[:2], self.z - .01)
        with self.assertRaisesRegex(ValueError, "table"):
            self.prepare()

    def test_required_cloud_shared_between_scoring_and_joint_path_checks(self):
        accept = Mock(side_effect=[False, True])
        scene, cloud = object(), object()
        def score(*args, scene_provider, **kwargs):
            self.assertIs(scene_provider(), scene)
            return None
        with (patch.dict("os.environ", RUA_DA3_ROOT="fixture"),
              patch("rua_harness.xpl.grasp_planner.wrist_scene", return_value=scene) as read,
              patch("rua_harness.xpl.grasp_planner.pinch_proposals", side_effect=score),
              patch("rua_harness.vision.placement_cloud.placement_cloud", return_value=cloud) as capture):
            result = self.prepare(capture_cloud=True, accept_path=accept)
        self.assertIs(result.cloud, cloud)
        self.assertEqual(accept.call_count, 2)
        self.assertEqual(accept.call_args.args, (result.path, cloud, result.geometry, result.support))
        read.assert_called_once_with(self.host, self.item.masks["left_wrist"])
        capture.assert_called_once_with(self.host, result.measurement, cam="left_wrist", scene=scene)

    def test_optional_cloud_never_starts_inference_and_required_failure_blocks_planning(self):
        with (patch("rua_harness.xpl.grasp_planner.wrist_scene", side_effect=ValueError("no depth")) as read,
              patch("rua_harness.xpl.grasp_planner.plan_pinch") as plan):
            self.assertIsNone(self.prepare(capture_cloud="optional").cloud)
            read.assert_not_called()
            plan.reset_mock()
            with self.assertRaisesRegex(ValueError, "no depth"):
                self.prepare(capture_cloud=True)
            plan.assert_not_called()
        with self.assertRaisesRegex(ValueError, "wrist"):
            wrist_scene(self.host, self.item.masks["head"])

    def test_optional_cloud_reuses_existing_depth_even_when_capture_fails(self):
        scene = object()

        def score(*args, scene_provider, **kwargs):
            self.assertIs(scene_provider(), scene)
            return None

        with (patch.dict("os.environ", RUA_DA3_ROOT="fixture"),
              patch("rua_harness.xpl.grasp_planner.wrist_scene", return_value=scene) as read,
              patch("rua_harness.xpl.grasp_planner.pinch_proposals", side_effect=score),
              patch("rua_harness.vision.placement_cloud.placement_cloud") as capture):
            result = self.prepare(capture_cloud="optional")
            self.assertIs(result.cloud, capture.return_value)
            capture.side_effect = ValueError("missing")
            self.assertIsNone(self.prepare(capture_cloud="optional").cloud)
            self.assertEqual(read.call_count, 2)
            self.assertEqual(capture.call_count, 2)
