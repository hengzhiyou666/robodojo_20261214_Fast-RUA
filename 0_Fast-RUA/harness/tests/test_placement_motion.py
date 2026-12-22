"""Independent synthetic objects, supplied transforms and the local X5 URDF."""
from itertools import product
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rua_harness.geometry import apply, homogeneous, invert, rot_y, rot_z
from rua_harness.motion import ik, placement
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO


class TestPlacementMotion(unittest.TestCase):
    def setUp(self):
        rig = ROBODOJO
        arms = {a: SimpleNamespace(joints=np.array([0., 1.5, 1.5, -1.5, 0., 0.])) for a in rig.arms}
        self.driver = SimpleNamespace(now=SimpleNamespace(arms=arms),
                                      chains={a: arm_chain(a, rig) for a in rig.arms})
        self.host = SimpleNamespace(rig=rig, driver=self.driver)
        self.center = np.array([-.23, -.13, rig.table_z + .025])
        self.dst = np.array([-.14, -.06, rig.table_z + .055])
        self.source = self.center + np.array(list(product((-.017, .017), (-.025, .025), (-.025, .025))))
        self.grasp = homogeneous(rotation_of(90., 0., 0.), self.center)
        self.pre = self.grasp.copy()
        self.pre[2, 3] += .065
        self.lift = self.grasp.copy()
        self.lift[2, 3] += .09

    def displacement(self, rot=None, destination=None):
        rot = np.eye(3) if rot is None else rot
        dst = self.dst if destination is None else destination
        return homogeneous(rot, dst - rot @ self.center)

    def plan(self, candidates, **kwargs):
        return placement.plan_placement(self.host, "left", self.grasp, candidates, source_xyz=self.source,
                                        pre_world=self.pre, lift_world=self.lift, **kwargs)

    def test_world_displacement_rotates_eccentric_grip_about_object(self):
        grasp = self.grasp.copy()
        grasp[0, 3] += .03
        move = self.displacement(rot_z(math.pi / 2))
        goal = placement.target_tcp(grasp, move)
        np.testing.assert_allclose(goal[:3, 3], self.dst + [0., .03, 0.])
        # All points retain their positions relative to the pad.
        np.testing.assert_allclose(apply(invert(goal), apply(move, self.source)),
                                   apply(invert(grasp), self.source), atol=1e-10)

    def test_real_ik_first_feasible_after_shape_tilt_table_and_ik_rejections(self):
        yaw = self.displacement(rot_z(math.pi / 3))
        bad = [np.diag([-1., 1., 1., 1.]), np.diag([2., 1., 1., 1.]), np.full((4, 4), np.nan),
               self.displacement(rot_y(.4)), self.displacement(destination=[-.16, 0., ROBODOJO.table_z]),
               self.displacement(destination=[1.5, 2., 1.])]
        before = {k: a.joints.copy() for k, a in self.driver.now.arms.items()}
        result = self.plan([*bad, yaw, self.displacement()], upright=True)
        self.assertEqual(result.rejected, {"invalid_transform": 3, "tilt": 1, "seat_table": 1, "ik": 1})
        self.assertEqual(result.plan.index, len(bad))
        np.testing.assert_allclose(result.plan.loaded[-1].pose, yaw @ self.grasp, atol=1e-9)
        self.assertGreaterEqual(result.plan.loaded[0].point[2], self.lift[2, 3] - ik.POS_TOL)
        self.assertAlmostEqual(result.plan.loaded[0].angles[1], 60.)
        self.assertGreater(result.plan.retreat[-1].point[2], self.dst[2])
        for k, q in before.items():
            np.testing.assert_array_equal(self.driver.now.arms[k].joints, q)

    def test_held_replan_does_not_repeat_grasp_or_apply_lift_twice(self):
        arm = self.driver.now.arms["left"]
        chain = self.driver.chains["left"]
        arm.joints = ik.refine(chain, self.lift, arm.joints).q
        rotation = rot_y(-.35)
        move = self.displacement(rotation)
        result = placement.plan_placement(self.host, "left", self.grasp, [move], source_xyz=self.source,
                                           clearance_m=.07, release_offset_m=.006)
        self.assertEqual(result.rejected, {})
        last = result.plan.loaded[-1]
        np.testing.assert_allclose(last.point, self.dst + [0., 0., .006])
        np.testing.assert_allclose(last.pose[:3, :3], rotation @ self.grasp[:3, :3], atol=2e-4)
        self.assertTrue(all(w.point[2] >= self.dst[2] + .006 - 1e-7 for w in result.plan.loaded))
        self.assertEqual(result.plan.retreat[0].angles, last.angles)

    def test_off_center_right_hand_after_world_yaw(self):
        # A mirror of a *displacement* preserves handedness, a single
        # reflected orientation does not. Keep the pad orientation unchanged.
        mirror = np.diag([-1., 1., 1., 1.])
        grasp, pre, lift = [homogeneous(p[:3, :3], p[:3, 3] * [-1., 1., 1.] + [0., .005, 0.])
                            for p in (self.grasp, self.pre, self.lift)]
        move = mirror @ self.displacement(rot_z(.5)) @ mirror
        result = placement.plan_placement(self.host, "right", grasp, [move], source_xyz=apply(mirror, self.source),
                                           pre_world=pre, lift_world=lift, upright=True)
        self.assertEqual(result.rejected, {})
        np.testing.assert_allclose(result.plan.loaded[-1].pose, move @ grasp, atol=2e-4)

    def test_side_feed_and_withdrawal_follow_the_world_axis(self):
        result = self.plan([self.displacement()], approach=[0., 4., 0.])
        self.assertEqual(result.rejected, {})
        plan = result.plan
        np.testing.assert_allclose(plan.loaded[-2].point, self.dst - [0., .05, 0.])
        np.testing.assert_allclose(plan.loaded[-1].point, self.dst)
        self.assertEqual(plan.retreat[0], plan.loaded[-2])
        self.assertGreater(plan.retreat[-1].point[2], plan.retreat[0].point[2])

    def test_grasp_can_reach_goal_but_open_fingers_hit_object_on_retreat(self):
        blocked = self.plan([self.displacement()], approach=[1., 0., 0.])
        self.assertIsNone(blocked.plan)
        self.assertEqual(blocked.rejected, {"retreat_object": 1})

    def test_obstacle_on_transit_rejects_a_valid_endpoint(self):
        # Obstacle below the pad on the transverse leg, outside either endpoint.
        obstacle = [[-.18, -.09, ROBODOJO.table_z + .092]]
        result = self.plan([self.displacement()], obstacles_xyz=obstacle)
        self.assertIsNone(result.plan)
        self.assertEqual(result.rejected, {"load_obstacle": 1})

    def test_receiver_may_touch_payload_but_not_swept_fingers(self):
        floor = self.dst - [0., 0., .025]
        move = self.displacement()
        result = self.plan([move], fixture_xyz=[floor])
        self.assertIsNotNone(result.plan)
        self.assertEqual(self.plan([move], obstacles_xyz=[floor]).rejected, {"load_obstacle": 1})
        # One finger collision among many duplicated safe receiver points.
        fixture = np.vstack((np.tile(floor, (5000, 1)), self.dst))
        blocked = self.plan([move], fixture_xyz=fixture)
        self.assertIsNone(blocked.plan)
        self.assertEqual(blocked.rejected, {"hand_obstacle": 1})

    def test_receiver_cannot_intersect_wrist_links_or_flange(self):
        from rua_harness.vision.robotmask import load_model

        frames = self.driver.chains["left"].frames(self.driver.now.arms["left"].joints)
        for part in load_model().parts:
            if part.link not in ("link4", "link5", "link6"):
                continue
            with self.subTest(part=part.name):
                frame = frames[int(part.link[-1]) - 1]
                fixture = apply(frame, part.center[None, :])
                result = self.plan([self.displacement()], fixture_xyz=fixture)
                reason = "pickup_hand_obstacle" if part.link == "link6" else "pickup_wrist_obstacle"
                self.assertEqual(result.rejected, {reason: 1})

    def test_rise_over_local_support_precedes_turn_and_support_can_veto_retreat(self):
        # Begin on a raised surface with a short preliminary lift.
        dz = .04
        self.center[2] += dz
        self.source[:, 2] += dz
        self.grasp[2, 3] += dz
        self.pre[2, 3] += dz
        self.lift[2, 3] = self.grasp[2, 3] + .035
        support = SimpleNamespace(rig=ROBODOJO.on_table(ROBODOJO.table_z + dz), clear=lambda *_: True)
        candidates = [self.displacement(rot_z(.5))]
        result = self.plan(candidates, support=support)
        self.assertEqual(result.rejected, {})
        rise, turn = result.plan.loaded[:2]
        self.assertGreater(rise.point[2], self.lift[2, 3])
        np.testing.assert_allclose(rise.pose[:3, :3], self.grasp[:3, :3], atol=1e-4)
        self.assertEqual(rise.point, turn.point)
        self.assertAlmostEqual(turn.angles[1], math.degrees(.5), places=2)

        def no_retreat(chain, joints):
            return not np.allclose(chain.grasp_pose(joints[0])[:3, 3], self.dst, atol=ik.POS_TOL)

        support.clear = no_retreat
        result = self.plan(candidates, support=support)
        self.assertIsNone(result.plan)
        self.assertEqual(result.rejected, {"source_support": 1})

    def test_common_grasp_failure_rejects_every_candidate(self):
        self.driver.chains["right"] = self.driver.chains["left"]
        result = self.plan([self.displacement(), self.displacement(rot_z(.3))])
        self.assertIsNone(result.plan)
        self.assertEqual(result.rejected, {"pickup_arm_gap": 2})

    def test_blocked_retreat_path_is_not_a_valid_placement(self):
        line = ik.line_path

        def block_retreat(chain, q, q_goal, pose, speed):
            if np.allclose(chain.grasp_pose(q)[:3, 3], self.dst, atol=ik.POS_TOL) and pose[2, 3] > self.dst[2]:
                return None, "blocked"
            return line(chain, q, q_goal, pose, speed)

        with patch.object(ik, "line_path", side_effect=block_retreat):
            result = self.plan([self.displacement()])
        self.assertIsNone(result.plan)
        self.assertEqual(result.rejected, {"path": 1})

    def test_reject_bad_shared_inputs_before_motion(self):
        valid = dict(source_xyz=self.source, pre_world=self.pre, lift_world=self.lift)
        for change in (dict(source_xyz=[]), dict(source_xyz=[[0., np.nan, 1.]]), dict(approach=[0., 0., 0.]),
                       dict(obstacles_xyz=[[np.inf, 0., 0.]]), dict(fixture_xyz=[[np.nan, 0., 0.]]),
                       dict(release_offset_m=-.1),
                       dict(clearance_m=0.), dict(max_tilt_deg=181), dict(pre_world=None), dict(lift_world=self.grasp)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                placement.plan_placement(self.host, "left", self.grasp, [self.displacement()], **(valid | change))
        with self.assertRaises(ValueError):
            placement.target_tcp(self.grasp, np.zeros((4, 4)))
