"""CPU-only synthetic RGB cloud and X5 transform contracts for exterior grasps."""
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from rua_harness.motion.pose import rotation_of
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Thing
from rua_harness.vision.cloud import GraspScene, ObjectCloud
from rua_harness.vision.pinch_proposals import BACKGROUND_COLLISION_ENV, pinch_proposals


def pose(pad, pitch=90., *, confidence=.8, risk=0., occupied=0):
    flange = np.eye(4)
    flange[:3, :3] = rotation_of(pitch, 0, 0)
    flange[:3, 3] = np.asarray(pad) - ROBODOJO.grasp_reach * flange[:3, 0]
    pre = flange.copy()
    pre[:3, 3] -= .06 * flange[:3, 0]
    return dict(grasp_world=flange, pregrasp_world=pre, confidence=confidence,
                risk=risk, occupied_voxels=occupied, source_id=0)


def batch(*rows):
    return {key: np.array([p[key] for p in rows]) for key in rows[0]}


class ExteriorProposalTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict("os.environ", {BACKGROUND_COLLISION_ENV: "1"}))
        self.rig = ROBODOJO.on_table(.71)
        self.item = Thing(5, "part", True, (.20, .12, .74), .77, (.088, .04, .06),
                          grip_yaw=0., views=["head", "left_wrist"], err_mm=2., seq=18)
        self.pad = np.array([.20, .12, .745])
        ij = np.indices((11, 13)).reshape(2, -1).T
        xyz = np.column_stack((ij * [.003, .006] + [.185, .084], np.full(len(ij), .77)))
        self.scene = GraspScene(ObjectCloud(xyz, ij, .9, 1000, 900, .001, .003),
                                np.array([[.2, .09, .710], [.22, .1, .709]]))
        self.events = []
        mock = patch("rua_harness.vision.pinch_proposals.generate")
        self.worker = mock.start()
        self.addCleanup(mock.stop)
        self.worker.return_value = batch(pose(self.pad))

    def run_worker(self, *, provider=None, item=None):
        result = pinch_proposals(self.rig, item or self.item, scene_provider=provider or (lambda: self.scene),
                                 log=self.events.append)
        json.dumps(self.events[-1], allow_nan=False)
        return result

    def test_full_cloud_and_real_link6_pose_including_oblique_pregrasp(self):
        self.worker.return_value = batch(pose(self.pad, 48.))
        result = self.run_worker()
        self.assertTrue(result.observed)
        self.worker.assert_called_once()
        self.assertIs(self.worker.call_args.args[0], self.scene.target.xyz_m)
        self.assertIs(self.worker.call_args.args[1], self.scene.background)
        self.assertEqual(self.events[-1]["status"], "proposed")
        proposal, = result.proposals
        np.testing.assert_allclose(proposal.pad, self.pad)
        np.testing.assert_allclose(proposal.rotation, rotation_of(48., 0, 0))
        np.testing.assert_allclose(proposal.pre, self.pad - .06 * proposal.rotation[:, 0])
        self.assertAlmostEqual(proposal.score, .8)

    def test_thin_part_gets_candidates_with_visible_support_and_safe_tip_height(self):
        item = replace(self.item, size=(.088, .04, .020), top=.730, center_xyz=(.20, .12, .720))
        xyz = self.scene.target.xyz_m.copy()
        xyz[:, 2] = item.top
        self.scene = replace(self.scene, target=replace(self.scene.target, xyz_m=xyz))
        self.worker.return_value = batch(pose(item.center, confidence=.99), pose((.20, .12, .730)))
        proposal, = self.run_worker(item=item).proposals
        self.assertAlmostEqual(proposal.pad[2], item.top)
        self.assertEqual(self.events[-1]["table_rejected"], 1)

    def test_reject_pregrasp_below_table_and_excluded_or_unrelated_poses(self):
        self.worker.return_value = batch(pose(self.pad, confidence=.99, occupied=1),
                                        pose([.2, .12, .758], -5., confidence=.99),
                                        pose([.2, .12, .717], confidence=1.),
                                        pose(self.pad + [.22, 0., 0.]),
                                        pose(self.pad, risk=.90, confidence=.90))
        result = self.run_worker()
        self.assertEqual(result.proposals, [])
        self.assertTrue(result.observed)
        event = self.events[-1]
        self.assertEqual(event["status"], "no_match")
        self.assertEqual(event["table_rejected"], 2)
        self.assertEqual(event["off_target"], 1)
        self.assertEqual(event["background_rejected"], 1)
        self.assertEqual(event["unscored"], 1)

    def test_score_can_never_increase_from_an_invalid_risk(self):
        self.worker.return_value = batch(pose(self.pad, risk=-.1), pose(self.pad, confidence=.6),
                                        pose(self.pad, confidence=.95, risk=.4),
                                        pose(self.pad, risk=.2, confidence=.93))
        np.testing.assert_allclose([p.score for p in self.run_worker().proposals], [.73, .6, .55])

    def test_disjoint_obstacles_along_approach_and_finger_closure(self):
        r = rotation_of(90., 0, 0)
        pre = self.pad - .06 * r[:, 0]
        for offset in [[-.03, .046, 0], [0, -.024, 0], [-.145, 0., 0.]]:
            with self.subTest(offset=offset):
                self.scene = replace(self.scene, background=np.array([self.pad + r @ offset]))
                evidence = self.run_worker()
                self.assertFalse(evidence.clear(pre, self.pad, r))
                self.assertTrue(evidence.clear(pre + [0., .3, 0.], self.pad + [0., .3, 0.], r))
                self.assertEqual(evidence.proposals, [])
                self.assertEqual(self.events[-1]["sweep_rejected"], 1)

    def test_background_can_rank_without_rejecting_either_candidate_source(self):
        r = rotation_of(90., 0, 0)
        self.scene = replace(self.scene, background=np.array([self.pad + .046 * r[:, 1]]))
        self.worker.return_value = batch(pose(self.pad, confidence=.6, risk=.9, occupied=7),
                                        pose(self.pad, confidence=.55, risk=.1),
                                        pose([.2, .12, .717], confidence=1.))
        with patch.dict("os.environ", {BACKGROUND_COLLISION_ENV: "0"}):
            evidence = self.run_worker()
        self.assertTrue(evidence.clear(self.pad - .06 * r[:, 0], self.pad, r))
        np.testing.assert_allclose([p.score for p in evidence.proposals], [.495, .06])
        self.assertIs(self.worker.call_args.args[1], self.scene.background)
        log = self.events[-1]
        self.assertIs(log["background_collision_enabled"], False)
        self.assertEqual(log["background_occupied"], 1)
        self.assertEqual(log["background_rejected"], 0)
        self.assertEqual(log["sweep_rejected"], 0)
        self.assertEqual(log["table_rejected"], 1)

    def test_background_hard_check_is_off_by_default_and_can_be_restored(self):
        with patch.dict("os.environ", clear=True):
            self.assertFalse(self.run_worker().observed)
        self.assertTrue(self.run_worker().observed)

    def test_duplicate_background_and_holdout_noise_preserve_open_finger_gap(self):
        r = rotation_of(90., 0, 0)
        # A point in the open jaw gap during approach, outside the final
        # closure volume and clear of both arms through the whole sweep.
        points = np.repeat((self.pad + r @ [-.04, 0., .025])[None], 100, axis=0)
        self.scene = replace(self.scene, background=np.vstack((points, [.246, .12, .712])))
        evidence = self.run_worker()
        self.assertEqual(len(evidence.proposals), 1)
        self.assertEqual(self.events[-1]["obstacle_points"], 100)
        self.assertEqual(len(self.worker.call_args.args[1]), 101)

    def test_failed_network_keeps_valid_scene_for_analytic_precheck(self):
        self.worker.side_effect = RuntimeError("offline worker missing")
        r = rotation_of(90., 0, 0)
        self.scene = replace(self.scene, background=np.array([self.pad + .046 * r[:, 1]]))
        evidence = self.run_worker()
        self.assertTrue(evidence.observed)
        self.assertFalse(evidence.clear(self.pad - .06 * r[:, 0], self.pad, r))
        self.assertFalse(evidence.proposals)
        self.assertIn("offline worker", self.events[-1]["error"])

    def test_bad_scale_unrelated_cloud_and_stale_measurement_skip_generator(self):
        t = self.scene.target
        for target in [replace(t, plane_median_abs_m=.03), replace(t, scale=0.),
                       replace(t, plane_p90_abs_m=np.nan), replace(t, check_pixels=0),
                       replace(t, xyz_m=t.xyz_m[:99]), replace(t, xyz_m=t.xyz_m + [.1, 0., 0.]),
                       replace(t, xyz_m=t.xyz_m - [0., 0., .06]), replace(t, xyz_m=t.xyz_m * np.nan)]:
            with self.subTest(target=target.xyz_m.shape):
                self.scene = replace(self.scene, target=target)
                evidence = self.run_worker()
                self.assertFalse(evidence.observed)
                self.assertTrue(evidence.clear(self.pad, self.pad, np.eye(3)))
                self.assertFalse(evidence.proposals)
                self.assertEqual(self.events[-1]["status"], "unavailable")
        self.scene = replace(self.scene, target=t)
        for seq, share in [(17, 0.), (18, .4)]:
            mask = SimpleNamespace(cam="left_wrist", seq=seq, robot_share=share)
            evidence = self.run_worker(item=replace(self.item, masks={"left_wrist": mask}))
            self.assertFalse(evidence.observed)
        for bad in [dict(warning="occluded"), dict(err_mm=np.inf), dict(grip_yaw=None)]:
            self.assertFalse(self.run_worker(item=replace(self.item, **bad)).observed)
        self.scene = replace(self.scene, background=np.empty((0, 3)))
        self.assertFalse(self.run_worker().observed)
        self.worker.assert_not_called()

    def test_worker_returning_no_proposals_is_not_an_inference_failure(self):
        self.worker.return_value = {key: values[:0] for key, values in batch(pose(self.pad)).items()}
        self.assertFalse(self.run_worker().proposals)
        self.assertEqual(self.events[-1]["status"], "no_match")
