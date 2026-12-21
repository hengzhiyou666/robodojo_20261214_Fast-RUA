"""CPU tests for optional shape-based X5 pose agreement."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from rua_harness.motion.rig import ROBODOJO
from rua_harness.vision.rim_score import _shell, rim_scores


def _pool(pad, *, yaw=0., occupied=0):
    """One downward grasp with the given world pad centre and closing axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    flange = np.eye(4)
    flange[:3, :3] = [[0., c, s], [0., s, -c], [-1., 0., 0.]]
    flange[:3, 3] = np.array(pad) - ROBODOJO.grasp_reach * flange[:3, 0]
    return dict(grasp_world=flange[None], confidence=np.array([.88]),
                occupied_voxels=np.array([occupied]))


class RimScoreTests(unittest.TestCase):
    def setUp(self):
        self.center, self.radius, self.top, self.height = (.11, -.12), .075, .857, .092
        self.goals = [[.178, -.12, .835], [.11, -.05, .835], [.11, -.12, .835]]
        self.events = []
        worker = patch("rua_harness.vision.rim_score.generate")
        self.worker = worker.start()
        self.addCleanup(worker.stop)
        self.worker.return_value = _pool(self.goals[0])

    def score(self):
        result = rim_scores(self.center, self.radius, self.top, self.height, self.goals, log=self.events.append)
        json.dumps(self.events[-1], allow_nan=False)
        return result

    def test_scene_cloud_sent_unchanged_and_plane_overrules_empty_voxels(self):
        from types import SimpleNamespace
        target = SimpleNamespace(xyz_m=np.ones((100, 3)), plane_median_abs_m=.001, plane_p90_abs_m=.002)
        scene = SimpleNamespace(target=target, background=np.array([[.12, -.15, .765]]))
        self.worker.return_value = _pool([.178, -.12, .777])
        goals = [[.178, -.12, .79]]
        scores = rim_scores(self.center, self.radius, self.top, self.height, goals,
                            scene_provider=lambda: scene, log=self.events.append)
        self.assertIs(self.worker.call_args.args[0], target.xyz_m)
        self.assertIs(self.worker.call_args.args[1], scene.background)
        self.assertEqual(scores, [0.])
        self.assertEqual(self.events[-1]["table_only_rejected"], 1)
        self.assertEqual(self.events[-1]["background_points"], 1)

    def test_scene_failure_never_substitutes_an_empty_scene(self):
        def unavailable():
            raise RuntimeError("No support")
        scores = rim_scores(self.center, self.radius, self.top, self.height, self.goals,
                            scene_provider=unavailable, log=self.events.append)
        self.assertEqual(scores, [0.] * len(self.goals))
        self.assertEqual(self.events[-1]["status"], "unavailable")
        self.worker.assert_not_called()

    def test_deep_pad_beats_high_confidence_shallow_pad(self):
        shallow = _pool([.178, -.12, self.top - .006])
        shallow["confidence"][0] = .99
        deep = _pool(self.goals[0])
        self.worker.return_value = {k: np.concatenate([shallow[k], deep[k]]) for k in shallow}
        self.score()
        self.assertEqual(self.events[-1]["proposal_rank"], 2)
        self.assertEqual(self.events[-1]["depth_score"], 1.)

    def test_measured_dimensions_drive_the_shell(self):
        for radius, height in [(.06, .04), (.12, .15)]:
            points = _shell(np.array(self.center), radius, self.top, height)
            np.testing.assert_allclose(points[:, :2].mean(axis=0), self.center)
            self.assertAlmostEqual(np.linalg.norm(points[:, :2] - self.center, axis=1).max(), radius)
            self.assertAlmostEqual(points[:, 2].min(), self.top - height)
            self.assertAlmostEqual(points[:, 2].max(), self.top)

    def test_all_goals_use_one_request_without_obstacles(self):
        np.testing.assert_allclose(self.score(), [.88, 0., 0.])
        self.worker.assert_called_once()
        self.assertEqual(self.worker.call_args.args[1].shape, (0, 3))
        self.assertEqual(self.worker.call_args.kwargs["timeout"], 40)
        self.assertEqual(self.events[0]["input"], "estimated_thin_wall_from_rgb_hull")
        self.assertEqual(self.events[0]["background"], "unobserved")
        self.assertEqual(self.events[0]["generated"], 1)
        self.assertEqual(self.events[0]["best_candidate"], 0)
        np.testing.assert_allclose(self.events[0]["proposal_pad_xyz"], self.goals[0])

    def test_reverse_jaws_equivalent_and_rotated_grasp_matches_new_goal(self):
        self.worker.return_value = _pool(self.goals[0], yaw=np.pi)
        np.testing.assert_allclose(self.score(), [.88, 0., 0.])
        self.worker.return_value = _pool(self.goals[1], yaw=np.pi / 2)
        np.testing.assert_allclose(self.score(), [0., .88, 0.])

    def test_reject_tangential_central_obstructed_and_distant_proposals(self):
        for pool in [_pool(self.goals[0], yaw=np.pi / 2), _pool(self.goals[2]),
                     _pool(self.goals[0], occupied=2), _pool([.178, -.12, .74])]:
            self.worker.return_value = pool
            self.assertEqual(self.score(), [0.] * len(self.goals))
            self.assertEqual(self.events[-1]["status"], "no_match")

    def test_no_proposals_is_no_evidence(self):
        self.worker.return_value = {k: v[:0] for k, v in _pool(self.goals[0]).items()}
        self.assertEqual(self.score(), [0.] * len(self.goals))
        self.assertEqual(self.events[0]["status"], "no_match")

    def test_missing_worker_and_malformed_results_never_veto_a_goal(self):
        self.worker.side_effect = [RuntimeError("no CUDA"), {}]
        for _ in range(2):
            self.assertEqual(self.score(), [0.] * len(self.goals))
            self.assertEqual(self.events[-1]["status"], "unavailable")

    def test_invalid_or_empty_input_skips_inference(self):
        self.goals = []
        self.assertEqual(self.score(), [])
        self.goals = [[0., np.nan, .821]]
        self.assertEqual(self.score(), [0.])
        self.goals = [[0., .12, .821]]
        self.radius = -1.
        self.assertEqual(self.score(), [0.])
        self.worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
