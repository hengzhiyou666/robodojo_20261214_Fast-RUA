"""Synthetic observations and in-memory RPCs only. No RoboDojo process or model."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rua_harness.motion.driver import EpisodeOver
from rua_harness.runtime.context_manager.object_memory import common_support_goal
from rua_harness.runtime.finish_requirements import finish_requirements
from rua_harness.runtime.task_constraints import task_constraints
from rua_harness.state import parse_obs
from rua_harness.xpl.adapter import PolicyHost
from rua_harness.xpl.bridge import WAIT
from rua_harness.xpl.policy_input import policy_observation

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from xpolicylab.RuaHarness import deploy


DETAIL = "  Official description.\nSecond line.  "
LABELS = {"task_name": "synthetic", "eval_seed": 12, "layout": 7}
ACTION = {"left_ee_joint_state": [0.5]}


def observation():
    camera = {"color": np.zeros((2, 3, 3), dtype=np.uint8), "intrinsic_matrix": np.eye(3),
              "extrinsic_matrix": np.eye(4), "depth": 1, "approximate_depth": 2, "segmentation": 3}
    return {
        "instruction": "Other instruction",
        "extra_info": {"detailed_instruction": DETAIL, "score": 13},
        "state": {"left_arm_joint_state": [0.1] * 6, "left_ee_joint_state": [0.2],
                  "right_ee_pose": [0, 0, 0, 1, 0, 0, 0], "object_pose": 22, "other_arm_joint_state": 3},
        "vision": {name: dict(camera) for name in ("cam_head", "cam_left_wrist", "cam_right_wrist", "hidden")},
        "additional_info": {"reward": 50, "rua_harness": {
            **LABELS, "step": 99, "step_limit": 100, "pictures_behind": 1, "timing": {"physics_s": 4}}},
        "reward": 45, "action": ACTION, "success": True, "env_idx": 1,
    }


class PolicyInputTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"RUA_HARNESS_MANAGED_CONTEXT": "0", "EVAL_ENV_TYPE": "",
                                      "RUA_HARNESS_LOCAL_INSTRUCTION": "0",
                                      "RUA_HARNESS_TRAJECTORY_PATH": "", "HEADLESS": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_allowlist_and_parse_obs(self):
        raw = observation()
        clean = policy_observation(raw, step=3)
        self.assertEqual(set(clean), {"instruction", "vision", "state", "additional_info"})
        self.assertEqual(clean["instruction"], DETAIL)
        self.assertEqual(clean["additional_info"], {"rua_harness": {"step": 3, "pictures_behind": 1}})
        self.assertEqual(set(clean["state"]), {"left_arm_joint_state", "left_ee_joint_state", "right_ee_pose"})
        self.assertEqual(set(clean["vision"]), {"cam_head", "cam_left_wrist", "cam_right_wrist"})
        for camera in clean["vision"].values():
            self.assertEqual(set(camera), {"color", "intrinsic_matrix", "extrinsic_matrix"})
        snap = parse_obs(clean, 10)
        self.assertEqual((snap.step, snap.step_limit, snap.head_depth), (3, None, None))
        self.assertEqual(snap.instruction, DETAIL)
        self.assertEqual(snap.pictures_behind, 1)
        self.assertEqual(set(snap.images), {"head", "left_wrist", "right_wrist"})
        np.testing.assert_array_equal(snap.head_camera["k"], np.eye(3))
        np.testing.assert_array_equal(snap.head_camera["pose"], np.eye(4))
        self.assertIn("depth", raw["vision"]["cam_head"])
        self.assertEqual(raw["instruction"], "Other instruction")

    def test_episode_instruction_survives_local_round_trip_only(self):
        raw = observation()
        short = "Stack pieces from bottom to top in the order of green, orange, and blue, then reset the robot arm."
        detail = ("## Description\nFollow the bottom-to-top color order. Stack all pieces into one tower. "
                  "Fully open both grippers and return both arms to their initial poses.\n## Scoring\n"
                  "Color order: black, white.")
        raw["instruction"] = short
        raw["extra_info"]["detailed_instruction"] = detail
        wire = deploy.policy_input.wire_observation(raw, pictures_behind=1, local_instruction=True)
        self.assertEqual(wire["extra_info"], {"detailed_instruction": detail})
        self.assertEqual(wire["instruction"], short)
        self.assertEqual(policy_observation(wire, step=0)["instruction"], detail)
        os.environ.update(RUA_HARNESS_LOCAL_INSTRUCTION="1", EVAL_ENV_TYPE="debug")
        local = PolicyHost({"managed_context": True})
        local.update_obs(wire)
        goal = parse_obs(local.last_obs, 1).instruction
        self.assertEqual(goal, short + "\n\n" + detail)
        self.assertEqual(task_constraints(goal).color_order, ("green", "orange", "blue"))
        self.assertTrue(common_support_goal(goal))
        self.assertTrue(finish_requirements(goal).home)
        self.assertTrue(finish_requirements(goal).open_grippers)
        official = PolicyHost({"managed_context": True, "official_detail_only": True})
        official.update_obs(wire)
        self.assertEqual(official.last_obs["instruction"], detail)
        self.assertFalse(deploy.policy_input.local_instruction_enabled(official.cfg))
        self.assertFalse(task_constraints(official.last_obs["instruction"]).color_order)
        local.reset()
        local.update_obs({**wire, "instruction": "Color order: cyan, yellow"})
        self.assertEqual(task_constraints(local.last_obs["instruction"]).color_order, ("cyan", "yellow"))

    def test_local_instruction_is_optional_and_cannot_replace_detail(self):
        for value in (None, " ", ["ignored"], {"secret": "ignored"}, DETAIL.strip()):
            with self.subTest(value=value):
                raw = {**observation(), "instruction": value}
                self.assertEqual(policy_observation(raw, step=0, local_instruction=True)["instruction"], DETAIL)
        with self.assertRaisesRegex(ValueError, "detailed_instruction"):
            policy_observation({"instruction": "No fallback."}, step=0, local_instruction=True)

    def test_missing_detail_rejected_before_start_and_in_debug(self):
        os.environ["RUA_HARNESS_MANAGED_CONTEXT"] = "1"
        for mode in ("", "debug"):
            os.environ["EVAL_ENV_TYPE"] = mode
            host = PolicyHost({"managed_context": False, "poll_s": 0.02})
            for extra in (None, {}, {"detailed_instruction": "  "}, {"detailed_instruction": ["wrong type"]}):
                with self.subTest(mode=mode, extra=extra):
                    host.reset()
                    with self.assertRaisesRegex(ValueError, r"extra_info\.detailed_instruction"):
                        host.update_obs({"instruction": "no fallback", "extra_info": extra})
                    self.assertIsNone(host.thread)
                    self.assertEqual(host.last_obs, {})
                    self.assertEqual(host.get_action(), [])

    def test_debug_hold_still_uses_only_robot_joints(self):
        os.environ["EVAL_ENV_TYPE"] = "debug"
        host = PolicyHost({"managed_context": True})
        host.update_obs(observation())
        self.assertEqual(host.get_action(), [{"left_arm_joint_state": [0.1] * 6, "left_ee_joint_state": [0.2]}])
        host.on_trial_end({"success": True})
        self.assertEqual(host.get_action(), [])
        self.assertEqual(host.bridge.verdict, {"step": 0})

    def test_episode_counts_only_its_actions_and_keeps_terminal_labels_private(self):
        seen = {}

        def play(bridge, info, cfg, result_dir):
            seen.update(info=info, cfg=cfg)
            _, frame = bridge.act(ACTION)
            seen["next"] = frame
            try:
                bridge.act(ACTION)
            except EpisodeOver as exc:
                seen["stop"] = exc.verdict

        host = PolicyHost({**LABELS, "seed": 1, "managed_context": True, "poll_s": 1, "wrap_up_s": 1})
        with patch("rua_harness.runtime.episode.play", play):
            host.reset()
            host.update_obs(observation())
            self.assertEqual(host.get_action(), [ACTION])
            host.update_obs(observation())
            self.assertEqual(host.get_action(), [ACTION])
            host.on_trial_end({**LABELS, "success": True, "progress": 80, "step": 99, "trial_id": "hidden"})
        self.assertFalse(host.thread.is_alive())
        self.assertEqual(seen["info"], {"step": 0, "pictures_behind": 1})
        self.assertEqual(seen["cfg"], {"managed_context": True})
        self.assertEqual(seen["next"]["additional_info"]["rua_harness"]["step"], 1)
        self.assertEqual(seen["stop"], {"step": 2})
        self.assertEqual(host.bridge.verdict, {"step": 2})
        self.assertEqual(host.bridge.wait_verdict(0), {**LABELS, "success": True, "step": 2})
        host.reset()
        self.assertEqual(host.bridge.actions_out, 0)
        self.assertIsNone(host.bridge.verdict)
        self.assertEqual(host.last_obs, {})

    def test_missing_detail_unblocks_pending_action_without_trial_end(self):
        stopped = []

        def play(bridge, info, cfg, result_dir):
            try:
                bridge.act(ACTION)
            except EpisodeOver as exc:
                stopped.append(exc.verdict)

        host = PolicyHost({"managed_context": True, "poll_s": 1})
        with patch("rua_harness.runtime.episode.play", play):
            host.update_obs(observation())
            self.assertEqual(host.get_action(), [ACTION])
            with self.assertRaisesRegex(ValueError, "detailed_instruction"):
                host.update_obs({"instruction": "no fallback"})
            host.thread.join(1)
        self.assertFalse(host.thread.is_alive())
        self.assertEqual(stopped, [{"step": 1}])
        self.assertEqual(host.get_action(), [])

    def test_deploy_filters_before_transport_and_does_not_query_scores(self):
        os.environ.update(RUA_HARNESS_MANAGED_CONTEXT="1", RUA_HARNESS_HEAD_DEPTH="1")
        actions = []
        env = SimpleNamespace(get_obs=observation, is_episode_end=lambda: bool(actions), take_action=actions.append,
                              success=[True], task_name=LABELS["task_name"], eval_seed=LABELS["eval_seed"],
                              env_seeds=[LABELS["layout"]], get_score=Mock(), reward_manager=Mock())
        client = Mock()
        client.call.side_effect = [None, None, WAIT, [ACTION], True]
        with patch.object(deploy, "_FRESH_PICTURES", True), patch.object(
                deploy, "_episode_status", side_effect=AssertionError("accessed evaluator controls")):
            deploy.eval_one_episode(env, client)
        self.assertEqual(actions, [ACTION])
        env.reward_manager.get_score.assert_not_called()
        env.get_score.assert_not_called()
        calls = client.call.call_args_list
        self.assertEqual([c.kwargs["func_name"] for c in calls],
                         ["reset", "update_obs", "get_action", "get_action", "trial_end"])
        wire = calls[1].kwargs["obs"]
        self.assertEqual(set(wire), {"extra_info", "vision", "state", "additional_info"})
        self.assertEqual(wire["extra_info"], {"detailed_instruction": DETAIL})
        self.assertEqual(wire["additional_info"], {"rua_harness": {"pictures_behind": 0}})
        self.assertNotIn("approximate_depth", wire["vision"]["cam_head"])
        self.assertEqual(policy_observation(wire, step=0)["instruction"], DETAIL)
        self.assertEqual(calls[-1].kwargs["obs"], {**LABELS, "success": True})

    def test_configured_client_reports_trial_end_on_missing_detail(self):
        env = SimpleNamespace(deploy_cfg={"managed_context": True}, get_obs=lambda: {"instruction": "ignored"},
                              is_episode_end=lambda: False)
        client = Mock()
        with patch.object(deploy, "_FRESH_PICTURES", True), self.assertRaisesRegex(ValueError, "detailed_instruction"):
            deploy.eval_one_episode(env, client)
        self.assertEqual([c.kwargs["func_name"] for c in client.call.call_args_list], ["reset", "trial_end"])

    def test_default_host_keeps_original_observation(self):
        raw = observation()
        del raw["extra_info"]
        host = PolicyHost({"poll_s": 1})
        with patch("rua_harness.runtime.episode.play") as play:
            host.update_obs(raw)
            host.thread.join(1)
        self.assertIs(host.last_obs, raw)
        self.assertIs(host.bridge.latest()[1], raw)
        self.assertEqual(play.call_args.args[1], raw["additional_info"]["rua_harness"])

    def test_finish_does_not_override_environment(self):
        host = PolicyHost({"managed_context": True})
        host.last_obs = policy_observation(observation(), step=0)
        host.bridge.finish()
        held, = host.get_action()
        self.assertEqual(held["left_arm_joint_state"], [0.1] * 6)
        self.assertEqual(host.bridge.actions_out, 1)
        self.assertIsNone(host.bridge.verdict)
        host.on_trial_end({"success": False})
        self.assertEqual(host.get_action(), [])
