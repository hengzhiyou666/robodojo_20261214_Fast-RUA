"""The policy server's view of RuaHarness.

XPolicyLab calls ``reset``, then ``update_obs`` / ``get_action`` once per action, then
``on_trial_end`` with RoboDojo's verdict.  The first observation of an episode starts an episode
thread (:func:`rua_harness.runtime.episode.play`): the language model works in it, and every action
its motions produce is handed to ``get_action`` through a :class:`Bridge`.
"""

from __future__ import annotations

import os
import threading
import traceback
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..motion.driver import EpisodeOver
from ..state import STATUS_KEY
from .bridge import Bridge
from .policy_input import local_instruction_enabled, managed_context_enabled, policy_observation, terminal_record

#: The checkout this package lives in; relative result paths are taken from here.
RUA_HARNESS_ROOT = Path(__file__).resolve().parents[3]
#: Two six-joint arms with one gripper joint each, driven by joint targets.
ARM_DIM, EE_DIM = [6, 6], [1, 1]


class _ManagedBridge(Bridge):
    """Only wait_verdict(), used during wrap-up, returns the private final record."""

    @property
    def verdict(self) -> dict | None:
        return {"step": self.actions_out} if self.over else None

    def act(self, action: dict) -> tuple[int, dict[str, Any]]:
        try:
            return super().act(action)
        except EpisodeOver:
            raise EpisodeOver({"step": self.actions_out}) from None


def hold_still(obs: dict[str, Any]) -> dict[str, list[float]]:
    """An action that keeps every joint and gripper where the observation has them."""
    state = obs.get("state") or {}
    action = {}
    for key, value in state.items():
        if key.endswith("_arm_joint_state") or key.endswith("_ee_joint_state"):
            values = value.tolist() if hasattr(value, "tolist") else list(value)
            action[key] = [float(v) for v in values]
    return action


class PolicyHost:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg or {})
        self.managed_context = managed_context_enabled(self.cfg)
        self.local_instruction = local_instruction_enabled(self.cfg)
        self._bridge_type = _ManagedBridge if self.managed_context else Bridge
        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        if os.environ.get("HEADLESS") == "0":
            # Give the simulator time to process window events during inference.
            self.poll_s = min(self.poll_s, 0.1)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or 30.0)
        root = Path(os.environ.get("RUA_HARNESS_RESULT_DIR") or self.cfg.get("result_dir") or "results").expanduser()
        self.result_dir = root if root.is_absolute() else RUA_HARNESS_ROOT / root
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self.bridge = self._bridge_type(self.poll_s)
        self.thread: threading.Thread | None = None
        self.last_obs: dict[str, Any] = {}
        self.episodes = 0
        self._check_robot()

    def _check_robot(self) -> None:
        action_type = self.cfg.get("action_type")
        if action_type not in (None, "", "joint"):
            raise ValueError(f"RuaHarness sends joint targets: action_type must be 'joint', not {action_type!r}")
        env_cfg_type = self.cfg.get("env_cfg_type")
        if not env_cfg_type:
            return
        from XPolicyLab.utils.process_data import get_robot_action_dim_info

        dims = get_robot_action_dim_info(env_cfg_type)
        if list(dims["arm_dim"]) != ARM_DIM or list(dims["ee_dim"]) != EE_DIM:
            raise ValueError(f"RuaHarness knows the two-arm ARX X5 (arm_dim {ARM_DIM}, ee_dim {EE_DIM}); "
                             f"{env_cfg_type} has arm_dim {dims['arm_dim']}, ee_dim {dims['ee_dim']}")

    # -- XPolicyLab calls ------------------------------------------------------------------------
    def reset(self) -> None:
        self.last_obs = {}
        if self.debug and not self.managed_context:
            return
        self.bridge.abandon()  # an episode still running belongs to a trial the client has left
        self.bridge = self._bridge_type(self.poll_s)
        self.thread = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.managed_context:
            try:
                obs = policy_observation(obs, step=self.bridge.actions_out, local_instruction=self.local_instruction)
            except Exception:
                # Release both get_action and any in-flight act before reporting the bad RPC.
                self.last_obs = {}
                self.bridge.finish()
                self.bridge.abandon()
                raise
        self.last_obs = obs
        if self.debug:
            return
        self.bridge.offer_obs(obs)
        if self.thread is None:
            info = dict(((obs.get("additional_info") or {}).get(STATUS_KEY)) or {})
            self.episodes += 1
            self.thread = threading.Thread(target=self._episode, args=(self.bridge, info),
                                           name=f"rua_harness-episode-{self.episodes}", daemon=True)
            self.thread.start()

    def get_action(self) -> list:
        if self.debug:
            if self.managed_context and self.bridge.over:
                return []
            return [hold_still(self.last_obs)]
        actions = self.bridge.next_actions()
        if self.managed_context and not actions and not self.bridge.over:
            # Finish means no further decisions. Send ordinary joint holds until
            # the environment itself terminates, without touching its verdict.
            self.bridge.actions_out += 1
            return [hold_still(self.last_obs)]
        return actions

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        if self.debug and not self.managed_context:
            return True
        verdict = dict(result or {})
        if self.managed_context:
            verdict = terminal_record(verdict, step=self.bridge.actions_out)
        self.bridge.conclude(verdict)
        thread = self.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(self.wrap_up_s)  # the record is written before the client moves on
        return True

    # -- the episode -----------------------------------------------------------------------------
    def _episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            from ..runtime.episode import Settings, play

            cfg = self.cfg
            if self.managed_context:
                # XPolicyLab includes evaluator identifiers in deploy_cfg too.
                cfg = {f.name: cfg[f.name] for f in fields(Settings) if f.name in cfg}
                cfg["managed_context"] = True
            play(bridge, info, cfg, self.result_dir)
        except Exception:  # noqa: BLE001 - reported, and the client is released below
            print("[RuaHarness] the episode failed:\n" + traceback.format_exc(), flush=True)
        finally:
            bridge.finish()
