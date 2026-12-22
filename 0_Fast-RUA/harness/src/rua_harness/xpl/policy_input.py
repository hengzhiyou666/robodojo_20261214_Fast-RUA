"""Observation allowlist shared by the RoboDojo client and the policy server.

Keep this module stdlib-only. The two ends run in separate Python environments.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_CAMERA_FIELDS = ("color", "intrinsic_matrix", "extrinsic_matrix")
_STATE_FIELDS = tuple(f"{arm}_{key}" for arm in ("left", "right")
                      for key in ("arm_joint_state", "ee_joint_state", "ee_pose"))
_STATUS_KEY = "rua_harness"


def managed_context_enabled(cfg: Mapping | None = None) -> bool:
    return any(str(value).strip().lower() in ("1", "true", "yes", "on")
               for value in (os.getenv("RUA_HARNESS_MANAGED_CONTEXT"), (cfg or {}).get("managed_context")))


def local_instruction_enabled(cfg: Mapping | None = None) -> bool:
    """Both peers must opt in locally. The Agent profile always uses Detail Description only."""
    return (not (cfg or {}).get("official_detail_only")
            and os.getenv("RUA_HARNESS_LOCAL_INSTRUCTION") == "1")


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _only(data: Any, keys: tuple[str, ...]) -> dict[str, Any]:
    data = _mapping(data)
    return {key: data[key] for key in keys if key in data}


def wire_observation(obs: dict[str, Any], *, pictures_behind: int,
                     local_instruction: bool = False) -> dict[str, Any]:
    """Send only the official description, proprioception, RGB, calibration and camera sync."""
    text = _mapping(obs.get("extra_info")).get("detailed_instruction")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Managed context requires a non-empty obs.extra_info.detailed_instruction")
    cameras = _only(obs.get("vision"), _CAMERAS)
    frame = {
        "extra_info": {"detailed_instruction": text},
        "state": _only(obs.get("state"), _STATE_FIELDS),
        "vision": {cam: _only(fields, _CAMERA_FIELDS) for cam, fields in cameras.items()},
        "additional_info": {_STATUS_KEY: {"pictures_behind": int(pictures_behind == 1)}},
    }
    if local_instruction:
        short = obs.get("instruction")
        if isinstance(short, str) and short.strip() and short.strip() != text.strip():
            frame["instruction"] = short.strip()
    return frame


def policy_observation(obs: dict[str, Any], *, step: int, local_instruction: bool = False) -> dict[str, Any]:
    """Reapply the allowlist on receipt, even if a different client supplied the frame."""
    status = _mapping(obs.get("additional_info")).get(_STATUS_KEY)
    behind = _mapping(status).get("pictures_behind", 0)
    clean = wire_observation(obs, pictures_behind=behind, local_instruction=local_instruction)
    detail = clean.pop("extra_info")["detailed_instruction"]
    short = clean.pop("instruction", "")
    # Keep the local goal before any scoring section. The wire retains the
    # original fields, so a strict server can always discard the short goal.
    if short and short[-1] not in ".!?":
        short += "."
    clean["instruction"] = f"{short}\n\n{detail}" if short else detail
    clean["additional_info"][_STATUS_KEY]["step"] = step
    return clean


def terminal_record(result: dict[str, Any], *, step: int) -> dict[str, Any]:
    """Private fields for the final episode record. Drop transport IDs and scoring details."""
    record = _only(result, ("task_name", "eval_seed", "layout"))
    return {**record, "success": bool(result.get("success")), "step": step}
