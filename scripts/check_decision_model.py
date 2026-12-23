#!/usr/bin/env python3
"""Two synthetic RGB probes against a running managed local model. Never dispatch tools."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HARNESS = Path(__file__).resolve().parents[1] / "0_Fast-RUA/harness"
VENV = HARNESS / ".venvs"
POLICY = VENV / "robodojo-policy"
if __name__ == "__main__" and Path(sys.prefix) != POLICY:
    python = str(POLICY / "bin/python")
    os.execv(python, [python, "-IB", str(Path(__file__).resolve()), *sys.argv[1:]])

sys.path.insert(0, str(HARNESS / "src"))
import numpy as np

from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.llm import Gateway
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.object_tools import ObjectTools


def probe(gateway, tools, recovery, profile="guided"):
    image = np.full((288, 448, 3), 225, dtype=np.uint8)
    image[89:199, 55:165] = (218, 28, 32)
    y, x = np.ogrid[:288, :448]
    image[(x - 330)**2 + (y - 144)**2 < 56**2] = (21, 56, 218)
    context = ContextManager(profile=profile)
    conv = Conversation(system_prompt("managed", variant=context.profile.prompt_variant))
    if recovery:
        image[:178, 310:407] = (46, 49, 53)
        prompt = ("The last search failed. A gripper is hiding the target in the head view. "
                  "Both hands are empty. Choose a tool to clear the view and repeat the search.")
    else:
        prompt = ("Locate the circular object. No IDs are available yet. Search using a short "
                  "noun phrase containing the actual color of the circular object in the image.")
    conv.user(prompt, [conv.picture(image, "Synthetic head view")])
    reply = gateway.ask(context.for_prompt(conv, tools), tools, deadline=time.monotonic() + 120)
    row = dict(probe="recovery" if recovery else "rgb", calls=reply.calls, usage=reply.usage,
               seconds=round(reply.seconds, 3), finish_reason=reply.finish_reason,
               reasoning_present=bool(reply.reasoning or reply.usage.get("reasoning")
                                      or "<think>" in reply.text), valid=False, expected=False)
    if len(reply.calls) != 1:
        return row
    fn = reply.calls[0].get("function") or {}
    name, args = fn.get("name"), fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return row
    row["issue"] = correction(name, args, tools)
    row["valid"] = not row["issue"] and reply.finish_reason != "length" and not row["reasoning_present"]
    if row["valid"]:
        row["expected"] = (name == "scan_scene" if recovery else
                           name == "find_objects" and "blue" in args["text"].lower())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-path", type=Path, help="Managed Transformers weights")
    source.add_argument("--decision-model", help="Existing local Chat Completions model identifier")
    parser.add_argument("--no-thinking", action="store_true", help="Request reasoning_effort=none")
    parser.add_argument("--decision-profile", choices=("guided", "lean"), default="guided")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.no_thinking and not args.decision_model:
        parser.error("--no-thinking requires --decision-model. Local BF16 already disables thinking.")
    model = str(args.model_path.absolute()) if args.model_path else args.decision_model
    effort = "none" if args.no_thinking else None
    report = dict(model=model, profile=args.decision_profile, reasoning_effort=effort,
                  synthetic=True, probes=[], protocol_ok=False)
    gateway = Gateway(f"http://127.0.0.1:{args.port}/v1", "local-eval", model, stream=False,
                      reasoning_effort=effort, max_tokens=1024, retries=0)
    try:
        if args.model_path:
            gateway.local_tool_config = os.getenv("RUA_HARNESS_LOCAL_TOOL_CONFIG") or subprocess.check_output(
                [VENV / "model-server/bin/python", "-IB", HARNESS / "services/function_generation.py", model],
                text=True, timeout=30).strip()
        tools = ObjectTools.schemas()
        for recovery in (False, True):
            report["probes"].append(probe(gateway, tools, recovery, args.decision_profile))
        report["protocol_ok"] = all(p["valid"] for p in report["probes"])
        report["both_expected"] = all(p["expected"] for p in report["probes"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        gateway.close()
    data = json.dumps(report, indent=2, ensure_ascii=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(data + "\n", encoding="utf-8")
    print(data)
    return int(not report["protocol_ok"])


if __name__ == "__main__":
    raise SystemExit(main())
