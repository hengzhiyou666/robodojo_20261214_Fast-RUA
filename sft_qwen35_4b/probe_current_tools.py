"""Read only the synthetic validation inputs and request one local decision per case.

The expected action is used only for scoring after generation. No action is sent
to a robot. The model sees precisely the per-state menu stored in the fixture.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
H = HERE.parent / "0_Fast-RUA/harness"
sys.path.insert(0, str(H / "src"))
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.llm import Gateway
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.object_tools import _validate
from rua_harness.kernel.host import CallFailed


def run(gateway, row):
    system, user, expected = row["messages"]
    conv = Conversation(system["content"])
    pics, texts = [], []
    for part in user["content"]:
        if part["type"] == "image":
            path = (HERE / "current_tools" / part["image"]).resolve()
            if path.parent != HERE / "current_tools/images":
                raise ValueError("Bad fixture path")
            with Image.open(path) as image:
                pics.append(conv.picture(np.asarray(image.convert("RGB")), "Current view"))
        elif part["type"] == "text":
            texts.append(part["text"])
    conv.user("\n".join(texts), pics)
    reply = gateway.ask(conv.wire(), row["tools"], deadline=time.monotonic() + 120)
    reference = expected["tool_calls"][0]["function"]
    report = dict(id=row["id"], reference=reference, seconds=reply.seconds, calls=reply.calls,
                  valid=False, tool_match=False, exact=False)
    if len(reply.calls) != 1 or reply.finish_reason == "length":
        return report
    function = reply.calls[0].get("function") or {}
    name = function.get("name")
    try:
        args = function.get("arguments")
        if isinstance(args, str):
            args = json.loads(args)
        issue = correction(name, args, row["tools"])
        if issue:
            report["issue"] = issue
            return report
        parsed = _validate(name, args)
    except (ValueError, CallFailed) as exc:
        report["issue"] = str(exc)
        return report
    match = name == reference["name"]
    report.update(valid=True, tool_match=match, exact=match and parsed == reference["arguments"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--port", default=18080, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = str(args.model_path.resolve())
    gateway = Gateway(f"http://127.0.0.1:{args.port}/v1", "local-eval", model,
                      stream=False, reasoning_effort=None, max_tokens=384, retries=0)
    try:
        gateway.local_tool_config = subprocess.check_output([
            H / ".venvs/model-server/bin/python", "-IB", H / "services/function_generation.py", model],
            text=True, timeout=30).strip()
        rows = (HERE / "current_tools/val.jsonl").read_text().splitlines()
        probes = [run(gateway, json.loads(row)) for row in rows]
    finally:
        gateway.close()
    counts = {k: sum(p[k] for p in probes) for k in ("valid", "tool_match", "exact")}
    output = dict(synthetic=True, model=model, total=len(probes), counts=counts, probes=probes)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
