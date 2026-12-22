"""Build or verify a fixed offline set of 50 + 10 teacher decisions.

Only the first RGB frame is reused from each simulation episode. Annotations
provide the task, state and tool history. Never execute a label or a source call.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sources
from build_current_tools import example, _validate
from rua_harness.runtime.tool_feedback import correction

DATA = HERE / "pilot50"


def build_row(item, ref):
    key, history = item["id"], item["history"]
    act = item["target"]
    obs = item["observation"]
    path = "images/" + key + ".jpg"
    row = example(key, item["instruction"], obs, act["name"], act["arguments"],
                  image=path, **item["state"])
    row["meta"].update(source="reannotated_sim", benchmark=ref["source"],
                       episode=ref["episode"], frame=ref["frame"], ref=ref["ref"],
                       note=item["note"], synthetic_feedback=True, executed=False)
    error = correction(act["name"], act["arguments"], row["tools"])
    if error or act["name"] == "python":
        raise ValueError((key, error or "Python target"))
    if history:
        messages = row["messages"]
        messages[1]["content"][0]["text"] = item["instruction"] + "\nInitial scene before these actions:"
        known = set()
        for i, h in enumerate(history):
            name, args = h["name"], h["arguments"]
            if _validate(name, args) != args or any(v not in known for k, v in args.items() if k.endswith("_id")):
                raise ValueError(f"{key}: ungrounded history at {i}")
            result = h.get("result", obs)
            if ("result" not in h) != (i == len(history) - 1):
                raise ValueError(f"{key}: only the final response uses the current observation")
            known.update(map(int, re.findall(r"\bID (\d+)\b", result)))
            call_id = f"call_{i}"
            messages[-1:-1] = [
                dict(role="assistant", content="", tool_calls=[dict(id=call_id, type="function",
                     function=dict(name=name, arguments=args))]),
                dict(role="tool", name=name, tool_call_id=call_id, content=result),
            ]
    return row


def generate(folder, check):
    items = [json.loads(s) for s in (folder / "annotations.jsonl").read_text().splitlines()]
    index = {r["ref"]: r for r in map(json.loads, (sources.REVIEW / "candidates.jsonl").read_text().splitlines())}
    splits = {"train": [], "val": []}
    ids, episodes, images = set(), set(), {}
    for item in items:
        ref = index[item["ref"]]
        key = item["id"]
        if (not re.fullmatch(r"[a-z][a-z0-9_]+", key) or key in ids or
                ref["source"] not in sources.ALLOWED or ref["split"] != item["split"] or
                not ref["ref"].endswith("/t000") or ref["frame"] != item["frame"] or
                not sources.IMAGE.fullmatch(ref["frame"]) or ref["episode"] in episodes or
                ref["frame"] in images):
            raise ValueError(f"Invalid provenance or duplicate: {key}")
        ids.add(key)
        episodes.add(ref["episode"])
        row = build_row(item, ref)
        images[ref["frame"]] = folder / row["images"][0]
        splits[ref["split"]].append(row)
    if [len(rows) for rows in splits.values()] != [50, 10]:
        raise ValueError("Expected 50 training and 10 validation examples")
    if check:
        for frame, path in images.items():
            if sha256(path.read_bytes()).hexdigest() != Path(frame).stem:
                raise ValueError(f"Image mismatch: {path}")
    else:
        (folder / "images").mkdir(exist_ok=True)
        for frame, data in sources.frames(images):
            images[frame].write_bytes(data)
    for split, rows in splits.items():
        path = folder / f"{split}.jsonl"
        data = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
        if check:
            if path.read_bytes() != data.encode():
                raise ValueError(f"{path} differs from labels or live tool definitions")
        else:
            path.write_text(data, encoding="utf-8")
        print(split, len(rows), dict(Counter(r["meta"]["benchmark"] for r in rows)),
              dict(Counter(r["messages"][-1]["tool_calls"][0]["function"]["name"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare without modifying files")
    with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="0"):
        generate(DATA, parser.parse_args().check)
