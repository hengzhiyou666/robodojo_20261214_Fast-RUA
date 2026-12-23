"""Compare two reconstructed prompts with the same local Qwen3.5-4B LoRA."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recovery_scene"))
from probe_qwen import ADAPTER, MODEL, choose

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor


def picture_urls(entry):
    return [p["image_url"]["url"] for m in entry["messages"] if isinstance(m["content"], list)
            for p in m["content"] if p["type"] == "image_url"]


def integer(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def outcome(call, expected):
    if not call.get("valid"):
        return "invalid"
    name, args = call["name"], call["arguments"]
    if expected is None:
        return ("target acquisition" if name in {"find_objects", "scan_scene", "inspect_object", "measure_object"}
                else "premature decision")
    if name in {"pick_and_place", "pick_object"}:
        pair = integer(args.get("source_id")), integer(args.get("destination_id"))
        if pair != expected:
            return "wrong transfer"
        if args.get("relation", "on") != "on":
            return "wrong relation"
        return "right transfer" if name == "pick_and_place" else "right staged lift"
    if name in {"find_objects", "inspect_object", "measure_object", "scan_scene", "observe_scene"}:
        return "more observation"
    return "other decision"


def scoring_reference(entry, known_colors):
    # Use the recorded color-specific searches for scoring. Later lookup
    # results only adjudicate a turn that already measured the same IDs.
    order = entry["order"]
    if len(order) < 2:
        raise ValueError("Expected an explicitly ordered stack")
    base, top = (known_colors.get(color) for color in order[:2])
    if base is None or top is None or base == top:
        raise ValueError("Incomplete or conflicting color lookup in recorded trace")
    observed = {int(k) for k in re.findall(r"^object_id=(\d+) center=", entry["messages"][-1]["content"], re.M)}
    return (top, base) if {base, top}.issubset(observed) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    args = parser.parse_args()
    before, after = (json.loads(path.read_text(encoding="utf-8")) for path in (args.before, args.after))
    if before.keys() != after.keys() or not before:
        raise ValueError("Both sides must use the same recorded decision points.")
    known_colors = {}
    for turn in before:
        if picture_urls(before[turn]) != picture_urls(after[turn]):
            raise ValueError(f"Image inputs at turn {turn} differ between sides.")
        for color, key in before[turn]["public_color_queries"].items():
            observed = known_colors.setdefault(color, key)
            if observed != key:
                raise ValueError("A color lookup changed ID. Use the stable pre-grasp prefix.")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
    model.load_adapter(str(args.adapter), adapter_name="decision_replay")
    model.set_adapter("decision_replay")
    model.eval()
    scores = {}
    for turn in before:
        expected = scoring_reference(before[turn], known_colors)
        row = dict(expected_pair=expected, recorded=before[turn]["recorded"],
                   reconstruction=before[turn]["reconstruction"])
        for name, requests in (("before", before), ("after", after)):
            entry = requests[turn]
            result = choose(model, processor, entry)
            row[name] = dict(call=result, outcome=outcome(result, expected),
                             tools=[t["function"]["name"] for t in entry["tools"]])
        scores[turn] = row
        print(turn, row["before"]["outcome"], row["before"]["call"],
              "→", row["after"]["outcome"], row["after"]["call"], flush=True)
    args.output.write_text(json.dumps(dict(
        model=str(args.model), adapter=str(args.adapter), enable_thinking=False,
        color_queries_for_scoring=known_colors, decisions=scores), indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
