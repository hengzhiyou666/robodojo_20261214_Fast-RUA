"""Prepare a paired, label-free next-call test or score completed native tool decisions.

The guided row must match the frozen validation row. Both variants must use
the same images, tool schemas and target. Never include the target in a request.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build import ScenarioReplay, episodes
from evaluate import METRICS, reference, rows_and_hash, score_action


PROFILES = ("guided", "lean")


def digest(name):
    return sha256(name.encode()).hexdigest()


def sample(rows, count):
    by_tool = defaultdict(list)
    for row in rows:
        by_tool[reference(row)[0]].append(row)
    if not by_tool or count < 1 or any(len(group) < count for group in by_tool.values()):
        raise ValueError("Not enough distinct validation rows per tool")
    chosen = [row for group in by_tool.values() for row in sorted(group, key=lambda r: digest(r["id"]))[:count]]
    if len({row["meta"]["episode"] for row in chosen}) != len(chosen):
        raise ValueError("Repeated validation episode")
    return sorted(chosen, key=lambda r: digest("order:" + r["id"]))


def tool_contract(row):
    contract = {tool["function"]["name"]: tool for tool in row["tools"]}
    if len(contract) != len(row["tools"]):
        raise ValueError("Duplicate tool schema")
    return contract


def prepare(data, out, count):
    val = data / "val.jsonl"
    stage = json.loads((data / "manifest.json").read_text())["stages"]["val"]
    if stage["sha256"] != sha256(val.read_bytes()).hexdigest():
        raise ValueError("Changed validation set")
    selected = sample([json.loads(line) for line in val.read_text().splitlines()], count)
    out.mkdir()
    for profile in PROFILES:
        (out / profile / "images").mkdir(parents=True)
    targets = {row["meta"]["episode"]: (i, row) for i, row in enumerate(selected, 1)}
    seed = stage["seed"]
    with TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        (tmp / "images").mkdir()
        for i, ep in enumerate(episodes(seed, "val")):
            if i >= stage["scenes"] or not targets:
                break
            ep = replace(ep, id=f"{seed}-{ep.id}")
            if ep.id not in targets:
                continue
            index, expected = targets.pop(ep.id)
            for profile in PROFILES:
                replay = ScenarioReplay(ep, tmp, profile=profile)
                for step in ep.decisions:
                    row = replay.row(step)
                    if row and row["id"] == expected["id"]:
                        break
                else:
                    raise ValueError(f"Missing {ep.id}")
                if (tool_contract(row) != tool_contract(expected) or row["images"] != expected["images"]
                        or row["messages"][-1] != expected["messages"][-1]
                        or profile == "guided" and any(row[k] != expected[k] for k in ("tools", "messages"))):
                    raise ValueError(f"Validation drift at {row['id']} {profile}")
                for name in row["images"]:
                    if Path(name).parent != Path("images"):
                        raise ValueError("Unexpected image reference")
                    image = (tmp / name).read_bytes()
                    if not name.startswith("images/") or name != "images/" + sha256(image).hexdigest() + ".jpg":
                        raise ValueError("Unexpected image reference")
                    (out / profile / name).write_bytes(image)
                request = dict(messages=row["messages"][:-1], tools=row["tools"])
                (out / profile / f"{index:03}.json").write_text(json.dumps(request, ensure_ascii=False))
    if targets:
        raise ValueError("Missing episodes")
    (out / "selection.json").write_text(json.dumps([r["id"] for r in selected], indent=2))
    print(f"Prepared {len(selected)} paired observations per profile")


def score_batch(data, out, comparison):
    validated, fingerprint, _ = rows_and_hash(data.resolve() / "val.jsonl")
    rows = {r["id"]: r for r in validated}
    records = json.loads(comparison.read_text())
    if records["settings"]["data_sha256"] != fingerprint:
        raise ValueError("Mismatched baseline validation data")
    baseline = {p["id"]: p for p in records["probes"]}
    probes = []
    keys = json.loads((out / "selection.json").read_text())
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("Expected unique, non-empty selection")
    for index, key in enumerate(keys, 1):
        row = rows[key]
        expected = reference(row)
        prior = baseline[key]
        if (prior["expected_tool"], prior["expected_arguments"]) != expected:
            raise ValueError("Mismatched baseline label")
        choices = {name: prior["choices"][name] for name in ("base", "round2000")}
        for profile in PROFILES:
            action = json.loads((out / profile / f"{index:03}.answer.json").read_text())
            if not isinstance(action, dict) or set(action) != {"name", "arguments"}:
                raise ValueError(f"Expected one tool answer for {profile} #{index}")
            choices[profile] = score_action(action["name"], action["arguments"], row)
        probes.append(dict(index=index, id=key, expected=expected, family=row["meta"]["family"], choices=choices))
    summary = {model: {metric: sum(int(p["choices"][model][metric]) for p in probes) for metric in METRICS}
               for model in probes[0]["choices"]}
    result = dict(count=len(probes), summary=summary, probes=probes)
    (out / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(len(probes), summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-tool", type=int, default=2)
    p.add_argument("--score", type=Path, help="Score answers against a frozen paired.json comparison")
    a = p.parse_args()
    if a.score:
        score_batch(a.data, a.out, a.score)
    else:
        prepare(a.data, a.out, a.per_tool)
