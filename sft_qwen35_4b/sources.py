"""Index first observations locally. Never import the old Python calls or execute them."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data_for_sft_train"
REVIEW = HERE / "review"
ALLOWED = {"libero", "robotwin", "robocasa"}
IMAGE = re.compile(r"images/([0-9a-f]{64})\.jpg")
SPLITS = ("train", "val")


def collect():
    counts, targets, rejected = Counter(), Counter(), Counter()
    candidates = []
    groups = {s: set() for s in SPLITS}
    images = {s: set() for s in SPLITS}
    excluded = set()
    for split in SPLITS:
        with (RAW / f"{split}.jsonl").open("rb") as f:
            for line in f:
                r = json.loads(line)
                meta = r["meta"]
                bench = meta["benchmark"]
                counts[split, bench] += 1
                if split == "train":
                    calls = r["messages"][-1].get("tool_calls", [])
                    targets["+".join(c["function"]["name"] for c in calls)] += 1
                if bench not in ALLOWED or r["id"].split("/")[0] != bench:
                    excluded.update(r["images"])
                    rejected[split, "excluded_source"] += 1
                    continue
                ep = meta["episode"]
                groups[split].add(ep)
                images[split].update(r["images"])
                if meta["turn_index"] != 0 or meta["episode_success"] is not True:
                    rejected[split, "not_successful_start"] += 1
                    continue
                frames = r["images"]
                if not frames or not all(IMAGE.fullmatch(x) for x in frames):
                    rejected[split, "missing_frame"] += 1
                    continue
                candidates.append(dict(split=split, source=bench, episode=ep, ref=r["id"],
                                       task=meta["task"], frame=frames[0]))
    seen = set()
    output = []
    for row in candidates:
        split, frame = row["split"], row["frame"]
        other = "val" if split == "train" else "train"
        if frame in excluded or row["episode"] in groups[other] or frame in images[other]:
            rejected[split, "shared_frame_or_episode"] += 1
        elif frame in seen:
            rejected[split, "duplicate_frame"] += 1
        else:
            seen.add(frame)
            output.append(row)
    info = dict(train_targets=dict(targets))
    for split in SPLITS:
        info[split] = {
            "turns": {b: n for (s, b), n in counts.items() if s == split},
            "excluded": {k: n for (s, k), n in rejected.items() if s == split},
            "candidates": dict(Counter(r["source"] for r in output if r["split"] == split))}
    return output, info


def frames(names):
    """Read only specified JPEGs. No bulk archive extraction."""
    need = set(names)
    for path in sorted((RAW / "images_shards").glob("*.tar")):
        with tarfile.open(path, "r:") as archive:
            for member in archive:
                if member.name not in need:
                    continue
                match = IMAGE.fullmatch(member.name)
                if not match or not member.isfile() or not 0 < member.size <= 25_000_000:
                    raise ValueError(member.name)
                data = archive.extractfile(member).read()
                if sha256(data).hexdigest() != match[1]:
                    raise ValueError("Image hash mismatch: " + member.name)
                yield member.name, data
                need.remove(member.name)
        if not need:
            break
    if need:
        raise FileNotFoundError(sorted(need))


if __name__ == "__main__":
    rows, info = collect()
    REVIEW.mkdir(exist_ok=True)
    (REVIEW / "candidates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (REVIEW / "inventory.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
