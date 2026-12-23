"""Bundle selected train and validation decisions and the local LoRA entry point."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tarfile

HERE = Path(__file__).resolve().parent
IMAGE = re.compile(r"images/([a-f0-9]{64})\.jpg")


def _digest(path):
    result = sha256()
    with path.open("rb") as chunks:
        while chunk := chunks.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def _rows(path, expected):
    rows, episodes, images, ids = 0, set(), set(), set()
    with path.open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line)
            meta = row["meta"]
            if meta["source"] != "synthetic_tabletop" or row["id"] in ids:
                raise ValueError(f"Unexpected source or repeated row in {path}: {row['id']}")
            ids.add(row["id"])
            episodes.add(meta["scene_seed"])
            files = [p["image"] for turn in row["messages"] if isinstance(turn["content"], list)
                     for p in turn["content"] if p["type"] == "image"]
            if not files or files != row["images"] or any(not IMAGE.fullmatch(name) for name in files):
                raise ValueError(f"Bad images for {row['id']}")
            images.update(files)
            rows += 1
    if rows != expected:
        raise ValueError(f"Expected {expected} rows in {path}. Found {rows}.")
    return episodes, images


def pack(data, output):
    manifest = json.loads((data / "manifest.json").read_text())
    train, val = (manifest["stages"][key] for key in ("train10000", "val"))
    if train["rows"] != 10_000:
        raise ValueError("Expected exactly 10,000 training decisions")
    stages = [(data / manifest_row["file"], f"data/{kind}.jsonl", manifest_row)
              for kind, manifest_row in (("train", train), ("val", val))]
    (train_scenes, train_images), (val_scenes, val_images) = [
        _rows(path, row["rows"]) for path, _, row in stages]
    if train_scenes & val_scenes or train_images & val_images:
        raise ValueError("Train and validation scenes or images overlap")
    files = [(path, target, row["sha256"]) for path, target, row in stages]
    for name in sorted(train_images | val_images):
        files.append((data / name, f"data/{name}", IMAGE.fullmatch(name)[1]))
    files.extend((HERE / name, f"sft_qwen35_4b/curriculum/{name}", None)
                 for name in ("train.py", "requirements.txt", "TRAINING.md"))
    files.append((HERE.parent / "smoke/run.py", "sft_qwen35_4b/smoke/run.py", None))
    report = dict(source=manifest["source"], thinking=manifest["thinking"], train=train, val=val,
                  unique_rgb=len(train_images | val_images), scene_split="disjoint analytic simulation seeds")
    pending = output.with_name(f".{output.name}.part")
    sizes = {}
    hashes = []
    with tarfile.open(pending, "w:gz", compresslevel=4) as archive:
        for path, target, expected in files:
            actual = _digest(path)
            if expected is not None and expected != actual:
                raise ValueError(f"File hash mismatch: {path}")
            archive.add(path, arcname=target, recursive=False)
            sizes[target] = path.stat().st_size
            hashes.append(f"{actual}  {target}\n")
        for name, payload in (("SHA256SUMS", "".join(hashes)),
                              ("data/manifest.json", json.dumps(report, indent=2) + "\n")):
            data_bytes = payload.encode()
            member = tarfile.TarInfo(name)
            member.size = len(data_bytes)
            archive.addfile(member, io.BytesIO(data_bytes))
            sizes[name] = member.size
    checked = set()
    with tarfile.open(pending, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or member.name in checked or sizes.get(member.name) != member.size:
                raise ValueError(f"Unexpected archive member {member.name}")
            checked.add(member.name)
            if member.name.startswith("data/images/"):
                raw = archive.extractfile(member).read()
                if sha256(raw).hexdigest() != Path(member.name).stem:
                    raise ValueError(f"Archive image hash mismatch: {member.name}")
    if checked != sizes.keys():
        raise ValueError("Missing package files")
    pending.replace(output)
    print(json.dumps(dict(report, archive=str(output), archive_bytes=output.stat().st_size,
                          archive_sha256=_digest(output)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output filename.")
    pack(args.data, args.output)
