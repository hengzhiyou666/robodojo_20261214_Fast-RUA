#!/usr/bin/env python3
"""Fetch pinned data into staging and verify content before installation. Python 3.10+."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
BENCH = Path("3_benchmark/RoboDojo")
# name -> destination, HF repo, revision, ModelScope repo
SOURCES = {
    "sam3": (Path("0_Fast-RUA/harness/checkpoints"), "facebook/sam3",
             "3c879f39826c281e95690f02c7821c4de09afae7", None),
    "fast-rua": (Path("1_models/Fast-RUA-4B-SFT"), "Haodong082399/Fast-RUA-4B-SFT",
                 "80e4eac50d9a9a63e3c828af3ab6b6ec41c4d101", "haodong123/Fast-RUA-4B-SFT"),
    "robodojo": (BENCH, "RoboDojo-Benchmark/RoboDojo",
                 "7289160159f99f9a65d3dc56921b053e14676326", "RoboDojo-Benchmark/RoboDojo"),
}


def manifest(name):
    folder = SOURCES[name][0]
    result = {}
    for row in (REPO / "manifests" / f"{name}.sha256").read_text().splitlines():
        digest, path = row.split("  ", 1)
        rel = Path(path).relative_to(folder)
        if ".." in rel.parts or rel in result:
            raise ValueError(f"Malformed manifest path: {rel}")
        result[rel] = digest
    if not result:
        raise ValueError(f"Missing manifest for {name}")
    return result


def matches(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            sha.update(part)
    if sha.hexdigest() == expected:
        return True
    # ModelScope stores 8 MDLs and X5A.urdf using LF. HF stores CRLF.
    if path.suffix in {".urdf", ".mdl"} and path.stat().st_size < 10000:
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected
    return False


def fetch(name, files, stage, source):
    folder, hub, sha, ms = SOURCES[name]
    patterns = ["Assets/*"] if name == "robodojo" else [str(p) for p in files]
    opts = dict(local_dir=str(stage), allow_patterns=patterns, max_workers=4,
                repo_type="dataset" if name == "robodojo" else "model")
    if source == "modelscope" and ms:
        from modelscope.hub.snapshot_download import snapshot_download
        # The ModelScope SDK uses branches. The manifest remains authoritative.
        snapshot_download(repo_id=ms, revision="master", **opts)
    else:
        from huggingface_hub import snapshot_download
        # SAM3 needs approval at https://huggingface.co/facebook/sam3 and hf auth login.
        opts["endpoint"] = "https://huggingface.co"
        snapshot_download(repo_id=hub, revision=sha, token=(name == "sam3"), **opts)


def assets(name, root, source, download):
    files = manifest(name)
    base = root / SOURCES[name][0]
    pending = []
    def inspect(rel):
        p = base / rel
        if not p.is_file() and not p.is_symlink():
            return rel
        if not p.is_file() or not matches(p, files[rel]):
            raise ValueError(f"Unexpected file, left unchanged: {p}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pending = [r for r in pool.map(inspect, files) if r is not None]
    if pending:
        if not download:
            raise ValueError(f"{name}: {len(pending)} missing, first: {base/pending[0]}")
        stage = root / ".asset-downloads" / source / name
        stage.mkdir(parents=True, exist_ok=True)
        fetch(name, files, stage, source)
        for rel in pending:
            src = stage / rel
            if src.is_symlink() or not matches(src, files[rel]):
                raise ValueError(f"Unexpected download: {src}. Check the revision or use --source hf.")
        for rel in pending:
            dst = base / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(stage / rel, dst)  # same filesystem, never replace existing files
            (stage / rel).unlink()
    print(f"{name}: {len(files)} SHA-256 checks passed", flush=True)


def robots(root, mode):
    base = root / BENCH
    hashes = manifest("robodojo")
    for robot in ("x5", "franka"):
        rel = Path("Assets/Robots") / robot / "curobo_tmp.yml"
        tmpl = base / rel
        target = tmpl.with_name("curobo.yml")
        if not matches(tmpl, hashes[rel]):
            raise ValueError(f"Invalid robot template: {tmpl}")
        text = tmpl.read_text().replace("${ASSETS_PATH}", str(base)).replace("$ASSETS_PATH", str(base))
        if target.is_symlink():
            raise ValueError(f"Refusing robot config symlink: {target}")
        if target.is_file() and target.read_text() == text:
            continue
        if mode == "check":
            print(f"WARNING: {target} needs --configure-robots", file=sys.stderr)
            continue
        if target.exists():
            if mode != "configure":
                raise ValueError(f"Existing config kept: {target}. Run --configure-robots to back up and replace.")
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix="curobo.yml.backup-", delete=False) as backup:
                backup.write(target.read_bytes())
                print("Backup:", backup.name)
        with tempfile.NamedTemporaryFile(dir=target.parent, mode="w", delete=False) as tmp:
            tmp.write(text)
        Path(tmp.name).replace(target)
        print("Generated:", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--check", action="store_true", help="Verify without network or writes")
    opt.add_argument("--download", action="store_true", help="Populate missing assets and verify")
    opt.add_argument("--configure-robots", action="store_true", help="Regenerate per-machine cuRobo paths after moving the checkout")
    parser.add_argument("--only", choices=SOURCES)
    parser.add_argument("--source", choices=("hf", "modelscope"), default="hf", help="SAM3 is always fetched from Hugging Face")
    parser.add_argument("--root", type=Path, default=REPO, help="Checkout where data resides")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.configure_robots:
        robots(root, "configure")
        return
    for name in ([args.only] if args.only else SOURCES):
        assets(name, root, args.source, args.download)
        if name == "robodojo":
            robots(root, "install" if args.download else "check")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ImportError) as exc:
        sys.exit(str(exc))
