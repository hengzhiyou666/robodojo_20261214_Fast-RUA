"""Audit all referenced USD layers, texture files and remote material aliases offline."""
import ast
import hashlib
import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, unquote

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
FAST = ROOT / "0_Fast-RUA"
RUN = BASE / "robolab_runtime"
REPO = RUN / "RoboLab"
LOGS = BASE / "logs"
LOGS.mkdir(exist_ok=True)
sys.path.insert(0, str(BASE / "tmp/reader"))
from pxr import UsdUtils
spec = importlib.util.spec_from_file_location("fetch_lfs", BASE / "bin/fetch-lfs.py")
lfs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lfs)
inventory = lfs.inventory()
checks = {p: sha for sha, p in (line.split(None, 1) for line in
          (FAST / "scripts/install/sim/robolab/remote_assets.sha256").read_text().splitlines())}
remote = RUN / "omni_content"
config = (RUN / "omni_config/omniverse.toml").read_text()
kit = BASE / "envs/robolab/lib/python3.11/site-packages/isaacsim/kit/mdl/core/Base"
tasks = json.loads((FAST / "src/fast_rua/envs/rua_harness/configs/robolab_val.json").read_text())["env"]["task"]
assert len(tasks) == len(set(tasks)) == 120
scenes = {}
for src in (REPO / "robolab/tasks/benchmark").glob("*.py"):
    for c in ast.parse(src.read_text()).body:
        if isinstance(c, ast.ClassDef) and c.name in tasks:
            for item in c.body:
                if isinstance(item, ast.Assign) and ast.unparse(item.targets[0]) == "scene":
                    scenes[c.name] = ast.literal_eval(item.value.args[0])
assert set(scenes) == set(tasks)

@lru_cache(None)
def inspect(path):
    if not path.is_file():
        return None
    if path.is_relative_to(REPO):
        rel = str(path.relative_to(REPO))
        if rel in inventory and not lfs.valid(path, *inventory[rel]):
            return None
    elif path.is_relative_to(remote):
        rel = str(path.relative_to(remote))
        if rel not in checks or hashlib.sha256(path.read_bytes()).hexdigest() != checks[rel]:
            return None
    else:
        raise ValueError(path)
    if path.suffix in (".usda", ".usd", ".usdc"):
        refs = [s for group in UsdUtils.ExtractExternalReferences(str(path)) for s in group]
    elif path.suffix == ".mdl":
        refs = re.findall(r'texture_2d\(\s*"([^"]+)"', path.read_text())
    else:
        return []
    paths = []
    for ref in set(refs):
        if not ref or ref.startswith('#'):
            continue
        if ref.startswith(('http:', 'https:', 'omniverse:')):
            bits = urlsplit(ref)
            bucket = bits.netloc.split('.')[0]
            prefix = f'"{bits.scheme}://{bits.netloc}/" = "{(remote / bucket).as_uri()}/"'
            if prefix not in config:
                raise ValueError('Missing local mapping for ' + ref)
            paths.append(remote / bucket / unquote(bits.path).lstrip('/'))
        elif ref == "gltf/pbr.mdl" and (kit.parent / "mdl/gltf/pbr.mdl").is_file():
            continue
        elif ref == "OmniPBR.mdl" and (kit / ref).is_file():
            continue
        else:
            paths.append((path.parent / ref).resolve())
    return paths

def audit(name):
    remaining = [REPO / "assets" / p for p in ["scenes/" + name, "robots/franka_robotiq_2f_85_flattened.usd",
                                              "backgrounds/default/home_office.exr"]]
    visited, missing = set(), []
    while remaining:
        p = remaining.pop()
        if p in visited:
            continue
        visited.add(p)
        refs = inspect(p)
        if refs is None:
            missing.append(str(p.relative_to(RUN)))
        else:
            remaining.extend(refs)
    return dict(paths=len(visited), missing=sorted(missing))

report = {s: audit(s) for s in dict.fromkeys(scenes[t] for t in tasks)}
ready = [t for t in tasks if not report[scenes[t]]["missing"]]
data = dict(ready=ready, task_scenes=scenes, scenes=report)
out = LOGS / "scene-status.json"
tmp = out.with_suffix(".json.part")
tmp.write_text(json.dumps(data, indent=2) + '\n')
tmp.replace(out)
print(len(ready), "tasks ready,", sum(not r["missing"] for r in report.values()), "scenes ready")
for t in tasks[:3]:
    print(t, report[scenes[t]]["missing"][:4])
