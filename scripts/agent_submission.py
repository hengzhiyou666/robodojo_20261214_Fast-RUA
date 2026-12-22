#!/usr/bin/env python3
"""Freeze, verify and serve one managed RGB policy. No simulator or task inputs."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
from runpy import run_path
import signal
import socket
import subprocess as sp
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_pickup as launch

PROFILE = launch.TARGET / "deploy.agent.yml"
POLICY = launch.V / "robodojo-policy/bin/python"
MODEL_SERVER = launch.V / "model-server/bin/python"
VISIONS = ("full", "sam3")
sys.path[:0] = list(map(str, (launch.H / "src", launch.TARGET.parent, launch.BENCH, launch.XPL)))


def require(valid, reason):
    if not valid:
        raise RuntimeError(reason)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    require(path.is_file(), f"Missing deployment file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def profile():
    import yaml
    cfg = yaml.safe_load(PROFILE.read_text())
    required = dict(policy_name="RuaHarness", protocol="ws", env_cfg_type="arx_x5",
                    action_type="joint", eval_batch=False, managed_context=True, official_detail_only=True,
                    depth=False, skills=False, ladder=False, script="", model="",
                    api="openai", stream=False, responses=False, history_reasoning=False)
    for k, value in required.items():
        require(type(cfg.get(k)) is type(value) and cfg[k] == value, f"Invalid deployment setting: {k}")
    return cfg


def strict_model(cfg):
    from RuaHarness.model import Model

    class ManagedModel(Model):
        def update_obs(self, obs):
            # A legacy client would otherwise have its extra fields silently stripped.
            info = obs.get("additional_info", {})
            status = info.get("rua_harness", {})
            require(set(info) == {"rua_harness"} and set(status) == {"pictures_behind"}
                    and status["pictures_behind"] in (0, 1),
                    "Client must use deploy.agent.yml or RUA_HARNESS_MANAGED_CONTEXT=1")
            return super().update_obs(obs)

    return ManagedModel(cfg)


def check_policy(cfg):
    """Exercise both adapters with synthetic data, without starting a decision thread."""
    from RuaHarness.deploy import policy_input as client
    from rua_harness.runtime.card import system_prompt
    from rua_harness.runtime.context_manager import ContextManager
    from rua_harness.runtime.episode import Settings
    from client_server.ws.model_server import PolicyServer
    require(client.managed_context_enabled(cfg) and Settings.from_config(cfg).managed_context,
            "Both endpoints must enable managed context")
    ContextManager(cfg["context_window"], cfg["max_tokens"], cfg["context_keep_turns"])
    require(system_prompt("managed").strip(), "Missing managed prompt")
    model = strict_model(cfg)
    peer = strict_model(cfg)
    require(model.host.managed_context and PolicyServer(model).model is model, "Invalid policy adapter")
    raw = {"extra_info": {"detailed_instruction": "Move the part.", "ignored": 1},
           "instruction": "ignored", "vision": {"cam_head": {"color": "rgb", "depth": 1}},
           "state": {"ignored": 1}, "additional_info": {"ignored": 1}}
    frame = client.wire_observation(raw, pictures_behind=0)
    require(frame == {"extra_info": {"detailed_instruction": "Move the part."}, "state": {},
                      "vision": {"cam_head": {"color": "rgb"}},
                      "additional_info": {"rua_harness": {"pictures_behind": 0}}},
            "Client observation allowlist failed")
    model.host.debug = True
    model.update_obs({**raw, "additional_info": frame["additional_info"]})
    clean = model.host.last_obs
    require(clean["instruction"] == "Move the part." and clean["vision"] == frame["vision"]
            and not clean["state"] and "extra_info" not in clean, "Policy observation allowlist failed")
    old = model.host.bridge
    model.reset()
    require(model.host.bridge is not old and peer.host.bridge is not model.host.bridge
            and not model.host.last_obs and not peer.host.last_obs, "Episode isolation failed")


def tool_contract(path):
    from rua_harness.runtime.episode import TOOLS
    from rua_harness.runtime.managed_actions import ManagedActions
    from rua_harness.xpl.object_tools import ObjectTools
    schemas = ObjectTools.schemas() + TOOLS
    names = [s["function"]["name"] for s in schemas]
    generation = json.loads(sp.check_output(
        [MODEL_SERVER, "-IB", launch.H / "services/function_generation.py", path],
        text=True, timeout=30))
    require(len(names) == len(set(names)) and set(generation["_tool_prefixes"]) == set(names)
            and generation["do_sample"] is False, "Policy and tokenizer tool contracts disagree")
    menus = []
    for carries in ({}, {"right": True}):
        session = SimpleNamespace(instruction="Move the part.", host=SimpleNamespace(_things=lambda: []),
                                  manipulation=SimpleNamespace(carries=carries))
        menu = ManagedActions(session, None, {}, lambda *_: None).tools(TOOLS)
        available = {s["function"]["name"] for s in menu}
        require(available <= set(names) and ("place_object" in available) == bool(carries),
                "Invalid state-dependent tool menu")
        menus.append(menu)
    return dict(names=sorted(names), schema_sha256=fingerprint([schemas, *menus]),
                generation_sha256=fingerprint(generation))


def vision_assets(mode):
    from rua_harness.vision.pinch_proposals import BACKGROUND_COLLISION_ENV

    require(mode in VISIONS, "Unknown vision profile")
    env = dict(RUA_GRASPGENX_ROOT="", RUA_DA3_ROOT="", RUA_DA3_PYTHON="")
    background = os.getenv(BACKGROUND_COLLISION_ENV, "0")
    require(background in ("0", "1"), f"{BACKGROUND_COLLISION_ENV} must be 0 or 1")
    env[BACKGROUND_COLLISION_ENV] = background
    assets = {"sam3": launch.SAM, "sam3_builder": launch.V / "sam3-src/sam3/model_builder.py"}
    if mode == "sam3":
        return env, assets
    root = os.getenv("RUA_GRASPGENX_ROOT")
    if root is None:
        root = (launch.ROOT / "runtime/graspgenx-root.txt").read_text().strip()
    require(root, "Full vision requires RUA_GRASPGENX_ROOT. Refusing silent fallback.")
    root = Path(root).expanduser().resolve(strict=True)
    da = Path(os.getenv("RUA_DA3_ROOT") or root).expanduser().resolve(strict=True)
    python = Path(os.getenv("RUA_DA3_PYTHON") or launch.SIM / "bin/python").expanduser().absolute()
    env.update(RUA_GRASPGENX_ROOT=str(root), RUA_DA3_ROOT=str(da), RUA_DA3_PYTHON=str(python))
    gg = root / "5_references/GraspGenX"
    x5 = gg / "ext/gripper_descriptions/gripper_descriptions/assets/x_grippers/arx_x5"
    require((da / ".venv-da3/lib/python3.11/site-packages").is_dir(), "Missing DA3 dependencies")
    assets.update(da3=da / "1_models/DA3-BASE/model.safetensors",
                  da3_api=da / "5_references/Depth-Anything-3/src/depth_anything_3/api.py",
                  da3_python=python, generator=root / "2_harness/rgb_agent/grasp/generator.py",
                  scene=root / "2_harness/rgb_agent/grasp/scene.py", mesh=x5 / "coll_mesh.obj",
                  gripper=x5 / "gripper.urdf", graspgenx=gg / "graspgenx/grasp_server.py",
                  torch_gg=gg / ".venv/lib/python3.11/site-packages/torch/__init__.py")
    for branch in ("gen", "dis"):
        folder = root / "1_models/GraspGenX/release" / branch
        weights = list(folder.glob("*.pth"))
        require(weights, f"Missing GraspGenX weights in {folder}")
        assets.update({f"{branch}/{p.name}": p for p in [folder / "config.yaml", *weights]})
    return env, assets


def anyplace_assets():
    enabled = os.getenv("RUA_ANYPLACE_ENABLED", "0")
    require(enabled in ("0", "1"), "RUA_ANYPLACE_ENABLED must be 0 or 1")
    env = {"RUA_ANYPLACE_ENABLED": enabled}
    if enabled == "0":
        return env, {}
    for suffix in ("ROOT", "CHECKPOINT", "PYTHON"):
        key = "RUA_ANYPLACE_" + suffix
        require(os.getenv(key, "").strip(), f"Missing {key}")
        env[key] = str(Path(os.environ[key]).expanduser().absolute())
    root = Path(env["RUA_ANYPLACE_ROOT"])
    package = root / "anyplace"
    require((package / "model/transformer/policy.py").is_file() and
            (package / "utils/anyplace/multistep_pose_regression_anyplace.py").is_file(),
            "Missing official AnyPlace source")
    worker = launch.H / "scripts/anyplace_worker.py"
    assets = {str(p.relative_to(root)): file_hash(p) for p in package.rglob("*.py")}
    assets["worker"] = file_hash(worker)
    assets["python"] = file_hash(Path(env["RUA_ANYPLACE_PYTHON"]))
    assets["checkpoint"] = file_hash(Path(env["RUA_ANYPLACE_CHECKPOINT"]))
    require(assets["checkpoint"] == run_path(str(worker))["CHECKPOINT_SHA256"],
            "Expected official AnyPlace multi-task checkpoint")
    return env, assets


def dependency_versions(vision):
    """Import each worker's dependencies offline, without loading models or using a GPU."""
    versions = {"policy": {pkg: metadata.version(pkg)
                           for pkg in ("numpy", "opencv-python-headless", "PyYAML", "websockets")}}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def probe(name, python, imports, packages, paths=()):
        code = ("import sys, json, importlib.metadata as m\n"
                "sys.path[:0] = sys.argv[1:]\n" + imports + "\n"
                f"print(json.dumps([sys.version.split()[0], *map(m.version, {packages!r})]))")
        result = sp.run([python, "-IB", "-c", code, *paths], text=True, capture_output=True,
                        timeout=90, env=env)
        require(result.returncode == 0, f"{name} dependencies: {result.stderr[-800:]}")
        versions[name] = dict(zip(["python", *packages], json.loads(result.stdout.splitlines()[-1])))

    probe("model", MODEL_SERVER, "from transformers.cli.serving import chat_completion",
          ["torch", "transformers", "tokenizers"])
    probe("sam3", launch.V / "sam3/bin/python",
          "from sam3.model_builder import build_sam3_image_model\n"
          "from sam3.model.sam3_image_processor import Sam3Processor", ["torch", "torchvision"])
    if vision["RUA_ANYPLACE_ENABLED"] == "1":
        probe("anyplace", vision["RUA_ANYPLACE_PYTHON"], "import torch, numpy, trimesh, meshcat",
              ["torch", "numpy", "trimesh", "meshcat"])
    if vision["RUA_GRASPGENX_ROOT"]:
        da = Path(vision["RUA_DA3_ROOT"])
        probe("da3", vision["RUA_DA3_PYTHON"],
              "from depth_anything_3.api import DepthAnything3\nfrom safetensors.torch import load_model",
              ["torch", "safetensors"], [da / "5_references/Depth-Anything-3/src",
                                         da / ".venv-da3/lib/python3.11/site-packages"])
        root = Path(vision["RUA_GRASPGENX_ROOT"])
        gg = root / "5_references/GraspGenX"
        env.update(GRASPGENX_CHECKPOINT_DIR=str(root / "1_models/GraspGenX"),
                   GRASPGENX_GRIPPER_CFG_DIR=str(gg / "ext/gripper_descriptions"))
        probe("graspgenx", POLICY,
              "from graspgenx.grasp_server import GraspGenXSampler\n"
              "from graspgenx.samplers import run_planner_on_object", ["torch", "scipy"],
              [gg, gg / ".venv/lib/python3.11/site-packages"])
    return versions


def manifest(model, vision):
    from rua_harness.vision.pinch_proposals import BACKGROUND_COLLISION_ENV

    require(model in launch.MODELS, "Unknown model")
    path = launch.MODELS[model]
    launch.check_weights(path)
    cfg = profile()
    check_policy(cfg)
    placement, anyplace = anyplace_assets()
    env, assets = vision_assets(vision)
    env.update(placement)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"):
        require((path / name).is_file(), f"Missing model file: {name}")
    require(any((path / name).is_file() for name in ("preprocessor_config.json", "processor_config.json")),
            "Missing model image processor")
    for python in (POLICY, MODEL_SERVER, launch.V / "sam3/bin/python"):
        require(os.access(python, os.X_OK), f"Missing Python: {python}")
    if launch.LINK.exists() or launch.LINK.is_symlink():
        require(launch.LINK.resolve() == launch.TARGET.resolve(), "Unexpected RuaHarness policy link")
    code = [Path(__file__).resolve(), launch.ROOT / "scripts/run_pickup.py", launch.ROOT / "scripts/env.sh",
            PROFILE, launch.TARGET / "deploy.py", launch.TARGET / "model.py",
            launch.XPL / "client_server/ws/model_server.py", launch.XPL / "utils/process_data.py",
            launch.H / "services/managed_serve.py", launch.H / "services/sam3_server.py",
            launch.H / "services/function_generation.py", *launch.H.glob("prompts/managed/*.md"),
            *launch.H.glob("src/rua_harness/**/*.py")]
    data = dict(version=1, model=model, vision=vision, anyplace=anyplace, tools=tool_contract(path),
                grasp_background_collision=env[BACKGROUND_COLLISION_ENV],
                versions=dependency_versions(env),
                source={str(p.relative_to(launch.ROOT)): file_hash(p) for p in code},
                assets={k: file_hash(v) for k, v in assets.items()},
                checkpoint={p.name: file_hash(p) for p in path.iterdir()
                            if p.suffix in {".json", ".jinja", ".txt", ".safetensors"}})
    return data, env


def verify(expected, current):
    for key in expected.keys() | current.keys():
        if current.get(key) != expected.get(key):
            old, new = expected.get(key), current.get(key)
            changed = ([k for k in old.keys() | new.keys() if old.get(k) != new.get(k)]
                       if isinstance(old, dict) and isinstance(new, dict) else [])
            raise RuntimeError(f"Deployment drift: {key} {sorted(changed)}")
    require(expected == current, "Malformed deployment manifest")


async def supervise(server, running):
    serving = asyncio.create_task(server.serve_forever())
    try:
        while not serving.done():
            for proc, _, _, label in running:
                require(proc.poll() is None, f"Required service exited: {label}")
            await asyncio.wait([serving], timeout=1)
        await serving
    finally:
        if not serving.done():
            serving.cancel()
            await asyncio.gather(serving, return_exceptions=True)


def check_ports(a):
    require(len({a.port, a.model_port, a.sam3_port}) == 3, "Use three distinct ports per instance")
    for host, port in ((a.host, a.port), ("127.0.0.1", a.model_port), ("127.0.0.1", a.sam3_port)):
        require(0 < port < 65536, f"Invalid port: {port}")
        with socket.socket() as s:
            s.bind((host, port))


def serve(a, data, vision):
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from rua_harness.runtime.episode import Settings
    from rua_harness.vision.scene import Scene
    check_ports(a)
    a.managed_context = a.headless = True
    a.model = data["model"]
    directory = launch.FAST / "runs"
    directory.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=directory, prefix="agent-"))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with launch.local_services(a, out) as (env, running):
        require(fingerprint(json.loads(env["RUA_HARNESS_LOCAL_TOOL_CONFIG"])) ==
                data["tools"]["generation_sha256"], "Generation contract changed during startup")
        env.update(vision, RUA_HARNESS_PYTHON=str(POLICY), OPENAI_API_KEY="local-eval",
                   RUA_HARNESS_API_BASE=f"http://127.0.0.1:{a.model_port}/v1",
                   RUA_HARNESS_SAM3_URL=f"http://127.0.0.1:{a.sam3_port}",
                   CUDA_VISIBLE_DEVICES=str(a.gpu), EVAL_ENV_TYPE="sim")
        os.environ.clear()
        os.environ.update(env)
        if data["vision"] == "full":
            from rua_harness.vision.wrist_graspgen import _preflight
            root = Path(vision["RUA_GRASPGENX_ROOT"])
            gg = root / "5_references/GraspGenX"
            _preflight(root, gg, gg / ".venv/lib/python3.11/site-packages", POLICY)
        cfg = profile()
        settings = Settings.from_config(cfg)
        require(settings.model == str(launch.model_path(a)) and settings.managed_context,
                "Unexpected effective model or policy mode")
        Scene(settings.sam3_url, oblique_views=True)
        model = strict_model(cfg)
        print(f"Single managed client only, ws://{a.host}:{a.port}", flush=True)
        asyncio.run(supervise(PolicyServer(model, PolicyServerConfig(host=a.host, port=a.port)), running))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    freeze = subs.add_parser("freeze")
    freeze.add_argument("--model", choices=launch.MODELS, required=True)
    freeze.add_argument("--vision", choices=VISIONS, default="full")
    start = subs.add_parser("serve")
    start.add_argument("--host", default="127.0.0.1")
    start.add_argument("--port", type=int, default=18700)
    start.add_argument("--model-port", type=int, default=18080)
    start.add_argument("--sam3-port", type=int, default=18300)
    start.add_argument("--gpu", type=int, default=0)
    for sub in (freeze, subs.add_parser("check"), start):
        sub.add_argument("manifest", type=Path)
    args = parser.parse_args()
    # Match local_services' clean environment even when invoked from a development shell.
    for key in list(os.environ):
        if key.startswith("RUA_HARNESS_"):
            del os.environ[key]
    if args.action == "freeze":
        data, _ = manifest(args.model, args.vision)
        with args.manifest.open("x") as stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
    else:
        expected = json.loads(args.manifest.read_text())
        require(bool(expected["anyplace"]) == (os.getenv("RUA_ANYPLACE_ENABLED") == "1"),
                "AnyPlace opt-in differs from the frozen deployment")
        data, vision = manifest(expected["model"], expected["vision"])
        verify(expected, data)
    print(args.action, data["model"], data["vision"], fingerprint(data), flush=True)
    if args.action == "serve":
        serve(args, data, vision)


if __name__ == "__main__":
    try:
        if Path(sys.prefix) != POLICY.parents[1]:
            os.execv(POLICY, [str(POLICY), "-IB", str(Path(__file__).resolve()), *sys.argv[1:]])
        main()
    except (ImportError, RuntimeError, OSError, ValueError, KeyError, sp.SubprocessError) as exc:
        raise SystemExit(f"Agent deployment rejected: {exc}") from exc
