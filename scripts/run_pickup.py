#!/usr/bin/env python3
"""Run one RoboDojo simulation with SAM3 and a local or loopback decision provider."""
import argparse
import contextlib
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess as sp
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

if __package__:
    from .pickup_progress import Progress, section
else:
    from pickup_progress import Progress, section

ROOT = Path(__file__).resolve().parents[1]
FAST = ROOT / "0_Fast-RUA"
H = FAST / "harness"
BENCH = ROOT / "3_benchmark/RoboDojo"
V = H / ".venvs"
XPL = BENCH / "XPolicyLab"
LINK = XPL / "policy/RuaHarness"
TARGET = H / "xpolicylab/RuaHarness"
DEFAULT_MODEL = "fast-rua-4b"
MODELS = {
    DEFAULT_MODEL: ROOT / "1_models/Fast-RUA-4B-SFT",
    "qwen3.5-4b": ROOT / "1_models/Qwen3.5-4B",
}
MODEL = MODELS[DEFAULT_MODEL]  # Legacy RoboLab launcher imports this constant.
SAM = H / "checkpoints/sam3.pt"
SIM = ROOT / "runtime/.venv-isaac"
HTTP = build_opener(ProxyHandler({}))


def add_model_argument(parser, *, allow_external=False):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", choices=MODELS, default=DEFAULT_MODEL,
                       help="Local BF16 decision model (default: %(default)s)")
    parser.add_argument("--adapter", type=Path, help="Local PEFT LoRA directory for managed inference")
    if allow_external:
        group.add_argument("--decision-model", help="Model served on loopback --model-port (Chat Completions)")
        parser.add_argument("--no-thinking", action="store_true",
                            help="Send reasoning_effort=none to a compatible --decision-model service")
        parser.add_argument("--decision-exchange", type=Path,
                            help="Start a one-episode local relay for --decision-model in a new directory")
        parser.add_argument("--decision-profile", choices=("guided", "lean"), default="guided")


def model_path(a):
    return MODELS[getattr(a, "model", DEFAULT_MODEL)]


def model_tag(a):
    if getattr(a, "decision_model", None):
        return "external_" + re.sub(r"[^A-Za-z0-9]+", "_", a.decision_model)[:48]
    tag = getattr(a, "model", DEFAULT_MODEL).replace("-", "_").replace(".", "_")
    return tag + "_lora" if getattr(a, "adapter", None) else tag


def check_weights(model):
    """Check the file index and payload lengths without loading weights into RAM."""
    index = model / "model.safetensors.index.json"
    single = model / "model.safetensors"
    expected = {}
    if not single.is_file() and index.is_file():
        try:
            mapping = json.loads(index.read_text())["weight_map"]
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("empty or invalid weight map")
            for key, name in mapping.items():
                if Path(name).name != name or not name.endswith(".safetensors"):
                    raise ValueError("invalid shard name")
                expected.setdefault(model / name, set()).add(key)
        except (TypeError, KeyError, ValueError) as exc:
            raise RuntimeError(f"Invalid weight index {index}: {exc}") from exc
    for path, keys in (expected or {single: set()}).items():
        if not path.is_file():
            raise RuntimeError(f"Missing model weights: {path}")
        try:
            with path.open("rb") as stream:
                length = int.from_bytes(stream.read(8), "little")
                if not 0 < length <= 100_000_000:
                    raise ValueError("invalid header length")
                tensors = json.loads(stream.read(length))
            tensors.pop("__metadata__", None)
            if not tensors or keys - tensors.keys():
                raise ValueError("missing tensors")
            end = max(t["data_offsets"][1] for t in tensors.values())
            if end + 8 + length != path.stat().st_size:
                raise ValueError("incomplete tensor data")
        except (TypeError, KeyError, ValueError, IndexError, AttributeError) as exc:
            raise RuntimeError(f"Invalid model weights {path}: {exc}") from exc


def preflight(a):
    if getattr(a, "local_instruction", False) and not a.managed_context:
        raise RuntimeError("--local-instruction requires --managed-context")
    external = getattr(a, "decision_model", None)
    exchange = getattr(a, "decision_exchange", None)
    if getattr(a, "no_thinking", False) and (not external or exchange):
        raise RuntimeError("--no-thinking is for a running --decision-model service. Local BF16 already disables thinking.")
    if (external is not None or getattr(a, "decision_profile", "guided") != "guided") and not a.managed_context:
        raise RuntimeError("External decisions and lean mode require --managed-context")
    if external is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}", external) or "://" in external:
            raise RuntimeError("Supply a model identifier, not a URL")
        if getattr(a, "adapter", None):
            raise RuntimeError("External decisions cannot use a local --adapter")
    if exchange:
        if not external or exchange.exists() or not exchange.parent.is_dir():
            raise RuntimeError("--decision-exchange needs --decision-model and a new directory in an existing parent")
        a.decision_exchange = exchange.resolve()
    model = None if external else model_path(a)
    if model:
        check_weights(model)
    if getattr(a, "adapter", None):
        if not a.managed_context:
            raise RuntimeError("--adapter requires --managed-context")
        a.adapter = a.adapter.resolve()
        config = json.loads((a.adapter / "adapter_config.json").read_text())
        if config.get("peft_type") != "LORA" or Path(config.get("base_model_name_or_path", "")).resolve() != model.resolve():
            raise RuntimeError(f"LoRA adapter does not match {model}: {a.adapter}")
        if not (a.adapter / "adapter_model.safetensors").is_file():
            raise RuntimeError(f"Missing adapter weights in {a.adapter}")
    paths = [
        V / "sam3/bin/python", V / "robodojo-policy/bin/python",
        V / "sam3-src/sam3/model_builder.py", SIM / "bin/python", ROOT / "runtime/activate.sh",
        XPL / "setup_policy_server.py", BENCH / "third_party/IsaacLab/source/isaaclab/setup.py",
        BENCH / "third_party/curobo/pyproject.toml", TARGET / "model.py",
        SAM,
        BENCH / f"Assets/Eval_Layout/RoboDojo/arx_x5/{a.seed}/{a.task}_{a.layout}.json",
        BENCH / "Assets/Robots/x5/curobo.yml",
    ]
    if model:
        paths[:0] = [V / "model-server/bin/python", model / "config.json", model / "tokenizer.json",
                     model / "tokenizer_config.json", model / "chat_template.jinja"]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise RuntimeError("Missing required files:\n" + "\n".join(missing))
    if str(BENCH / "Assets/Robots/x5") not in paths[-1].read_text():
        raise RuntimeError("Robot paths changed. Run python3 scripts/fetch_assets.py --configure-robots")
    if (LINK.is_symlink() or LINK.exists()) and LINK.resolve() != TARGET.resolve():
        raise RuntimeError(f"Refusing to replace existing adapter at {LINK}")
    if a.model_port == a.sam3_port:
        raise RuntimeError("Choose different service ports.")
    for port in (a.model_port, a.sam3_port):
        if port == a.model_port and external and not exchange:
            with socket.create_connection(("127.0.0.1", port), timeout=3):
                continue
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
    accepted = SIM / "lib/python3.11/site-packages/isaacsim/kit/EULA_ACCEPTED"
    if not a.services_only and not accepted.is_file() and os.getenv("OMNI_KIT_ACCEPT_EULA") != "YES":
        raise RuntimeError("Review the Isaac Sim EULA first. See README for the opt-in step.")
    if not (a.check or a.services_only or a.headless or os.getenv("DISPLAY")):
        raise RuntimeError("未检测到桌面显示器。请在图形桌面的终端运行，或加 --headless 使用无窗口模式。")
    print(f"[检查通过] {a.task}  ·  种子 {a.seed}  ·  布局 {a.layout}  ·  {external or model.name}", flush=True)


def stop(proc):
    if proc.poll() is not None:
        return
    for sig, timeout in [(signal.SIGTERM, 15), (signal.SIGKILL, 5)]:
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=timeout)
            return
        except ProcessLookupError:
            return
        except sp.TimeoutExpired:
            continue


@contextlib.contextmanager
def local_services(a, out, *, model_env=None, sam3_args=()):
    """Share the same local inference configuration with multi-layout evaluations."""
    if not LINK.exists():
        LINK.symlink_to(os.path.relpath(TARGET, LINK.parent), target_is_directory=True)
    section("启动模型服务")
    print("[运行目录]", out, flush=True)
    external = getattr(a, "decision_model", None)
    exchange = getattr(a, "decision_exchange", None)
    model = external or model_path(a)
    label_model = external or model.name
    print(f"[决策模型] {label_model}  ·  {getattr(a, 'decision_profile', 'guided')}", flush=True)
    adapter = getattr(a, "adapter", None)
    if adapter:
        print(f"[LoRA] {adapter}", flush=True)
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("RUA_HARNESS_") or key.lower() in {
            "pythonpath", "pythonhome", "virtual_env", "openai_api_key", "hf_token",
            "hugging_face_hub_token", "all_proxy", "http_proxy", "https_proxy",
        }:
            del env[key]
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", RUA_HARNESS_ENV=str(ROOT / "scripts/env.sh"),
               RUA_HARNESS_RESULT_DIR=str(out / "results"), ROBODOJO_RUN_ID=out.name,
               MODEL_PATH=str(model), RUA_HARNESS_MODEL=str(model),
               HEADLESS="1" if a.headless else "0", LIVESTREAM="0",
               MODEL_PORT=str(a.model_port), SAM3_PORT=str(a.sam3_port),
               TMPDIR=str(out / "tmp"), NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    server = ["-m", "transformers.cli.transformers"]
    if getattr(a, "managed_context", False):
        server = [str(H / "services/managed_serve.py")]
        env["RUA_HARNESS_MANAGED_CONTEXT"] = "1"
        env["RUA_HARNESS_DECISION_PROFILE"] = getattr(a, "decision_profile", "guided")
        if getattr(a, "no_thinking", False):
            env["RUA_HARNESS_REASONING_EFFORT"] = "none"
        if getattr(a, "local_instruction", False):
            print("[本地诊断] 同时使用当局短指令和详细说明，本局不可作为 Agent 赛道成绩。", flush=True)
            env["RUA_HARNESS_LOCAL_INSTRUCTION"] = "1"
        if not external:
            env["RUA_HARNESS_LOCAL_TOOL_CONFIG"] = sp.check_output(
                [str(V / "model-server/bin/python"), "-IB", str(H / "services/function_generation.py"),
                 str(model)], text=True, timeout=30).strip()
        # Use the batched runner's cache settings to leave room for optional pose scoring.
        if not sam3_args:
            sam3_args = ("--cache-images", "8", "--slack-mb", "64")
        if model_env is None:
            model_env = {"PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.35,expandable_segments:True"}
    (out / "tmp").mkdir()
    services = [
        ("sam3", a.sam3_port, [str(H / "services/sam3_server.py"), "--port", str(a.sam3_port),
         "--checkpoint", str(SAM), *sam3_args]),
    ]
    if exchange:
        services.insert(0, ("decision-relay", a.model_port, [str(ROOT / "scripts/decision_relay.py"),
                                                            str(exchange), "--port", str(a.model_port)]))
    elif not external:
        services.insert(0, ("model-server", a.model_port, [*server, "serve",
            str(model), "--host", "127.0.0.1", "--port", str(a.model_port), "--device", "cuda:0",
            "--dtype", "bfloat16", "--attn-implementation", "sdpa", "--reasoning", "off"]))
    with contextlib.ExitStack() as stack:
        running = []
        for label, port, args in services:
            logfile = out / (label + ".log")
            log = stack.enter_context(logfile.open("w"))
            service_env = {**env, "CUDA_VISIBLE_DEVICES": str(a.gpu)}
            if label == "model-server" and model_env:
                service_env.update(model_env)
            if label == "model-server" and adapter:
                service_env["RUA_HARNESS_MODEL_ADAPTER"] = str(adapter)
                service_env["RUA_HARNESS_MODEL_ADAPTER_DEPS"] = str(ROOT / "sft_qwen35_4b/.smoke-deps")
            interpreter = sys.executable if label == "decision-relay" else str(V / label / "bin/python")
            proc = sp.Popen([interpreter, "-IB", *args], cwd=FAST,
                            env=service_env, start_new_session=True,
                            stdout=log, stderr=sp.STDOUT, stdin=sp.DEVNULL)
            stack.callback(stop, proc)
            running.append((proc, port, logfile, label))
        deadline = time.monotonic() + 600
        for proc, port, logfile, label in running:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Service exited. See {logfile}")
                try:
                    with HTTP.open(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                        if resp.status == 200:
                            service = "SAM3" if label == "sam3" else label_model
                            print(f"[就绪] {service}  ·  127.0.0.1:{port}", flush=True)
                            break
                except (URLError, OSError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"Startup timed out. See {logfile}")
        yield env, running


def main(a):
    preflight(a)
    if a.check:
        return
    name = f"{model_tag(a)}_{a.task}_s{a.seed}_l{a.layout}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    out = FAST / "runs" / name
    out.mkdir(parents=True)
    with local_services(a, out) as (env, running), contextlib.ExitStack() as stack:
        if a.services_only:
            return
        section("启动 Isaac Sim")
        mode = "无窗口模式" if a.headless else "窗口模式"
        print(f"[仿真] {mode}，正在加载场景和相机…", flush=True)
        if getattr(a, "record_trajectory", False):
            env["RUA_HARNESS_TRAJECTORY_PATH"] = str(out / "trajectory.h5")
            print("[录像] 保存逐步相机观测至", env["RUA_HARNESS_TRAJECTORY_PATH"], flush=True)
        progress = Progress(out / "results")
        episode = sp.Popen(["bash", str(H / "scripts/run_one.sh"), a.task, str(a.seed), str(a.layout),
                            str(a.gpu), "1", name], cwd=FAST, env=env, start_new_session=True)
        stack.callback(stop, episode)
        while episode.poll() is None:
            progress.update()
            for proc, _, logfile, _ in running:
                if proc.poll() is not None:
                    raise RuntimeError(f"Service exited. See {logfile}")
            time.sleep(0.1)
        progress.update()
        if episode.returncode != 0:
            raise RuntimeError(f"RoboDojo failed. See {H / 'logs' / (name + '.log')}")
    files = list((out / "results").glob("*/result.json"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one recorded episode, found {len(files)}. See {H/'logs'/(name+'.log')}")
    result = json.loads(files[0].read_text())
    if result.get("end") in {"error", "gateway_error"}:
        raise RuntimeError(f"Episode ended with {result['end']}. See {files[0]}")
    section("任务成功" if result.get("success") is True else "任务未成功")
    keys = ("task", "seed", "layout", "success", "step", "turns", "seconds", "errors")
    print(json.dumps({k:result.get(k) for k in keys}, indent=2))
    print("[结果文件]", files[0])
    if (result.get("task"), result.get("seed"), result.get("layout")) != (a.task, a.seed, a.layout):
        raise RuntimeError("Unexpected episode ID.")
    if result.get("success") is not True:
        raise SystemExit(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    add_model_argument(ap, allow_external=True)
    ap.add_argument("--check", action="store_true", help="Check local paths and ports, then exit")
    ap.add_argument("--services-only", action="store_true", help="Load both models, probe health and exit")
    ap.add_argument("--record-trajectory", action="store_true",
                    help="Save synchronized camera frames and actions to trajectory.h5")
    ap.add_argument("--headless", action="store_true", help="无窗口运行 Isaac Sim（默认打开仿真窗口）")
    ap.add_argument("--task", default="general_pickup")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", type=int, default=10)
    ap.add_argument("--managed-context", action="store_true",
                       help="Enable the shared RGB agent prompt, context manager and geometry tools")
    ap.add_argument("--local-instruction", action="store_true",
                    help="仅用于本地诊断，额外传递当局短指令。不可用于 Agent 打榜")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model-port", type=int, default=18080)
    ap.add_argument("--sam3-port", type=int, default=18300)
    a = ap.parse_args()
    if not a.task.replace("_","").isalnum() or min(a.seed,a.layout,a.gpu)<0:
        ap.error("Use an alphanumeric task name and nonnegative IDs.")
    if not all(1 <= p <= 65535 for p in (a.model_port,a.sam3_port)):
        ap.error("Invalid port.")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main(a)
    except (OSError, RuntimeError) as exc:
        sys.exit(str(exc))
