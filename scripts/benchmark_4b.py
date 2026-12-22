#!/usr/bin/env python3
"""Run separate RoboDojo trials with the same local settings as run_pickup.py."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__:
    from .run_pickup import BENCH, FAST, H, add_model_argument, local_services, model_tag, preflight, stop
else:
    from run_pickup import BENCH, FAST, H, add_model_argument, local_services, model_tag, preflight, stop

TASKS = ("general_pickup", "stack_blocks_by_language", "stack_blocks", "stack_bowls",
         "swap_blocks", "cover_blocks")
LAYOUTS = tuple(range(10, 20))
LAYOUT_ROOT = BENCH / "Assets/Eval_Layout/RoboDojo/arx_x5"


def available_ram():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024**2
    raise RuntimeError("Cannot measure available system RAM")


def wait_for_ram():
    # On the 32 GB machine, leave room for the desktop before starting a new trial.
    while (ram := available_ram()) < 18:
        print(f"[等待] 可用系统内存 {ram:.1f} GiB，等到至少 18 GiB 再启动", flush=True)
        time.sleep(30)
    print(f"[资源] 系统可用内存 {ram:.1f} GiB", flush=True)


def plan_for(task, seed, layouts):
    """Select the first occurrence of each official scene, preserving input order."""
    folder = LAYOUT_ROOT / str(seed)
    infos = []
    seen = set()
    for layout in layouts:
        data = (folder / f"{task}_{layout}.json").read_bytes()
        canonical = json.dumps(json.loads(data), sort_keys=True)
        if canonical not in seen:
            seen.add(canonical)
            infos.append({"layout": layout, "sha256": hashlib.sha256(data).hexdigest()})
    return infos


def wait_for_release(gpu, pids):
    """Wait for our compute contexts to disappear without touching other users' processes."""
    deadline = time.monotonic() + 90
    while True:
        listing = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True)
        active = {int(x.strip()) for x in listing.splitlines() if x.strip().isdigit()}
        if not active.intersection(pids):
            free = subprocess.check_output(
                ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader"],
                text=True).strip()
            print(f"[清理完成] 本场 GPU 进程已退出，可用显存 {free}", flush=True)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Still waiting for GPU processes {active.intersection(pids)}")
        time.sleep(1)


def run_task(a, task, layout, out, env, services, pids):
    name = f"{out.name}_{task}"
    result_dir = out / task
    result_dir.mkdir()
    cmd = ["bash", str(H / "scripts/run_one.sh"), task, str(a.seed), str(layout), str(a.gpu), "1", name]
    trial = subprocess.Popen(cmd, env={**env, "RUA_HARNESS_RESULT_DIR": str(result_dir),
                                     "ROBODOJO_RUN_ID": name}, cwd=FAST, start_new_session=True)
    try:
        while trial.poll() is None:
            for proc, _, logfile, _ in services:
                if proc.poll() is not None:
                    raise RuntimeError(f"Service exited. See {logfile}")
            # Record the simulator PID even though several launch scripts wrap it.
            for child in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    pid = int(child.parent.name)
                    if os.getpgid(pid) == trial.pid and b"src/eval_client/main.py" in child.read_bytes():
                        pids.add(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
            time.sleep(2)
    finally:
        stop(trial)
    if trial.returncode:
        raise RuntimeError(f"Simulator exited with {trial.returncode}. See {H/'logs'/(name+'.log')}")
    [path] = result_dir.glob("*/result.json")
    r = json.loads(path.read_text())
    if (r["task"], r["seed"], r["layout"]) != (task, a.seed, layout):
        raise RuntimeError(f"Unexpected trial in {path}")
    native = BENCH / "eval_result/RoboDojo" / task / "RuaHarness/arx_x5"
    [verdict_file] = native.glob(f"*/{name}/_result.json")
    [verdict] = json.loads(verdict_file.read_text())["details"].values()
    if (verdict["layout_id"], verdict["success"]) != (layout, r["success"]):
        raise RuntimeError(f"RoboDojo and RuaHarness disagree. See {verdict_file}")
    print(f"{datetime.now():%F %T}  {task}  layout={layout}  success={r['success']}  "
          f"steps={r['step']}  turns={r['turns']}  seconds={r['seconds']}  end={r['end']}", flush=True)
    return r["success"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_argument(parser)
    parser.add_argument("--tasks", choices=(*TASKS, "hang_mugs"), nargs="+", default=TASKS)
    parser.add_argument("--layouts", nargs="+", type=int, default=LAYOUTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--managed-context", action="store_true",
                       help="Enable the shared RGB agent prompt, context manager and geometry tools")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model-port", type=int, default=18080)
    parser.add_argument("--sam3-port", type=int, default=18300)
    parser.add_argument("--check", action="store_true")
    parser.set_defaults(headless=True, services_only=False)
    a = parser.parse_args()
    if len(set(a.tasks)) != len(a.tasks) or len(set(a.layouts)) != len(a.layouts):
        parser.error("Use distinct tasks and layout IDs")
    if min(a.seed, a.gpu, *a.layouts) < 0 or not all(1 <= i <= 65535 for i in (a.model_port, a.sam3_port)):
        parser.error("Use nonnegative IDs and valid ports")
    a.task, a.layout = a.tasks[0], a.layouts[0]
    preflight(a)
    plan = {t: plan_for(t, a.seed, a.layouts) for t in a.tasks}
    for task, scenes in plan.items():
        print(f"{task}: {[s['layout'] for s in scenes]}", flush=True)
    if a.check:
        return
    for task, scenes in plan.items():
        wins = 0
        for scene in scenes:
            wait_for_ram()
            out = FAST / "runs" / f"sweep4b_{model_tag(a)}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
            out.mkdir(parents=True)
            (out / "plan.json").write_text(json.dumps({"model": a.model, "seed": a.seed,
                                                       "adapter": str(a.adapter) if a.adapter else None,
                                                       "tasks": {task: [scene]}}, indent=2))
            model_env = {"PYTORCH_ALLOC_CONF": "garbage_collection_threshold:0.35,expandable_segments:True"}
            with local_services(a, out, model_env=model_env,
                                sam3_args=("--cache-images", "8", "--slack-mb", "64")) as (env, services):
                pids = {proc.pid for proc, *_ in services}
                wins += int(run_task(a, task, scene["layout"], out, env, services, pids))
            wait_for_release(a.gpu, pids)
        print(f"{task}  {wins}/{len(scenes)}  ({wins / len(scenes):.1%})", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    main()
