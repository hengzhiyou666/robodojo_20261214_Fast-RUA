"""One cold, local RoboLab episode, isolated in a transient user service."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import socket
import subprocess as sp
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

BASE = Path(__file__).resolve().parents[1]
FAST = BASE.parent / '0_Fast-RUA'
H = FAST / 'harness'
V = H / '.venvs'
MODEL = BASE.parent / '1_models/Fast-RUA-4B-SFT'
HTTP = build_opener(ProxyHandler({}))


def stop(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=12)
    except sp.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def run(task, out):
    # The desktop may delegate only memory and pids to user services.
    # Bound CPU affinity as well, so a missing CFS quota cannot saturate every core.
    cores = sorted(os.sched_getaffinity(0))
    if len(cores) > 4:
        os.sched_setaffinity(0, cores[2:2+min(12, len(cores)-2)])
    os.chdir(BASE)
    (out / 'tmp').mkdir()
    with (out / 'console.log').open('a') as console:
        for fd in (1, 2):
            os.dup2(console.fileno(), fd)
    env = {k: v for k, v in os.environ.items() if not k.startswith(('RUA_HARNESS_', 'ROBODOJO_'))
           and not k.lower().endswith(('_proxy', '_key', '_token', '_secret'))}
    env.update(TMPDIR=str(out / 'tmp'), NO_PROXY='*', no_proxy='*', HEADLESS='1', LIVESTREAM='0',
               ROBOLAB_FAST_RUA_ROOT=str(FAST), ROBOLAB_RENDER_GPU='0', CUDA_VISIBLE_DEVICES='0')
    # Deliberately use separate ports from the interactive RoboDojo launcher.
    jobs = [
        ('model-server', 18480, [str(BASE / 'bin/serve_4b.py'), 'serve', str(MODEL), '--host', '127.0.0.1',
                                '--port', '18480', '--device', 'cuda:0', '--dtype', 'bfloat16',
                                '--attn-implementation', 'sdpa', '--reasoning', 'off']),
        ('sam3', 18430, [str(H / 'services/sam3_server.py'), '--port', '18430',
                         '--checkpoint', str(H / 'checkpoints/sam3.pt'), '--cache-images', '8', '--slack-mb', '64'])]
    for _, port, _ in jobs:
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', port))
    print('starting', task, time.strftime('%FT%T'), flush=True)
    with ExitStack() as stack:
        services = []
        for name, port, args in jobs:
            log = stack.enter_context((out / (name + '.log')).open('w'))
            service_env = env.copy()
            if name == 'model-server':
                service_env.update(PYTORCH_ALLOC_CONF='garbage_collection_threshold:0.35,expandable_segments:True',
                                   ROBOLAB_SERVICE_SEED='0', ROBOLAB_DELTA_SEGMENT='8192')
            p = sp.Popen([str(V / name / 'bin/python'), '-IB', *args], env=service_env, cwd=FAST,
                         stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT)
            services.append((p, name))
            stack.callback(stop, p)
            deadline = time.monotonic() + 360
            while p.poll() is None and time.monotonic() < deadline:
                try:
                    with HTTP.open(f'http://127.0.0.1:{port}/health', timeout=3) as response:
                        if response.status == 200:
                            print('ready', name, time.strftime('%FT%T'), flush=True)
                            break
                except (URLError, OSError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f'{name} failed to start')
        env.update(PYTHONPATH=str(H / 'src'), RUA_HARNESS_PYTHON=str(BASE / 'envs/agent/bin/python'),
                   OPENAI_API_KEY='local-eval')
        args = [env['RUA_HARNESS_PYTHON'], '-Bu', '-m', 'rua_harness.benches.run', '--bench', 'robolab',
                '--task', task, '--seed', '0', '--camera-layout', 'left', '--wrist-rotate-180',
                '--python', str(BASE / 'bin/sim-120.sh'), '--egl', '0', '--out', str(out)]
        for value in ('api=openai', 'api_base=http://127.0.0.1:18480/v1', 'model=' + str(MODEL),
                      'sam3_url=http://127.0.0.1:18430', 'api_key_file=', 'api_proxy=', 'script=',
                      'skills=false', 'responses=false', 'stream=false', 'reasoning_effort=', 'depth=true',
                      'max_turns=60', 'budget_s=1800', 'images_max=20', 'images_low=14', 'max_tokens=8192'):
            args.extend(['--set', value])
        (out / 'argv.json').write_text(json.dumps(args, indent=2))
        agent = sp.Popen(args, env=env, cwd=BASE, stdin=sp.DEVNULL)
        stack.callback(stop, agent)
        while agent.poll() is None:
            for p, name in services:
                if p.poll() is not None:
                    raise RuntimeError(f'{name} stopped before the episode finished')
            time.sleep(1)
        print('harness return code', agent.returncode, flush=True)
        if agent.returncode not in (0, 2):
            raise RuntimeError(f'harness failed with return code {agent.returncode}')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run(sys.argv[1], Path(sys.argv[2]).resolve())
