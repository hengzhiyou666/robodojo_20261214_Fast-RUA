"""Resume a one-seed 120-task evaluation, counting only valid, first judgments."""
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time
import traceback

BASE = Path(__file__).resolve().parents[1]
FAST = BASE.parent / '0_Fast-RUA'
RUN = BASE / 'runs/robolab120-4b-s0'
DONE, TRIES = RUN / 'completed', RUN / 'attempts'
UNIT = 'lab-4b-episode'
TASKS = json.loads((FAST / 'src/fast_rua/envs/rua_harness/configs/robolab_val.json').read_text())['env']['task']
assert len(set(TASKS)) == len(TASKS) == 120 and all(t.isidentifier() for t in TASKS)
LOGS = BASE / 'logs'
REPORT = BASE / 'review/sweep_report.py'
READY = set()
last_report = last_audit = 0
cpu_prev = None
invalid = 0
active = None


def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def note(*a):
    print(now(), *a, flush=True)


def write(f, data):
    tmp = f.with_name(f.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(f)


def read(f):
    return json.loads(f.read_text())


def sample():
    global cpu_prev
    ram = {row.split(':')[0]: int(row.split()[1])//1024 for row in Path('/proc/meminfo').read_text().splitlines()
           if row.startswith(('MemAvailable:', 'SwapFree:'))}
    m = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    cpu = (sum(m), m[3] + m[4])
    used = round(100 * (1 - (cpu[1] - cpu_prev[1]) / max(1, cpu[0] - cpu_prev[0])), 1) if cpu_prev else 0
    cpu_prev = cpu
    try:
        data = sp.check_output(['nvidia-smi', '-i', '0', '--query-gpu=memory.free,utilization.gpu,temperature.gpu',
                                '--format=csv,noheader,nounits'], text=True, timeout=7)
        free, gpu, temp = map(int, data.strip().split(','))
    except (ValueError, OSError, sp.SubprocessError):
        free = gpu = temp = -1
    return dict(updated=now(), ram_free_mib=ram['MemAvailable'], swap_free_mib=ram['SwapFree'],
                gpu_free_mib=free, cpu_percent=used, gpu_percent=gpu, temp_c=temp,
                disk_free_gib=round(shutil.disk_usage(BASE).free / 2**30, 1))


def update(m, state, message, task='', out='', force=False):
    global last_report
    write(RUN / 'status.json', dict(**m, state=state, message=message, task=task, out=str(out),
                                    ready=len(READY), invalid=invalid))
    if REPORT.is_file() and (force or time.monotonic() - last_report > 28):
        try:
            sp.run([sys.executable, '-B', str(REPORT)], check=True, timeout=16, stdout=sp.DEVNULL)
        except (OSError, sp.SubprocessError) as e:
            note('report', e)
        last_report = time.monotonic()


def available():
    global READY, last_audit
    if len(READY) < 120 and time.monotonic() - last_audit > 50:
        if (BASE/'tmp/reader/pxr').is_dir():
            sp.run([str(BASE / 'envs/robolab/bin/python'), '-IB', 'bin/check-scenes.py'],
                   cwd=BASE, check=True, stdout=sp.DEVNULL, timeout=180)
            READY = set(read(LOGS / 'scene-status.json')['ready'])
        else:
            # A full upstream installation needs no secondary USD reader.
            sp.run([sys.executable, '-B', 'bin/fetch-lfs.py', '--check'], cwd=BASE, check=True, stdout=sp.DEVNULL)
            sp.run(['sha256sum', '--quiet', '--check', str(FAST / 'scripts/install/sim/robolab/remote_assets.sha256')],
                   cwd=BASE / 'robolab_runtime/omni_content', check=True)
            READY = set(TASKS)
        last_audit = time.monotonic()
        note('verified scene dependencies', len(READY), '/120')
    return READY


def summary(task, out):
    files = list(out.glob(task + '_s0*/result.json'))
    if len(files) != 1:
        raise ValueError('no unique result')
    f = files[0]
    d = read(f)
    n = read(f.parent / 'native_result.json')
    status = n['status']
    if (d.get('task') != task or d.get('seed') != 0 or d.get('bench') != 'robolab'
        or not d.get('infrastructure_valid') or not status.get('infrastructure_valid') or not n.get('ok')
        or d['end'] not in {'episode_over', 'turn_limit', 'time_limit', 'finish', 'no_tool_call'}
        or d.get('server_returncode') != 0 or d['success'] is not status['success']
        or d['step'] != status['step'] or d['step_limit'] != status['horizon']
        or d.get('camera_layout') != 'left' or not d.get('wrist_rotate_180')
        or not d['settings']['depth'] or d.get('height_seed') is not None):
        raise ValueError('invalid infrastructure or inconsistent verdict: ' + str(d.get('end')))
    records = [json.loads(line.split('] ', 1)[1]) for line in (out / 'model-server.log').read_text(errors='replace').splitlines()
               if line.startswith('[robolab-4b] ') and '"event": "generation"' in line]
    if not records or not all((r['do_sample'], r['temperature'], r['top_p'], r['top_k'],
                               r['max_new_tokens'], r['enable_thinking']) == (True, 1., .95, 0, 8192, False)
                              for r in records):
        raise ValueError('sampling settings not verified')
    result = {k: d.get(k) for k in ['task', 'seed', 'success', 'step', 'step_limit', 'turns', 'seconds',
                                   'end', 'env_end_reason', 'infrastructure_valid', 'errors', 'tokens', 'instruction']}
    result.update(path=str(f), attempt=int(out.name), score=(n.get('subtask_infos') or [{}])[0].get('score'),
                  sampling=records[0], verified=now())
    return result


def collect(task, out, reason=''):
    global invalid
    if (DONE / (task + '.json')).is_file() or (out / 'invalid.json').is_file():
        return
    try:
        row = summary(task, out)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as e:
        invalid += 1
        write(out / 'invalid.json', dict(task=task, time=now(), reason=reason, validation=str(e)))
        note('infrastructure error', task, out.name, reason, e)
        return
    write(DONE / (task + '.json'), row)
    note('judged', task, row['success'], row['end'], row['step'], row['turns'], row['seconds'])


def stop_child():
    sp.run(['systemctl', '--user', 'stop', UNIT], timeout=40, check=False, stderr=sp.DEVNULL)


def execute(task, out):
    global active
    cmd = ['systemd-run', '--user', '--collect', '--wait', '--unit=' + UNIT,
           '--property=WorkingDirectory=' + str(BASE), '--property=BindsTo=lab-4b-120.service',
           '--property=MemoryAccounting=yes', '--property=MemoryHigh=17G', '--property=MemoryMax=20G',
           '--property=MemorySwapMax=2G', '--property=CPUQuota=1100%', '--property=Nice=3',
           '--property=TasksMax=2000', '--property=TimeoutStopSec=20s', '--property=OOMPolicy=stop',
           '--property=RuntimeMaxSec=4200', '--property=KillMode=control-group']
    for name in ('DISPLAY', 'XAUTHORITY', 'PATH'):
        if name in os.environ:
            cmd.extend(['--setenv=' + name + '=' + os.environ[name]])
    cmd += ['/bin/bash', 'bin/inside.sh', 'episode', task, str(out)]
    out.mkdir(parents=True)
    note('starting', task, out.name)
    update(sample(), 'running', '启动模型与单个仿真环境', task, out, True)
    reason = ''
    count = 0
    with (out / 'service.log').open('a') as log, (out / 'resources.jsonl').open('a') as stats:
        active = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT)
        try:
            while active.poll() is None:
                m = sample()
                stats.write(json.dumps(m) + '\n')
                stats.flush()
                update(m, 'running', '按官方任务条件运行，等待原生判分', task, out)
                concern = (m['ram_free_mib'] < 1850 or m['gpu_free_mib'] < 1100 or m['temp_c'] >= 86
                           or m['disk_free_gib'] < 12)
                count = count + 1 if concern else 0
                if (count >= 3 or m['ram_free_mib'] < 900 or 0 <= m['gpu_free_mib'] < 500):
                    reason = 'resource guard ' + json.dumps(m)
                    note(reason)
                    stop_child()
                    break
                time.sleep(3)
        finally:
            if active.poll() is None:
                stop_child()
            rc = active.wait(timeout=40)
            active = None
    collect(task, out, reason or f'unit rc={rc}')


def done():
    return {p.stem: read(p) for p in DONE.glob('*.json') if p.stem in TASKS}


def main():
    global invalid
    lock = (RUN / 'sweep.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if sp.run(['systemctl', '--user', 'is-active', '--quiet', UNIT]).returncode == 0:
        raise RuntimeError('Another worker is still active')
    invalid = len(list(TRIES.glob('*/*/invalid.json')))
    for task in TASKS:
        for out in sorted((TRIES / task).glob('[0-9]*')):
            collect(task, out, 'interrupted before judgment')
    update(sample(), 'checking', '检查清单与场景资源', force=True)
    while len(results := done()) < len(TASKS):
        remaining = [t for t in TASKS if t not in results]
        ready = available()
        attempts = {t: len(list((TRIES / t).glob('[0-9]*'))) for t in remaining}
        candidates = [t for t in remaining if t in ready and attempts[t] < 3]
        if not candidates:
            if all(attempts[t] >= 3 for t in remaining):
                update(sample(), 'error', '有任务连续三次未得到有效判定，请检查运行记录', force=True)
                note('need inspection', remaining)
                return
            update(sample(), 'waiting', '其余任务还在下载和校验资源')
            time.sleep(30)
            continue
        task = min(candidates, key=attempts.get)
        m = sample()
        if (m['ram_free_mib'] < 15872 or m['gpu_free_mib'] < 27648 or m['disk_free_gib'] < 20
                or m['temp_c'] > 76 or m['cpu_percent'] > 87):
            note('waiting for headroom', m)
            update(m, 'waiting', '等待可用内存、显存、CPU、温度或磁盘恢复', task)
            time.sleep(30)
            continue
        out = TRIES / task / f'{attempts[task] + 1:02d}'
        execute(task, out)
        if not (DONE / (task + '.json')).exists():
            recent = sorted(TRIES.glob('*/*'), key=lambda f: f.stat().st_mtime)[-3:]
            if len(recent) >= 3 and all((p/'invalid.json').is_file() for p in recent):
                update(sample(), 'error', '连续三次未取得有效判定，暂停并检查基础设施', force=True)
                note('paused after three infrastructure failures')
                return
        time.sleep(9)
    write(RUN / 'summary.json', dict(episodes=len(results), successes=sum(v['success'] for v in results.values()),
                                      invalid=invalid, finished=now(), tasks=[results[t] for t in TASKS]))
    READY.update(TASKS)
    note('DONE', len(results), 'successes', sum(v['success'] for v in results.values()))
    update(sample(), 'complete', '120 项均已获得有效判分', force=True)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        main()
    except Exception:
        traceback.print_exc()
        update(sample(), 'error', '评测管理进程异常，将保留结果并重启', force=True)
        raise
