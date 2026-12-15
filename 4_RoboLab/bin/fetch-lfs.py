#!/usr/bin/env python3
"""Materialize NVlabs/RoboLab Git LFS files, checking pinned SHA-256 before every rename.

Default transfers use GitHub Media. Optional public mirrors are for this public repository
only and are never sent credentials. Run with --check to audit all files offline.
"""
import argparse
import collections
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
import threading
from urllib.parse import quote

BASE = Path(__file__).resolve().parents[1]
CHECKOUT = BASE / 'robolab_runtime/RoboLab'
PIN = 'ad45d4f974725d020f82c2b0d77d78533aeba2b3'
TMP = BASE / 'tmp/lfs'
LOGS = BASE / 'logs'
POINTER = re.compile(rb'version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?')
SOURCES = ('github', 'github-direct', 'gh-proxy', 'ghfast', 'gh-proxy-media')


def log(*msg):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *msg, flush=True)


def write_json(path, data):
    f = path.with_suffix('.json.tmp')
    f.write_text(json.dumps(data, indent=2) + '\n')
    f.replace(path)


def git(*args, stdin=None):
    return subprocess.check_output(['git', '-C', str(CHECKOUT), *args], input=stdin)


def inventory():
    """Read pointer blobs from the pinned Git tree even on hosts without git-lfs."""
    if git('rev-parse', 'HEAD').decode().strip() != PIN:
        raise ValueError('RoboLab HEAD must be ' + PIN)
    entries = []
    for line in git('ls-tree', '-rlz', PIN).split(b'\0'):
        if not line:
            continue
        header, rel = line.split(b'\t', 1)
        mode, kind, sha, length = header.split()
        if mode.startswith(b'100') and kind == b'blob' and int(length) < 512:
            entries.append((rel.decode(), sha, int(length)))
    data = git('cat-file', '--batch', stdin=b''.join(sha + b'\n' for _, sha, _ in entries))
    offset = 0
    files = {}
    for name, sha, length in entries:
        end = data.index(b'\n', offset)
        if data[offset:end] != sha + b' blob ' + str(length).encode():
            raise ValueError('Unexpected Git blob header')
        ptr = data[end+1:end+1+length]
        offset = end + 2 + length
        match = POINTER.fullmatch(ptr)
        if match:
            path = CHECKOUT / name
            if path.resolve() != path or not path.resolve().is_relative_to(CHECKOUT):
                raise ValueError('Unexpected path ' + name)
            files[name] = (match[1].decode(), int(match[2]))
    if not files:
        raise ValueError('No Git LFS pointers found')
    manifest = LOGS / 'lfs-manifest.json'
    if manifest.exists():
        items = json.loads(manifest.read_text())['files']
        if len(items) != len(files) or {f['name']: (f['oid'], f['size']) for f in items} != files:
            raise ValueError('Local manifest differs from pinned LFS pointers')
    else:
        write_json(manifest, {'files': [dict(name=n, oid=s, size=z) for n,(s,z) in files.items()]})
    return files


def valid(path, sha, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open('rb') as src:
        while chunk := src.read(1024*1024):
            h.update(chunk)
    return h.hexdigest() == sha


def check_target(path, sha, size):
    """Reject local edits and symlinks. Replace only the original pointer or an absent file."""
    if path.resolve() != path:
        raise ValueError(f'Unsafe path {path}')
    if not path.exists():
        return False
    if valid(path, sha, size):
        return True
    if path.stat().st_size < 512:
        match = POINTER.fullmatch(path.read_bytes())
        if match and match[1].decode() == sha and int(match[2]) == size:
            return False
    raise ValueError(f'Preserving unexpected local content at {path}')


def download(sha, size, name, source, attempt):
    escaped = quote(name)
    media = f'https://media.githubusercontent.com/media/NVlabs/RoboLab/{PIN}/{escaped}'
    raw = f'https://github.com/NVlabs/RoboLab/raw/{PIN}/{escaped}'
    url = {'github': media, 'github-direct': media, 'gh-proxy': 'https://gh-proxy.com/'+raw,
           'ghfast': 'https://ghfast.top/'+raw, 'gh-proxy-media': 'https://gh-proxy.com/'+media}[source]
    part = TMP / (sha + '.part')
    if valid(part, sha, size):
        return part
    if part.exists() and part.stat().st_size >= size:
        part.unlink()
    if attempt > 2:
        url += f'?lfs_try={attempt}'
    args = ['curl', '-q', '--proto', '=https', '--proto-redir', '=https', '--fail', '-sSL',
            '--max-redirs', '6', '--connect-timeout', '12', '--max-time', str(max(75, min(900, 45+size//80000))),
            '--speed-time', '28', '--speed-limit', str(min(10000, max(1000, size//150))),
            '--max-filesize', str(size), '-C', '-', '-o', str(part)]
    if source != 'github':
        args += ['--noproxy', '*']
    result = subprocess.run([*args, url], capture_output=True)
    if valid(part, sha, size):
        return part
    done = part.stat().st_size if part.exists() else 0
    err = result.stderr.decode(errors='replace').strip().replace('\n',' ')[:125]
    if done >= size or result.returncode in (0,33) or '416' in err:
        part.unlink(missing_ok=True)
    raise OSError(f'{source} {done}/{size} {err or "digest or size mismatch"}')


def copy_to_targets(sha, size, source, targets):
    for path in targets:
        if check_target(path, sha, size):
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = TMP / (sha+'.copy')
        shutil.copyfile(source, tmp)
        if not valid(tmp, sha, size):
            raise ValueError(f'SHA-256 mismatch: {path}')
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)
        if not check_target(path, sha, size):
            tmp.replace(path)
    if source.parent == TMP:
        source.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1,9), default=6)
    parser.add_argument('--passes', type=int, default=9)
    parser.add_argument('--source', action='append', choices=SOURCES, help='Repeat for fallbacks, default github')
    parser.add_argument('--priority', type=Path, help='Prioritize newline-separated paths in this list')
    parser.add_argument('--check', action='store_true', help='Verify only, never fetch')
    args = parser.parse_args()
    sources = args.source or ['github']
    TMP.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    if not args.check:
        lock = (TMP / 'fetch.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    files = inventory()
    by_sha = collections.defaultdict(list)
    sizes = {}
    ready = set()
    available = {}
    missing = collections.defaultdict(list)
    for name,(sha,size) in files.items():
        by_sha[sha].append(name)
        sizes[sha] = size
        path = CHECKOUT / name
        if check_target(path, sha, size):
            available[sha] = path
        else:
            missing[sha].append(path)
    ready.update(set(by_sha)-set(missing))
    for sha in missing:
        cache = CHECKOUT/'.git/lfs/objects'/sha[:2]/sha[2:4]/sha
        if sha not in available and valid(cache, sha, sizes[sha]):
            available[sha] = cache
    unique_size = sum(sizes.values())
    log(f'{len(files)} paths, {len(by_sha)} unique objects, {unique_size} bytes, {len(ready)} ready')
    if args.check:
        for sha, paths in missing.items():
            log('MISSING', sha, *(str(p.relative_to(CHECKOUT)) for p in paths))
        if missing:
            raise SystemExit(1)
        log('All LFS file sizes and SHA-256 verified')
        return
    need = sum(sizes[s]*len(v) for s,v in missing.items())
    if shutil.disk_usage(BASE).free < need + 2*1024**3:
        raise SystemExit(f'Insufficient free space for {need} bytes and temporary transfers')
    def progress(state):
        record = dict(commit=PIN, state=state, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                      paths=len(files), ready_paths=sum(len(by_sha[k]) for k in ready),
                      objects=len(sizes), ready_objects=len(ready), unique_bytes=unique_size,
                      ready_bytes=sum(sizes[k] for k in ready),
                      materialized_bytes=sum(len(by_sha[k])*sizes[k] for k in ready))
        write_json(LOGS/'lfs-progress.json', record)
    # A rate-limited mirror rests for 20 seconds for all workers.
    mutex = threading.Lock()
    pause_until = collections.defaultdict(float)

    def select_source(turn):
        options = sources[turn % len(sources):] + sources[:turn % len(sources)]
        while True:
            with mutex:
                now = time.monotonic()
                for source in options:
                    if pause_until[source] <= now:
                        return source
                wait = min(pause_until[x] for x in options) - now
            time.sleep(max(wait, 0.05))

    def fetch(sha, attempt):
        size = sizes[sha]
        names = by_sha[sha]
        name = names[attempt % len(names)]
        src = available.get(sha)
        if src is None:
            trials = 4 if priority(sha)[0] == 0 else 2
            for index in range(trials):
                turn = attempt*2 + index
                source = select_source(turn)
                try:
                    src = download(sha, size, name, source, turn)
                    break
                except OSError as exc:
                    if 'error: 429' in str(exc):
                        with mutex:
                            pause_until[source] = time.monotonic() + 20
                    if index == trials-1:
                        raise
                    log('FALLBACK', name, str(exc))
        copy_to_targets(sha, size, src, missing[sha])
    def priority(sha):
        def weight(name):
            if name in preferred:
                return (0, preferred[name])
            if any(t in name for t in ('/_images/', 'docs/', 'examples/', '/marble/')):
                return (5, sizes[sha])
            if name.startswith('assets/scenes/') and name.endswith('.usda'):
                return (1, sizes[sha])
            if name.endswith(('.usd','.usda')):
                return (2, sizes[sha])
            return (3, sizes[sha])
        return min(map(weight, by_sha[sha]))
    progress('downloading')
    for attempt in range(args.passes):
        pending = set(sizes)-ready
        if not pending:
            break
        preferred, stamp = {}, None
        log('PASS', attempt+1, 'pending', len(pending), 'sources', sources)
        with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
            jobs = {}
            while pending or jobs:
                if args.priority and args.priority.stat().st_mtime_ns != stamp:
                    stamp = args.priority.stat().st_mtime_ns
                    preferred = {name:i for i,name in enumerate(args.priority.read_text().splitlines())}
                while pending and len(jobs) < args.workers:
                    sha = min(pending, key=priority)
                    pending.remove(sha)
                    jobs[pool.submit(fetch,sha,attempt)] = sha
                finished, _ = concurrent.futures.wait(jobs, return_when=concurrent.futures.FIRST_COMPLETED)
                for result in finished:
                    sha = jobs.pop(result)
                    try:
                        result.result()
                    except Exception as exc:
                        log('RETRY', by_sha[sha][0], str(exc))
                        continue
                    ready.add(sha)
                    progress('downloading')
                    log('OK', f'{len(ready)}/{len(sizes)}', sizes[sha], by_sha[sha][0])
        if len(ready) < len(sizes):
            time.sleep(min(20, 1+attempt*2))
    if len(ready) < len(sizes):
        progress('incomplete')
        raise SystemExit(f'{len(sizes)-len(ready)} objects still missing')
    progress('verifying')
    for name,(sha,size) in files.items():
        if not valid(CHECKOUT/name,sha,size):
            raise ValueError(f'Final SHA-256 mismatch: {name}')
    progress('verified')
    log(f'Verified {len(files)} paths, {sum(s for _,s in files.values())} bytes on disk')


if __name__ == '__main__':
    main()
