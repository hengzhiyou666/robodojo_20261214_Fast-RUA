"""Make a small offline archive and a copy/paste alternative for interactive servers."""
import base64
import gzip
import hashlib
import textwrap
import zipfile
from pathlib import Path

here=Path(__file__).resolve().parent
src=here/'smoke'
files=["run.py","start.sh","train.jsonl","val.jsonl","images/locate.png","images/color.png"]
body = ['(', 'set -euo pipefail', 'cd "$HOME/qwen35_sft_smoke"', 'test -x .venv/bin/python',
        'test -f Qwen3.5-4B/model.safetensors.index.json',
        'work=$(mktemp -d "$PWD/smoke-XXXXXXXX")', 'echo "$work"', 'mkdir "$work/images"']
with zipfile.ZipFile(here/'qwen35-smoke.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in files:
        data=(src/name).read_bytes()
        z.writestr('smoke/'+name,data)
        if name.endswith((".sh",".py")):
            body.extend([f"cat > \"$work/{name}\" <<'END_PLAIN_SOURCE'",data.decode().rstrip("\n"),"END_PLAIN_SOURCE"])
        else:
            # Only data are compressed. Shell and Python remain plain text for review.
            text=base64.b64encode(gzip.compress(data,mtime=0)).decode()
            body.extend([f"base64 -d <<'END_SAMPLE_DATA' | gzip -dc > \"$work/{name}\"",
                         textwrap.fill(text,76),"END_SAMPLE_DATA"])
body.extend(['(cd "$work"; sha256sum -c - <<\'END_HASHES\''])
for name in files:
    body.append(f"{hashlib.sha256((src/name).read_bytes()).hexdigest()}  {name}")
body.extend(['END_HASHES',')','bash "$work/start.sh"',')'])
(here/'server-paste.txt').write_text('\n'.join(body)+'\n')
