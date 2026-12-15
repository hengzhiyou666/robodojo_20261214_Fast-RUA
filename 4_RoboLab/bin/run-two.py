"""Two single-environment trials with the Fast-RUA 4B services. Separate Kit process per trial."""
import json, os, subprocess as sp, sys, socket, time, hashlib, re
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
P=Path(__file__).resolve().parents[1]
ROOT=P.parent
sys.path.insert(0,str(ROOT))
from scripts.run_pickup import local_services,H,MODEL
TASKS=['RubiksCubeTask','Stack3RubiksCubeTask']
A=SimpleNamespace(gpu=0,model_port=18080,sam3_port=18300,headless=True)
base=P/'runs/pilot-4b'
base.mkdir(exist_ok=True,parents=True)
def note(*msg):print(datetime.now().isoformat(timespec='seconds'),*msg,flush=True)
def space():
 mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))//1024
 gpu=int(sp.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 note('available MiB',mem,gpu)
 return mem >= 17500 and gpu >= 26500
def ready():
 configs=ROOT/'0_Fast-RUA/scripts/install/sim/robolab'
 check={p:h for h,p in (line.split(None,1) for line in (configs/'remote_assets.sha256').read_text().splitlines())}
 paths={urlsplit(l).hostname.split('.')[0]+'/'+urlsplit(l).path.strip('/') for l in (P/'logs/urls.txt').read_text().splitlines() if l}
 missing=[]
 while paths:
  item=paths.pop()
  f=P/'robolab_runtime/omni_content'/item
  if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest()!=check[item]:
   missing.append(item);continue
  if f.suffix=='.mdl':
   paths.update(str(Path(item).parent/t.decode()) for t in re.findall(rb'texture_2d\(\s*"([^"]+)"',f.read_bytes()))
 if missing:note('pending',missing)
 return not missing
def run(t):
 done=base/(t+'.json')
 if done.exists():
  note('record exists',t);return
 while not space(): time.sleep(12)
 for port in [A.model_port,A.sam3_port]:
  with socket.socket() as s:s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',port))
 out=base/(t+'-'+datetime.now().strftime('%Y%m%d-%H%M%S'));out.mkdir()
 note('preparing',t)
 with local_services(A,out,model_env={'PYTORCH_ALLOC_CONF':'garbage_collection_threshold:0.35,expandable_segments:True'},sam3_args=('--cache-images','8','--slack-mb','64')) as (env,services):
  for name in list(env):
   if name.lower().endswith('_proxy') or name.startswith('ROBODOJO') or name.startswith('RUA_HARNESS'):env.pop(name,None)
  env.update(PYTHONPATH=str(H/'src'),RUA_HARNESS_PYTHON=str(P/'envs/agent/bin/python'),OPENAI_API_KEY='local-eval',NO_PROXY='*',no_proxy='*',ROBOLAB_FAST_RUA_ROOT=str(H.parent),ROBOLAB_RENDER_GPU='0')
  args=[env['RUA_HARNESS_PYTHON'],'-Bu','-m','rua_harness.benches.run','--bench','robolab','--task',t,'--seed','0','--camera-layout','left','--wrist-rotate-180','--python',str(P/'envs/robolab/bin/python'),'--egl','0','--out',str(out)]
  for v in ['api=openai','api_base=http://127.0.0.1:18080/v1','model='+str(MODEL),'sam3_url=http://127.0.0.1:18300','api_key_file=','api_proxy=','script=','skills=false','responses=false','stream=false','reasoning_effort=','depth=true','max_turns=60','budget_s=1800','images_max=20','images_low=14']:
   args.extend(['--set',v])
  (out/'argv.json').write_text(json.dumps(args,indent=2))
  for _ in range(55):
   if ready():break
   time.sleep(10)
  else: raise RuntimeError('textures incomplete')
  note('start',t)
  r=sp.run(args,env=env,cwd=P)
  note('return',r.returncode)
 results=list(out.glob('*/result.json'))
 if len(results)!=1: raise RuntimeError('missing result')
 f=results[0];d=json.loads(f.read_text())
 keys=('task','seed','success','step','step_limit','turns','seconds','end','env_end_reason','server_returncode','infrastructure_valid','errors','robot')
 summary={k:d.get(k) for k in keys};summary['path']=str(f)
 note('finished',summary)
 if not d.get('infrastructure_valid') or d.get('end') in ('error','gateway_error'):raise RuntimeError('invalid run')
 native=json.loads((f.parent/'native_result.json').read_text())
 assert d['success']==native['status']['success'] and native['status']['infrastructure_valid']
 done.write_text(json.dumps(summary,indent=2,ensure_ascii=False))
for task in TASKS:run(task)
note('DONE')
