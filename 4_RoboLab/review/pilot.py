"""Build an offline, local viewer from the recorded outputs, without resimulating."""
import json,os
from pathlib import Path
base=Path(__file__).resolve().parents[1]
source=base/'runs/pilot-4b'
targets=[("RubiksCubeTask","把魔方放进碗里",91),("Stack3RubiksCubeTask","把三个魔方叠成塔",100)]
def path(x):return os.path.relpath(x.resolve(),base)
def read(x):return json.loads(x.read_text()) if x.is_file() else {}
def load(t,label,n):
 dirs=sorted(source.glob(t+'-*'+'/'+t+'_s0*'))
 item=dict(task=t,name=label,number=n,done=False,frames=[],step=0,limit=600 if n==91 else 900,turns=0)
 if not dirs:return item
 d=dirs[-1]
 res=read(d/'result.json')
 item.update(folder=path(d),done=bool(res))
 if res:
  item.update(valid=res.get('infrastructure_valid') and res['end'] not in ('error','gateway_error'),success=res['success'],seconds=res['seconds'],end=res.get('env_end_reason') or res['end'],turns=res.get('turns'),step=res.get('step'),limit=res.get('step_limit'))
  native=read(d/'native_result.json')
  if native.get('subtask_infos'):
   partial=native['subtask_infos'][0]
   item['progress']=f"子任务完成 {partial['completed']} / {partial['total']}，阶段得分 {partial['score']:g}"
 sp=sorted((d/'pictures').glob('*_start_over_shoulder.jpg'))
 wp=sorted((d/'pictures').glob('*_start_wrist.jpg'))
 if sp and wp:
  item['frames'].append(dict(i=0,step=0,imgs=[path(sp[0]),path(wp[0])],code='',output=''))
 cells=d/'cells.jsonl'
 if not cells.exists():return item
 for l in cells.read_text().splitlines():
  try:c=json.loads(l)
  except json.JSONDecodeError:continue
  i=c['cell']
  if not res:item.update(step=c['step_after'],turns=c['turn'])
  files=[d/'frames'/f'cell{i:03}_{k}.jpg' for k in ['over_shoulder','wrist']]
  fresh=all(f.is_file() for f in files)
  if fresh or item['frames']:
   imgs=list(map(path,files)) if fresh else item['frames'][-1]['imgs']
   output=(c['output'] or '')+(c['error'] or '')
   item['frames'].append(dict(i=c['turn'],step=c['step_after'],imgs=imgs,fresh=fresh,code=c['code'],output=output))
 return item
data=[load(*q) for q in targets]
template=(base/'review/pilot-template.html').read_text()
rendered=template.replace('$DATA$',json.dumps(data,ensure_ascii=False).replace('<',r'\u003c'))
tmp=base/'review/pilot.html.tmp'
tmp.write_text(rendered)
tmp.replace(base/'pilot.html')
print([(q['name'],q['step'],q['turns'],len(q['frames']),q.get('end')) for q in data])
