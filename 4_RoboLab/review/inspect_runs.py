"""Summarize the completed RoboDojo sweep without touching its files."""
import ast,csv,json,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
here=Path(__file__).resolve().parent
source=here.parents[1]/'0_Fast-RUA/runs/eval_4b_20261214'
rows=list(csv.DictReader((source/'trials.csv').open(encoding='utf-8-sig')))
def periodic(cells):
 codes=[c['code'] for c in cells]
 for i in range(len(codes)):
  for k in range(1,(len(codes)-i)//3+1):
   unit=codes[i:i+k]
   if codes[i+k:i+k*2]!=unit:continue
   r=2
   while codes[i+r*k:i+(r+1)*k]==unit:r+=1
   if r>=3:yield r,k,i
def info(seq):
 return [len(seq),min(seq),st.median(seq),max(seq),round(st.mean(seq),1)]
summ=defaultdict(list); counts=Counter(); totals=Counter(); depth=Counter(); seen=Counter()
with (here/'robodojo-56.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f)
 w.writerow(('RoboDojo 任务','种子','布局号','成功','仿真步数','仿真上限','模型轮数','结束类型','同一组代码连续出现次数（至少3, 否则0）','一组所占轮数','从第几轮开始','结束轮','期间起始步','期间最终步','轮次完全相同且不推进仿真的最长连续轮数（至少3）','动作记录'))
 for row in rows:
  name=row['task']; ok=int(row['success']); steps=int(row['steps'])
  file=(source/row['result']).resolve().parent/'cells.jsonl'
  cells=list(map(json.loads,file.read_text().splitlines()))
  assert len(cells)==int(row['turns'])
  for item in cells:
   totals['cells']+=1
   try: tree=ast.parse(item['code'])
   except SyntaxError:totals['invalid']+=1;continue
   totals.update(set(type(n).__name__ for n in ast.walk(tree)))
  if ok:
   summ[name].append(steps);summ['all'].append(steps)
  patterns=list(periodic(cells))
  r,k,i=max(patterns,default=(0,0,0),key=lambda p:(p[0],p[0]*p[1],-p[2]))
  j=i+r*k-1
  s0,s1=(cells[i]['step_before'],cells[j]['step_after']) if r else ('','')
  idle=max([0]+[a for a,b,c in patterns if b==1 and cells[c]['step_before']==cells[c+a-1]['step_after']])
  if r:
   seen[row['reason']]+=1
   print(name,row['layout'],r,k,(i+1,j+1),s0,s1,'idle',idle)
  for n in [3,5,10]:
   if r>=n:counts[ok,n]+=1;depth[name,n]+=1
  if idle:counts[ok,'idle']+=1
  w.writerow((name,row['seed'],row['layout'],ok,steps,row['limit'],len(cells),row['reason'],r,k,i+1 if r else '',j+1 if r else '',s0,s1,idle,str(file)))
for k,vs in summ.items():print(k,info(vs),sorted(vs))
print(counts,seen,depth)
print({k:totals[k] for k in ('cells','invalid','For','If','While','FunctionDef')})
