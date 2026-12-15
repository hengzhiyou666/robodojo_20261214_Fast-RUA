"""Build a local RoboLab-120 progress page and CSV from the controller's scored records."""

import csv
import html
import io
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile
from urllib.parse import quote

LAB = Path(__file__).resolve().parents[1]
BASE = LAB / 'runs/robolab120-4b-s0'
CONFIG = LAB.parent / '0_Fast-RUA/src/fast_rua/envs/rua_harness/configs/robolab_val.json'
CATALOG = LAB / 'tasks-120.html'
FIELDS = ('index', 'task', 'name_zh', 'seed', 'state', 'success', 'step', 'step_limit',
          'turns', 'seconds', 'end', 'env_end_reason', 'score', 'attempt', 'path')
LABELS = {'running': '运行中', 'waiting': '等待中', 'checking': '检查中', 'complete': '已完成',
          'error': '异常', 'pending': '待测', 'success': '成功', 'failed': '失败'}
REASONS = {'success': '达到目标', 'time_limit': '仿真步数用尽', 'turn_limit': '达到轮数上限',
           'no_tool_call': '没有调用工具', 'finish': '模型结束任务', 'episode_over': '仿真结束'}
DASH = '—'


def atomic(path, text, encoding='utf-8'):
    with NamedTemporaryFile('w', dir=path.parent, encoding=encoding, newline='', delete=False) as out:
        tmp = Path(out.name)
        out.write(text)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def read(path):
    try:
        obj = json.loads(path.read_text(encoding='utf-8'))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def catalog():
    tasks = read(CONFIG)['env']['task']
    if len(tasks) != 120 or len(set(tasks)) != 120:
        raise ValueError('Expected the official list of 120 distinct tasks')
    names = {}
    if CATALOG.exists():
        for task, name in re.findall(r'<tr [^>]*id="(\w+)">\s*<td[^>]*>\d+</td>\s*'
                                     r'<td><div class="zh">([^<]+)', CATALOG.read_text()):
            names[task] = html.unescape(name).strip()
    return [(i, t, names.get(t, t)) for i, t in enumerate(tasks, 1)]


def esc(value):
    return html.escape(str(value), quote=True)


def metric(n, *, factor=1, digits=0, unit=''):
    if not isinstance(n, (float, int)) or n < 0:
        return DASH
    return f'{n / factor:,.{digits}f}{unit}'


def local(path):
    if not path:
        return None
    p = Path(path)
    p = (BASE / p).resolve()
    return p if p.is_relative_to(BASE) else None


def href(path):
    return quote(os.path.relpath(path, BASE))


def link(path, text):
    if path and path.is_file():
        return f'<a href="{href(path)}" target="_blank" rel="noopener">{esc(text)}</a>'
    return ''


def events(path):
    if path.is_file():
        with path.open('rb') as stream:
            for line in stream:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue  # The simulator can be writing the last line.


def live(out, task):
    folder = local(out)
    if not folder or not folder.is_dir():
        return {}, None
    folders = sorted(p for p in folder.glob(task + '_s0*') if p.is_dir())
    if not folders:
        return {}, None
    folder = folders[-1]
    info = {}
    for event in events(folder / 'events.jsonl'):
        if event.get('kind') == 'sim_open':
            info['step_limit'] = event.get('facts', {}).get('horizon')
        elif event.get('kind') == 'request' and event.get('status') == 200:
            info['tokens'] = (event.get('usage') or {}).get('prompt')
    for cell in events(folder / 'cells.jsonl'):
        info.update(step=cell.get('step_after'), turns=cell.get('turn'))
    return info, folder


def rows_for(status):
    rows = []
    for i, task, name in catalog():
        r = dict(index=i, task=task, name_zh=name, seed=0, state='pending')
        record = read(BASE / 'completed' / (task + '.json'))
        if (record.get('task') == task and record.get('seed') == 0
                and isinstance(record.get('success'), bool)):
            r.update({key: record.get(key) for key in FIELDS[6:]})
            r.update(success=int(record['success']), state='success' if record['success'] else 'failed')
            result = local(record.get('path'))
            if result:
                r.update(path=os.path.relpath(result, BASE), directory=result.parent)
        elif status.get('state') == 'running' and status.get('task') == task:
            detail, directory = live(status.get('out'), task)
            r.update(detail, state='running', directory=directory)
        rows.append(r)
    return rows


def frames(directory):
    urls = []
    if directory:
        for lens, name in [('over_shoulder', '肩后'), ('wrist', '腕部')]:
            image = max((directory / 'frames').glob(f'cell*_{lens}.jpg'), default=None)
            if image is None:
                image = next((directory / 'pictures').glob(f'*_start_{lens}.jpg'), None)
            if image and image.is_file():
                urls.append((image, name))
    return urls


def steps(row):
    return f'{metric(row.get("step"))} / {metric(row.get("step_limit"))}' if row.get('step_limit') else DASH


def detail_row(row):
    t = row['task']
    state = row['state']
    detail = []
    if folder := row.get('directory'):
        detail = [link(folder / 'result.json', '报告'), link(folder / 'native_result.json', '判分'),
                  link(folder / 'cells.jsonl', '代码')]
        detail.extend(link(image, title) for image, title in frames(folder))
    reason = row.get('env_end_reason')
    if reason not in REASONS or (reason != 'success' and state == 'success'):
        reason = 'success' if state == 'success' else row.get('end')
        description = '评测超时' if reason == 'time_limit' else REASONS.get(reason, reason)
    else:
        description = REASONS[reason]
    label = LABELS[state]
    links = ' '.join(filter(None, detail)) or DASH
    return f'''<tr id="{t}" data-state="{state}">
<td class="num">{row["index"]:03}</td>
<td class="title"><a href="../../tasks-120.html#{t}">{esc(row["name_zh"])}</a><small>{t}</small></td>
<td class="outcome"><b class="{state}">{label}</b><small>{esc(description or '')}</small></td>
<td data-key="控制步">{steps(row)}</td><td data-key="轮数">{metric(row.get('turns'))}</td>
<td data-key="耗时">{metric(row.get("seconds"), digits=1, unit=" 秒")}</td>
<td data-key="阶段分">{metric(row.get('score'), digits=2)}</td>
<td class="links" data-key="记录">{links}</td></tr>'''


def stamp(raw):
    if not raw:
        return '等待首份状态'
    try:
        t = datetime.fromisoformat(raw.replace('Z', '+00:00'))
        zone = timezone(timedelta(hours=8))
        return (t.astimezone(zone) if t.tzinfo else t).strftime('%m-%d %H:%M:%S') + ' 北京时间'
    except (ValueError, AttributeError):
        return esc(raw)


def current_view(row):
    if not row:
        return ''
    title = f'{row["index"]:03}　{esc(row["name_zh"])}'
    pics = ''.join(f'<a href="{href(p)}" target="_blank" rel="noopener">'
                   f'<img src="{href(p)}" alt="{name}相机"><small>{name}相机最近画面</small></a>'
                   for p, name in frames(row.get('directory')))
    if 'turns' in row:
        progress = f"已执行 {steps(row)} 步　·　已记录 {metric(row.get('turns'))} 轮"
    elif row.get('step_limit'):
        progress = f"仿真已就绪，上限 {metric(row['step_limit'])} 步。等待首轮反馈。"
    else:
        progress = '等待模型与仿真场景就绪。'
    tokens = f"<p>最近一次输入 {metric(row['tokens'])} token</p>" if row.get('tokens') else ''
    return f'''<section class="live">
<div><span class="eyebrow">当前任务</span><h2><a href="#{row['task']}">{title}</a></h2>
<p>{row["task"]}</p><p>{progress}</p>{tokens}</div>{pics}</section>'''


def render(rows, s):
    done = [r for r in rows if 'success' in r]
    n, total = len(done), len(rows)
    wins = sum(r['success'] for r in done)
    rate = f'{wins / n:.1%}' if n else DASH
    label = '最终成功率' if n == total else '已判定局成功率'
    state = 'complete' if n == total else s.get('state', 'waiting')
    live_row = next((r for r in rows if r['state'] == 'running'), None)
    metrics = [
        ('资源已就绪', metric(s.get('ready')) + ' / 120'),
        ('可用内存', metric(s.get('ram_free_mib'), factor=1024, digits=1, unit=' GiB')),
        ('可用显存', metric(s.get('gpu_free_mib'), factor=1024, digits=1, unit=' GiB')),
        ('CPU 使用率', metric(s.get('cpu_percent'), unit='%')),
        ('GPU 使用率', metric(s.get('gpu_percent'), unit='%')),
        ('GPU 温度', metric(s.get('temp_c'), unit=' °C')),
        ('磁盘可用', metric(s.get('disk_free_gib'), unit=' GiB')),
        ('异常尝试', metric(s.get('invalid'))),
    ]
    return PAGE.substitute(
        state=esc(state), label=label, phase=esc(LABELS.get(state, state)), updated=stamp(s.get('updated')),
        message=esc(s.get('message') or ''), n=n, total=total, wins=wins, failures=n-wins, remain=total-n,
        rate=rate, win_width=wins/total*100, fail_width=(n-wins)/total*100, live=current_view(live_row),
        metrics=''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in metrics),
        rows='\n'.join(detail_row(r) for r in rows))


PAGE = Template('''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RoboLab-120 · Fast-RUA 4B 逐局记录</title>
<style>
:root{color-scheme:light;--bg:#f4f7f6;--paper:white;--fg:#162f39;--dim:#526975;--edge:#d9e3e1;
--good:#006c58;--bad:#a24121;--blue:#215eab;--band:#edf3f2}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#10191d;--paper:#16252a;--fg:#e5f1ef;
--dim:#a5bdc1;--edge:#34494e;--good:#68d5ba;--bad:#ffac87;--blue:#91c4ff;--band:#203338}}
*{box-sizing:border-box}body{background:var(--bg);color:var(--fg);margin:0;font:15px/1.55 system-ui,"Noto Sans CJK SC",sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{margin:auto;max-width:1340px;padding:30px clamp(12px,4vw,58px)}
h1,h2,p,dl,dd{margin:0}h1{font-size:clamp(26px,3.4vw,35px)}h2{font-size:20px}
a{color:var(--good);text-underline-offset:3px}p,small,.muted,dt,.pending{color:var(--dim)}
small{font-size:12px;display:block}header,nav,.tools,.bar,.numbers{display:flex;align-items:center;flex-wrap:wrap;gap:8px 20px}
header,.bar{justify-content:space-between}nav{font-size:14px;margin:10px 0 20px}
.eyebrow{font-size:13px;color:var(--good);font-weight:650;letter-spacing:.05em}
section,dl{background:var(--paper);border:1px solid var(--edge);border-radius:12px;padding:18px 22px;margin:12px 0}
.numbers{align-items:flex-end;gap:10px 26px}.numbers div{flex:1 1 100px}
.numbers div:nth-child(-n+2){flex:1.4 1 160px}strong{display:block;font-size:26px}
.success,.complete{color:var(--good)}.failed,.error{color:var(--bad)}.running{color:var(--blue)}
.track{display:flex;background:var(--band);border-radius:5px;overflow:hidden;height:10px;margin:13px 0}
.track i:first-child{background:var(--good)}.track i:last-child{background:var(--bad)}
dl{display:grid;grid-template-columns:repeat(8,1fr);gap:14px 10px}dt{font-size:13px}dd{font-weight:650}
.live{display:grid;grid-template-columns:1.6fr 1fr 1fr;align-items:center;gap:15px}.live p{font-size:14px;margin-top:3px}
.live a{text-decoration:none}.live small{text-align:center}img{width:100%;border-radius:7px;display:block}
.tools{margin:24px 0 10px;gap:8px}button,input,select{font:inherit;background:var(--paper);color:var(--fg);
border-radius:8px;border:1px solid var(--edge);padding:8px 12px;max-width:100%;min-height:42px}
input[type=search]{flex:1 1 270px;min-width:0}input[type=checkbox]{min-height:0;width:17px;height:17px;accent-color:var(--good)}
label{display:flex;align-items:center;gap:5px}label,button,select{cursor:pointer}
.bar{font-size:13px;margin:8px 0;color:var(--dim)}table{width:100%;border-collapse:collapse;table-layout:fixed;text-align:left;background:var(--paper)}
td,th{padding:12px 8px;border-bottom:1px solid var(--edge);vertical-align:top;font-size:14px}
th{font-size:13px;background:var(--band);position:sticky;top:0}.title a{color:var(--fg);text-decoration:none;font-weight:570}
.title a:hover{text-decoration:underline}.title small{margin-top:4px}tr{scroll-margin-top:50px}tbody tr:hover,tr:target{background:var(--band)}
.links{font-size:13px;line-height:1.9}.links a{white-space:nowrap;margin-right:5px}
[hidden]{display:none!important}#empty{text-align:center;padding:30px}.note{font-size:13px;margin-top:10px}
@media(max-width:1170px){dl{grid-template-columns:repeat(4,1fr)}}
@media(max-width:930px){
table,tbody,tr,td{display:block;background:transparent}thead{display:none}tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));
gap:5px 10px;border:1px solid var(--edge);border-radius:8px;margin:9px 0;padding:14px;background:var(--paper)}
td{padding:0;border:0}.num{color:var(--dim);grid-column:1;grid-row:1}.title,.links{grid-column:1/-1}
.outcome{grid-column:2;grid-row:1;text-align:right}.outcome small{display:inline;margin-left:6px}
td[data-key]::before{content:attr(data-key);display:inline-block;margin-right:7px;font-size:12px;color:var(--dim)}
.live{grid-template-columns:repeat(2,minmax(0,1fr))}.live div{grid-column:1/-1}}
@media(max-width:620px){main{padding-top:18px}section,dl{padding:14px}.numbers{gap:10px}
.numbers div,.numbers div:nth-child(-n+2){flex:1 1 42%}.numbers div:nth-child(n+3){flex-basis:27%}strong{font-size:22px}
dl{grid-template-columns:repeat(2,1fr)}.tools input[type=search]{flex-basis:100%}
.live{gap:8px}.live small{font-size:11px}nav{gap:8px 14px}.note{font-size:13px}}
</style></head>
<body><main>
<header><div><span class="eyebrow">FAST-RUA-4B-SFT　/　种子 0</span><h1>RoboLab-120 评测进度</h1></div>
<div><b class="$state">$phase</b><small>更新于 $updated</small></div></header>
<nav><a href="trials.csv" download>下载逐局 CSV</a><a href="../../tasks-120.html">中文任务清单</a>
<a href="https://arxiv.org/html/2612.06021v1#S4.SS3.p3" target="_blank" rel="noopener">论文 §4.3</a></nav>
<section><div class="numbers"><div>已判定<strong>$n / $total</strong></div>
<div>$label<strong>$rate</strong></div><div>成功<strong class="success">$wins</strong></div>
<div>失败<strong class="failed">$failures</strong></div><div>待判定<strong>$remain</strong></div></div>
<div class="track" aria-hidden="true"><i style="width:$win_width%"></i><i style="width:$fail_width%"></i></div>
<p>$message</p>
<p class="note">本次每项 1 局，论文 4B 的 18.3% 来自每项 2 个种子的评测。成功率只统计已判定局，按原生整局结果计分。阶段分用于查看部分进展，异常尝试单独记录。</p></section>
$live
<dl>$metrics</dl>
<div class="tools"><input type="search" id="q" aria-label="搜索任务" placeholder="搜索中文、任务 ID 或编号">
<select id="filter" aria-label="按结果筛选"><option value="">全部结果</option><option value="success">成功</option>
<option value="failed">失败</option><option value="running">运行中</option><option value="pending">待测</option></select>
<button type="button" id="clear">重置筛选</button>
<label id="autoLabel"><input id="auto" type="checkbox" checked>每 30 秒刷新</label>
<button type="button" onclick="location.reload()">立即刷新</button></div>
<div class="bar"><span id="count" aria-live="polite"></span><span>控制步显示已用步数和上限。耗时包含仿真启动和推理。</span></div>
<table><thead><tr><th style="width:6%">编号</th><th style="width:26%">任务</th><th style="width:12%">结果</th>
<th style="width:13%">控制步</th><th style="width:6%">轮数</th><th style="width:10%">耗时</th><th style="width:8%">阶段分</th><th>记录</th></tr></thead>
<tbody>$rows</tbody></table><p id="empty" hidden>没有匹配项，请重置筛选。</p></main>
<script>
const id = name => document.getElementById(name);
const q=id('q'), filter=id('filter'), auto=id('auto'), rows=[...document.querySelectorAll('tbody tr')];
const key='lab120-4b-s0';
try {
 const saved=JSON.parse(sessionStorage.getItem(key)||'{}');
 q.value=saved.q||''; filter.value=saved.filter||''; auto.checked=saved.auto!==false;
} catch {}
function update() {
 let n=0;
 const term=q.value.trim().toLowerCase();
 for (const row of rows) {
   row.hidden=!!((filter.value && row.dataset.state!==filter.value) ||
       !(row.id.toLowerCase()+' '+row.cells[0].textContent+' '+row.cells[1].textContent).toLowerCase().includes(term));
   if(!row.hidden)n++;
 }
 id('count').textContent='显示 '+n+' / '+rows.length+' 项';
 id('empty').hidden=n!==0;
 try { sessionStorage.setItem(key,JSON.stringify({q:q.value,filter:filter.value,auto:auto.checked})); } catch {}
}
function reset() { q.value=''; filter.value=''; update(); }
q.oninput=filter.onchange=auto.onchange=update; id('clear').onclick=reset;
const current=document.querySelector('.live h2 a');
if(current)current.onclick=reset;
update();
if ('$n'==='$total') id('autoLabel').hidden=true;
else setInterval(()=>{ if(auto.checked && ![q,filter].includes(document.activeElement) && !window.getSelection().toString()) location.reload(); },30000);
</script></body></html>
''')


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    status = read(BASE / 'status.json')
    rows = rows_for(status)
    output = io.StringIO(newline='')
    writer = csv.DictWriter(output, FIELDS, extrasaction='ignore')
    writer.writeheader()
    writer.writerows(rows)
    atomic(BASE / 'trials.csv', output.getvalue(), 'utf-8-sig')
    atomic(BASE / 'index.html', render(rows, status))


if __name__ == '__main__':
    main()
