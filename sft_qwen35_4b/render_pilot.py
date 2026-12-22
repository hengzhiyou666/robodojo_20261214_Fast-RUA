"""Build the offline sample viewer and export the first pilot training decision."""
import base64
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def image_uri(folder, name):
    path = (folder / name).resolve(strict=True)
    if path.parent != folder / "images" or not path.is_file():
        raise ValueError(f"Unexpected image path in {folder.name}: {name}")
    raw = path.read_bytes()
    if raw.startswith(b"\xff\xd8\xff"):
        kind = "jpeg"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        kind = "png"
    else:
        raise ValueError(f"Expected a JPEG or PNG: {path}")
    return f"data:image/{kind};base64," + base64.b64encode(raw).decode("ascii")


def export_first(folder, row):
    """Keep the readable walkthrough and the exact JSON tied to the same row."""
    if row["id"] != "remote_lift":
        raise ValueError("Expected remote_lift on the first line of pilot50/train.jsonl")

    def block(value):
        return "```json\n" + json.dumps(value, ensure_ascii=False, indent=2) + "\n```"

    messages = row["messages"]
    sections = [
        "# 训练样本 01 · 抬起黑色遥控器",
        "[完整 JSON](remote_lift.json) · [逐条浏览](preview.html) · [训练集第 1 行](train.jsonl)",
        "这条样本训练模型根据已知信息选择下一步操作。图像是 RoboTwin 的初始画面。"
        "任务、历史调用、工具反馈和最后的答案是重新编写的示范，未在仿真中执行。",
        "[任务与历史](#history) · [监督目标](#target) · [系统提示词](#system) · "
        "[可用工具](#tools) · [元数据](#meta)",
        '<a id="history"></a>\n\n## 1. 任务与历史',
        "模型接收系统提示、可用工具、任务、图像和已有对话。下图是动作前的唯一一张图，"
        "手腕观察结果通过文字提供。",
    ]
    for i, message in enumerate(messages[1:-1], 1):
        if message["role"] == "user" and isinstance(message["content"], list):
            for part in message["content"]:
                if part["type"] == "image":
                    sections.append(f'![动作前的仿真画面]({part["image"]})')
        label = {"user": "任务与观测", "assistant": "历史调用", "tool": "工具反馈"}[message["role"]]
        sections.extend([f"### {label} · `messages[{i}]`", block(message)])
    sections.extend([
        '<a id="target"></a>\n\n## 2. 监督目标',
        "训练只对最后这次工具调用及结束符计算损失。JSON 记录函数名和参数，"
        "Qwen 聊天模板将它们编码成工具调用文本。",
        block(messages[-1]),
        "标注说明（仅供审阅）　" + row["meta"]["note"],
        '<a id="system"></a>\n\n## 3. 系统提示词',
        "下方是 `messages[0].content` 的完整原文，角色为 `system`。",
        "```text\n" + messages[0]["content"] + "\n```",
        '<a id="tools"></a>\n\n## 4. 当前可用工具',
        f'本轮共 {len(row["tools"])} 个工具。以下是 `tools` 字段的原始定义。',
        block(row["tools"]),
        '<a id="meta"></a>\n\n## 5. 元数据',
        "训练脚本用这些信息核验数据来源、物体编号和机械臂状态。"
        "`meta.note` 等元数据不会传给模型。",
        block({key: row[key] for key in ("id", "images", "meta")}),
    ])
    (folder / "remote_lift.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "remote_lift.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def render(root=ROOT):
    records, images = [], {}
    for group in ("pilot50", "current_tools"):
        folder = root / group
        for split in ("train", "val"):
            path = folder / (split + ".jsonl")
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                row = json.loads(line)
                last = row["messages"][-1]
                if last["role"] != "assistant" or len(last["tool_calls"]) != 1:
                    raise ValueError(f"Expected one final tool call at {path}:{number}")
                for name in row["images"]:
                    key = f"{group}/{name}"
                    if key not in images:
                        images[key] = image_uri(folder, name)
                records.append(dict(group=group, split=split, number=number, row=row))
    export_first(root / "pilot50", records[0]["row"])
    # HTML's script parser recognizes </script> even inside application/json.
    payload = json.dumps(dict(records=records, images=images), ensure_ascii=False, separators=(",", ":"))
    output = root / "pilot50" / "preview.html"
    output.write_text(PAGE.replace("{{DATA}}", payload.replace("<", r"\u003c")), encoding="utf-8")
    return output


PAGE = r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>机器人决策样本 · Qwen3.5-4B</title>
<style>
*{box-sizing:border-box}
:root{--ink:#162e36;--dim:#556c74;--green:#087762;--line:#d7e2e4;--mono:ui-monospace,Consolas,monospace}
body{margin:0;background:#f1f5f6;color:var(--ink);font:15px/1.55 system-ui,sans-serif}
main{max-width:1230px;margin:auto;padding:28px clamp(14px,3vw,40px) 42px}
header,.bar,.nav,.tabs,.top,summary,.section{display:flex;align-items:center;gap:10px}
header,.top,.nav,.bar{justify-content:space-between;flex-wrap:wrap}
h1{font-size:24px;margin:0;letter-spacing:.05em}
.meta,small{color:var(--dim);font-size:13px;overflow-wrap:anywhere}
.bar{margin-top:20px}
.tabs{padding:4px;gap:2px;background:#e0e9eb;border-radius:11px}
button,select{font:inherit;font-size:14px;color:inherit;background:white;cursor:pointer;border-radius:8px;border:1px solid var(--line);padding:8px 13px;max-width:100%}
.tabs button{border:0;background:transparent;color:var(--dim)}
.tabs [aria-pressed=true]{background:var(--ink);color:white}
button:hover:not(:disabled),select:hover{box-shadow:0 0 0 2px #28a58f55}
button:disabled{opacity:.42;cursor:default}
select{min-width:0;text-overflow:ellipsis}
.bar select{min-width:220px}
#origin{margin:10px 0 16px}
article,details{border:1px solid var(--line);background:white;border-radius:14px}
article{padding:20px;box-shadow:0 4px 15px #0c35370a}
.nav{padding-bottom:16px;border-bottom:1px solid var(--line);margin-bottom:18px}
.nav select{font-family:var(--mono);max-width:430px}
#counter{font-variant-numeric:tabular-nums;color:var(--dim);margin-right:6px}
.info{display:grid;grid-template-columns: minmax(0,.9fr) minmax(0,1.1fr);gap:24px}
.info:has(#media[hidden]){grid-template-columns:minmax(0,1fr)}
figure{margin:0 0 8px}
figure button{display:block;padding:0;width:100%;border:none;background:#ebf0f1;cursor:zoom-in;overflow:hidden}
img{width:100%;object-fit:contain;display:block;max-height:395px}
figcaption{color:var(--dim);padding:6px 0 0;font-size:13px;overflow-wrap:anywhere}
.section{font-weight:650;font-size:14px;letter-spacing:.04em;margin:0 0 8px}
.turn{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55;margin-bottom:12px}
.past{padding:8px 12px;background:#f1f5f6;border-left:3px solid #98aeb2;border-radius:4px;font-size:14px}
.past small{display:block;font-weight:600;margin-bottom:4px}
.target{padding:16px 18px;background:#103a36;color:#f5fffa;border-radius:11px;margin-top:14px}
.target .section{color:#a6dfcd;font-size:13px}
#fn{font:600 19px/1.6 var(--mono);color:#97f0c8;overflow-wrap:anywhere}
pre{font:14px/1.55 var(--mono);margin:0;white-space:pre-wrap;overflow-wrap:anywhere}
#note{border-left:3px solid #29ac8c;padding:5px 0 5px 12px;margin:14px 0 0;overflow-wrap:anywhere}
.source{margin-top:15px;padding-top:12px;border-top:1px solid var(--line)}
details{margin-top:10px;overflow:hidden}
summary{cursor:pointer;justify-content:space-between;padding:13px 18px;font-weight:550;list-style:none;font-size:14px}
summary::after{content:"＋";color:var(--green)}
details[open] summary::after{content:"－"}
details pre{max-height:62vh;overflow:auto;padding:15px 18px;background:#f8fbfb;border-top:1px solid var(--line)}
dialog{padding:10px;border:none;border-radius:12px;max-width:95vw;cursor:zoom-out}
dialog::backdrop{background:#021c22cc}
dialog img{max-height:85vh;width:min(90vw,1120px)}
footer{margin-top:15px}
@media(max-width:760px){
  .info{grid-template-columns:minmax(0,1fr);gap:10px}
  main{padding-top:16px} article{padding:14px}
  .nav select,.bar select{width:100%;max-width:100%}
  .bar button{padding:7px 10px}
  .nav .top{width:100%}
  h1{font-size:21px}
}
</style></head>
<body><main>
<header><h1>机器人决策样本</h1><span class="meta">Qwen3.5-4B　·　关闭思考　·　离线浏览</span></header>
<div class="bar">
  <div class="tabs" role="group" aria-label="选择数据集">
    <button id="pilot50">新样本</button><button id="current_tools">原合成样本</button>
  </div>
  <div class="tabs" role="group" aria-label="选择训练或验证集">
    <button id="train">训练</button><button id="val">验证</button>
  </div>
  <select id="filter" aria-label="按目标工具筛选"></select>
</div>
<p class="meta" id="origin"></p>
<article>
  <div class="nav">
    <select id="jump" aria-label="跳到指定样本"></select>
    <div class="top"><span id="counter" aria-live="polite"></span>
      <button id="prev">← 上一条</button><button id="next">下一条 →</button>
    </div>
  </div>
  <div class="info">
    <div id="media"></div>
    <div>
      <h2 class="section">任务与当前观测</h2><div id="history"></div>
      <section class="target"><h2 class="section">目标工具调用</h2><div id="fn"></div><pre id="args"></pre></section>
      <div id="note"></div>
    </div>
  </div>
  <div class="meta source" id="source"></div>
</article>
<details open><summary>系统提示词原文</summary><pre id="system"></pre></details>
<details><summary id="toolcount">当前工具定义</summary><pre id="tools"></pre></details>
<details><summary>完整样本 JSON</summary><pre id="json"></pre></details>
<footer class="meta">训练只监督最后一次工具调用与结束符。按 ← 或 → 切换样本，点击图片放大。这里不会执行机械臂动作。</footer>
<dialog id="zoom" aria-label="放大预览，点击图片或按 Esc 关闭"><img id="large" alt="放大图像"></dialog>
<noscript>请在浏览器中允许此本地文件运行 JavaScript 以查看样本。</noscript>
</main>
<script type="application/json" id="data">{{DATA}}</script>
<script>
"use strict";
const {records,images}=JSON.parse(document.getElementById("data").textContent);
const el=id=>document.getElementById(id);
const add=(parent,tag,txt="")=>{
  const node=document.createElement(tag); node.textContent=txt; parent.append(node); return node;
};
const fmt=obj=>typeof obj==="string"?obj:JSON.stringify(obj,null,2);
const action=r=>r.row.messages.at(-1).tool_calls[0].function;
const body=m=>Array.isArray(m.content)?m.content.map(p=>p.text??(p.type==="image"?"[图像]":fmt(p))).join("\n"):fmt(m.content??"");
let group="pilot50",split="train",position=0,visible=[];
const groups={pilot50:"新样本",current_tools:"原合成样本"},splits={train:"训练",val:"验证"};
function update(reset=true){
  const all=records.filter(r=>r.group===group);
  const subset=all.filter(r=>r.split===split);
  for (const [name,label] of Object.entries({...groups,...splits})){
    const b=el(name);
    b.setAttribute("aria-pressed",name===group||name===split);
    b.textContent=label+" "+(groups[name]?records.filter(r=>r.group===name):all.filter(r=>r.split===name)).length;
  }
  el("origin").textContent=group==="pilot50"?
    "图片来自仿真初始场景。任务、历史调用和工具反馈是合成示范，未经物理执行。中文说明仅供审阅。":
    "任务和机器人状态由工程脚本合成。两张几何图用于图像编码检查，其余样本只有文字。";
  const select=el("filter");
  if(reset){
    select.replaceChildren(new Option("全部目标工具",""));
    const names=subset.map(r=>action(r).name);
    for(const name of [...new Set(names)].sort())select.add(new Option(name+" ("+names.filter(n=>n===name).length+")",name));
  }
  visible=subset.filter(r=>!select.value||action(r).name===select.value);
  el("jump").replaceChildren(...visible.map((r,i)=>new Option(String(r.number).padStart(2,"0")+"  "+r.row.id,i)));
  show(0);
}
function show(i){
  if(i<0||i>=visible.length)return;
  position=i;
  const r=visible[i], row=r.row, meta=row.meta, fn=action(r);
  el("jump").selectedIndex=i;
  el("counter").textContent=(i+1)+" / "+visible.length;
  el("prev").disabled=i===0; el("next").disabled=i===visible.length-1;
  const media=el("media");
  media.replaceChildren(); media.hidden=!row.images.length;
  row.images.forEach(name=>{
    const fig=add(media,"figure"),btn=add(fig,"button"),img=add(btn,"img");
    img.src=images[group+"/"+name];img.alt="样本 "+row.id+" 场景";
    btn.onclick=()=>{el("large").src=img.src;el("zoom").showModal()};
    add(fig,"figcaption",name);
  });
  const history=el("history");
  history.replaceChildren();
  for(const m of row.messages.slice(0,-1)){
    if(m.role==="system")continue;
    const turn=add(history,"div");turn.className="turn";
    if(m.role!=="user"){
      turn.classList.add("past");add(turn,"small",m.role==="tool"?"工具反馈":"历史调用");
    }
    turn.append(document.createTextNode(body(m)));
    for(const call of m.tool_calls||[])add(turn,"pre",JSON.stringify(call.function));
  }
  el("fn").textContent=fn.name;
  el("args").textContent=fmt(fn.arguments);
  el("note").hidden=!meta.note;
  el("note").textContent=meta.note?"标注说明　"+meta.note:"";
  el("source").textContent=[group+"/"+split+".jsonl　第 "+r.number+" 行",meta.benchmark,meta.episode].filter(Boolean).join("　·　");
  el("system").textContent=row.messages.filter(m=>m.role==="system").map(body).join("\n\n");
  el("toolcount").textContent="当前工具定义（"+row.tools.length+" 个）";
  el("tools").textContent=fmt(row.tools);el("json").textContent=fmt(row);
  for(const pre of document.querySelectorAll("details pre"))pre.scrollTop=0;
}
for(const key of Object.keys(groups))el(key).onclick=()=>{group=key;update()};
for(const key of Object.keys(splits))el(key).onclick=()=>{split=key;update()};
el("filter").onchange=()=>update(false);el("jump").onchange=e=>show(Number(e.target.value));
el("prev").onclick=()=>show(position-1);el("next").onclick=()=>show(position+1);
el("zoom").onclick=()=>el("zoom").close();
document.addEventListener("keydown",e=>{
  if(e.target.tagName==="SELECT"||el("zoom").open||e.altKey||e.ctrlKey||e.metaKey)return;
  if(e.key==="ArrowLeft")show(position-1);
  if(e.key==="ArrowRight")show(position+1);
});
update();
</script></body></html>"""


if __name__ == "__main__":
    print(render())
