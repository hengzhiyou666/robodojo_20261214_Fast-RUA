#!/usr/bin/env python3
"""Verify and export local RoboDojo comparisons from GROUP.log launcher logs.

Example: python3 scripts/decision_report.py output/my_trials --groups A B C D
Put one log per group in each task/seed/layout directory, or in the root for
a single comparison. Re-run as groups finish. Only completed trials are scored.
"""
import argparse
from collections import Counter
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


NATIVE = Path(__file__).resolve().parents[1] / "3_benchmark/RoboDojo/eval_result/RoboDojo"
CAMERAS = ("head", "left_wrist", "right_wrist")
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def probe(path):
    """Count decoded frames, including for badly truncated MP4 containers."""
    cmd = ["ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,codec_name,pix_fmt",
           "-of", "json", str(path)]
    stream, = json.loads(subprocess.check_output(cmd))["streams"]
    count, rate = int(stream["nb_read_frames"]), Fraction(stream["avg_frame_rate"])
    if count <= 0 or rate <= 0:
        raise ValueError(f"无有效帧 {path}")
    return count, rate, stream["width"], stream["height"], stream["codec_name"], stream["pix_fmt"]


def video(files, folder, *, reuse=False):
    """Synchronize the head and two wrist recordings without synthesizing video frames."""
    streams = [probe(f)[:4] for f in files]
    if len(set(streams)) != 1:
        raise ValueError(f"三路相机录制不匹配 {streams}")
    count, rate, width, height = streams[0]
    expected = (count, rate, 1440, 720, "h264", "yuv420p")
    movie, poster = folder / "video.mp4", folder / "poster.jpg"
    if (reuse and movie.exists() and poster.exists() and
            min(movie.stat().st_mtime, poster.stat().st_mtime) >= max(f.stat().st_mtime for f in files)
            and probe(movie) == expected and probe(poster)[2:4] == (width, height)):
        return round(float(count / rate), 2)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-filter_complex_threads", "2"]
    for path in files:
        cmd.extend(["-threads", "1", "-i", str(path)])
    graph = ["[0:v]split=2[head][raw]", f"[raw]select=eq(n\\,{count - 1})[still]"]
    for source, size, label, name in (("head", "960:720", "主相机", "h"), ("1:v", "480:360", "左腕", "l"),
                                      ("2:v", "480:360", "右腕", "r")):
        text = (f",drawtext=fontfile={FONT}:text={label}:x=14:y=14:fontsize=20:fontcolor=white:"
                "box=1:boxcolor=0x102032@0.72:boxborderw=6") if FONT.exists() else ""
        graph.append(f"[{source}]setpts=PTS-STARTPTS,scale={size}:force_original_aspect_ratio=decrease,"
                     f"pad={size}:(ow-iw)/2:(oh-ih)/2,setsar=1{text}[{name}]")
    graph.extend(["[l][r]vstack=2[w]", "[h][w]hstack=2,format=yuv420p[movie]"])
    with TemporaryDirectory(dir=folder) as tmp:
        mp4, jpg = Path(tmp) / movie.name, Path(tmp) / poster.name
        subprocess.run([*cmd, "-filter_complex", ";".join(graph), "-map", "[movie]", "-an", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "17", "-threads", "2", "-movflags", "+faststart", str(mp4),
                        "-map", "[still]", "-frames:v", "1", "-threads", "1", "-q:v", "2", str(jpg)], check=True)
        if probe(mp4) != expected or probe(jpg)[2:4] != (width, height):
            raise ValueError(f"合成视频或末帧校验失败 {folder}")
        mp4.replace(movie)
        jpg.replace(poster)
    return round(float(count / rate), 2)


def metrics(events, messages):
    # Only an explicit verify_placement result can confirm a relation.
    # A successful open, a new frame or the absence of a tool error cannot.
    calls = {c["id"]: c["function"]["name"] for m in messages for c in m.get("tool_calls") or []}
    confirmations = {"yes": 0, "no": 0, "unknown": 0}
    for m in messages:
        if m["role"] == "tool" and calls.get(m["tool_call_id"]) == "verify_placement":
            try:
                data = json.loads(m["content"])
            except json.JSONDecodeError:  # errors are returned as plain text
                continue
            if isinstance(data, dict):
                verified = data.get("relation_verified")
                confirmations["yes" if verified is True else "no" if verified is False else "unknown"] += 1
    decisions = [e for e in events if e["kind"] == "decision"]
    errors = [e["error"] for e in decisions if e["error"]]
    return dict(
        calls=Counter(e["name"] for e in decisions),
        failures=len(errors),
        blocked=sum(error.startswith("Blocked:") for error in errors),
        no_step_repeats=sum((a["step"], a["name"]) == (b["step"], b["name"])
                            for a, b in zip(decisions, decisions[1:])),
        waits=sum(e["kind"] == "robot_call_start" and e["name"] == "wait" and not e.get("dry_run")
                  for e in events),
        releases=sum(e.get("status") == "released_unverified" for e in events),
        placement_checks=confirmations,
        model_seconds=round(sum(e["seconds"] for e in events if e["kind"] == "reply"), 2),
        graspgenx=Counter(e["status"] for e in events if e["kind"] in ("pinch_graspgenx", "rim_graspgenx")),
        pinch_selected=Counter(e["selected"] for e in events if e["kind"] == "pinch_candidates" and e.get("selected")),
    )


def collect(log, native=NATIVE):
    """Return None for pending groups. Inconsistent recorded evidence is an error."""
    text = log.read_text(errors="replace") if log.exists() else ""
    paths = re.findall(r"^\[运行目录\][ \t]+(.+)$", text, flags=re.M)
    if not paths:
        return None
    run_name, = paths
    run = Path(run_name.strip())
    episodes = list((run / "results").glob("*/result.json"))
    if not episodes:
        return None
    episode, = episodes
    r = json.loads(episode.read_text())
    if not r.get("turns") or r.get("end") in {"error", "gateway_error"}:
        raise ValueError(f"没有有效决策或服务异常，不能计分 {log}")
    adapter = re.search(r"^\[LoRA\][ \t]+(.+)$", text, flags=re.M)
    if adapter:
        server_log = run / "model-server.log"
        active = f"[LoRA active] {adapter[1].strip()}"
        if not server_log.is_file() or active not in server_log.read_text(errors="replace").splitlines():
            raise ValueError(f"无法确认 LoRA 已生效 {log}")
    task, seed, layout = r["task"], r["seed"], r["layout"]
    settings = r["settings"]
    profile = settings.get("decision_profile", "guided")
    requested = re.search(r"^\[决策模型\].+ +· +(\w+)$", text, flags=re.M)
    if requested and requested[1] != profile:
        raise ValueError(f"请求的决策模式和实际模式不一致 {log}")
    results = list((native / task / "RuaHarness/arx_x5").glob(f"{seed}_*/{run.name}/_result.json"))
    if not results:
        return None
    result, = results
    verdict = json.loads(result.read_text())
    detail, = verdict["details"].values()
    if not (verdict["eval_time"] == 1 and detail["layout_id"] == layout
            and type(r["success"]) is bool and detail["success"] is r["success"]
            and verdict["success_rate"] == int(r["success"])
            and isclose(verdict["score"], 100 * detail["score"], abs_tol=1e-6)):
        raise ValueError(f"评测器与本局记录不一致 {log}")
    events = episode.with_name("events.jsonl")
    stats = metrics(list(map(json.loads, events.read_text().splitlines())),
                    json.loads(episode.with_name("transcript.json").read_text()))
    sources = []
    for camera in CAMERAS:
        source, = result.parent.glob(f"episode_*_cam_{camera}_*.mp4")
        sources.append(source)
    folder = log.with_suffix("")
    folder.mkdir(exist_ok=True)
    prior = folder / "episode.json"
    video_seconds = video(sources, folder, reuse=prior.is_file() and prior.read_bytes() == episode.read_bytes())
    for source, dest in ((result, "score.json"), (episode, "episode.json"), (events, "events.jsonl")):
        shutil.copy2(source, folder / dest)
    return dict(group=log.stem, task=task, seed=seed, layout=layout, instruction=r["instruction"],
                local_instruction=bool(re.search(r"^\[本地诊断\]", text, re.M)),
                profile=profile, model=settings["model"],
                adapter=adapter[1] if adapter else None, steps=r["step"], turns=r["turns"],
                seconds=r["seconds"], end=r["end"], final_posture=r.get("final_posture"),
                success=r["success"], score=verdict["score"], video_seconds=video_seconds,
                episode=str(episode), native_verdict=str(result), video=str(folder / "video.mp4"), **stats)


def report(root, groups, native=NATIVE):
    batches = sorted({log.parent for group in groups for log in root.rglob(f"{group}.log")})
    if not batches:
        raise ValueError(f"未找到指定组的运行日志 {root}")
    rows, pending = [], []
    md = ["# RoboDojo 本地决策对照", "",
          "得分以本局仿真评测器为准。短指令仅用于本地诊断。空缺组不计分。", "",
          "复查确认仅计放置复查明确返回关系成立的次数。释放后仍需验证。"
          "报错包括参数拒绝和运动失败。原步重复指连续两次同名决策且仿真步数未变。"
          "等待记录显式调用 wait 的次数。整局耗时包含模型响应时间。", ""]
    for batch in batches:
        matched = []
        for group in groups:
            log = batch / f"{group}.log"
            row = collect(log, native)
            if row:
                matched.append(row)
            else:
                pending.append(str(log.relative_to(root)))
        if not matched:
            continue
        first = matched[0]
        criteria = ("task", "seed", "layout", "local_instruction", "instruction")
        if any(any(r[k] != first[k] for k in criteria) for r in matched):
            raise ValueError(f"同一目录的任务、种子、布局或指令不同 {batch}")
        if len({r["episode"] for r in matched}) != len(matched):
            raise ValueError(f"多个组指向同一局 {batch}")
        mode = "含短指令" if first["local_instruction"] else "无额外短指令"
        md += [f"## {first['task']} · 种子 {first['seed']} · 布局 {first['layout']} · {mode}", "",
               "| 组 | 模型 | 模式 | 得分 | 成功 | 决策轮 | 仿真步 | 释放 | 复查确认 | 报错 | 原步重复 | 等待 | 耗时（秒） | 录像 |",
               "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for r in matched:
            folder = Path(r["video"]).parent.relative_to(root)
            name = Path(r["model"]).name
            if r["adapter"]:
                name += " + " + Path(r["adapter"]).parent.name
            md.append(f"| {r['group']} | {name} | {r['profile']} | [{r['score']:g}]({folder}/score.json) | "
                      f"{'是' if r['success'] else '否'} | {r['turns']} | {r['steps']} | {r['releases']} | "
                      f"{r['placement_checks']['yes']} | {r['failures']} | {r['no_step_repeats']} | "
                      f"{r['waits']} | {r['seconds']:.1f} | [视频]({folder}/video.mp4) |")
        md += ["", "| 组 | 模型响应合计（秒） | 受阻 | GraspGenX 运行状态 | 外夹最终方案 | 结束原因 |",
               "|---|---:|---:|---|---|---|"]
        for r in matched:
            gen, picks = ("、".join(f"{k} × {n}" for k, n in r[field].items()) or "无记录"
                          for field in ("graspgenx", "pinch_selected"))
            md.append(f"| {r['group']} | {r['model_seconds']:.1f} | {r['blocked']} | {gen} | {picks} | {r['end']} |")
        md.append("")
        rows.extend(matched)
    if pending:
        md += ["未获得完整评测记录的组有 " + "、".join(pending) + "。", ""]
    data = {"runs": rows, "pending": pending}
    (root / "summary.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    (root / "report.md").write_text("\n".join(md))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--groups", nargs="+", default=["A", "B", "C", "D"])
    parser.add_argument("--require-all", action="store_true", help="Exit nonzero if any group is unfinished")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[\w-]+", group) for group in args.groups):
        parser.error("Use group names with letters, digits, underscores and dashes")
    data = report(args.directory.resolve(), args.groups)
    print(f"已核验 {len(data['runs'])} 局，缺少 {len(data['pending'])} 局。详见 {args.directory/'report.md'}")
    if args.require_all and data["pending"]:
        raise SystemExit(1)
