"""Display flushed RuaHarness events for a single local pickup run."""
import json
import re
import time
from textwrap import indent


TOOLS = {
    "pick_object": "规划抓取并抬升", "pick_and_place": "复测目标并抓取放置", "release_here": "确认原位释放",
    "rim_pick": "复测并夹持容器边沿", "place": "补偿偏移后放置",
    "task": "读取任务", "state": "读取机械臂状态", "look": "查看相机画面",
    "find": "查找物体", "measure": "测量物体", "goto": "移动机械臂",
    "gripper": "控制夹爪", "home": "机械臂归位", "wait": "等待仿真步进",
    "image": "读取图像", "camera": "读取相机参数", "things": "查看已识别物体",
    "to_world": "转换为世界坐标", "to_pixel": "转换为像素坐标",
}
CAMERAS = {"head": "头部", "left_wrist": "左手腕", "right_wrist": "右手腕"}


def section(title):
    print(f"\n{'─' * 18}  {title}  {'─' * 18}", flush=True)


def display(text):
    # Model text and worker errors must not send escape sequences to the terminal.
    text = str(text)
    if len(text) > 6000:
        text = text[:6000] + "\n…（完整内容见运行记录）"
    return "".join(c for c in text if c.isprintable() or c in "\n\t")


def show_event(event):
    kind = event["kind"]
    if kind == "start":
        print("[仿真] 已收到初始画面", flush=True)
        if event.get("instruction"):
            print("[任务]", display(event["instruction"]), flush=True)
    elif kind == "context":
        print(f"[上下文] 预计输入 {event['estimated']}/{event['input_limit']} token，"
              f"本轮保留 {len(event['image_ids'])} 张图片，已归档 {event['archived']} 轮", flush=True)
    elif kind == "support_measurement":
        print(f"    放置目标中心和顶部 {event['support']} 米，估计误差 {event['err_mm']:.1f} mm", flush=True)
    elif kind == "pinch_contact":
        print(f"    外夹指垫有效重叠 {1000 * event['pad_overlap_m']:.1f} mm，"
              f"指间距 {1000 * event['width_m']:.1f} mm", flush=True)
    elif kind == "rim_contact":
        print(f"    估计夹持中心低于边沿 {1000 * event['estimated_depth_m']:.1f} mm，"
              f"指间距 {1000 * event['width_m']:.1f} mm", flush=True)
    elif kind == "pinch_graspgenx":
        print(f"    GraspGenX · {display(event['status'])} · 生成 {event.get('generated', 0)} 个姿态，"
              f"保留 {event.get('proposals', 0)} 个候选", flush=True)
        if event.get("error"):
            print("    改用几何规划", display(event["error"]), flush=True)
    elif kind == "pinch_candidates":
        print("    外夹最终选择", display(event.get("selected") or "无可执行姿态"), flush=True)
    elif kind == "rim_graspgenx":
        print(f"    GraspGenX · {display(event['status'])} · 背景 {event.get('background_points', 0)} 点 · "
              f"桌面检查额外排除 {event.get('table_only_rejected', 0)} 个 · "
              f"匹配 {event.get('matched_proposals', 0)} 个姿态", flush=True)
        if event.get("error"):
            print("    已退回几何规划", display(event["error"]), flush=True)
    elif kind in ("rim_plan", "pinch_plan") and "effective_depth_m" in event:
        print(f"    计划有效夹持深度 {1000 * event['effective_depth_m']:.1f} mm，"
              f"夹爪离桌 {1000 * event['table_clearance_m']:.1f} mm", flush=True)
    elif kind == "turn_start":
        section(f"第 {event['turn']} 轮")
        print("[决策模型] 正在选择操作…", flush=True)
    elif kind == "reply":
        text = event["text"]
        if event["calls"]:
            # Transformers also returns a copy of the tool calls in the text.
            # Show the actual Python passed to the worker once, on cell_start.
            text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
        print(f"[模型回复]  耗时 {event['seconds']:.2f} 秒", flush=True)
        if text.strip():
            print(indent(display(text.strip()), "    "), flush=True)
        elif not event["calls"]:
            print("    （空回复）", flush=True)
    elif kind == "object_tool":
        print(f"    {display(event['name'])} {display(event['arguments'])}", flush=True)
    elif kind == "decision":
        if event["error"]:
            print("    [反馈]", display(event["error"]), flush=True)
        if event["paused"]:
            print("    [暂时限制]", display(event["paused"]), flush=True)
    elif kind == "cell_start":
        print(indent(display(event["code"]), "    "), flush=True)
        print(f"\n[执行] 正在运行第 {event['cell']} 段 Python 代码…", flush=True)
    elif kind == "robot_call_start":
        name = display(event["name"])
        action = "检查可达性，不移动" if event["dry_run"] else TOOLS.get(name, "调用工具")
        print(f"  → 正在执行 robot.{name} · {action}", flush=True)
    elif kind == "sam3" and event["prompt"].get("text"):
        cam = display(event["cam"])
        print(f"    SAM3 · {CAMERAS.get(cam, cam)}相机 · {event['found']} 个候选区域", flush=True)
    elif kind == "measure":
        center = event.get("center")
        print(f"    估计物体中心 {display(center)} 米" if center else "    未测得中心位置", flush=True)
    elif kind == "gripper" and event.get("holding") is not None:
        print("    已夹住物体" if event["holding"] else "    夹爪未夹持物体", flush=True)
    elif kind in ("request", "robot_call_timing", "perception_unavailable") and event.get("error"):
        print("    [异常]", display(event["error"]), flush=True)
    elif kind == "cell_end":
        if event["error"] and not (event["stopped"] and event["error"].startswith("EpisodeOver:")):
            print("[Python 异常]", display(event["error"]), flush=True)
        steps = str(event["step"]) + (f"/{event['limit']}" if event["limit"] is not None else "")
        print(f"[执行结束] 耗时 {event['seconds']:.2f} 秒  ·  仿真步数 {steps}", flush=True)
        if event["stopped"]:
            print("[仿真] 本次任务已结束，正在保存结果…", flush=True)
    elif kind == "finish":
        print("[模型请求结束]", display(event["summary"]), flush=True)
    elif kind == "error":
        print("[运行异常]", display(event["traceback"].strip().splitlines()[-1]), flush=True)


class Progress:
    def __init__(self, results):
        self.results = results
        self.offsets = {}
        self.started = time.monotonic()
        self.next_notice = 30

    def update(self):
        # Reopen each time so startup, retries and process exit need no reader thread.
        for path in sorted(self.results.glob("*/events.jsonl")):
            with path.open("rb") as stream:
                stream.seek(self.offsets.get(path, 0))
                for line in stream:
                    if not line.endswith(b"\n"):
                        break  # Retry the partial record on the next poll.
                    self.offsets[path] = stream.tell()
                    try:
                        show_event(json.loads(line))
                    except (KeyError, TypeError, ValueError):
                        print("[提示] 跳过一条无法显示的进度记录", flush=True)
        elapsed = int(time.monotonic() - self.started)
        if not self.offsets and elapsed >= self.next_notice:
            print(f"[仿真] 正在等待初始画面，已等待 {elapsed} 秒…", flush=True)
            self.next_notice = elapsed + 30
