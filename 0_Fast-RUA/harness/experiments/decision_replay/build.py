"""Reconstruct a pre-grasp RoboDojo decision trace without running a simulator.

Run in the harness directory with PYTHONPATH=src. For the recorded-policy
pass, point PYTHONPATH at the source tree used for the recorded episode.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from rua_harness.robot.results import Mask, Thing
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.context_manager.history import omit_rejected_calls, project, turn_starts
from rua_harness.runtime.context_manager.manager import _checkpoint, _clip_old_output, _current_policy
from rua_harness.runtime.conversation import Conversation, Picture
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.llm import Gateway
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.runtime.task_constraints import task_constraints
from rua_harness.vision.cameras import HEAD_FOCAL, HEAD_POSE, Camera


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def is_positive_id(value):
    return type(value) is int and value > 0


def no_dispatch(*_args, **_kwargs):
    raise AssertionError("Decision replay cannot call robot tools.")


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def turn_results(message):
    """Read only measured Things from the archived public tool history."""
    try:
        answer, _ = json.JSONDecoder().raw_decode(message["content"])
    except ValueError:
        return []
    if not isinstance(answer, dict):
        return []
    if "objects" in answer and isinstance(answer["objects"], list):
        candidates = answer["objects"]
    else:
        candidates = [answer.get("object", answer)]
    return [obj for obj in candidates if isinstance(obj, dict) and is_positive_id(obj.get("object_id"))
            and obj.get("center_m") and obj.get("size_m")]


def projected_mask(obj, rgb, camera, boxes, frame_id):
    """Recover an interior RGB sample. Original SAM3 pixel masks were not saved."""
    xy = camera.pixel(obj.center_xyz)
    if xy is None:
        return
    x, y = np.rint(xy).astype(int)
    width, height = camera.width, camera.height
    if not 6 < x < width - 7 or not 6 < y < height - 7:
        return
    fitted = [(score, box) for score, box in boxes
              if box[0] + 3 <= x <= box[2] - 3 and box[1] + 3 <= y <= box[3] - 3]
    if not fitted:
        return
    score, box = max(fitted)
    radius = int(min(x - box[0], box[2] - x, y - box[1], box[3] - y, 6))
    if radius < 4:
        return
    # Only use the centre well within the logged box. Confirm that a measured
    # 3-D footprint projects to that area before treating it as appearance evidence.
    extent = np.array(list(product((-.5, .5), repeat=3))) * np.asarray(obj.size)
    projection, depth = camera.project(extent + np.asarray(obj.center_xyz))
    if np.any(depth <= 0):
        return
    low, high = projection.min(axis=0), projection.max(axis=0)
    if np.any(low > (x - radius, y - radius)) or np.any(high < (x + radius, y + radius)):
        return
    pixels = np.zeros(rgb.shape[:2], dtype=bool)
    pixels[y - radius:y + radius + 1, x - radius:x + radius + 1] = True
    region = (x - radius, y - radius, x + radius, y + radius)
    obj.masks["head"] = Mask(obj.id, "head", obj.label, score, pixels, region, xy,
                             int(pixels.sum()), seq=obj.seq, frame_id=frame_id)
    obj.frame_ids["head"] = frame_id


_HAND = re.compile(
    r"^(left|right) grasp=\(([^)]+)\) pitch,yaw,roll=([0-9,.\-]+) opening=([.0-9]+) "
    r"holding estimate=False from start=([.0-9]+)m/([.0-9]+)deg$",
    re.M,
)


class Trace:
    """One recorded, empty-handed prefix. Do not replay any motion or load state."""

    def __init__(self, folder):
        self.folder = folder
        self.events = json_lines(folder / "events.jsonl")
        self.start = next(e for e in self.events if e["kind"] == "start")
        self.config = next(e for e in self.events if e["kind"] == "local_tool_config")["config"]
        settings = self.start["settings"]
        recorded = json.loads((folder / "transcript.json").read_text(encoding="utf-8"))
        self.turns = turn_starts(recorded)
        self.states = {s["step"]: s for s in json_lines(folder / "states.jsonl")}
        self.conversation = Conversation(recorded[0]["content"], images_max=settings["images_max"],
                                         images_low=settings["images_low"], bytes_max=settings["images_bytes_max"])
        for index, message in enumerate(recorded):
            if not isinstance(message["content"], list):
                continue
            restored = []
            for part in message["content"]:
                if part["type"] != "picture":
                    restored.append(part)
                    continue
                key = part["number"]
                source = (folder / part["file"]).resolve()
                if not source.is_relative_to(folder.resolve()):
                    raise ValueError(f"Image escapes recording: {source}")
                pic = Picture(key, "", source.read_bytes(), pinned=index < self.turns[0])
                self.conversation.pictures[key] = pic
                restored.append({"type": "image_url", "image_url": {"url": pic.url}, "_picture": key})
            message["content"] = restored
        self.recorded = recorded
        self.all_contexts = {e["turn"]: e for e in self.events if e["kind"] == "context"}
        self.replies = {e["turn"]: e for e in self.events if e["kind"] == "reply"}
        self.decisions = {e["turn"]: e for e in self.events if e["kind"] == "decision"}
        self.tool_calls = {e["turn"]: e for e in self.events if e["kind"] == "object_tool"}
        self.frames = {}
        for path in (folder / "frames").glob("action*_head.jpg"):
            found = re.fullmatch(r"action(\d+)_\d+_head.jpg", path.name)
            if found:
                self.frames[int(found[1])] = path

    def prefix(self, turn):
        if turn not in self.all_contexts:
            raise ValueError(f"No context record for turn {turn}")
        return self.recorded[:self.turns[turn - 1]]

    def public_snapshot(self, turn, *, infer_appearance):
        ctx = self.all_contexts[turn]
        step = int(re.search(r"Robot state after turn \d+, step (\d+)", ctx["robot_state"])[1])
        state = self.states[step]
        seq = state["seq"]
        hands = {}
        for arm, at, angles, opening, offset, rotation in _HAND.findall(ctx["robot_state"]):
            hands[arm] = NS(at=tuple(map(float, at.split(","))), angles=tuple(map(float, angles.split(","))),
                            gripper=float(opening), goal=float(state[f"{arm}_ee_joint_state"][0]), holding=False,
                            home_dist_m=float(offset), home_turn_deg=float(rotation))
        if set(hands) != {"left", "right"} or any(h.gripper < .95 for h in hands.values()):
            raise ValueError("This replay supports only the recorded pre-grasp, open-hand states.")
        candidates, labels = {}, {}
        for index, message in enumerate(self.prefix(turn)):
            if message["role"] == "tool":
                found = turn_results(message)
                for obj in found:
                    candidates[obj["object_id"]] = obj
                prev = self.recorded[index - 1].get("tool_calls", ())
                if found and len(prev) == 1 and prev[0]["function"]["name"] == "find_objects":
                    query = json.loads(prev[0]["function"]["arguments"]).get("text")
                    if isinstance(query, str):
                        for obj in found:
                            labels[obj["object_id"]] = query
        current = {}
        for ident, obs in candidates.items():
            if obs["frame"] != seq or not re.search(rf"^object_id={ident} center=", ctx["robot_state"], re.M):
                continue
            match = re.search(rf"^object_id={ident} center=.*? grip_yaw=([0-9.\-]+)",
                              ctx["robot_state"], re.M)
            current[ident] = Thing(ident, labels.get(ident, ""), True, tuple(obs["center_m"]), obs["top_m"],
                                   tuple(obs["size_m"]), float(match[1]) if match else None,
                                   views=obs["views"], on=obs["on"], on_z=obs.get("support_z_m"),
                                   err_mm=obs.get("err_mm"), warning=obs.get("warning"), seq=seq, step=step)
        snap = NS(seq=seq, step=step, step_limit=None, pictures_behind=0, images={}, arms=hands)
        if infer_appearance and current:
            action = max((t for t in self.frames if t < turn), default=None)
            frame = self.frames[action] if action is not None else self.folder / "pictures/001_start_head.jpg"
            rgb = read_rgb(frame)
            camera = Camera("head", HEAD_FOCAL, HEAD_POSE, width=rgb.shape[1], height=rgb.shape[0])
            prior_t = self.all_contexts[action]["t"] if action is not None else 0
            boxes = [(item[0], tuple(item[1])) for row in self.events
                     if row["kind"] == "sam3" and row["cam"] == "head" and prior_t <= row["t"] < ctx["t"]
                     for item in row["top"]]
            for obj in current.values():
                projected_mask(obj, rgb, camera, boxes, frame.name)
            snap.images["head"] = rgb
        return snap, current, hands

    def session(self, turn, infer_appearance):
        snap, current, hands = self.public_snapshot(turn, infer_appearance=infer_appearance)
        def state():
            return NS(arms=hands, step=snap.step, step_limit=None)
        host = NS(snap=snap, rig=NS(arms=tuple(hands)), _things=lambda: list(current.values()), _state=state,
                  driver=NS(holding=lambda arm: hands[arm].holding))
        session = NS(host=host, instruction=self.start["instruction"], step=snap.step, bench="robodojo",
                     private_terminal_feedback=False, over=False,
                     manipulation=NS(carries={}, last_release=None,
                                     context_state=lambda: dict(carries=[], failures=[])))
        context = ContextManager()
        actions = ManagedActions(session, no_dispatch, {}, lambda *_: None, context=context)
        return context, actions

    def restore_actions(self, turn, *, recorded):
        context, actions = self.session(turn, infer_appearance=not recorded)
        session = actions.session
        review = actions.api.review
        prior = self.decisions.get(turn - 1, {})
        call = self.tool_calls.get(turn - 1, {})
        name, args, error = call.get("name"), call.get("arguments", {}), prior.get("error")
        actions.progress.update(name, args, error, session, review)
        actions.guard.stalled = prior.get("stalled", 0)
        actions.observations.paused.update(prior.get("observation_pause", ()))
        # Apply the actually recorded cooldowns. The revised policy can still
        # suppress additional tools via its own guard on this same state.
        production = actions._paused
        paused_before = set(prior.get("paused", ()))
        actions._paused = lambda limits: production(limits) | paused_before
        if not recorded:
            context.robot.observe(turn - 1, session)
            if error and error.startswith("Invalid arguments:") and name:
                actions.tools(TOOLS)
                actions.feedback(name, args, error, turn - 1, session.step, True)
                actions.guard.stalled = prior["stalled"]
        return context, actions

    def history(self, turn, tools, paused):
        ctx = self.all_contexts[turn]
        conv = self.conversation
        conv.messages = self.prefix(turn)
        dropped = {k for i, c in self.all_contexts.items() if i <= turn for k in c["images_removed"]}
        view = project(conv, 0, dropped)
        first = view.turns[0] if view.turns else len(view.messages)
        count = ctx["archived"]
        cut = view.turns[count] if view.turns else first
        names = {t["function"]["name"] for t in tools}.union(paused)
        expected = set(ctx["image_ids"])
        messages = view.messages
        if ctx["clipped_before"]:
            end = view.turns[ctx["clipped_before"]]
            messages = [dict(m, content=_clip_old_output(m["content"]))
                        if i < end and m["role"] == "tool" else m for i, m in enumerate(messages)]
        history = messages[:first]
        if count:
            history.append(dict(role="user", content=_checkpoint(conv.messages, cut, count,
                                                                  paused, names)))
        history.extend(omit_rejected_calls(messages[cut:], paused, names))
        got = {int(p["text"].split()[1][:-1]) for m in history if isinstance(m["content"], list)
               for p in m["content"] if p["type"] == "text" and re.match(r"^\[picture \d+:", p["text"])
               and int(p["text"].split()[1][:-1]) not in dropped}
        if got != expected:
            raise ValueError(f"Image inventory differs from recorded request {turn}: {got} vs {expected}")
        return history

    def request(self, turn, *, recorded):
        saved = self.all_contexts[turn]
        context, actions = self.restore_actions(turn, recorded=recorded)
        tools = actions.tools(TOOLS)
        if recorded:
            by_name = {t["function"]["name"]: t for t in tools}
            allowed = saved["available_tools"]
            if set(by_name) != set(allowed):
                raise ValueError(f"Could not reconstruct baseline tool schema for turn {turn}: "
                                 f"old-only={set(allowed) - set(by_name)} reconstructed-only={set(by_name) - set(allowed)}")
            tools = [by_name[name] for name in allowed]
            paused = actions.paused
            messages = self.history(turn, tools, paused)
            policy, suffix = _current_policy(self.recorded[0]["content"], "", "", tools, paused)
            if suffix:
                policy = policy.removesuffix("\n\n" + suffix)
            messages[0] = dict(role="system", content=policy + "\n\n" + saved["tool_prompt"])
            messages.append(dict(role="user", content=saved["robot_state"]))
        else:
            self.conversation.messages = self.prefix(turn)
            self.conversation.messages[0] = dict(role="system", content=system_prompt("managed"))
            context.forgotten = saved["archived"]
            context.clipped_before = saved["clipped_before"]
            context.dropped = {k for i, c in self.all_contexts.items() if i <= turn for k in c["images_removed"]}
            tools, messages = context.for_decision(self.conversation, actions, TOOLS,
                                                    remaining_turns=saved["replies_left"])
            if context.stats["image_ids"] != saved["image_ids"]:
                raise ValueError("Revised request retained different images. Paired replay requires the same views.")
        actual = self.tool_calls[turn]
        entry = dict(messages=messages, tools=tools,
                     recorded=dict(name=actual["name"], arguments=actual["arguments"],
                                   error=self.decisions[turn].get("error")))
        entry["public_color_queries"] = self.color_queries(turn)
        entry["order"] = list(task_constraints(self.start["instruction"]).color_order)
        if recorded:
            entry["reconstruction"] = self.wire_size(turn, messages, tools)
        else:
            entry["provenance"] = "Live transcript, saved RGB, projected-centre color inside logged SAM3 boxes"
            entry["state"] = context.stats["robot_state"]
        return entry

    def color_queries(self, turn):
        """Independent scoring reference from the episode's actual typed searches."""
        evidence = {}
        for i, call in self.tool_calls.items():
            if i >= turn or call["name"] != "find_objects" or self.decisions[i].get("error"):
                continue
            parts = call["arguments"]["text"].lower().split()
            if len(parts) < 2 or parts[0] not in task_constraints(self.start["instruction"]).color_order:
                continue
            answer = self.recorded[self.turns[i - 1] + 1]
            found = turn_results(answer)
            if len(found) > 1:
                boxes = [e["top"] for e in self.events
                         if e["kind"] == "sam3" and e["cam"] == "head"
                         and e["prompt"].get("text") == call["arguments"]["text"]
                         and call["t"] <= e["t"] <= self.decisions[i]["t"]]
                if len(boxes) != 1 or len(boxes[0]) < 2:
                    continue
                (best, box, _), (next_score, _, _), *_ = boxes[0]
                if best < .75 or best - next_score < .15:
                    continue
                camera = Camera("head", HEAD_FOCAL, HEAD_POSE)
                matching = []
                for obj in found:
                    xy = camera.pixel(obj["center_m"])
                    if xy and box[0] <= xy[0] <= box[2] and box[1] <= xy[1] <= box[3]:
                        matching.append(obj)
                found = matching
            if len(found) == 1:
                evidence[parts[0]] = found[0]["object_id"]
        return evidence

    def wire_size(self, turn, messages, tools):
        settings = self.start["settings"]["sent"]
        with closing(Gateway("http://127.0.0.1", "unused-offline", settings["model"],
                             reasoning_effort=settings["reasoning_effort"], max_tokens=settings["max_tokens"],
                             stream=settings["stream"])) as gateway:
            gateway.local_tool_config = json.dumps(self.config)
            reconstructed = len(json.dumps(gateway.body(messages, tools), ensure_ascii=False).encode("utf-8"))
        lower = self.all_contexts[turn]["t"]
        upper = self.replies[turn]["t"]
        success = [item for item in self.events if item["kind"] == "request" and item["status"] == 200
                   and lower <= item["t"] <= upper]
        wire, = success
        return dict(recorded_request_bytes=wire["bytes"], reconstructed_request_bytes=reconstructed,
                    recorded_prompt_tokens=wire["usage"]["prompt"], original_image_ids=self.all_contexts[turn]["image_ids"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Directory containing events.jsonl and transcript.json")
    parser.add_argument("output", type=Path, help="Write requests to this local JSON file")
    parser.add_argument("--turns", type=int, nargs="+", default=(2, 6, 10, 11, 12))
    parser.add_argument("--recorded", action="store_true", help="Rebuild recorded prompts using baseline source")
    args = parser.parse_args()
    trace = Trace(args.episode.resolve())
    data = {}
    for turn in args.turns:
        entry = trace.request(turn, recorded=args.recorded)
        print(turn, entry["recorded"]["name"], entry.get("reconstruction", ""), flush=True)
        data[str(turn)] = entry
    args.output.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
