"""Build scene-disjoint tool demonstrations from independent tabletop trajectories."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from scenarios import TABLE_Z, episodes, observed_objects
from world import render

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "0_Fast-RUA/harness/src"))
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.rig import ROBODOJO
from rua_harness.robot.results import Mask, Thing
from rua_harness.runtime.card import system_prompt, task_card
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.runtime.tool_feedback import correction
from rua_harness.state import ArmReading, Snapshot


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _call(name, args, turn):
    return {"id": f"call_{turn}", "type": "function", "function": {"name": name, "arguments": args}}


def _text(value):
    """Keep the live geometry/status fields. Color comes from the current observation."""
    if isinstance(value, list):
        return [_text(item) for item in value]
    if isinstance(value, dict):
        return {k: _text(v) for k, v in value.items() if k not in ("color", "category")}
    return value


def _things(state, masks, known):
    results = []
    for obj in known:
        on = (f"held by {state.arm}" if obj.id == state.held else
              f"Thing#{obj.support}" if obj.support else "table")
        thing = Thing(obj.id, obj.kind, True, (obj.x, obj.y, TABLE_Z + obj.z + obj.size[2] / 2),
                      TABLE_Z + obj.top, obj.size, grip_yaw=obj.yaw, on=on, on_z=TABLE_Z + obj.z,
                      err_mm=2.0, warning=obj.warning, seq=state.seq, step=state.step)
        for camera, outlines in masks.items():
            ids = {obj.id}
            if obj.shape in ("box", "bowl") and obj.support is None:
                # A measured aggregate can include its physical layers.
                ids.update(child.id for child in state.objects if child.id not in state.known
                           and child.xy == obj.xy and child.top <= obj.top
                           and child.relation in ("on", "nested"))
            parts = [outlines[k] for k in ids if k in outlines]
            if not parts:
                continue
            pixels = np.logical_or.reduce(parts)
            ys, xs = pixels.nonzero()
            if not xs.size:
                continue
            frame_id = f"{camera}.{state.seq}"
            thing.masks[camera] = Mask(obj.id, camera, obj.kind, 1., pixels,
                                      (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                                      (float(xs.mean()), float(ys.mean())), int(xs.size),
                                      seq=state.seq, frame_id=frame_id)
            thing.frame_ids[camera] = frame_id
            thing.views.append(camera)
        results.append(thing)
    return results


class ScenarioReplay:
    """Render scripted outcomes through the versioned managed decision interface."""

    def __init__(self, episode, folder, *, profile="guided"):
        self.episode = episode
        self.folder = folder
        self.trace = []
        self.turn = 0
        self.latest = None
        self.objects = []
        self.rendered = {}
        self.hands = {}
        self.readings = {arm: ArmReading(np.zeros(6), arm_chain(arm).flange(np.zeros(6)), 1.)
                         for arm in ROBODOJO.arms}
        self.snap = Snapshot(1, self.readings, {}, episode.instruction, 0, 400)
        self.scene = SimpleNamespace(missing_ids=frozenset())
        self.host = SimpleNamespace(snap=self.snap, rig=ROBODOJO, scene=self.scene, _things=lambda: self.objects,
                                    log=self.trace.append,
                                    driver=SimpleNamespace(holding=lambda arm: self.hands[arm].holding),
                                    _state=lambda: SimpleNamespace(arms=self.hands, step=self.snap.step,
                                                                  step_limit=self.snap.step_limit))
        self.motion = SimpleNamespace(last_release=None, carries={}, context_state=self._carry_state)
        self.session = SimpleNamespace(host=self.host, manipulation=self.motion, instruction=episode.instruction,
                                       bench="robodojo", private_terminal_feedback=False, over=False,
                                       step=0)
        self.context = ContextManager(keep_turns=3, profile=profile)
        self.frame(episode.initial)
        self.actions = ManagedActions(self.session, self.dispatch, {}, self.trace.append, context=self.context)
        self.chat = Conversation(system_prompt("managed", self.context.profile.prompt_variant),
                                 images_max=3, images_low=2, quality=86)
        title, _ = task_card(self.snap, with_ladder=False, with_skill=False, managed=True)
        self.chat.user(title, self._pictures(pinned=True))
        self.context.robot.observe(0, self.session)

    def _carry_state(self):
        carries = []
        for arm, carry in self.motion.carries.items():
            carries.append(dict(arm=arm, source=carry.source, target=carry.target,
                                status=carry.status, opening=False, mode="pinch"))
        tools = [dict(arm=arm, status=(self.latest.grip if self.latest.arm == arm else "empty"))
                 for arm in ROBODOJO.arms]
        return dict(carries=carries, failures=[], tools=tools)

    def frame(self, state):
        self.latest = state
        self.snap.seq = state.seq
        self.session.step = self.snap.step = state.step
        self.scene.missing_ids = frozenset(state.missing)
        self.motion.last_release = state.last_release
        self.motion.carries.clear()
        if state.held:
            self.motion.carries[state.arm] = SimpleNamespace(source=state.held, target=state.goal,
                                                            status="holding" if state.grip == "confirmed"
                                                            else "uncertain", opening=False, payload=True)
        for arm, reading in self.readings.items():
            status = state.grip if state.arm == arm else "empty"
            opening = {"empty": 1., "miss": 0., "confirmed": .31, "uncertain": .31}[status]
            held = {"empty": False, "miss": False, "confirmed": True, "uncertain": None}[status]
            home = reading.flange[:3, 3]
            focus_id = (state.held or state.focus_id) if state.arm == arm else None
            focus = next((o for o in state.objects if o.id == focus_id), None)
            at = ((focus.x, focus.y, TABLE_Z + focus.z + focus.size[2] / 2) if state.held and focus
                  else (focus.x, max(.04, focus.y - .08), TABLE_Z + focus.top + .08) if focus
                  else tuple(home))
            pitch = 35. if focus and not state.held else 0.
            reading.gripper = opening
            self.hands[arm] = SimpleNamespace(holding=held, at=at, angles=(pitch, 0., 0.), goal=opening, gripper=opening,
                                              home_dist_m=float(np.linalg.norm(home - at)), home_turn_deg=pitch)
        cameras = ["head"]
        if state.wrist and state.arm:
            cameras.append(f"{state.arm}_wrist")
        self.snap.images, masks = {}, {}
        for camera in cameras:
            key = (state.seq, camera, state.focus_id if camera != "head" else None)
            if key not in self.rendered:
                self.rendered[key] = render(state, self.episode.scene_seed, camera=camera,
                                            focus_id=state.focus_id, with_masks=True)
            self.snap.images[camera], masks[camera] = self.rendered[key]
        self.objects = _things(state, masks, observed_objects(state))

    def dispatch(self, name, args, kwargs):
        # Only public passive operations are used from automatic refreshes.
        if name == "look":
            return None
        if name == "state":
            return self.host._state()
        if name == "find":
            return self.objects
        if name == "measure":
            return next(obj for obj in self.objects if obj.id == args[0].id)
        raise AssertionError(f"Unexpected operation during replay: {name}")

    def _pictures(self, pinned=False):
        pictures = []
        for cam, rgb in self.snap.images.items():
            # Keep one latest oblique view, or the head overview when no wrist is active.
            if len(self.snap.images) > 1 and cam == "head" and not pinned:
                continue
            pic = self.chat.picture(rgb, f"{cam} camera", pinned=pinned)
            name = "images/" + sha256(pic.data).hexdigest() + ".jpg"
            path = self.folder / name
            if not path.exists():
                path.write_bytes(pic.data)
            pic.file = name
            pictures.append(pic)
        return pictures

    def _messages(self, messages):
        result, files = [], []
        paths = {pic.url: pic.file for pic in self.chat.pictures.values()}
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part["type"] == "image_url":
                        name = paths[part["image_url"]["url"]]
                        files.append(name)
                        parts.append({"type": "image", "image": name})
                    else:
                        parts.append({"type": "text", "text": part["text"]})
                msg = dict(msg, content=parts)
            result.append(msg)
        return result, files

    def row(self, step):
        state = self.latest
        self.turn += 1
        tools, messages = self.context.for_decision(self.chat, self.actions, TOOLS, remaining_turns=25 - self.turn)
        proposal = _call(step.tool, step.args, self.turn)
        purposes = {t["function"]["name"] for t in tools}
        bad = self.actions.argument_error(step.tool, step.args)
        if step.supervise and (step.tool not in purposes or bad):
            raise ValueError(f"{step.tool} {step.args!r} unavailable or invalid at {self.episode.id}/{self.turn}: "
                             f"{bad or sorted(purposes)}")
        result = None
        if step.supervise:
            if reason := self.actions.guard.reject(step.tool, step.args):
                raise ValueError(f"{self.episode.id}/{self.turn}: {reason}")
            messages, files = self._messages(messages)
            messages.append({"role": "assistant", "content": "", "tool_calls": [proposal]})
            phase = "recovery" if self.turn > 1 and self.episode.decisions[self.turn - 2].error else step.tool
            result = dict(id=f"{self.episode.id}/t{self.turn:02d}", tools=tools, messages=messages, images=files,
                          meta=dict(source="synthetic_tabletop", protocol="current_tools",
                                    episode=self.episode.id, scene_seed=self.episode.scene_seed,
                                    family=self.episode.family, phase=phase,
                                    observed_ids=sorted(set(state.known) - set(state.missing)),
                                    carry_arm=state.arm if state.held else None))
        if step.tool != "finish":
            self.advance(step, proposal, state)
        return result

    def advance(self, step, proposal, before):
        self.chat.assistant("", [proposal])
        self.frame(step.after)
        review = self.actions.api.review
        if step.after.last_release is not before.last_release:
            review.new_release(step.after.last_release)
        if step.tool == "find_objects":
            review.searched(step.args["text"])
            self.actions._searched = tuple(item["object_id"] for item in step.result["objects"])
        if step.after.scan_complete:
            ids = [obj.id for obj in self.objects if not obj.on.startswith("held")]
            review.ambiguous.difference_update(ids)
            review.record_scan(self.host, ids)
        elif step.after.last_release is not before.last_release:
            review.ambiguous.difference_update(obj.id for obj in self.objects)
        if step.after.occluder and step.after.occluder in step.after.missing:
            review.occlusion = dict(object_id=step.after.occluder, arm=before.arm or "left", can_home=True)
            review.frame = self.snap.seq, self.snap.step
        self.actions._relation_verified = step.result.get("relation_verified")
        if step.tool == "verify_grasp":
            self.actions._hand_reading = (step.result.get("holding_estimate"), step.result.get("opening"))
        payload = step.error or _json(_text(step.result))
        self.context.robot.scene.record_tool(self.turn, step.tool, payload, step.error, self.snap)
        fresh = self.actions.feedback(step.tool, step.args, step.error, self.turn, before.step, True)
        self.context.robot.observe(self.turn, self.session)
        if fresh:
            payload += "\nScene refresh " + _json(fresh)
        self.chat.tool(proposal["id"], payload)
        if step.after.seq != before.seq or step.after.wrist != before.wrist:
            self.chat.user("Current view after the tool result.", self._pictures())


def _stage(dest, name, n, seed, split, *, single_per_scene=False):
    pending = dest / f".{name}.jsonl"
    count, scene_count, tools, families, phases = 0, 0, Counter(), Counter(), Counter()
    rng = np.random.default_rng(seed ^ 0x1234)
    with pending.open("w", encoding="utf-8") as out:
        for episode in episodes(seed, split):
            episode = replace(episode, id=f"{seed}-{episode.id}")
            replay = ScenarioReplay(episode, dest)
            targets = []
            for step in episode.decisions:
                row = replay.row(step)
                if row:
                    targets.append(row)
            if single_per_scene:
                # Prefer less represented tools without adding correlated
                # decisions from the same validation scene.
                usage = [tools[row["messages"][-1]["tool_calls"][0]["function"]["name"]] for row in targets]
                candidates = [row for row, used in zip(targets, usage) if used == min(usage)]
                targets = [candidates[int(rng.integers(len(candidates)))]]
            for row in islice(targets, n - count):
                row["meta"]["split"] = split
                row["meta"]["stage"] = name
                out.write(_json(row) + "\n")
                tools[row["messages"][-1]["tool_calls"][0]["function"]["name"]] += 1
                families[row["meta"]["family"]] += 1
                phases[row["meta"]["phase"]] += 1
                count += 1
            scene_count += 1
            if count % 500 < len(targets) or count == n:
                print(name, count, "/", n, "scenes", scene_count, flush=True)
            if count == n:
                break
    path = dest / f"{name}.jsonl"
    pending.replace(path)
    return dict(rows=count, scenes=scene_count, seed=seed, tools=dict(tools), families=dict(families),
                phases=dict(phases), file=path.name, sha256=sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--counts", type=int, nargs="+", default=[500, 2000, 10000])
    parser.add_argument("--val", type=int, default=132)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    if min(*args.counts, args.val) < 1 or len(args.counts) != len(set(args.counts)):
        parser.error("Use distinct positive dataset sizes.")
    dest = args.output.resolve()
    (dest / "images").mkdir(parents=True, exist_ok=True)
    os.environ["RUA_ANYPLACE_ENABLED"] = "0"
    manifest = {"source": "synthetic_tabletop", "thinking": False, "stages": {}}
    stages = [("val", args.val, args.seed + 1, "val", True)]
    stages.extend((f"train{n}", n, args.seed + 20 + n, "train", False) for n in args.counts)
    for name, n, seed, split, single in stages:
        report = _stage(dest, name, n, seed, split, single_per_scene=single)
        manifest["stages"][name] = report
        tmp = dest / ".manifest.json"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(dest / "manifest.json")
        print("STAGE_READY", name, _json(report), flush=True)


if __name__ == "__main__":
    main()
