"""Feed independent RGB measurements into the managed policy. No benchmark or actuators."""
from __future__ import annotations

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from PIL import Image

from rua_harness.kernel.host import CallFailed
from rua_harness.motion.chain import arm_chain
from rua_harness.motion.rig import ROBODOJO
from rua_harness.runtime.card import system_prompt, task_card
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.state import ArmReading, Snapshot

from . import load_frames


INSTRUCTION = ("Stack all three blocks into one tower. From bottom to top in the order of blue, orange, and red. "
               "Check the tower is stable. Fully open both grippers and return both arms to their initial poses.")


class Replay:
    """Use measured RGB frames and scripted release events, never execute a generated action."""
    def __init__(self, path, instruction=INSTRUCTION):
        self.path = path
        self.frames = load_frames(path)
        self.turn = 0
        self.trace = []
        self.calls = []
        self.hands = {}
        readings = {}
        for arm in ROBODOJO.arms:
            q = np.zeros(6)
            flange = arm_chain(arm).flange(q)
            readings[arm] = ArmReading(q, flange, 1.)
            self.hands[arm] = NS(holding=False, at=tuple(flange[:3, 3]), angles=(0., 0., 0.),
                                 joints=tuple(q), goal=1., gripper=1., home_dist_m=0., home_turn_deg=0.)
        self.snap = Snapshot(1, readings, {}, instruction, step=1)
        host = NS(snap=self.snap, rig=ROBODOJO, _things=lambda: self.objects, log=self.trace.append,
                  driver=NS(holding=lambda a: self.hands[a].holding),
                  _state=lambda: NS(step=self.snap.step, step_limit=None, arms=self.hands))
        self.motion = NS(last_release=None, carries={})
        self.session = NS(host=host, manipulation=self.motion, over=False, bench="robodojo",
                          private_terminal_feedback=False, instruction=instruction)
        self.context = ContextManager()
        self.frame("visible")
        self.actions = ManagedActions(self.session, self.context.robot.track(self.dispatch, lambda: self.turn),
                                      {}, self.trace.append, context=self.context)
        self.chat = Conversation(system_prompt("managed"), images_max=9, images_low=5)
        text, _ = task_card(self.snap, with_ladder=False, with_skill=False, managed=True)
        self.chat.user(text, [self.chat.picture(self.snap.images["head"], "head at the start", pinned=True)])
        self.call("find_objects", text="block")

    def frame(self, stage):
        self.stage = stage
        self.objects = self.frames[stage]
        self.snap.seq = self.objects[0].seq
        self.session.step = self.snap.step = self.objects[0].step
        self.snap.images = {cam: np.asarray(Image.open(self.path / f"{stage}_{cam}.png").convert("RGB"))
                            for cam in ("head", "side")}

    def dispatch(self, name, args, kwargs):
        self.calls.append(name)
        if name == "find":
            return [obj for obj in self.objects if obj.found]
        if name == "measure":
            return next(obj for obj in self.objects if obj.id == args[0].id)
        if name == "look":
            return None
        if name == "state":
            return self.session.host._state()
        if name == "pick_and_place":
            arm, source, dest = args
            assert (source.id, dest.id) in {(11, 12), (21, 12), (13, 12)}
            self.motion.last_release = dict(source=source.id, target=dest.id,
                                            xy=dest.center[:2], seq=self.snap.seq)
            self.frame("complete" if source.id == 13 else "partial")
            return dict(arm=arm, source=source.id, target=dest.id, status="released_unverified", relation="on")
        raise AssertionError(f"Unexpected dispatch {name}")

    def call(self, name, **kwargs):
        self.actions.tools(TOOLS)
        before = self.session.step
        self.turn += 1
        call_id = f"call_{self.turn}"
        self.chat.assistant("", [dict(id=call_id, type="function",
                                      function=dict(name=name, arguments=json.dumps(kwargs)))])
        answer, error = self.actions.run(name, kwargs)
        self.context.robot.scene.record_tool(self.turn, name, answer, error, self.snap)
        fresh = self.actions.feedback(name, kwargs, error, self.turn, before, True)
        if fresh:
            answer += "\nScene refresh " + json.dumps(fresh)
        self.context.robot.observe(self.turn, self.session)
        self.chat.tool(call_id, answer)
        self.chat.user("Current views", [self.chat.picture(im, f"{cam} camera")
                                          for cam, im in self.snap.images.items()])
        return error

    def snapshot(self, requests, label):
        tools, messages = self.context.for_decision(self.chat, self.actions, TOOLS, remaining_turns=20)
        requests[label] = deepcopy(dict(messages=messages, tools=tools))
        params = {item["function"]["name"]: item["function"]["parameters"] for item in tools}
        return params, "complete" in params["finish"]["properties"]["status"]["enum"]

    def survey(self, frame):
        self.frame(frame)
        # A full scan measures every visible outline before it records the IDs.
        result = self.actions.api._find("block", remember=False, overlay=False)
        self.actions.api.review.record_scan(self.session.host, [obj["object_id"] for obj in result["objects"]],
                                            complete=not result["unmeasured"])
        assert self.call("observe_scene") is None


def exercise(out):
    requests = {}
    # Episode A: a failed remeasurement and new detector handle. A nearby
    # same-label part must not be used while the earlier one is unconfirmed.
    lost = Replay(out / "scene")
    prior = lost.objects[0]
    old_tracks = lost.actions.memory.evidence
    lost.frame("occluded")
    # Keep a stale cached Thing, with the current measurement explicitly missing.
    cached = lost.session.host._things
    lost.session.host._things = lambda: [prior, *lost.objects[1:]]
    assert lost.call("measure_object", object_id=11)
    assert 11 in lost.actions.missing_ids
    assert 11 not in lost.actions.progress.visible_ids
    lost.snapshot(requests, "occluded")
    try:
        lost.actions.worker_dispatch("pick_object", ("left", prior, lost.objects[1]), {})
    except CallFailed as exc:
        assert exc.kind == "NotFound"
    else:
        raise AssertionError("A stale pick passed the worker guard")
    lost.session.host._things = cached
    lost.frame("recovered")
    assert lost.call("find_objects", text="block") is None
    assert lost.actions.memory.evidence == old_tracks
    assert lost.actions.progress.visible_ids == (12, 13, 21)
    lost.snapshot(requests, "recovered")
    assert lost.call("measure_object", object_id=21) is None
    assert lost.call("pick_and_place", arm="left", source_id=21, destination_id=12) is None
    assert lost.call("verify_placement", destination_id=12) is None
    assert lost.actions.memory.sources == (13,)
    assert lost.call("pick_and_place", arm="right", source_id=13, destination_id=12) is None
    lost.survey("complete_review")
    assert lost.call("verify_placement", destination_id=12) is None
    assert 11 in lost.actions.missing_ids  # Superseded handle remains unusable for motion.
    assert lost.actions.final_review
    lost.snapshot(requests, "recovered_review")

    # Episode B: check target selection, guards and the final review protocol.
    sim = Replay(out / "scene")
    for _ in range(2):
        before = len(sim.calls)
        assert "distinct" in sim.call("pick_object", source_id=12, destination_id=12, arm="left")
        assert len(sim.calls) == before
    sim.snapshot(requests, "invalid_pair")
    assert sim.call("pick_and_place", arm="left", source_id=11, destination_id=12) is None
    assert sim.call("verify_placement", destination_id=12) is None
    params, complete = sim.snapshot(requests, "partial")
    assert not complete and params["pick_and_place"]["properties"]["source_id"]["enum"] == [13]
    assert sim.call("pick_and_place", arm="right", source_id=13, destination_id=12) is None
    params, complete = sim.snapshot(requests, "before_review")
    assert not complete and "pick_object" not in params
    sim.survey("complete_review")
    assert sim.call("verify_placement", destination_id=12) is None
    params, complete = sim.snapshot(requests, "reviewed")
    assert complete and "pick_and_place" not in params
    assert sim.actions.completion.run("complete")["status"] == "posture_verified"
    sim.survey("duplicate")
    assert sim.call("verify_placement", destination_id=12) is None
    params, complete = sim.snapshot(requests, "duplicate")
    assert complete and "pick_object" not in params
    sim.survey("slipped")
    params, complete = sim.snapshot(requests, "slipped")
    assert not complete and sim.actions.memory.sources == (13,)

    # Same images, different instruction. The order is a visual decision
    # independent of the count and the support geometry.
    wrong = Replay(out / "scene", INSTRUCTION.replace("blue, orange, and red", "red, orange, and blue"))
    for arm, key in (("left", 11), ("right", 13)):
        assert wrong.call("pick_and_place", arm=arm, source_id=key, destination_id=12) is None
        if key == 13:
            wrong.survey("complete_review")
        assert wrong.call("verify_placement", destination_id=12) is None
    params, complete = wrong.snapshot(requests, "wrong_order")
    assert not complete and "verify_placement" in params
    assert wrong.actions.argument_error("finish", {"status": "complete", "summary": "Done"})
    assert wrong.call("verify_placement", destination_id=12, needs_correction=True) is None
    assert wrong.actions.memory.repair and wrong.actions.unfinished_group
    (out / "requests.json").write_text(json.dumps(requests))
    (out / "decisions.json").write_text(json.dumps([lost.trace, sim.trace, wrong.trace], indent=2))
    print("PASS", list(requests))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    exercise(parser.parse_args().out)
