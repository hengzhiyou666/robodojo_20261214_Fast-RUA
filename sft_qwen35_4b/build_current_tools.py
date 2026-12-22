"""Regenerate independent, synthetic examples against the live managed tool registry."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "current_tools"
sys.path.insert(0, str(HERE.parent / "0_Fast-RUA/harness/src"))
from rua_harness.robot.results import Thing
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.vision.placement_cloud import PlacementCloud
from rua_harness.xpl.grasp_state import Carry
from rua_harness.xpl.manipulation import Manipulation
from rua_harness.xpl.object_tools import _validate
from rua_harness.xpl.placement import Payload


def no_action(*args, **kwargs):
    raise RuntimeError("The protocol fixture cannot execute robot actions")


def fixture(task, ids, *, hand=None, state="empty", source=None, stale=False):
    """Use synthetic snapshots, including uncertain sensor readings and saved grasps."""
    arms = {arm: NS(holding=False, gripper=1., goal=1., at=(x, 0., .95), angles=(0., 0., 0.))
            for arm, x in (("left", -.2), ("right", .2))}
    snap = NS(seq=2, step=10, arms=arms, step_limit=None, pictures_behind=0, instruction=task)
    things = [Thing(i, "part", True, (x, .1, .81), .82, (.055, .03, .02),
                    seq=1 if stale else snap.seq, step=snap.step, views=["head"])
              for i, x in zip(ids, np.linspace(-.15, .15, len(ids)))]
    carries = {}
    if state != "empty":
        h = arms[hand]
        h.holding = {"confirmed": True, "uncertain": None, "miss": False}[state]
        h.goal, h.gripper = 0., 0. if state == "miss" else .34
        if state != "miss":
            obj = next(o for o in things if o.id == source)
            obj.on = f"held by {hand}"
            # Synthetic rectangular footprint used only as a payload presence signal.
            bottom = np.array(obj.center) - [0., 0., obj.size[2] / 2]
            corners = np.array([(x, y, z) for x in (-.0275, .0275)
                                for y in (-.015, .015) for z in (0., .02)])
            cloud = PlacementCloud(corners + bottom, np.empty((0, 3)), obj.center[:2],
                                   obj.top, 0., .001, None)
            grasp = np.eye(4)
            grasp[:3, 3] = obj.center
            carries[hand] = Carry(offset=(0., 0., .01), goal=None, height=.02, retreat=.04,
                                  angles=(0., 0., 0.), source=source, target=None, mode="pinch",
                                  status="holding" if h.holding else "uncertain",
                                  payload=Payload(obj, cloud, bottom, grasp))
    host = NS(snap=snap, rig=NS(arms=tuple(arms)), _things=lambda: things,
              _state=lambda: snap, driver=NS(holding=lambda arm: arms[arm].holding))
    session = NS(instruction=task, host=host, step=snap.step, over=False, bench="robodojo",
                 private_terminal_feedback=False, manipulation=Manipulation(host))
    session.manipulation.carries.update(carries)
    context = ContextManager()
    agent = ManagedActions(session, no_action, {}, no_action, context=context)
    context.robot.observe(0, session)
    return context, agent


def example(key, task, observation, name, args, *, image=None, hand=None,
            state="empty", source=None, stale=False):
    ids = [int(i) for i in re.findall(r"\bID (\d+)\b", observation)]
    context, agent = fixture(task, ids, hand=hand, state=state, source=source, stale=stale)
    conversation = Conversation(system_prompt("managed"))
    conversation.user(task)
    tools, request = context.for_decision(conversation, agent, TOOLS)
    # Only reuse system instructions and schemas. The teacher's observation
    # supplies the actual input, never the fixture's placeholder coordinates.
    error = agent.argument_error(name, args)
    if error or (name != "finish" and _validate(name, args) != args):
        raise ValueError((key, error))
    if any(v not in ids for k, v in args.items() if k.endswith("_id")):
        raise ValueError(f"Unknown ID in {key}")
    content = [{"type": "text", "text": task + "\nCurrent observation: " + observation}]
    if image:
        content.append({"type": "image", "image": image})
    return dict(id=key, images=[image] if image else [], tools=tools,
                messages=[request[0], dict(role="user", content=content),
                          dict(role="assistant", content="", tool_calls=[
                              dict(type="function", function=dict(name=name, arguments=args))])],
                meta=dict(source="synthetic_smoke", protocol="current_tools", observed_ids=ids,
                          carry_arm=hand if source else None, held_id=source, hand_state=state,
                          feedback_arm=hand, stale=stale))


def samples():
    train = [
        example("locate", "Find the circular object. Include its visible color in the search.",
                "No IDs yet. Both hands empty. Head view attached.",
                "find_objects", dict(text="blue circle"), image="images/locate.png"),
        example("blocked", "Locate the small spool.",
                "The open empty grippers block the center of the head view. No reliable IDs.",
                "scan_scene", dict(query="spool")),
        example("outline", "Check whether the casing has an upward opening.",
                "ID 24 is the casing. Its interior is partly hidden. Both hands are free.",
                "inspect_object", dict(object_id=24, arm="auto", features=True)),
        example("refresh", "Check the new angle of the rail after it moved.",
                "The last measurement of ID 9 is stale. The rail is visible again.",
                "measure_object", dict(object_id=9, features=True), stale=True),
        example("settle", "Check for motion after eight control steps.",
                "The spinner is turning. Hands are empty and there is time to wait.",
                "observe_scene", dict(wait_steps=8)),
        example("push", "Push the slider 12 mm to the right using the left arm.",
                "ID 15 is the freshly measured slider. Both empty hands are fully open.",
                "contact_move", dict(target_id=15, arm="left", mode="push", direction="x+", distance_m=.012)),
        example("press", "Use the right hand to press the switch downward by 5 mm.",
                "ID 4 is the measured switch. Both hands are open and empty.",
                "contact_move", dict(target_id=4, arm="right", mode="press", direction="down", distance_m=.005)),
        example("lift", "Lift the rectangular eraser and hold it.",
                "ID 6 is the small eraser with parallel sides. Both hands are free.",
                "pick_object", dict(source_id=6, arm="auto", grasp_mode="pinch")),
        example("check", "Lift the stamp and check the grip before proceeding.",
                "The right hand just lifted ID 12. The grasp is saved but the holding sensor is inconclusive.",
                "verify_grasp", dict(arm="right"), hand="right", state="uncertain", source=12),
        example("place", "Put the inspected pouch on the pad.",
                "The left hand securely holds ID 5. ID 8 is the measured pad. No goal is saved.",
                "place_object", dict(arm="left", destination_id=8, relation="on"),
                hand="left", state="confirmed", source=5),
        example("contain", "Put the small chalk stick inside the open box.",
                "ID 17 is the chalk stick. ID 3 is a wide box with visible opening and floor. Both hands are free.",
                "pick_and_place", dict(arm="auto", source_id=17, destination_id=3,
                                       grasp_mode="pinch", relation="inside")),
        example("axes", "Set the short strip on the board with their long edges parallel.",
                "ID 13 is the strip. ID 41 is the board. Both measured axes are clear. Hands are free.",
                "pick_and_place", dict(arm="auto", source_id=13, destination_id=41, grasp_mode="pinch",
                                       relation="aligned", orientation="align")),
        example("slot", "Insert the held key into the upward slot, aligning its long axis.",
                "The right hand securely holds ID 14 with a saved grasp and measured shape. "
                "ID 22 is the measured slot with a visible floor and sufficient clearance.",
                "align_and_insert", dict(arm="right", destination_id=22, orientation="align"),
                hand="right", state="confirmed", source=14),
        example("review", "Confirm the released token is beside the stand.",
                "Both hands are open. The token ID 16 and stand ID 7 have separate visible outlines. "
                "Their final relation is unverified.",
                "verify_placement", dict(source_id=16, destination_id=7, relation="beside")),
        example("miss", "Prepare the right hand for a new attempt.",
                "The right gripper closed on air. Both views confirm it is empty.",
                "recover", dict(arm="right", action="open"), hand="right", state="miss"),
        example("uncertain", "Inspect a possible slip without releasing the part.",
                "The left gripper's contact with ID 2 is uncertain after a bump.",
                "recover", dict(arm="left", action="inspect"), hand="left", state="uncertain", source=2),
        example("done", "Put the seal on the mat.",
                "The final two views show the seal stable on the mat. Both hands are empty. Nothing remains.",
                "finish", dict(status="complete", summary="The seal is stable on the mat and both hands are empty.")),
    ]
    val = [
        example("color", "Locate the round shape by its color.",
                "No object IDs are available. Here is the current view.",
                "find_objects", dict(text="green circle"), image="images/color.png"),
        example("other_hand", "Set the inspected washer on the coaster.",
                "The right hand has a verified hold on ID 20. ID 31 is the coaster. No goal is saved.",
                "place_object", dict(arm="right", destination_id=31, relation="on"),
                hand="right", state="confirmed", source=20),
        example("tap", "Tap the bell from above with the left arm. Limit travel to 3 mm.",
                "ID 93 is the measured bell. Both grippers are fully open and empty.",
                "contact_move", dict(target_id=93, arm="left", mode="tap", direction="down", distance_m=.003)),
        example("insert", "Seat the held plug in the socket without changing its orientation.",
                "The left gripper holds ID 42 securely with a saved shape. ID 25 is an upward socket "
                "with measured floor, matching orientation and sufficient space.",
                "align_and_insert", dict(arm="left", destination_id=25, orientation="preserve"),
                hand="left", state="confirmed", source=42),
        example("load", "Check whether the small parcel came up with the left hand.",
                "A lift was attempted on ID 32. Left-hand load is unknown and the saved grip remains.",
                "verify_grasp", dict(arm="left"), hand="left", state="uncertain", source=32),
    ]
    return {"train": train, "val": val}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing files without writing.")
    args = parser.parse_args()
    with patch.dict(os.environ, RUA_ANYPLACE_ENABLED="0"):
        splits = samples()
    files = {}
    for split, rows in splits.items():
        files[f"{split}.jsonl"] = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
        for row in rows:
            for image in row["images"]:
                files[image] = (HERE / "smoke" / image).read_bytes()
        print(split, len(rows))
    for name, data in files.items():
        path = OUT / name
        if args.check:
            if path.read_bytes() != data:
                raise ValueError(f"{path} differs from the current registry or fixtures")
        else:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)


if __name__ == "__main__":
    main()
