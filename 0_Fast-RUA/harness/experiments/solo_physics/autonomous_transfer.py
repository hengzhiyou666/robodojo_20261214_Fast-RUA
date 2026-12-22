"""Run one independent MuJoCo tabletop transfer with the local managed Qwen policy."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic
from types import SimpleNamespace
import traceback

import cv2
import numpy as np

from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.llm import Gateway
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.vision.scene import Scene
from rua_harness.xpl.manipulation import Manipulation

from .live_host import LiveHost
from .transfer import movie, score
from .world import World


INSTRUCTION = "Pick up the orange block, place it on top of the blue block, and check that it is stable."
PUBLIC_TOOLS = {
    "find_objects", "measure_object", "inspect_object", "observe_scene", "pick_and_place",
    "pick_object", "place_object", "verify_grasp", "verify_placement", "recover",
}
HARNESS = Path(__file__).resolve().parents[2]


def serialize(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unexpected value {type(value).__name__}")


def write_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, default=serialize, allow_nan=False) + "\n"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def listed_tools(actions):
    actions.functions = [item for item in actions.functions if item["function"]["name"] in PUBLIC_TOOLS]
    for item in actions.functions:
        function = item["function"]
        if function["name"] == "recover":
            function["parameters"]["properties"]["action"]["enum"] = ["inspect", "open", "release_here"]
    return [tool for tool in TOOLS if tool["function"]["name"] == "finish"]


def execute_reply(reply, actions, context, session, conversation, pictures, turn):
    calls = []
    for i, call in enumerate(reply.calls):
        fn = call.get("function") or {}
        raw = fn.get("arguments")
        raw = raw if isinstance(raw, str) else json.dumps({} if raw is None else raw)
        name = actions.resolve_name(fn.get("name", ""), raw)
        calls.append(dict(id=f"call_{turn}_{i}", type="function", function=dict(name=name, arguments=raw)))
    conversation.assistant(reply.text, calls)
    if not calls:
        conversation.user(actions.retry_message(reply.text))
        return dict(name=None, arguments=None, answer="No tool call", error="Invalid call: Select one listed tool.")
    if len(calls) != 1:
        error = "Invalid call: Send exactly one listed tool per turn. No action taken."
        for call in calls:
            conversation.tool(call["id"], error)
        actions.feedback("multiple_calls", {}, error, turn, session.step, False)
        return dict(name=None, arguments=None, answer=error, error=error)
    call, = calls
    name = call["function"]["name"]
    before = session.step
    finished = False
    try:
        arguments = json.loads(call["function"]["arguments"])
        error = actions.argument_error(name, arguments)
    except (AttributeError, TypeError, ValueError):
        arguments = {}
        error = "Invalid arguments: Send the parameters as a JSON object."
    if not isinstance(arguments, dict):
        arguments = {}
    if error:
        answer = error
    elif name == "finish":
        if arguments["status"] == "complete" and any(
            session.host.driver.holding(arm) is not False for arm in session.host.rig.arms
        ):
            error = answer = "NotExecuted: Check the load before declaring the transfer complete."
        else:
            outcome = actions.completion.run(arguments["status"])
            finished = outcome["status"] != "blocked" or arguments["status"] != "complete"
            error = None if finished else outcome["reason"]
            answer = "Episode stopped for independent scoring." if finished else error
    else:
        try:
            answer, error = actions.run(name, arguments)
        except (CallFailed, ValueError) as exc:
            error = answer = f"{getattr(exc, 'kind', 'ValueError')}: {exc}"
        context.robot.scene.record_tool(turn, name, answer, error, session.host.snap)
    session.step = session.host.snap.step
    if not finished:
        refreshed = actions.feedback(name, arguments, error, turn, before, bool(pictures))
        if refreshed is not None:
            answer += "\nFresh scene: " + json.dumps(refreshed, default=serialize)
    session.step = session.host.snap.step
    conversation.tool(call["id"], answer[:5000])
    return dict(name=name, arguments=arguments, answer=answer, error=error, finished=finished)


def decision_loop(host, conversation, pictures, event, args, timeline, save_view):
    context = ContextManager(reserve_output=2048)
    controller = Manipulation(host)
    # Use the public X5 RGB context path for this independent adapter.
    session = SimpleNamespace(host=host, manipulation=controller, bench="robodojo",
                              private_terminal_feedback=False, over=False, step=host.snap.step,
                              instruction=INSTRUCTION)
    turn = 0
    actions = ManagedActions(session, context.robot.track(controller.dispatch, lambda: turn), {}, event,
                             context=context)
    base = listed_tools(actions)
    context.robot.observe(0, session)
    config = subprocess.check_output([HARNESS / ".venvs/model-server/bin/python", "-IB",
                                      HARNESS / "services/function_generation.py", args.model],
                                     text=True, timeout=40).strip()
    deadline = monotonic() + args.budget
    max_tokens = 768
    with closing(Gateway(args.model_url, "local-eval", args.model, stream=False, max_tokens=max_tokens,
                         retries=1, request_timeout_s=90, log=event)) as gateway:
        gateway.local_tool_config = config
        for turn in range(1, args.replies + 1):
            if monotonic() >= deadline:
                return "time_limit"
            tools, messages = context.for_decision(
                conversation, actions, base, remaining_turns=args.replies - turn + 1)
            pictures.clear()
            event(dict(kind="turn_start", turn=turn, tools=[t["function"]["name"] for t in tools]))
            reply = gateway.ask(messages, tools, deadline=deadline)
            context.update_token_info(reply.usage)
            event(dict(kind="model_reply", turn=turn, **asdict(reply)))
            result = execute_reply(reply, actions, context, session, conversation, pictures, turn)
            if pictures:
                conversation.user("Current robot views", pictures[-3:])
            context.robot.observe(turn, session)
            row = dict(turn=turn, frame=host.snap.seq, seconds=round(reply.seconds, 2), **result)
            timeline.append(row)
            save_view(row)
            event(dict(kind="turn_end", **row))
            write_json(args.output / "decisions.json", timeline)
            write_json(args.output / "conversation.json", conversation.for_record())
            print(turn, row["name"], row["arguments"], row["error"] or row["answer"][:210], flush=True)
            if result.get("finished"):
                return "model_finish"
            if actions.stalled:
                return "no_progress"
    return "reply_limit"


def panel(head, wrist, overview, row):
    canvas = np.full((640, 1120, 3), (23, 27, 35), np.uint8)
    for x, name, img in ((32, "Head camera", head), (576, "Wrist camera", wrist)):
        if img is not None:
            canvas[55:427, x:x+496] = cv2.resize(img, (496, 372), interpolation=cv2.INTER_AREA)
        cv2.putText(canvas, name, (x, 40), cv2.FONT_HERSHEY_SIMPLEX, .75, (225, 230, 240), 2, cv2.LINE_AA)
    canvas[459:601, 36:288] = cv2.resize(overview, (252, 142), interpolation=cv2.INTER_AREA)
    title = f"Turn {row['turn']:02d}  {row['name'] or 'Model reply'}"
    cv2.putText(canvas, title, (321, 479), cv2.FONT_HERSHEY_SIMPLEX, .72, (130, 191, 253), 2, cv2.LINE_AA)
    text = (row.get("error") or row.get("answer") or "").encode("ascii", "replace").decode()
    import textwrap
    for i, line in enumerate(textwrap.wrap(" ".join(text.split()), width=84)[:4]):
        cv2.putText(canvas, line, (321, 510 + i*25), cv2.FONT_HERSHEY_SIMPLEX, .47,
                    (225, 230, 240), 1, cv2.LINE_AA)
    return canvas


def record_episode_video(folder, world, panels):
    if world.frames:
        movie(world, folder / "physics.mp4")
    if not panels:
        return
    # Use actual camera snapshots at each decision, display them at readable speed.
    timeline = SimpleNamespace(frames=[frame for panel_frame in panels for frame in [panel_frame]*54], fps=24)
    movie(timeline, folder / "decisions.mp4")


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.output
    dims, base_xy, base = (.073, .038, .036), (0., .018), (.112, .092, .029)
    events, samples, timeline, panels, pictures = [], [], [], [], []
    conversation = Conversation(system_prompt("managed"), images_max=22, images_low=12)
    result = dict(model=args.model, instruction=INSTRUCTION, decisions=timeline, samples=samples, events=events)

    def event(row):
        events.append(row)
        with (folder / "events.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row, default=serialize, ensure_ascii=False, allow_nan=False) + "\n")

    with closing(World((-.155, .008), dims, -15., base_xy, base, record=True)) as world:
        def sample(stage):
            samples.append(dict(stage=stage, contacts=sorted(set(world.contacts)),
                                pose=world.source_pose.tolist(), gap=world.gap_m, frame=len(world.frames)))

        def attach(cam, image, caption):
            pic = conversation.picture(image, caption, kind=cam)
            pic.file = f"picture-{pic.number:03d}.jpg"
            (folder / pic.file).write_bytes(pic.data)
            pictures.append(pic)

        def save_view(row):
            views = host.scene.views()
            wrist_name = next((name for name in views if name.endswith("_wrist")), None)
            observer = world.observer()
            panels.append(panel(views["head"].image, views[wrist_name].image if wrist_name is not None else None,
                                observer, row))

        sample("start")
        try:
            with closing(Scene(args.sam_url, log=event, oblique_views=True)) as scene:
                host = LiveHost(scene, world.observe, world.move, world.grip, lambda: world.gap_m,
                                sample, event, folder, attach=attach, wait=world.wait)
                attach("head", scene.views()["head"].image, "Head camera at the start")
                conversation.user(INSTRUCTION, pictures.copy())
                save_view(dict(turn=0, name="Start", answer=INSTRUCTION))
                result["end"] = decision_loop(host, conversation, pictures, event, args, timeline, save_view)
        except Exception:
            result["end"] = "experiment_error"
            result["error"] = traceback.format_exc()
            print(result["error"], flush=True)
        sample("end")
        world.wait(.6)
        sample("settled")
        result["score"] = score(samples, dims, base_xy, base)
        write_json(folder / "result.json", result)
        record_episode_video(folder, world, panels)
        print(result["end"], result["score"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-url", default="http://127.0.0.1:28815/v1")
    parser.add_argument("--sam-url", default="http://127.0.0.1:28816")
    parser.add_argument("--replies", type=int, default=16)
    parser.add_argument("--budget", type=float, default=480)
    run(parser.parse_args())
