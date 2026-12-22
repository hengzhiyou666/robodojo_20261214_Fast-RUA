"""Build a tiny offline tool-calling fixture from the current managed interface."""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0_Fast-RUA/harness/src"))
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.context_manager import ContextManager
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import TOOLS
from rua_harness.runtime.managed_actions import ManagedActions
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.object_tools import _validate

OUT = HERE / "smoke"
def example(key, task, observation, tool, args, *, ids=(), carry=None, image=None):
    def no_dispatch(*a, **kw):
        raise RuntimeError("Fixture builder never executes actions")
    session = NS(instruction=task, host=NS(_things=lambda: ids),
                 manipulation=NS(carries={carry: True} if carry else {}))
    agent = ManagedActions(session, no_dispatch, {}, no_dispatch)
    conversation = Conversation(system_prompt("managed"))
    conversation.user(task)
    tools, request = ContextManager().for_decision(conversation, agent, TOOLS)
    error = correction(tool, args, tools)
    if error or _validate(tool, args) != args:
        raise ValueError((key, error))
    assert ("place_object" in [t["function"]["name"] for t in tools]) == bool(carry)
    assert all(v in ids and f"ID {v} " in observation for k,v in args.items() if k.endswith("_id"))
    if tool in ("verify_grasp", "place_object"):
        assert args["arm"] == carry
    content = [{"type":"text", "text":task+"\nCurrent observation: "+observation}]
    images = []
    if image:
        color, distractor, x = image
        im = Image.new("RGB",(384,256),"#e9ebed")
        g = ImageDraw.Draw(im)
        g.ellipse((x-49,93,x+49,191), fill=color)
        g.rectangle((384-x-50,63,384-x+50,163),fill=distractor)
        path = f"images/{key}.png"
        im.save(OUT / path)
        images.append(path)
        content.append({"type":"image","image":path})
    target = {"role":"assistant","content":"","tool_calls":[
        {"type":"function","function":{"name":tool,"arguments":args}}]}
    return {"id":key, "images":images, "tools":tools,
            "messages":[request[0],
                        {"role":"user","content":content},target],
            "meta":{"source":"synthetic_smoke","observed_ids":list(ids),"carry_arm":carry}}

def main():
    (OUT / "images").mkdir(parents=True,exist_ok=True)
    train = [
        example("locate", "Find the circular object. Include its visible color in the search.",
                "No IDs yet. Both hands empty. Head view attached.",
                "find_objects", {"text":"blue circle"}, image=("#245aca","#ca4926",278)),
        example("transfer", "Move the small rubber eraser onto the wooden platform.",
                "ID 17 is the compact eraser with clear opposing faces. ID 3 is the platform. Both hands are free.",
                "pick_and_place", {"arm":"auto","source_id":17,"destination_id":3,"grasp_mode":"pinch"}, ids=(17,3)),
        example("lift", "Lift the short rectangular foam bar and keep it held.",
                "ID 6 is a small foam bar with parallel sides. Both hands are open.",
                "pick_object", {"arm":"auto","source_id":6,"grasp_mode":"pinch"}, ids=(6,)),
        example("check", "Lift the rubber stamp for inspection and check that it is held.",
                "The right gripper has just lifted the stamp. Status lifted_unverified.",
                "verify_grasp", {"arm":"right"},carry="right"),
        example("place", "Put the fabric pouch on the pad after inspecting it.",
                "Inspection finished. The left hand holds the pouch securely. ID 8 is the measured pad. No goal is saved.",
                "place_object", {"arm":"left","destination_id":8},ids=(8,),carry="left"),
        example("miss", "Prepare the right gripper to retry grasping a marker.",
                "A missed grasp left the right hand fully closed. Feedback and both views confirm the hand is empty.",
                "recover", {"arm":"right","action":"open"}),
    ]
    val = [
        example("color", "Locate the round shape by its color.",
                "No object IDs are available. Here is the current view.",
                "find_objects",{"text":"green circle"},image=("#238557","#7656bc",100)),
        example("other_hand", "Set the inspected part on the coaster.",
                "The right hand has a verified hold on the part. ID 31 is the coaster. The left hand is open.",
                "place_object",{"arm":"right","destination_id":31},ids=(31,),carry="right"),
    ]
    for name, rows in (("train",train),("val",val)):
        (OUT / (name+".jsonl")).write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
        print(name, len(rows))
if __name__ == "__main__":
    main()
