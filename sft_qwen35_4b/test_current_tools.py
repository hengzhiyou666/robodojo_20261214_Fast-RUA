"""CPU-only protocol, processor and final-call supervision checks. No model weights."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
from transformers import AutoProcessor

HERE = Path(__file__).resolve().parent
DATA = HERE / "current_tools"
FAST = HERE.parent / "0_Fast-RUA"
sys.path[:0] = [str(HERE), str(FAST)]
from sft.data import Decisions
from smoke.run import encode


class CurrentTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.splits = {s: [json.loads(line) for line in (DATA / f"{s}.jsonl").read_text().splitlines()]
                      for s in ("train", "val")}

    def test_registry(self):
        # The policy environment provides the robot dependencies, not the tokenizer.
        python = FAST / "harness/.venvs/robodojo-policy/bin/python"
        subprocess.run([python, "-IB", HERE / "build_current_tools.py", "--check"], check=True)

    def test_hand_and_id_constraints(self):
        covered, modes, seen = set(), set(), set()
        for split, rows in self.splits.items():
            self.assertEqual(len(rows), {"train": 17, "val": 5}[split])
            for row in rows:
                with self.subTest(split=split, key=row["id"]):
                    self.assertNotIn(row["id"], seen)
                    seen.add(row["id"])
                    meta = row["meta"]
                    self.assertEqual(meta["protocol"], "current_tools")
                    call, = row["messages"][-1]["tool_calls"]
                    name, args = call["function"]["name"], call["function"]["arguments"]
                    if split == "train":
                        covered.add(name)
                    tools = {i["function"]["name"]: i["function"]["parameters"]["properties"]
                             for i in row["tools"]}
                    self.assertNotEqual(name, "python")
                    self.assertIn(name, tools)
                    self.assertNotIn("hang", tools["pick_and_place"]["relation"]["enum"])
                    text = row["messages"][1]["content"][0]["text"]
                    observed = [int(k) for k in re.findall(r"\bID (\d+)\b", text)]
                    self.assertEqual(observed, meta["observed_ids"])
                    for key, value in args.items():
                        if key.endswith("_id"):
                            self.assertIn(value, observed)
                    state, hand = meta["hand_state"], meta["carry_arm"]
                    self.assertEqual("place_object" in tools, state == "confirmed")
                    if hand:
                        self.assertEqual(tools["verify_grasp"]["arm"]["enum"], [hand])
                        self.assertNotIn("contact_move", tools)
                        self.assertIn(meta["held_id"], observed)
                    if state == "confirmed":
                        self.assertEqual(tools["place_object"]["arm"]["enum"], [hand])
                        insert = tools["align_and_insert"]
                        self.assertEqual(insert["arm"]["enum"], [hand])
                        self.assertEqual(insert["destination_id"]["enum"], [args["destination_id"]])
                        self.assertNotEqual(args["destination_id"], meta["held_id"])
                    else:
                        self.assertNotIn("align_and_insert", tools)
                    if name == "verify_grasp":
                        self.assertEqual((state, args["arm"]), ("uncertain", hand))
                    if name == "contact_move":
                        modes.add(args["mode"])
                        self.assertEqual(tools[name]["target_id"]["enum"], observed)
                        self.assertEqual(state, "empty")
                    if meta["stale"] or state == "miss":
                        self.assertNotIn("contact_move", tools)
                    if name == "recover":
                        self.assertEqual(args["action"], {"miss": "open", "uncertain": "inspect"}[state])
                    if name == "observe_scene":
                        self.assertEqual(args["wait_steps"], 8)
        self.assertEqual(modes, {"push", "press", "tap"})
        self.assertEqual(covered, {"find_objects", "scan_scene", "inspect_object", "measure_object",
                                   "observe_scene", "contact_move", "pick_object", "pick_and_place",
                                   "verify_grasp", "place_object", "align_and_insert",
                                   "verify_placement", "recover", "finish"})

    def test_processor_and_loss_mask(self):
        processor = AutoProcessor.from_pretrained(HERE.parent / "1_models/Qwen3.5-4B", local_files_only=True)
        frames, user_turns = set(), set()
        for split, rows in self.splits.items():
            dataset = Decisions(DATA / f"{split}.jsonl", processor, max_length=8192)
            self.assertEqual(len(dataset), len(rows))
            for i, row in enumerate(rows):
                with self.subTest(split=split, key=row["id"]):
                    user = row["messages"][1]["content"][0]["text"]
                    self.assertNotIn(user, user_turns)
                    user_turns.add(user)
                    for path in row["images"]:
                        digest = hashlib.sha256((DATA / path).read_bytes()).digest()
                        self.assertNotIn(digest, frames)
                        frames.add(digest)
                    # Compare independent encoders, accounting for the causal one-token shift.
                    batch = dataset[i]
                    inputs, positions, targets = encode(processor, row, folder=DATA)
                    self.assertEqual(batch["labels"].device.type, "cpu")
                    self.assertTrue(torch.equal(batch["input_ids"], inputs["input_ids"]))
                    expected = torch.full_like(batch["input_ids"], -100)
                    expected[0, positions + 1] = targets
                    self.assertTrue(torch.equal(batch["labels"], expected))
                    function = row["messages"][-1]["tool_calls"][0]["function"]
                    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n"
                                     for k, v in function["arguments"].items())
                    xml = f"<tool_call>\n<function={function['name']}>\n{params}</function>\n</tool_call><|im_end|>"
                    self.assertEqual(processor.decode(targets), xml)
                    self.assertEqual("pixel_values" in batch, bool(row["images"]))
                    if row["images"]:
                        self.assertTrue(torch.isfinite(batch["pixel_values"]).all())
        self.assertEqual(len(frames), 2)


if __name__ == "__main__":
    unittest.main()
