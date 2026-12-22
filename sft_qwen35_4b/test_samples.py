"""Offline CPU integration check of the eight Qwen tool-call smoke fixtures."""
import hashlib
import os
from pathlib import Path
import re
import sys
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
from PIL import Image
from transformers import AutoProcessor

HERE = Path(__file__).resolve().parent
DATA = HERE / "smoke"
sys.path.insert(0, str(HERE.parent / "0_Fast-RUA"))
from sft.data import Decisions


class SmokeSamples(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.processor = AutoProcessor.from_pretrained(
            HERE.parent / "1_models/Qwen3.5-4B", local_files_only=True
        )

    def check_call(self, row):
        system, user, answer = row["messages"]
        self.assertEqual([system["role"], user["role"], answer["role"]], ["system", "user", "assistant"])
        self.assertTrue(system["content"].strip())
        observation = "\n".join(part["text"] for part in user["content"] if part["type"] == "text")
        self.assertIn("Current observation:", observation)
        self.assertEqual(answer["content"], "")
        call, = answer["tool_calls"]
        self.assertEqual(call["type"], "function")
        name, args = call["function"]["name"], call["function"]["arguments"]
        self.assertIsInstance(args, dict)
        self.assertNotEqual(name, "python")
        tools = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
        self.assertEqual(len(tools), len(row["tools"]))
        self.assertIn(name, tools)
        schema = tools[name]
        self.assertTrue(set(schema.get("required", [])) <= args.keys() <= schema["properties"].keys())
        meta = row["meta"]
        self.assertEqual(meta["source"], "synthetic_smoke")
        observed = [int(i) for i in re.findall(r"\bID (\d+)\b", observation)]
        self.assertEqual(observed, meta["observed_ids"])
        self.assertEqual("place_object" in tools, bool(meta["carry_arm"]))
        if name in ("place_object", "verify_grasp"):
            self.assertIn(meta["carry_arm"], ("left", "right"))
            self.assertEqual(args["arm"], meta["carry_arm"])
        if name == "pick_and_place":
            self.assertNotEqual(args["source_id"], args["destination_id"])
        for key, value in args.items():
            spec = schema["properties"][key]
            if key.endswith("_id"):
                self.assertIs(type(value), int)
                self.assertGreater(value, 0)
                self.assertIn(value, observed)
            else:
                self.assertIsInstance(value, str)
                self.assertTrue(value.strip())
            if "enum" in spec:
                self.assertIn(value, spec["enum"])
        params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call><|im_end|>"

    def test_all_rows(self):
        ids, prompts, frames = set(), set(), set()
        for split, count in (("train", 6), ("val", 2)):
            dataset = Decisions(DATA / f"{split}.jsonl", self.processor, max_length=24576)
            self.assertEqual(len(dataset), count)
            image_count = 0
            for i in range(count):
                row = dataset.row(i)
                with self.subTest(split=split, sample=row["id"]):
                    self.assertTrue(row["id"])
                    self.assertNotIn(row["id"], ids)
                    ids.add(row["id"])
                    target = self.check_call(row)
                    for path in row["images"]:
                        frame = (DATA / path).resolve()
                        self.assertTrue(frame.is_relative_to(DATA / "images"))
                        with Image.open(frame) as im:
                            self.assertEqual((im.mode, im.size), ("RGB", (384, 256)))
                            digest = hashlib.sha256(im.tobytes()).hexdigest()
                        self.assertNotIn(digest, frames)
                        frames.add(digest)
                        image_count += 1

                    # Check the actual image-expanded input against an independently
                    # constructed suffix. No prompt or padding token can contribute.
                    batch = dataset[i]
                    tokens, labels = batch["input_ids"][0], batch["labels"][0]
                    self.assertEqual(tokens.device.type, "cpu")
                    self.assertEqual("pixel_values" in batch, bool(row["images"]))
                    if row["images"]:
                        self.assertEqual(len(batch["image_grid_thw"]), len(row["images"]))
                        self.assertTrue(torch.isfinite(batch["pixel_values"]).all())
                    encode = self.processor.tokenizer.encode
                    expected = encode(target, add_special_tokens=False)
                    suffix = encode("\n", add_special_tokens=False)
                    start = len(tokens) - len(expected) - len(suffix)
                    self.assertGreater(start, 0)
                    self.assertEqual(tokens[start:].tolist(), expected + suffix)
                    self.assertEqual(labels.tolist(), [-100] * start + expected + [-100] * len(suffix))
                    prefix = tuple(tokens[:start].tolist())
                    self.assertNotIn(prefix, prompts)
                    prompts.add(prefix)
                    print(split, row["id"], "tokens", len(tokens), "supervised", len(expected))
            self.assertEqual(image_count, 1)


if __name__ == "__main__":
    unittest.main()
