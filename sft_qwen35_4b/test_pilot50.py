"""Offline regression checks for final-call supervision and scoring on all 60 RGB rows."""
import json
import os
from pathlib import Path
import re
import sys
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
HERE = Path(__file__).resolve().parent
DATA = HERE / "pilot50"
sys.path[:0] = [str(HERE), str(HERE / ".smoke-deps"), str(HERE.parent / "0_Fast-RUA")]
import torch
from transformers import AutoProcessor
from compare_current_adapter import score
from current_tools.run import read_samples
from sft.data import Decisions


class Pilot50(unittest.TestCase):
    def test_dynamic_policy_and_first_export(self):
        rows = [json.loads(line) for split in ("train", "val")
                for line in (DATA / f"{split}.jsonl").read_text().splitlines()]
        self.assertEqual(json.loads((DATA / "remote_lift.json").read_text()), rows[0])
        self.assertIn(rows[0]["messages"][0]["content"], (DATA / "remote_lift.md").read_text())
        all_tools = {entry["function"]["name"] for row in rows for entry in row["tools"]}
        for row in rows:
            with self.subTest(key=row["id"]):
                names = {entry["function"]["name"] for entry in row["tools"]}
                policy = row["messages"][0]["content"]
                words = set(re.findall(r"\b\w+\b", policy))
                self.assertEqual(words & all_tools, names)
                self.assertNotIn("<!--", policy)
                self.assertNotIn("hang", words)
                self.assertNotIn("needs_correction", words)
                self.assertNotIn("Robot state after turn", policy)
                self.assertNotIn("center=", policy)
                self.assertIn("Current tool priorities by arm", policy)
                meta = row["meta"]
                self.assertEqual("place_object" in words, meta["hand_state"] == "confirmed")
                if meta["hand_state"] == "miss":
                    self.assertIn(f'{meta["feedback_arm"]} (empty) Closed and empty.', policy)

    def test_labels(self):
        proc = AutoProcessor.from_pretrained(HERE.parent / "1_models/Qwen3.5-4B", local_files_only=True)
        batches = read_samples(proc, DATA, pilot50=True)
        ids, episodes, frames = set(), set(), set()
        for split, batch in zip(("train", "val"), batches):
            dataset = Decisions(DATA / f"{split}.jsonl", proc, max_length=8192)
            self.assertEqual(len(batch), len(dataset))
            for i, (inputs, positions, targets) in enumerate(batch):
                row = dataset.row(i)
                with self.subTest(key=row["id"]):
                    meta = row["meta"]
                    self.assertFalse(meta["executed"])
                    self.assertTrue(meta["synthetic_feedback"])
                    for seen, value in [(ids, row["id"]), (episodes, meta["episode"]), (frames, meta["frame"])]:
                        self.assertNotIn(value, seen)
                        seen.add(value)
                    self.assertEqual(len(row["images"]), 1)
                    self.assertNotIn(meta["note"], json.dumps(row["messages"], ensure_ascii=False))
                    example = dataset[i]
                    torch.testing.assert_close(inputs["input_ids"], example["input_ids"])
                    torch.testing.assert_close(inputs["pixel_values"], example["pixel_values"])
                    labels = torch.full_like(example["input_ids"], -100)
                    labels[0, positions + 1] = targets
                    torch.testing.assert_close(labels, example["labels"])
                    call = proc.tokenizer.decode(targets, skip_special_tokens=True)
                    self.assertEqual(call.count("<tool_call>"), 1)
                    self.assertTrue(score(call, row)["exact"], call)
        self.assertEqual(len(ids), 60)


if __name__ == "__main__":
    unittest.main()
