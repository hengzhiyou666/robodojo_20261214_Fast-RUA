"""CPU checks for the curriculum sampler and padded selective-logit loss."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoProcessor

from curriculum.train import batch_loss, open_splits
from smoke.run import read_samples, loss
from test_adapter import fake_base


def fake_row(key, episode, image):
    return dict(id=key, images=[f"images/{image}.jpg"], meta=dict(source="synthetic_tabletop", episode=episode),
                messages=[dict(role="assistant", tool_calls=[dict(function=dict(name="finish"))])])


class DecisionIndexTest(unittest.TestCase):
    def test_random_seek_and_split_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            train, val = (Path(folder) / f"{split}.jsonl" for split in ("train", "val"))
            rows = [fake_row("一", "episode_a", "image_a"), fake_row("two", "episode_a", "image_a")]
            train.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
            independent = fake_row("three", "episode_b", "image_b")
            val.write_text(json.dumps(independent) + "\n")
            a, b = open_splits(train, val)
            self.assertEqual(a[1], rows[1])
            self.assertEqual(a[0], rows[0])
            self.assertEqual(b[0], independent)
            for leaked in (fake_row("three", "episode_a", "image_b"), fake_row("three", "episode_b", "image_a")):
                val.write_text(json.dumps(leaked) + "\n")
                with self.assertRaisesRegex(RuntimeError, "split leakage"):
                    open_splits(train, val)


class SelectiveLossTest(unittest.TestCase):
    def test_two_different_lengths_with_and_without_rgb(self):
        torch.set_num_threads(2)
        model_dir = Path(__file__).resolve().parents[2] / "1_models/Qwen3.5-4B"
        processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        train, _ = read_samples(processor)
        model = fake_base().eval()
        image = next(row for row in train if "pixel_values" in row[0])
        text = next(row for row in train if "pixel_values" not in row[0])
        with torch.no_grad():
            expected = (loss(model, image) + loss(model, text)) / 2
            for pair in ((image, text), (text, image)):
                torch.testing.assert_close(batch_loss(model, pair, processor.tokenizer.pad_token_id), expected,
                                           rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
