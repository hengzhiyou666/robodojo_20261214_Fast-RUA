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

from curriculum.train import batch_loss, check_resume_config, configure_gradient_checkpointing, open_splits, restore_history
from smoke.run import read_samples, loss
from test_adapter import fake_base


def fake_row(key, episode, image):
    return dict(id=key, images=[f"images/{image}.jpg"], meta=dict(source="synthetic_tabletop", episode=episode),
                messages=[dict(role="assistant", tool_calls=[dict(function=dict(name="finish"))])])


class ResumeTest(unittest.TestCase):
    def test_legacy_settings(self):
        saved = dict(micro_batch=1, gradient_checkpointing=True, update_rows=4,
                     learning_rate=5e-5, jsonl_sha256={"train": "abc"}, rank=8)
        requested = dict(saved, micro_batch=2, gradient_checkpointing=True,
                         uncheckpointed_layers=8, allocator_limit_gib=65)
        check_resume_config(saved, requested)
        check_resume_config(requested, saved)
        check_resume_config(saved, dict(requested, gradient_checkpointing=False, uncheckpointed_layers=0))
        for key in ("update_rows", "learning_rate", "jsonl_sha256", "rank"):
            with self.assertRaisesRegex(RuntimeError, key):
                check_resume_config(saved, dict(requested, **{key: None}))

    def test_discard_partial_log_only_after_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "updates.jsonl"
            original = '{"step": 1}\n{"step": 2}\n{"ste'
            log.write_text(original)
            with self.assertRaises(ValueError):
                restore_history(log, 3)
            self.assertEqual(log.read_text(), original)
            restore_history(log, 1)
            self.assertEqual(log.read_text(), '{"step": 1}\n')


class GradientCheckpointingTest(unittest.TestCase):
    def test_partial_checkpointing_preserves_gradients(self):
        torch.set_num_threads(2)
        model = fake_base().train()
        layers = model.model.language_model.layers
        params = [layer.mlp.down_proj.weight for layer in layers]
        inputs = torch.tensor([[2, 3, 4, 5]])

        configure_gradient_checkpointing(model, 0)
        self.assertEqual([layer.gradient_checkpointing for layer in layers], [True, True])
        expected = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits.mean()
        expected_grads = torch.autograd.grad(expected, params)

        configure_gradient_checkpointing(model, 1)
        self.assertEqual([layer.gradient_checkpointing for layer in layers], [True, False])
        actual = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits.mean()
        torch.testing.assert_close(actual, expected)
        for actual_grad, expected_grad in zip(torch.autograd.grad(actual, params), expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)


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
