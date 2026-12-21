"""Offline checks for the Fast-RUA prompt budget (no weights or inference server)."""

import base64
import io
import unittest

from PIL import Image

from rua_harness.runtime.context_manager.budget import TokenBudget


def jpeg(width, height, quality=90):
    data = io.BytesIO()
    Image.new("RGB", (width, height)).save(data, "JPEG", quality=quality)
    url = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


class TokenBudgetTests(unittest.TestCase):
    def setUp(self):
        self.budget = TokenBudget(32768)
        self.messages = [{"role": "system", "content": "robot " * 100}]

    def test_output_reservation(self):
        self.assertEqual(self.budget.input_limit, 24576)
        self.assertEqual(TokenBudget(4096, 1024).input_limit, 3072)
        for window, reserve in [(0, 0), (8192, 8192), (4096, 8192), (4096, -1)]:
            with self.subTest(window=window, reserve=reserve), self.assertRaises(ValueError):
                TokenBudget(window, reserve)

    def test_images_use_patch_grid_instead_of_jpeg_bytes(self):
        def cost(*images):
            return self.budget.estimate([{"role": "user", "content": list(images)}])

        self.assertEqual(cost(jpeg(640, 480)) - cost(), 302)
        self.assertEqual(cost(jpeg(640, 480, 15)), cost(jpeg(640, 480, 95)))
        self.assertEqual(cost(jpeg(1932, 480), jpeg(640, 480)) - cost(), 902 + 302)
        self.assertEqual(cost(jpeg(32, 32)) - cost(), 64 + 2)

    def test_unknown_image_header_is_charged_without_fetching(self):
        for url in ("https://example.invalid/frame.jpg", "data:image/jpeg;base64,!!!!"):
            part = {"type": "image_url", "image_url": {"url": url}}
            self.assertGreater(self.budget.estimate([{"role": "user", "content": [part]}]), 1000)

    def test_numeric_feedback_schema_and_calls(self):
        estimate = self.budget.estimate
        self.assertGreater(estimate([{"role": "tool", "content": "0.307"}]),
                           estimate([{"role": "tool", "content": "bowl!"}]))
        tools = [{"type": "function", "function": {"name": "python"}}]
        self.assertGreater(estimate(self.messages, tools), estimate(self.messages))
        call = {"function": {"name": "python", "arguments": '{"code":"robot.look()"}'}}
        assistant = {"role": "assistant", "tool_calls": [call], "content": ""}
        count = estimate([assistant])
        self.assertGreater(count, estimate([{"role": "assistant", "content": ""}]))
        # Local Transformers serve discards the raw echo when structured calls exist.
        assistant["content"] = "<tool_call>robot.look()</tool_call>"
        self.assertEqual(count, estimate([assistant]))

    def test_calibration_uses_submitted_prompt_once_including_cached_tokens(self):
        for field in ("prompt", "prompt_tokens", "input_tokens"):
            budget = TokenBudget(32768)
            sent = budget.record_request(self.messages)
            budget.estimate([{"role": "user", "content": "unrelated candidate"}])
            budget.update_token_info({field: sent + 32, "cached": 128})
            calibrated = budget.estimate(self.messages)
            self.assertAlmostEqual(calibrated, sent + 32, delta=1)
            budget.update_token_info({field: 3})
            self.assertEqual(budget.estimate(self.messages), calibrated)

    def test_picture_drop_and_missing_usage_do_not_distort_calibration(self):
        messages = self.messages + [{"role": "user", "content": [jpeg(640, 480)]}]
        with_pic = self.budget.record_request(messages)
        self.budget.update_token_info({"prompt": with_pic - 20})
        calibrated = self.budget.estimate(messages)
        self.assertAlmostEqual(calibrated, with_pic - 20, delta=1)
        without_pic = self.messages + [{"role": "user", "content": []}]
        self.assertEqual(calibrated - self.budget.estimate(without_pic), 302)
        for usage in (None, {}, {"prompt": 0}, {"prompt": -1}, {"prompt": "unknown"}):
            self.budget.record_request(messages)
            self.budget.update_token_info(usage)
            self.assertEqual(self.budget.estimate(messages), calibrated)


if __name__ == "__main__":
    unittest.main()
