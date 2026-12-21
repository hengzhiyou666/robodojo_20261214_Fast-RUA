"""Estimate a single Fast-RUA 4B prompt without loading the model or a tokenizer."""

from __future__ import annotations

import base64
import io
import json
import math
import re
from collections.abc import Sequence

from PIL import Image


def _text_tokens(text: str) -> int:
    # English prose is about four bytes/token. Robot output contains many decimal
    # coordinates. Qwen tokenizes each digit separately, plus the surrounding punctuation.
    return (len(text.encode("utf-8")) + 5 * len(re.findall("[0-9]", text)) + 3) // 4


def _image_tokens(url: str) -> int:
    # Conversation sends JPEG data URIs. Read only a bounded header, never fetch a URL.
    header, sep, encoded = url[:4096].partition(",")
    if not sep or not header.startswith("data:image/") or not header.endswith(";base64"):
        return 1024
    try:
        data = base64.b64decode(encoded[:len(encoded) // 4 * 4], validate=True)
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as image:
            w, h = image.size
    except (ValueError, OSError, Image.DecompressionBombError):
        return 1024

    # Fast-RUA-4B-SFT processor_config.json: 16 px patches merged in pairs on each axis,
    # resized to 65,536 .. 16,777,216 pixels. Vision start/end delimiters cost two more.
    width, height = w / 32, h / 32
    tokens = round(width) * round(height)
    if tokens < 64:
        scale = math.sqrt(64 / (width * height))
        tokens = math.ceil(width * scale) * math.ceil(height * scale)
    elif tokens > 16384:
        scale = math.sqrt(16384 / (width * height))
        tokens = max(1, int(width * scale)) * max(1, int(height * scale))
    return tokens + 2


def _cost(messages: Sequence[dict], tools: Sequence[dict]) -> tuple[int, int]:
    text, vision = 8, 0  # assistant generation prefix
    if tools:
        # Qwen's tool-use instructions are inserted once before the tool schemas.
        text += 180 + _text_tokens(json.dumps(tools, ensure_ascii=False))
    for message in messages:
        text += 10  # role, separators and end-of-message markers
        # Transformers serve ignores echoed assistant text when tool_calls is present.
        # Counting both would charge this common Python cell twice.
        content = None if message.get("tool_calls") else message.get("content")
        if isinstance(content, str):
            text += _text_tokens(content)
        else:
            for part in content or ():
                if part.get("type") in ("image_url", "input_image"):
                    image = part["image_url"]
                    vision += _image_tokens(image if isinstance(image, str) else image["url"])
                else:
                    text += _text_tokens(part.get("text", ""))
        text += _text_tokens(message.get("reasoning") or message.get("reasoning_content") or "")
        for call in message.get("tool_calls") or ():
            text += 12 + _text_tokens(json.dumps(call.get("function", call), ensure_ascii=False))
    return text, vision


class TokenBudget:
    """Per-episode soft limit. Calibrate only against the last submitted prompt.

    The model server reports full prompt usage, including cached tokens. Keep vision
    separate so a picture-window change does not also rescale the remaining images.
    """

    def __init__(self, context_window: int, reserve_output: int = 8192):
        if not 0 <= reserve_output < context_window:
            raise ValueError("context_window must exceed the nonnegative output reservation")
        self.input_limit = context_window - reserve_output
        self._scale = 1.0
        self._pending: tuple[int, int] | None = None

    def estimate(self, messages: Sequence[dict], tools: Sequence[dict] = ()) -> int:
        """Estimate a candidate. Calls during compaction do not affect calibration."""
        text, vision = _cost(messages, tools)
        return math.ceil(text * self._scale) + vision

    def record_request(self, messages: Sequence[dict], tools: Sequence[dict] = ()) -> int:
        """Remember just the two token counts, without retaining any text or images."""
        text, vision = self._pending = _cost(messages, tools)
        return math.ceil(text * self._scale) + vision

    def update_token_info(self, usage: dict | None) -> None:
        pending, self._pending = self._pending, None
        if pending is None or not usage:
            return
        text, vision = pending
        prompt = usage.get("prompt") or usage.get("prompt_tokens") or usage.get("input_tokens")
        if isinstance(prompt, int) and prompt > vision:
            # Bound corrections in case a provider uses a different image or cache protocol.
            self._scale = min(1.5, max(0.7, (prompt - vision) / text))
