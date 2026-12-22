"""Derive local Transformers generation constraints from the installed tool tokenizer."""
from __future__ import annotations

import json
from pathlib import Path
import sys


class ToolHeader:
    """Per-request logits processor for one canonical Qwen function header.

    Build the trie with complete strings. The tokenizer can merge punctuation
    with the first part of a tool name. Never select argument values here.
    """

    def __init__(self, names, encode, prompt_length, *, no_arguments=()):
        self.start = prompt_length
        self.limit = 0
        self.root = {}
        for name in names:
            header = f"<tool_call>\n<function={name}>\n"
            # A closed, empty schema cannot have any parameter tag. A tool
            # with optional fields still needs an unconstrained argument body.
            if name in no_arguments:
                header += "</function>\n</tool_call>"
            tokens = encode(header)
            node = self.root
            for token in tokens:
                node = node.setdefault(token, {})
            self.limit = max(self.limit, len(tokens))
        if not self.limit:
            raise ValueError("A managed request must have at least one valid tool.")

    def allowed(self, generated):
        node = self.root
        for token in generated:
            if not node:
                return None
            if token not in node:
                raise ValueError("Unexpected generated tool header.")
            node = node[token]
        return list(node) or None

    def __call__(self, input_ids, scores):
        # Beyond the longest header, avoid copying even one token off the GPU.
        if input_ids.shape[-1] - self.start >= self.limit:
            return scores
        for row, generated in enumerate(input_ids[:, self.start:].tolist()):
            allowed = self.allowed(generated)
            if allowed is not None:
                original = scores[row, allowed]
                scores[row, :] = -float("inf")
                scores[row, allowed] = original
        return scores


def tool_prefixes(names, encode):
    """First distinct token of each XML function name, including its tag context.

    Tokenization can merge '=' with the start of a name. Two valid actions
    may also share several tokens, e.g. pick_object and pick_and_place.
    """
    tags = {name: encode(f"<function={name}>") for name in names}
    prefixes = {}
    for name, tokens in tags.items():
        for end in range(1, len(tokens) + 1):
            prefix = tokens[:end]
            if all(other == name or ids[:end] != prefix for other, ids in tags.items()):
                prefixes[name] = prefix
                break
    return prefixes


def one_function(config, encode, names=()):
    """Stop after one complete call. Do not allow a closing XML tag to close twice."""
    cfg = dict(config)
    end = encode("</tool_call>")
    if len(end) != 1:
        raise ValueError("This model does not provide a single tool-call terminator.")
    eos = cfg.get("eos_token_id") or []
    cfg["eos_token_id"] = list(dict.fromkeys((eos if isinstance(eos, list) else [eos]) + end))
    banned = list(cfg.get("bad_words_ids") or [])
    for name in ("parameter", "function"):
        close = f"</{name}>"
        for separator in ("", "\n", " ", "\n\n"):
            # Disallow the duplicated name as soon as the decoder can distinguish
            # it from the parent closing tag. Leave all argument values unrestricted.
            tokens = encode(close + separator + close[:-1])
            if tokens not in banned:
                banned.append(tokens)
    cfg["bad_words_ids"] = banned
    if names:
        # Private launcher metadata. Gateway strips it before sending a request.
        cfg["_tool_prefixes"] = tool_prefixes(names, encode)
    return cfg


def managed_config(tokenizer, names):
    """Use the same greedy decoding contract for both local Qwen3.5 checkpoints.

    The original Qwen checkpoint need not ship a generation_config.json.
    Resolve the chat stop tokens from each checkpoint's own vocabulary.
    """
    end = tokenizer.token_to_id("<|im_end|>")
    pad = tokenizer.token_to_id("<|endoftext|>")
    if end is None or pad is None:
        raise ValueError("Expected Qwen chat end and padding tokens")
    config = dict(eos_token_id=[end, pad], pad_token_id=pad, use_cache=True, do_sample=False)
    return one_function(config, lambda s: tokenizer.encode(s, add_special_tokens=False).ids, names)


if __name__ == "__main__":
    from tokenizers import Tokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from rua_harness.xpl.object_tools import ObjectTools

    model = Path(sys.argv[1])
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    names = [s["function"]["name"] for s in ObjectTools.schemas()] + ["python", "finish"]
    print(json.dumps(managed_config(tokenizer, names)))
