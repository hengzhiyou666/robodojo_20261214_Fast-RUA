"""Read independent snapshot requests and predict one tool call each, without a robot.

From harness: .venvs/model-server/bin/python -IB experiments/recovery_scene/probe_qwen.py PATH/requests.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HARNESS = Path(__file__).resolve().parents[2]
ROOT = HARNESS.parents[1]
MODEL = ROOT / "1_models/Qwen3.5-4B"
SFT = ROOT / "sft_qwen35_4b"
ADAPTER = SFT / "pilot50/run-970hgkpl/adapter"
sys.path[:0] = [str(HARNESS / "services"), str(HARNESS / "src")]
sys.path.append(str(SFT / ".smoke-deps"))
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList
from transformers.cli.serving.utils import BaseHandler, Modality, get_tool_call_config, parse_tool_calls

from function_generation import ToolHeader, managed_config
from rua_harness.runtime.tool_feedback import correction


def encode_request(processor, row):
    messages = BaseHandler.get_processor_inputs_from_messages(row["messages"], Modality.VLM)
    for message in messages:
        for part in message["content"]:
            if part["type"] == "text":
                continue
            if part["type"] != "image" or not part["url"].startswith(
                    ("data:image/png;base64,", "data:image/jpeg;base64,")):
                raise ValueError("Only inline PNG and JPEG images are supported.")
    return processor.apply_chat_template(messages, tools=row["tools"], add_generation_prompt=True,
                                         enable_thinking=False, tokenize=True, return_dict=True,
                                         return_tensors="pt")


@torch.inference_mode()
def choose(model, processor, row):
    inputs = encode_request(processor, row).to(model.device)
    start = inputs["input_ids"].shape[-1]
    tools = row["tools"]
    specs = {fn["name"]: fn["parameters"] for fn in (t["function"] for t in tools)}
    tokenizer = processor.tokenizer
    empty = [k for k, spec in specs.items() if not spec["properties"] and not spec.get("additionalProperties", True)]
    header = ToolHeader(specs, lambda t: tokenizer.encode(t, add_special_tokens=False), start, no_arguments=empty)
    config = managed_config(tokenizer.backend_tokenizer, names=())
    output = model.generate(**inputs, **config, max_new_tokens=1024, logits_processor=LogitsProcessorList([header]))
    tokens = output[0, start:].tolist()
    fmt = get_tool_call_config(processor, model)
    calls = parse_tool_calls(processor, tokens, fmt["schema"])
    if not calls or len(calls) != 1 or tokens[-1] != fmt["etc_id"]:
        return dict(valid=False, error="No single complete tool call")
    name = calls[0]["name"]
    args = json.loads(calls[0]["arguments"])
    if args is None and name in specs and not specs[name]["required"]:
        args = {}
    error = correction(name, args, tools)
    result = dict(name=name, arguments=args, valid=not error)
    if error:
        result["error"] = error
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    requests = json.loads(args.requests.read_text())
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").to("cuda:0")
    model.load_adapter(str(ADAPTER), adapter_name="pilot50")
    model.set_adapter("pilot50")
    model.eval()
    print("Qwen3.5-4B, adapter:", model.active_adapters(), "thinking=False", flush=True)
    choices = {}
    for name, row in requests.items():
        choices[name] = choose(model, processor, row)
        print(name, choices[name], flush=True)
    args.requests.with_name("choices.json").write_text(json.dumps(choices, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
