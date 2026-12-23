"""Evaluate one robot-tool decision per held-out observation. Never execute a call."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HARNESS = ROOT / "0_Fast-RUA" / "harness"
MODEL = ROOT / "1_models" / "Qwen3.5-4B"
sys.path[:0] = [str(HARNESS / "services"), str(HARNESS / "src")]
sys.path.append(str(HERE.parent / ".smoke-deps"))
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

from function_generation import ToolHeader, managed_config
from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.tool_feedback import correction
from rua_harness.xpl.object_tools import _validate


CALL = re.compile(r"<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAMETER = re.compile(r"<parameter=(\w+)>\s*([^<>]*?)\s*</parameter>\s*")
METRICS = ("protocol", "valid", "grounded", "tool_match", "essential", "exact")
AUTO_TOOLS = {"inspect_object", "pick_object", "pick_and_place"}


def schema(row):
    return {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}


def normalize(name, args, row):
    error = correction(name, args, row["tools"])
    if error:
        raise ValueError(error)
    # The episode validates finish and python directly. Their schema has text fields.
    if name in {"finish", "python"}:
        return args
    try:
        return _validate(name, args)
    except CallFailed as exc:
        raise ValueError(str(exc)) from exc


def reference(row):
    assistant = row["messages"][-1]
    call, = assistant["tool_calls"]
    fn = call["function"]
    if assistant["role"] != "assistant" or assistant.get("content") or fn["name"] == "python":
        raise ValueError("The final assistant turn must be a structured teacher action.")
    args = fn["arguments"]
    return fn["name"], normalize(fn["name"], json.loads(args) if isinstance(args, str) else args, row)


def grounded(args, observed):
    return all(value in observed for name, value in args.items() if name.endswith("_id"))


def parse_call(raw):
    match = CALL.fullmatch(raw.strip())
    if match is None:
        raise ValueError("Expected one complete XML tool call.")
    name, body = match.groups()
    pairs = PARAMETER.findall(body)
    args = dict(pairs)
    if len(pairs) != len(args) or PARAMETER.sub("", body).strip():
        raise ValueError("Malformed or repeated parameter tag.")
    return name, args


def effective(name, args, fields):
    out = {k: f["default"] for k, f in fields.items() if "default" in f}
    if name in {"inspect_object", "measure_object"} and "features" in fields:
        out["features"] = False
    if name in {"pick_object", "pick_and_place"} and "destination_id" in args and "relation" in fields:
        out["relation"] = "on"
        if "orientation" in fields:
            out["orientation"] = "auto"
    out.update(args)
    if name == "finish":
        out.pop("summary", None)
    for key in ("text", "query"):
        if key in out:
            out[key] = " ".join(out[key].casefold().rstrip("?.! \t\n").split())
    return out


def equivalent(name, actual, expected, row):
    """Allow declared defaults and an arm choice that is unambiguous in this state."""
    fields = schema(row)[name]["properties"]
    actual, expected = effective(name, actual, fields), effective(name, expected, fields)
    offered = set(fields.get("arm", {}).get("enum", ())) - {"auto"}
    if name in AUTO_TOOLS and len(offered) == 1:
        arm = next(iter(offered))
        if actual.get("arm") == "auto":
            actual["arm"] = arm
        if expected.get("arm") == "auto":
            expected["arm"] = arm
    return actual == expected


def score(raw, row, *, transport_error=None):
    result = {"raw": raw, **dict.fromkeys(METRICS, False)}
    try:
        if transport_error:
            raise ValueError(transport_error)
        name, args = parse_call(raw)
    except ValueError as exc:
        return dict(result, error=str(exc), outcome="invalid_protocol")
    return score_action(name, args, row, raw=raw)


def score_action(name, args, row, *, raw=None):
    """Use the same scoring after extracting a native JSON call or parsing model XML."""
    expected_name, expected_args = reference(row)
    result = {"raw": raw, **dict.fromkeys(METRICS, False)}
    if not isinstance(name, str) or not name or not isinstance(args, dict):
        return dict(result, error="Expected a named call and argument object", outcome="invalid_protocol")
    result.update(protocol=True, tool_match=name == expected_name, name=name, arguments=args)
    try:
        args = normalize(name, args, row)
    except ValueError as exc:
        return dict(result, error=str(exc), outcome="invalid_arguments")
    result.update(valid=True, arguments=args)
    if not grounded(args, row["meta"]["observed_ids"]):
        return dict(result, outcome="unmeasured_id")
    result["grounded"] = True
    if name != expected_name:
        return dict(result, outcome="wrong_tool")
    result["exact"] = args == expected_args
    result["essential"] = equivalent(name, args, expected_args, row)
    return dict(result, outcome="exact" if result["exact"] else "equivalent" if result["essential"]
                else "wrong_arguments")


def image_path(folder, name):
    path = (folder / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(folder / "images"):
        raise ValueError(f"Image path must be relative and within the dataset's images folder: {name!r}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def rows_and_hash(file):
    folder = file.parent
    content = file.read_bytes()
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct IDs in a nonempty held-out split.")
    for row in rows:
        meta = row["meta"]
        if not meta["episode"] or not meta["family"] or not meta["phase"] or not isinstance(meta["observed_ids"], list):
            raise ValueError(f"Missing scene or phase metadata on {row['id']}")
        _, args = reference(row)
        if not grounded(args, meta["observed_ids"]):
            raise ValueError(f"Teacher action uses an unobserved ID on {row['id']}")
        names = [p["image"] for msg in row["messages"][:-1] if isinstance(msg.get("content"), list)
                 for p in msg["content"] if p["type"] == "image"]
        if names != row["images"]:
            raise ValueError(f"Image list does not match the message order on {row['id']}")
    image_hashes = {name: sha256(image_path(folder, name).read_bytes()).hexdigest()
                    for name in sorted({name for row in rows for name in row["images"]})}
    hasher = sha256(content)
    hasher.update(json.dumps(image_hashes, sort_keys=True).encode())
    return rows, hasher.hexdigest(), set(image_hashes.values())


def assert_disjoint(train, episodes, eval_images, scene_seeds=()):
    """Detect exact episode and RGB overlap before comparing any models."""
    if train.is_dir():
        train = train / "train.jsonl"
    seen_images = set()
    with train.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row["meta"]
            if meta["episode"] in episodes or (meta.get("scene_seed") is not None
                                               and meta["scene_seed"] in scene_seeds):
                raise ValueError(f"Held-out episode appears in {train}: {row['id']}")
            for name in row["images"]:
                if name in seen_images:
                    continue
                seen_images.add(name)
                if sha256(image_path(train.parent, name).read_bytes()).hexdigest() in eval_images:
                    raise ValueError(f"Held-out image appears in {train}: {name}")


def encode_batch(processor, folder, rows):
    from PIL import Image

    prompts, images = [], []
    for row in rows:
        prompts.append(processor.apply_chat_template(row["messages"][:-1], tools=row["tools"],
                                                      tokenize=False, enable_thinking=False,
                                                      add_generation_prompt=True))
        if not prompts[-1].endswith("</think>\n\n"):
            raise ValueError(f"Unrecognized no-thinking prefix on {row['id']}")
        for name in row["images"]:
            with Image.open(image_path(folder, name)) as frame:
                images.append(frame.convert("RGB"))
    return processor(text=prompts, images=images or None, padding=True, return_tensors="pt")


class BatchHeaders:
    """Apply the production header trie for each row's own advertised tools."""

    def __init__(self, rows, tokenizer, width):
        self.headers = []
        encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
        for row in rows:
            specs = schema(row)
            empty = {name for name, spec in specs.items()
                     if spec.get("additionalProperties") is False and not spec.get("properties")}
            self.headers.append(ToolHeader(specs, encode, width, no_arguments=empty))
        self.width = width
        self.limit = max(header.limit for header in self.headers)

    def __call__(self, input_ids, scores):
        if input_ids.shape[-1] - self.width >= self.limit:
            return scores
        for i, prefix in enumerate(input_ids[:, self.width:].tolist()):
            allowed = self.headers[i].allowed(prefix)
            if allowed is not None:
                original = scores[i, allowed]
                scores[i, :] = -float("inf")
                scores[i, allowed] = original
        return scores


def decode_calls(model, processor, rows, folder, max_new_tokens):
    from transformers import LogitsProcessorList
    from transformers.cli.serving.utils import get_tool_call_config, parse_tool_calls

    tokenizer = processor.tokenizer
    inputs = encode_batch(processor, folder, rows).to(model.device)
    width = inputs["input_ids"].shape[-1]
    header = BatchHeaders(rows, tokenizer, width)
    config = managed_config(tokenizer.backend_tokenizer, names=())
    wire = get_tool_call_config(processor, model)
    output = model.generate(**inputs, **config, max_new_tokens=max_new_tokens,
                            logits_processor=LogitsProcessorList([header]))
    results = []
    for row, generated in zip(rows, output[:, width:].tolist(), strict=True):
        stop = next((i for i, token in enumerate(generated) if token in config["eos_token_id"]), None)
        tokens = generated if stop is None else generated[:stop + 1]
        raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        error = None
        if not tokens or tokens[-1] != wire["etc_id"]:
            error = "Generation ended without a complete tool terminator."
        else:
            try:
                name, args = parse_call(raw)
                calls = parse_tool_calls(processor, tokens, wire["schema"])
                if not calls or len(calls) != 1:
                    error = "Serving parser could not extract one call."
                else:
                    wire_args = json.loads(calls[0]["arguments"])
                    if wire_args is None and not schema(row).get(name, {}).get("required"):
                        wire_args = {}
                    if calls[0]["name"] != name or wire_args != args:
                        error = "Serving parser disagrees with the XML arguments."
            except (ValueError, TypeError, KeyError) as exc:
                error = f"Could not read the call: {exc}"
        results.append(score(raw, row, transport_error=error))
    return results


def totals(choices):
    return {"count": len(choices), **{m: sum(choice[m] for choice in choices) for m in METRICS},
            "outcomes": dict(Counter(choice["outcome"] for choice in choices))}


def summarize(probes, modes):
    episodes = {}
    for probe in probes:
        episodes.setdefault(probe["episode"], []).append(probe)
    by_model = {}
    for mode in modes:
        chosen = [p for p in probes if mode in p["choices"]]
        groups = {}
        for key in ("family", "phase", "expected_tool"):
            groups[key] = {value: totals([p["choices"][mode] for p in chosen if p[key] == value])
                           for value in sorted({p[key] for p in chosen})}
        fully_scored = [items for items in episodes.values() if all(mode in p["choices"] for p in items)]
        trajectory = {"count": len(fully_scored),
                      "all_steps_essential": sum(all(p["choices"][mode]["essential"] for p in items)
                                                 for items in fully_scored)}
        by_model[mode] = {"overall": totals([p["choices"][mode] for p in chosen]),
                          "episode_reference_steps": trajectory, **groups}
    paired = {}
    for before, after in combinations(modes, 2):
        choices = [(p["choices"][before], p["choices"][after]) for p in probes
                   if before in p["choices"] and after in p["choices"]]
        scores = {}
        for key in METRICS:
            wins = sum(not a[key] and b[key] for a, b in choices)
            regressions = sum(a[key] and not b[key] for a, b in choices)
            scores[key] = dict(gained=wins, lost=regressions, net=wins - regressions)
        paired[f"{before} -> {after}"] = dict(count=len(choices), **scores)
    return dict(models=by_model, paired=paired)


def write_report(path, result):
    result["summary"] = summarize(result["probes"], result["weights"])
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def weights_stamp(path):
    return {"path": str(path), "sha256": {name: sha256((path / name).read_bytes()).hexdigest()
            for name in ("adapter_config.json", "adapter_model.safetensors")}}


def evaluate(args, data, rows, fingerprint):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_path = args.model.resolve()
    models = {} if args.skip_base else {"base": None}
    for entry in args.adapter:
        name, sep, path = entry.partition("=")
        if not sep or not re.fullmatch(r"[\w-]+", name) or name in {*models, "base"}:
            raise ValueError("Supply a unique non-base adapter as NAME=PATH.")
        models[name] = Path(path).resolve()
    if not models:
        raise ValueError("Select at least one model.")
    weight_ids = {name: weights_stamp(path) if path else None for name, path in models.items()}
    settings = dict(data_sha256=fingerprint, model=str(model_path), thinking=False, temperature=0,
                    batch_size=args.batch_size, max_new_tokens=args.max_new_tokens)
    if args.output.exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume or another output path: {args.output}")
        result = json.loads(args.output.read_text())
        if result["settings"] != settings:
            raise ValueError("Held-out data, base path or decoding settings changed since the cached run.")
        if any(mode in result["weights"] and result["weights"][mode] != stamp
               for mode, stamp in weight_ids.items()):
            raise ValueError("An existing evaluation name points to different adapter weights.")
    else:
        probes = []
        for row in rows:
            name, params = reference(row)
            probes.append(dict(id=row["id"], episode=row["meta"]["episode"], family=row["meta"]["family"],
                               phase=row["meta"]["phase"], expected_tool=name, expected_arguments=params,
                               choices={}))
        result = dict(settings=settings, weights={}, probes=probes)
    result["weights"].update(weight_ids)
    if all(mode in probe["choices"] for mode in models for probe in result["probes"]):
        print("All requested choices are already cached.")
        return
    if not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one BF16-capable CUDA device for evaluation.")
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    base = AutoModelForImageTextToText.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16,
                                                       attn_implementation="sdpa").to("cuda:0").eval()
    model = base
    for mode, adapter in models.items():
        pending = [(r, p) for r, p in zip(rows, result["probes"], strict=True) if mode not in p["choices"]]
        if not pending:
            continue
        if adapter:
            if model is base:
                model = PeftModel.from_pretrained(base, adapter, adapter_name=mode, local_files_only=True)
            else:
                model.load_adapter(adapter, mode, local_files_only=True)
            model.set_adapter(mode)
            model.eval()
        # Group similar prompt and image counts to cut the left padding.
        pending.sort(key=lambda x: (len(x[0]["images"]), len(x[0]["messages"])))
        started = time.monotonic()
        with torch.inference_mode(), (model.disable_adapter() if adapter is None and model is not base else nullcontext()):
            for offset in range(0, len(pending), args.batch_size):
                batch = pending[offset:offset + args.batch_size]
                predictions = decode_calls(model, processor, [r for r, _ in batch], data.parent,
                                           args.max_new_tokens)
                for (_, record), decision in zip(batch, predictions, strict=True):
                    record["choices"][mode] = decision
                if offset == 0 or (offset // args.batch_size + 1) % 8 == 0:
                    write_report(args.output, result)
                    print(f"{mode} {min(len(pending), offset + args.batch_size)}/{len(pending)} "
                          f"{time.monotonic() - started:.1f}s", flush=True)
        write_report(args.output, result)
        print(mode, json.dumps(result["summary"]["models"][mode]["overall"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Held-out val.jsonl file or its parent folder")
    parser.add_argument("--train-data", action="append", default=[], type=Path,
                        help="Training split to check for episode and image overlap, repeatable")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--adapter", action="append", default=[], help="NAME=adapter path, repeatable")
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, help="JSON report with raw replies, scores and paired changes")
    parser.add_argument("--resume", action="store_true", help="Keep verified existing predictions")
    parser.add_argument("--check", action="store_true", help="Validate corpus and teacher calls on the CPU")
    args = parser.parse_args()
    if min(args.batch_size, args.max_new_tokens) < 1 or (not args.check and args.output is None):
        parser.error("Use positive generation limits and give --output for model evaluation.")
    data = args.data.resolve()
    if data.is_dir():
        data /= "val.jsonl"
    rows, fingerprint, rgb_hashes = rows_and_hash(data)
    episodes = {r["meta"]["episode"] for r in rows}
    seeds = {r["meta"].get("scene_seed") for r in rows}
    for path in args.train_data:
        assert_disjoint(path.resolve(), episodes, rgb_hashes, seeds)
    print(f"HELDOUT_OK rows={len(rows)} episodes={len(episodes)} sha256={fingerprint}", flush=True)
    if not args.check:
        args.output = args.output.resolve()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        evaluate(args, data, rows, fingerprint)


if __name__ == "__main__":
    main()
