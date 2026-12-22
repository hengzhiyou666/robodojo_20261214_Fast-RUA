"""Check synthetic or pilot tool calls offline. Only --train enables a single GPU LoRA run."""
import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
if "--train" not in sys.argv:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor
from smoke.run import adapter_digest, encode, evaluate, loss, reload_and_check, require


def read_samples(processor, data=HERE, *, pilot50=False):
    splits, ids = [], set()
    source = "reannotated_sim" if pilot50 else "synthetic_smoke"
    counts = (50, 10) if pilot50 else (17, 5)
    episodes, frames = set(), set()
    for name, n in zip(("train", "val"), counts):
        rows = [json.loads(line) for line in (data / f"{name}.jsonl").read_text().splitlines()]
        require(len(rows) == n, f"Expected {n} {name} samples")
        batch = []
        for row in rows:
            require(row["id"] not in ids, "Duplicate ID")
            ids.add(row["id"])
            meta = row["meta"]
            require(meta["protocol"] == "current_tools", "Wrong protocol")
            if pilot50:
                require(meta["benchmark"] in {"libero", "robotwin", "robocasa"}, "Unexpected benchmark")
                episode = (meta["benchmark"], meta["episode"])
                require(meta["frame"] and row["images"], "Missing source RGB")
                if name == "train":
                    episodes.add(episode)
                    frames.add(meta["frame"])
                else:
                    require(episode not in episodes and meta["frame"] not in frames, "Train/val leakage")
            call, = row["messages"][-1]["tool_calls"]
            fn = call["function"]
            state = meta["hand_state"]
            tools = {s["function"]["name"] for s in row["tools"]}
            require(("place_object" in tools) == (state == "confirmed"), "Inconsistent saved grasp")
            if fn["name"] == "verify_grasp":
                require(state == "uncertain", "Expected an unverified load")
            if fn["name"] == "align_and_insert":
                require(state == "confirmed" and fn["arguments"]["arm"] == meta["carry_arm"],
                        "Insertion requires the holding arm")
            batch.append(encode(processor, row, folder=data, expected_source=source))
        splits.append(batch)
    return splits


def fit(base, train, val, folder):
    """Same adapter scope as smoke/run.py, normalizing the last singleton separately."""
    from peft import LoraConfig, get_peft_model

    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = [name for name, module in base.named_modules()
              if "language_model.layers." in name and isinstance(module, torch.nn.Linear)
              and name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))]
    require(layers, "No language attention projections")
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0., target_modules=layers, bias="none")
    model = get_peft_model(base, config)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    require(params and all("lora_" in k and "language_model." in k for k in params), "Unexpected trainable tensors")
    before = adapter_digest(model)
    metrics = dict(initial_val_loss=evaluate(model, val), training=[],
                   trainable=sum(p.numel() for p in params.values()))
    optimizer = torch.optim.AdamW(params.values(), lr=5e-5, weight_decay=0.)
    model.train()
    for i in range(0, len(train), 2):
        group = train[i:i + 2]
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for sample in group:
            part = loss(model, sample) / len(group)
            require(torch.isfinite(part).item(), "Nonfinite loss")
            part.backward()
            total += float(part.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True))
        require(norm > 0., "No gradient")
        optimizer.step()
        record = dict(step=i // 2 + 1, examples=len(group), mean_loss=total, grad_norm=norm)
        metrics["training"].append(record)
        print("STEP", record, flush=True)
    metrics.update(trained_val_loss=evaluate(model, val), adapter_sha256=adapter_digest(model))
    require(metrics["adapter_sha256"] != before, "Adapter did not change")
    model.save_pretrained(folder / "adapter", safe_serialization=True, save_embedding_layers=False)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", type=Path, default=HERE.parents[1] / "1_models/Qwen3.5-4B")
    parser.add_argument("--pilot50", action="store_true", help="Use the 50+10 reannotated simulation samples")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="CPU-only encoding and supervision check (default)")
    mode.add_argument("--train", action="store_true", help="Explicitly run a single LoRA pass on one BF16 GPU")
    args = parser.parse_args()
    path = args.model.resolve()
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    require(config.model_type == "qwen3_5" and config.text_config.hidden_size == 2560,
            "Expected a Qwen3.5-4B config")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    data = HERE.parent / "pilot50" if args.pilot50 else HERE
    train, val = read_samples(processor, data, pilot50=args.pilot50)
    print(f"DATA_OK {len(train)} train / {len(val)} val")
    if not args.train:
        return

    import peft
    import transformers
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "Select exactly one BF16-capable GPU via CUDA_VISIBLE_DEVICES")
    torch.manual_seed(42)
    if args.pilot50:
        random.Random(42).shuffle(train)
        fingerprints = {s: sha256((data / f"{s}.jsonl").read_bytes()).hexdigest() for s in ("train", "val")}
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=data))
    print("OUTPUT", folder, flush=True)

    def new_base():
        return AutoModelForImageTextToText.from_pretrained(
            path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")

    metrics = fit(new_base(), train, val, folder)
    gc.collect()
    torch.cuda.empty_cache()
    reload_and_check(new_base(), folder, metrics, val)
    metrics.update(model=path.name, gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                   transformers=transformers.__version__, peft=peft.__version__,
                   peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    if args.pilot50:
        metrics.update(dataset="pilot50", jsonl_sha256=fingerprints, seed=42, enable_thinking=False,
                       train_size=len(train), validation_size=len(val))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    if args.pilot50:
        print("PILOT50_OK", folder)
        print(f"对比微调前后工具选择    bash sft_qwen35_4b/pilot50.sh --compare '{folder}'")
    else:
        print("SFT_SMOKE_OK", folder)


if __name__ == "__main__":
    main()
