"""Train Qwen3.5-4B LoRA from JSONL tool decisions with local RGB assets."""

import argparse
from collections import Counter
import contextlib
import fcntl
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from smoke.run import adapter_digest, encode, loss, require

ALLOWED_SOURCES = frozenset({"synthetic_tabletop", "reannotated_sim"})


class DecisionFile:
    """Keep line offsets and validation metadata in RAM. Decode RGB on demand."""

    def __init__(self, path, split, seen):
        self.path = path
        self.offsets = []
        self.tools = Counter()
        hash_ = sha256()
        with path.open("rb") as stream:
            while line := stream.readline():
                row = json.loads(line)
                key, meta = row["id"], row["meta"]
                require(isinstance(key, str) and key and key not in seen["ids"], f"Duplicate or empty ID {key!r}")
                require(meta["source"] in ALLOWED_SOURCES, f"{key}: unexpected data source")
                require(meta.get("split", split) == split, f"{key}: split mismatch")
                episode = meta["episode"]
                require(isinstance(episode, str) and episode, f"{key}: missing episode")
                require(seen["episodes"].setdefault(episode, split) == split, f"{episode}: split leakage")
                require(row["images"], f"{key}: missing RGB")
                for name in row["images"]:
                    file = Path(name)
                    require(name == f"images/{file.name}"
                            and file.suffix.lower() in {".jpg", ".jpeg", ".png"}, f"{key}: invalid image reference")
                    require(seen["images"].setdefault(name, split) == split, f"{name}: split leakage")
                last = row["messages"][-1]
                call, = last["tool_calls"]
                fn = call["function"]
                require(last["role"] == "assistant" and fn["name"] != "python", f"{key}: invalid supervision")
                self.tools[fn["name"]] += 1
                seen["ids"].add(key)
                self.offsets.append(stream.tell() - len(line))
                hash_.update(line)
        require(self.offsets, f"No decisions in {path}")
        self.digest = hash_.hexdigest()

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())


def open_splits(train, val):
    seen = dict(ids=set(), episodes={}, images={})
    return DecisionFile(train, "train", seen), DecisionFile(val, "val", seen)


class EncodedDecisions:
    def __init__(self, processor, rows, images_root):
        self.processor, self.rows, self.images_root = processor, rows, images_root

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return encode(self.processor, row, folder=self.images_root, expected_source=row["meta"]["source"])
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            raise ValueError(f"{self.rows.path}:{index + 1} ({row['id']}): {error}") from error


def batch_loss(model, samples, pad_token):
    """Right-pad independent sequences and compute logits only at supervised positions."""
    if len(samples) == 1:
        return loss(model, samples[0])
    inputs, positions, targets = zip(*samples)
    keys = set().union(*(sample.keys() for sample in inputs))
    token_keys = {"input_ids", "attention_mask", "mm_token_type_ids"}
    image_keys = {"pixel_values", "image_grid_thw"}
    require(keys <= token_keys | image_keys, f"Unexpected processor fields {sorted(keys - token_keys - image_keys)}")
    lengths = [sample["input_ids"].size(1) for sample in inputs]
    padded = {}
    for key in keys & token_keys:
        filler = pad_token if key == "input_ids" else 0
        padded[key] = torch.stack([
            F.pad(sample.get(key, torch.zeros_like(sample["input_ids"]))[0],
                  (0, max(lengths) - size), value=filler)
            for sample, size in zip(inputs, lengths)
        ])
    for key in keys & image_keys:
        padded[key] = torch.cat([sample[key] for sample in inputs if key in sample])
    unique_positions = torch.unique(torch.cat(positions))
    output = model(**{key: value.to(model.device) for key, value in padded.items()},
                   logits_to_keep=unique_positions.to(model.device), use_cache=False, return_dict=True)
    require(output.logits.size(1) == len(unique_positions), "Model failed selective-logit forward")
    losses = [F.cross_entropy(output.logits[i, torch.searchsorted(unique_positions, pos).to(model.device)].float(),
                              target.to(model.device))
              for i, (pos, target) in enumerate(zip(positions, targets))]
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluate(model, samples):
    model.eval()
    values = []
    for index in range(len(samples)):
        value = float(loss(model, samples[index]))
        require(math.isfinite(value), f"Nonfinite validation loss at row {index + 1}")
        values.append(value)
    return dict(mean=sum(values) / len(values), per_row=values)


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temp = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(path)


def save_adapter(model, path):
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    require((path / "adapter_model.safetensors").is_file(), f"No adapter at {path}")


def checkpoint(model, optimizer, out, updates, initial_loss, initial_digest):
    parent = out / "checkpoints"
    parent.mkdir(exist_ok=True)
    path = parent / f"step-{updates:06d}"
    temp = Path(tempfile.mkdtemp(prefix=".part-", dir=parent))
    try:
        save_adapter(model, temp / "adapter")
        torch.save(dict(optimizer=optimizer.state_dict(), updates=updates, initial_val=initial_loss,
                        adapter_before=initial_digest, cpu_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), temp / "state.pt")
        temp.rename(path)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f"CHECKPOINT {path}", flush=True)


def fingerprint_model(directory):
    names = ("config.json", "model.safetensors.index.json", "tokenizer_config.json", "chat_template.jinja")
    return {name: sha256((directory / name).read_bytes()).hexdigest()
            for name in names if (directory / name).exists()}


def local_rows(group, step, rank, world_size):
    # Rotate the extra examples when the global batch does not divide evenly.
    return group[(rank - step) % world_size::world_size]


def sync_update(params, step_loss, step_tokens):
    # Local losses already use the global denominator. Sum once per update,
    # including zero contributions from idle ranks in a short final batch.
    gradients = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.reshape(-1) for g in gradients])
    dist.all_reduce(flat)
    for p, chunk in zip(params, flat.split([p.numel() for p in params])):
        p.grad = chunk.view_as(p)
    stats = torch.tensor([float(step_loss), step_tokens], dtype=torch.float64, device=flat.device)
    dist.all_reduce(stats)
    return stats[0].item(), int(stats[1].item())


def check_resume_config(saved, requested):
    # Older checkpoints store the original execution settings in this same file.
    mutable = {"micro_batch", "gradient_checkpointing", "uncheckpointed_layers", "allocator_limit_gib"}
    changed = sorted(key for key in (saved.keys() | requested.keys()) - mutable
                     if key not in saved or key not in requested or saved[key] != requested[key])
    require(not changed, f"Saved training configuration differs: {', '.join(changed)}")


def restore_history(log, updates):
    # An interrupted write after the checkpoint can leave a partial JSON line.
    with tempfile.TemporaryDirectory(dir=log.parent) as folder:
        pending = Path(folder) / log.name
        with log.open() as source, pending.open("w") as target:
            for step in range(1, updates + 1):
                line = source.readline()
                require(line and json.loads(line)["step"] == step, f"Missing update {step} in {log}")
                target.write(line.rstrip("\n") + "\n")
        pending.replace(log)


def peak_memory(world_size):
    peak = torch.cuda.max_memory_allocated()
    if world_size == 1:
        return [round(peak / 2**30, 2)]
    peaks = torch.empty(world_size, dtype=torch.long, device="cuda")
    dist.all_gather_into_tensor(peaks, peaks.new_tensor([peak]))
    return [round(value / 2**30, 2) for value in peaks.tolist()]


def configure_gradient_checkpointing(model, uncheckpointed_layers):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if uncheckpointed_layers:
        for layer in model.model.language_model.layers[-uncheckpointed_layers:]:
            layer.gradient_checkpointing = False


def fit(args, processor, train, val, provenance):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    require(1 <= world_size <= 4 and world_size == torch.cuda.device_count()
            and int(os.environ.get("RANK", "0")) == rank,
            "Use one torchrun worker per visible GPU on one host (1–4 GPUs)")
    torch.cuda.set_device(rank)
    require(torch.cuda.is_bf16_supported(), "Select BF16-capable GPUs")
    if args.allocator_limit_gib is not None:
        capacity = torch.cuda.get_device_properties(rank).total_memory
        fraction = args.allocator_limit_gib * 2**30 / capacity
        require(fraction <= 1, f"GPU {rank}: allocator limit exceeds device capacity ({capacity / 2**30:.2f} GiB)")
        torch.cuda.memory.set_per_process_memory_fraction(fraction, rank)
    if world_size > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with contextlib.ExitStack() as stack:
            if rank == 0:
                lock = stack.enter_context((args.output / ".train.lock").open("a"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError(f"Training already active in {args.output}") from error
            if world_size > 1:
                dist.barrier()
            train_worker(args, processor, train, val, provenance, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


def train_worker(args, processor, train, val, provenance, rank, world_size):
    import peft
    import transformers

    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.cuda.reset_peak_memory_stats()
    out = args.output.resolve()
    done = out / "metrics.json"
    manifest = out / "training_config.json"
    config = dict(provenance, learning_rate=args.learning_rate, epochs=args.epochs, seed=args.seed,
                  micro_batch=args.micro_batch, update_rows=args.update_rows, rank=args.rank,
                  gradient_checkpointing=not args.no_gradient_checkpointing,
                  uncheckpointed_layers=args.uncheckpointed_layers, allocator_limit_gib=args.allocator_limit_gib,
                  enable_thinking=False)
    if args.resume:
        require(manifest.exists() and not done.exists(), "Resume needs an incomplete training directory")
        check_resume_config(json.loads(manifest.read_text()), config)
        checkpoints = sorted(out.glob("checkpoints/step-*"))
        require(checkpoints, "No checkpoint found")
        resume = checkpoints[-1]
    else:
        require(not manifest.exists() and not (out / "adapter").exists(), "Use a new output directory")
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            write_json(manifest, config)
        resume = None

    base = AutoModelForImageTextToText.from_pretrained(args.model, local_files_only=True, dtype=torch.bfloat16,
                                                      attn_implementation="sdpa").to(torch.device("cuda", rank))
    if not args.no_gradient_checkpointing:
        configure_gradient_checkpointing(base, args.uncheckpointed_layers)
    if resume:
        model = peft.PeftModel.from_pretrained(base, resume / "adapter", is_trainable=True, local_files_only=True)
    else:
        projections = [name for name, mod in base.named_modules()
                       if "language_model.layers." in name and isinstance(mod, torch.nn.Linear)
                       and name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))]
        require(projections, "Expected language self-attention projections")
        lora = peft.LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.,
                               target_modules=projections, bias="none")
        model = peft.get_peft_model(base, lora)
    params = {key: value for key, value in model.named_parameters() if value.requires_grad}
    require(params and all("lora_" in key and "language_model." in key for key in params),
            "Unexpected trainable parameters")
    if world_size > 1:
        with torch.no_grad():
            for param in params.values():
                dist.broadcast(param, src=0)
    optimizer = torch.optim.AdamW(list(params.values()), lr=args.learning_rate, weight_decay=0., fused=True)
    log = out / "updates.jsonl"
    if resume:
        state = torch.load(resume / "state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        updates = state["updates"]
        initial, before = state["initial_val"], state["adapter_before"]
        if rank == 0:
            restore_history(log, updates)
    else:
        updates = 0
        if rank == 0:
            before = adapter_digest(model)
            initial = evaluate(model, val)
            log.touch(exist_ok=False)
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        print(f"INITIAL_VAL {initial['mean']:.6f}  resumed_at={updates}  "
              f"gpus={world_size} trainable={sum(value.numel() for value in params.values())} "
              f"micro_batch={args.micro_batch} update_rows={args.update_rows} "
              f"gradient_checkpointing={config['gradient_checkpointing']} "
              f"uncheckpointed_layers={args.uncheckpointed_layers} "
              f"allocator_limit_gib={args.allocator_limit_gib}", flush=True)
    per_epoch = math.ceil(len(train) / args.update_rows)
    total = per_epoch * args.epochs
    if args.stop_after_updates is not None:
        require(updates < args.stop_after_updates, "Checkpoint has already reached --stop-after-updates")
    started = time.monotonic()
    examples, tokens, first_update = 0, 0, updates
    peaks = peak_memory(world_size)
    model.train()
    with (log.open("a", buffering=1) if rank == 0 else contextlib.nullcontext()) as history:
        for epoch in range(args.epochs):
            order = list(range(len(train)))
            random.Random(args.seed + epoch).shuffle(order)
            for index, start in enumerate(range(0, len(order), args.update_rows)):
                if epoch * per_epoch + index < updates:
                    continue
                group = order[start:start + args.update_rows]
                optimizer.zero_grad(set_to_none=True)
                step_loss, step_tokens = 0, 0
                rows = local_rows(group, updates, rank, world_size)
                for offset in range(0, len(rows), args.micro_batch):
                    parts = [train[i] for i in rows[offset:offset + args.micro_batch]]
                    objective = batch_loss(model, parts, processor.tokenizer.pad_token_id) * (len(parts) / len(group))
                    objective.backward()
                    step_loss += objective.detach()
                    step_tokens += sum(int(sample[0]["input_ids"].numel()) for sample in parts)
                if world_size > 1:
                    step_loss, step_tokens = sync_update(list(params.values()), step_loss, step_tokens)
                mean_loss = float(step_loss)
                require(math.isfinite(mean_loss), f"Nonfinite training loss at step {updates + 1}")
                grad = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True))
                optimizer.step()
                updates += 1
                examples += len(group)
                tokens += step_tokens
                elapsed = time.monotonic() - started
                stop = args.stop_after_updates is not None and updates >= args.stop_after_updates
                report = updates - first_update <= 2 or updates % args.log_every == 0 or updates == total or stop
                info = dict(step=updates, epoch=epoch + 1, examples=len(group), tokens=step_tokens,
                            world_size=world_size, micro_batch=args.micro_batch,
                            gradient_checkpointing=config["gradient_checkpointing"],
                            uncheckpointed_layers=args.uncheckpointed_layers,
                            examples_per_second=round(examples / elapsed, 3),
                            tokens_per_second=round(tokens / elapsed, 1),
                            mean_loss=mean_loss, grad_norm=grad, elapsed=round(elapsed, 2),
                            eta_seconds=round(elapsed * (total - updates) / (updates - first_update), 2))
                if report:
                    peaks = peak_memory(world_size)
                    info["peak_gib_by_rank"] = peaks
                if rank == 0:
                    history.write(json.dumps(info, allow_nan=False) + "\n")
                    if report:
                        print(f"STEP {updates}/{total} {json.dumps(info)}", flush=True)
                if updates % args.checkpoint_every == 0 or updates == total or stop:
                    if rank == 0:
                        checkpoint(model, optimizer, out, updates, initial, before)
                    if world_size > 1:
                        dist.barrier()
                if stop and updates < total:
                    print(f"PAUSED {out}", flush=True)
                    return

    training_seconds = time.monotonic() - started
    if rank != 0:
        return
    after = adapter_digest(model)
    require(after != before, "Adapter weights did not change")
    # Read back the precise bytes being delivered before evaluating the final adapter.
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
    target = out / "adapter"
    pending = None
    try:
        if not target.exists():
            pending = Path(tempfile.mkdtemp(prefix=".final-", dir=out))
            save_adapter(model, pending)
        set_peft_model_state_dict(model, load_peft_weights(str(pending or target), device="cpu"))
        require(adapter_digest(model) == after, "Adapter reload mismatch")
        final = evaluate(model, val)
        if pending is not None:
            pending.rename(target)
    finally:
        if pending is not None and pending.exists():
            shutil.rmtree(pending)
    from transformers.models.qwen3_5.modeling_qwen3_5 import chunk_gated_delta_rule
    metrics = dict(config, world_size=world_size, steps=updates, train_size=len(train), validation_size=len(val),
                   initial_val_loss=initial["per_row"], trained_val_loss=final["per_row"],
                   initial_val_mean=initial["mean"], trained_val_mean=final["mean"],
                   adapter_sha256=after, trainable=sum(value.numel() for value in params.values()),
                   gpu=torch.cuda.get_device_name(0), peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                   torch=str(torch.__version__), transformers=transformers.__version__, peft=peft.__version__,
                   fused_delta_rule=chunk_gated_delta_rule is not None,
                   elapsed_seconds=round(time.monotonic() - started, 2), examples_this_process=examples,
                   tokens_this_process=tokens, peak_gib_by_rank=peaks,
                   examples_per_second=round(examples / training_seconds, 3),
                   tokens_per_second=round(tokens / training_seconds, 1))
    write_json(done, metrics)
    print(f"TRAIN_OK {out}  val={initial['mean']:.6f}->{final['mean']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", type=Path, required=True, help="Local unquantized Qwen3.5-4B directory")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, help="Directory that contains images/")
    parser.add_argument("--expect-count", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train", action="store_true", help="Train. The default is a CPU data check.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--update-rows", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--threads", type=int, default=3)
    checkpointing = parser.add_mutually_exclusive_group()
    checkpointing.add_argument("--no-gradient-checkpointing", action="store_true")
    checkpointing.add_argument("--uncheckpointed-layers", type=int, default=0,
                               help="Keep activations for this many final language layers to reduce recomputation")
    parser.add_argument("--allocator-limit-gib", type=float,
                        help="Cap the PyTorch caching allocator per GPU in GiB, excluding CUDA/NCCL overhead")
    parser.add_argument("--stop-after-updates", type=int, help="Save a checkpoint and stop at this update")
    args = parser.parse_args()
    if (min(args.epochs, args.rank, args.micro_batch, args.update_rows, args.checkpoint_every, args.log_every,
            args.threads) < 1 or not 0 < args.learning_rate < 1 or args.micro_batch > args.update_rows
            or args.resume and not args.train or args.train and args.output is None
            or args.stop_after_updates is not None and args.stop_after_updates < 1):
        parser.error("Invalid configuration. Training requires --output.")
    if args.allocator_limit_gib is not None and (
            not math.isfinite(args.allocator_limit_gib) or args.allocator_limit_gib <= 0):
        parser.error("--allocator-limit-gib must be finite and positive")
    torch.set_num_threads(args.threads)
    args.model = args.model.resolve()
    model_config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    require(model_config.model_type == "qwen3_5" and model_config.text_config.hidden_size == 2560
            and not getattr(model_config, "quantization_config", None),
            "Expected the local unquantized Qwen3.5-4B")
    if not 0 <= args.uncheckpointed_layers <= model_config.text_config.num_hidden_layers:
        parser.error("--uncheckpointed-layers must be between zero and the model's language layer count")
    root = (args.image_root or args.train_jsonl.parent).resolve()
    train, val = open_splits(args.train_jsonl.resolve(), args.val_jsonl.resolve())
    require(args.expect_count is None or len(train) == args.expect_count, f"Unexpected train count {len(train)}")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"DATA {len(train)} train / {len(val)} val  tools={dict(train.tools)}", flush=True)
    provenance = dict(model=args.model.name, model_config_sha256=fingerprint_model(args.model),
                      jsonl_sha256=dict(train=train.digest, val=val.digest))
    train_encoded, val_encoded = EncodedDecisions(processor, train, root), EncodedDecisions(processor, val, root)
    if args.train:
        fit(args, processor, train_encoded, val_encoded, provenance)
    else:
        for split, data in (("train", train_encoded), ("val", val_encoded)):
            longest = max(data[i][0]["input_ids"].size(1) for i in range(len(data)))
            print(f"DATA_OK {split} rows={len(data)} max_tokens={longest}", flush=True)


if __name__ == "__main__":
    main()
