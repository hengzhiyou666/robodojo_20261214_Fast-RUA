"""Offline 6+2 tool-calling smoke test. No robot execution. Only --train writes an adapter."""
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch
from PIL import Image
import transformers
from transformers import AutoProcessor, AutoModelForImageTextToText

ROOT = Path(__file__).resolve().parent


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def encode(p, row, folder=ROOT, *, expected_source="synthetic_smoke"):
    messages = row["messages"]
    answer = messages[-1]
    require(answer["role"] == "assistant" and not answer.get("content"), row["id"])
    call, = answer["tool_calls"]
    fn = call["function"]
    specs = {x["function"]["name"]:x["function"]["parameters"] for x in row["tools"]}
    schema = specs[fn["name"]]
    args = fn["arguments"]
    require(set(schema["required"]) <= args.keys() <= schema["properties"].keys(), "invalid tool arguments")
    require(fn["name"] != "python" and row["meta"]["source"] == expected_source, "unexpected example")
    for k,v in args.items():
        field = schema["properties"][k]
        require("enum" not in field or v in field["enum"], "bad enum")
        if k.endswith("_id"):
            require(type(v) is int and v in row["meta"]["observed_ids"], "unknown object")
    if fn["name"] in ("place_object","verify_grasp"):
        require(row["meta"]["carry_arm"] == args["arm"], "wrong arm")
    opts = dict(tools=row["tools"], tokenize=False, enable_thinking=False)
    prefix = p.apply_chat_template(messages[:-1], add_generation_prompt=True, **opts)
    full = p.apply_chat_template(messages, add_generation_prompt=False, **opts)
    require(full.startswith(prefix) and prefix.endswith("</think>\n\n"), "unexpected training prefix")
    target = full[len(prefix):].rstrip()
    require(target.startswith("<tool_call>\n<function="+fn["name"]+">") and
            target.endswith("</function>\n</tool_call><|im_end|>"), "bad tool call boundary")
    files = [part["image"] for m in messages if isinstance(m["content"],list)
             for part in m["content"] if part["type"]=="image"]
    require(files == row["images"], "image mismatch")
    images = []
    for name in files:
        require((folder/name).resolve().parent == folder/"images", "bad relative image path")
        with Image.open(folder/name) as im:
            images.append(im.convert("RGB"))
    x = dict(p(text=[full], images=images or None, return_tensors="pt", padding=False))
    tokens = x["input_ids"][0]
    expected = p.tokenizer.encode(target, add_special_tokens=False)
    tail = p.tokenizer.encode(full[len(prefix)+len(target):], add_special_tokens=False)
    start = len(tokens) - len(expected) - len(tail)
    require(start > 0 and tokens[start:].tolist()==expected+tail, "token boundary mismatch")
    require(len(tokens) <= 8192 and bool(images)==("pixel_values" in x), "bad sequence or missing RGB")
    # Only the last tool call and its end token are targets. Skip all prompt logits.
    positions = torch.arange(start-1,start-1+len(expected),dtype=torch.long)
    print(f'{row["id"]}: {fn["name"]} rgb={len(images)} input={len(tokens)} supervised={len(expected)}')
    return x, positions, torch.tensor(expected)


def read_samples(p):
    data = []
    seen = set()
    for split, count in (("train",6),("val",2)):
        rows = [json.loads(line) for line in (ROOT/f"{split}.jsonl").read_text().splitlines()]
        require(len(rows)==count, "Expected the fixed 6+2 smoke pack")
        for row in rows:
            require(row["id"] not in seen, "repeated example")
            seen.add(row["id"])
        data.append([encode(p,row) for row in rows])
    return data


def loss(model, sample):
    inputs, positions, targets = sample
    out = model(**{k:v.to(model.device) for k,v in inputs.items()},
                logits_to_keep=positions.to(model.device), use_cache=False, return_dict=True)
    logits = out.logits[0].float()
    require(len(logits)==len(targets), "logits_to_keep not respected")
    return torch.nn.functional.cross_entropy(logits, targets.to(model.device))


@torch.no_grad()
def evaluate(model, samples):
    model.eval()
    scores = [float(loss(model,x)) for x in samples]
    require(all(map(math.isfinite,scores)), "nonfinite validation loss")
    return scores


def adapter_digest(model):
    from peft import get_peft_model_state_dict
    h = hashlib.sha256()
    weights = get_peft_model_state_dict(model,save_embedding_layers=False)
    require(weights and all("lora_" in k for k in weights), "unexpected adapter contents")
    for k in sorted(weights):
        h.update(k.encode())
        h.update(weights[k].detach().float().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(base, train, val, folder):
    from peft import LoraConfig, get_peft_model
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    targets = [k for k,m in base.named_modules() if "language_model.layers." in k and
               k.endswith((".self_attn.q_proj", ".self_attn.v_proj")) and isinstance(m, torch.nn.Linear)]
    require(len(targets)>0, "no language attention layers found")
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=targets, bias="none")
    model = get_peft_model(base,config)
    params = [p for p in model.parameters() if p.requires_grad]
    require(params and all("lora_" in k and "language_model." in k
                           for k,p in model.named_parameters() if p.requires_grad),"unexpected trainable tensors")
    model.print_trainable_parameters()
    before = adapter_digest(model)
    results = {"initial_val_loss":evaluate(model,val), "training":[],"trainable":sum(v.numel() for v in params)}
    print("initial_val_loss",results["initial_val_loss"])
    model.train()
    optimizer = torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    for i in range(0,len(train),2):
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        for sample in train[i:i+2]:
            objective = loss(model,sample)/2
            require(torch.isfinite(objective).item(),"nonfinite training loss")
            objective.backward()
            total += float(objective.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True))
        require(norm>0,"no gradient")
        optimizer.step()
        item = dict(step=i//2+1, mean_loss=total, grad_norm=norm)
        print("STEP",item,flush=True)
        results["training"].append(item)
    results["trained_val_loss"] = evaluate(model,val)
    results["adapter_sha256"] = adapter_digest(model)
    require(results["adapter_sha256"] != before,"adapter did not change")
    model.save_pretrained(folder/"adapter",safe_serialization=True,save_embedding_layers=False)
    require((folder/"adapter/adapter_model.safetensors").is_file(), "missing LoRA weights")
    return results


def reload_and_check(base, folder, results, val):
    from peft import PeftModel
    restored = PeftModel.from_pretrained(base,folder/"adapter",is_trainable=False,local_files_only=True)
    require(results["adapter_sha256"] == adapter_digest(restored),"saved adapter differs")
    check = results["reloaded_val_loss"] = evaluate(restored,val)
    require(all(math.isclose(a,b,rel_tol=1e-4,abs_tol=1e-4)
                for a,b in zip(check,results["trained_val_loss"])), "reload validation loss mismatch")
    print("reloaded_val_loss",check)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",required=True,type=Path)
    ap.add_argument("--train",action="store_true")
    args = ap.parse_args()
    path = args.model.resolve()
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(path,local_files_only=True)
    train,val = read_samples(processor)
    print("DATA_OK 6 train / 2 val")
    if not args.train:
        return
    import peft
    require(torch.cuda.device_count()==1, "Select exactly one free GPU with CUDA_VISIBLE_DEVICES")
    require(torch.cuda.is_bf16_supported(), "This test needs BF16")
    device = torch.cuda.get_device_name(0)
    print("GPU",device,"free GiB",round(torch.cuda.mem_get_info()[0]/2**30,1))
    folder = Path(tempfile.mkdtemp(prefix="run-",dir=ROOT))
    print("OUTPUT",folder)
    def new_base():
        model = AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
                                                            attn_implementation="sdpa")
        require(model.config.model_type=="qwen3_5" and model.config.text_config.hidden_size==2560,
                "Expected original Qwen3.5-4B")
        return model.to("cuda:0")
    metrics = fit(new_base(),train,val,folder)
    gc.collect()
    torch.cuda.empty_cache()
    reload_and_check(new_base(),folder,metrics,val)
    metrics.update(model=path.name,gpu=device,torch=str(torch.__version__),transformers=transformers.__version__,
                   peft=peft.__version__,peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,2))
    (folder/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
    print("SFT_SMOKE_OK",folder,"peak_GiB",metrics["peak_GiB"])


if __name__=="__main__":
    main()
