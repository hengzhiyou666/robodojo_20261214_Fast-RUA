"""Paired greedy decisions on local validation examples. No motion."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
H = ROOT / '0_Fast-RUA/harness'
sys.path[:0] = [str(H / 'services'), str(H / 'src')]
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, LogitsProcessorList
from peft import PeftModel
from function_generation import ToolHeader
from rua_harness.xpl.object_tools import _validate
from rua_harness.kernel.host import CallFailed
from rua_harness.runtime.tool_feedback import correction


def score(text, row):
    reference = row['messages'][-1]['tool_calls'][0]['function']
    report = dict(raw=text, valid=False, tool_match=False, exact=False)
    match = re.fullmatch(r"<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>", text.strip(), re.S)
    if not match:
        return report
    name, body = match.groups()
    pattern = re.compile(r"<parameter=(\w+)>\s*([^<>]*?)\s*</parameter>\s*")
    pairs = pattern.findall(body)
    args = dict(pairs)
    if len(pairs) != len(args) or pattern.sub("", body).strip() or correction(name, args, row['tools']):
        return report
    try:
        # finish is validated by the episode schema, not by ObjectTools.
        normalized = args if name == 'finish' else _validate(name, args)
    except CallFailed:
        return report
    same = name == reference['name']
    report.update(valid=True, tool_match=same, exact=same and normalized == reference['arguments'])
    return report


@torch.inference_mode()
def compare(folder, rows, processor, model):
    results = []
    for row in rows:
        prompt = processor.apply_chat_template(row['messages'][:-1], tools=row['tools'], tokenize=False,
                                               enable_thinking=False, add_generation_prompt=True)
        images = []
        for file in row['images']:
            path = (folder / file).resolve()
            if path.parent != folder / 'images':
                raise ValueError('Bad fixture path')
            with Image.open(path) as im:
                images.append(im.convert('RGB'))
        x = processor(text=[prompt], images=images or None, return_tensors='pt').to("cuda:0")
        start = x.input_ids.shape[1]
        tools = {s['function']['name']: s['function']['parameters'] for s in row['tools']}
        constraint = ToolHeader(tools, lambda t: processor.tokenizer.encode(t, add_special_tokens=False),
                                start, no_arguments=[k for k, v in tools.items() if not v['properties']])
        record = dict(id=row['id'])
        for mode in ('base','lora'):
            with (model.disable_adapter() if mode == 'base' else nullcontext()):
                output = model.generate(**x, do_sample=False, max_new_tokens=192,
                                        logits_processor=LogitsProcessorList([constraint]),
                                        eos_token_id=processor.tokenizer.convert_tokens_to_ids('<|im_end|>'),
                                        pad_token_id=processor.tokenizer.pad_token_id)
            text = processor.tokenizer.decode(output[0, start:], skip_special_tokens=True)
            record[mode] = score(text, row)
        print(row['id'], [(k, record[k]['tool_match'], record[k]['exact']) for k in ('base','lora')],flush=True)
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / '1_models/Qwen3.5-4B')
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot50', action='store_true', help='Compare a 50-sample run on its 10 validation rows')
    args = parser.parse_args()
    folder = BASE / ('pilot50' if args.pilot50 else 'current_tools')
    rows = [json.loads(line) for line in (folder/'val.jsonl').read_text().splitlines()]
    if args.pilot50:
        metrics = json.loads((args.adapter.parent / 'metrics.json').read_text())
        hashes = {s: sha256((folder / f'{s}.jsonl').read_bytes()).hexdigest() for s in ('train', 'val')}
        if len(rows) != 10 or metrics.get('dataset') != 'pilot50' or metrics.get('jsonl_sha256') != hashes:
            raise ValueError('The adapter was not trained with the current pilot50 dataset')
    elif len(rows) != 5:
        raise ValueError('Expected the 5 synthetic validation decisions')
    processor = AutoProcessor.from_pretrained(args.model,local_files_only=True)
    base = AutoModelForImageTextToText.from_pretrained(args.model, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
    model = PeftModel.from_pretrained(base,args.adapter,local_files_only=True,is_trainable=False).eval()
    results = compare(folder, rows, processor, model)
    counts = {k: {field: sum(row[k][field] for row in results) for field in ('valid','tool_match','exact')}
              for k in ('base','lora')}
    report = dict(counts=counts, probes=results)
    if args.pilot50:
        report.update(dataset='pilot50', source='reannotated_sim', enable_thinking=False)
    else:
        report['synthetic'] = True
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(counts)


if __name__ == '__main__':
    main()
