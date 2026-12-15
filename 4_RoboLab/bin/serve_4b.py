"""Local Fast-RUA-4B-SFT serving entry point for RoboLab.

Use the model-server interpreter with -IB and pass the usual 'serve' arguments.
ROBOLAB_SERVICE_SEED defaults to 0 per server, ROBOLAB_DELTA_SEGMENT to 8192.
Run --self-test to check the installed Transformers API and the CUDA kernel
without starting the service or loading model weights.
"""

import json
import os
import sys
from functools import wraps
from pathlib import Path

import torch
import transformers
from transformers.cli.serving.chat_completion import ChatCompletionHandler
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def report(event, **fields):
    print("[robolab-4b] " + json.dumps({"event": event, **fields}), flush=True)


def split_delta_rule(original, segment):
    """Bound the PyTorch Gated DeltaNet scratch space while preserving all tokens."""
    @wraps(original)
    def forward(query, key, value, g, beta, chunk_size=64, initial_state=None,
                output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        # Match the native 64-token blocks. Only the final block may need padding.
        options = dict(chunk_size=chunk_size, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                       **kwargs)
        n = query.shape[1]
        if n <= segment or segment % chunk_size or kwargs.get("cu_seqlens") is not None:
            return original(query, key, value, g, beta, initial_state=initial_state,
                            output_final_state=output_final_state, **options)
        state = initial_state
        parts = []
        for start in range(0, n, segment):
            inputs = (x[:, start:start + segment] for x in (query, key, value, g, beta))
            output, state = original(*inputs, initial_state=state, output_final_state=True, **options)
            parts.append(output)
        return torch.cat(parts, dim=1), state if output_final_state else None

    return forward


def install_sampling():
    """Apply Fast-RUA's evaluation sampling settings after HF merges its defaults."""
    original = ChatCompletionHandler._build_generation_config

    @wraps(original)
    def build(self, body, model_generation_config, use_cb=False):
        # The service starts once per episode. Do not reseed every model turn.
        if body.get("seed") is not None:
            body = {**body, "seed": None}
        config = original(self, body, model_generation_config, use_cb=use_cb)
        options = {**self.chat_template_kwargs, **body.get("chat_template_kwargs", {})}
        if options.get("enable_thinking") is not False:
            raise ValueError("RoboLab uses --reasoning off")
        config.do_sample = True
        config.temperature = 1.0
        config.top_p = 0.95
        config.top_k = 0
        if body.get("max_tokens") is None:
            config.max_new_tokens = 8192
        report("generation", do_sample=config.do_sample, temperature=config.temperature,
               top_p=config.top_p, top_k=config.top_k, max_new_tokens=config.max_new_tokens,
               eos_token_id=config.eos_token_id, enable_thinking=False)
        return config

    ChatCompletionHandler._build_generation_config = build


@torch.inference_mode()
def self_test(original, segment, seed):
    from transformers import AutoTokenizer, GenerationConfig
    from transformers.cli.serving.utils import GenerationState

    torch.manual_seed(seed)
    checkpoint = Path(__file__).resolve().parents[2] / "1_models/Fast-RUA-4B-SFT"
    config = GenerationConfig.from_pretrained(checkpoint, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    handler = ChatCompletionHandler(None, GenerationState(), chat_template_kwargs={"enable_thinking": False})
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": "test"}],
                                            tokenize=False, add_generation_prompt=True,
                                            **handler.chat_template_kwargs)
    if not prompt.endswith("<think>\n\n</think>\n\n"):
        raise AssertionError("Unexpected Qwen template for reasoning off")
    built = handler._build_generation_config({"max_tokens": 8192}, config)
    actual = (built.do_sample, built.temperature, built.top_p, built.top_k, built.max_new_tokens)
    if actual != (True, 1.0, 0.95, 0, 8192) or built.eos_token_id != config.eos_token_id:
        raise AssertionError(f"Unexpected generation settings {actual}")

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The GPU self-test requires CUDA with bfloat16")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3.5 * 2**30 / total))
    if segment > 8192:
        raise ValueError("Use a segment of at most 8192 for the bounded self-test")

    def check(n, heads, keep_state):
        torch.cuda.empty_cache()
        # Shape of Qwen3.5's per-head inputs after key and query repetition.
        shape = (1, n, heads, 128)
        tensors = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        tensors += [-torch.rand(shape[:3], device="cuda"),
                    torch.rand(shape[:3], device="cuda", dtype=torch.bfloat16)]
        options = dict(output_final_state=keep_state, use_qk_l2norm_in_kernel=True, cu_seqlens=None)
        # Extra allocation over the live inputs, excluding the saved reference.
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        expected, state = original(*tensors, **options)
        before = torch.cuda.max_memory_allocated() - initial
        initial = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result, new_state = qwen.torch_chunk_gated_delta_rule(*tensors, **options)
        after = torch.cuda.max_memory_allocated() - initial
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        torch.testing.assert_close(new_state, state, atol=0, rtol=0)
        report("equal", tokens=n, heads=heads, keep_state=keep_state,
               original_extra_mib=round(before / 2**20, 1), split_extra_mib=round(after / 2**20, 1))

    check(segment, 4, False)
    check(segment + 1, 32, True)
    check(2 * segment + 17, 8, True)
    check(2 * segment + 17, 8, False)
    check(46046, 8, True)
    report("self-test-passed", device=torch.cuda.get_device_name(0))


def main():
    seed = int(os.environ.get("ROBOLAB_SERVICE_SEED", "0"))
    segment = int(os.environ.get("ROBOLAB_DELTA_SEGMENT", "8192"))
    if segment < 64 or segment % 64:
        raise ValueError("ROBOLAB_DELTA_SEGMENT must be a positive multiple of 64")
    if qwen.chunk_gated_delta_rule is not None:
        raise RuntimeError("This launcher targets Transformers' PyTorch fallback without FLA")
    original = qwen.torch_chunk_gated_delta_rule
    qwen.torch_chunk_gated_delta_rule = split_delta_rule(original, segment)
    install_sampling()
    report("setup", transformers=transformers.__version__, torch=torch.__version__,
           seed=seed, segment=segment)
    if sys.argv[1:] == ["--self-test"]:
        self_test(original, segment, seed)
        return
    if sys.argv[1:2] != ["serve"]:
        raise SystemExit("Pass serve MODEL [OPTIONS] or --self-test")
    if not any(arg.split("=", 1)[0] == "--reasoning" for arg in sys.argv):
        sys.argv.extend(["--reasoning", "off"])
    sys.argv.extend(["--default-seed", str(seed)])
    from transformers.cli.transformers import app
    app()


if __name__ == "__main__":
    main()
