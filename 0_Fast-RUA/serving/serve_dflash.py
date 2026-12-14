"""Launch a Fast-RUA vLLM server with DFlash2 (default), MTP, or standard decoding.

Use ``--spec-method dflash`` (default, with ``--draft-model /path/to/Qwen3.8-27B-DFlash2``)
for sub-second (<1 s) DFlash2 speculative decoding, ``--spec-method mtp`` for checkpoints
that retain MTP head weights, or ``--spec-method none`` for standard vLLM.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to Fast-RUA Qwen3.8-27B checkpoint")
    parser.add_argument("--spec-method", choices=("dflash", "mtp", "none"), default="dflash",
                        help="Speculative decoding method: dflash (default), mtp, or none")
    parser.add_argument("--draft-model", type=Path, default=None,
                        help="Path to Qwen3.8-27B-DFlash2 draft model (required for --spec-method dflash)")
    parser.add_argument("--served-model-name", default=None,
                        help="Served model name (default: fast-rua-qwen27b, or fast-rua-qwen27b-{dflash,mtp})")
    parser.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES value (e.g. '0' or '0,1')")
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=None,
                        help="Tensor parallel size (defaults to number of GPUs in --gpu)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Maximum sequence length (default: 65536 standard vLLM, 131072 DFlash2)")
    parser.add_argument("--max-num-seqs", type=int, default=None,
                        help="Max concurrent sequences (default: 48 standard vLLM, 1 DFlash2)")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="Max batched tokens (default: 8192 standard vLLM, 4096 DFlash2)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=None,
                        help="GPU memory utilization (default: 0.85 standard vLLM, 0.65 DFlash2)")
    parser.add_argument("--num-speculative-tokens", type=int, default=None,
                        help="Speculative tokens per step (default: 7 for dflash, 3 for mtp)")
    parser.add_argument("--max-images", type=int, default=None,
                        help="Max images per prompt (default: 100 standard vLLM, 32 DFlash2)")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--enable-thinking", action="store_true", default=False,
                        help="Default chat-template thinking mode (default: False for Fast-RUA tool calls)")
    parser.add_argument("--python", default=sys.executable, help="Python executable with vLLM support")
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/fast_rua_vllm_cache"))
    parser.add_argument("--log-file", type=Path, default=None)
    args = parser.parse_args()

    spec_method = args.spec_method
    use_dflash = spec_method == "dflash"
    use_mtp = spec_method == "mtp"
    if not args.model.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model}")
    if use_dflash:
        if args.draft_model is None:
            raise ValueError(
                "--spec-method dflash requires --draft-model /path/to/Qwen3.8-27B-DFlash2 "
                "(download via: huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2, "
                "or pass --spec-method mtp / --spec-method none)"
            )
        if not args.draft_model.is_dir():
            raise FileNotFoundError(
                f"DFlash2 draft model directory not found: {args.draft_model} "
                f"(download via: huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir {args.draft_model})"
            )
    if use_mtp:
        idx_path = args.model / "model.safetensors.index.json"
        if idx_path.exists():
            wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            if not any("mtp" in k.lower() for k in wm):
                raise ValueError(
                    f"--spec-method mtp requested, but {args.model} has no MTP weights in model.safetensors.index.json. "
                    "Use --spec-method dflash (default) or --spec-method none."
                )

    gpu_str = str(args.gpu)
    gpu_count = len([g for g in gpu_str.split(",") if g.strip()])
    tp_size = args.tensor_parallel_size or max(1, gpu_count)
    default_name = f"fast-rua-qwen27b-{spec_method}" if spec_method in ("dflash", "mtp") else "fast-rua-qwen27b"
    served_name = args.served_model_name or default_name
    max_model_len = args.max_model_len or (131072 if use_dflash else 65536)
    max_num_seqs = args.max_num_seqs or (1 if use_dflash else 48)
    max_num_batched_tokens = args.max_num_batched_tokens or (4096 if use_dflash else 8192)
    gpu_mem_util = args.gpu_memory_utilization if args.gpu_memory_utilization is not None else (0.65 if use_dflash else 0.85)
    max_images = args.max_images or (32 if use_dflash else 100)
    num_spec_tokens = args.num_speculative_tokens if args.num_speculative_tokens is not None else (7 if use_dflash else 3)

    command = [
        args.python, "-m", "vllm.entrypoints.cli.main", "serve", str(args.model),
        "--host", args.host,
        "--port", str(args.port),
        "--served-model-name", served_name,
        "--tensor-parallel-size", str(tp_size),
        "--dtype", "bfloat16",
        "--max-model-len", str(max_model_len),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--max-num-seqs", str(max_num_seqs),
        "--gpu-memory-utilization", str(gpu_mem_util),
        "--skip-mm-profiling",
        "--limit-mm-per-prompt", json.dumps({"image": max_images} if not use_dflash else {"image": max_images, "video": 0}),
        "--generation-config", "vllm",
        "--override-generation-config", json.dumps({"temperature": args.temperature, "max_new_tokens": args.max_new_tokens}),
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_xml",
        "--reasoning-parser", "qwen3",
        "--default-chat-template-kwargs", json.dumps({"enable_thinking": args.enable_thinking}),
    ]

    if use_dflash:
        compilation = {
            "cudagraph_mode": "FULL_AND_PIECEWISE",
            "cudagraph_capture_sizes": [1, 4, 8, 256, 512, 768, 1024, 1536, 2048, 3072, 4096],
        }
        speculative = {
            "method": "dflash",
            "num_speculative_tokens": num_spec_tokens,
            "draft_sample_method": "probabilistic",
            "model": str(args.draft_model),
        }
        command += [
            "--mamba-cache-mode", "align",
            "--block-size", "128",
            "--safetensors-load-strategy", "prefetch",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--seed", "42",
            "--compilation-config", json.dumps(compilation),
            "--speculative-config", json.dumps(speculative),
        ]
    elif use_mtp:
        speculative = {
            "method": "mtp",
            "num_speculative_tokens": num_spec_tokens,
        }
        command += [
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            "--speculative-config", json.dumps(speculative),
        ]

    cache = str(args.cache_dir)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=gpu_str,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        MAX_JOBS="2",
        VLLM_CACHE_ROOT=cache,
        TRITON_CACHE_DIR=f"{cache}/triton",
        TORCHINDUCTOR_CACHE_DIR=f"{cache}/inductor",
    )

    stopped = False

    def _stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    log_handle = args.log_file.open("a", buffering=1) if args.log_file else None
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=log_handle or sys.stdout,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    mode = "DFlash2" if use_dflash else ("MTP" if use_mtp else "standard vLLM")
    ready = False
    try:
        while proc.poll() is None and not stopped:
            if not ready:
                try:
                    with opener.open(f"http://{args.host}:{args.port}/health", timeout=2) as r:
                        r.read()
                    with opener.open(f"http://{args.host}:{args.port}/v1/models", timeout=2) as r:
                        ids = [row["id"] for row in json.load(r)["data"]]
                    if served_name in ids:
                        print(
                            f"Fast-RUA {mode} server ready at http://{args.host}:{args.port} "
                            f"(model={served_name}, gpus={gpu_str}, tp={tp_size})",
                            flush=True,
                        )
                        ready = True
                except (OSError, ValueError):
                    pass
            time.sleep(2)
        if not stopped and proc.returncode:
            raise SystemExit(proc.returncode)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
        if log_handle:
            log_handle.close()


if __name__ == "__main__":
    main()
