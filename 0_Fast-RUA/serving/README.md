# Fast-RUA Local Serving & Real-Robot Deployment (`serving/`)

Provides local OpenAI-compatible serving for `Qwen3.8-27B` checkpoints with **DFlash2 speculative decoding by default (`SPEC_METHOD=dflash`)**, plus optional **vLLM native MTP (`SPEC_METHOD=mtp`)** or **standard vLLM (`SPEC_METHOD=none`)**.

## Scripts
- `serve_vllm.sh`: Multi-GPU (`TP=2`) vLLM serving in non-thinking tool-calling mode (`qwen3_xml` parser, `enable_thinking=false`). Supports `SPEC_METHOD=dflash` (**default**, requires `DRAFT_MODEL=/path/to/Qwen3.8-27B-DFlash2`), `SPEC_METHOD=mtp` (requires a checkpoint that retains MTP head weights), and `SPEC_METHOD=none` (standard vLLM).
- `serve_dflash.py`: Python launcher with `--spec-method {dflash,mtp,none}` (**default: `dflash`**), prefix caching, chunked prefill, and CUDA graph tuning for sub-second (`<1 s`) real-robot inference.
- `local_gateway.py`: Lightweight local HTTP capture gateway forwarding harness episode requests with deterministic `chat_template_kwargs={"enable_thinking": false}`, `stream=false`, and configurable `temperature` / `top_p`.

## Decoding Settings
- **Default (`SPEC_METHOD=dflash`)**: DFlash2 speculative decoding (`num_speculative_tokens=7`, `DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2`). Download [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) locally first (`huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2`; serving scripts run offline by default and do not auto-download). Compatible with all released `Fast-RUA-27B-SFT`, `Fast-RUA-27B-RL`, and `Fast-RUA-27B-Real` checkpoints.
- **Alternative (`SPEC_METHOD=mtp`)**: vLLM native MTP (`num_speculative_tokens=3`) for checkpoints that retain built-in MTP weights in their safetensors (includes an automatic preflight check).
- **Alternative (`SPEC_METHOD=none`)**: Standard vLLM without speculative decoding.
- **Simulation benchmarks (default in `examples/eval/`)**: `TEMPERATURE=1.0`, `TOP_P=0.95` (matches `src/fast_rua/configs/embodied.yaml`).
- **Real-robot FR3 deployment (default in `examples/eval/eval_franka_real.sh`)**: `TEMPERATURE=0.35`, `TOP_P=0.9` (avoids repetitive loops when recovering from joint limits on long-horizon tasks such as Tower of Hanoi; set `TEMPERATURE=0.0 TOP_P=1.0` for greedy debugging).
- **Context budget**: setting `max_tokens=2048`–`4096` prevents very long multi-turn trajectories (~100 turns) from exceeding the context window.
