# Installation

Fast-RUA provides modular environments for **3D perception & control (`harness/`)**, **SFT (`sft/`)**, **online RL & serving (`scripts/install.sh`)**, and **standalone simulation benchmarks (`harness/scripts/setup/`)**. You can install everything together or only the components you need.

Following the same pinned-installer design as [PEAR](https://github.com/mit-han-lab/pear), `scripts/install.sh` brings its own `uv`, `micromamba`, and Python, installs every target under a single `WORK_DIR`, and pins every package version, commit, and checksum in `scripts/install/versions.env` and `3rdparty/`.

## System Requirements

- **OS**: Linux (`x86_64` or `aarch64`)
- **GPU**:
  - **Local Serving & Evaluation**: NVIDIA B200 / GB300 / H200 / H100 (or RTX 5090 / PRO 6000 for simulator rendering & SAM3) with CUDA 12.8+ / 13 driver.
  - **SFT (`Qwen3.8-27B`)**: Multi-node or 8× GPU node (80 GB+ VRAM per GPU, DeepSpeed ZeRO-2).
  - **Online GRPO RL (`rl/` + `src/fast_rua/`)**: Multi-node GPU cluster with a shared filesystem (`WORK_DIR`) visible to all trainer and rollout nodes.
  - **Physical Robot Workstation (FR3)**: No large GPU required when running in split client/server mode (Mode B; see [`docs/real_robot.md`](../real_robot.md)).
- **Tools**: `bash >= 4.4`, `git`, `curl`, `tar`, `patch`, `perl`, `gcc`, `g++`
- **Network** (while installing): PyPI, PyTorch index, GitHub, conda-forge, Hugging Face Hub, and FlashInfer wheel index.

---

## 1. Clone the Repository

```bash
git clone https://github.com/roboterax/Fast-RUA.git
cd Fast-RUA
```

---

## 2. 3D Perception & Control Harness (`harness/` + SAM3)

Install the harness policy-side Python dependencies and download the [SAM3 (`facebook/sam3`)](https://huggingface.co/facebook/sam3) checkpoint (`sam3.pt`):

```bash
pip install -r harness/requirements.txt
```

Start and verify the local SAM3 segmentation service on a dedicated GPU:

```bash
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt
bash harness/scripts/sam3_service.sh start 0 18300
curl -s http://127.0.0.1:18300/health
```

> **Tip**: When using the unified one-click evaluation scripts (`examples/eval/eval_*.sh`) in Mode A (setting `MODEL_PATH`), SAM3, vLLM, and `local_gateway.py` are started and cleaned up automatically.

---

## 3. Online RL, Model Serving & Pinned Simulator Runtimes (`scripts/install.sh`)

On a GPU node with a shared `WORK_DIR`:

```bash
export WORK_DIR=/path/to/fast-rua-work   # shared across nodes if running multi-node RL
bash scripts/install.sh libero_run
```

`libero_run` installs everything a LIBERO RL run needs and runs a GPU verification check:
1. Base model download (`scripts/download_model.sh`)
2. LIBERO simulator environment (`libero` + `mesa` + `numactl`)
3. RL training and rollout environment (`verl`: PyTorch, vLLM, patched veRL, LMCache, and `fast_rua`)
4. GPU smoke test verifying the environment and simulator step

### Building on CPU Nodes First

Only the final check requires a GPU; all heavy installations can be built on CPU nodes first:

```bash
export WORK_DIR=/path/to/fast-rua-work
bash scripts/download_model.sh
bash scripts/install.sh libero
bash scripts/install.sh verl         # pass CUDA_ARCH=9.0 for H100/H200 (default: 10.3 for Blackwell/GB300)
bash scripts/install.sh libero_run   # on a GPU node: skips built steps and runs the GPU check
```

### All `scripts/install.sh` Targets

| Target | What it installs |
| :--- | :--- |
| `libero_run` | End-to-end LIBERO RL stack (`download_model`, `libero`, `numactl`, `verl`) + GPU check |
| `verl` | Distributed RL training & rollout environment (PyTorch, vLLM, patched veRL, LMCache) |
| `server` | Standalone local model-serving environment on GPU nodes |
| `libero`, `libero_plus`, `libero_pro` | LIBERO, LIBERO-Plus, or LIBERO-PRO simulator environments |
| `robolab` | NVlabs/RoboLab 0.3.1 (Isaac Sim / IsaacLab) runtime and environment |
| `robodojo` | Ray environment for RoboDojo simulator nodes |
| `rua_harness_host` | Shared GLib / host runtime libraries for minimal cloud container images |
| `evalscope` | General multimodal benchmark evaluation environment and datasets |
| `numactl`, `mesa`, `imagemagick` | System/rendering helper runtimes (automatically invoked by simulator targets) |

### Installer Options

| Variable | Target | Meaning |
| :--- | :--- | :--- |
| `WORK_DIR` | all | Shared work directory holding `envs/`, caches, and tools (**required**) |
| `MODEL_FILE` | `libero_run`, `download_model.sh` | Model recipe to download (default: `rl/models/qwen3_8_27b.sh`) |
| `CUDA_ARCH` | `verl`, `libero_run` | Target GPU compute capability when cross-building (`10.3` for Blackwell/GB300, `9.0` for H100/H200) |
| `MAX_JOBS` | `verl`, `libero_run` | Parallel C++/CUDA build jobs (default: CPU count, capped at 64; ~5 GB RAM per job) |
| `NO_GPU=1` | `verl` | Skip GPU-compiled extensions (sufficient for CPU-only unit tests) |

### Updating an Existing Environment

Re-running a target only rebuilds what changed. After pulling updates to `pyproject.toml`, `scripts/install/`, or `3rdparty/`, run:

```bash
WORK_DIR=/path/to/fast-rua-work bash scripts/install.sh verl
```

*(Avoid running the installer against a `WORK_DIR` currently in use by an active job.)*

---

## 4. Standalone 3D Harness Benchmark Environments (`harness/scripts/setup/`)

For standalone evaluation with `examples/eval/eval_{libero,robocasa,robotwin}.sh` (separate from the multi-node Ray RL runtime), `harness/scripts/setup/` builds isolated virtual environments under `harness/.venvs/bench-*` and assets under `harness/.bench-data/`:

```bash
# LIBERO & LIBERO-PRO (Python 3.11 + RLinf/LIBERO-PRO-assets)
bash harness/scripts/setup/setup_libero.sh

# RoboCasa365 (Python 3.12 + patched third_party/robocasa & robosuite)
bash harness/scripts/setup/setup_robocasa.sh
# Then download kitchen assets if not already present:
# harness/.venvs/bench-robocasa/bin/python -m robocasa.scripts.download_kitchen_assets --type all

# RoboTwin 2.0 (Python 3.11 + rlinf-robotwin-runtime + cuRobo + assets)
bash harness/scripts/setup/setup_robotwin.sh
```

See [`harness/scripts/setup/README.md`](../../harness/scripts/setup/README.md) for mirror/index overrides and version pins.

### Configuring Machine Environment Paths (`harness/config/env.example.sh`)

You can either pass `RUA_HARNESS_*` variables directly on the command line when calling `examples/eval/eval_*.sh`, or persist machine paths once in `harness/config/env.sh` (git-ignored):

```bash
cp harness/config/env.example.sh harness/config/env.sh
# Edit harness/config/env.sh to set:
#   RUA_HARNESS_PYTHON             (policy harness Python with harness/requirements.txt)
#   SAM3_PYTHON                    (Python with torch + sam3)
#   SAM3_CHECKPOINT_PATH           (path to sam3.pt)
#   RUA_HARNESS_LIBERO_PYTHON / RUA_HARNESS_LIBERO_ENV
#   RUA_HARNESS_ROBOLAB_PYTHON / RUA_HARNESS_ROBOLAB_ENV
#   RUA_HARNESS_ROBOTWIN_PYTHON / RUA_HARNESS_ROBOTWIN_ENV
#   RUA_HARNESS_ROBOCASA_PYTHON / RUA_HARNESS_ROBOCASA_ENV
#   ROBODOJO_ROOT / POLICY_ENV / EVAL_ENV
```

> Note: Simulator `env.sh` / `bench-env.sh` files are parsed directly by `rua_harness` without a shell — use one plain `export NAME=value` per line (no bash `${VAR:+...}` expansions).

---

## 5. SFT + 50:50 VQA Co-Training Environment (`sft/`)

The SFT trainer (`sft/train.py`) uses standard Hugging Face + DeepSpeed ZeRO-2 (`torch`, `transformers`, `deepspeed`, `accelerate`, `qwen-vl-utils`, `flash-attn`, `pillow`, `numpy`):

```bash
# Dry-run dataset & supervision-boundary check (CPU-only, no GPU required)
MODEL_PATH=/path/to/Qwen3.8-27B \
DATA_DIR=/path/to/Fast-RUA-SFT-Action \
  bash sft/scripts/run_sft_qwen27b.sh --check-data
```

See [`sft/README.md`](../../sft/README.md) for dataset downloads (`Fast-RUA-SFT-Action` & `Fast-RUA-SFT-VQA`) and 4B / 9B / 27B launch commands.

---

## 6. Local Serving & `<1 s` DFlash2 Speculative Decoding (`serving/`)

`serving/serve_vllm.sh` and `serving/serve_dflash.py` support three serving modes via `SPEC_METHOD`:

- **`SPEC_METHOD=dflash` *(default)***: `<1 s` speculative decoding using a vLLM build with DFlash2 support and the official [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) draft checkpoint downloaded locally (`huggingface-cli download z-lab/Qwen3.8-27B-DFlash2 --local-dir ./checkpoints/Qwen3.8-27B-DFlash2`, passed via `DRAFT_MODEL=./checkpoints/Qwen3.8-27B-DFlash2`). It is not auto-downloaded when `HF_HUB_OFFLINE=1` (default).
- **`SPEC_METHOD=none`**: Standard vLLM with `qwen3_xml` tool-call parsing and non-thinking mode (`enable_thinking=false`) — no draft model required; works out of the box with the `verl` or `server` environment built by `scripts/install.sh`.
- **`SPEC_METHOD=mtp`**: Native vLLM Multi-Token Prediction (only for checkpoints retaining MTP head weights; released `Fast-RUA-27B-SFT/RL` checkpoints omit MTP weights and should use `dflash` or `none`).

See [`serving/README.md`](../../serving/README.md) and [`examples/eval/README.md`](../../examples/eval/README.md) for serving and evaluation examples.

## Next Steps

- [Quick Start](quickstart.md)
- [Benchmark Evaluation Guide](../../examples/eval/README.md)
- [Real-Robot Deployment (Franka FR3)](../real_robot.md)
