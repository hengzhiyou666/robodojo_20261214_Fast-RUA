# Fast-RUA 4B 在 RoboDojo 中抓取遥控器

在 Isaac Sim 里启动双臂 ARX X5，使用 Fast-RUA-4B-SFT 和 SAM3，把桌上的智能遥控器抬高 10 厘米。默认任务是 `general_pickup`，种子为 `0`，布局为 `10`。模型推理在本机完成，无需 OpenAI API 密钥。

```mermaid
flowchart TD
    A[任务指令与三路相机画面] --> B[Fast-RUA 4B 生成 Python 代码]
    B --> C[RuaHarness 在受限进程中执行]
    C --> D[SAM3 分割与三维测量]
    C --> E[运动规划与夹爪控制]
    D --> F[返回测量结果和画面]
    E --> G{RoboDojo 判定任务结束}
    G -->|否| F
    F --> B
    G -->|是| H[保存抓取结果、生成的代码和视频]
```

## 运行条件

本项目的复现目标是 **Linux 单卡仿真**。参考机使用 Ubuntu 22.04 x86_64、NVIDIA 驱动 580.196.11，系统报告约 32 GiB 显存。模型、分割和渲染同时使用一张 GPU，建议预留 32 GiB 显存和 150 GiB 可用磁盘空间。需要支持 RTX 渲染和 CUDA 12.8 的驱动，先用 `nvidia-smi` 检查。首次安装及首次启动 Isaac Sim 可能联网下载扩展。

| 部分 | 固定环境 | 安装后的路径 |
| --- | --- | --- |
| Fast-RUA 模型 | Python 3.10、Transformers 5.9.0、PyTorch 2.10.0+cu126 | `0_Fast-RUA/harness/.venvs/model-server` |
| SAM3 | Python 3.10、PyTorch 2.10.0+cu126、NumPy 1.26.4 | `0_Fast-RUA/harness/.venvs/sam3` |
| 策略进程 | Python 3.11 | `0_Fast-RUA/harness/.venvs/robodojo-policy` |
| 仿真 | Python 3.11、Isaac Sim 5.1、PyTorch 2.7.0+cu128 | `runtime/.venv-isaac` |

模型与仿真依赖隔离。安装脚本使用 `uv`，已有 Python 3.11 可通过 `PYTHON311` 指定解释器的绝对路径。缺少时由 uv 下载。仓库根目录的启动脚本按当前目录解析路径，不依赖开发者电脑的其他项目。

## 从干净目录复现

### 1. 克隆源码和三个固定版本的子模块

```bash
sudo apt-get update
sudo apt-get install -y git python3 python3-venv python3-dev build-essential cmake ffmpeg libgl1 libglib2.0-0 libvulkan1
git clone --recurse-submodules https://github.com/hengzhiyou666/robodojo_20261214_Fast-RUA.git
cd robodojo_20261214_Fast-RUA
git submodule status
```

后续命令都在仓库根目录执行。若子模块下载中断，进入仓库后运行 `git -c http.version=HTTP/1.1 submodule update --init --recursive --jobs 1`。不要加 `--remote`，以保留锁定的提交。直接下载 GitHub ZIP 会缺少子模块。

### 2. 准备下载工具、访问权限和数据

先访问 [facebook/sam3](https://huggingface.co/facebook/sam3) 阅读条款并申请访问。使用已获批准的账号登录。凭据仅用于下载，不要把令牌保存到仓库中。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install 'uv==0.12.19' 'huggingface_hub==1.5.0'
export PATH="$PWD/.venv/bin:$PATH"
hf auth login
.venv/bin/python scripts/fetch_assets.py --download
```

下载脚本使用固定的 Hugging Face 提交，先核对 SHA-256 再放入目标目录。可用 `--only sam3`、`--only fast-rua` 或 `--only robodojo` 分开执行。下载中断后可以重试。已有文件若内容不同，脚本将报告路径并保留文件。

| 数据 | 本地位置 | 校验项目数 |
| --- | --- | ---: |
| [Fast-RUA-4B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-4B-SFT) | `1_models/Fast-RUA-4B-SFT/` | 7 |
| [SAM3](https://huggingface.co/facebook/sam3) | `0_Fast-RUA/harness/checkpoints/sam3.pt` | 1 |
| [RoboDojo 资产](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) | `3_benchmark/RoboDojo/Assets/` | 15,018 |

合计约 51.35 GiB。已备齐数据的机器可直接运行 `python3 scripts/fetch_assets.py --check`。若提示机械臂路径过期，执行 `python3 scripts/fetch_assets.py --configure-robots`，脚本会在原处备份并重建两份 cuRobo 配置。移动目录后请重建虚拟环境。

可选的国内下载方式为 `.venv/bin/python -m pip install modelscope`，然后在下载命令末尾加 `--source modelscope`。两个公开数据源走 ModelScope 分支，仍按同一清单核对，SAM3 继续通过获批的 Hugging Face 账号下载。

### 3. 安装并核对运行环境

请先阅读 [NVIDIA Isaac Sim 许可](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) 和各上游项目的使用条件。仅在你同意相关许可时继续。需要接受 Isaac Sim 许可的用户可在本次终端执行 `export OMNI_KIT_ACCEPT_EULA=YES`。脚本不会代为同意。

```bash
export PATH="$PWD/.venv/bin:$PATH"
bash scripts/setup_sim.sh
bash scripts/setup_services.sh
python3 scripts/run_pickup.py --check
```

已安装的机器可用 `bash scripts/setup_sim.sh --check` 和 `bash scripts/setup_services.sh --check` 核对环境。依赖清单见 [requirements](requirements/)。仿真安装时会报告一个已知的 Starlette 版本约束冲突。Isaac Lab 的流式服务声明 0.49.1，Isaac Sim 里的 FastAPI 需要更低版本。本地评测使用 0.45.3，不调用该流式服务。脚本仍会阻止其他依赖检查错误。

### 4. 运行一次抓取

在图形桌面的终端运行以下命令。默认任务为 `general_pickup`，参数为 `--seed 0 --layout 10 --gpu 0`。

```bash
python3 scripts/run_pickup.py
```

启动器创建指向本项目 RuaHarness 的相对链接，加载本地权重，等模型和 SAM3 就绪后打开 Isaac Sim 窗口。场景加载完成后，视角会对准桌面和双臂。模型生成代码时，窗口可以刷新，机械臂保持当前姿势。任务结束后窗口自动关闭。

在没有桌面显示的服务器上，或只想看终端时，使用无窗口模式。

```bash
python3 scripts/run_pickup.py --headless
```

两种模式都保存相机录像，终端用横线分隔每一轮。发出模型请求时先打印生成提示，收到整轮回复后显示 Qwen 的文字和 Python 代码。执行时逐项显示实际调用的 `robot.*` 工具、SAM3 分割结果、用时和仿真步数。工具调用取决于执行中走到的代码分支。超长内容在终端中截断，完整代码保存在 `cells/`。

模型在执行过程中生成 Python 代码，请使用普通用户运行。结束或按 Ctrl+C 后，启动器会清理自己启动的服务。

- 仅检查模型服务用 `python3 scripts/run_pickup.py --services-only`，检查完成后自动退出。
- 本地端口默认为 18080 和 18300。端口忙时可以传入 `--model-port 18081 --sam3-port 18301`。
- 返回码 0 表示抓取成功，2 表示任务未成功或参数无效。启动失败时查看终端给出的日志路径。

## 查看结果

在 `0_Fast-RUA/runs/<运行名>/results/<任务记录>/` 中查看结果文件。仿真视频位于 `3_benchmark/RoboDojo/eval_result/`，运行名相同。两项推理服务的日志在运行目录中，评测日志位于 `0_Fast-RUA/harness/logs/`。

| 文件 | 核对内容 |
| --- | --- |
| `result.json` | 任务、种子、布局、成功标记、仿真步数和错误 |
| `cells/*.py` | 每一轮由模型生成的代码 |
| `events.jsonl`、`cells.jsonl` | 工具调用、返回结果及耗时 |
| `pictures/`、`frames/` | 模型观察到的画面及动作后的相机图像 |

**参考实测**　2026-12-14 在上述机器上，用本仓库启动入口及已安装的环境、已校验的资产跑通默认任务。结果为 `success=true`、36 个仿真步、4 轮推理、`errors=[]`。此记录覆盖本机端到端运行，未覆盖另一台空白机器的全部在线下载。种子和布局固定场景，模型生成的代码和仿真轨迹可能随运行变化。

## 源码和许可

- [0_Fast-RUA](0_Fast-RUA/) 是 [Fast-RUA 源码快照](https://github.com/roboterax/Fast-RUA/tree/e69330b628375ea5730c02f2395afef6130f0f5c)，保留 [LICENSE](0_Fast-RUA/LICENSE)、[NOTICE](0_Fast-RUA/NOTICE) 和 [组件声明](0_Fast-RUA/harness/THIRD_PARTY_VERSIONS.md)。
- [3_benchmark/RoboDojo](3_benchmark/RoboDojo/) 基于 [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13)，保留 [MIT 许可](3_benchmark/RoboDojo/LICENSE) 和本地 [指定布局的改动](3_benchmark/RoboDojo/env/seed_manager/seed_manager.py)。XPolicyLab、IsaacLab 和 cuRobo 的版本由 Git 子模块锁定。
- SAM3 [源码版本](https://github.com/facebookresearch/sam3/tree/e5c4f025d249bee7882e25251e6c331f3830d101) 由安装脚本获取。权重、仿真资产与第三方代码各自遵守上游许可。仓库未打包模型、资产、虚拟环境、日志或凭据。
