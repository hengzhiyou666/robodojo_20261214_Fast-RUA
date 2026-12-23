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

要运行单臂 RoboLab-120 评测，请看 [RoboLab 独立安装、单种子评测与进度查看](4_RoboLab/README.md)。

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

## 可选的上下文管理与通用抓取

给单场或批量命令加 `--managed-context` 可启用单局状态、图片与 Token 预算、完整轮次归档、结构化物体操作、抓取几何检查、夹持状态保护和决策循环检测。传入支承对象时，抓取前会复测目标中心和顶部高度。只接收本局官方详细说明和经过过滤的观测，默认基线不变。抓取工具优先使用 35° 腕部斜拍，独立检查桌面净空和夹持深度。启用目标与背景点云评分需另装 DA3 和 GraspGenX。详见[使用说明、几何假设与评测边界](0_Fast-RUA/docs/managed_context.md)。

### 切换决策模型

单局和批量入口都支持 `--model`。默认使用 `fast-rua-4b`，也可以选择 `qwen3.5-4b`。前者读取 `1_models/Fast-RUA-4B-SFT`，后者读取 `1_models/Qwen3.5-4B`。原版可从 [Qwen 官方仓库](https://modelscope.cn/models/Qwen/Qwen3.5-4B) 获取，保留分片索引、所有权重分片、分词器、聊天模板和图像处理配置。权重目录不进入 Git。

两种模型均通过本地 Transformers 服务按 BF16 加载，关闭思考模式。在 `--managed-context` 下，两者使用同一份系统提示和工具清单生成逻辑，按各自分词器构造工具名约束，采用贪婪解码。先用以下命令检查文件与端口，不启动仿真。

```bash
python3 scripts/run_pickup.py --managed-context --headless --model fast-rua-4b --check
python3 scripts/run_pickup.py --managed-context --headless --model qwen3.5-4b --check
```

要检查正在运行的托管模型服务，可用 `scripts/check_decision_model.py` 传入 `--model-path`、`--port` 和输出文件 `--output`。它发送两张合成图像，记录识色搜索与遮挡恢复的工具选择，不执行机器人动作。

### 单局决策对照

单局入口的 `--managed-context` 支持独立切换决策模型与提示方式。三层各有明确职责。

1. 决策模型读取本轮任务、RGB 观测、状态和工具定义，返回工具及参数。
2. ContextManager 和 ManagedActions 保存物体身份、持物偏移及任务进度，计算当前可用工具和参数范围。`--decision-profile guided` 是默认设置，提供示例、工具排序和下一步建议。`lean` 精简提示并使用工具声明顺序，保留现场事实、工具校验和错误反馈。
3. 执行层负责测量、抓取与放置、可达性与碰撞检查、夹持保护和收尾。两种提示方式共用同一套执行逻辑。

本地 BF16 模型与精简提示可以组合。非流式托管推理结束后，若 CUDA 空闲缓存达到 512 MiB，服务会尝试把空闲块归还给其他进程。GraspGenX 仍要求启动前至少有 3072 MiB 空闲显存。

```bash
python3 scripts/run_pickup.py --headless --managed-context --model qwen3.5-4b --decision-profile lean
```

已启动的本机多模态服务可通过 `--decision-model` 接入。只连接回环地址的 `/v1/chat/completions`，服务须支持内嵌 JPEG、工具定义和结构化响应。启动器不会为该服务加载本地 BF16 权重、LoRA 或专属分词约束。先检查颜色与遮挡测试结果中的 `protocol_ok` 和 `both_expected`。支持 `reasoning_effort=none` 的服务可额外传入 `--no-thinking`。

已有本地 Q8 权重且安装了 Ollama 时，可在一个终端启动独立服务，然后在另一个终端执行检查和单局测试。

```bash
OLLAMA_HOST=127.0.0.1:18560 OLLAMA_MODELS="$PWD/1_models/qwen35-ollama" \
  OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

```bash
python3 scripts/check_decision_model.py --decision-model qwen3.5:4b-q8_0 --port 18560 \
  --no-thinking --output output/q8-check.json
python3 scripts/run_pickup.py --managed-context --headless --decision-model qwen3.5:4b-q8_0 \
  --model-port 18560 --no-thinking
```

单独验证强模型时，还可指定 `--decision-model codex-session --decision-exchange <新目录>` 启动单局文件中转。该模式需要另一个决策会话逐轮读取 `NNN.request.json` 及其中引用的图像，并通过 `python3 scripts/decision_relay.py <目录> --reply <轮号> --call '<含 name 和 arguments 的 JSON>'` 回复。仅向决策端提供当轮请求，避免泄露评测记录。中转本身不启动或调用云端模型。此类测试耗时包含中转等待。

每组日志单独保存到同一对照目录的 `A.log`、`B.log` 等文件。用 `python3 scripts/decision_report.py <对照目录> --groups A B C D --require-all` 核验任务、种子、布局、指令、适配器及原生得分，导出三路同步视频与报告。附加短指令或人工中转仅用于本地诊断。离线测试可用 `sft_qwen35_4b/curriculum/decision_ablation.py` 生成成对、去掉目标答案的验证请求。匹配率衡量与参考调用的一致性，任务成功由仿真评测器判定。

### 七项任务的单次对照

以下命令每种模型各跑七局，固定种子 0、布局 10。每个任务只运行一次，不能从单个布局估计稳定成功率。冻结两套配置后分别记录结果，遵守 [RoboDojo 评测规则](https://robodojo-benchmark.com/leaderboard/agent-rule#no-task-specific-iteration)，评测反馈不用于选择参赛模型或修改策略。

```bash
for model in qwen3.5-4b fast-rua-4b; do
    python3 scripts/benchmark_4b.py --managed-context --model "$model" --seed 0 --layouts 10 \
        --tasks general_pickup stack_blocks_by_language stack_blocks stack_bowls swap_blocks cover_blocks hang_mugs
done
```

## 默认批量评测 6 个任务

在空闲的单卡上运行。评测采用与单场相同的 4B 权重、SAM3、推理设置和任务判定，每场单独启动无窗口仿真、模型和 SAM3。下一场启动前，脚本会检查上一场的 GPU 进程是否已退出，并打印当前可用显存。批量脚本会让模型进程更积极地回收显存缓存，给切换场景预留空间。

```bash
python3 scripts/benchmark_4b.py --check
python3 scripts/benchmark_4b.py
```

默认使用种子 0 和布局 10–19，依次测试 `general_pickup`、`stack_blocks_by_language`、`stack_blocks`、`stack_bowls`、`swap_blocks`、`cover_blocks`。要单独测试某个任务或补跑中断后尚未开始的场景，可以指定任务名和布局编号。

```bash
python3 scripts/benchmark_4b.py --tasks general_pickup --layouts 15 16 17 18 19
```

**场景差异**　只读官方场景，按布局内容去重，保留每种摆法的第一个编号。种子 0、布局 10–19 范围内，`cover_blocks` 只有 6 种不同的摆法，使用 10、12、13、14、15、18。其余 5 个任务各 10 场，总计 56 场。按场次统计成功率时，所有成功次数除以 56。按任务等权统计时，取 6 个任务各自成功率的算术平均值。

**内存与显存**　批量脚本在每场前检查系统可用内存，低于 18 GiB 时等待。每场只缓存最近 8 张图像的 SAM3 特征，空闲显存缓存超过 64 MiB 时让 SAM3 释放缓存。需要旧图像时可按原图重新编码。该设置不改变发给 4B 的图像窗口、评测步数或模型精度。批量脚本不启用 CUDA 统一内存。

在支持用户级 systemd 和 cgroup v2 的 32 GB 主机上，可用下列命令为整组评测进程限制系统内存和交换空间。限制只在这次运行中生效。单场推理的上下文增长仍可能耗尽 GPU 显存。

```bash
systemd-run --user --scope -p MemoryHigh=18G -p MemoryMax=21G -p MemorySwapMax=1G \
  python3 scripts/benchmark_4b.py
```

每场的 `0_Fast-RUA/runs/sweep4b_*/plan.json` 记录布局和原始文件 SHA-256。每个任务完成后会比对 RuaHarness 与 RoboDojo 的逐场成功标记，再输出成功数与成功率。只按成功标记计算，部分得分不算成功。官方论文 [§4.3](https://arxiv.org/html/2612.06021v1#S4.SS3) 中的 4B 成绩来自 RoboLab-120，无法用作这 6 个 RoboDojo 任务的同条件基准。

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
