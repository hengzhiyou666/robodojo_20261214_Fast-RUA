# Fast-RUA-4B-SFT 在 RoboLab-120 上的本地评测

## 两项独立试跑

2026 年 12 月 15 日，用当前项目的 Fast-RUA-4B-SFT 和 SAM3 逐局运行两个不同任务。两局都使用种子 0、默认布局、左侧外部相机和旋转 180° 的腕部相机。每次只开一个仿真实例，结束后退出仿真和两项模型服务。

[120 项任务中文索引](tasks-120.html) 可下载到本机打开。回放 pilot.html、运行记录 logs/test.log、评测数据和仿真环境均保留在运行的电脑上。

|任务|原生判定|控制步|模型轮数|耗时|
|---|---|---|---|---|
|魔方入碗|成功|215 / 600|14|212.7 秒|
|叠三个魔方|超时，完成 1 / 2 个阶段|900 / 900|37|511.8 秒|

第二局可从回放第 21 轮看起。第 21 到 36 轮，抓起第三个魔方再在同一位置松手的代码重复了 8 次，共消耗 523 步。两个魔方已经叠好，第三个始终没有移到那摞魔方上。原生判定以每个运行目录下的 native_result.json 为准。运行耗时包含仿真启动，模型服务预热和退出另计。

## 本机安装范围

- [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab/tree/ad45d4f974725d020f82c2b0d77d78533aeba2b3) 在 robolab_runtime/RoboLab。最初的两项试跑只需部分资源，完整评测需按下文核验场景。完整任务名来自 [Fast-RUA 配置](../0_Fast-RUA/src/fast_rua/envs/rua_harness/configs/robolab_val.json)。
- envs/robolab 是从本机 Isaac Sim 环境复制并配置的独立仿真环境，envs/agent 运行评测程序。沿用上级工程的 Fast-RUA 代码、推理服务和模型权重。uv.lock 仅作上游安装参考。本地 Python、Warp 等版本与锁文件有差异。
- [启动脚本](bin/run-limited.sh) 通过用户级 systemd 限制本次运行的总内存，软限 18 GiB、硬限 21 GiB。运行器检查已存在的结果并跳过已完成任务。回放和清单可直接在本机浏览器打开，无需启动模型。
- [论文 §4.2](https://arxiv.org/html/2612.06021v1#S4.SS2.p3) 的完整评测覆盖 120 个任务，每个任务使用两个种子。仅凭这两个共享场景资源的任务无法估计全套成功率。

## 从源码准备运行环境

先按[主项目说明](../README.md)准备 4B 和 SAM3 本地推理服务及策略环境。仿真环境可以在空的工作目录下用 [Fast-RUA 安装程序](../0_Fast-RUA/scripts/install/sim/robolab/install.sh) 安装。需要 Git LFS。已有本地安装时跳过安装步骤，该程序会重置 NVIDIA 子项目。以下命令在仓库根目录执行。

```bash
mkdir -p 4_RoboLab/{tmp/kit-check,logs,cache,envs}
(cd 0_Fast-RUA && WORK_DIR="$PWD/../4_RoboLab" bash scripts/install.sh robolab)
ln -s "$PWD/0_Fast-RUA/harness/.venvs/robodojo-policy" 4_RoboLab/envs/agent
```

如需复核最初的两项试跑，可另行执行 `bash 4_RoboLab/bin/run-limited.sh two`。试跑沿用模型生成配置，独立保存。运行器使用 Linux 用户级 systemd、单卡和本机的模型服务。两局结束后运行 `python3 4_RoboLab/review/pilot.py` 生成双视角回放。只有已跑完主项目 56 局的机器才需运行 `python3 4_RoboLab/review/inspect_runs.py` 生成重复代码分析。

## 每项一个种子的 120 局评测

使用 [Fast-RUA 官方任务列表](../0_Fast-RUA/src/fast_rua/envs/rua_harness/configs/robolab_val.json) 中的 120 个不同任务，每项仅跑种子 0。两项试跑也会重新评测。成功以 RoboLab 的原生二元判定为准。阶段分只用于诊断。正常超时、达到轮数上限及未达成目标均保留为失败。无效的基础设施尝试单独存档，自动重试时使用同一个种子。

[论文 §4.2](https://arxiv.org/html/2612.06021v1#S4.SS2.p3) 描述的完整评测每项两个种子。[§4.3](https://arxiv.org/html/2612.06021v1#S4.SS3.p3) 中 4B-SFT 在 RoboLab-120 上的零样本成功率为 18.3%。本地单种子实验可以做初步对照，不能直接断言部署提升或退化。

| 项目 | 120 局的设置 |
|---|---|
| 模型服务 | 本地 Fast-RUA-4B-SFT，Transformers 5.9.0，BF16，关闭思考。每局服务随机种子固定为 0 |
| 解码 | 采用[官方仿真示例](../0_Fast-RUA/examples/eval/README.md)的温度 1.0、top_p 0.95，开启采样，禁用额外 top_k 过滤，每次最多生成 8192 个 token |
| 视觉与控制 | 官方左侧外部相机、腕部旋转 180°、RGB-D、SAM3，原生桌面高度，无自定义布局和额外任务技能 |
| 预算 | [官方启动脚本](../0_Fast-RUA/examples/eval/eval_robolab.sh)每局最多 60 轮、1800 秒代理预算，20 张图片上限，触发清理后保留至 14 张。环境另有自己的控制步上限 |
| 仿真 | RoboLab ad45d4f，Isaac Sim 5.1.0.0，Isaac Lab 2.3.2.post1，Gymnasium 1.2.0，Torch 2.7.0+cu128 |
| 本机差异 | 单卡 Transformers 服务替代官方示例的 vLLM，Python 3.11.16 与上游 3.11.17 略有差异，部分 Warp 与 CUDA 运行库版本也有差异 |

### 启动与复查

以下命令从仓库根目录执行。单机应提供 Linux 用户级 systemd、nvidia-smi、GPU 0、可用的本机端口 18480 和 18430。先完成上面的安装，确认本机没有其他占用显卡的仿真作业。下载器按 NVIDIA 固定提交的 LFS 指针校验对象，外部材质按 Fast-RUA 上游 SHA-256 清单校验。

```bash
cd 4_RoboLab
python3 bin/fetch-lfs.py --check
(cd robolab_runtime/omni_content && sha256sum -c --quiet ../../../0_Fast-RUA/scripts/install/sim/robolab/remote_assets.sha256)
bash bin/sim-120.sh --prepare
../0_Fast-RUA/harness/.venvs/model-server/bin/python -IB bin/serve_4b.py --self-test
bash bin/run-120.sh
```

如果 LFS 校验发现未下载的指针，可在该目录执行 `python3 bin/fetch-lfs.py` 补齐。默认使用 GitHub，其他公开镜像为可选项。上游 container_e05 的 Plastic_B.mdl 引用了一张未随该目录分发的法线纹理。启动器只在文件缺失、且固定版本另一份同名纹理匹配 NVIDIA 的 SHA-256 时补齐，保留已经存在的文件。没有改动任务定义、布局或成功标准。

在本地有独立 USD 读取器 `tmp/reader/pxr` 时，可执行 `envs/robolab/bin/python -IB bin/check-scenes.py` 递归核验每个场景。准备该读取器可用 `uv pip install --target tmp/reader --python envs/robolab/bin/python usd-core==26.11`。此时优先评测已通过校验的场景，其余资源可继续下载。未配置独立读取器时，启动器先校验全量 LFS 和外部材质。

### 资源限制与恢复

每次启动一套本地服务和一个仿真实例，每局都在独立的 systemd 单元中运行，退出后再加载下一局。每局内存软限 17 GiB、硬限 20 GiB，交换分区限 2 GiB，最多使用 12 个逻辑 CPU。采样间隔约 3 秒，监测可用内存、显存、CPU 和 GPU 负载、显卡温度与磁盘。余量过低时等待或仅终止本次评测单元，保留异常尝试。长输入由服务进程分段执行原有 PyTorch 递推算子，保留完整输入及段间状态。自测覆盖 8192、8193、16401 和 46046 个 token。

- 浏览器打开 `runs/robolab120-4b-s0/index.html` 查看进度。逐局数据在同目录的 `trials.csv`，完成后生成 `summary.json`。
- `completed/` 每个任务仅保留第一份通过校验的结果。每次尝试的输入输出、截图、原生判分、服务日志和资源记录在 `attempts/`。判分不一致或基础设施异常记录到 `invalid.json`。
- `systemctl --user status lab-4b-120 lab-4b-episode` 查看状态。详细记录在 `logs/sweep120.log`。
- `systemctl --user stop lab-4b-120` 停止本次评测。重新执行 `bash bin/run-120.sh` 可继续未完成的任务。完成过的任务会被跳过。连续三次基础设施异常时检查日志后再恢复。
- 运行目录、图片、权重、缓存和第三方安装环境保留在本机。两套评测使用独立目录，不要在同一块显卡上同时启动。
