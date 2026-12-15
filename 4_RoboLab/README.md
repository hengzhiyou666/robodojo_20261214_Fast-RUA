# RoboLab 本地试跑

2026 年 12 月 15 日，用当前项目的 Fast-RUA-4B-SFT 和 SAM3 逐局运行两个不同任务。两局都使用种子 0、默认布局、左侧外部相机和旋转 180° 的腕部相机。每次只开一个仿真实例，结束后退出仿真和两项模型服务。

[120 项任务中文索引](tasks-120.html) 可下载到本机打开。回放 pilot.html、运行记录 logs/test.log、评测数据和仿真环境均保留在运行的电脑上。

|任务|原生判定|控制步|模型轮数|耗时|
|---|---|---|---|---|
|魔方入碗|成功|215 / 600|14|212.7 秒|
|叠三个魔方|超时，完成 1 / 2 个阶段|900 / 900|37|511.8 秒|

第二局可从回放第 21 轮看起。第 21 到 36 轮，抓起第三个魔方再在同一位置松手的代码重复了 8 次，共消耗 523 步。两个魔方已经叠好，第三个始终没有移到那摞魔方上。原生判定以每个运行目录下的 native_result.json 为准。运行耗时包含仿真启动，模型服务预热和退出另计。

## 本机安装范围

- [NVIDIA RoboLab](https://github.com/NVlabs/RoboLab/tree/ad45d4f974725d020f82c2b0d77d78533aeba2b3) 在 robolab_runtime/RoboLab。仅下载并校验了两项任务需要的场景文件和材质。其余场景可能只含 Git LFS 指针。完整任务名来自 [Fast-RUA 配置](../0_Fast-RUA/src/fast_rua/envs/rua_harness/configs/robolab_val.json)。
- envs/robolab 是从本机 Isaac Sim 环境复制并配置的独立仿真环境，envs/agent 运行评测程序。沿用上级工程的 Fast-RUA 代码、推理服务和模型权重。uv.lock 仅作上游安装参考。本地 Python、Warp 等版本与锁文件有差异。
- [启动脚本](bin/run-limited.sh) 通过用户级 systemd 限制本次运行的总内存，软限 18 GiB、硬限 21 GiB。运行器检查已存在的结果并跳过已完成任务。回放和清单可直接在本机浏览器打开，无需启动模型。
- [论文 §4.2](https://arxiv.org/html/2612.06021v1#S4.SS2.p3) 的完整评测覆盖 120 个任务，每个任务使用两个种子。仅凭这两个共享场景资源的任务无法估计全套成功率。

## 从源码准备试跑

先按[主项目说明](../README.md)准备 4B 和 SAM3 本地推理服务及策略环境。仿真环境可以在空的工作目录下用 [Fast-RUA 安装程序](../0_Fast-RUA/scripts/install/sim/robolab/install.sh) 安装。需要 Git LFS。已有本地安装时跳过安装步骤，该程序会重置 NVIDIA 子项目。以下命令在仓库根目录执行。

```bash
mkdir -p 4_RoboLab/{tmp/kit-check,logs,cache,envs}
(cd 0_Fast-RUA && WORK_DIR="$PWD/../4_RoboLab" bash scripts/install.sh robolab)
ln -s "$PWD/0_Fast-RUA/harness/.venvs/robodojo-policy" 4_RoboLab/envs/agent
bash 4_RoboLab/bin/run-limited.sh two
```

运行器使用 Linux 用户级 systemd、单卡和本机的模型服务。两局结束后运行 `python3 4_RoboLab/review/pilot.py` 生成双视角回放。只有已跑完主项目 56 局的机器才需运行 `python3 4_RoboLab/review/inspect_runs.py` 生成重复代码分析。
