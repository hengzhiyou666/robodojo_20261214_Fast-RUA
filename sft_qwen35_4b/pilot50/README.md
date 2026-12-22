# Qwen3.5-4B 本地 LoRA · 50 条训练样本

用浏览器打开 [离线样本浏览页](preview.html)，可切换新旧样本、训练集和验证集。图片为场景首帧。查看历史动作后的状态时，以示范中的最近一次工具反馈为准。

## 第一条样本

打开[遥控器图文样本](remote_lift.md)或[同一条的完整 JSON](remote_lift.json)。任务要求抬起黑色遥控器 8 厘米并保持夹持。历史中的 `find_objects` 找到候选物体 17，`inspect_object` 的文字反馈确认左臂可达。最后的 `pick_object` 使用左臂外夹，训练仅监督这次调用及结束符。

## 数据

- [train.jsonl](train.jsonl) 有 50 条独立决策，其中 42 条带工具历史。训练集用了 32 张 RoboTwin、10 张 LIBERO、8 张 RoboCasa 仿真图，目标覆盖 13 个工具。
- [val.jsonl](val.jsonl) 有 10 条独立验证样本。没有复用训练集的回合和图片。训练与验证过程都不使用 RoboDojo 评测录像、图像或轨迹。
- [annotations.jsonl](annotations.jsonl) 保留来源、英文指令、假设的历史和状态、目标调用及中文审阅说明。图像来自本机的 [Fast-RUA Simulation Action SFT Dataset](../../data_for_sft_train/README.md)，仅复用原始仿真首帧，遵循其研究教育用途及上游许可。没有沿用旧版 Python 调用或原任务提示。这里的工具调用和反馈由 Codex 重新编写，未经物理执行。图片里的机器人可能与当前双臂机器人不同。
- 样本生成与机器人推理都通过 [ContextManager.for_decision](../../0_Fast-RUA/harness/src/rua_harness/runtime/context_manager/manager.py) 构造工具清单和系统提示，基础提示见 [01_control.md](../../0_Fast-RUA/harness/prompts/managed/01_control.md)。离线按标注模拟夹持状态。占位坐标、中文审阅说明和来源信息都不发给模型。修改提示词或工具定义后需重新生成数据，启动脚本会核对当前版本。

## 本地手动启动

在工程根目录执行。只运行以下检查不会启动训练。

```bash
cd /home/hzy/2_robodojo_20261214
bash sft_qwen35_4b/pilot50.sh --check
```

出现 `DATA_OK 50 train / 10 val` 后，可以在本机显卡空闲时手动启动。

```bash
CUDA_VISIBLE_DEVICES=0 bash sft_qwen35_4b/pilot50.sh --train
```

使用原版 Qwen3.5-4B BF16 和新的 LoRA，关闭思考，冻结视觉和原有权重。语言模型的 8 个全注意力层各适配 q_proj 与 v_proj。Rank 8、alpha 16、学习率 5e-5、随机种子 42、单条前向、两条累积一次，共 1 轮 25 次更新。每次新建一个 run-* 目录。不会续训旧的 17 条试跑适配器或自动部署到机器人。

成功标记为 `PILOT50_OK`。同一目录下的 `adapter/` 存储适配器，`metrics.json` 包含损失、峰值显存和样本文件摘要。运行结束时会打印带实际路径的 `--compare` 命令。执行它可生成 `paired-tools.json`，在同样的 10 条验证样本上比较原版和新适配器。参数完全匹配只反映与示范的一致程度，同义词也可能计为不匹配。请另外评估机器人操作成功率。

## 重新生成和测试

以下步骤只在修改标注或更新协议时需要。先核对 [annotations.jsonl](annotations.jsonl)，只改生成后的训练文件会触发预检失败。若本地缺少候选索引，先运行 `python3 -B sft_qwen35_4b/sources.py`。从本机原始归档按哈希抽取图片并重新生成训练集和预览。

```bash
0_Fast-RUA/harness/.venvs/robodojo-policy/bin/python -IB sft_qwen35_4b/build_current_tools.py
0_Fast-RUA/harness/.venvs/robodojo-policy/bin/python -IB sft_qwen35_4b/build_pilot50.py
python3 -B sft_qwen35_4b/render_pilot.py
OMP_NUM_THREADS=2 0_Fast-RUA/harness/.venvs/model-server/bin/python -IB sft_qwen35_4b/test_pilot50.py -v
```
