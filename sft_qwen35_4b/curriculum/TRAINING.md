# Qwen3.5-4B 工具决策 LoRA 训练

训练包内的 `data/` 应包含 `train.jsonl`、`val.jsonl` 和 `images/`。训练入口位于 `sft_qwen35_4b/curriculum/train.py`，并调用同目录上一级的 `smoke/run.py`。请随数据保留这两个脚本的相对位置。训练器以相同方式读取单轮与多轮示范，使用当轮工具和 RGB，关闭思考，只监督最后一个工具调用及其结束符。

## 环境

使用 Python 3.10 或更新版本、已安装的 CUDA 版 PyTorch 和 torchvision、原版 Qwen3.5-4B 本地模型目录。项目验证使用 PyTorch 2.10.0+cu126 和 torchvision 0.25.0+cu126。可用下面的命令补齐其他依赖。

```bash
python -m pip install -r sft_qwen35_4b/curriculum/requirements.txt
```

有兼容的 Triton 时，可在训练虚拟环境安装 `flash-linear-attention==0.6.2` 加速线性注意力。Qwen 的日志在缺少独立的 causal-conv1d 扩展时仍可能显示缺少快速路径。训练结束后可以在指标里的 `fused_delta_rule` 确认线性注意力是否用了 FLA。

## 数据检查与开始训练

从解压后的根目录运行。把模型路径及 GPU 编号改成服务器的实际值。

```bash
model=/absolute/path/to/Qwen3.5-4B
trainer=sft_qwen35_4b/curriculum/train.py
CUDA_VISIBLE_DEVICES='' python "$trainer" --model "$model" \
  --train-jsonl data/train.jsonl --val-jsonl data/val.jsonl \
  --image-root data --expect-count 10000

CUDA_VISIBLE_DEVICES=0 python "$trainer" --model "$model" \
  --train-jsonl data/train.jsonl --val-jsonl data/val.jsonl \
  --image-root data --expect-count 10000 --train --output runs/sft-10000 \
  --micro-batch 2 --update-rows 4
```

默认跑一轮全量数据，使用 BF16、rank 8、学习率 5e-5 和种子 42。基座及视觉网络冻结，训练语言层全注意力的 Q、V 投影。每次更新累积四条样本，尾批按实际数量计算梯度。默认启用梯度检查点，图像按需解码。单次前向若显存不足，可在新运行或恢复时将 `--micro-batch` 设为 1，保持每次更新仍用四条样本。

每 25 次更新及最后一步记录一个完整检查点。中断后重复相同的训练命令并加 `--resume`，从最后一个完整检查点继续。续训可更换卡数、每卡微批量、梯度检查点设置和分配器上限。模型配置、数据摘要、全局批量、学习率、轮数、LoRA 秩或种子变化时会拒绝恢复。完成后输出 `TRAIN_OK`，适配器目录为 `runs/sft-10000/adapter`，逐步损失在 `updates.jsonl`，验证集前后损失及运行参数在 `metrics.json`。验证损失使用示范答案逐字评分，需结合独立生成评测或仿真任务判断工具决策效果。


## 从仓库启动单机 1 到 4 卡训练

从本地仓库根目录运行。默认使用一张卡、每卡一次一条、启用梯度检查点，适合显存较小的设备。启动器查找 `.venv/bin/python` 或 `0_Fast-RUA/harness/.venvs/model-server/bin/python`，模型在 `models/Qwen3.5-4B` 或 `1_models/Qwen3.5-4B`，数据在 `datasets/sft-10000` 或唯一匹配的 `output/sft-curriculum-*/data`。可以通过 `TRAIN_PYTHON`、`MODEL_DIR`、`DATA_DIR` 指定其他路径。

```bash
bash sft_qwen35_4b/curriculum/launch.sh 0 --output runs/local-10000
```

服务器上若源码位于 `source/`，环境、模型、数据和 runs 在上一级工作目录，从工作目录运行。第一个参数填写分配给本任务的 GPU 编号，如 `0`、`0,1`、`0,2,3`、`0,1,2,3`。默认输出为 `runs/qwen35-4b-lora-10000`，默认检查 10000 条训练记录，可用 `--output` 和 `--expect-count` 覆盖。

```bash
# 已有训练进程退出并且目标目录内有完整检查点时续训
bash source/sft_qwen35_4b/curriculum/launch.sh 0,1 --resume --micro-batch 2 \
  --uncheckpointed-layers 8 --allocator-limit-gib 65
```

新训练去掉 `--resume` 并指定新输出目录。默认每次更新共 4 条，双卡时每卡处理两条。调整微批量可能引入浮点数值差异。梯度检查点控制反向传播重算，磁盘检查点仍由 `--checkpoint-every` 控制。跨机器恢复时复制整个运行目录并使用相同模型和数据。

`--uncheckpointed-layers 8` 保存最后 8 个语言层的激活，其他层继续使用梯度检查点。双卡 A100 80 GiB 可从 8 层开始测试，通过日志比较吞吐量，显存不足时降为 4 或 0。`--allocator-limit-gib 65` 为每卡 PyTorch 缓存分配器设上限，另为 CUDA、NCCL 等开销留出空间。达到分配器上限仍会报告 OOM。用 `nvidia-smi` 检查整卡显存。

`training_config.json` 保留初始配置。续训时检查 `INITIAL_VAL` 的 `resumed_at` 和实际运行设置。日志中的 `examples_per_second` 和 `tokens_per_second` 是本次启动以来所有卡合计的平均吞吐量，`peak_gib_by_rank` 按指定 GPU 顺序列出各进程的 PyTorch 峰值分配显存（GiB）。以 `TRAIN_OK` 和 `metrics.json` 确认最终保存成功。
