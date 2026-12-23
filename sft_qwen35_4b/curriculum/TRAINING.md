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

默认跑一轮全量数据，使用 BF16、rank 8、学习率 5e-5 和种子 42。基座及视觉网络冻结，训练语言层全注意力的 Q、V 投影。每次更新累积四条样本，尾批按实际数量计算梯度。默认启用梯度检查点，图像按需解码。单次前向若显存不足，可在新运行中将 `--micro-batch` 设为 1，保持每次更新仍用四条样本。

每 25 次更新及最后一步记录一个完整检查点。中断后重复相同的训练命令并加 `--resume`，从最后一个完整检查点继续。训练配置或数据摘要变化时会拒绝恢复。完成后输出 `TRAIN_OK`，适配器目录为 `runs/sft-10000/adapter`，逐步损失在 `updates.jsonl`，验证集前后损失及运行参数在 `metrics.json`。验证损失使用示范答案逐字评分，需结合独立生成评测或仿真任务判断工具决策效果。
