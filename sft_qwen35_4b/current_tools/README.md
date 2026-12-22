# 当前工具协议的小样本验证

这里有 17 条训练样本和 5 条验证样本，均为手写的合成状态与工具选择。两张图复用同工程旧版小样本中的几何图形。数据只用于核对工具协议与训练管线，不包含机器人实测动作或任务成功标签，无法据此判断操作能力或参赛资格。

每条样本只监督最后一次工具调用和结束符。使用当前 managed 系统提示及给定状态下实际提供的工具清单。示例固定关闭可选的 AnyPlace 后端。图形用于测试图像编码，其他示例提供文字观察和合成传感器状态。没有读取评测数据或运行仿真。

| 观测条件 | 示例 |
|---|---|
| 遮挡、图形、过期量测、等待 | scan_scene、find_objects、inspect_object、measure_object、observe_scene |
| 空手且已量测目标 | contact_move 的 push、press、tap |
| 单独提起或已知相对目标 | pick_object、pick_and_place 的 inside 与 aligned |
| 已有夹持记录但传感器未确认 | verify_grasp 只能指定该臂，隐藏 place_object |
| 已确认夹持，有目标和载荷信息 | place_object 或 align_and_insert，插入目标排除持有物 |
| 刚放下、失败恢复、结束 | verify_placement、recover、finish |

## 本地 PC 快速试跑

在工程根目录执行。启动脚本使用本地模型服务的 Python 和 `sft_qwen35_4b/.smoke-deps` 里的 PEFT，只在本次进程内设置依赖路径。先用策略环境核对提示词与工具定义。训练和对照推理均关闭思考，不改动基座、机器人配置或服务器。

```bash
bash sft_qwen35_4b/local_lora.sh --check
CUDA_VISIBLE_DEVICES=0 bash sft_qwen35_4b/local_lora.sh --smoke
```

第一条只检查数据。第二条用 17 条合成样本更新 LoRA 并检查保存、重载。试跑结束后，把 `SFT_SMOKE_OK` 后面的目录作为 `RUN_DIR` 传入下列命令，对比原版模型和适配器在 5 条验证样本上的工具调用。结果写入该目录的 `paired-tools.json`。

```bash
CUDA_VISIBLE_DEVICES=0 bash sft_qwen35_4b/local_lora.sh --compare "$RUN_DIR"
```

## CPU 检查

在项目根目录执行。第一条使用本机原版 Qwen3.5-4B 的配置与处理器，逐条检查模板、图片和监督边界。默认行为与 `--check` 一致，不加载模型权重。第二条重新构造动态清单进行逐字比对，并用 Fast-RUA 的 Decisions 阅读器交叉验证全部损失掩码。

```bash
h=0_Fast-RUA/harness
py="$h/.venvs/model-server/bin/python"
OMP_NUM_THREADS=2 "$py" -IB sft_qwen35_4b/current_tools/run.py --check
OMP_NUM_THREADS=2 "$py" -IB sft_qwen35_4b/test_current_tools.py -v
```

当工具清单或提示词变更且已检查示例仍符合新语义，可运行下面的命令重新生成本目录的 JSONL 和图片，再执行上述两项检查。加 `--check` 可只比对，不写入。

```bash
0_Fast-RUA/harness/.venvs/robodojo-policy/bin/python -IB sft_qwen35_4b/build_current_tools.py
```

## 可选的单卡试跑

新版入口复用相邻的 `../smoke/run.py`，两者的相对路径需保留。旧版入口、压缩包和样本仍为 6+2，不能用于加载这里的 17+5。离线环境须有兼容的 PyTorch、Transformers、Pillow、Accelerate、PEFT 及 safetensors。模型目录为本地文件。仅显式传入 `--train` 才会训练。

```bash
CUDA_VISIBLE_DEVICES=0 python -IB sft_qwen35_4b/current_tools/run.py --model 1_models/Qwen3.5-4B --train
```

脚本每次新建本目录下的 `run-*`，对语言层的注意力 q_proj 和 v_proj 使用 rank 8 LoRA，学习率 5e-5。17 条样本各用一次，前 8 次更新各累积两条，最后一次按一条归一化。脚本检查梯度、适配器变化、保存和重载后的验证损失。只有出现 `SFT_SMOKE_OK` 才意味着当次 GPU 试跑完成。CPU 检查输出的 `DATA_OK` 只表示数据读取通过。

## 同一验证集上的工具选择

完整工程中，`sft_qwen35_4b/probe_current_tools.py` 可对运行中的本机托管模型发送五条合成请求。不会执行返回的动作。`sft_qwen35_4b/compare_current_adapter.py` 直接读取原版 Qwen3.5-4B 与适配器，关闭和开启同一个 LoRA，使用相同的图像、文字、动态工具、对话模板、工具名约束和贪心解码。测试均在独立回合运行，无上下文跨样本复用。

```bash
# 从工程根目录启动，连接已在本机运行的模型服务
0_Fast-RUA/harness/.venvs/robodojo-policy/bin/python -IB sft_qwen35_4b/probe_current_tools.py \
  --model-path 1_models/Qwen3.5-4B --port 18080 --output output/synthetic-tools.json

# 以下使用含 torch、transformers、peft 的独立 GPU 环境，ADAPTER 指向新试跑目录内的 adapter
CUDA_VISIBLE_DEVICES=0 python -IB sft_qwen35_4b/compare_current_adapter.py \
  --adapter "$ADAPTER" --output output/paired-tools.json
```

`valid` 检查调用格式和参数范围，`tool_match` 比较工具名，`exact` 在归一化参数类型后逐字段比较，包括文字搜索词。不能把同义词造成的精确匹配差异解释为动作成败。试验适配器不会自动进入正式部署。
