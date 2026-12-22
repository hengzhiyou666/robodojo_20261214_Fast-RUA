# Qwen3.5-4B 小样本 SFT 验证

本地 RTX 4080 SUPER 第一轮 LoRA 请打开 [50 条训练与 10 条验证样本的说明](pilot50/README.md)。可查看[遥控器完整样本](pilot50/remote_lift.md)和[图文浏览页](pilot50/preview.html)。下文是早期的服务器流程验证。

这次试跑只验证工具调用样本能否完成读取、反向传播、更新、保存和重载。6 条训练、2 条验证都是专门编写的合成示例，其中训练与验证各有 1 张几何图形。没有机械臂动作、真实任务标签或历史评测记录。样本不足以判断机器人操作能力、训练收敛或参赛表现。

## 输入与监督范围

每条记录都包含当前系统提示、在给定状态下可见的工具列表、当前观察和单次标准工具调用。提示和工具由工程的 managed 模式生成。物体 ID 来自示例当前观察。空手时工具列表不提供 place_object。Qwen 模板关闭思考模式，损失只覆盖最后一条工具调用和结束符。

| 样本 | 教师目标 | 关键条件 |
|---|---|---|
| locate | find_objects | 读图辨认蓝色圆形 |
| transfer | pick_and_place | 已量测的源和支承体，ID 不同 |
| lift | pick_object | 只需抬起并保持夹持 |
| check | verify_grasp | 右手刚提起物体，尚未确认 |
| place | place_object | 左手确认持物，目标已测量 |
| miss | recover | 已确认空夹，右爪闭合 |
| color（验证） | find_objects | 读图辨认绿色圆形 |
| other_hand（验证） | place_object | 换用另一个物体编号，改为右手持物 |

## 服务器运行

服务器需已准备好 `~/qwen35_sft_smoke/.venv` 和 `~/qwen35_sft_smoke/Qwen3.5-4B`。需包含兼容的 PyTorch、torchvision、Transformers、Accelerate、PEFT、Pillow 与 safetensors。脚本不在线下载权重。确认 GPU 可用并获得使用授权后，选择下面任一方式执行一次。

1. 交互终端可使用 `server-paste.txt`。先检查文本，再完整复制到 Bash 执行。会建立独立目录，写入明文脚本与压缩的样本数据，检查文件哈希后执行试跑。请勿把文本粘贴到密码提示或正在下载模型的进程中。
2. 若有文件传输能力，上传 `qwen35-smoke.zip` 到上述工作目录，解压至新目录后执行以下命令。

```bash
cd ~/qwen35_sft_smoke
work=$(mktemp -d "$PWD/smoke-XXXXXXXX")
.venv/bin/python -m zipfile -e qwen35-smoke.zip "$work"
SMOKE_GPU=1 bash "$work/smoke/start.sh"
```

默认指定 GPU 1，若分配了不同的设备，粘贴前可用 `export SMOKE_GPU=编号`。只运行一张卡。每次在脚本所在目录下建立单独的 run 子目录。要仅检查数据，可在解压后运行以下命令。

```bash
.venv/bin/python "$work/smoke/run.py" --model "$PWD/Qwen3.5-4B"
```

## 结果判读

- 两次 SHARD_OK 表示 safetensors 文件可打开且键与索引相符，不单独证明所有权重字节完整。
- DATA_OK 表示两张图和全部文本均已使用目标模型处理器编码。
- BF16 加载原版模型。仅给语言层自注意力的 q_proj 和 v_proj 添加 rank 8 LoRA，单条前向，累积 2 条更新 1 次，学习率 5e-5，共 3 步。视觉层和原始权重冻结。
- 每次 STEP 都要有有限损失和非零有限梯度。训练后要求适配器参数发生变化。脚本重新加载独立基座和磁盘上的适配器，核对参数摘要及两个验证损失。
- 仅出现 SFT_SMOKE_OK 才表示该次服务器试跑完成。保留其输出路径、metrics.json、adapter 和日志。若出错，记录最后的异常，勿将密码或验证码写入反馈。

## 本地复核

在工程根目录执行。仅 CPU 的随机微型网络测试需要本地 PEFT，原始 Qwen 权重不参与这个测试。

```bash
h=0_Fast-RUA/harness
"$h/.venvs/robodojo-policy/bin/python" -B sft_qwen35_4b/build_smoke.py
"$h/.venvs/model-server/bin/python" -IB sft_qwen35_4b/test_samples.py
OMP_NUM_THREADS=3 "$h/.venvs/model-server/bin/python" -IB sft_qwen35_4b/test_adapter.py
python3 -B sft_qwen35_4b/package.py
```

## 旧数据单独管理

`sources.py` 只读扫描 `../data_for_sft_train`，在 `review/` 写入待复核来源索引。仅保留成功回合的非 RoboDojo 首帧候选，排除跨集合重复回合和图片及重复帧。候选未经动作语义与许可核验，不作为训练标签。该索引、预览图、旧 Python 调用、旧提示、模型文件及本机环境均不进入服务器试跑包。
