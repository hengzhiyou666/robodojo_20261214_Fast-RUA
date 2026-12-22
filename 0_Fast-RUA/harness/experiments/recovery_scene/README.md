# 三件物体的独立观测实验

物理场景中有三只边长 64 毫米的自由方块，放在高 0.72 米的桌面。脚本设定放置前的释放位置，在最后一帧前向顶部方块施加水平初速度。MuJoCo 计算下落、接触、沉降和滑落。物理场景不含机械臂和夹爪。下文的独立决策测试读取这些观测，不执行模型生成的动作。

位置和顶高由正交俯视与侧视 RGB 轮廓测得。每个像素对应 0.7 毫米。两个视角分别借用接口中的 `head` 和 `left_wrist` 字段，侧视实际为固定相机。斜视图仅作展示。处理过程不读取物体真值坐标、模拟深度和分割标注。三只方块同属 `block` 类，检测编号按脚本注入。轮廓提取利用鲜艳的颜色和中性背景，接触的层合并为一个轮廓，误差字段为两个像素的名义误差。此实验不能单独验证通用视觉识别能力。

| 阶段 | 观测 |
| --- | --- |
| visible | 橙色 11、蓝色 12、红色 13。橙蓝相距约 12 毫米 |
| occluded | 遮挡板盖住 11，保留缺测记录且没有可用坐标。12 和 13 仍可见 |
| recovered | 遮挡解除，橙色位置不变，检测器改发 21 |
| partial | 橙色已叠在蓝色上，12 增高，13 仍然独立 |
| complete | 三层叠好，12 为整体轮廓 |
| complete_review | 再经过 380 毫秒的接触求解，重复观察 |
| duplicate | 检测器把同一整体轮廓同时报告为 12 和 31 |
| slipped | 红色顶部方块因侧向冲量滑落，12 降低，13 再次独立 |

从 harness 目录执行。生成环境使用 Python 3.10、MuJoCo 3.17、OpenCV、NumPy、Pillow 和 EGL。可用 Mesa 时默认请求软件渲染，图集使用 Noto Sans CJK。

```bash
export PYTHONPATH=src:experiments
out="$(mktemp -d)"
python3 -B -m recovery_scene.generate "$out"
python3 -B -m recovery_scene.sheet "$out"
python3 -B -m unittest -v recovery_scene.test_scene
```

生成的 `observations.json` 可由策略环境直接加载。加载阶段不依赖 MuJoCo。阶段各自具有独立的 `step` 和 `seq`，调用方可用 `dataclasses.replace` 将其对齐至本地观察时刻。

```python
from recovery_scene import load_frames
frames = load_frames(output_directory)
missing, neighbour, last = frames["occluded"]
assert not missing.found and missing.center_xyz is None
```

## 检验记忆和模型选择

在 harness 目录使用下列步骤。先用上面的生成命令得到 `$out`，再将它作为 `scene` 子目录交给策略回放。

```bash
trial="$(mktemp -d)"
ln -s "$(realpath "$out")" "$trial/scene"
PYTHONPATH=src:experiments CUDA_VISIBLE_DEVICES='' .venvs/robodojo-policy/bin/python -B -m recovery_scene.check_policy "$trial"
.venvs/model-server/bin/python -IB experiments/recovery_scene/probe_qwen.py "$trial/requests.json"
```

`check_policy` 从主摄 RGB 提取布尔轮廓，按图像左右次序与测量记录配对。它通过工程的工具接口、上下文管理和进度管理回放三组历史，检查遮挡后改号、重复选择、释放后复查、滑落及反向色序。双手状态设为空闲且已归位。放置、遮挡解除和复查由脚本提供，视觉检查不会读取物理引擎真值。归位运动另由 `tests/test_managed_episode.py` 的双臂停靠测试检查。

`probe_qwen` 使用本地 Qwen3.5-4B 和 `pilot50/run-970hgkpl/adapter`，关闭思考，逐个读取请求并预测一次调用。需要可用的 GPU。输出文件 `decisions.json` 记录回放事件，`choices.json` 记录模型选择。`valid` 仅表示当轮工具与参数合法。十个决策点共用部分图像和历史，不能折算成十局任务成功率。
