# 单腕观察与抓放物理验证

这个独立实验将现有 `Scene`、`Manipulation.pick_and_place` 和 X5 运动预检连接到 MuJoCo。橙色自由物体和蓝色台座均为自建几何体，不加载 RoboDojo 任务。输入为主摄与单腕 RGB、相机标定、已知桌高、关节状态和指间开度。控制器依据主摄测得的横坐标选择左右手，依次观察台座和物体。实验脚本指定目标文字、动作和重试上限，不调用语言模型。

独立评分器读取自由物体的运动和接触，要求双指接触时抬升超过 20 毫米，搬运至松手前仍接触，最终物体底面完全在台座范围内、仅由台座支撑且姿态稳定。工具返回 `released_unverified` 只说明已松手，评分另看 `result.json` 中的 `score`。物体由重力、接触及摩擦运动，未固定到夹爪。记录的机械臂运动采用求解后的末端位姿插值，视频从预抓位开始。观察阶段直接按求解后的相机位姿渲染，没有整臂遮挡、关节伺服误差、任务收尾归位和语言决策仿真。

## 运行

在 harness 目录执行。实验使用带有 MuJoCo、OpenCV、NumPy、httpx、Pillow 的 Python，录制需要 ffmpeg。下例使用本地 SAM3 服务和项目已配置的模型根目录。若已有服务，直接指定它的地址即可。

```bash
.venvs/sam3/bin/python -IB services/sam3_server.py --port 28794 --checkpoint checkpoints/sam3.pt
```

另开终端，在同一目录中运行测试并为每次实验选择新的输出目录。

```bash
export PYTHONPATH=src:experiments MUJOCO_GL=egl
export RUA_GRASPGENX_ROOT="$(cat ../../runtime/graspgenx-root.txt)"
python3 -m unittest discover -s experiments/solo_physics/tests -v
dest="$(mktemp -d)"
python3 -m solo_physics.transfer "$dest/right" --side right --url http://127.0.0.1:28794 --record
python3 -m solo_physics.transfer "$dest/left" --side left --url http://127.0.0.1:28794 --record --retry
```

`--retry` 仅在抓取预检报告路径不可用、尚未运动到预抓位且手中无物时，额外调用一次现有换方位观察。脚本退出码 1 表示该次验证未通过，请查看结果中的 `error`、`pinch_graspgenx`、`pinch_candidates` 和 `score`。若预检已拒绝，视频只有等待画面。
