# 单腕观察与多视角测量实验

这里是独立实验代码，机器人执行系统和参赛入口没有导入这里的模块。默认研究路线只移动一只空闲腕摄，保留固定主摄的轮廓。联合深度、第二只腕摄和 ICP 暂停推进，保留对照代码以复核实验。

## 轻量入口

[one_wrist.py](one_wrist.py) 的 `quick_measure(head, wrist)` 接受同一时刻的固定主摄和一只腕摄。每项依次为 `(Camera, RGB uint8, 目标掩码 bool)`。需要已知桌面高度、静止且已配对的物体和可靠相机标定。只拟合桌面上矩形、圆形/圆台或水平圆杆的外包络。返回世界系中心、长宽、顶高、可辨识的长轴角及拟合残差。测量不可用时抛出 ValueError。结果不包含插入净空、内底或动作许可。

`measure_selected(head, get_wrist)` 在读腕摄前先按主摄轮廓横向位置选边。只为诊断视角成本，未做机械臂可达性、避碰或夹持检查。可直接使用已有输出目录回放，不依赖神经网络、深度缓存、另一只手腕或真值文件。以下命令从仓库根目录执行，先将 out 指向已有实验输出目录。

```bash
root="$PWD"
h="$root/0_Fast-RUA/harness"
py="$h/.venvs/robodojo-policy/bin/python"
export PYTHONPATH="$h/src:$h/experiments"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
"$py" -B -m multiview.one_wrist --root "$out" --quick-only
"$py" -B -m pytest -q "$h/experiments/multiview/tests"
```

## 复现全部离线对照

校准组每类 00 至 05，留出组每类 06 至 09。场景、渲染、虚拟相机和目标形状均独立构建。没有导入任务布局、机器人执行记录、评分反馈或历史轨迹。文字分割实验使用预先指定的形状名词。每帧独立选最高分，另加一组仅对空掩码做一次跨视角点提示。真值只用于渲染、理想掩码消融、误差统计与画图。正式输出中缺失的估计照常计入总场景数。

以下在上述目录变量已设置的终端执行。使用工作区已有 SAM3 和 DA3-BASE 环境、权重及 Noto Sans CJK 字体。输出约 2.8 GiB。新建输出目录避免混入不同版本的场景。

```bash
set -e
out=$(mktemp -d "$root/output/multiview-XXXXXXXX")
da3=$(cat "$root/runtime/graspgenx-root.txt")
da="$root/runtime/.venv-isaac/bin/python"
dpath="$PYTHONPATH:$da3/5_references/Depth-Anything-3/src:$da3/.venv-da3/lib/python3.11/site-packages"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
"$py" -B -m multiview.capture --root "$out"
RUA_DA3_ROOT="$da3" PYTHONNOUSERSITE=1 PYTHONPATH="$dpath" "$da" -B -m multiview.infer --root "$out"
"$h/.venvs/sam3/bin/python" -IB "$h/experiments/multiview/sam_probe.py" --root "$out"
"$h/.venvs/sam3/bin/python" -IB "$h/experiments/multiview/sam_reproject.py" --root "$out"
"$py" -B -m multiview.one_wrist --root "$out" --quick-only
"$py" -B -m multiview.one_wrist --root "$out"
"$py" -B -m multiview.estimate --root "$out" --guided
"$py" -B -m multiview.score --root "$out"
"$py" -B -m multiview.stress --root "$out"
RUA_DA3_ROOT="$da3" PYTHONNOUSERSITE=1 PYTHONPATH="$dpath" "$da" -B -m multiview.native --root "$out"
RUA_DA3_ROOT="$da3" PYTHONNOUSERSITE=1 PYTHONPATH="$dpath" "$da" -B -m multiview.condition --root "$out"
"$py" -B -m multiview.surface_score --root "$out"
"$py" -B -m multiview.gallery --root "$out"
"$py" -B -m multiview.one_plot --root "$out"
```

## 输出口径

- `one-wrist.json` 对比单轮廓、单图深度、深度给高度后拟合轮廓、固定主摄加单腕轮廓。固定左右腕与主摄预选臂单独统计。快速入口的 `quick.json` 仅保留主摄预选结果。
- `estimates.json` 中 render、sam、guided 分别用理想掩码、原始文字掩码、跨视角补检掩码。hull 使用已有 Scene 测量，placement 继续走已有单腕点云检查。裸深度操作共用最小外接矩形及高度 98 分位读数，与实际放置预检分别记录。outer 是轮廓拟合，hybrid 沿用其外形，另检查联合深度、重投影和可见开口。不能将拟合精度解释成 DA3 每个点都达到同等精度。
- `errors.csv` 和 `metrics.json` 含逐项误差、校准与留出统计、共同有结果的配对统计。测量数、缺失数与误差分开。误差为世界系水平欧氏距离、顶高绝对差、长宽误差的最大值及按 180° 周期的轴角误差。3 mm 是宽松的描述性分档，不参与执行判断。
- `native.json` 使用原始 DA3 模型，三张图只做一次前向，给定每台 K 和世界到相机变换，按输入相机位姿统一尺度。世界系 `native_scene.ply` 和显示用 `scene.glb` 使用相同置信度过滤。目标子集另存 PLY。点云文件为米制小端 XYZRGB，缺失以零顶点表示。
- `condition.json` 中 RGB 对照组仅在前向结束后获得同样的标定进行尺度对齐。跨视角投影包含遮挡。表面距离只计量已经重建的点。该指标随置信度过滤、有效图数和覆盖率改变，不能替代轮廓与定位指标。
- `uncertainty.py` 分来源、分特征用校准组归一化误差的顺序统计量估计区间，默认名义覆盖 90%。样本量不足时不返回区间。共享标定误差、物体误选和未检出不能由重投影残差独立界定。绝不作为松爪或插入的授权。
