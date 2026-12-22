# AnyPlace 离线候选放置姿态

`harness/scripts/anyplace_worker.py` 是一次性 CUDA 推理进程。它只读入两个物体的几何数据，生成未排序的刚体变换。直接运行脚本不会连接机器人、读取仿真器或执行动作。调用方通过 `RUA_ANYPLACE_ENABLED=1` 显式启用客户端。建议保持默认关闭，待独立验证几何及动作约束后再决定是否用于规划。

## 输入和输出

- 输入为禁止 pickle 的 NPZ。数组 `source` 和 `target` 均为 `float32[N,3]`，在同一个世界坐标系中，以米为单位。不要各自归一化、移动原点或提前旋转。
- `source` 为准备放置的物体，对应官方 `grasp_obj_pc`、`child_pcd`。`target` 为已选中的局部支撑或配合区域，对应 `base_obj_pc`、`parent_pcd`。输入前完成分割与局部裁剪。不传语言、任务名、图像或模型选择参数。
- 两个点云各至少需要 32 个不同的有限点，源物体不得退化成直线，目标需要可构造三维包围盒。32 是接口最低检查值。官方每个物体采样 1024 点，建议提供至少 1024 个有几何意义的点。稀疏输入无法靠重复采样补足被遮挡结构。
- 输出 NPZ 中的 `relative` 形状为 `[K,4,4]`。对每个变换 `T`，新点为 `source @ T[:3,:3].T + T[:3,3]`，新物体世界位姿为 `T @ old_object_pose`。详见[官方姿态应用](https://github.com/ac-rad/anyplace/blob/3049f78ad226ba0d9e54c63e2ca7ad7bbcfaa45e/anyplace_isaaclab_pick_place/isaac_lab_pick_place/experiment.py#L129-L143)。
- `peak_allocated_bytes` 仅统计当前进程的 PyTorch CUDA 峰值分配，含模型加载。输出文件必须是新路径。错误会以非零退出码报告。
- 这些矩阵没有提供夹爪姿态或成功概率。使用前还需按实际夹持关系转换，检查接近路径、手指净空、可达性、目标接触和释放后的状态。单纯的刚体矩阵合法性检查无法发现物体穿透。

## 本机复现

在工程根目录运行以下命令。变量只影响当前 shell。保留虚拟环境解释器路径，解析到真实二进制路径会丢失包搜索路径。

```bash
base="$PWD/runtime/anyplace"
export RUA_ANYPLACE_ROOT="$base/official"
export RUA_ANYPLACE_CHECKPOINT="$base/anyplace_multitask.pth"
export RUA_ANYPLACE_PYTHON="$base/.venv/bin/python"
export RUA_ANYPLACE_ENABLED=1
h="$PWD/0_Fast-RUA/harness"
results=$(mktemp -d "$base/smoke-XXXXXXXX")
PYTHONPATH="$h/src" "$h/.venvs/robodojo-policy/bin/python" -B \
    "$h/scripts/smoke_anyplace.py" --output "$results"
```

`report.json` 保存三组独立合成场景的终态几何检查结果，NPZ 文件保留点云、几何基线和模型变换。示例仅验证模型是否能产生满足近似终态几何条件的候选，没有验证运动、接触、摩擦或真实任务。

重新计算一个已经生成的合成输入可以使用以下命令。

```bash
"$RUA_ANYPLACE_PYTHON" -IB "$h/scripts/anyplace_worker.py" \
    --input "$results/platform.npz" --output "$results/replay.npz"
```

## 从空目录准备依赖

下列步骤假设本工程的 Python 3.11 仿真虚拟环境已存在。新建独立虚拟环境，通过 `.pth` 只读复用 PyTorch 2.7.0+cu128、NumPy 1.26、SciPy、trimesh、matplotlib、einops、PyYAML 等依赖，不往原环境安装包。若本地已有可用环境，可跳过这部分。

```bash
set -eu
base="$PWD/runtime/anyplace"
parent="$PWD/runtime/.venv-isaac"
mkdir -p "$base"
uv venv --python "$parent/bin/python" "$base/.venv"
printf '%s\n' "$parent/lib/python3.11/site-packages" \
    > "$base/.venv/lib/python3.11/site-packages/anyplace-base.pth"
uv pip install --no-deps --python "$base/.venv/bin/python" \
    yacs==0.1.8 meshcat==0.3.2 pyzmq==26.2.0 u-msgpack-python==2.8.0 \
    pyngrok==7.2.3 healpy==1.18.1 astropy==6.1.7 pyerfa==2.0.1.5 \
    astropy-iers-data==0.2026.12.21.0.35.56
uv pip install --no-index --no-deps --python "$base/.venv/bin/python" \
    --find-links 'https://data.pyg.org/whl/torch-2.7.0+cu128.html' \
    'torch-cluster==1.6.3+pt27cu128' 'torch-scatter==2.1.2+pt27cu128'
```

本机额外的纯 Python 和天文计算依赖位于 `runtime/anyplace/extra`，通过同一个 `.pth` 引入。独立重建时直接安装进新环境即可。若 PyTorch、CUDA 或 Python 版本不同，需要换用匹配的 PyG 二进制包。

## 代码与权重来源

[官方 GitHub 仓库](https://github.com/ac-rad/anyplace/tree/3049f78ad226ba0d9e54c63e2ca7ad7bbcfaa45e)采用 MIT 许可。权重来自[官方数据仓库固定版本](https://huggingface.co/datasets/yuchiallanzhao/anyplace/tree/669f1b0ebcbe2ae3a72970ff31e911e8af73b2d6)的 `anyplace_ckpts/anyplace_multitask/model.pth`。代码许可不自动等于权重的再分发授权。

以下命令仅下载源码和约 371 MB 的权重归档，无需训练集、评测集、USD 或物体 CAD 文件。国内网络可以将下载域名替换成可信镜像，保留固定版本号和哈希校验。本机使用镜像 HTTP Range 获取归档中的多任务权重，已与本地已有同名权重逐字节比对。

```bash
(
    set -eu
    cd "$base"
    revision=3049f78ad226ba0d9e54c63e2ca7ad7bbcfaa45e
    dataset=669f1b0ebcbe2ae3a72970ff31e911e8af73b2d6
    curl -fLsS "https://codeload.github.com/ac-rad/anyplace/tar.gz/$revision" -o official.tar.gz
    tar -xzf official.tar.gz --no-same-owner
    ln -s "anyplace-$revision" official
    curl -fLsS "https://huggingface.co/datasets/yuchiallanzhao/anyplace/resolve/$dataset/anyplace_ckpts.zip" -o checkpoints.zip
    echo 'edb3ec855ff556d4e39287abe7db3c9390d65c69307b9f7fda8255b5ab925ea0  checkpoints.zip' | sha256sum --check
    unzip -p checkpoints.zip anyplace_ckpts/anyplace_multitask/model.pth > anyplace_multitask.pth
    echo 'd3d33f0a279633c25f252960a208d4b4447a756f0cff8e94be0faadc20dc5be5  anyplace_multitask.pth' | sha256sum --check
)
```

## 对齐官方推理的核实

本适配调用原版 `NSMTransformerSingleTransformationRegression`、`multistep_regression_scene`、`torch_cluster` GPU 最远点采样及 HEALPix 旋转网格。上游模型在内部对坐标做相对缩放。使用[官方推理配置](https://github.com/ac-rad/anyplace/blob/3049f78ad226ba0d9e54c63e2ca7ad7bbcfaa45e/anyplace/config/full_eval_cfgs/anyplace_inference/vial_insertion/anyplace_diffusion_molmocrop_multitask.yaml#L26-L42)的统一参数，每个局部区域 5 个候选、50 轮优化、关闭成功分类器与碰撞打分。仿真评估专用配置中可存在不同的采样数。模型固定使用单个多任务权重。

上游的日志输出接到标准日志，MeshCat 可视化回调关闭。未使用的点分组代码会在导入时请求 KNN_CUDA，当前单次进程将其绑定为显式报错的占位入口。实际推理未调用该入口。严格校验权重 SHA256 并使用 `weights_only=True` 加载，禁止替换为任务专用模型。

独立复核先按原始配置的继承关系叠加 checkpoint 参数，再对比实际网络加载的 190 项权重与缓冲区，逐项相等。对台座、托盘和圆柱孔三种合成输入，使用上游 YAML 的初始化、噪声、旋转网格及场景常量重新调用底层函数，15 个矩阵与上述工作进程各元素最大绝对差为 0。该检查只覆盖底层采样调用，未运行 Molmo、SAM-2 高层或 IsaacLab 执行器。
