# RoboDojo Agent 独立部署预检

在仓库根目录执行。此入口使用 `harness/xpolicylab/RuaHarness/deploy.agent.yml`，保留原有 `deploy.yml` 与开发启动脚本。

```bash
mkdir -p output/agent
python3 -B scripts/agent_submission.py freeze output/agent/v1.json --model qwen3.5-4b
python3 -B scripts/agent_submission.py check output/agent/v1.json
python3 -B scripts/agent_submission.py serve output/agent/v1.json --gpu 0
```

- `freeze` 必须明确选定 `qwen3.5-4b` 或 `fast-rua-4b`，拒绝覆盖已有清单。归档该 JSON 并保留相应代码、依赖、配置及权重。清单记录内容校验值，不含权重本体，也没有上传操作。
- 默认 `--vision full` 依赖 SAM3、DA3、GraspGenX 及 X5 夹爪资产。GraspGenX 根目录优先取 `RUA_GRASPGENX_ROOT`，未设置时读取 `runtime/graspgenx-root.txt`。DA3 默认共用该路径，可指定 `RUA_DA3_ROOT` 和 `RUA_DA3_PYTHON`。仅做对照时，在冻结时明确选用 `--vision sam3`，后续启动会禁用另两项。
- AnyPlace 默认关闭。如需启用，在冻结、校验及启动时都设置 `RUA_ANYPLACE_ENABLED=1`、`RUA_ANYPLACE_ROOT`（官方源码根目录）、`RUA_ANYPLACE_CHECKPOINT`（官方多任务权重）和 `RUA_ANYPLACE_PYTHON`（专用 Python）。清单会额外校验 AnyPlace 源码、推理脚本、权重、解释器和关键包版本。与清单开关不一致时拒绝启动。
- `check` 重算权重、受管提示词、策略源码、部署配置、工具参数和分词约束的 SHA-256，核对关键包版本与离线导入。合成观测会经过客户端过滤及策略端复检，同时检查重置隔离。整个预检不加载权重推理、不启动模拟器。修改部署代码或工具后，用新文件名重新冻结。
- `serve` 先重复预检，再启动本地模型和 SAM3 服务，复查 SAM3 可用性及全视觉模式下的 GraspGenX 显存余量。任一必需常驻服务退出，策略进程也退出。观测不足、候选不可执行或运行中按次推理失败仍由已有视觉与动作逻辑处理。离线预检无法证明实际抓取能力。
- 客户端同样使用 `deploy.agent.yml`，或在运行已有客户端的进程中设置 `RUA_HARNESS_MANAGED_CONTEXT=1`。默认 WebSocket 地址为 `127.0.0.1:18700`。未按受管协议发送相机同步字段的客户端会被拒绝。服务端不接受任务名、种子或布局参数。
- 每个实例只服务一个环境，禁用批处理。并发时为每个环境单独起进程并配置不同端口，例如第二个实例使用 `--gpu 1 --port 18701 --model-port 18081 --sam3-port 18301`。运行目录由各自进程在 `0_Fast-RUA/runs/` 下独立创建。单次部署的权重与工具清单应保持一致。

本入口只启动策略侧服务。若评测平台固定调用原有 `setup_eval_policy_server.sh`，需在交付时将服务入口指向上述 `serve` 命令，并确认客户端也启用受管模式。
