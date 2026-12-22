# RoboDojo 的单局上下文管理与通用抓取工具

本模式面向本仓库的 RoboDojo 双臂 X5、RGB 观测和 4B Chat Completions。开发入口默认关闭。[独立部署入口](agent_submission.md)要求客户端与策略服务端启用托管模式。它借鉴 Codex 的历史快照、请求前预算、按轮整组裁剪和状态更新，不依赖 Codex 仓库、Rust 或远端摘要服务。

## 启动和还原

在仓库根目录运行。只加 `--check` 会检查模型、仿真和布局文件，不启动评测。

```bash
python3 scripts/run_pickup.py --managed-context --headless --check
python3 scripts/run_pickup.py --managed-context --headless
```

单场和批量入口都支持 `--managed-context`。去掉开关回到原始基线。直接部署时，要在客户端和服务端同时设置 `RUA_HARNESS_MANAGED_CONTEXT=1`。入口会清理继承的 `RUA_HARNESS_*`，随后按命令行参数设置开关。新模式拒绝叠加原有任务笔记、脚本、评分表、仿真深度、Responses 或 Anthropic 消息格式。正式评测前应锁定同一套配置，不能按任务更改。

### 指令来源

默认只接收本局 `extra_info.detailed_instruction`。正式部署的 `deploy.agent.yml` 将 `official_detail_only` 固定为真，客户端与服务端分别过滤短指令。若详细说明中已经给出颜色顺序，任务卡会按原文列出。若缺少顺序，任务卡会标明缺失，不能根据布局或物体位置猜测。

单场本地诊断可额外传入 `--local-instruction`，须同时启用 `--managed-context`。此时同一帧的 `obs.instruction` 和详细说明分别发送，服务端把非空、非重复的短指令放在详细说明前。短指令缺失时仍可使用详细说明，缺少详细说明则中止。该选项仅用于开发，不可用于 Agent 赛道。见[官方任务规范](https://robodojo-benchmark.com/leaderboard/agent-rule#official-task-specification)。

## 一次模型请求

```mermaid
flowchart TD
    O[官方详细指令、RGB、相机标定和本体状态] --> W[按白名单过滤观测]
    W --> R[更新机器人状态、可见编号、任务进度和剩余回复次数]
    H[原始 Conversation 及附件] --> V[生成本次请求的消息副本]
    R --> V
    V --> P[检查调用和结果配对，滤去被拒的错误示例]
    P --> Q{预计输入超出预算？}
    Q -->|是| C[缩短旧工具输出，按完整轮归档]
    C --> B{保护内容能否放入？}
    B -->|否| S[记录 context_limit 并停止决策]
    B -->|是| G[发送给 Fast-RUA]
    Q -->|否| G
    G --> T[本地模型在当轮可用工具中选择一个并生成参数]
    T --> A{调用和参数通过检查？}
    A -->|否| F[记录拒绝原因并提示如何更正]
    F --> V
    A -->|是| E[执行并记录结果]
    E --> O
```

- [ContextManager](../harness/src/rua_harness/runtime/context_manager/manager.py) 每局新建。系统基本指令、当前官方任务说明和首帧固定。归档摘要只提供轮数与函数调用计数，近期执行反馈由 [RobotContext](../harness/src/rua_harness/runtime/context_manager/world_state.py) 独立记录。每轮最新状态还显示任务进度，以及包含本轮在内的剩余回复次数。该数值按模型回复计数，与机器人动作步数分开。模型生成的文字不能作为物体已移动或任务已完成的证据。
- [TokenBudget](../harness/src/rua_harness/runtime/context_manager/budget.py) 对文本、工具参数、视觉网格分别估计，按上一次实际输入用量修正。默认 32,768 减去 8,192 输出预留，输入软预算为 24,576。它是策略侧估算值，不能保证模型服务统计绝不越界。
- [history.py](../harness/src/rua_harness/runtime/context_manager/history.py) 处理图片数量和字节限制，再按整轮处理消息。默认优先保留最近 3 轮，空间不足时至少保留最新完整轮次。孤立的工具结果或缺失回复会阻止错误请求。
- 发给模型的副本会成对移除未注册工具、参数校验失败、整组拒绝的多工具请求和当前暂停且未执行的调用，合并同类提醒，省略无法解析的工具标签。有效操作的结果、实际执行失败、复查信息和附图仍按预算保留。归档计数排除未注册和当轮暂停的名称。同一回复的 XML 和结构化调用只给模型显示一次。清理不改写 `transcript.json`，Python 代码及输出见 `cells.jsonl`。写入消息前已有的超长工具文本限长和单轮图片上限仍然有效。
- RobotContext 使用当前观察序号和动作计数判断测量是否过期。过期坐标不写入最新状态块，仍可能在原始历史中看到。近期异常和疑似空抓按轮次合并。主机记录为每局独立，不能将历史轨迹当作下一局的示范。

## 模型直接调用的工具

启用 `--managed-context` 后，[函数接口](../harness/src/rua_harness/xpl/object_tools.py) 提供 13 项观察和操作工具，另有 `python` 和 `finish`。每轮只调用当轮清单中的一个工具。下表按参数名列出接口，方括号内为可省略的参数。[系统提示词](../harness/prompts/managed/01_control.md) 给出完整调用示例，模型根据实测编号选择对象、次序和恢复方式，可将选臂交给执行层。动作工具会拒绝过期且无法复测、身份不明或重复的源和目标。

机器人推理与离线样本生成都调用 [ContextManager.for_decision](../harness/src/rua_harness/runtime/context_manager/manager.py)。它先获取本轮工具及其参数，再筛选操作说明、示例和双臂提示。例如夹持未确认时隐藏 `place_object`，未完成整组搬运时隐藏 `finish` 的完成选项。聊天记录保留原始模板，下一轮可随状态恢复说明。优先使用结构化工具，保留 Python 用于计算和特殊操作。

编辑模板时，`<!-- when pick_object -->` 控制紧接着的一个段落，空行结束该段。条件可写成工具名、工具名加字段名或具体枚举值，如 `finish.status.complete`。空格分隔的多个条件满足任意一个即可。每个 XML 示例单独使用三级标题，发送前按当轮允许的手臂、物体编号和参数校验。

| 操作 | 用途 |
|---|---|
| `find_objects(text)` | 用名称定位目标并测量，返回物体编号和轮廓图 |
| `scan_scene([query])` | 让可移动的空手避开主相机视野，重新搜索并附上带编号的头部图像 |
| `measure_object(object_id[, features])` | 复测物体。可选 features 请求局部长轴、开口和估计误差 |
| `inspect_object(object_id[, arm][, features])` | 选择空闲手腕斜拍，随后复测 |
| `observe_scene([wait_steps])` | 默认读取本帧。显式等待 1 至 50 步，消耗实际预算 |
| `contact_move(target_id, arm, mode, direction, distance_m)` | 双手空闲且所选手张开。水平推移最多 30 毫米，向下按压 8 毫米，轻触 4 毫米。只报告手的实际运动 |
| `align_and_insert(destination_id, arm[, orientation])` | 持物手具有可靠源点云时，向观测到的槽位对齐、插入、松爪、撤回 |
| `pick_and_place(source_id, destination_id[, arm][, grasp_mode][, relation][, orientation])` | 复测支承物，规划抓取，搬运、补偿和撤离 |
| `pick_object(source_id[, arm][, destination_id][, grasp_mode][, lift_height_m][, relation][, orientation])` | 抓取和抬升，返回实际使用的手臂和夹爪抬升量。明确要求组成同一摞时，从首次抓取起必须传 destination_id |
| `verify_grasp(arm)` | 查看夹持估计和当前图像 |
| `place_object(arm[, destination_id][, relation][, orientation])` | 有活动夹持记录时才提供。按偏移放置，可省略编号复用预先测量的目标 |
| `verify_placement(destination_id[, needs_correction][, source_id][, relation])` | 查看图像并复测目标，稳定性由模型判断。仅在当轮提供该选项且已看到放置失败时传 `needs_correction=true` |
| `recover(arm, action[, confirm])` | `inspect` 检查手臂，`open` 张开空爪，`home` 让空手归位，`release_here` 在原地松手前需检查下方支承并传 `confirm=true` |
| `python(code[, motion])` | 运行一个代码单元，默认可观察、计算、预检路径和调用高层工具。无特殊动作时省略 `motion` |
| `finish(status, summary)` | 确认操作完成后用 `complete`。无法继续时用 `no_budget`、`stuck` 或 `keep_partial`。说明已核验的工作及遗留问题 |

`inspect_object`、`pick_object` 和 `pick_and_place` 省略 `arm` 时默认使用 `auto`，每次根据当前目标重新选臂。显式指定 `left` 或 `right` 时，执行层保留该选择，无法执行时返回原因。`verify_grasp`、`place_object` 和 `recover` 必须指定实际的左臂或右臂。Python 的 `robot.*` 方法仍按原签名传入明确的手臂名。

搬运优先使用 `pick_and_place`。需要单独检查抬升结果时，读取 `pick_object` 返回的 `arm`，用该臂调用 `verify_grasp`，确认持物后由同一只手执行 `place_object`。两种路径都要复查放置结果。选臂与抓法分别设置。`grasp_mode` 默认为 `auto`，对宽圆形物体仅在确认有开口时选择 `auto` 或 `rim`。

[任务约束](../harness/src/rua_harness/runtime/task_constraints.py)从公开英文说明段提取明确的相对抬升量、结束时是否需要持物及指定的颜色顺序，写入任务卡。颜色按原文顺序列出，方向以指令为准。要求排序却无法确定顺序时，提示模型说明信息不足，避免猜测。

`pick_object` 和 `robot.pick_object` 可传 `lift_height_m`，表示从抓取位置向上移动的最小距离，单位为米，须为有限正数。规划器取该值和指令下限中的较大值，为明确的下限多留 10 毫米，再检查整条路径。抬升不足时暂停并保留夹持记录。`gripper_lift_m` 记录夹爪位移，物体是否随动、是否滑落仍需看图核实。

### 当轮工具清单和纠错

本仓库单场和批量启动器在托管模式下启用[本地生成服务](../harness/services/managed_serve.py)。它按每次请求携带的工具清单，用[模型分词器](../harness/services/function_generation.py)构建合法工具标签的前缀树。生成开头只能选择当轮可用名称。无参数的工具会直接闭合，其他工具的参数由模型填写。工具暂停时，当轮系统提示移除对应调用示例，列出实际可选名称，恢复后再显示示例。每次生成至多 1,024 个 token，限制重复的 XML 闭合标签，完整调用结束后交还控制权。远程网关和普通基线不使用这套本地生成约束。

本地和远程托管请求均由[执行层](../harness/src/rua_harness/runtime/managed_actions.py)复核。一次回复含多个工具会整组拒绝。未完整生成时请求重发。名称或参数有误时，[纠错提示](../harness/src/rua_harness/runtime/tool_feedback.py)依据当轮工具定义指出可用标签、缺失字段或允许的值。例如收到 `robot(action="open")` 时，提示选择 `recover` 并补齐 `arm`，由模型决定是否以及对哪只手执行。通用标签 `function` 或 `functions` 只在 `find_objects` 和 `measure_object` 两项中匹配，唯一匹配且当轮可用才补全名称，并记录 `tool_name_resolved`。仅有 `object_id` 的通用标签不会触发手腕移动。位置突变或同一帧指向多个目标的编号需经 `find_objects` 再次确认。

[决策循环检测](../harness/src/rua_harness/runtime/decision_loop.py) 与双臂的抓空计数独立。重复无效操作或交替重复无进展时，系统会提示换策略，可暂停对应动作接口，仍保留观察和恢复。执行层同时检查暂停列表。异常中断观察时，系统会尽量补发当前画面，同一帧避免重复发送。恢复时上下文仅保留近期轮次、任务、初始图像和状态，原始记录不变。有效的新测量、检查或成功操作可以解除限制。

### Python 直接运动的适用范围

`robot.goto(..., dry_run=True)` 可预检路径。实际调用 `robot.goto` 或 `robot.gripper` 时，须在 `python` 工具中与 `code` 并列填写 `motion`。推或按用 `contact`，操作物体关节用 `articulation`，指定自由空间位置用 `free_space`。此声明仅对当前代码单元有效，由模型选择用途，仍受持物、抓空和路径检查约束。直接调用 `robot.home` 始终禁用。需要单臂归位或中途交棒时，可对空闲且已张开的手臂调用 `recover` 的 `action=home`。

### 工作中避让与结束前归位

[收尾条件解析](../harness/src/rua_harness/runtime/finish_requirements.py)只读取当局公开详细指令的说明段，区分最终归位、最终开爪、中途交棒和明确免归位。未知要求默认保留现场。策略不读取任务名称、评测器或下面的[逐项核对表](robodojo_finish_audit.md)。

工作中的扫描和放置后退让用于减少遮挡。最新轮廓都在已放置位置附近、无已知遮挡或测量缺失时，执行层会提示模型检查遗漏与稳定性，保留继续操作的选择。模型负责确认物体状态和操作进度。工具清单会在没有活动夹持记录时隐藏 `place_object`，执行层也会挡住空手放置。

有效的 `finish` 请求在评测连接关闭前交给[收尾管理器](../harness/src/rua_harness/runtime/completion.py)。达到回复轮次上限时，若本局确实移动过、连接仍有效且时间允许，也会检查一次最终姿态。不会在程序异常、连接断开或评测已结束后补发动作。

1. 只有指令明确要求的开爪或归位动作才会执行。若没有这两项要求，保持当前姿态和夹持状态。
2. 若有活动抓取、松爪中断、夹持不确定或读数异常，停止自动动作。若 `complete` 请求受阻，返回原因让模型处理。明确请求保留部分结果时，可以保持现场结束。
3. 确认双手空闲后按需开爪，逐臂[预检并返回各自开局姿态](../harness/src/rua_harness/xpl/return_home.py)。检查桌面、已测障碍、另一臂和已知步数余量。每次移动后重新读取状态，按 5 毫米和 2° 的执行容差复核，已到位的手臂不重复移动。
4. 查看 `events.jsonl` 中的 `final_open`、`final_return` 和 `final_posture`，以及 `result.json` 的 `final_posture`。其中 `posture_verified` 只表示姿态检查通过，`preserved` 表示按指令保留现场，`blocked` 记录阻止动作的原因，`episode_over` 表示评测器已终止本局。最终成绩以官方判定为准。

`robot.goto` 控制指垫中心与姿态，`grip` 是它的开度参数。独立开合使用 `robot.gripper(arm, opening)`。两种开度都只接受 0 至 1 或 `open`、`close`。抓取方式由高层工具的 `grasp_mode` 指定。

## 放置关系与工具选择

`pick_and_place`、预先提供目的地的 `pick_object` 和 `place_object` 共享空间关系参数。默认 `on` 和 `orientation=auto` 沿用普通顶面复测、偏移补偿与放置。其余关系以当前观测建立候选，由执行层计算坐标。提供 `orientation` 时可选 `auto`、`preserve`（保持原旋转）、`upright`（约束已竖直物体的倾转）或 `align`（按可测长轴对齐）。无法证实的朝向或接合会停止操作。

| relation | 含义与限制 |
|---|---|
| `on` | 放到目标顶面。默认路径保留原抓取角度 |
| `aligned` | 对齐两个可测长轴后放到顶面，检查底部覆盖 |
| `inside` | 由可见开口、内壁和底面确定可放置范围 |
| `slot` | 向上开口的槽或孔，复核方向、插入深度和外轮廓 |
| `beside` | 在目标旁寻找有桌面观测支持的空位，拒绝被遮挡区域 |
| `hang` | 实验功能，只有显式启用 AnyPlace 时允许计划。需要观测到闭合孔与有支撑的近水平突出杆 |

```mermaid
flowchart TD
    A[模型选择源、接收物和空间关系] --> B[单独测量接收物和源物体]
    B --> C[生成满足关系的几何候选]
    B --> D[可选 AnyPlace 预测相对位姿]
    C --> E[几何误差、夹指净空与 X5 逆解联合预检]
    D --> E
    E --> F{存在相容的抓取与放置组合}
    F -->|否| G[保留现状并返回原因]
    F -->|是| H[抓取后依据实测夹持姿态重新规划]
    H --> I[受控转动、接近与分段进给]
    I --> J{负载和位姿符合预期}
    J -->|否| G
    J -->|是| K[松爪、撤回并获取新观察]
    K --> L[验证空间关系并更新当局记忆]
```

- [抓取与放置联合规划](../harness/src/rua_harness/xpl/placement.py)最多检查 6 个已通过抓取预检的候选。源点云与接收物点云须使用相同世界坐标系。用物体的相对变换左乘抓取时的实测指垫中心位姿。模型只提供额外候选，不能替代可达性、手指净空与放置深度判断。完整点云不写入提示词。
- [局部支承面](../harness/src/rua_harness/xpl/source_support.py)需要同帧证据，未知高度单独不能授权抓取。具名支承链逐层复测。未具名支承仅在唯一矩形桌面底座通过双视角轮廓拟合与源物体底面复核时接受。硬性桌面检查保留。
- 对竖直插入，源和目标估计误差之和另加 2 毫米余量。余量超过当前 X5 的 6.5 毫米释放净空时，在闭爪前拒绝组合动作。没有可见底面或误差过大时不可把目标外轮廓当作通孔。最后的进给按每段最多 5 毫米执行。状态或跟踪误差异常时停止，不自动松爪。
- 不启用 AnyPlace 仍可进行几何放置和向上开口的插入。接收物的姿态和物体的刚性夹持必须在操作中成立。遮挡、滑移和接触力不可由这些几何检查完全确定。未配置深度推理时，原始普通顶面放置仍可用，依赖点云的操作会明确报告证据不足。配置见 [AnyPlace 说明](anyplace_worker.md)。
- [当局记忆](../harness/src/rua_harness/runtime/context_manager/scene_memory.py)在当前帧区分持物、意图和已证实的空间关系，保留有限的首末位置、遮挡和事件顺序。丢失观测后降为历史记录。持续持物不重置停滞计数。两次重复同一夹持反馈可使该手确认动作暂停两轮，仍保留恢复通道。
- `verify_placement` 的 `relation_verified` 为 `true`、`false` 或 `null`，分别表示当前观测到关系成立、存在反证、证据不足。单帧通过后仍需检查稳定性。首次松手结果为 `released_unverified`。

## 主相机全局扫描

托管模式的 Python 接口 `robot.scan_scene()` 和模型的 `scan_scene` 函数共享本局的搜索记录。明确传入 `robot.scan_scene("part")` 时只查这个名词，省略时复用最近四个不同的搜索词。没有记录时尝试通用词 `object`，可能漏掉物体，必要时换成具体名词再次搜索。模型自行选择何时扫描。只需要看图、无需运动时，使用 `observe_scene()` 或 Python 的 `robot.look()`。

[扫描工具](../harness/src/rua_harness/xpl/scene_scan.py) 检查主相机中的手指投影。已定位到遮挡臂时只处理该臂，否则逐臂评估。它从 X5 开局关节角推算向外抬起的候选姿态，要求预测手指离开画面且手臂投影面积下降。每次移动前先检查张开状态、夹持记录、直线路径、桌面间隙、碰撞警告和步数余量。工具不会开合夹爪。无可用路径、正在持物或状态不明的手臂会留在原位。驱动完成稳定等待后，如有一帧相机延迟且步数允许，再保持一帧。

扫描从头部 RGB 图像重新分割，使用可用视角测量。结果中的 `visible_ids` 和 `objects` 只列出本次搜索中有当前头部轮廓、编号明确且未被夹持的目标。检查 `moved_arms`、`skipped_arms` 和 `fingers_in_view` 可了解避让结果，手臂底座仍可能在画面内。单视角测量会提示高度不确定，可用 `inspect_object` 斜拍复核。即使搜索无结果，也会附上头图。重复无进展的扫描会触发暂停，仍可使用其他观察工具。运行记录见 `events.jsonl` 中的 `scan_scene`。

## 物体编号、场景刷新与任务进度

[场景记忆](../harness/src/rua_harness/vision/scene.py) 用当前轮廓与三维投影的重叠程度、可用的 Lab 颜色和固定头部相机的历史轮廓匹配编号。搬运后按估计的新位置寻找物体。写回旧编号前，先核对水平位置，允许的偏差取 15 毫米与原物体水平长边一半中的较大值。如果跨相机匹配偏离过远，但头部轮廓仍吻合，可以结合旧高度做单视角定位，供下一次观察使用。位置仍不符时保留原记录，要求重新识别。

在有支承编号的放置中，确认松爪后先抬升并拍照。若双手均确认空闲、刚松爪的手已充分张开且到达撤离位置，手指仍在头部画面内，[空手退让](../harness/src/rua_harness/xpl/scene_scan.py) 会尝试让这只手向外避开视野。它沿用扫描的路径预检，并检查转动中的夹爪能否保持释放区上方的净空。没有安全路径就跳过，不会重复放置。就地应急松手不会触发此动作。退让结果见 `post_release_clearance.status`。

确认松爪后，[场景复查](../harness/src/rua_harness/xpl/scene_review.py) 暂停使用原来的源和目标编号，用本局最近最多四个不同的搜索词从头部画面重新识别。只有当帧测得、编号明确且未被夹持的物体才进入可见列表。工具通过 `fresh_scene` 字段返回全部可见编号 `visible_ids`、估计释放位置附近的编号 `near_release` 和其他位置的编号 `elsewhere`。调用报错时，刷新结果附在错误信息的 `Fresh scene` 段中。释放位置由指垫位置和夹持偏移估算。

[TaskProgressManager](../harness/src/rua_harness/runtime/context_manager/task_progress.py) 保留本局最近四次确认松爪的记录。即使后续撤离中断，已发生的释放仍会记录。历史编号只用于回顾，下一步依据当前测量。

- 通常，最近一次放置有支承编号且释放位置附近只看到一个明确轮廓时，列出该轮廓的当前 `destination_id` 和顶部高度。轮廓合并后编号可能变化。单组任务还会核对已选支承与当前轮廓的对应关系。
- 对当前支承成功调用 `verify_placement` 后标记为已复测。松爪、位置接近和复测都不能证明物体已经稳定，还需结合画面判断。
- 另列出最近各释放位置之外的独立可见物体及左右方位。模型根据任务判断哪些还需处理。过期、被夹持、身份不明的物体不列为候选。

同一帧最近三次 `measure_object` 中，只要有两次失败或重复读取已测编号，就触发重新识别。交替查询无效编号也会计入。只有重新找到所请求的编号、双手均确认空闲且夹爪张开时，才可换一个方位斜拍该目标。开局及每次释放后各有一次自动斜拍机会。目标仍不可见时，系统不会转去观察其他物体。如果一个手臂的投影遮挡了该物体此前头部轮廓的一半以上，复查结果会附上 `occlusion`，列出目标编号和遮挡臂。空手可移动时优先建议 `scan_scene`，仍有遮挡可换词搜索或用空闲手腕斜拍。持物情况不明时先检查负载和画面。遮挡判断只对当前帧有效。

刷新后暂停该帧的 `measure_object`。观测序号变化会解除这一限制。其余暂停条件独立生效。

### 单组任务如何记住剩余物体

当公开指令明确要求把物体合成同一摞或同一组时，[ObjectMemory](../harness/src/rua_harness/runtime/context_manager/object_memory.py) 根据本局测得的水平位置和尺寸关联跨帧观测。内部跟踪记录与工具使用的当帧编号分开。释放后先记录预期组合，再检查现场。轮廓重叠、编号相同或成功松爪都不能单独证明堆叠稳定。普通搬移、拆分和多组任务保留原有选择方式。

| 观察到的情况 | 当轮可做的操作 |
|---|---|
| 放置区出现多个轮廓 | 这些轮廓不再作为独立抓取源。支承不明确时用 `verify_placement` 复测所选轮廓 |
| 还有独立物体 | `pick_object` 和 `pick_and_place` 都要传当轮允许的源和支承编号。唯一源明显偏向一侧时，优先提供 `auto` 和同侧手臂 |
| 路径失败或腕部局部画面缺少目标 | 保留待搬运物体。可换臂重试。缺少可用的源或支承时暂停抓取，用 `find_objects` 重新识别 |
| 画面显示放置偏移，需要调整 | 对当前支承调用 `verify_placement` 并传 `needs_correction=true`，复测成功后重新选择操作对象 |

执行层会在运动前再次核对工具参数。单组限制生效或刚释放还未刷新时，抓放、腕部移动和开合要走当轮列出的物体工具，不能通过 Python 中保存的旧对象继续操作。已知还有独立物体时，局部画面中只看见支承也不能申报 `complete`。

复测失败后，保留最后一次可靠测量作为搜索和保守避障的参考。上下文只显示大致方位、附近的参照物和可靠的历史颜色。旧坐标不能作为抓放目标。重新搜索发现新编号时，只有位置唯一对应、没有明显颜色冲突，并以该新编号完成了相应搬运，才会把旧编号从收尾待办中排除。旧编号仍受运动检查约束。遮挡期间同色同形物体发生互换时，空间关联可能失效。

单组任务的 `finish(status=complete)` 需要最后一次释放后的新画面、完整搜索、空手、无独立待办、数量满足已知要求，以及当帧的 `verify_placement`。滑落、夹持、复查失败或画面更新都会使旧复核失效。复核后可以结束、重新观察，或通过 `needs_correction=true` 重新操作。明确指定上下方向和颜色列表时，系统用抓取前主摄轮廓内的高饱和单色检查搬运顺序。颜色不确定时不作推断，颜色一致也不能证明放稳。指令要求色序却没有给出可解析的顺序时，保留部分完成选项。

复现方法见[独立遮挡与恢复实验](../harness/experiments/recovery_scene/README.md)。

### 避免反复观察和抓取

同一编号或所有共同视角证实为同一轮廓的抓取物和目标，在运动前直接拒绝。不同层即使共享水平中心，也不会只凭中心合并。两种抓取工具共享重试记录。同一方案在最近六轮中失败两次，暂时停止原样重试，仍可换臂、换抓法或重新观察。

没有活动抓取、当前可见至少两个物体且有独立候选时，工具清单优先列出搬运和抓取。模型依据任务决定是否搬运以及选择哪些编号。持物时优先列出夹持检查、放置和恢复。

[ObservationWindow](../harness/src/rua_harness/runtime/decision_loop.py) 结合当前可见编号与操作进展判断是否反复观察。仅切换相机帧不会清空测量记录。确认支承已复测，或持续观察未发现新编号时，可短暂暂停 `measure_object` 和 `scan_scene`。若连续三次用 `observe_scene` 查看同一帧，则暂时隐藏该工具，换帧后恢复。限制最多持续两次后续决策，仍保留搜索、核验和恢复工具。发现新编号、抓取、放置或恢复会重新计数。持物、检测到遮挡、可见编号不足两个或调用出错时，解除这项限制。

[ProgressGuard](../harness/src/rua_harness/runtime/context_manager/progress_guard.py) 从首次抓取前就跨工具检查进展。新物体、新视角提供的有效测量、首次复查或抓放状态变化都可重置计数。仅换帧或给原位置的同一物体更换编号不算新发现。连续 3 次无进展会提示换策略，从第 4 次起可暂停重复的观察或抓取。斜拍按对象和手臂区分，抓取还区分抓法、支承和抬升量。Python 调用也受检查。连续 12 次无进展、无活动夹持、双手确认空闲且无需交棒时，以 `keep_partial` 结束决策，记录 `no_progress`。本局动作步数未增加时不触发归位。计数见 `decision.stalled`，单位为决策轮次。

复查时可在 `events.jsonl` 中查看 `scene_refresh` 的触发原因、观测序号和三组编号。`group_progress` 记录可选源、支承轮廓、选定目标、复查状态、剩余工作和连续无进展次数。搜索或观察失败分别记录为 `refresh_search_failed`、`refresh_view_failed`。重复观察导致的临时暂停见 `decision.observation_pause`，暂停的工具名见 `decision.paused`。针对特定物体和手臂的拒绝原因见 `decision.error`。

## 搜索补检与单腕测量

托管 RGB 模式下，文字搜索没有有效候选时，[SAM3 补检](../harness/src/rua_harness/vision/sam_recovery.py)使用同一张画面的四个重叠区域，保持原搜索词和 0.25 分数门槛。补检会去除截断、相互冲突或明显落在机械臂上的轮廓，再把通过的像素映射回原图。同一帧按相机和搜索词缓存补检结果，最多八组，换帧失效。明确指定主摄和一个手腕测量时，常规文字与投影点均无法匹配才对另一幅图补检，候选仍需通过跨相机匹配。点选和桌面标定不使用裁剪。

[Scene](../harness/src/rua_harness/vision/scene.py) 会检查两路观测的时间、物体身份、携带记录与支撑面。对于放在桌上的静止目标，[单腕精修](../harness/src/rua_harness/vision/oblique_fit.py)使用主摄与一只斜拍手腕的轮廓，拟合外部尺寸，再投影回两张原图核对。通过后同时更新测量结果和物体记忆，沿用原来的不确定度。无法可靠拟合时沿用原外壳，两个有效侧视轮廓对高度有严重分歧时要求重新观察，避免错误高度写入记忆。内部孔位、容器内底和已放置物体的支撑高度仍由原有流程处理。

日志中的 `sam3_recovery` 记录补检耗时与结果数，`oblique_refined` 记录精修前后的水平位移和顶高变化，`oblique_height_conflict` 记录被拒绝的两路高度。显式换方位观察成功后，该手臂下一次抓取会优先从新方位开始。模型工具清单不变。[独立物理验证说明](../harness/experiments/solo_physics/README.md)列出了验证范围和运行方法。

## 腕部侧上方观察

模型可用 `inspect_object` 单独观察。允许 Python 运动时也可调用 `robot.side_view(arm, obj)`，传入空闲手臂和当前测量对象或 Mask。工具移动后附上腕部与头部图像，返回镜头角度、水平偏移及两路视线夹角。随后用 `robot.measure(obj)` 更新原先的 Thing。普通测量的观察建议和 `robot.rim_pick` 共用这一策略。抓取工具会自行复测，无需提前调用一次侧拍。

[斜视规划](../harness/src/rua_harness/xpl/oblique.py) 从目标上沿反推相机与夹爪位置。X5 在 roll 为 0° 时，夹爪 pitch 为 60° 会让腕部镜头竖直向下。规划优先让镜头偏离竖直方向 35°，按目标尺寸调节距离，并尝试左右不同方位。35° 不可达时依次尝试 45°、30°。观察角度和实际夹取倾角分别计算。镜头光轴与镜头到目标的连线都要偏离竖直方向 25° 至 50°，镜头的水平偏移至少为估测半径加 15 毫米。检查两路视线夹角与上沿在画面中的余量。没有可达侧位就停止，不退回正上方。移动后按该帧对应的相机位姿复核。

直达斜拍位的路径都不可用时，若双手确认空闲、无活动抓取且所选臂尚未归位，规划器会先预测该臂从开局姿态能否到达原目标的斜拍位。若有可行候选，再检查并执行该臂的归位路径。到位后按实际关节状态重新预检斜拍，遇到碰撞警告或没有可行候选就停止。每次观察最多尝试一次这种中途归位。`wrist_view_recovery` 记录尝试，实际拍摄角度见 `wrist_view`。中途归位不会替代任务结束时的双臂检查。

单独调用 `goto` 时，对当前步骤已测量的对象另有一道保护。空手张开、镜头位于物体投影内且高出顶部至少 15 厘米、光轴和目标视线都接近竖直时，拒绝悬停并提示使用 `side_view`。此检查针对观察终点。低位接近、搬运、接触和未测量的物体不在此判断范围内。

## 自动选臂与夹持状态

使用 `arm=auto` 时，[ArmSelector](../harness/src/rua_harness/xpl/arm_selector.py) 先检查当前测量、两臂间距、关节状态和夹爪反馈，只考虑确认空闲且张开的手臂。抓取时还会排除达到重试限制的手臂，初筛源和支承的可达范围。它用逆运动学预估支承和源物体的斜拍视角，检查抽样路径上的桌面和双臂间隙，优先选择能预检通过更多视角的手臂，再考虑到源、支承的距离和手臂当前位置。选臂本身不会移动机器人。视角预检只用于排序，执行时仍需完整规划。日志 `arm_selected` 记录所选手臂、候选情况和未确认的视角数。

4B 选择源物体、支承对象、抓取方式和操作顺序。对已确认有开口的圆形容器，可用 `pick_and_place` 并指定 `grasp_mode="rim"`。小型可对夹物体可以选 `"pinch"`。[抓取规划器](../harness/src/rua_harness/xpl/grasp_planner.py) 在 `"auto"` 下按测得的外形和夹爪开距选择初始策略，圆形采用较大直径估计，其余采用短边，仍需通过复测和运动检查。仅凭宽度无法确认开口。

```mermaid
flowchart TD
    A[4B 选择源物体和支承对象] --> S[自动选臂或使用明确指定的手臂]
    S --> B[空手斜拍支承对象]
    B --> C[头部和手腕双视角复测中心及顶部]
    C --> D{复测源物体后能否完成抓取和搬运}
    D -->|否| X[保持空手，带上放置目标重新选臂或复测]
    X --> S
    D -->|是| E[抓取、记录实际夹持偏移并抬升]
    E --> J{复核当前关节到放置和撤回的路径}
    J -->|不通| K[保持夹持，检查目标和可达范围]
    J -->|通过| F[补偿偏移后放置并撤离]
    F --> H[满足条件时让刚松爪的手避开画面]
    H --> I[重新识别支承和独立物体，更新进度]
    I --> G[4B 复查稳定性并决定下一步]
    G -->|继续搬运| A
```

每次抓取传入目标 Thing 或当前 Mask 时，[支承复测](../harness/src/rua_harness/xpl/support.py) 用 Visual Hull 估计当前可见轮廓的水平中心和顶部。继续叠放时要选中包含新顶层的目标。双视角不足、身份不明或误差过大时暂停。直接传 xyz 表示期望的物体底面中心，会跳过复测。分步操作时，`robot.place(arm)` 沿用本次抓取前的测量，持物后另传目标对象只使用当前视角，避免移动持物手腕去拍照。另一只手在同一区域放下物体后，已有目标高度失效，需要重新指定目标。

[夹持状态管理器](../harness/src/rua_harness/xpl/grasp_state.py) 按手臂保存偏移和目标，ContextManager 每轮提供状态和操作提示。持物手的普通移动、回位和开合会被拦截，仍可观察或模拟检查路径。若释放未确认，先检查夹爪和下方支承，确定可就地松手后才能调用 `robot.release_here(arm, confirm=True)`。释放后仍需观察物体是否稳定。

明确要求组成同一摞或同一组时，结构化工具和 Python 抓取入口都要求给出放置目标。第一次释放前仍由模型选择支承。对已知放置目标且因路径不可达而失败的搬运，重试同一物体时不能通过省略目标跳过预检。此时 `arm=auto` 优先考虑未在这对起点和终点上失败的空闲手臂，仍需通过运动预检。显式选臂保持原选择。独立抓取和终局持物任务仍可单独抬升。

普通顶面放置会结合实测腕姿、当前关节及夹持偏移，沿同一条关节路径检查必要的抬升、横移、下降和松爪后撤回。任一段不可行，工具会在首次移动前拒绝放置并保留夹持状态。该检查不能保证接触后物体不会滑动，仍需要复查。

视角不一致时，重试会优先换一个斜拍方位。同一手臂对相同物体、支承、抓法和有效抬升量连续两次因同类原因失败，第三次相同请求会在运动前暂停。可重新侧拍、换手或重选目标。

### 手动闭爪前检查及抓空后的限制

[几何检查](../harness/src/rua_harness/xpl/grasp_validator.py) 在手动闭爪前检查最近一秒内的可靠双视角测量。宽圆形轮廓的近垂直中心抓点若连完全张开的手指都无法跨过外缘，执行层会拒绝闭爪。缺少可靠观测时，这道检查不能排除抓空。高层边沿抓取另按拟合口沿检查实际抓点和夹持深度。

[动态工具管理器](../harness/src/rua_harness/xpl/dynamic_tools.py) 在本局内按手臂分别记录最近 16 组抓空位姿。每轮系统提示优先推荐适用的组合工具，仍保留手动推移、路径预检和异常恢复。手动夹持没有自动计算的偏移，需检查负载后手动操作。

只有执行闭爪且反馈明确为空才记一次。两次相似抓空后，第三次相似闭爪会在执行前被拒绝，包括带闭爪的 `goto`。单独的接近移动仍可执行并消耗步数。比较位置时默认容差 8 毫米，有邻近物体测量时按短边的 10% 调整到 4 至 12 毫米。姿态容差 12°，允许对称夹指互换，闭合前的归一化开度容差为 0.12。

可以换抓点、换角度、换手或改用高层工具。相同目标的新双视角测量在误差估计不超过 8 毫米且中心移动超过 16 毫米时清除关联记录。仅重复查看不会解锁。确认夹住后清空该手的旧抓空记录。这些阈值是工程初值，尚未通过任务成功率验证。

## 普通外夹如何选择位姿

`pinch` 用头部和斜拍手腕的当前轮廓复测独立放在桌上的物体。确认身份、支承、尺寸、误差和开距后，[规划器](../harness/src/rua_harness/motion/pinch.py) 按下图处理。观察角度和夹爪接近方向独立选择。

```mermaid
flowchart TD
    A[双视角复测通过] --> B[几何候选 · 垂直、斜向、水平侧夹]
    A -->|已配置深度模型| C[同帧腕部 RGB 与掩码 → DA3 目标和背景点云]
    C --> D[GraspGenX 生成位姿并初筛]
    B --> E[验证双侧接触、开度、指根和桌面净空]
    D --> E
    E --> F[按接触质量、置信度和姿态变化排序]
    C -->|有效背景| G
    F --> G[检查接近和闭爪空间，再做原有运动预检]
    G -->|首个可行解| H[移动至抓点并以实际位姿复查接触]
    G -->|无解| I[停止并返回原因]
    H -->|不通过| I
    H -->|通过| J[闭爪并确认夹持，再抬升和复查]
```

[双侧接触检查](../harness/src/rua_harness/motion/pinch_contact.py) 将物体近似为直立盒体或圆柱体，按 X5 两块指垫工作面的形状计算它们在物体两侧能同时覆盖的高度。扣除误差后至少要有半块指垫长，即 7.5 毫米。夹爪最低处距桌面须留出 2 毫米净空、2 毫米定位容差和本次测量误差。物体总高度不再受原先约 34.5 毫米的统一限制，过薄、过宽或倾斜过大的候选仍会被拒绝。接触重叠量不能证明摩擦力足够。

[外夹候选生成](../harness/src/rua_harness/vision/pinch_proposals.py) 使用同帧目标和背景点云。背景硬拦截当前默认关闭。GraspGenX 仍使用背景风险排序，几何与模型候选仍需通过桌面、夹持接触和运动路径预检。模型未配置或推理失败时可继续几何规划。过期测量须先重测。

设置 `RUA_GRASP_BACKGROUND_COLLISION=1` 后重新启动，可恢复 GraspGenX 候选的占用筛选和手部接近及闭爪的背景扫掠拦截。设置为 `0` 可再次关闭。边沿抓取的辅助评分和放置检查由各自的流程处理。日志 `pinch_graspgenx` 中的 `background_collision_enabled` 记录开关状态，`background_occupied` 记录背景占用的候选数。冻结部署时清单会记录开关，切换后需要生成新清单。

点云只检查接近和闭爪。抬升、搬运、放置和撤离沿用原有的逆运动学、桌面和双臂间距预检。搬运途中的障碍物仍可能被漏检。

## 边沿抓取如何确定深度

模型可以对当前 RGB 观测中的直立开口容器调用 `robot.rim_pick(arm, source, destination)`。参数是手臂、源物体和可选的目标支承位置。目标可以是测量对象或者期望底面中心的世界坐标。模型观察抬升结果后再决定是否调用 `robot.place(arm, destination)`。两项工具都不负责选择对象、操作顺序或判定任务完成。

[腕部复测](../harness/src/rua_harness/xpl/rim_vision.py) 在移动后重取头部和手腕两个斜视角。外壁和底部也会出现在轮廓中。[双视角拟合](../harness/src/rua_harness/xpl/rim_fit.py) 选用两张图上由上沿形成的可见轮廓，联合求解中心、半径和高度，再与两路实际轮廓核对。裁边严重、视角不一致、过期 Mask 将触发拒绝。适用前提是开口近似水平圆形、下部半径不超过口沿、源物体位于桌上且内部有足够的空隙。

[运动规划](../harness/src/rua_harness/motion/rim.py) 按手指倾角、全开宽度与实际抓点几何计算深度。设 H 为容器上沿距桌面的高度，θ 为手指偏离竖直方向的角度。X5 张开后，最低指尖在抓点下方约 13 cos θ + 48.5 sin θ 毫米。下探量取以下两项的较小值。

- H 减去指尖下伸量，再留 12 毫米覆盖底厚和测量误差。
- 指根至抓点的轴向距离投影，再留 10 毫米让较宽的指根避开上沿。

[几何检查](../harness/src/rua_harness/motion/grasp_geometry.py) 用指垫工作面最浅边缘低于上沿的距离估算有效深度。X5 指垫长 15 毫米。规划要求有效深度至少达到一块指垫长度，在几何允许时偏好接近两块指垫的深度。根据估测外撇角及其一半生成候选。若两者均无法满足净空和深度要求，继续尝试四分之一外撇角和竖直夹取。夹爪姿态变化时，夹持中心仍按估测的容器外壁位置计算。这个估计假设夹爪闭合在薄壁上，实际接触面积、摩擦和滑移需要另行验证。

桌面高度使用当前机器人标定的 `rig.table_z`。检查 X5 法兰、腕部相机、手指开闭两端的几何包络及保守的指尖边界。夹爪最低点距桌面不足 2 毫米的姿态会被排除，即使相机未拍到该处桌面。12 毫米的指尖预留量用于规划下探深度，2 毫米是独立的硬性净空下限。还会复核逆运动学路径和发送前的关节采样点。采样无法证明连续轨迹完全无碰撞。

[执行层](../harness/src/rua_harness/xpl/manipulation.py) 在闭合前复核实测夹爪姿态，闭合后重新读取夹爪位置并记录抓点到支承中心的偏移。夹持不明时暂停并附图。动作仍由原运动驱动逐步交给官方环境。独立夹爪净空检查应用于 `rim_pick` 和配套的 `place`，默认基线保持原有行为。

## DA3 与 GraspGenX 配置和日志

在 `--managed-context` 下，启动脚本从 `runtime/graspgenx-root.txt` 读取本机外部安装根目录。该文件只含一行路径，不进入版本库。可以显式设置 `RUA_GRASPGENX_ROOT` 覆盖它，设为空字符串可关闭 GraspGenX。单独设置了 `RUA_DA3_ROOT` 时，普通外夹仍会尝试获取深度和背景。单独部署时直接传入环境变量。

- GraspGenX 需要 `1_models/GraspGenX/release/{gen,dis}`、`5_references/GraspGenX`、X5 夹爪描述和 `2_harness/rgb_agent/grasp/{generator,scene}.py`。详见[推理入口](../harness/src/rua_harness/vision/wrist_graspgen.py)。
- DA3 默认复用该根目录，需要 `1_models/DA3-BASE/model.safetensors`、`5_references/Depth-Anything-3/src` 和 `.venv-da3`。可用 `RUA_DA3_ROOT` 和 `RUA_DA3_PYTHON` 分别指定安装目录及解释器。两个推理进程均在本机运行，需匹配 Python 3.11 和 CUDA 依赖。仓库不含这些外部权重和环境。

`pinch` 使用复测源物体时的手腕帧和目标掩码，`rim_pick` 使用拟合上沿时的手腕帧和目标掩码。[DA3](../harness/src/rua_harness/vision/wrist_depth.py) 从本帧 RGB 预测相对深度，[点云模块](../harness/src/rua_harness/vision/cloud.py) 用可见桌面和相机标定确定尺度。目标和背景均剔除机器人自身。背景保留其他可见物体，并排除整个目标轮廓。仅桌面像素参与尺度估算。未观测部分保持为空。

普通外夹的 `pinch_graspgenx` 记录输入点数、模型生成数量和初筛结果。拒绝原因可能重叠。`pinch_candidates` 记录各来源的候选数、拒绝原因和最终选择，路径检查在首个可行解处停止。`pinch_plan` 和 `pinch_contact` 分别记录规划值和闭爪前的实测估计，`pad_overlap_m` 表示双侧共同接触高度。

### 边沿抓取的背景评分

[评分函数](../harness/src/rua_harness/vision/rim_score.py) 把目标和背景分别传给生成器。背景扫掠有占用或桌面净空不够的提议不能投票。其余提议按置信度、与可行接触点的距离、方向和有效深度加权。有效深度达到指垫长度时，模型提议的深度权重达到 1。规划器使用投票对可行接触点排序，最后执行的姿态可以与模型提议不同。背景扫掠针对模型提议，不能保证最后的整条运动路径避开所有物体。

未配置时跳过模型。掩码失效、桌面不足、留出区域的高度误差中位数超过一块指垫长度、依赖缺失或超时时记录 `unavailable`，回到独立几何规划，不用空背景代替本次观测。几何检查始终生效。日志 `rim_graspgenx` 中的 `estimated_points` 和 `background_points` 是实际输入点数，`table_only_rejected` 是背景无占用但净空不够的数量。仅 `status=scored` 表示有匹配投票。最终规划的净空和有效深度见 `rim_plan`，闭爪前实测估算值见 `rim_contact`。

## 复核与评测边界

合成测试覆盖[换帧重识别、工具限制与纠错](../harness/tests/test_group_transfers.py)、[跨工具无进展检测](../harness/tests/test_progress_guard.py)和[斜拍路径恢复](../harness/tests/test_wrist_recovery.py)。这些测试无需模型或仿真环境，不能据此推断实测任务成功率。运行完整测试集时使用以下命令。

```bash
cd 0_Fast-RUA/harness
PYTHONPATH=src .venvs/robodojo-policy/bin/python -m pytest -q tests
```

本机已安装权重并配置好根目录文件时，可从仓库根目录运行[离线外夹检查](../harness/scripts/smoke_exterior_grasp.py)。脚本用合成 RGB、已知掩码和物体尺寸运行 DA3、GraspGenX 与 X5 运动预检。终端会打印输出目录，内含 `synthetic.png` 和 `report.json`。这项检查不执行闭爪，也不启动仿真。

```bash
cd 0_Fast-RUA/harness
RUA_GRASPGENX_ROOT="$(cat ../../runtime/graspgenx-root.txt)" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  .venvs/robodojo-policy/bin/python -B scripts/smoke_exterior_grasp.py
```

在 `events.jsonl` 中查看 `context.available_tools` 可核对当轮实际发送的工具清单。`context.task_progress` 和 `context.replies_left` 分别记录提供给模型的任务进度和剩余回复次数。同一事件还记录输入预算、发送的图片编号和归档轮次。实际 token 用量见 `reply.usage`。`object_tool` 记录结构化参数，`decision` 记录错误和被暂停的动作。rim_observation、rim_plan、rim_contact 和 place 分别记录观测、规划、接触估计和释放。闭爪间距与夹持中心低于上沿的距离是两个不同的量。结果以评测器 _result.json 为准。

按 [RoboDojo Agent 赛道规则](https://robodojo-benchmark.com/leaderboard/agent-rule) 和 [评测协议](https://robodojo-benchmark.com/leaderboard/protocol?lang=zh)，只允许当前回合内的闭环调整。公开或本地布局产生的成绩、动作和失败记录都不能用于迭代修改策略或选择版本。默认与正式部署模式仅接收官方 detailed_instruction，其他指令跨任务固定。模型侧无布局、任务编号、评分接口和内部步数上限。终局记录与决策输入隔离。提前结束决策时以普通保持动作交由环境自然结束。

本地检查不能替代官方线上评测、隐藏布局验证和材料审核。基础模型、继承的运动控制及感知组件和可选外部生成器仍需单独核验训练与开发来源。公开提交前需提供完整的源码、模型与数据来源、冻结设置、开发和评测记录，按官方要求审核。
