# RoboDojo 的收尾要求与成功判定

**本地 54 项任务中，45 项要求结束前双爪全开、双臂回到初始姿态，9 项免最终归位。** 工作中把空臂移出主相机视野可以改善观察。避让位置与起始位姿可能相差很大，收尾时要单独确认。

本表核对了[动态任务加载器](../../3_benchmark/RoboDojo/task/RoboDojo/task_registry.py#L10)对应的 54 个同名任务类、配置、详细指令和成功判定。随机变体单独计数。这里统计本地源码中的任务定义，每局的物体和布局由当局决定。

| 本地任务定义 | 数量 | 最终双臂归位 | 免最终归位 |
|---|---:|---:|---:|
| 基础任务 | 42 | 34 | 8 |
| 带 `_random` 后缀的变体 | 12 | 11 | 1 |
| 合计 | 54 | 45 | 9 |

## 何时避让，何时归位

```mermaid
flowchart TD
    A[读取当局详细指令和当前阶段] --> B{仍有操作待完成吗}
    B -->|是| C[按阶段要求操作或交棒等待]
    C --> D[允许移动且确有遮挡时让空臂安全避让]
    D --> A
    B -->|否| E{物体位置、姿态和稳定性符合指令吗}
    E -->|否| A
    E -->|是| F{最终要求双臂归位吗}
    F -->|是| G[确认可安全释放，双爪全开并回到各自起始位姿]
    F -->|否| H[按指令保持夹持、举篮、插入或松爪状态]
    G --> I[检查最终状态后再结束]
    H --> I
```

## 如何理解“完成”

- **先看当局详细指令。** 47 项要求最终双爪全开，其中 45 项同时要求归位，另两项是杠牌和井字棋。其余 7 项中有任务要求继续持物或维持插入状态，自动松爪或回位可能破坏目标。
- **归位看实际末端位姿。** [默认容差](../../3_benchmark/RoboDojo/env/reward_manager/reward_manager.py#L974)对 45 项最终归位检查都适用。[实际计算](../../3_benchmark/RoboDojo/env/reward_manager/func_parser.py#L2677)逐一检查类型为 `target` 的机械臂。相对该臂的[初始末端位姿](../../3_benchmark/RoboDojo/env/reward_manager/func_parser.py#L89)，[环境坐标](../../3_benchmark/RoboDojo/env/robot_manager/robot_manager.py#L131)的 x、y、z 各轴绝对偏差均须 ≤ 0.15 米，姿态旋转差须 ≤ 20°。手指开度由[另一项检查](../../3_benchmark/RoboDojo/env/reward_manager/func_parser.py#L2569)单独读取双侧实际反馈并按量程归一化。
- **操作顺序也会影响结果。** 普通[阶段判定](../../3_benchmark/RoboDojo/env/reward_manager/reward_manager.py#L423)每步只检查当前一组条件，通过后进入下一组。叠衣的[触发式判定](../../3_benchmark/RoboDojo/env/reward_manager/reward_manager.py#L477)在条件从不满足变为满足时检查折叠结果，单臂回位还会触发额外违规检查。井字棋前四次[交棒](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_tic_tac_toe.py#L162)使用每轴 0.30 米、旋转差 30° 的归位容差，最后一手免归位。
- **最终成功和过程分分开计算。** [奖励管理器](../../3_benchmark/RoboDojo/env/reward_manager/reward_manager.py#L591)检查各阶段、最终条件、触发条件及违规计数。[评测入口](../../3_benchmark/RoboDojo/src/eval_client/eval_env.py#L923)在策略返回时补查尚未结束的环境。成功记满分，未成功则读取受[成功条件限制的过程分](../../3_benchmark/RoboDojo/env/reward_manager/reward_manager.py#L679)。以[叠碗](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls.py#L19)为例，双臂归位属于成功条件。即使[过程分](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls.py#L36)达到三碗档，未通过整体判定也会回落到 15 分。仅凭 15 分无法区分两碗达标与三碗达标但未归位。

## 逐项核对

点击任务名查看详细指令，点击“归位”列查看对应的 `run_reward()`。表中“双爪”按任务指令填写。“开度硬条件”只列成功判定中明确要求双爪达到的最低开度，含触发条件。共 6 项有此检查。“—”表示没有独立的最终开度硬条件，过程分或违规检测仍可能检查开度。若指令要求全开，仍按全开执行。

| 任务与详细指令 | 主要操作与特殊要求 | 双爪 | 归位 | 开度硬条件 | 过程分开度检查 |
|---|---|---|---|---|---|
| [`align_blocks`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/align_blocks.py#L49) | 用三角尺将方块推成同向直排，过程中不得抬起方块 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/align_blocks.py#L28) | — | — |
| [`arrange_largest_number`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/arrange_largest_number.py#L116) | 把数字牌按降序放在指定垫上，组成最大数 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/arrange_largest_number.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/arrange_largest_number.py#L102) |
| [`arrange_largest_number_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/arrange_largest_number_random.py#L116) | 把数字牌按降序放在指定垫上，组成最大数 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/arrange_largest_number_random.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/arrange_largest_number_random.py#L102) |
| [`build_tower`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/build_tower.py#L201) | 按层组装支架、木板和顶层方块，塔身稳定对齐 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/build_tower.py#L190) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/build_tower.py#L176) |
| [`classify_objects`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/classify_objects.py#L105) | 同类物品归入同一篮，不同类分篮 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/classify_objects.py#L46) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/classify_objects.py#L66) |
| [`classify_objects_by_language`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/classify_objects_by_language.py#L122) | 按当局指令把各类物品放进指定篮 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/classify_objects_by_language.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/classify_objects_by_language.py#L53) |
| [`cover_blocks`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/cover_blocks.py#L82) | 从左到右盖住方块，依红、绿、蓝揭开，最后一步检查归位 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/cover_blocks.py#L56) | — | — |
| [`deposit_coin`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/deposit_coin.py#L54) | 把硬币从支架取下，通过投币口完全放入储钱罐 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/deposit_coin.py#L19) | — | — |
| [`fasten_screws`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fasten_screws.py#L69) | 按颜色配对螺母和螺栓，旋紧并保持对齐 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fasten_screws.py#L21) | ≥ 0.90 | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fasten_screws.py#L57) |
| [`fill_egg_holder`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fill_egg_holder.py#L102) | 所有蛋装入蛋盒后合盖，确认盖子闭合 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fill_egg_holder.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fill_egg_holder.py#L89) |
| [`fill_pen_holder`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fill_pen_holder.py#L116) | 按笔型要求插入全部笔，笔筒直立放回桌面 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fill_pen_holder.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fill_pen_holder.py#L86) |
| [`fold_clothes`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fold_clothes.py#L196) | 先收袖再叠衣身，双爪打开且双臂回位时触发检查 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fold_clothes.py#L19) | 触发 ≥ 0.70 | [≥ 0.70](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fold_clothes.py#L182) |
| [`fold_clothes_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fold_clothes_random.py#L196) | 先收袖再叠衣身，双爪打开且双臂回位时触发检查 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fold_clothes_random.py#L19) | 触发 ≥ 0.70 | [≥ 0.70](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/fold_clothes_random.py#L182) |
| [`general_pickup`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/general_pickup.py#L31) | 仅提起指定物体超过 10 厘米，结束时保持夹持 | 保持夹持 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/general_pickup.py#L19) | — | — |
| [`hang_mugs`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/hang_mugs.py#L113) | 使挂钩穿过每只杯子的把手，确认杯架承重 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/hang_mugs.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/hang_mugs.py#L101) |
| [`hang_mugs_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/hang_mugs_random.py#L113) | 使挂钩穿过每只杯子的把手，确认杯架承重 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/hang_mugs_random.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/hang_mugs_random.py#L101) |
| [`imitate_sorting_sequence`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/imitate_sorting_sequence.py#L220) | 示范时静止，按示范次序装篮，第五步检查归位 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/imitate_sorting_sequence.py#L120) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/imitate_sorting_sequence.py#L210) |
| [`insert_key`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/insert_key.py#L63) | 插到底并顺时针转动钥匙，保持插入和旋转状态，勿拔出 | 未指定全开 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/insert_key.py#L21) | — | — |
| [`insert_tubes`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/insert_tubes.py#L70) | 每支管直立插入试管架，确认完全就位 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/insert_tubes.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/insert_tubes.py#L58) |
| [`make_kong`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_kong.py#L230) | 等对方出牌收臂后再操作，完成杠牌和补牌，松开双爪 | 全开 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_kong.py#L169) | ≥ 0.60 | — |
| [`make_toast`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_toast.py#L107) | 两槽放好面包，余片直立留在架上，按下烤面包机拨杆 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_toast.py#L71) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_toast.py#L90) |
| [`make_toast_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_toast_random.py#L107) | 两槽放好面包，余片直立留在架上，按下烤面包机拨杆 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_toast_random.py#L71) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/make_toast_random.py#L90) |
| [`match_and_pick_from_conveyor`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/match_and_pick_from_conveyor.py#L31) | 记住首件，随后提起匹配件超过 10 厘米并保持夹持 | 保持夹持 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/match_and_pick_from_conveyor.py#L19) | — | — |
| [`organize_table`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/organize_table.py#L142) | 将闹钟、摆件、鼠标和键盘分别放到指定位置和姿态 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/organize_table.py#L36) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/organize_table.py#L127) |
| [`pack_objects_into_box`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pack_objects_into_box.py#L236) | 按指定方向把四件物品放入箱内，保持箱体直立 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pack_objects_into_box.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pack_objects_into_box.py#L196) |
| [`pack_objects_into_box_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pack_objects_into_box_random.py#L236) | 按指定方向把四件物品放入箱内，保持箱体直立 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pack_objects_into_box_random.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pack_objects_into_box_random.py#L196) |
| [`pick_from_conveyor_by_image`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pick_from_conveyor_by_image.py#L33) | 根据图像选物放入篮中，松开目标，保持篮子水平举起 8 厘米 | 保持举篮 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pick_from_conveyor_by_image.py#L19) | — | — |
| [`play_Xylophone`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_Xylophone.py#L85) | 从左到右逐键敲击，相邻两击间抬槌超过 2.5 厘米 | 未指定全开 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_Xylophone.py#L70) | — | — |
| [`play_stacking_toy`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_stacking_toy.py#L91) | 按组内件数匹配杆长，把全部部件套到对应杆上 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_stacking_toy.py#L21) | ≥ 0.80 | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_stacking_toy.py#L78) |
| [`play_tic_tac_toe`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_tic_tac_toe.py#L337) | 轮流落子至满盘，前四次交棒须回位，最后一手仅要求双爪全开 | 全开 | [免最终](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_tic_tac_toe.py#L230) | ≥ 0.80 | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/play_tic_tac_toe.py#L304) |
| [`plug_in_charger`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/plug_in_charger.py#L33) | 充电器对准对应插孔，插到底并在松开后保持就位 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/plug_in_charger.py#L19) | — | — |
| [`pour_balls_into_vase`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_balls_into_vase.py#L37) | 把全部球倒入花瓶，空杯立正并稳放桌上 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_balls_into_vase.py#L19) | — | — |
| [`pour_by_language`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_by_language.py#L88) | 按指定顺序和配对倒液，逐瓶扶正，最终归位还影响过程分上报 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_by_language.py#L48) | — | — |
| [`pour_liquid_into_cup`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup.py#L55) | 将液体倒入杯内并等待稳定，结束时瓶和杯均保持直立 | 未指定全开 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup.py#L20) | — | — |
| [`pour_liquid_into_cup_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup_random.py#L55) | 将液体倒入杯内并等待稳定，结束时瓶和杯均保持直立 | 未指定全开 | [否](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_liquid_into_cup_random.py#L20) | — | — |
| [`press_by_number`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/press_by_number.py#L77) | 按数字依次按红键，每组用蓝键确认，第二次确认后归位 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/press_by_number.py#L19) | — | — |
| [`push_T`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/push_T.py#L35) | 沿桌面推 T 形块，位置和方向均与目标重合，不得抬起 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/push_T.py#L19) | — | — |
| [`push_T_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/push_T_random.py#L35) | 沿桌面推 T 形块，位置和方向均与目标重合，不得抬起 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/push_T_random.py#L19) | — | — |
| [`put_bottles_into_dustbin`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/put_bottles_into_dustbin.py#L61) | 所有目标瓶均落入垃圾桶，不能卡在桶沿 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/put_bottles_into_dustbin.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/put_bottles_into_dustbin.py#L48) |
| [`solve_equation`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/solve_equation.py#L140) | 选出正确数字或运算符，使算式成立 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/solve_equation.py#L108) | — | — |
| [`sort_nesting_dolls_by_size`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sort_nesting_dolls_by_size.py#L55) | 比较套娃大小，从左到右由小到大排成一行 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sort_nesting_dolls_by_size.py#L31) | — | — |
| [`sort_nesting_dolls_by_size_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sort_nesting_dolls_by_size_random.py#L55) | 比较套娃大小，从左到右由小到大排成一行 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sort_nesting_dolls_by_size_random.py#L31) | — | — |
| [`stack_blocks`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks.py#L70) | 所有目标块叠成稳定直塔，撤去夹爪支撑 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks.py#L33) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks.py#L50) |
| [`stack_blocks_by_language`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks_by_language.py#L58) | 按指定的自下而上颜色顺序叠成稳定直塔 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks_by_language.py#L19) | — | [≥ 0.92](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks_by_language.py#L34) |
| [`stack_blocks_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks_random.py#L52) | 所有目标块叠成稳定直塔，撤去夹爪支撑 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks_random.py#L19) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_blocks_random.py#L32) |
| [`stack_bowls`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls.py#L97) | 三碗正立嵌套，底碗放平，松爪后保持稳定 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls.py#L19) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls.py#L41) |
| [`stack_bowls_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls_random.py#L97) | 三碗正立嵌套，底碗放平，松爪后保持稳定 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls_random.py#L19) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/stack_bowls_random.py#L41) |
| [`store_laptop_and_headphones`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones.py#L86) | 挂好耳机，合上笔记本电脑并竖放到支架中 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones.py#L48) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones.py#L63) |
| [`store_laptop_and_headphones_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones_random.py#L86) | 挂好耳机，合上笔记本电脑并竖放到支架中 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones_random.py#L48) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_laptop_and_headphones_random.py#L63) |
| [`store_tools_in_toolbox`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_tools_in_toolbox.py#L110) | 各工具平放进匹配凹槽并低于盒边 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_tools_in_toolbox.py#L21) | — | [≥ 0.80](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/store_tools_in_toolbox.py#L97) |
| [`swap_T`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/swap_T.py#L38) | 两个 T 形块交换初始位置与方向 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/swap_T.py#L19) | — | — |
| [`swap_blocks`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/swap_blocks.py#L139) | 借助空垫分三次交换方块，每次放好均按下再释放确认键 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/swap_blocks.py#L19) | — | — |
| [`sweep_blocks`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sweep_blocks.py#L42) | 扫净桌面目标物并装入簸箕，按要求放回簸箕与刷子 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sweep_blocks.py#L19) | — | — |
| [`sweep_blocks_random`](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sweep_blocks_random.py#L42) | 扫净桌面目标物并装入簸箕，按要求放回簸箕与刷子 | 全开 | [是](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/sweep_blocks_random.py#L19) | — | — |

“过程分开度检查”给出该任务至少一个评分阶段使用的开度下限，链接指向首次使用处。不同阶段还可能检查物体位置、稳定性、动作次序或归位。例如[按指令倒液](../../3_benchmark/RoboDojo/task/RoboDojo/tasks/pour_by_language.py#L66)还要求归位后才上报已达到的分档。

本表是源码审阅记录。执行时应根据当前任务的详细指令、手部状态与可见证据决定何时退让、继续持物、释放和归位。
