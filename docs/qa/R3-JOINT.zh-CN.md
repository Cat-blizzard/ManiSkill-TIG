# R3 联合候选独立验收

2026-12-16，上海时间。**结论为 `attention`，CUDA 数值与图像差异保留高优先级复核。** 冻结候选的 A–D CPU 对照完全一致，CUDA 离散语义与时钟通过。原始比较器存在两处漏判，已在独立 QA 分支修复。该修复未进入被测候选。固定历史 quick 门仍为 `review`。发布决策由 Core 负责。

| 范围 | Git 提交 |
|---|---|
| 四方运行时与平台测试 | `347d5f93d40f37c100d3a247a4f984c595ccf696` |
| A–D 和 QA-08 工具 | `8cce7aea6a7e7fa64d9c9ac13b3ac693f807a096` |
| Core 提供的 quick 实测 | `1ced784df88c4412b237fd129ece8e6d09374f86` |
| 仅复核比较器和存档证据 | `65274e3c147dad113330bf17ceaf68930e177810` |
| 新负例与 QA 修复 | `e23a82a4c648282759a51d914484903a8a1555e8`、`199e29af7eb5d52520dd3aadbad4e799a72a5e83` |

[机器记录](r3-joint.json)列出提交树、依赖解析顺序、回执 SHA-256、实际选择、分组结果与限制。原始证据目录 `$w/results/ms4-qa-r3-20261216` 以下记为 `$R`。四方候选树为 `69e1c220ac1965607c4e65a8102e2b0cedecfd94`。从 Git 对象按 SHA 导出，四组源码、嵌入探针和实际执行探针均已核对。没有切换联合工作树、推送或改动共享环境。

## 平台检查与隔离

在无 NVIDIA 设备节点的 Ubuntu 24.04.5 用户空间执行手动 CI 的 Linux 命令，主机为 Ubuntu 22.04.5、Xeon Platinum 8481C。按版本、按档位单独安装，使用真实 OSMesa、strace 和私有 Warp 缓存。未触发远程工作流。

| Python | fast 通过 | standard CPU 通过 / 严格 xfail | PPO 与 Gymnasium 通过 | Wheel 文件 / 资产 | 短测中位环境步/s | 关闭前后 RSS 差 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 3.11.13 | 215 | 1388 / 1 | 38 | 182 / 65 | 32.74 | +7.52 |
| 3.12.11 | 215 | 1388 / 1 | 38 | 182 / 65 | 34.80 | +4.56 |
| 3.13.5 | 215 | 1388 / 1 | 38 | 182 / 65 | 34.12 | +0.68 |

每版均无失败、意外跳过或 XPASS。fast 取消选择 8 项、2 条警告，standard CPU 取消选择 109 项、14 条警告，PPO 有 2 条警告。保留异构 actor 复制的严格 xfail。基础与扩展 Wheel 在源码外运行，文件描述符净变化均为 0。并发负载下的短测只作记录。运行结果见 `job-joint-*/`。运行完毕后清理了 24 个一次性 CI 虚拟环境，清单及原回执哈希见 `retired-venvs.json`。

- QA 与门禁专项在主 Python 3.13 加可选包、独立 Python 3.13 两种 Git 副本环境下各 227 通过，专项 Pyright 26 个文件零诊断。首次直接在无 Git HEAD 的源码导出运行这组工具测试时有 22 失败、205 通过，错误来自读取 Git 版本。已保留 `joint-extras.log`，干净副本复测见 `joint-tests.log`、`joint-venv.log`。工具测试需要 Git，用户安装验证使用独立 Wheel。
- **QA-06**。同一进程跟踪 7 个测试的 Python、NumPy、Torch 随机状态和机器人注册表。冷启动仅首次创建环境时添加三个内置机器人。预加载后 7 项均无变化。在注册路径注入异常后未残留临时键。对照见 `isolation.json`、`joint-hygiene.json`、`joint-warm.json`。
- **R2-15/16**。临时屏蔽内部视觉模块导致资产测试失败，屏蔽内部资产模块导致视觉收集错误，退出码分别为 1、2。正常对照 3 和 5 通过。只改时间戳、原位改内容并恢复时间戳两类故障各被两项测试识别。普通用户两项通过。非特权命名空间模拟 UID 0 时，完整性仍校验，权限测试明确跳过。重写对照为 1 失败、1 跳过。见 `joint-{asset,vision}-*.log`、`joint-{mtime,rewrite}.*` 和 `owner-root/ns-joint-*`。此项针对首版冻结候选，后续资产补丁的行为不在此次实测范围内。

## PickCube-v1 同一提交的四种配置

A 为原生状态，B 加资产记录，C 加视觉，D 同时开启两者。实测 Python 3.12.11、Newton 1.8.0、MuJoCo 和 MuJoCo Warp 3.17.0、Warp 1.19.0、RTX 5090、驱动 580.95.05。主进程及两份 pytest 回执均按解析顺序记录重复包。实载 NumPy 2.5.1、SciPy 1.18.1、Gymnasium 1.3.0，均验证到首个分发包路径。

独立收集 `joint-inventory.json` 的 679 个节点与 `joint-integration/modules-*.pytest.json` 逐一核对，选择互斥且并集完整。CPU 624 通过、8 警告，CUDA 55 通过、0 警告。没有漏选、重复、意外节点、跳过或预期失败。CUDA 未重复收集 381 个仅 CPU 的资产用例。

| 区域 | CPU | CUDA |
|---|---:|---:|
| 资产 | 381 | 0 |
| 视觉 | 99 | 19 |
| 环境 | 84 | 21 |
| 联合场景 | 28 | 6 |
| 仿真专项 | 21 | 8 |
| 机器人 | 11 | 1 |

两世界使用 Panda、`pd_joint_delta_pos`、归一化稠密奖励、`newton.mj_warp`、`implicitfast`、240/60 Hz、30/10 次迭代。初次构建和重建后的配置与编译回读均为 `deterministic_contacts=false`。检查种子 2800、45，动作种子 36，包含初态、第一步、世界 0 局部重置、第二步和第三步。C/D 的视觉绑定版本 `binding_generation` 从 1 变为 2。B/D 的 Panda、桌面版本和资产记录在同一设备相同。

- **CPU** 的 AB、AC、AD、BD、CD 各 12 个字段、C/D 的 15 组边界均精确相同。独立重算 72 个奖励、120 个相机视图、520080 个有效像素。
- **CUDA** 的四个模式含两次普通重置、恢复和重建。初态、奖励、成功、抓取标志、终止、截断、步数和时钟一致。五对最大绝对差中状态为 1.961×10⁻⁷ 以内，刚体和关节速度为 4.425×10⁻⁷ 以内。C/D 20 组边界中 10 组需复核。前置和腕部相机分别有 15、36 个深度标量及 32、98 个点云标量变化，幅度不超过 1.789×10⁻⁷ m。RGB 和分割相同。按世界核对的 38 次相同刚体姿态均对应一致的图像。独立检查 96 个奖励、160 个相机视图和 693440 个有效像素。
- **跨设备** 的离散事件与时钟逐项一致。连续量单列，状态最大绝对差约 2.2054×10⁻⁶，奖励约 9.6858×10⁻⁸。独立重算每份录制的奖励误差均为 0。用 TCP 和手部几何偏移独立还原腕部相机，单次集成最大重投影误差低于 2.22×10⁻⁵ 像素。见 `joint-integration/{devices,independent-cpu,independent-cuda}.json` 和 `world-i{c,g}.json`。CUDA 比较退出 2，集成退出 1。集成中的 physics 阶段仅核对历史文件。

## QA-08 同卡交替

使用[事先登记的方案](R3-PLAN.md)，CPU 先演练。第一次申请 GPU 2 未获项目锁，在试验 0 前阻塞，退出 3。保留原始回执和计划。空闲后以同一命令附加 `--resume`，逐次持锁、读取占用并固定物理 UUID。实际每次启动前显存 23 MiB、利用率 0–1%。16 份回执按时间严格顺序且不重叠，全部子进程退出 0，无丢弃或重抽。总比较退出 2，四组均为语义通过、数值复核。

| 区组 | 独立进程顺序 | 普通重置的状态最大配对差 | 区组内状态范围不相交的坐标数，依次 AB / AC / AD / BD / CD | 需复核图像边界 / 20 |
|---|---|---:|---|---:|
| 1 | ABDC | 1.7881×10⁻⁷ | 15 / 8 / 5 / 6 / 6 | 7 |
| 2 | BCAD | 1.4994×10⁻⁷ | 10 / 18 / 6 / 13 / 16 | 14 |
| 3 | CDBA | 2.5053×10⁻⁷ | 10 / 3 / 9 / 6 / 14 | 11 |
| 4 | DACB | 2.1048×10⁻⁷ | 28 / 17 / 12 / 20 / 10 | 10 |

每种配置有 4 个进程、8 次普通重置。先按配置和坐标合并普通重置的范围，再对五组差异逐一核算。下表的最大值跨同字段的坐标汇总。状态已移出抓取标志，混合量纲字段只给数值描述。恢复与重建列分别统计 16 次对应重放中超出本配置普通重置范围的标量数，分母为检查数。

| 字段 | 最大组内极差 | 最大配对差 | 最大绝对均值差 | 恢复 | 重建 |
|---|---:|---:|---:|---:|---:|
| 状态 | 2.46×10⁻⁷ | 2.51×10⁻⁷ | 4.47×10⁻⁸ | 145/6560 | 181/6560 |
| 刚体位姿 | 3.24×10⁻⁹ | 2.79×10⁻⁹ | 4.64×10⁻¹⁰ | 51/20160 | 64/20160 |
| 刚体速度 | 4.42×10⁻⁷ | 4.42×10⁻⁷ | 1.18×10⁻⁷ | 988/17280 | 1461/17280 |
| 关节位置 | 3.24×10⁻⁹ | 2.79×10⁻⁹ | 5.82×10⁻¹⁰ | 57/3680 | 64/3680 |
| 关节速度 | 4.42×10⁻⁷ | 4.42×10⁻⁷ | 1.18×10⁻⁷ | 201/3360 | 238/3360 |
| 奖励 | 0 | 0 | 0 | 0/96 | 0/96 |

**合并后各字段的五对普通重置范围均有交集，最大正间隔为 0。** 单个区组的小样本分离在合并后消失。恢复、重建仍有范围外观测。补充定位的最大状态越界分别约为 2.249×10⁻⁷ 与 1.709×10⁻⁷，均在第三步世界 1 的第 4 个臂关节速度分量。复核结论保留，不能从这一短轨迹推断等价性或将漂移归因于资产或相机。

- CPU 演练 16 次逐份对照同解释器下公开 R2 的 `cpu-final/`。176 个轨迹数组和 104 个帧数组完全一致。独立重算 288 个奖励，480 个视图共 2080320 个有效像素。
- GPU 独立重算 384 个奖励，误差均为 0。检查 640 个视图共 2773760 个有效像素。165 次相同世界刚体姿态均无图像矛盾。C/D 的 RGB 和分割完全一致，深度变化 182 个标量，点云变化 449 个标量，两者最大差均低于 1.79×10⁻⁷ m。
- 证据见 `joint-blocks{,-cpu}/`、`block-validation/`、`world-b{c,g}.json`、`joint-blocks-stat.json` 和 `excursions.json`。后续修复版离线复核 R2 CPU、冻结候选两设备及 8 个区组共 11 份比较，结果均与原始报告相同，见 `post-verified/results.json`。

## 独立故障验证与修复

在副本中更新损坏文件的哈希，排除只靠文件哈希拦截故障的情况。保留原始判定。

| 复现 | 冻结工具 | QA 后续提交 |
|---|---|---|
| 真实渲染时，第二步使用前一边界的场景姿态，保留当前时钟 | 检出腕部外参错误，退出 1 | 原负例继续通过 |
| 四组同时损坏动作、步数、时钟、标志类型等八种输入 | 全部退出 1 | 仍拒绝 |
| 所有模式与配置同时将第二个奖励写成 0.42，或把成功与终止同步清零 | CPU 漏判为通过，CUDA 仅既有数值复核 | 两设备全部退出 1 |
| 只改 D 第一动作后世界 0 的一个 RGB 标量，只有世界 1 的物体姿态存在差异 | CUDA 误归为数值复核 | 语义失败，退出 1 |
| 图像改变且该世界的物体姿态也发生变化 | CUDA 复核 | 仍复核，保留原门限 |

共同错误和跨世界两类漏判影响自动化结论，建议优先并入 QA 修复。旧逻辑仅检查奖励范围和成功与终止之间的一致性，并把两个世界的姿态一起比较。修复版从各自 42 维状态独立重建相对位移、成功条件与归一化奖励，按世界检查图像。真实数据还用独立计算复核。故障证据见 `joint-trace-fault/`、`joint-offline-fault/`、`joint-world-red/`、`post-commit-{fault,world}/`。

`post-red.log` 记录 8 个新失败和 38 个原通过。首次修复尝试在 NumPy 混合索引时交换了模式与步数轴，见 `post-test1.log`。修正后实际提交上 137 项 QA 测试通过，三版本的探针专项各 48 通过，Ruff 17 文件通过，Pyright 26 文件无错误或警告。新探针按相同提交重新采集 CPU A–D，四份 runtime 及所有校验值和比较结论与冻结版相同，见 `post-contrast/`。CUDA 仅重新判读原始录制。没有混用两版结果，也没有给后续版本声明新的 GPU 运行。

## 独立物理证据复核

比较器 `65274e3c` 的 100 项专项通过。使用原始 R2 的 quick 和 full 文件分别自比，并从原始子案例单独枚举可计分的检查。既有结果按 SHA-256 只读校验。自比能验证缺口和历史状态保留，不能判断新物理版本的正确性。

| R2 存档 | `8cce7aea` 缺口 | `65274e3c` 缺口（通过 / 超差） | 可配对检查 | 可配对指标观测 | 持续超差检查 |
|---|---:|---:|---:|---:|---:|
| quick | 47 | 43（23 / 20） | 6 | 30 | 22 |
| full | 151 | 99（72 / 27） | 54 | 338 | 47 |

[旧版清单](r3-r2-gaps.csv)与[新版清单](r3-r2-candidate-gaps.csv)均保留。新增覆盖来自 quick 的 4 条首次碰撞，full 的 12 条首次碰撞、16 条负载方块与 24 条任务回放。两份限位副本各加 0.001 m 超调、负载方块最深处再穿透 1 mm、PickCube 100/20 Hz 的 MS4 CPU 成功数从 4 降至 3，均捕获为原超差恶化，退出 1。交换最前两个种子的顺序、删去首次碰撞的末次采样，均拒绝比较，退出 2。见 `c3-self/`、`compare-candidate.log`。

### 固定历史门仍需复核

Core 采集 `1ced784d` 的 quick，QA 只重放比较。实测 68 项，27 通过、22 超差、19 仅记录、0 执行错误，5 项超差缺少解释。独立结果与 Core 的 `quick-qa.json` 和 `quick-diff.json` 分别逐字节一致。

- 相对 R2 的 `47d8bdeb092b`，比较退出 0，没有新增退化，43 项缺成对数值。相对固定 `31d901be7654`，历史门为 **`review`，退出 1**，45 项缺成对数值。历史检查中仅指标字段有变化，分别涉及 15 条和 17 条检查。固定版还缺少后增的 4 条限位测量。
- [逐字段审计](r3-quick-fields.json)直接遍历全部共同原始测量。相对两个参照，各有相同的 8 条测量发生变化，合计各 16 处。4 条首次碰撞各新增一次 `runtime.config.deterministic_contacts=false`。4 条任务回放各新增 `runtime.simulation.config` 和 `runtime.requested.sim_config` 下的同名 false，同时更新 `runtime.source.commit`。每条记录的编译回读 `compiled.deterministic_contacts` 前后均为 false。未发现其他共同测量字段变化，未更改门禁或增加例外。见 `c3-quick/`。

## 复现与限制

从各自的独立 Git 副本执行。参考[使用说明](README.md)配置环境。输出目录必须独立。在 `8cce7aea` 的干净副本提供候选 Git 对象，使用含 Torch 和渲染依赖的解释器。`LOCK_DIR` 指向项目原共享锁目录。GPU 仅在完成调度、获得锁并通过实时空闲检查后使用。

```bash
rev=347d5f93d40f37c100d3a247a4f984c595ccf696
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYOPENGL_PLATFORM=osmesa
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 GALLIUM_DRIVER=llvmpipe
python -m tools.qa.blocks --device cpu --revision "$rev" --out "$work/blocks-cpu"
python -m tools.qa.run integration --revision "$rev" --gpu 2 --lock-dir "$LOCK_DIR" --out "$work/integration"
python -m tools.qa.blocks --device cuda --revision "$rev" --gpu 2 --lock-dir "$LOCK_DIR" --out "$work/blocks"
```

比较器复核从 `65274e3c` 运行。以下 `r2` 为原始 R2 归档，`reports` 为 Core 的 R3 实测报告目录。最后一条命令按原规则返回 1，必须核读输出。

```bash
python -m pytest -q tests/parity/test_{metric_gate,compare_reports,report_selection,physics_scores}.py tests/qa/test_physics.py
for suite in quick full; do
  src="$r2/reports/$suite.json"
  python -m benchmarks.compare_reports "$src" "$src" --out "$work/self-$suite.json"
done
python -m benchmarks.compare_reports "$r2/reports/quick.json" "$reports/quick.json" --out "$work/r2.json"
python -m tools.qa.physics --baseline "$r2/baseline/quickClose.json" --candidate "$reports/quick.json" --out "$work/fixed.json"
```

QA 修复从 `199e29af` 执行 `python -m pytest -q tests/qa`。最小复现位于 `tests/qa/test_pickcube_probe.py` 的 `test_consistent_but_wrong_task_outputs`、`test_motion_elsewhere_does_not_explain_a_pixel_change`。独立计算脚本与运行日志保存在 `$R`。

本次只对双世界、三步、固定初态的 PickCube 轨迹作联合推断。实际轨迹包含成功和超时，没有真实抓取。未在 QA 线程启动大型物理套件、大规模训练、Menagerie、长时显存监测或发布。性能与显存没有足够配对样本来判定退化。R3 其他生产提交、实验性接触排序和其他显卡不在本次运行时结论范围内。
