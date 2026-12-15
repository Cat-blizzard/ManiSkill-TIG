# R3 QA 工具与 CPU 验证

2026-12-16，上海时间。**冻结工具通过本阶段 CPU 检查。** 这一结论限于下表的提交和选择。物理超差仍然存在。[四方候选与 CUDA 验收](R3-JOINT.zh-CN.md)包含后续工具的独立复核，发布决策由 Core 负责。

| 用途 | Git 提交 |
|---|---|
| 工具及测试冻结点 | `8cce7aea6a7e7fa64d9c9ac13b3ac693f807a096` |
| A–D 运行时对照，R2 公开树 | `5c8284c37463d1395c735dcede100c0eebc04188` |
| 预先登记的指标、判定与试验顺序 | `ab3301b816e83dfc0fe3200e3ef096626ffdb5fb` |
| 资产独立负例复核 | `2db4ed0df918a08e2cc6a5276a2e1ea96f33f1fa` |
| 视觉独立负例复核 | `30193cd40f7078e9c4edc4edc82389e4f4a7f7f2` |

[机器记录](r3-cpu.json)含 Git 树、依赖、回执与归档摘要。原始证据根目录为
`$w/results/ms4-qa-r3-20261216`，下文路径相对该目录。工具、基准门禁、测试和手动 CI 有改动。未变更公共依赖、求解器默认值、容差、原始物理结果或发布流程。

## R2-02、R2-06 与 QA-05

本地 Linux 主机为 Ubuntu 22.04.5、Xeon Platinum 8481C。通过非特权 bubblewrap 使用独立 Ubuntu 24.04.5 用户空间、隔离的设备目录和真实 Mesa/strace。每个作业从干净 Git 提交创建虚拟环境。使用 uv 0.11.14、冻结的开发依赖及预取缓存，标准档另装 CPU Torch 2.7.1。Wheel 使用普通依赖解析，分别在空环境安装基础包和扩展包并从源码目录外运行。未触发远程 CI。网络下载、托管运行器和远程制品保存仍待实测。

| Python | fast 通过 | standard CPU 通过 / 严格 xfail | PPO 与 Gymnasium 通过 | Wheel 包内文件 / 资产 | 短测中位环境步/s | 关闭前后 RSS 差 MiB |
|---|---:|---:|---:|---:|---:|---:|
| 3.11.13 | 214 | 1251 / 1 | 32 | 180 / 65 | 32.52 | +2.34 |
| 3.12.11 | 214 | 1251 / 1 | 32 | 180 / 65 | 45.66 | +5.13 |
| 3.13.5 | 214 | 1251 / 1 | 32 | 180 / 65 | 43.48 | +5.01 |

- 三个版本均无失败、跳过或 XPASS。fast 排除 8 项、警告 2 条。standard CPU 排除 107 项、警告 14 条。唯一严格 xfail 是异构 actor 复制。PPO 阶段各有两条警告。短测关闭后文件描述符净变化均为 0。共享主机下的 RSS 和吞吐量仅作采样，未推断性能退化或长期泄漏。
- 各版本 fast 均实际运行 OSMesa 标定、strace 文件读取、两种 CPU 求解器的 PickCube 录制和指标门禁。旧环境的专项复现为 18 通过、9 跳过。冻结点另有 227 项专项通过，17 个变更的 Python 文件通过 Ruff。Pyright 默认 175 个文件、专项 26 个文件，均为 0 错误、0 警告。
- 首次 standard 三版本均在同一 HTTP 错误响应夹具失败。继承的代理拦截了本机请求。`8d79b788` 对测试子进程保留回环直连，复跑原用例与相关场景。原始失败见 `std{11,12,13}/`。早期冷 Warp 缓存结果见 `job-nfast*/` 与 `job-nstd*/`。冻结点使用独立预热缓存，见 `job-final-*/`，未将早期节点数计入冻结结果。
- 对私有子进程注入 `os.abort()`，旧工具报阻塞，新工具保存信号并报失败。超时、启动后缺失或损坏回执、重复或不完整选择、严格 XPASS 也会失败。缺失解释器等启动前问题保留为阻塞。复现见 `tests/qa/test_subprocess.py`、`sub-red*.log`、`freeze-tests.log`。

## R2-03 物理回归

先增加失败用例，再实施[指标约定](R3-PLAN.md)。旧实现对应 27 失败、2 通过。按检查、子案例、指标、单位与方向配对，沿用原阈值。超差变大即退化，新增越界即失败，最大值或汇总状态不变也一样。未稳定单独计数。原始行与结构化值冲突、单位或阈值不一致不能通过比较。保留旧版状态比较和原始记录。

| 只读 R2 报告 | 检查数 | 通过 | 超差（其中未解释） | 仅记录 | 执行错误 | 缺可配对指标的计分检查 |
|---|---:|---:|---:|---:|---:|---:|
| quick | 68 | 27 | 22（5） | 19 | 0 | 47 |
| full | 197 | 106 | 47（27） | 44 | 0 | 151 |

原始输入位于 `$w/results/ms4-joint-r2-20261213/reports/`，报告头为 `47d8bdeb092b`。两份文件逐一验证 SHA-256。相对更早的 `31d901be7654` 和 `5c12f2e4c2e4`，状态比较未发现新增退化，但缺少可配对数值。[逐项缺口](r3-r2-gaps.csv)对应工具 `8cce7aea`，列出 R2 除限位外的计分检查，空白表示该套件没有此行。后续比较器 `65274e3c` 从原始记录恢复了更多指标，[另表](r3-r2-candidate-gaps.csv)保留其剩余缺口。旧数据缺证据的检查不能宣称数值未变。

- 从原始限位行恢复的 quick 结果为 native 和 stiff 各 3/3 越界，各 1 项未稳定。full 分别为 63/81、75/81 越界，各 27 项未稳定。未稳定已包含在越界数内。stiff 归因限于 Newton 1.8.0 的原有失败子案例和指标，不能豁免恶化。实际仅重跑 quick 的 CPU 限位，6 个值与原始记录相符。
- 两份报告副本分别将已有 stiff 越界的 overshoot 增加 0.001 m，比较退出 1。另将 0.1 kg、0.1 m/s 的历史合格项改成 0.003 m，识别为无既有解释的新越界。见 `gate-red.log`、`freeze-limit.json`、`freeze-r2/audit.json` 和 `freeze-r2/*-diff.json`。未重跑大型物理套件。

## R2-05、QA-06 与 QA-08

`cpu-final/` 使用 `integration --cpu-only`，模块测试 501 通过、53 取消选择、8 条警告。A 仅状态、B 加资产、C 加相机、D 同时开启，均使用同一 R2 提交、两个世界、种子 2800 与 45、动作种子 36。原始轨迹、快照恢复和环境重建分别检查。AB、AC、AD、BD、CD 五对的 12 个字段均逐项相等。B/D 资产记录相同。

C/D 对比覆盖初始、第一步、局部重置、第二步和第三步共 15 组边界。前两次动作之间相同的仿真时刻没有合并。固定与腕部的 RGB、深度、分割、点云和外参逐帧一致。另从 TCP 状态和 0.1034 m 的手部偏移独立重建腕部外参。共 120 个相机与世界视图、520080 个有效像素。最大世界坐标误差 3.91×10⁻⁷ m 以内，最大重投影误差 2.19×10⁻⁵ 像素以内。独立重算 72 个奖励完全相等。每个组合含 3 次成功记录，未实际抓取，不能代表完整抓取策略。

| 故障与对照 | 旧行为 | 复核结果 |
|---|---|---|
| 第二步以当前时间渲染上一边界的物体姿态 | 探针退出 0 | 真实 CPU 渲染退出 1，保存腕部实际与预期外参 |
| 四个组合同时缩短奖励、刚体或动作，破坏时钟、步数、成功、截断或类型，重算哈希 | 8 种均退出 0 | 8 种均退出 1，五组未破坏的录制仍通过 |
| Gymnasium 和机器人测试交换收集顺序 | 两个顺序各 15 通过，均有两条警告 | 缺 Gymnasium 与 Torch 时 1 通过、2 跳过，报告要求复核 |
| 预先登记的 CPU 四区组演练 | 无历史同类试验 | 16 个独立进程，重放及 12 个字段全部通过 |

`lag-red.log`、`lag1.log`、`common-red/`、`freeze-fault/` 和 `freeze-real/` 分别保存故障证据。`blocks-cpu/` 是 `be8366f8` 阶段的演练，冻结工具复核四个区组。没有把恢复和重建计为独立重复。

R2 测试污染单独调查。三项 Gymnasium 测试改变 Python RNG，PPO 留出评估改变 Torch RNG。注册测试在第二次装饰时注入异常后残留临时键。首个环境还会惰性注册内置机器人。见 `isolation.py`、`isolation.json`、`hygiene-order/` 和 `hygiene-missing/`。污染已交给 Core，候选单独复核。

## R2-15/16 与交接

用独立源码导出和临时缓存分别核对两条模块分支。R2 在屏蔽内部资产或视觉模块时跳过，在重写同一文件并恢复时间戳、仅改变时间戳时都未识别变化。新资产测试报失败，视觉测试报收集错误，两个缓存故障均被识别。正常对照分别为 3 和 5 通过。非特权用户命名空间内模拟 UID 0 时，完整性校验仍运行，权限用例显式跳过。普通用户两项均通过。未使用宿主机 root。见 `owner_check.py`、`owner-root/` 和机器记录中的逐项回执。

复现需使用包含工具提交及目标对象的干净 Linux Git 副本、空的外部输出目录和[使用说明](README.md)中的依赖。先在仅有冻结开发依赖的环境执行 fast，标准档另装 CPU Torch。以下专项命令从冻结点的项目根运行。

```bash
export CUDA_VISIBLE_DEVICES="" PYOPENGL_PLATFORM=osmesa GALLIUM_DRIVER=llvmpipe
export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
rev=5c8284c37463d1395c735dcede100c0eebc04188
python -m pytest -q tests/qa tests/parity/test_{metric_gate,limit_impact,compare_reports,report_selection}.py
python -m benchmarks.report --suite quick --only limit --out "$work/limit.md"
python -m tools.qa.run integration --cpu-only --revision "$rev" --out "$work/contrast"
python -m tools.qa.blocks --device cpu --revision "$rev" --out "$work/blocks"
```

对比历史结果时只读使用已留存的 SHA 绑定报告。结构化指标以外的物理补测由 Core 负责。完整物理、Menagerie、长时间 GPU 显存监测、大规模训练和发布均不属于本次工具验收。
