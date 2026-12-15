# R3 接口、模块和安装验收

[总览](joint-r3.zh-CN.md) · [原定验收条件](joint-r3-plan.zh-CN.md) · [独立 QA](../qa/R3-JOINT.zh-CN.md) · [资产](../assets/joint-r3.zh-CN.md) · [视觉](../vision/R3.zh-CN.md)

## 审查逐项结论

编号沿用 R2 的外部审查，点击编号可查主要验证文件。00 为训练策略建议，01–18 为程序和测试问题。运行时改动可在 [Newton 说明](../../mani_skill/sim/newton/README.md)、[资产 API](../assets/api.md) 和 [视觉几何](../vision/GEOMETRY.md) 复核。

| 编号 | 本轮处理 | 核验与保留条件 |
| --- | --- | --- |
| [00](../../examples/baselines/ppo/README.md) | 保留 PPO 默认 `timeout_only`、`target_kl=None` | 28 个参数字段、策略、优势、训练循环和评估函数的语法树均与 R2 相同。另列[训练语义和历史策略复评](joint-r3-training.zh-CN.md) |
| [01](../../tests/envs/test_steel.py) | 重置在写入状态、重设随机流或重建前检查未报告的容量损失 | Steel 三世界中，世界 0 溢出后请求重置世界 2。系统拒绝重置，场景、世代、状态和随机流都保持不变。直接模拟器入口也检查。覆盖 CPU 和 CUDA |
| [02](../../tests/qa/test_guards.py) | [手动工作流](../../.github/workflows/ms4-qa.yml) 补齐 Mesa、strace、真实可用性和回环请求检查，fast 收集联合用例 | Ubuntu 24.04 用户空间的 3 个 Python 版本已测，未触发 GitHub 托管运行器 |
| [03](../../tests/parity/test_metric_gate.py) | 以条件、单位、方向、阈值和子案例比较，跟踪未稳定、检查缺失与解释丢失 | 人为增加原有违规数和反弹系数都能检出。[模型](../../tests/parity/test_model_scores.py)与[回放](../../tests/parity/test_physics_scores.py)也核对测量。历史没有数值的用例单列，见[对照记录](joint-r3-benchmarks.zh-CN.md) |
| [04](../../tests/vision/test_archive.py) | 视觉打包默认从同一个已解析的 Git 提交取源码，在包外新进程检查来源 | 新建真实 PickCube 与 NewtonSource，也核对显式历史组合。缺少静态形状等接口会报错 |
| [05](../../tests/qa/test_pickcube_probe.py) | 对比初态、动作、局部重置、恢复和重建后的双相机结果，独立核验位姿、像素、时钟和任务值 | [旧帧](../../tests/qa/test_camera_timeline.py)、跨世界误用、所有组共同返回错误奖励或事件的反例可检出。真实 CUDA 对照仍需复核 |
| [06](../../tests/qa/test_subprocess.py) | 区分启动前缺条件和启动后故障 | 中止信号、超时、损坏或不完整回执均失败，保存信号和阶段 |
| [07](../../tests/vision/test_camera.py) | 改进去畸变，检查有效域、收敛和有限值 | 640×480、竖直视场 75°、径向系数 0.1 和 0.05 的最大归一化残差 4.44×10⁻¹⁶。强混合畸变可能被保守拒绝 |
| [08](../../tests/envs/test_gymnasium.py) | 保留 Gymnasium 声明的严格动作空间 | 原生环境的 Gymnasium 包装与[视觉 Gymnasium](../../tests/vision/test_env.py) 均在推进前验证。请传入边界内的 float32 数组。float64 数组、NaN 和只超出一个 float32 间距的动作都被拒绝 |
| [09](../../tests/vision/test_env.py) | Gymnasium 遇到相机位姿失效时报告相机名，不交付空间之外的帧 | 控制已经执行后遇错，下一次推进前必须成功重置，避免重复动作。原生诊断帧仍保留无效值 |
| [10](../../tests/envs/test_runtime_config.py) | 明确空环境变量报错，保留严格检查 | `MANISKILL_NEWTON_CHECK_CAPACITY` 未设、`0`、`1` 三种有效。显式 MuJoCo 配置优先，Steel 单独配置 |
| [11](../../tests/asset_manager/test_cache_processes.py) | 下载与等待各有累计预算，工作锁和发布树锁分开 | 慢响应、修复、离线并发、读租约、断点恢复和异常退出在 Linux 验证。不能强制中断已进入内核的本地 I/O |
| [12](../../tests/asset_manager/test_transfer.py) | 完整错包直接换镜像，真实追加的 206 校验失败允许丢弃坏前缀再取整包 | 两个坏镜像加一个好镜像从 9 次请求降到 3 次。另查 200 忽略 Range 与 429、503 等待 |
| [13](../../tests/asset_manager/test_output_permissions.py) | 新实验结果默认私有，显式选择共享输出 | `MS_ASSET_SHARED_OUTPUTS=1` 下按 `0666 & ~umask` 发布。新缓存目录与文件仍为 0700 和 0600 |
| [14](../../tests/examples/test_train_ppo.py) | 训练循环测试中，一个世界同时成功和超时，另一个仅超时 | 在 γ = 0.8、成功奖励为 1 时，吸收成功的价值目标为 5。故意替换为错误自举时用例失败 |
| [15](../../tests/asset_manager/test_visual.py) | 联合用例直接导入本仓库模块 | 屏蔽[内部资产](../../tests/vision/test_asset_run.py)或视觉模块导致测试或收集失败。外部可选依赖单独处理 |
| [16](../../tests/asset_manager/test_cache_processes.py) | 只读缓存测试核对 inode、权限、时间戳、路径和 SHA-256 | 非特权用户实测拒写。特权用户仅跳过权限屏障子项，内容验证仍执行。改写再还原时间戳的反例可检出 |
| [17](../../tests/examples/test_physx_state.py) | PhysX 训练和评估按角色隔离审计文件 | 相同批量大小也分开实例化，检查关闭顺序和各自记录 |
| [18](../../tests/examples/test_train_ppo.py) | 同时报告达到持续成功的墙钟和扣除评估的训练时间 | 未达标时两项为空，训练时间包含交互与优化 |

### 重置与恢复

[BaseSim](../../mani_skill/sim/core/base_sim.py) 增加后端可实现的重置前检查。[BaseEnv](../../mani_skill/envs/base_env.py) 在任务状态写入前调用。求解器容量与历史标志由后端管理。延迟检查内遇到容量错误时，让异常离开延迟区间，丢弃受影响数据，在继续前重置所有受影响的 Steel 世界。恢复快照不会清掉丢失记录。持续超预算需要修正容量或布局。MJW 的容量记录保留到重新编译。初始化任务钩子已经开始写状态后出现异常仍需关闭和完整重置。

在没有位置或速度执行器的被动及纯力矩关节上设置非零伺服增益，现在会提前报错。仍可设零增益和直接施加广义力。Newton 1.8 的 MuJoCo 路径忽略机器人关节速度上限的告警仍在，不能把声明的限制理解为求解器保证。详见[限位实测](joint-r3-mechanics.zh-CN.md)。

## 资产读取与视觉

### 读取证据

在 `cec3d455` 对两个求解器分别运行默认、系统调用跟踪和网格流跟踪。各自在原目录与迁移目录独立执行，双世界 PickCube、Linux CPU、视觉开启。按同一求解器默认的首份数据作参照，六份采集的 45 个数组逐项匹配。每个目录独立核对 23 个文件的路径、摘要和读取分级。故意改写临时副本中的桌面网格均能检出。见[逐份摘要](joint-r3-assets.csv)。

| 模式 | 完整字节摘要 | 仅确认正字节 I/O | 未知 |
| --- | ---: | ---: | ---: |
| 默认 | 2 | 0 | 21 |
| `--trace-reads` | 2 | 20 | 1 |
| `--trace-mesh-reads` | 22 | 0 | 1 |

后两种模式下唯一未知的文件为 `README.md`。文件级证据无法区分同一网格在不同视觉、碰撞部件中的每次使用。跟踪只在选定的示例子进程内进行。资产安装切换锁协议前应结束旧写进程。工作目录、系统调用跟踪、子进程与共享目录所需条件见[资产验收](../assets/joint-r3.zh-CN.md)。没有访问外部大型资产镜像。

### 同一代码启用不同模块

A 为原生状态，B 开启资产记录，C 开启视觉，D 同时开启。四个独立进程统一使用 `cec3d455` 的探针和代码。Panda、双世界、MJW、`implicitfast`、240/60 Hz、初始种子 2800 和 45、动作种子 36、候选排序关闭。比较 AB、AC、AD、BD、CD。轨迹包括初态、动作、局部重置、恢复和重建。前置及腕部相机逐世界检查。

- **CPU** 五对的 12 个被测字段和全部 15 组视觉边界一致。
- **CUDA** 奖励、时钟、抓取、成功、终止和截断一致。五对状态和物理连续量均有需复核项，普通重置的状态最大配对差约 1.658×10⁻⁷，速度最大差约 5.509×10⁻⁷。状态和广义速度包含不同物理单位，数字仅描述数组差距。见[120 行逐字段结果](joint-r3-ad.csv)。`disjoint` 为两组重复范围不相交的坐标数，`gap_max` 为最大正间隔。
- C/D 的 20 个 GPU 视觉边界中，7 个通过、13 个需复核。复核包括同组重置相对初次运行的变化。按 C/D 直接比较，前置深度和点云分别有 10 和 22 个标量变化，腕部分别有 78 和 202 个。最大绝对差小于 1.79×10⁻⁷ m。RGB 和分割一致。按边界及世界对齐，15 个完全相同的刚体姿态均对应相同图像。未检出相机位姿或重置协议错误。CUDA 比较按原约定退出 2。
- [QA 在此前候选的 16 次独立同卡交替](../qa/R3-JOINT.zh-CN.md)均保留。合并后，普通重置每个字段的五对范围均有交集。恢复、重建仍有范围外观测，逐区组和本次最终候选均保留 `review`。现有证据不支持把差异归给某一模块，也不足以认定恢复后的连续轨迹等价。

### 绑定释放和安装包

- 在最终运行时代码上，双世界 CPU 上 Newton 和 OSMesa 各 512 个控制步、8 次重建、49 个采样点，CUDA 图模式 256 步、4 次重建、33 个采样点。分别回收 9、5 个包装器，退役 18、10 组绑定。释放后跟踪的场景、模型、传感器、录制器与渲染对象均无存活引用。更长的组件试验及支持范围见[视觉验收](../vision/R3.zh-CN.md)。
- 从 `cec3d455` 构建本地 Wheel，SHA-256 为 `db1535ef6a50e08430ce2d3872982e5d6814d933de1d9788808f79b0a49b1d1e`。187 个条目中 182 个包文件逐一对照。用源码与独立安装的 Wheel 运行 PickCube 的 MJW 两种积分器和 Steel，三个配置各 105 个数组一致。两边各 68 个相机读数逐项相同，每边 294711 个有效像素，最大重投影差低于 1.60×10⁻⁵ 像素。
- 在 Wheel 中切换先加载 Newton 或先加载 USD。Panda 的 17 条碰撞记录未混入引擎参数，Steel 可以编译。显式设置 `newton:contactMargin` 为 0 或 0.003 时，Steel 均按预期拒绝不支持的参数。
- 初次调用的旧核对脚本误要求清单摘要逐值相同，出现断言失败。保留原始文件和失败记录，按 R2 已定稿的核对程序重新核对同一批输出。源码有 Git 提交与干净状态，独立安装的 Wheel 对应值为空。保留不同的清单摘要。未用重新录制替换失败样本。

## 重建时谁持有旧模型

Newton 1.8 上有两条独立的引用环。构建器注册的 USD 解析回调持有构建器，编译时安装的两个关节弹簧兼容读取器持有模型。在旧版的 16 世界 CUDA 探针中，仅解除前者时六个模板都能释放，六个旧模型仍在，Warp 活跃分配平均每轮增加 25.393 MiB。仅解除后者时相反，平均增加 24.546 MiB。同一诊断同时解除两者后，每轮约 0.0032 MiB。

R3 [局部适配器](../../mani_skill/sim/newton/builders/mujoco_attributes.py)在注册时转发非持有引用，最终合并模板后才对指定回调传入模型的弱引用。回调在异常路径也会复原。保留兼容字段的实时读取，允许原生模板参与合并。没有改写 Newton 安装目录、进程级回调或在重置时强制回收垃圾。此实现依赖 Newton 1.8 的注册结构，更新依赖时需要复核。

### 与 R2 成对复验

保持 R2 的原始探针不变，分别运行 `5c8284c3` 与 `cec3d455` 的 PickCube，16 世界、种子 12、每组重建 6 次。只在首尾显式执行循环回收，中间禁用自动循环回收。旧模型仅通过弱引用观测。相机组为同一任务加 80×60 双相机 RGB 和深度。CPU、CUDA 上的模型存活序列一致。CUDA 使用同一张共享卡，进程显存按自身 PID 查询，Warp 活跃量在设备同步后读取。此处没有比较时间。

| 组别 | 第 6 次后仍存活的旧模型 R2 → R3 | R2 活跃 MiB 初始 → 第 6 次 | R3 活跃 MiB 初始 → 第 6 次 |
| --- | ---: | ---: | ---: |
| MJW 状态 | 6 → 0 | 33.955 → 186.314 | 33.955 → 33.974 |
| MJW 相机 | 6 → 0 | 68.148 → 220.507 | 68.148 → 68.167 |
| Steel 状态 | 0 → 0 | 36.458 → 36.477 | 36.458 → 36.477 |

R2 与 R3 的 Steel 控制组结果相同。MJW 的两组在第六次重建时的净增量由约 152.359 MiB 降到约 0.0195 MiB。R3 三组的进程显存读数也分别维持在 628、678、620 MiB。两版在末次显式回收后均回到各自初始活跃量。驱动保留的进程显存、Warp 池保留量和应用对象存活是三种不同的量。不能用这个短试验承诺长期训练的显存上限。见 [96 行采样](joint-r3-lifetime.csv)。

## 工程验证口径

基准使用干净的独立 Git 检出。这里统计 [Linux 回执](joint-r3-evidence.json) 中不同 pytest 节点的并集，不累加四个线程和重复执行次数。

| 来源 | 测试范围 | 通过 | 新增节点 |
| --- | --- | ---: | ---: |
| `5dc7df5f` | 主环境 CPU，含 Menagerie | 1425 | 1425 |
| 同上 | 主环境 CUDA | 100 | 100 |
| 同上 | Torch 环境视觉 CPU 与 CUDA | 3 + 2 | 5 |
| 同上 | PPO、示例和 Gymnasium | 38 | 34 |
| `156c21e6` | 最后一次归档修订后，CPU parity 和 QA | 512 | 1 |

合计 **1565 个不同节点通过**，没有意外失败。主环境未装 Torch，两端跳过的同一学习模块在独立环境补跑。严格预期失败仍有 1 个，[异构场景的 actor 复制](../../tests/sim/newton/test_actor.py)。不支持按任意 `scene_idxs` 放置物体。保留 Gymnasium 无界观测与动作范围提醒，以及部分模型被 Newton 修正惯量的告警。求解器告警另见[物理测量](joint-r3-benchmarks.zh-CN.md)。

- `156c21e6` 上 Ruff 0.15.2 检查库、基准、测试、示例和 QA 工具。改动的 108 个 Python 文件通过格式检查。Pyright 1.1.411 检查默认范围、联合测试与工具、变更、补充、PPO、隔离 MS3 六组，分别为 183、117、102、10、5、3 个文件，均无错误或警告。分组有重叠。
- 工作流依赖与测试矩阵另由 QA 在 Linux 的 Ubuntu 24.04.5 用户空间复核。GitHub 托管 runner、其他硬件和跨主机安装尚未验收。
- 针对完整基准归档，先复现确定性数组被临时目录清除、碰撞频率计时被后续吞吐任务覆盖两项问题。回归测试分别确认修复。实测 `--save-work` 的 D3 留下 4 份各 181 帧的原始轨迹。碰撞频率单独重跑保留 32 个文件，随后在同一根目录执行吞吐 T1、1024 世界，原有 32 个文件摘要均未改变。两份结果的 `breakdown` 分别为 false 和 true。归档成功与数值通过分开判定。

### 可重复执行的命令

使用已装齐测试依赖的 Linux，分别指定 CPU 和 GPU 环境。主解释器可导入 Newton 和 Gymnasium。Torch 环境另需训练与学习示例依赖。GPU 进程只暴露已选定的物理设备，CPU 进程将 `CUDA_VISIBLE_DEVICES` 设为空。无头 OSMesa、Menagerie 数据和可选依赖的准备见[独立 QA](../qa/R3-JOINT.zh-CN.md)。

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q -rsx --menagerie -m "not gpu_sim" --ignore=tests/examples
CUDA_VISIBLE_DEVICES="$GPU_UUID" python -m pytest -q -rsx -m gpu_sim --ignore=tests/examples
CUDA_VISIBLE_DEVICES= "$TORCH_PYTHON" -m pytest -q -m "not gpu_sim" tests/vision/test_learning.py
CUDA_VISIBLE_DEVICES="$GPU_UUID" "$TORCH_PYTHON" -m pytest -q -m gpu_sim tests/vision/test_learning.py
CUDA_VISIBLE_DEVICES= "$TORCH_PYTHON" -m pytest -q tests/examples tests/envs/test_gymnasium.py
CUDA_VISIBLE_DEVICES= python -m pytest -q --menagerie -m "not gpu_sim" tests/parity tests/qa
ruff check mani_skill benchmarks tests examples tools/qa
git diff --name-only --diff-filter=ACMR -z 5c8284c3 HEAD -- '*.py' | xargs -0 ruff format --check
pyright --pythonpath "$(command -v python)"
```

以上最后一条仅覆盖配置的默认类型检查范围。与 PhysX 对照的脚本需要独立的 MS3 导入环境。诊断中显式选择的对照配置只在相应进程内生效。
