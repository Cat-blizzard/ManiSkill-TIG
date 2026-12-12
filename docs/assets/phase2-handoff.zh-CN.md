# MS4 资产管理第二阶段交接

2026-12-13。分支 `codex/ms4-assets`。本轮只修改独立资产包、专项测试、示例、资产文档和原有 `PLAN.md` 的阶段入口。Linux 与本地使用同一条提交历史。没有合并、推送或创建 PR。协调、核心和视觉工作树均未改写。

## 建议的集成顺序

1. 将 `mani_skill/asset_manager`、`tests/asset_manager`、`examples/assets`、`docs/assets` 一起放入协调候选快照。若候选已经带有第一阶段目录，先检查这些目录是否有协调线程的独有改动。独立 QA 工具会按所选提交完整替换快照中的组件目录。
2. 先运行下文专项与 PickCube 样例。保留已有任务的机器人路径、默认配置和场景构造。新实验启动器可以显式传入 `AssetRecorder(history=True)`，按需开读观察器。旧版 `build_environment` 和 v1 校验流程继续可用。
3. 让环境会话持有资源租约，先构建原生任务，再交由一个 VisionEnv 包装器管理。重置通过会话，动作通过当前所有者。每次重建重新绑定视觉资源。退出后归档 `assets.json`、`run.json` 和独立的实验索引。
4. 向 QA 同时交付可信的 `manifest_sha256`、`run_sha256`、运行参数、固定版本的目录清单和缓存。运行数据留在实验目录。涉及外部数据集时同时保留许可、来源和分发条件。校验端不按记录中提供的 URL 下载数据。

## 版本与范围

| 角色 | 复核提交 | 说明 |
| --- | --- | --- |
| 资产归档起点 | `61362a95e965c4ee87d7ddb5190ef964b4d9ab88` | 原有清单、缓存和注册表保留。 |
| 交付运行代码与示例 | `7fa8512d9f7baac4afe6b1346ace631cdae01986` | 后续提交只补测试与文档。两个 wheel 和四组复现实验均来自这个版本。 |
| 全部专项测试 | `ed01a11d68fb743a6899dee8e72b9681263cd824` | 增加 21 个世界配置、重签摘要和几何布局反例。 |
| 指定核心 | `75836858103141831531d8afb41df695d1e749a7` | 与 `31d901be` 的包代码相同。 |
| 指定视觉 | `abcf45a594769a29a1dd887e49390dbc622032e3` | 支持原生优先绑定和采集。缺少公开的逐部件来源导出。 |
| 联合复现实验的协调分支 | `14a5eb7cf8bcf2212a9cd0f3a517ab7dc9b5e4e2` | 有公开观察时钟和求解中断保护。 |
| 联合复现实验的视觉分支 | `6c615fd573c68af34034e6058fc8681676ce9031` | 有 `ms4.vision.parts/v1`、绑定代数和关闭责任选项。 |

这里的后两项是服务器本地只读提交。无需假定 GitHub 已有它们。没有将这些提交合到资产分支。所有组合使用新的 `git archive` 目录。证据中的 `source_context` 标明实际选取的提交、包内 Python 文件整体摘要，Git 目录缺失时不会冒充某个检出分支。

## 给 QA 的最短路径

从含这些提交对象的 Linux 资产工作树执行。使用已有的项目开发环境，含 Newton、USD、pytest 和视觉所需依赖。不要把输出放在任何工作树内。若已在 `examples.assets.qa_snapshot` 创建的快照中，直接从测试命令开始。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
qa=$(mktemp -d)
python -m examples.assets.qa_snapshot --out "$qa/pinned" \
  --base 75836858103141831531d8afb41df695d1e749a7 \
  --vision abcf45a594769a29a1dd887e49390dbc622032e3
cd "$qa/pinned"
export PYTHONPATH="$PWD"
python -m pytest -q -ra -p no:cacheprovider tests/asset_manager
python -m examples.assets.reproduce_pickcube --out "$qa/native"
python -m examples.assets.reproduce_pickcube --out "$qa/vision" \
  --backend newton.steel --vision --trace-reads
python -m examples.assets.reproduce_pickcube --out "$qa/vision" --verify
python -m mani_skill.asset_manager explain-run "$qa/vision/original/run.json" \
  > "$qa/diagnosis.json"
```

`--trace-reads` 需要 Linux strace 和跟踪本次新子进程的权限。不具备条件时可以省略。无观察器时读窗口为空值。没有连接已经运行的进程。按需使用新的输出目录。要复现交付证据中的源码索引，可显式指定 `--assets 7fa8512`。用分支 HEAD 则包含最终测试。

从资产工作树启动后续联合检查。需在本地具有上述协调与视觉对象。可选软件 OpenGL 测试要求 OSMesa 与 PyOpenGL。完整回归另外使用 Gymnasium 与 CPU 版 Torch。全量测试将 Gymnasium 文件放入单独的 pytest 进程，避免测试收集过程提前导入可选包，影响已有延迟导入断言。

```bash
git rev-parse --verify 14a5eb7cf8bcf2212a9cd0f3a517ab7dc9b5e4e2
git rev-parse --verify 6c615fd573c68af34034e6058fc8681676ce9031
qa=$(mktemp -d)
python -m examples.assets.qa_snapshot --out "$qa/joint" \
  --base 14a5eb7cf8bcf2212a9cd0f3a517ab7dc9b5e4e2 \
  --vision 6c615fd573c68af34034e6058fc8681676ce9031
cd "$qa/joint"
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=""
export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
python -m pytest -q -ra -p no:cacheprovider -m 'not gpu_sim and not menagerie' \
  tests/asset_manager tests/integration tests/vision
python -m examples.assets.reproduce_pickcube --out "$qa/with-parts" --vision --trace-reads
python -m examples.assets.reproduce_pickcube --out "$qa/with-parts" --verify
```

## 指定核心的实际支持范围

Linux CPU，Python 3.13.5，Newton 1.8.0，Warp 1.19.0，MuJoCo 和 MuJoCo Warp 3.17.0，USD 26.8。原始模型探测按现有加载器与构建器编译。Agent 探测按默认控制器创建 `Empty-v1`、重置、执行一步并检查关节有限值。成功结果会核对实际求解器 `SolverMuJoCo` 或 `SolverSteel` 以及 CPU 设备。仅编译成功的条目没有附带接触正确性或长期稳定性结论。

| 资产和调用 | Newton MuJoCo Warp | Newton Steel |
| --- | --- | --- |
| Panda，原始 URDF | 编译成功 | 编译成功 |
| Panda，Agent | 步进成功 | 步进成功 |
| PickCube 中的桌面 GLB | 静态视觉编译成功 | 静态视觉编译成功 |
| SO100，原始 URDF | `shoulder_pan` 的 `actfrcrange` 无效 | 编译成功 |
| SO100，Agent | 步进成功 | 报告接触或约束行丢失。该次诊断含 297 行请求、256 行上限。 |
| 内置 xArm6 无夹爪，原始 URDF | 编译成功 | 关节摩擦行未启用 |
| 内置 xArm6 无夹爪，Agent | 步进成功 | 关节摩擦行未启用 |
| MS3 xArm6 无夹爪 v0.1.1，原始 URDF | 编译成功 | 关节摩擦行未启用 |
| MJCF `features.xml` 和 `ms3/cartpole.xml` | 两项编译成功 | 不能应用这些 MuJoCo 专有形状参数 |
| USD 转换版 Panda、Ant、Humanoid | 三项编译成功 | 不接受模型中的 MuJoCo 形状参数，包括 `mujoco:margin` |

26 次探测中原始模型编译成功 12 次，Agent 步进成功 4 次，明确的后端失败 10 次。两次独立执行的结果及文件树一致。省略外部 ZIP 后另跑的 24 项也与相应子集一致。xArm6 的惯量修正警告和部分关节速度限制警告留给物理线程评估。没有调整驱动、接触参数、行容量、求解器或任务行为。

## 复现实验及证据解释

样例在两个独立 Python 进程里完成预检、创建、固定初态、动作、局部重置、全量重置、重建、重复动作和关闭。第二个进程从另一目录的独立包副本加载，并在构建前离线核验第一份记录。固定种子为 137，局部重置仅选择世界 1，种子为 138。动作是两个世界的 `float32` 关节增量控制输入，每个元素取 0.025。换目录和同一次重建比较都检查状态、时钟、回报与终止字段，视觉实验另有 RGB、深度、分割和点云。

| 证据目录 | 后端与接口 | 换目录一致性 | 读取观测 |
| --- | --- | --- | --- |
| `replays/native` | 指定核心，MJWarp 原生 | 21 个数组逐项相等 | 未跟踪，2 个 XML 有完整字节证据，21 个未知 |
| `replays/archived-steel` | 指定核心与归档视觉，Steel | 45 个数组逐项相等 | 初建与重建都有 22 个文件发生正字节读取，逐部件来源不可用 |
| `replays/joint-mjwarp` | 协调分支与新版视觉，MJWarp | 45 个数组逐项相等 | 初建与重建都有 22 个相同路径发生读取，实际视觉部件可查 |
| `replays/joint-steel` | 协调分支与新版视觉，Steel | 45 个数组逐项相等 | 未跟踪，部件对应关系仍可核对，缺少观察的文件读取仍为未知 |

四组最大状态绝对差都是 0。这里只比较同一后端、同一主机、同一设置的两份独立构建。没有比较两个求解器之间的数值等价性。四次都只修改临时副本中的 `table.glb` 最后一字节，校验器定位到文件并给出预期和实际 SHA-256。原件保持完好。离线复核还会在内存中重新计算这个反例。

- Panda 和桌面共有 23 个文件。跟踪组中两份 XML 有解析器摘要，另 20 个文件有正字节读取，README 仅有声明。普通重置和视觉绑定窗口未观察到这组路径的正字节读取。没有开启观察的窗口用 `null`，不能据此推断是否发生了 mmap、缓存命中或异步上传。
- 四世界 SO100 和 xArm6 的 MJWarp 运行分别在初建、重建观察到 20 和 16 个相同文件。两者都有三份说明或许可文件保持未知。外部 xArm6 v0.1.1 仅解析 URDF 时，18 个文件中只有两份 XML 具有完整读取证据。用两个独立缓存复核同一归档成功。错误版本复核被拒绝。
- 新视觉组每代 27 个可见部件，11 个不同网格指纹，20 个纹理绑定。两个世界中四个指爪部件共用同一个 GLB，通过两个分割标签区分左右。桌面源文件有 4 个图元、2 个材质和 3 个编码图像。原始材质索引、编译后纹理和物理参数分别处理。缺失的逐面映射不推断。
- 对两个后端，两世界样例和四世界 wheel 实验的 v1 资产清单分别相同。交换 `run_sha256` 会失败，交换运行配置会诊断 `num_envs` 等字段差异。只使用 `manifest_sha256` 不能唯一识别实验。
- 观察时钟支持时，两个记录模式均会在读取环境前后校验它。`14a5eb7` 的独立异常注入验证了求解中断会拒绝发布观测，恢复快照或完整重建后又可继续。通过会话接口发起的生命周期操作若自身失败，该会话失效。工厂尚未返回时的资源释放仍由工厂负责。

## 回归记录

数据按单次运行列出，多个批次覆盖相同测试，不能相加作为唯一测试数。Linux 独立实验目录下的 `phase2/logs` 保留详细结果。证据包内 `qa/jobs.json` 给出筛选后的日志及可取得的来源信息。

| 批次 | 组合 | 结果 |
| --- | --- | --- |
| `00-archived` | 第一阶段资产与指定核心 | 182 通过 |
| `09-pinned` | `dc02fe2` 与指定核心、归档视觉，完整 CPU | 987 通过，2 跳过，91 未选，1 预期失败。Gymnasium 另 3 通过 |
| `12-joint-full` | `e1a2dcb` 与协调 `e1d83c8`、视觉 `22f6451`，完整 CPU | 1,028 通过，1 跳过，100 未选，1 预期失败。Gymnasium 另 3 通过 |
| `13-retry` | `14a5eb7`，修复后的故障边界与时钟 | 39 通过，4 GPU 用例未选 |
| `14-archived` | 交付运行代码，指定核心和归档视觉，完整 CPU | 990 通过，4 跳过，91 未选，1 预期失败。Gymnasium 另 3 通过 |
| `15-lib` | 最终资产分支独立运行 | Python 3.13 下 284 通过，4 跳过。Python 3.11 最小环境 239 通过，49 跳过 |
| `15-pinned` | 最终专项与指定核心、归档视觉 | 285 通过，3 跳过 |
| `15-final-joint` | 最终专项与协调 `14a5eb7`、视觉 `6c615fd` | 资产、集成和视觉共 371 通过，21 未选。单独运行资产专项 288 项全通过 |

旧基线不具备公开观测时钟、视觉来源导出或迭代监控时，相关测试按条件跳过。最小环境另缺少实际仿真依赖。全套回归的预期失败是核心已标记的异构世界对象复制用例。CUDA 不可用的测试跳过，GPU 与需要下载 Menagerie 的集合未启用。联合回归包含默认行为对照，比较不开启记录、仅资产、仅视觉和二者组合，覆盖 MJWarp implicitfast、discrete 与 Steel 的三世界轨迹、控制目标、局部重置、恢复、重复动作和重建。控制误差绝对容限为 `2e-5`，离散值按相等检查。

Ruff 格式、规则检查和 Pyright 严格模式通过。`14-current` 在补充 21 项反例之前测得 267 项通过，覆盖 2,785 / 2,959 条语句与 990 / 1,140 个分支，综合约 92.1%。仅统计该测试父进程，未声称所有代码路径均被覆盖。

## 代价与缓存

- 文件树采用按版本加锁、分阶段下载与原子发布。中断 ZIP 的 12 个竞争请求只发起一次续传。损坏修复的 12 个竞争请求只增加一次下载和一次解压。第六个文件解压后进程异常退出，未完成目录保持不可见，后续复用已验证归档。只读离线检查与活动租约保护均通过。所有损坏和清理测试只针对临时数据。
- 三轮九进程交错读写累计核对 9,036 次文件读取。测试中 24 个离线未命中与显式并发逐出有关，未观察到半发布的文件。活动租约下 `evict(wait=False)` 立即报告 `CacheBusyError`。
- 1,002 个文件的同进程交错对照中，完整记录中位耗时从约 896 ms 降至 526 ms，输出记录一致。另测 4,098 个文件，全图记录约 2.07 s。重复构建时两世界创建、重置和关闭启用历史后，MJWarp 和 Steel 的中位墙钟开销分别增加约 126 ms、150 ms。详细模式的独立进程峰值分别为 674.52 MiB 和 614.10 MiB，含仿真及 JIT 内存。详细方法和限制见[并发、性能与资源报告](phase2-reliability.md)。

## 交付物与后续评审

增量 Git bundle 的前提是本地已有 `61362a95`。wheel 在 `asset-branch/` 和 `core-75836858/` 中分开放置。两者文件名和包版本相同，分别对应资产分支原有核心和指定核心源码覆盖组合，均不含视觉实现。仅在隔离环境选择其中一个，避免覆盖正在使用的其他线程环境。两个版本的 27 个资产包文件及 65 个内置资源都与源文件逐字节一致。资产分支版重复构建哈希相同。安装后在源码目录外复核四世界 Panda 双后端及 SO100、xArm6 的 MJWarp 场景。Python 3.11.13 另在仅装 wheel 与 defusedxml 的环境中验证了来自 Python 3.13 的 10 份任务记录。

`ms4-assets-evidence.zip` 含四组原始与换目录复现数据、机器人记录、兼容矩阵、性能样本、校验脚本与 `README.zh-CN.md`。使用现有的外部 ZIP 可校验 27 份运行记录，省略它则验证 26 份。包内不重新分发外部 xArm6 模型。交付档案用于项目内部复验，未确认的分发授权保持未知。

请核心负责人评审[视觉与跨模块接口提案](vision-integration.md)中的四个用例。优先级最高的是加载端提供可选的真实读取凭据，以及独立物理与渲染场景之间的稳定部件来源映射。其次是异步消费者的完成信号与跨帧关联字段。现有同步方案无需变更公共 API。

**已知限制**　实测使用同一台 Linux 主机的不同目录、进程、缓存、解释器和安装方式。未验证第二台物理主机、GPU、跨求解器数值一致性或分布式文件锁。文件守卫检查操作边界，不能证明全过程从未写入。当前环境适配器读取共享 Newton 场景的单个机器人和保留的构建器。目录、校验、缓存与一般读取接口独立于 Newton。自定义表面、体网格与材料参数示例只验证依赖和内容一致性。未实现柔体求解、纹理像素归因或完整 PBR 转换。

[复现规范](experiment-evidence.md) · [完整样例](reproduce.md) · [API](api.md) · [验收清单](phase2-acceptance.md) · [开发日志](development.md)
