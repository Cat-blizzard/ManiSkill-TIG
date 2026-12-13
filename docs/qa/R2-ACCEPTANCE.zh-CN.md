<!-- 记录 R2 锁定源码的独立验收、依赖误报修复和原始证据。 -->

# R2 联合验收与依赖记录复核

2026-12-13，Linux。**结论为 `attention`**。PickCube-v1 四种模式在 CPU 和
CUDA 均完成。选中的 554 个测试全部通过，腕部反投影故障在本次覆盖内未复现。
CUDA 连续状态仍需复核。此结论仅覆盖下述短轨迹与专项选择，发布决策由 Core 负责。

[机器可读摘要](r2-acceptance.json)保留两轮报告摘要、来源、资产摘要、各量最大差、
检查范围和未决项。原始报告未改写。[第一阶段](R2-STAGE1.zh-CN.md)和
[首轮问题记录](HANDOFF.zh-CN.md)保留先前失败。

## 来源与两轮执行

| 项目 | Git 对象 |
|---|---|
| A–D 共同源码 | `47d8bdeb092b4b1fae62244156fbf27c45807ef3` |
| 源码树 | `2f62be69be352b1e3a544c8bd52fa9077a8fe484` |
| 首次验收 QA | `e178ada0d3294f540d34b06816b9c25fe0025a04` |
| QA-09 修正 | `3bfa1e6147b6a8fa4f53bc842718066990f49516` |
| 复测 QA，含类型清理 | `0a70769165b825ae2300e516e310ec9707cbff7c` |

两轮均以干净 QA 提交驱动 `git archive`。A 为状态，B 开启资产记录，C 开启视觉，
D 同时开启两项。四份源码仅切换运行配置。探针摘要与目标提交内版本相同。
测试收据插件和新版依赖采集函数由 QA 放入临时测试副本。导出目录内没有 Git，
`runtime.json` 中源码提交为空，须关联同轮的 `sources.json`。未合并或修改联合工作树。

- 首轮 `final-47d8bdeb/main` 使用 Python 3.13.5。CPU 498 通过，8 警告。
  缺少 Torch 导致 `tests/vision/test_learning.py` 整个模块跳过。pytest 退出 0，
  QA 判定收集不完整。CPU 四模式仍通过，CUDA 当时受锁阻塞。
- 两轮的 `combined` 均使用同一个隔离 Python 3.12.11，按 `qa-support.txt` 复用只读依赖。
  两次均因卡 2 不可用退出 1。首次遇到共享锁，复测时已使用 8,486 MiB。
  两份原始 `attention` 均保留。首轮补测目录为 `complete`。复测的 `complete` 等待约
  10 分钟超时，保留为 `incomplete`，没有启动 GPU 作业。之后 `reserved` 获得空闲卡。
  两轮补测均复用同轮已实测的 CPU 文件，重新导出并核对来源后只补测阻塞的 CUDA 阶段，重做比较。
  `summarize.py` 逐一核实了复测中复用的 27 份来源及 CPU 文件的 SHA-256。
  每个 GPU 任务都通过原共享锁和空闲检查，仅使用物理卡 2，进程内为 `cuda:0`。
  设备为 RTX 5090，驱动 580.95.05，两轮 UUID 相同。
- 两轮完整选择均为 CPU 501 通过、8 警告，CUDA 53 通过、0 警告。
  无失败、跳过、xfail 或 XPASS。独立无标记筛选收集得到 554 项，两集合交集为空，
  并集逐项相等。包含资产 295、环境 96、视觉 89、集成 33、仿真 29、智能体 12。
  实测光学位姿 CPU 2 项、CUDA 4 项，含图捕获开关，并核对多轴关节 CUDA 参数。
  首轮另显式运行 `tests/vision/probe_interrupted.py`，CPU 4 项、CUDA 2 项通过。
  这 6 项未计入 554，未随 QA-09 重跑。
- CPU 警告为 Gymnasium 6 条和 xArm6 无夹爪的 Newton 惯量修正 2 条。
  `negative.log` 单独执行 3 个负向用例，复现 4 条非法光学位姿输出和
  2 条 Steel 容量溢出，数量与模块日志一致。Panda 关节速度限制被求解器忽略的
  原生日志仍保留。上述原生输出未计入 pytest 警告。

## QA-09 · 高 · 分发包版本被覆盖

原来三个入口遍历所有分发包并按名称覆写版本。旧报告保留最后一项，
解释器却优先从前面的搜索路径加载模块。执行环境有 8 组同名分发包。
逐个比较路径和版本，5 组版本不同，另 3 组版本相同但安装位置不同。

| 分发包 | 旧记录 | 实际优先版本 |
|---|---|---|
| NumPy | 1.26.4 | 2.5.1 |
| SciPy | 1.15.3 | 1.18.1 |
| Gymnasium | 0.29.1 | 1.3.0 |
| cloudpickle | 3.1.3 | 3.1.2 |
| contourpy | 1.4.0 | 1.3.3 |

`tools/qa/packages.py` 统一采集启动器、pytest 与 Wheel 探针的依赖。
遇到归一化后重名的分发包用 `importlib.metadata.version` 解析，保留全部候选来源。
同时记录解释器、搜索顺序与已加载的普通顶级模块文件。分发包和导入名可能不同，
实际加载位置另查 `loaded_modules`。原始收据包含本机路径，未纳入 Git。

复测的 `resolve.py` 独立导入 8 组包并核对来源。CPU 和 CUDA 测试实际加载了表中
前三个包，均来自首个候选位置。后两项的版本由独立导入核实。
`fast` 的 3.13 主进程未找到 Gymnasium，测试子进程从 `--optional-dir` 加载
1.3.0。两个独立解释器按相反顺序搜索模拟安装路径，模块版本、分发包版本和候选顺序同时反转。
修正初稿有 1 条冗余判断的类型诊断及格式问题，见 `v1-*`。清理后重跑 `v2-*`。

| 工具验收 | 结果与证据 |
|---|---|
| 最小隔离复现与 QA 自测 | `tests/qa/test_packages.py` 覆盖 `-I -S` 同名包和真实 pytest 子进程。3.12 和 3.13 各 64 通过，见 `qa312.log`、`v2-tests.log` |
| Ruff 与 Pyright 1.1.411 | 18 个 QA 文件检查和格式通过。严格 QA 18 文件、联合专项 102 文件、默认 175 文件均为 0 错误、0 警告，见 `v2-*.json`、`v2-ruff.log` |
| 快速检查 | `fast` 113 通过、6 未选、2 警告 |
| Wheel | 联合副本使用 `--locked-deps`。180 个包文件含 65 个资产，基础和扩展隔离安装分别发现 26、41 个分发包，无重名，见 `wheel/wheel.json`。未测在线解析 |

## PickCube-v1 的独立判断

两个环境，Panda，`newton.mj_warp` 与 `newton.warp`，240 Hz 物理、60 Hz 控制，
`pd_joint_delta_pos`，初态种子 2800、45，动作种子 36。第一步后只重置环境 0，
环境 1 在第三步达到时限。比较原始、快照恢复和环境重建，检查关闭及重建后
`binding_generation` 从 1 递增到 2。
资产记录 B 与 D 的 Panda 和桌面摘要一致。C 与 D 均读取固定相机和腕部相机的
80×60 RGB、深度、分割与点云。录制和回放另由联合用例覆盖。

**QA-07 在指定范围通过。** 首轮对锁定版本重做旧样例的 34 个 CPU 初态
（2800、45、0–31）。历史 `0adc296d` 腕部 10/34 拒绝，本次 0/34，固定相机
两次均 0/34。腕部最大正交误差从 3.6211e-6 降至 3.3435e-7。两轮联合实测中
CPU 和 CUDA 的 C、D 均无反投影异常。依赖记录改动前后 CPU 轨迹、初帧数组、
动作和运行配置一致。3.13 的 CPU 轨迹与初帧数组也与两次 3.12 运行相同。

独立复算使用 `independent.py` 的状态索引 1、3、4，跳过局部重置边界。
从立方体和目标距离、关节速度、抓取标志重算成功、终止、截断和归一化奖励。
每轮 CPU 72 个、CUDA 96 个事件样本完全吻合，包含重复回放。跨设备按回放类型
对齐，离散事件、抓取标志及相对时钟一致。该短轨迹包含初始成功与失败，
未出现真实抓取。不能据此判断完整抓取任务质量。

独立视觉复核从 TCP 和 0.1034 m 的手部标定偏移重建腕部外参。
每设备 C、D 初帧共 34,678 个有效像素样本，包含两模式的重复视野。
复测中 CPU 和 CUDA 的最大 XYZ 误差分别为 3.9011e-7 m、2.6573e-7 m，
最大重投影误差为 1.5373e-5、1.2516e-5 像素。跨设备初帧分割全部像素一致，
共同命中位置的 RGB 通道最大差 1，固定与腕部深度最大差分别为 2.3246e-6 m、
1.8924e-6 m。
`frames.npz` 仅保存初帧，运行中另有逐次读回断言。跨设备深度差与单设备
反投影误差分别记录，未互换判据。

**QA-08 维持复核。** CPU 的 AB、AC、AD、BD、CD 五对比较均为零差异。
CUDA 同设备各模式的初态、奖励、事件及时钟一致。独立比较进程退出 2，
整体退出 1。离线从原始数组重做 CPU 和 CUDA 比较，两个比较文件均逐字节一致。

| 同卡比较 | 需复核的模式对 | 最大配对差 | 最大常规重复跨度 | 最大区间间隙 |
|---|---|---|---|---|
| 首轮 CUDA | 5/5 | 5.1409e-7 | 4.2174e-7 | 6.3330e-8 |
| 复测 CUDA | 5/5 | 4.2174e-7 | 4.2174e-7 | 7.4506e-8 |

表中是不同连续数组的最大绝对值，单位取决于分量。复测状态向量最大配对差为
3.7113e-7，关节速度为 4.2174e-7。跨设备比较单列，状态和奖励最大绝对差分别为
2.2054e-6、9.6858e-8。

CUDA 每轮每模式仅两个常规重置样本，恢复与重建单独比较。两轮探针、源码、
设备、运行配置、动作和解释器相同，另合并每模式四个常规样本评估区间重叠，
保留原判定。合并后 BD 无分离区间，AB、AC、AD、CD 各有
6、9、8、4 个数组位置的区间不相交，最大间隙为 8.1640e-9。
坐标可能在不同数组中重复出现。这些样本无法证明统计等价，也不能将差异归因于
视觉或资产。建议 Core 如需判断因果，预先确定重复次数和统计判据，再做同卡随机
交替对照。未改默认参数、容差或历史数据。

本轮未执行大型物理套件、长期稳定性或独立训练。所选视觉单测包含每设备
104 条转换的短学习样例。`physics` 只校验历史材料，历史快速对照的 22 项超差
中仍有 5 项未解释。此次结果不能替代新版物理回归或性能评估。

## 复现与证据

将 `MS4_PROJECT_ROOT` 设为包含 `ms4-work` 与 `ManiSkill-TIG` 的项目目录。
以下命令在服务器从现有 QA 仓库创建独立副本。先检查卡 2，只有在该卡可用时
运行集成命令。进程内部仍会逐项获取 `device-2.lock` 并复查占用。若设备忙，
保留 `blocked`。不得将其计为通过。

```bash
set -eu
w="$MS4_PROJECT_ROOT/ms4-work"
e="$w/ms4-qa-experiments"
t="$e/r2/final-47d8bdeb"
opt="$w/results/ms4-integration-20261213/optional"
locks="$w/results/m3-discrete-20261212"
py="$t/all-env/bin/python"
main="$w/../ManiSkill-TIG/.venv/bin/python"
qa=0a70769165b825ae2300e516e310ec9707cbff7c
rev=47d8bdeb092b4b1fae62244156fbf27c45807ef3
out=$(mktemp -d "$e/check-r2-XXXXXXXX")
git clone --no-local --no-checkout "$w/ms4-qa" "$out/runner"
cd "$out/runner"
git checkout --detach "$qa"
git fetch "$w/ms4-joint-r2" "$rev"
test "$(git rev-parse "$rev^{tree}")" = 2f62be69be352b1e3a544c8bd52fa9077a8fe484
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
export WARP_CACHE_PATH="$w/warp-cache" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
PYTHONPATH="$PWD" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$py" -m pytest -q -p no:cacheprovider tests/qa
PYTHONPATH="$PWD" "$main" -m tools.qa.run fast --optional-dir "$opt" --out "$out/fast"
nvidia-smi -i 2 --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
PYTHONPATH="$PWD:$opt" "$py" -m tools.qa.run integration --revision "$rev" \
  --gpu 2 --lock-dir "$locks" --out "$out/combined"
```

独立工具验证可在上面的 `nvidia-smi` 之前执行。请在子 Shell 中运行以下代码，
以保留 QA 运行器的当前目录和环境。集成命令遇到 `review` 时应返回非零。

```bash
(
git clone --no-local --no-checkout "$w/ms4-joint-r2" "$out/joint"
git -C "$out/joint" checkout --detach "$rev"
git archive "$qa" tools/qa tests/qa | tar -xf - -C "$out/joint"
cd "$out/joint"
export PYTHONPATH="$PWD:$opt" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export VIRTUAL_ENV="$(dirname "$(dirname "$main")")" PYRIGHT_PYTHON_FORCE_VERSION=1.1.411
export PATH="$VIRTUAL_ENV/bin:$PATH"
ruff check tools/qa tests/qa
ruff format --check tools/qa tests/qa
pyright --pythonpath "$main" tools/qa tests/qa
pyright --pythonpath "$main" tests/{asset_manager,vision,integration,qa,parity} tools/qa \
  examples/{assets,vision,integration} tests/agents/test_agent_core.py tests/sim/newton/test_multi_axis_joint.py
pyright --pythonpath "$main"
"$main" -m pytest -q -p no:cacheprovider tests/qa
PYTHONPATH="$PWD" "$e/venv/bin/python" -m tools.qa.wheel --locked-deps --out "$out/wheel"
)
```

证据根目录为 `ms4-work/ms4-qa-experiments/r2`。选定证据包与同名目录并存。
原始解释器、源码副本及 Wheel 二进制留在服务器，压缩包仅收录记录和复核脚本。

| 目录与同名 .tgz | SHA-256 |
|---|---|
| `final-47d8bdeb` | `896d7417f12875823cd790d3158ac08269a5fbb32ba11e5887f6c8e0abc12fe5` |
| `qa09-47d8bdeb` | `4dc9c3fac6932580c9804bac3aa42796e6d957b1ab140386b9380fe82741bbdb` |

- 首轮看 `acceptance.json`、`imported.json`、`wrist.json` 和 `interrupted-*.pytest.json`。
- 两轮均看 `combined/report.json` 的原始阻塞，再看首轮 `complete` 或复测 `reserved` 下的
  `report.json`、`modules-*.pytest.json`、`{cpu,cuda}/comparison.json`、各模式
  `runtime.json`、`trajectory.npz`、`devices.json` 和独立复核日志。
- 复测的 `validation.json` 保存分组差异，`duplicates.json` 保存重复包解析证据，
  `source_audit.log` 核对联合副本差异，`offline.json` 记录比较复算。
  `recheck.py` 仅用于当时受阻的阶段。复核脚本会新建结果文件，重做时请使用副本。
