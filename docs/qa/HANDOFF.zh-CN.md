<!-- 记录首轮 QA 的实测范围、原始证据、复现路径与跨线程评审事项。 -->

# MS4 质量交接 · 2026-12-13

本文归档首轮结果。[R2 复测](R2-ACCEPTANCE.zh-CN.md)中腕部相机故障已消除，
CUDA 连续量仍需复核。当前支持范围见[联合验收](../ms4-validation/joint-r2.zh-CN.md)。

**联合验收未通过。** PickCube 的腕部相机输出会被同一视觉模块的反投影接口拒绝。
独立 CPU 探针在四种组合下复现了相同的物理轨迹。CUDA 短轨迹存在需要复核的连续量差异。
核心负责人保留发布决策权。

[分层入口与复现方式](README.md) · [起点、覆盖矩阵和风险清单](AUDIT.md) · [机器可读摘要](round1.json)

## 测试对象与原始证据

两端均使用 `codex/ms4-qa`。每个结果归属于执行时的 Git 提交。
Linux 的 `ms4-work/ms4-qa-experiments` 保存原件，包括失败、资源阻塞和复跑。
工作站的 QA 工作树在忽略目录 `benchmark_results/ms4-qa-20261213` 保留报告和选定证据。
原始日志含机器路径，未经脱敏请勿上传。

| 项目 | 实测来源 | 结果与证据 |
|---|---|---|
| 初始审计 | 核心 `75836858` | [审计及计划](AUDIT.md)，`repro.log`、`limit.log` |
| 隔离修复 | `1d3df0c2` | 单跑 1 通过，两种共同收集各 4 通过和 2 条原警告，见 `verify.log` |
| 快速入口 | `5acaebc9` | `fast5/report.json`，93 通过、6 未选、2 警告。QA 工具、QA 测试及两处测试改动通过 Ruff 检查，新增 Python 目录通过格式检查 |
| 标准入口 | `62979ada` | `standard1/report.json`，CPU 701 通过、1 严格预期失败、8 警告，另一个环境 32 通过、2 警告 |
| 完整 QA 入口 | `fec50df9` | `full1/report.json`，含 Menagerie 的 CPU 703 通过、1 严格预期失败、8 警告，GPU 75 通过、4 警告，PPO/Gymnasium 32 通过、2 警告。联合探针使总退出码为 1 |
| 原始 A–D 组合 | 同上，探针 `85c53e7f` | `full1/sources.json`，D 的模块套件 CPU 223 通过、6 警告，CUDA 10 通过。独立组合结果另列 |
| 快速物理 | `1d3df0c2` | `quick.json`、`quick.md`、`quick.log` 和 `verified-quick.json`，1,080 秒 |
| 实际集成 | `0adc296df4469bc6db2aeac1f5854e4d71bfa95c`，QA `989eda64` | `integration1/report.json`，包括 `30ed8752` 的时钟读回和后续录制示例。两提交间仅新增示例和测试 |
| 集成补测 | `e2f6a1cf71eef7c26c22cb9788d81682b37c7b32`，QA `5acaebc9` | 对比 `0adc296d` 仅增加测试文件。CPU 上 implicitfast、discrete 和 Steel 组件隔离共 3 通过。另做 A、C 的 CUDA 交错复测 |

各行的用例有重叠，不能相加。入口开发期间 QA 自测数量变化。
标准和完整入口的 CPU pytest 共同收集 Agent 与 Gymnasium。PPO 使用 Python 3.12.11，
同时复核该解释器的 Gymnasium。其余主要检查使用 Python 3.13.5，Newton 1.8.0，
MuJoCo 与 MuJoCo Warp 3.17.0，Warp 1.19.0，NumPy 2.5.1，RTX 5090。
pytest 预期失败仅限异构 actor 复制的 `NotImplementedError`。
保留 Gymnasium 无界 Box、惯量修正和底层求解告警。部分 Steel 测试主动制造容量不足，
需结合触发用例看原始日志。快速物理日志有 317 行线搜索达到上限的提示，行数不代表失败世界数。

## 请求评审的问题

### QA-07 · 高 · Vision 与 Core

在集成源码根目录、CPU 环境下执行下列代码。实际调用采用相机给出的相机到世界矩阵。
对种子 2800，首帧的中心像素就会抛出 `ValueError`。已在集成提交上单独复现，见
`minimal-wrist.log`。该问题影响依赖相机标定的坐标转换。

```python
from mani_skill.envs import make
from mani_skill.vision.env import VisionEnv
from mani_skill.vision.pick_cube import pick_cube_cameras

task = make("PickCube-v1", num_envs=2, physics_backend="newton.mj_warp:cpu",
            control_mode="pd_joint_delta_pos", obs_mode="state", max_episode_steps=3)
with VisionEnv(task, pick_cube_cameras(80, 60),
               obs_mode="rgb+depth+segmentation+pointcloud") as env:
    env.reset(seed=[2800, 45])
    frame = env.capture()["wrist"]
    frame.camera.intrinsics.unproject([[40, 30]], 0.2, frame.camera_to_world.numpy()[0])
```

- 对 `[2800, 45]` 和分成双世界的 0–31 共 34 个固定初态，腕部 10 个被拒，固定视角 0 个被拒。
  这是一个有意选择的样本集，不代表总体故障率。独立归档见 `wrist.json`，集成版见 `wrist-merged.json`。
- `projection.py` 从同一物理状态重跑 `place_cameras`，返回矩阵与相机读回逐元素相等。
  种子 2800 的手部四元数范数为 0.9999996141，组合后为 0.9999996318。
  旋转矩阵的 `max(abs(R.T @ R - I))` 为 2.80105e-6，超过 `camera.rigid` 的 2e-6。
  证据支持非单位四元数经 float32 变换组合后转换为旋转矩阵这一解释。
- 建议仅在渲染副本校验并归一化有限、非零四元数，使渲染光线、点云和导出矩阵共享同一姿态。
  请复测 project、unproject、变换可逆性和物理状态不变性。QA 保留原刚体判据。
  失败时探针额外用原始射线和深度检查全部有效点，仍将该轮记为失败。

### QA-03 · 高 · 物理基准维护者

[最小复现](AUDIT.md#findings-at-entry)已在 Linux 执行。481 帧合成输入中，一个 NaN 使
关节反弹率从 0.6 变为 0。建议在指标聚合前检查所有世界输入形状和有限性。
尚无证据证明历史录制含此污染。原始容差、数据和物理实现均未改动。

### QA-01、QA-02 · 测试集成

核心集成分支的 `c7268074` 已独立处理 Gymnasium 子模块缓存。
合入 QA 时只需要保留一份等价修复。QA 另把 BoxSpec 构造放进依赖不可用的阶段。
集成提交 `0adc296d` 的多轴 CUDA 参数仍缺标记，建议采纳 QA 的参数标记修复，
避免 `-m gpu_sim` 漏收。
新增预期失败、跳过、缺少测试结果、XPASS 和资源不可用均会阻止正常通过。

## PickCube 联合验证

首轮使用隔离归档。A 为核心，B 叠加资产，C 叠加视觉，D 同时叠加两者。
随后在 `0adc296d` 的四份相同归档上分别打开对应功能。两轮均记录 `sources.json`。
每个设备和组合的 `runtime.json` 包含实际配置、运行版本和数据摘要。B、D 另存
Panda 和桌面的内容版本及清单。C、D 使用 80 × 60 的前置和腕部相机，
读取 RGB、深度、分割和世界坐标点云。

采用 Panda 的 `pd_joint_delta_pos`，两世界初始种子为 2800 和 45，
分别覆盖任务成功和未成功。用种子 36 生成三步动作，录制后从磁盘读回。
第一步后仅重置世界 0，世界 1 在第三步触及时限。核对未重置世界、随机数恢复、
关节、刚体、奖励、成功、终止、截断、时钟、快照恢复、重建及关闭。
集成版额外检查公开的观测时钟和场景代数。

| 源码与设备 | 模块选择 | A、B | C、D 各自反投影错误数 | 同设备轨迹 |
|---|---|---|---:|---|
| 隔离归档 CPU | 223 通过 | 通过 | 9 | 精确一致 |
| 隔离归档 CUDA | 10 通过 | 通过 | 4 | 需复核 |
| 集成 CPU | 334 通过、8 警告、41 未选 | 通过 | 9 | 精确一致 |
| 集成 CUDA | 41 通过、0 警告、152 未选 | 通过 | 4 | 需复核 |

表中的错误数按回放边界和世界累计，含重复初态，不等于不同缺陷数。
集成选择增加了环境、集成、Agent 和控制步测试。首次集成运行取得 CPU 结果，
GPU 0 的共享锁被占用，五个 GPU 作业受阻。旧版入口又尝试读取缺失的输入，
产生两项派生失败。`5acaebc9` 已将缺输入的比较归类为阻塞，并加入测试。
保留 `integration1` 原件。使用相同 QA 提交和完整来源清单，等待取得设备锁后，
仅补跑被阻塞的 GPU 作业。复用未改动的 CPU 记录，见 `integration-gpu`、
`retry-integration.py` 和 `retry-integration.log`。两轮均因相机错误返回非零。

### QA-08 · 待评估 · CUDA 连续量

- CPU 上 AB、AC、AD、BD、CD 五对的全部检查量差值为零。原始、恢复和重建轨迹一致。
  两份源码的 CPU 物理轨迹也逐元素相同。
- 同卡上奖励、离散事件和时钟完全相同。隔离归档和实际集成的连续量最大配对绝对差
  分别为 4.425e-7 和 4.217e-7。两次常规重置形成的逐坐标范围存在不相交项。
  恢复与重建单独比较，不用这些结果扩大对照范围。
- 隔离归档的额外复跑见 `repeat2/four-controls.json`。将同配置常规对照增至四次，
  仅 AC 仍有 33 个不相交的数组元素，最大间隔 1.490116e-8。部分字段包含相同物理量。
  这些结果不能判定视觉造成偏差，也不能证明等价。
- 在 `e2f6a1cf` 用同卡独立进程按 ACCACAAC 顺序补测，每种配置四个进程，
  每个进程计入两次常规重置。初态、动作、事件、时钟和奖励一致。两组八次观测的
  逐元素范围全部重叠。最大速度配对差 4.425e-7，两组内部也都出现该幅度的变化。
  见 `e2-controls/summary.json`。这支持继续追踪同配置波动，不能消除首轮的复核要求。
  四个 C 进程各记录 4 次反投影错误，均以 1 退出。分析脚本退出 0 只代表对照计算完成。
- 两套源码的 CPU 与 CUDA 原始回放均通过事件和时钟检查。最大状态差 2.20537e-6，
  最大奖励差 9.68575e-8。跨设备结果见 `devices.json` 和 `integration-gpu/devices.json`。
  第一份是用 `62979ada` 的工具对 `full1` 做的补充检查。

## 物理与工程证据

快速对照以 `31d901be` 的原始 `quickClose.json` 为锚，启用容量检查并使用同卡、同版本、
实时 MS3 和相同参考清单。共 27 通过、22 持续超差、19 仅记录、0 执行错误。
68 个判定没有变化。转动与移动关节轨迹、抽屉超调、原生限位冲击及 0.2 kg 抓取仍待解释。
历史完整基准的 27 项未解释超差和性能段错误 906 仍开放。这次没有重跑完整物理套件。

`full1` 原始报告将四个任务的嵌入式提交号变化列为 review。逐字段复核后，
`7a12a262` 将与各自报告头一致的干净 Git 标识单列为 `provenance_changes`，原值保留。
`verified-quick.json` 有 4 个来源变化、0 个数值变化。合成副本仅改变一个 PickCube 种子的成功标志，
`fault2.json` 仍返回 review 和非零退出。源文件未被替换。

| T2 世界数 | 旧 → 本轮环境步/秒 | MS4 显存 MiB | 本轮忙卡重试 |
|---|---:|---:|---:|
| 1 | 790 → 791 | 630 → 630 | 3 |
| 1,024 | 422,329 → 419,395 | 1,110 → 1,110 | 0 |
| 4,096 | 817,776 → 804,005 | 2,614 → 2,614 | 1 |

共享显卡有其他进程，不能将这些差别归因于代码。4 次 GPU 生命周期采样的本进程显存最高
630 MiB，关闭后的首末显存和文件描述符变化均为零。32 次 CPU 复测的首末关闭后 RSS 相差
+9.09 MiB，末值约 624.45 MiB，中间有回落，文件描述符无净增长。见
`full1/stability-cuda.json`、`retention-32.json`。尚不能证明长时间无泄漏。

## 安装与使用

- 核心 Wheel 的 137 个包文件和集成 Wheel 的 169 个包文件均与源码逐字节匹配，
  各有 65 个 `mani_skill/assets` 文件。两套独立安装分别解析出 26 和 41 个包，
  通过 `uv pip check`、库外隔离导入和 CPU 冒烟。见 `wheel-6/wheel.json` 和
  `integration-wheel/wheel.json`。两次解析均使用从同一锁导出的版本约束。
- 在集成源码和安装后的解释器上执行同一 `examples/integration/pickcube.py`。
  核对 `recording` 与 `recording-installed`，六个 NPZ 事件文件的 SHA-256 全部一致。
  资产清单仅 `framework` 和 `manifest_sha256` 有差异，Wheel 无源码仓库提交号。
- 离线缓存最初缺少 h5py 等解析元数据。无限定版本的在线安装尝试在 20 分钟下载预算后停止。
  已保留 `wheel-1` 至 `wheel-6` 的逐次记录。3.11 和 3.12 全开发环境的离线同步缺少 SciPy，
  3.12 的 PPO 测试使用现成独立解释器。未宣称全 Python 版本或无约束安装通过。
- 手动 CI 的 YAML 已解析，未在 GitHub 执行。QA 不修改发布工作流、公共依赖或锁文件。

## Linux 复现

以下命令从服务器个人项目的 `ms4-work` 目录启动，使用本轮隔离环境。
公共脚本启用出错退出并切换到核心目录，因此初始化后明确返回 QA 目录。
完整和集成入口都将保留非零退出码，建议分别执行。先检查显卡再选择单卡，
本轮快速物理的历史对照要求相同 GPU。不要复制历史 JSON 充当候选。

```bash
source "$PWD/results/m3-discrete-20261212/common.sh"
cd "$w/ms4-qa"
E="$w/ms4-qa-experiments"
H="$w/results/ms4-foundation-20261212"
P="$E/venv/bin/python"
OPT="$H/../ms4-foundation-audit-20261212/optional:$r/env/site"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" UV_CACHE_DIR="$w/uv-cache" UV_OFFLINE=1
export MS_ASSET_DIR="$w/ms3-ref/assets"
run=$(mktemp -d "$E/check-XXXXXXXX")
ppo=(--ppo-python "$PY" --ppo-path "$OPT" --locked-deps)
"$P" -m tools.qa.run fast --out "$run/fast"
"$P" -m tools.qa.run standard --out "$run/standard" "${ppo[@]}"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
```

下列完整入口读取本轮另行实测的 `quick.json`，会核对生产输入。重新采集 68 项时把
`--candidate "$E/quick.json"` 替换为 `--ms3-python "$w/ms3-ref/.venv/bin/python"`。
实时采集需要额外的单卡时间。请保留新输出和原件。

```bash
GPU=0
"$P" -m tools.qa.run full --out "$run/full" "${ppo[@]}" \
  --gpu "$GPU" --lock-dir "$r" --baseline "$H/quickClose.json" --candidate "$E/quick.json"
```

实际集成版本单独执行。必要时先从服务器的集成仓库取回所列 Git 对象。

```bash
rev=0adc296df4469bc6db2aeac1f5854e4d71bfa95c
git cat-file -e "$rev^{commit}" || git fetch "$w/ms4-integration" "$rev"
"$P" -m tools.qa.run integration --revision "$rev" --gpu 0 --lock-dir "$r" \
  --out "$run/integration"
```

交错对照使用实验目录内的脚本。以下命令在新的输出目录生成独立副本，
分析器使用共享锁和物理卡 0，每个子任务启动前重新检查负载。

```bash
follow=e2f6a1cf71eef7c26c22cb9788d81682b37c7b32
git cat-file -e "$follow^{commit}" || git fetch "$w/ms4-integration" "$follow"
"$P" -m tools.qa.exports --revision "$follow" --out "$run/e2-src"
(cd "$run/e2-src/D" && PYTHONPATH="$PWD" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$P" -m pytest -q -p no:cacheprovider tests/integration/test_component_isolation.py --tb=short)
cp "$E/e2-ac.py" "$run/"
"$P" "$run/e2-ac.py" "$r"
```

## 下一次验收

1. 请 Vision 与 Core 评审 QA-07。修复后在新提交上重跑最小样例、34 个初态、
   双设备矩阵和安装版示例，要求相机读回可由公共 API 使用。保留旧失败作为对照。
2. 请物理负责人评审 QA-03 和 QA-04，分别处理输入有限性、未解释偏差和完整基准的中断。
   当前 QA 检查能识别输入缺失与种子结果漂移，无法还原历史聚合前丢失的信息。
3. 合入测试时核对 QA-01 的重复改动、QA-02 的 GPU 选择和主分支上新增的严格预期失败。
   首轮未改生产源码、公共依赖、锁文件、容差或历史数据。没有推送、创建 PR 或发布。
4. 后续窗口补做无版本约束安装、Python 版本矩阵、长时资源采样与完整物理回归。
   先固定新集成提交，再以同一测试选择对照旧报告。不得把少跑的项目标为已修复。
