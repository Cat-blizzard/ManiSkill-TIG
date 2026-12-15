<!-- 可由 QA 在已有 Linux 依赖上独立运行的命令。 -->

# Linux 独立复验

联合整改 R2 的 80×60 双相机、图重放和 QA Case C 复验见 [QA-07 专项报告](QA-07.zh-CN.md)。当前流程见 [R3 视觉组件复验](R3.zh-CN.md)。下文同时保留第二阶段独立组合的复验参数。

以下命令使用 Bash。默认只运行 CPU。项目环境、依赖及设备锁沿用服务器现状。其他 Linux 机器用自己的已有 Newton 环境替换解释器路径。测试结果与归档写入新目录，执行前确保所需 Git 对象在本地。无需切换公共分支或执行网络下载。

## 导出联合副本

```bash
set -euo pipefail
umask 077
# MS4_PROJECT_ROOT 指向包含 ms4-work 与 ManiSkill-TIG 的项目目录。
ROOT="$MS4_PROJECT_ROOT"
WORK="$(git rev-parse --show-toplevel)"
RUN="$ROOT/ms4-work/ms4-vision-runs"
PY="$ROOT/ManiSkill-TIG/.venv/bin/python"
PT="$ROOT/tig-newton18-shared/.venv/bin/python"
D=$(mktemp -d "$RUN/phase2/qa.XXXXXXXX")
mkdir -p "$D/tmp"
export TMPDIR="$D/tmp" MS_ASSET_CACHE="$D/assets" MS_ASSET_OFFLINE=1
export WARP_CACHE_PATH="$RUN/cache/warp" CUDA_CACHE_PATH="$RUN/cache/cuda"
export XDG_CACHE_HOME="$RUN/cache" MPLCONFIGDIR="$RUN/cache/mpl"
export TORCH_HOME="$RUN/phase2/cache/torch" TRITON_CACHE_DIR="$RUN/phase2/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$RUN/phase2/cache/inductor"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
unset DISPLAY WAYLAND_DISPLAY
export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1

cd "$WORK"
git branch --show-current
git rev-parse HEAD
export PYTHONPATH="$PWD:$RUN/extra"
"$PY" -m examples.vision.joint_archive --out "$D/pinned"
cd "$D/pinned"
export PYTHONPATH="$PWD:$RUN/extra"
cat VISION_SOURCES.json
```

默认从当前 Git 工作树的 `HEAD` 一次性解析核心、资产、视觉三者的提交，使用 `git archive` 导出已提交源码。目标目录必须不存在。对集成核心执行跨版本覆盖仍需 `--replace-components`。单独设置 `--without-assets` 仅用于隔离诊断。当前 `tests/vision/test_asset_run.py` 要求资产模块真实存在，缺少它时应报告收集失败。

复验早期独立版本时需要本地存在全部历史对象。用 `--core 75836858 --assets 61362a95 --vision 7e6ffed9` 选择 R3 实测的历史组合。不要混用该旧核心和当前视觉代码。公开的单提交快照可以直接运行默认导出，无需获取历史对象。

## CPU 回归、录制与几何

```bash
"$PY" -m pytest -q -ra -p no:cacheprovider -m 'not gpu_sim' --tb=short \
  tests/vision tests/asset_manager/test_recording.py \
  tests/asset_manager/test_integration.py tests/envs/test_pick_cube_training.py
"$PY" -m examples.vision.asset_run --out "$D/newton"
"$PY" -m examples.vision.asset_run --out "$D/osmesa" --solver steel \
  --renderer osmesa --replay "$D/newton/binding-1.json"
for backend in newton osmesa; do
  "$PY" -m examples.vision.asset_run --out "$D/$backend" --verify
  "$PY" -m benchmarks.vision.calibration --renderer "$backend" \
    --out "$D/calibration/$backend.json"
done
"$PY" -m examples.vision.inspect_run "$D/newton" "$D/osmesa" --out "$D/pickcube.html"
"$PY" -m examples.vision.export --out "$D/point-cloud" --width 320 --height 240
```

`examples.vision.export` 是独立示例，会创建自己的场景并输出 PNG、原始数组及着色 PLY。需要离线检查同次实验的时间对应关系时，使用 `asset_run` 目录和回放页。回放工具也可单独用 `python examples/vision/inspect_run.py DIR --out NEW.html` 运行，不需要导入仿真库。已有联合副本中可对解压后的实验目录直接执行 `--verify`。

### 可选包隔离检查

此处单独复验较早的 `22f64512` 视觉实现及配套核心。该版本允许缺失资产模块。第一组提供 OSMesa 和 Gymnasium，第二组额外隐藏视觉实验的可选包并检查后端选择。每次都启动新解释器。其余步骤仍从 `$D/pinned` 执行。

```bash
(
  cd "$WORK"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m examples.vision.joint_archive --core 75836858 --without-assets --vision 22f64512 \
    --out "$D/no-assets"
  cd "$D/no-assets"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m pytest -q -ra -p no:cacheprovider -m 'not gpu_sim' tests/vision
  unset PYOPENGL_PLATFORM
  export PYTHONPATH="$PWD"
  "$PY" -m pytest -q -ra -p no:cacheprovider -m 'not gpu_sim' --tb=short \
    tests/vision tests/envs/test_backend_selection.py
)
```

### 分支交叉检查

下例只导出组件目录。核心的集成测试直接使用该核心归档自带的代码。可将两个引用换成表中另一对重复验证。

```bash
(
  cd "$WORK"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m examples.vision.joint_archive --replace-components \
    --core 14a5eb7cf8bcf2212a9cd0f3a517ab7dc9b5e4e2 \
    --assets e1a2dcb691668212c0dda1bb0ae5a9ec46c293c9 \
    --vision 6c615fd573c68af34034e6058fc8681676ce9031 --out "$D/forward"
  cd "$D/forward"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m pytest -q -ra -p no:cacheprovider -m 'not gpu_sim' \
    tests/integration tests/vision/test_lifecycle.py tests/vision/test_asset_run.py \
    tests/vision/test_synchronization.py tests/asset_manager/test_visual.py \
    tests/asset_manager/test_session.py
  "$PY" -m examples.vision.asset_run --out "$D/forward-record"
  env PYTHONPATH="$PWD:$RUN/phase2/pt-stack:$RUN/extra" "$PT" -m pytest \
    -p no:cacheprovider -q -m 'not gpu_sim' tests/vision
)
```

| 用途 | 核心 | 资产 |
| --- | --- | --- |
| 指定主验收 | `75836858103141831531d8afb41df695d1e749a7` | `61362a95e965c4ee87d7ddb5190ef964b4d9ab88` |
| 带时钟、视觉记录与租约 | `e1d83c8310cdbe63b0bb4f8ba3c569143ed4223a` | `e12c6855e93d8ae4503834b4ebc079de2105321b` |
| 中断恢复 | `14a5eb7cf8bcf2212a9cd0f3a517ab7dc9b5e4e2` | `e1a2dcb691668212c0dda1bb0ae5a9ec46c293c9` |
| 补充资产检查 | `14a5eb7cf8bcf2212a9cd0f3a517ab7dc9b5e4e2` | `ed01a11d68fb743a6899dee8e72b9681263cd824` |
| 交接复查 | `5c12f2e4c2e4686b560901bcc545e11af98a32c2` | `759d3a86543f9e4d9c266caf1d772147ab3821f2` |

第四行在新目录用 `tests/asset_manager/test_visual.py tests/vision/test_asset_run.py tests/asset_manager/test_session.py`，另执行一次 `asset_run` 及 `--verify`。完整的 67 项视觉 CPU 测试由第三行的可选 Torch 解释器执行。

### 整体交叉复验

交接复查使用第五行组合。第四行曾使用同一组测试，把下方两个提交替换成第四行对应值并选择新目录即可复验。该版本的核心支持求解中断保护。`probe_interrupted.py` 只通过显式文件名选择，不会在旧核心的常规回归中执行。第一次失败后恢复，第二次失败后重建。CPU 和 GPU 组都沿用原生控制间隔。

**请单独选择探针文件。** 在本次 pytest 环境中，如果同一次调用同时列出 `tests/vision` 和 `tests/vision/probe_interrupted.py`，父目录的默认收集会漏掉这个非默认文件。联合 GPU 组的 23 项包含原生中断测试。对相机和录制的中断验证需要再单独运行两个 GPU 探针。可在相同命令中加 `--collect-only` 核对名称。

```bash
(
  cd "$WORK"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m examples.vision.joint_archive --replace-components \
    --core 5c12f2e4c2e4686b560901bcc545e11af98a32c2 \
    --assets 759d3a86543f9e4d9c266caf1d772147ab3821f2 \
    --vision f00f03997ccf55a8e0fe4562fa4b621be2f68071 --out "$D/combined"
  cd "$D/combined"
  export PYTHONPATH="$PWD:$RUN/phase2/pt-stack:$RUN/extra"
  selected=(tests/vision tests/integration
    tests/asset_manager/test_visual.py tests/asset_manager/test_session.py
    tests/asset_manager/test_materials.py tests/asset_manager/test_integration.py
    tests/asset_manager/test_recording.py tests/envs/test_pick_cube_training.py)
  "$PT" -m pytest -p no:cacheprovider --tb=short -ra -q -m 'not gpu_sim' "${selected[@]}"
  "$PT" -m pytest -p no:cacheprovider --tb=short -ra -q -m 'not gpu_sim' \
    tests/integration/test_interrupted_step.py tests/vision/probe_interrupted.py
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m pytest -p no:cacheprovider --tb=short -ra -q -m 'not gpu_sim' "${selected[@]}"
)
```

现有 Python 3.12 环境有 Torch、缺少 USD，Python 3.13 环境有 USD、缺少 Torch。第四行与第五行使用相同选择，对照两份日志的跳过项，不能相加计数。另有一条[单独运行的 USD 加载顺序失败复现](USD-ORDER.zh-CN.md)。务必保留此结果，整组测试无法覆盖另一种首次打开场景的顺序。

第二行的完整 CPU 选择为 `tests/vision tests/integration tests/asset_manager/test_visual.py tests/asset_manager/test_session.py tests/asset_manager/test_materials.py tests/asset_manager/test_integration.py tests/asset_manager/test_recording.py`。中断注入的实拍补充用例位于证据包 `probes/test_vision_recovery.py`，只在第三行副本用 pytest 执行。该脚本在原生 tick 返回后抛出异常，不写求解器数组。

## 训练与 CPU 性能

```bash
PTPATH="$PWD:$RUN/phase2/pt-stack:$RUN/extra"
env PYTHONPATH="$PTPATH" "$PT" -m pytest -p no:cacheprovider -q -m 'not gpu_sim' \
  tests/vision/test_learning.py tests/vision/test_env.py::test_opt_in_borrowed_policy_memory
env PYTHONPATH="$PTPATH" "$PT" -m examples.vision.learn_pixels --worlds 4 --out "$D/learn-cpu"
env PYTHONPATH="$PTPATH" "$PT" -m benchmarks.vision.repeatability "$D/learn-cpu" --out "$D/replay-cpu.json"

for mode in cpu osmesa; do
  "$PY" -m benchmarks.vision.matrix --suite "$mode" --repeats 12 --warmup 3 --out "$D/bench/$mode"
done
"$PY" -m benchmarks.vision.matrix --suite cpu --cold --cases one --warmup 2 --repeats 5 --out "$D/bench/cold-cpu"
for mode in newton osmesa; do
  "$PY" -m benchmarks.vision.stability --renderer "$mode" --steps 250 --cycles 6 --out "$D/bench/stability-$mode.json"
done
for mode in raw newton osmesa; do
  "$PY" -m benchmarks.vision.references --mode "$mode" --cycles 5 --trim --out "$D/bench/refs-$mode.json"
done
```

默认环境无 Torch。这里只在独立 Python 3.12 进程使用已有 Torch 和视觉实验专用补充路径，未改共享依赖。仅在 glibc Linux 使用可选的 `--trim`。CPU 测试故意隐藏 CUDA，Warp 初始化时可能报告找不到设备。以实际后端、退出码与测试断言为准。

## GPU 复验

先检查设备、现有锁和其他任务。下例仅示范选择物理卡 2，在新一次执行时需重新选择空闲卡。所有命令串行执行。已有锁忙、存在未确认的计算进程或负载超过门限时停止，不能删除锁、停止其他进程或绕开检查。默认不放行已有计算进程。可选等待最长 300 秒。每次拿到锁后会按物理 UUID 复查三次，再只向本进程公开这一张卡。

```bash
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
index=2
lock="$ROOT/ms4-work/results/m3-discrete-20261212/device-$index.lock"
test -f "$lock"
unset MS4_VISION_RESIDENT_PID
export MS4_VISION_LOCK_TIMEOUT=0
run_vision_gpu() {
  bash benchmarks/vision/idle_gpu.sh "$index" "$lock" "$@"
}
run_vision_gpu "$PY" -m pytest -q -ra -p no:cacheprovider -m gpu_sim tests/vision
run_vision_gpu "$PY" -m benchmarks.vision.calibration --device cuda:0 --out "$D/calibration/cuda.json"
run_vision_gpu env PYTHONPATH="$PTPATH" "$PT" -m pytest -q -p no:cacheprovider -m gpu_sim tests/vision/test_learning.py

for mode in rgb rgbd; do
  updates=4
  if [ "$mode" = rgbd ]; then updates=16; fi
  run_vision_gpu env PYTHONPATH="$PTPATH" "$PT" -m examples.vision.learn_pixels \
    --device cuda:0 --graph --mode "$mode" --updates "$updates" --out "$D/learn-$mode"
  run_vision_gpu env PYTHONPATH="$PTPATH" "$PT" -m benchmarks.vision.repeatability \
    "$D/learn-$mode" --out "$D/replay-$mode.json"
done
(
  cd "$D/forward"
  export PYTHONPATH="$PWD:$RUN/extra"
  run_vision_gpu "$PY" -m pytest -q -ra -p no:cacheprovider -m gpu_sim \
    tests/integration tests/vision/test_lifecycle.py tests/vision/test_gpu.py
)
(
  cd "$D/combined"
  export PYTHONPATH="$PWD:$RUN/extra"
  run_vision_gpu env PYTHONPATH="$PWD:$RUN/phase2/pt-stack:$RUN/extra" \
    "$PT" -m pytest -p no:cacheprovider --tb=short -ra -q -m gpu_sim \
    tests/vision tests/integration \
    tests/asset_manager/test_visual.py tests/asset_manager/test_session.py \
    tests/asset_manager/test_materials.py tests/asset_manager/test_integration.py \
    tests/asset_manager/test_recording.py tests/envs/test_pick_cube_training.py
  run_vision_gpu env PYTHONPATH="$PWD:$RUN/phase2/pt-stack:$RUN/extra" \
    "$PT" -m pytest -p no:cacheprovider --tb=short -ra -vv -m gpu_sim \
    tests/vision/probe_interrupted.py
)
```

建议先运行规模组，再根据资源单独执行后续组。每个矩阵目录写入每种配置的进程日志、索引、计时分布、图状态和主机及设备内存。`--cold` 会新建独立的 Warp 和 CUDA 缓存目录，只允许选择一个 case。普通运行不清理共享缓存。

```bash
measure_vision_group() {
  local group="$1"
  shift
  run_vision_gpu "$PY" -m benchmarks.vision.matrix --suite cuda --repeats 20 --warmup 5 \
    --out "$D/bench/$group" --cases "$@"
}
measure_vision_group scale rgbd-1 rgbd-16 rgbd-64 rgbd-128 rgbd-256
measure_vision_group channels rgb depth segmentation pointcloud
measure_vision_group execution-2 rgbd-64 owned eager-display eager-both steel
measure_vision_group views low dual triple
run_vision_gpu "$PY" -m benchmarks.vision.stability --device cuda:0 --graph --worlds 16 \
  --steps 1500 --cycles 8 --out "$D/bench/stability-cuda.json"
for mode in raw newton; do
  run_vision_gpu "$PY" -m benchmarks.vision.references --mode "$mode" --device cuda:0 \
    --worlds 16 --cycles 4 --out "$D/bench/refs-cuda-$mode.json"
done
```

有现成 Nsight Systems 时可附加以下诊断。仅跟踪自己的进程。保留本地捕获和 SQLite，跨线程交接使用归因汇总。脚本会检查五轮九个区间、明确的同步调用、动作和图像字节量。

```bash
run_vision_gpu env PYTHONPATH="$PTPATH" nsys profile --trace=cuda,nvtx \
  --sample=none --cpuctxsw=none --cuda-graph-trace=graph \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output="$D/events" "$PT" -m benchmarks.vision.trace
nsys export --type=sqlite -o "$D/events.sqlite" "$D/events.nsys-rep"
"$PY" -m benchmarks.vision.trace --sqlite "$D/events.sqlite" --out "$D/sync-timed.json"
```

## 判定与复查

- 先查看 `VISION_SOURCES.json` 及 `mani_skill.__file__`，避免误用可编辑安装中的默认源码。缺失可选模块时保留 pytest 的 skip 原因。额外安装与核心状态测试分进程，防止 Gymnasium 子模块缓存影响延迟导入测试。
- 第一次使用相机即可读取。检查重置返回像素与同一状态的重新采样。局部重置只改变选中世界。恢复和同种子重建后比较全部通道，不仅比较 RGB。具体时刻与逐行计数见[生命周期](LIFECYCLE.zh-CN.md)。
- 内部像素深度残差需低于 1e-4 m，点云低于 2e-4 m，反投影再投影低于 1e-3 px。检查边界和无效像素。几何用例不依赖两个渲染器之间的图像相似度。
- `benchmarks.vision.repeatability` 只能在受信任的本地检查点上运行。每步先确认重复采集和推理，再单独报告固定动作回放的最大差异。不能把有限时长测量标记为长期零泄漏。
- 在证据包内运行 `python reduce_matrix.py bench-v2 regenerated.csv` 可从原始分布重新计算性能表。原始 GPU 诊断命令只在空闲且加锁后执行。分析 CPU 与 GPU 数据时不要混合两者的时钟或显存口径。

### 如何对应到原始记录

证据包以文件名保留各次运行，`phase2-summary.json` 的 `test_groups` 字段给出原始 pytest 汇总。各个解释器的收集数量会受可选模块是否可导入影响。

| 记录 | 含义 |
| --- | --- |
| `logs/context.log`、`logs/torch.log` | 两套环境、实际导入路径、依赖与版本 |
| `logs/cpu.log`、`logs/qa-from-docs.log`、`logs/pinned-final.log` | 指定核心上的运行候选、按文档新进程复验、加入公开入口检查的最终测试 |
| `logs/standalone.log`、`logs/minimal.log` | 无资产包，带可选图像库与最小配置 |
| `logs/candidate-cuda.log`、`logs/bridge-cuda-final.log`、`logs/torch-update-cuda-4.log` | 指定核心的视觉 GPU、学习 GPU、加入固定动作重放后的 GPU 复测 |
| `logs/forward.log`、`logs/forward-cuda.log` | 第二行组合的前向兼容性检查 |
| `logs/recovery.log`、`logs/recording-recovery.log`、`logs/vision-torch-all.log` | 第三行组合的原生中断保护、视觉异常与可选包检查 |
| `logs/pins.log`、`logs/combined*.log` | 第四行组合的资产定向检查和双解释器选择 |
| `logs/guards.log`、`logs/handoff-*.log` | 第五行组合的中断保护与交接复查。`handoff-usd.log` 为单独运行时的失败复现。 |
| `logs/handoff-cuda.log`、`logs/gpu-cases.log` | 第五行 GPU 整组选项的实际执行结果和同一解释器单独收集的用例名称。仅收集时隐藏设备，实际执行时持有设备锁。 |
| `logs/interrupt-cuda.log` | 单独选择相机 GPU 中断探针的实际执行结果，两个求解器各有一条通过记录。 |
| `probes/test-collection.json` | Torch 环境中的联合组与单独相机探针名称。GPU 分组为 23 与 2，CPU 为 217 与 4。收集数包含运行时可能跳过的用例。 |
| `probes/usd-evidence/` | 单独进程、无视觉副本、导入顺序及每条碰撞记录对照 |
| `probes/fresh_check.json` | 两次独立录像的实际身份、数值数组和有效视觉部件复核 |

普通回归首先按版本和解释器比较，不要只看总数。检查报告是否出现意外跳过、未选择的设备、加载其它副本、物理或视觉资源被替换、样本校验失败等情况。

### 集成版本的示例关闭次数

在 `8799ed43` 增量检查中，`mani_skill`、`examples/integration`、`tests/integration` 与上表第五行对应 Git 子树相同。以下命令使用本次实测的视觉提交。`EVIDENCE` 是解压后的证据包根目录。脚本记录原调用与配置失败清理选项后的不同路径，不会编辑任何被测文件。

```bash
(
  cd "$WORK"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m examples.vision.joint_archive --replace-components \
    --core 8799ed435cb48fd18ab4e1f2c3b373274db8f84d \
    --assets 759d3a86543f9e4d9c266caf1d772147ab3821f2 \
    --vision c367fcef87201907d9157f05f432d4d74fa26716 --out "$D/ownership"
  cd "$D/ownership"
  export PYTHONPATH="$PWD:$RUN/extra"
  "$PY" -m pytest -q -p no:cacheprovider --tb=short -ra -m 'not gpu_sim' \
    tests/integration/test_pickcube_recording.py tests/vision/test_imports.py \
    tests/vision/probe_interrupted.py
  "$PY" "$EVIDENCE/probes/ownership.py" "$D/counts.json"
)
```
