<!-- MS4 第二阶段的交付入口。各专章保存数值、条件、失败恢复及可执行命令。 -->

# ManiSkill 4 视觉与渲染 · 第二阶段交接

2026 年 12 月 13 日 · `codex/ms4-vision` · Linux 无显示器

**建议把当前版本交给 Core 和 QA 做独立集成复验。** 指定核心上的 PickCube 已验证从原生构建、固定与腕部取图，到局部重置、恢复、重建、资产核对和像素策略更新的完整流程。接入入口为 `make_vision` 或接管原生任务的 `VisionEnv`。保留现有核心工厂和状态训练路径。未合并其他开发分支，未推送或创建 PR。

集成前有三项需要明确。原生求解失败后，指定核心需要调用者先恢复或重建。连续重建会暂留旧模型，优先使用常规重置。图像可留在 GPU 上，原生动作和反馈仍有主机传输。相应证据与建议见[生命周期](LIFECYCLE.zh-CN.md)、[资源报告](PERFORMANCE.zh-CN.md)和[接口评审](INTERFACES.md)。

**已知跨模块失败。** 转换版 Panda USD 的 Steel 探针受首次打开 USD 场景与加载 Newton 的顺序影响。先解析 USD 的独立选择为 4 项通过、1 项失败。完全排除视觉目录仍能复现。该资产组合暂不标为支持，原生 PickCube 使用 Panda URDF。见 [22 个独立进程的记录与最短复现](USD-ORDER.zh-CN.md)。

## 从样本到实测

1. **离线看帧。** 解压样本包并打开 `pickcube.html`。切换求解器与渲染器配对、世界和相机。比较 02 全量重置与 05 恢复、06 局部重置、07 重建。06 的世界 1 应与 02 一致。选中像素可核对 RGB、米制深度、分割与点云。两份主录制共 84 个视图。
2. **独立查数据。** 在同一目录运行 `python verify_samples.py`，需要 NumPy 和可解码 MP4 的 OpenCV。此检查覆盖五份录制、有效点重投影、导出 PLY、三份训练记录和视频，不加载模型权重。资产文件与运行清单的联合验证另用 `examples.vision.asset_run --verify`。
3. **重新运行。** 按 [QA 命令](QA.zh-CN.md)导出新的指定版本副本，使用其 Python 环境及路径。下例可直接在该副本执行。要核对文件来源、实际加载版本与重建时刻，运行 [AssetRecorder 联合示例](ASSETS.md)。

```python
import numpy as np
from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras

with make_vision(
    num_envs=3, cameras=pick_cube_cameras(160, 120),
    obs_mode="rgb+depth+segmentation+pointcloud",
    control_mode="pd_joint_delta_pos",
) as view:
    initial = view.get_obs()
    baseline, _ = view.reset(seed=42)
    checkpoint = view.capture_episode()
    obs, reward, terminated, truncated, info = view.step(np.zeros((3, 8), np.float32))
    partial, _ = view.reset(env_idx=[2, 0], seed=[45, 51])
    np.testing.assert_array_equal(
        obs["sensor_data"]["wrist"]["depth"][1],
        partial["sensor_data"]["wrist"]["depth"][1],
    )
    view.restore_episode(checkpoint)
    restored = view.get_obs()
    for camera, images in baseline["sensor_data"].items():
        for channel, expected in images.items():
            np.testing.assert_array_equal(restored["sensor_data"][camera][channel], expected)
    print(initial["sensor_data"]["front"]["rgb"].shape, view.labels)
```

## 核心和资产兼容性

视觉从第一阶段 `abcf45a5` 独立继续。运行代码以 `22f64512` 为准，`6c615fd5` 增加重放、内存对照和测试，`f00f0399` 增加独立中断探针，`a72b9591` 增加公开入口导入检查。各副本以 Git 对象导出，精确版本随 `VISION_SOURCES.json` 与[结果摘要](phase2-summary.json)保存。表中每一行分别统计，测试集有交集，不应汇总为一个通过数。

| 核心 · 资产 | 验证范围 | 结果及边界 |
| --- | --- | --- |
| `75836858` · `61362a95` | 主验收，视觉、资产记录与集成、PickCube 训练接口 | 最终 CPU 121 通过，3 跳过，15 项 GPU 另选。此前不含公开导入检查的两次 CPU 选择均为 120 通过。GPU 视觉 13 通过。可选 Torch 单独运行，CPU 4 通过、GPU 2 通过。两项租约测试依赖更新资产版本。 |
| `75836858` · 不装资产模块 | 同一视觉代码的独立运行 | 带 Gymnasium 和 OSMesa 的视觉选择 59 通过、2 跳过。最小环境选择 71 通过、14 跳过，缺失项见日志。 |
| `e1d83c83` · `e12c6855` | 原生时钟、资产租约、材质、视觉记录、集成 | CPU 173 通过，Torch 模块跳过。集成、生命周期与设备选择 GPU 13 通过。 |
| `14a5eb7c` · `e1a2dcb6` | 求解中断、读边界、重建与会话 | CPU 联合选择 82 通过。真实求解后注入中断，四种 CPU 组合均拒绝脏读并成功恢复。含 Torch 与租约的完整 CPU 视觉选择 67 通过，15 项 GPU 另选。 |
| `14a5eb7c` · `ed01a11d` | 资产会话、视觉记录及实际构建 | CPU 定向 71 通过。新录制的 7 个事件完成写入与独立复核。联合选择使用 Torch 时 212 通过、5 跳过，使用 USD 时 214 通过、1 跳过。 |
| `5c12f2e4` · `759d3a86` | 交接检查，扩展到原生指标、接触、Viewer 与视觉读边界 | 中断选择 10 通过。联合 CPU 选择在 Torch 环境 212 通过、5 跳过，在 USD 环境 214 通过、1 跳过。联合 GPU 23 项通过，含原生中断恢复。另行运行的 2 项相机 GPU 中断探针均通过。单独改变 USD 用例顺序后有 1 项失败。 |
| `8799ed43` · `759d3a86` | 核心示例所有权和中断复查 | 8 项 CPU 测试通过。记录到原示例构造失败时对任务调用两次关闭，场景实际关闭一次。显式配置失败清理后均为一次。 |

`14a5eb7c / ed01a11d` 与 `5c12f2e4 / 759d3a86` 的联合选择使用带中断探针的 `f00f0399`。`8799ed43` 使用视觉提交 `c367fcef` 的独立副本复查。其 `mani_skill`、`tests/integration` 和 `examples/integration` 子树与 `5c12f2e4` 完全相同。两套解释器分别含 Torch 或 USD。新增的公开导入检查在不同进程独立运行。48 个 Python 文件通过 Ruff、格式和 Pyright。未运行核心仓库的全量回归。每组命令、跳过项与运行环境可在 [QA 指南](QA.zh-CN.md)与证据包 `logs/` 交叉检查。不同版本的资产会话、核心时钟与中断保护只按实际组合标注。

## 支持范围

| 路径 | 已验证 | 限制 |
| --- | --- | --- |
| Newton SensorCamera | MuJoCo Warp 和 Steel，CPU 和单卡 CUDA。固定与连杆相机、批量、多视角、RGB、Depth、实例分割、点云、RGB-D、独立录制 | 视觉 CUDA Graph 限同设备、固定布局的刚体路径。验证了 CPU 与一张 GPU 间的传输，未验证多卡。异拓扑任务、异步并发读写与真实可变形物体不在本轮结论内。 |
| OSMesa | Linux 上 llvmpipe，两个 CPU 求解器，真实 PickCube、针孔、多相机、标准图像通道与世界点云 | 不透明盒体、平面和三角网格。无 CUDA 输出、阴影、非线性镜头和动态表面。NumPy 解析后端只用作受控测试。 |
| 图像与录制 | 原生包装器保留批量维，Gymnasium 包装器按空间约定转换，`rgb_array` 由独立录制相机产生 | 原生工厂没有添加视觉模式。交互 Viewer 与传感器生命周期分离。借用设备帧在下一次使用该缓冲区前必须消费完。 |
| 资产与外观 | Panda、桌面、共享平面、程序化方块，已验证同资源多实例、多部件、连杆、UV、纹理、材质与外观重放 | 分割 ID 按包装器保留，跨运行需携带映射表和世界行号。记录编译出的视觉部件，无法还原被合并的源子网格或通用 PBR。 |
| 视觉学习 | 仅图像输入，真实回报与时限、局部重置、rollout、反向更新、保存重载、均值策略评估和 MP4 | Torch 为独立可选环境。训练期间没有成功终止，成功标志由独立原生案例验证。未测收敛，不提供大规模训练结论。 |

### 数值与可复现性

- **同步。** 每次采样读取最新姿态。时间相同的姿态写入、局部重置、恢复和重建均有独立检查。两份指定录制中，恢复和同种子重建后所有传感器和标定数组与参考帧逐项相同。局部重置 [2, 0] 时，未选行 1 保持不变。手动物理步只在该事件执行一次。在新进程中按文档重录，两个后端各 112 个数值数组与候选完全一致。详见[逐行对照](LIFECYCLE.zh-CN.md)。
- **几何。** 像素中心为整数坐标，左上角为原点。深度是 OpenCV 坐标系中向前的 Z，单位米，无效值为零。点云输出为世界坐标。独立解析面板和已知尺寸的仿真立方体检验遮挡、裁剪、世界偏移、手部安装和重投影。六组真实 PickCube 内部像素的最大误差向上取整后为深度 5.343 µm、世界坐标 5.360 µm、重投影 0.000164 px。详见[几何报告](GEOMETRY.md)。
- **来源。** 每份主录制包含 40 个可见部件、11 个网格描述和 14 个正标签。图像帧携带运行 ID、采样序号、绑定代数、资产与视觉清单摘要。资产版本、实例、连杆、几何、语义、分割各有独立字段。详见[联合报告](ASSETS.md)。
- **性能。** 共享 RTX 5090 上单相机 128² RGB-D，启用物理图与视觉图，借用设备输出。256 环境预热后，独立采集 88,529 图/s，含原生步进 36,390 环境步/s，整批延迟 p50 为 7.030 ms，进程显存增量 114 MiB。这里不含训练、视频或图像下载。24 组配置与 2,502 个计时样本按[测量条件](PERFORMANCE.zh-CN.md)解读，不能外推到其它机器或持续满载。
- **资源。** 16 环境双相机 1,500 步，稳定段进程显存 760 MiB。连续重建 8 次达到 952 MiB。独立对照中，带相机和不带相机两组的 Warp 活跃内存均在回收前每轮增加约 25.39 MiB。旧视觉对象均已释放。默认状态路径未导入视觉、资产、Torch、Gymnasium 或 OpenGL，反馈和状态摘要与纯核心一致。
- **训练。** CPU RGB-D 256 条、CUDA RGB 512 条、CUDA RGB-D 2,048 条转换。最后一组完成 16 次更新、40 个真实超时和 10 批局部重置。同状态重复采集和同输入前向逐位一致，跨回合的两条 CUDA 均值动作序列最大差小于 4.64 × 10⁻⁶。跟踪中借用取图和推理未发现归属到主机的图像复制，16 环境的动作回传仍有 512 B 及一次流同步。详见[学习报告](LEARNING.zh-CN.md)。

## 集成与恢复开发

1. Core 评审[依赖分类](INTERFACES.md)和[七个共同修改的文件](INTEGRATION.md#integration-handoff-at-8799ed43)。在现有 `examples/integration/pickcube.py` 的外层异常处理仍负责失败清理时，建议在构造 `VisionEnv` 的调用点传 `close_on_init_error=False`，见[实测次数](LIFECYCLE.zh-CN.md#核心示例的所有权复查)。优先明确只读边界、编译后可见部件与来源的对应关系、旧模型退役时机和设备动作交接。已提供的公开能力优先复用。Newton 指针、图和内部行布局保留在后端。
2. Asset 保持对资源选择、散列、文件来源、依赖及租约的所有权。Vision 使用已解码数据并记录外观、标签和帧。外层会话在构造成功才转移所有权时，按[租约说明](ASSETS.md#optional-lease-api)显式配置失败清理。
3. QA 先按[固定组合](QA.zh-CN.md)复跑 CPU，再检查现有设备锁并选空闲卡执行 GPU 组。旧核心求解异常先恢复或重建。单独的渲染异常可以重新采集，避免重复执行已经提交的动作。

服务器项目根目录用 `MS4_PROJECT_ROOT` 指定。该目录包含 `ms4-work` 与 `ManiSkill-TIG`。只在 `ms4-work/ms4-vision` 继续开发。实验根目录为 `ms4-work/ms4-vision-runs/phase2`。在此目录下保留以下内容。

| 路径 | 用途 |
| --- | --- |
| `archives/22f64512b796/` | 主验收副本。保留原样，在新目录中复验。 |
| `archives/a72b95913285/` | 含最终视觉测试的指定基线。 |
| `archives/f00f03997ccf-handoff/` | 交接复查副本，含更新后的求解中断保护。 |
| `archives/6c615fd573c6-recovery/` | 含公开时钟和中断保护的补充副本。 |
| `artifacts/candidate-22f64512b796/` | 主录制、补充录制、评估视频、权重、固定动作复跑与几何复测。 |
| `artifacts/record-pins-6c615fd573c6/` | 资产 `ed01a11d` 的补充录制，样本包中命名为 `pins/`。 |
| `artifacts/bench-v2/` | 原始计时分布、日志、稳定性、内存对照与跟踪。大型跟踪仅留服务器。 |
| `delivery-<交付提交前12位>/` | 源码、样本、证据三个 ZIP、增量 Git bundle、校验和与离线回放页。bundle 依赖第一阶段提交 `abcf45a5`。 |

交付目录内运行 `sha256sum -c SHA256SUMS.txt`。在已有仓库用 `git bundle verify <文件>` 核对前置提交。无需变更当前分支。源码包只含五个视觉目录，在独立核心副本上使用。不要直接解压到其他线程的工作目录。

[使用手册](README.md) · [计划](PLAN.md) · [验收清单](ACCEPTANCE.md) · [开发日志](DEVELOPMENT.md) · [原始几何结果](phase2-geometry.json) · [性能表](phase2-matrix.csv) · [汇总 JSON](phase2-summary.json) · [第一阶段](DELIVERY.zh-CN.md)
