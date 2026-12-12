<!-- 汇总 MS4 独立视觉分支的交付范围、复现方法、实测数据和集成边界。 -->

# ManiSkill 4 视觉与传感器交付说明

> 第一阶段归档。当前版本、接口评审和复验入口见[第二阶段交接](PHASE2.zh-CN.md)。

2026 年 12 月 13 日 · Linux · 独立分支 `codex/ms4-vision` 的交付记录

后续集成分支已加入[资产与双相机联合录制](../ms4-validation/integration.md)和[组合回归](../ms4-validation/integration-results.md)。下文保留独立开发时的测试范围和结果。

共同基线 `6a595cf7`，本轮验收代码 `8d73938f`。后续交付提交只补充文档和验收记录。

**可以接入独立视觉实验。** PickCube 已在无显示器 Linux 上跑通固定相机、腕部相机、批量 RGB-D、实例分割、世界坐标点云、录制和最小策略更新。默认使用 Newton SensorCamera。可选的 OpenGL 软件后端支持独立几何复核。所有改动位于五个新增的 `vision/` 子目录中。主线程的环境工厂、物理、控制器、任务规则、依赖和配置保持原样。

## 三步复现

1. 从项目根目录进入独立工作树 `ms4-work/ms4-vision`。本机实验目录是同级的 `ms4-vision-runs`，内有只读复用项目 Python 的启动器、独立的缓存、可选 Python 包和实验记录。
2. 在独立工作树根目录执行下列命令。默认隐藏 GPU。每次导出使用新的目录，不覆盖已有结果。
3. 查看 `manifest.json` 和各相机目录中的 `sensor.npz`。将深度值大于零的点作为有效点。需要其它执行环境时，按[通用使用指南](README.md)从源码运行。

```bash
RUN="$(cd ../ms4-vision-runs && pwd)"
OUT="$(mktemp -d "$RUN/artifacts/replay.XXXXXXXX")"
"$RUN/run-vision" --osmesa -m pytest -q -p no:cacheprovider tests/vision -m 'not gpu_sim'
"$RUN/run-vision" -m examples.vision.export --out "$OUT/newton" --video-steps 48
"$RUN/run-vision" --osmesa -m examples.vision.export --renderer osmesa --out "$OUT/osmesa"
"$RUN/run-vision" -m examples.vision.train_pixels --mode rgbd --out "$OUT/training"
```

### 最小接入

```python
from mani_skill.vision.env import make_vision
from mani_skill.vision.pick_cube import pick_cube_cameras

with make_vision(
    num_envs=2,
    cameras=pick_cube_cameras(160, 120),
    obs_mode="rgb+depth+segmentation+pointcloud",
    render_mode="rgb_array",
) as env:
    obs, info = env.reset(seed=42)
    front = obs["sensor_data"]["front"]
    wrist = obs["sensor_data"]["wrist"]
    assert front["rgb"].shape == (2, 120, 160, 3)
    assert wrist["depth"].shape == (2, 120, 160, 1)
    obs, reward, terminated, truncated, info = env.step(None)
    calibration = env.capture()["wrist"].parameters()
    video_frame = env.render()
    assert video_frame is not None and video_frame.shape == (2, 120, 160, 3)
```

- 使用 `make_vision` 选择相机和通道。原生 `make` 的模式校验没有变更。单环境原生输出保留批量维，Gymnasium 单环境适配器去掉该维。
- RGB 为 uint8，深度为 float32 米制光轴距离，分割为 int32 实例编号，点云为 float32 世界坐标。无效像素清零。分割编号以 `env.labels` 为准。
- 相机采用 OpenCV 光学轴，像素中心从 (0, 0) 开始。外参 `extrinsic_cv` 从世界转换到相机。腕部相机每次按机械臂当前手部位姿更新。参数转换和投影公式见[相机约定](README.md#configure-and-inspect-a-camera)。
- `reset`、`step`、`restore_episode` 后读取当前已提交状态。局部重置会重新采样整个批次，保持未重置行的观测。录制相机独立分配，不覆盖策略缓冲区。
- 物理由 `physics_backend` 选择，成像由 `renderer` 和 `render_device` 选择。Newton 可返回 Warp 设备数组。默认观测由调用方持有，底层 `capture(copy=False)` 借用的缓冲区仅在下次同视图采集或关闭前有效。

## 验收证据

真实 PickCube 使用种子 42、三个并行世界、320 × 240 前置和腕部相机，在重置后与执行三个控制步后分别采样。独立解析射线与实际方块位姿求交，剔除一像素轮廓带。下表为可见内部像素上的最大误差。

| 物理与相机 | 像素数 | 重投影误差 px | 深度误差 μm | 三维位置误差 μm |
| --- | ---: | ---: | ---: | ---: |
| CPU 与 Newton CPU | 14,415 | 0.000103 | 0.314 | 0.438 |
| CUDA 与 Newton CUDA | 14,415 | 0.000164 | 1.541 | 1.817 |
| CPU 与 OSMesa | 14,416 | 0.00000606 | 0.347 | 0.356 |

这些数值衡量仿真几何与解析模型的一致性，不代表真实传感器精度。已知几何还覆盖长方体、球、有限平面、圆柱和胶囊体。对照实验检查物理快照、奖励、终止标志、回合计数及后续随机重置。

**性能。** 单张 RTX 5090，1024 个环境，每个环境一台 128 × 96 RGB-D 相机，纹理开启、阴影关闭，启用独立视觉 CUDA Graph。预热后 30 次同步测量，借用设备缓冲区的纯采集吞吐约 139,255 张/秒，批次采集中位数 7.36 ms，原生环境步进加采集中位数 12.00 ms，采集并复制到 NumPy 为 64.56 ms。该进程显存由 1,206 MiB 变为 1,416 MiB。两次读数包含驱动和物理资源，差值 210 MiB 不等于峰值。结果不含神经网络和优化器。

**训练。** RGB、RGB-D 各以四个 CPU 环境采集 96 条交互样本并完成三次策略更新。固定输入上的最大动作变化分别为 0.112873、0.076820。验收覆盖图像到动作、奖励和参数更新。原任务的目标位置没有可见标记，实验没有证明抓取成功率或训练收敛。

## 测试范围

| 版本 | 结果 |
| --- | --- |
| 视觉分支 `8d73938f` | 41 项 CPU 视觉测试、10 项 CUDA 视觉测试通过，含 Gymnasium 和软件 OpenGL。27 个 Python 文件通过 Ruff 和 Pyright。 |
| 主线程 `1b48a58b` 独立副本 | 基础组 425 项通过、5 项跳过、1 项既有预期失败，另有 64 项未选。带 Gymnasium 的组 68 项通过，CUDA 视觉组 10 项通过。 |
| 主线程 `31d901be` 独立副本 | 定向复测视觉、运行配置和容量校验，69 项 CPU 测试通过，另有 21 项未选。独立运行 CUDA 视觉组，10 项通过。 |

测试组有重叠，不能相加为独立用例总数。基础组的既有预期失败涉及异构刚体复制。Gymnasium 可选测试与基础组分进程运行，同进程时曾在未包含视觉代码的 `c68f8388` 上复现已有的子模块缓存问题。详见[集成说明](INTEGRATION.md#compatibility-checks)。

## 查看结果和集成边界

- 私有实验目录 `artifacts/verified-8d73938f/` 保存两套 640 × 480 三视角样例和训练权重。Newton 样例共有 704,327 个有效点。二进制 PLY 读回的坐标、颜色、实例编号与数组逐点一致。录制视频为 60 Hz，共 48 帧。
- 样例包中的 `pickcube.html` 可直接离线打开。选择后端与视角后，点击画面读取原始 RGB、深度、实例和世界坐标。点云模式可以旋转、缩放及按实例着色。预览图使用颜色映射，定量评估读取原始数组。
- 使用 Newton CUDA 做并行训练。OSMesa 适合 CPU 复核，支持不透明盒体、平面、网格和针孔相机。该软件实现不支持阴影、非线性镜头、动态表面或 CUDA 输出。NumPy 解析参考后端只用于几何测试。
- CPU 与 CUDA 已验证不同顶点数的合成显示网格更新。真实柔性物体求解器、跨多张 GPU、触觉、事件相机、Viser、ViewerGL、RTX 和 SAPIEN 传感器接入均未验收。视觉图回放限同设备、刚体及固定布局。
- 独立分支的只读桥接曾直接读取 Newton 静态物体形状索引和控制步标志。集成分支改用 `static_shape_indices()` 和 `check_observation_boundary()`。任务与视觉包装层均可通过 `get_observation_clock()` 读取同一观测时刻。详见[集成说明](INTEGRATION.md)。

[开发计划](PLAN.md) · [架构审计与选型](AUDIT.md) · [验收清单](ACCEPTANCE.md) · [开发日志](DEVELOPMENT.md) · [误差与性能报告](RESULTS.md) · [原始数值](measurements.json)
