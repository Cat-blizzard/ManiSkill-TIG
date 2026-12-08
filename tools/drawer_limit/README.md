# 独立验证抽屉滑轨限位

对这只质量 1.1701 kg、行程 300 mm 的抽屉，推荐将 Newton 滑轨的局部候选设为 `joint_limit_ke=1e6`、`joint_limit_kd=9675.2256`。在原来的 ±10 N 开关动作中，两端最大越界从约 25 mm 降至约 2 mm，持续拉开时的回弹也不再反复触发静止速度阈值。本次提交包含实验工具，生产参数沿用原设置。

## 夹具和输入

采用 M1 的 [生成式抽屉](../../tests/sim/newton/test_drawer_cabinet.py)。固定柜体只有一个可动滑轨，关节范围为 0 至 0.30 m，滑动阻尼为 20 N·s/m。沿滑轨施力，关闭自碰撞，隔离关节限位响应。这里的越界是滑轨位移超过名义端点的距离。夹具在闭合位置的后板间隙约 40 mm。

同一份 URDF 用于 Newton 1.8.0 / MuJoCo Warp 和 MS3 PhysX。核对加载后质量、限位、阻尼及 URDF 哈希。PhysX 的额外关节摩擦和刚体阻尼置零。所有输入以 60 Hz 控制，按 240 Hz 物理步记录位置和速度。

- 原动作连续拉开 1.5 s、立即反向推回 1.5 s，两段力的大小均为 10 N。
- 另以 5、10、20 N 分别重复开关，每段施力 1.5 s，随即撤力 0.5 s。
- 零力静置 1 s。四组 Newton 配置在该工况中都保持初始零位。

## 结果

下表为两端在受力阶段的**最大越界**，单位 mm。括号中的两个数依次为开端和关端。

| 动作 | Newton 默认 | Newton 局部候选 | MS3 PhysX |
| --- | ---: | ---: | ---: |
| 10 N，直接换向 | 24.87 / 24.86 | 2.00 / 1.93 | <0.001 / <0.001 |
| 5 N，中间撤力 | 12.44 / 12.42 | 1.00 / 0.14 | <0.001 / <0.001 |
| 10 N，中间撤力 | 24.87 / 24.86 | 2.00 / 0.28 | <0.001 / <0.001 |
| 20 N，中间撤力 | 49.63 / 49.59 | 4.14 / 0.66 | <0.001 / <0.001 |

在原动作里，默认配置在开端碰限位后向行程内回弹 7.48 mm。打开阶段结束时它仍以 0.130 m/s 向内运动。关闭阶段末帧的位置为 +0.443 mm，速度为 −0.037 m/s。10 N 中间撤力试验另给了 0.5 s 观察静置位置，默认配置距开端、关端分别为 8.069 和 1.207 mm，候选两端均为 0.142 mm。

在刚度同为 1e6 时，比对三种限位阻尼可以看出选择的理由。开端首次跨界均为 2.00 mm；将阻尼从约 2163 提至 4327、再至 9675，原动作开端受力时向行程内的最大回弹依次为 4.04、2.21、0 mm。最后一组的求解器 `solref` 阻尼比为 1。5、10、20 N 开向试验的残余峰值均出现在首次跨界的物理步。当前步长为 4.17 ms，20 N 时仍有 4.14 mm 的峰值误差。

## 对任务判定的影响

把 MS3 `OpenCabinetDrawer-v1` 的成功条件应用到这个夹具的轨迹。每个 60 Hz 控制点检查开度是否达到 75%、把手线速度是否 ≤0.1 m/s、角速度是否 ≤1 rad/s。纯平移夹具中，把手速度等于滑轨速度的绝对值，角速度为零。

原 10 N 动作中，各配置均在 0.517 s 达到 75%，随后一直满足开度条件直至换向。Newton 默认在 0.733 s 首次同时满足开度和静止要求，之后因回弹速度 **7 次由真变假**。局部候选和 PhysX 在 0.667 s 首次同时满足条件，直到换向都保持为真。这是生成式抽屉的判定复算，真实 PartNet 柜体与机器人拉动任务仍待验证。

## 复现

在包含本目录的 MS4 检出根目录执行。分别将 `MS4_PYTHON`、`MS3_PYTHON` 设为相应环境的 Python 路径。MS4 检出需包含测试夹具。

```sh
out=benchmark_results/drawer-limit
tools=tools/drawer_limit
"$MS4_PYTHON" "$tools/sweep.py" --out "$out/newton-cpu"
"$MS3_PYTHON" "$tools/physx_reference.py" "$out/newton-cpu/drawer_cabinet.urdf" "$out/reference"
"$MS4_PYTHON" "$tools/compare.py" "$out"
"$MS4_PYTHON" "$tools/check_batched.py" --worlds 1024 --out "$out/batched/baseline-1024.json"
"$MS4_PYTHON" "$tools/check_batched.py" --worlds 1024 --gains 1e6 9675.22527 --out "$out/batched/zeta1-1024.json"
"$MS3_PYTHON" "$tools/physx_reference.py" "$out/newton-cpu/drawer_cabinet.urdf" "$out/reference" --backend physx_cuda --num-envs 1024 --direct-only
```

`newton-cpu/summary.json` 记录每种配置的求解器读回参数、阶段峰值和回弹；配套 NPZ 保存全部物理步。`paired.csv` 核对两个引擎的力和时间序列后，列出每个阶段的端点位置、速度、越界量与任务判定翻转次数。四种 Newton 配置各跑五个工况，CPU 全部独立复跑一次，两次的逐步轨迹完全一致。原动作的 1024 环境 GPU 检查通过公开的控制步入口以 60 Hz 采样，各并行环境的轨迹一致。
