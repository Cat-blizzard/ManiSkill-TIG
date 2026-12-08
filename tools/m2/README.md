# M2 抽屉配对回放

在 MS4 的仓库根目录运行。入口解释器需安装 NumPy，`MS4_PYTHON` 指向能运行仓库 Newton 测试夹具的解释器，`MS3_PYTHON` 指向安装了 ManiSkill 3.0.1 和 SAPIEN、能运行 PhysX GPU 的独立解释器。

```sh
"$MS4_PYTHON" tools/m2/run.py drawer --ms3-python "$MS3_PYTHON" --ms4-python "$MS4_PYTHON"
```

设置这两个环境变量后，也可直接运行 `python tools/m2/run.py drawer`。可用 `--output` 指定输出根目录，默认是 `benchmark_results/m2/drawer-direct`。每次回放都在其中创建独立目录，并打印报告路径。GPU 可由调用方用 `CUDA_VISIBLE_DEVICES` 选择。

输入见 [drawer-direct.json](../drawer_limit/drawer-direct.json)。脚本按固定哈希核对 URDF，读取初始根位姿、关节位置和速度。每段施力 360 个物理步，按 240 Hz 保存初态和全部后续样本，按 60 Hz 复算“打开且静止”判定。Newton CPU 单环境同时回放产品默认和抽屉局部候选，MS3 PhysX 分别运行 CPU 单环境和 GPU 1024 环境。GPU 报告采用第 0 个环境的轨迹，并在后端结果中记录环境间最大位置差。

`report.md` 列出实际限位参数、两个方向的最大越界、判定翻转次数和轨迹链接。`manifest.json` 保存入口提交、工作树状态、脚本和协议哈希、各解释器导入的源码或安装包信息、依赖版本、命令及模型参数。输出还含协议副本、同一份 URDF、后端日志和逐步 NPZ。任一进程失败或配对检查失败时，命令以非零状态结束，清单和日志保留在本次目录中。
