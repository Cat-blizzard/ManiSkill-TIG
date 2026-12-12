<!-- 交接联合整改 R2 的 QA 工具、专项复现和待 Core 处理的结果。 -->

# R2 第一阶段 · QA 工具交接

工具提交 `fadbdac0e17e1ade6da98e93b94227315d5c2afd`，从 `d3dfd088` 增量开发。
本阶段完成工具验证。**联合验收仍有阻塞项**，请在最终锁定提交上重新实测。

Linux 原件在 `ms4-work/ms4-qa-experiments/r2`，包括 `acceptance.json`、
原始命令日志、完整轨迹和未通过的早期探测。`evidence.tgz` 包含选定的验证记录，
SHA-256 为 `1f7e376e440e2689787fce7af6fbb0140dc3484e5d5e6e327ce55b46eb8f9a46`。
保留在实验区，避免将机器路径和录制文件提交到仓库。

## 已验证范围

以独立副本 `9b691aed56bbce4d5d2e1d56c1b9139ec4b0b757` 为联合源码，
它包含首批限位修复 `cabda6c4` 和报告选择检查 `f1fa586`。
仅覆盖 `tools/qa`、`tests/qa` 执行类型和工具测试。联合快速报告中
`changes` 记录了这些覆盖，源工作区未改动。Python 3.13.5，Pyright 1.1.411，
使用主环境和 `results/ms4-integration-20261213/optional`，CPU 验证隐藏所有 GPU。

| Linux 项目 | 结果 | 证据 |
|---|---|---|
| QA 严格类型 | 16 文件，0 错误、0 警告。初始联合报告的 439 条 QA 诊断已消除 | `r2tool-qa.json` |
| 默认 Pyright | 175 文件，0 错误、0 警告 | `r2tool-default.json` |
| Core 联合专项 Pyright | 97 文件，1 错误、0 警告。QA 路径内 0 条 | `r2tool-combined.json` |
| Ruff | QA 检查和格式均通过 | `r2tool-ruff.log` |
| QA 自测 | 62 通过 | `r2tool-tests.log` |
| 快速入口 | 联合覆盖和原 QA 各 111 通过、6 未选、2 警告 | `r2tool-fast/report.json`、`r2code-fast/report.json` |
| GPU 选择 | 47 项被选，含多轴参数 `[cuda:0]`，193 未选。仅收集 | `r2tool-gpu-collect.log` |
| 以前的物理记录 | 对原始固定 SHA 和首轮候选的读取兼容，22 项历史超差仍开放 | `r2code-history.json` |

联合专项唯一诊断在 `tests/parity/test_determinism_bounds.py:130`。
Pyright 报告 `value.device` 的成员类型为 `Unknown | None`。
请 Core 核实返回数组及设备类型。QA 未改动该文件或检查规则。

## 同一联合提交上的四种模式

`r2code-matrix/sources.json` 记录联合来源和两份探针摘要。矩阵实际执行时的 QA
提交为 `0513f274799f70214075ca20811d874c3454d923`。与 `fadbdac0` 相比，
只差一处测试换行和说明文档，全部工具字节一致。临时归档中分别运行状态 A、
资产 B、视觉 C 和资产加视觉 D。每份归档均从同一联合提交创建。

- A 和 B 退出 0。C 和 D 各记录 9 次腕部反投影异常，均退出 1。
  `r2code-matrix/cpu/comparison.json` 的总结果为 `fail`，比较进程也退出 1。
  这些异常包含重复回放，不是 18 个独立缺陷。复现见[首轮 QA-07](HANDOFF.zh-CN.md)。
- 五对轨迹比较均为 `pass`，最大配对差为 0。此次结果限于该 CPU 短回放。
  两个视觉配置的 `binding_generation` 均从 1 变为 2，其他配置相同。
  旧探针错误地要求新旧代数相同，见 `pilotC.log`。现已按重建语义校验，
  旧版无代数时仍要求整个读回一致。
- CUDA 连续量采用同配置对照，独立比较进程用 2 表示需复核的差异证据。
  离散事件、时钟和真实相机错误保留失败判定。此次只运行合成故障注入和
  GPU 用例收集，没有实测 CUDA、训练或重跑物理套件。

## 复现与下一阶段

在 QA 工作树执行。先确保目标对象可读，保持 Core 的主 Python 环境只读。
以下命令使用新建的临时副本。运行前将 `w` 指向服务器的 `ms4-work`。

```bash
set -eu
P="$w/../ManiSkill-TIG/.venv/bin/python"
export PATH="$(dirname "$P"):$PATH"
export VIRTUAL_ENV="$w/../ManiSkill-TIG/.venv"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export WARP_CACHE_PATH="$w/warp-cache" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
export PYRIGHT_PYTHON_FORCE_VERSION=1.1.411
opt="$w/results/ms4-integration-20261213/optional"
rev=9b691aed56bbce4d5d2e1d56c1b9139ec4b0b757
qa=fadbdac0e17e1ade6da98e93b94227315d5c2afd
out=$(mktemp -d "$w/ms4-qa-experiments/r2-check-XXXXXXXX")
git cat-file -e "$rev^{commit}" || git fetch "$w/ms4-joint-r2" "$rev"
git clone --no-checkout --no-local "$w/ms4-joint-r2" "$out/combined"
git -C "$out/combined" checkout --detach "$rev"
git archive "$qa" -- tools/qa tests/qa | tar -xf - -C "$out/combined"
(
  cd "$out/combined"
  export PYTHONPATH="$PWD:$opt" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  ruff check tools/qa tests/qa
  ruff format --check tools/qa tests/qa
  pyright --pythonpath "$P" tools/qa tests/qa
  "$P" -m pytest -q -p no:cacheprovider tests/qa
  "$P" -m tools.qa.run fast --optional-dir "$opt" --out "$out/fast"
  "$P" -m pytest -q -p no:cacheprovider -m gpu_sim --collect-only tests/vision \
    tests/integration tests/envs tests/agents/test_agent_core.py \
    tests/sim/newton/test_control_step.py tests/sim/newton/test_multi_axis_joint.py
)
```

[CPU 四组合命令](README.md#reproduce-a-cpu-integration-finding)中给导出器追加
`--revision "$rev"` 即可重测同一提交。最终版本另用[集成入口](README.md#check-an-integration-commit)，
传入实际锁定 SHA、`--optional-dir "$opt"` 及共享设备锁。
按 R2 分工优先选择空闲卡 0 或 2，保留卡 1 给 Core 物理对照。

比较新格式物理报告时，Core 处理章节选择完整性。QA 保留历史输入 SHA，
对新增四条限位记录验证世界数、采样数、有限性以及未稳定时间的空值语义，
并将没有历史对应项的测量列入 `added_measurements`。旧报告不会凭空补出新指标。
