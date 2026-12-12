# 联合 R2 的资产来源与编译证据

2026-12-13。使用联合分支 `e849b804341a9f3b5bda2b944cb373a84a75c26f` 的核心和视觉代码，覆盖资产分支 `0974c5d2959b1016033c13027c948670991e810a` 的组件。所有探测都在 Linux 独立源码导出目录运行，设备为 CPU。仿真和任务配置沿用各自的默认值。

资产分支以 `759d3a86` 为起点。`23fb3930` 把转换版 Panda 的 Steel 编译成功设为硬性条件，`25e7275c` 增加探针证据，`0974c5d2` 加强视觉部件校验。联合验收需要 Core 的 USD 变更。资产分支单独运行时仍含原来的加载器，不能代表联合版。

## 同一份转换版 Panda

| 项目 | 实测值 |
| --- | --- |
| 夹具 | `tests/assets/usd/converted/panda/panda.usda` |
| 入口文件 SHA-256 | `90572cdf9733ee41ab420425e994bd72279025505a199d48f9ad15b750f7c6fd` |
| 资源树 SHA-256 | `69a3fbd7c498caab4edc0e0372398c0266ec009859b6ed57a4f8bd7036a4c102` |
| 原核心 `75836858` 的历史批次 | Steel 拒绝 `mujoco:margin`，无成功回读。历史报告只提供检查过的树摘要，无法还原当次 Builder 清单或所有读取。 |
| 联合核心 `e849b804` | 两种进程顺序均解析出 17 条碰撞记录，每条 `engine_params` 都为空。场景编译返回并回读 `SolverSteel`、`cpu`。 |

原始失败记录见[第二阶段矩阵](phase2-handoff.zh-CN.md)和 `phase2/runs/14-matrix-repeat.json`。保留其原始字节。该结果描述当次运行，不能推断旧加载器在所有插件初始化顺序下必然失败。新断言已经取消旧版 Panda 拒绝预期，仍要求 MJCF、xArm6 与 SO100 的对应拒绝用例给出具体诊断。

## 证据分层

在全新的进程中分别先打开 Panda USD 再导入 Newton、先导入 Newton 再打开 USD。每组单独运行 11 项探针。两组 `checks` 对象完全相同，按键排序并采用紧凑 JSON 后的 SHA-256 都是 `51ded23ba5911ac6574d350c23d2463e8f31474e264fcccebde3ab5decd8f1de`。

单独检查 USD 组合场景在默认时刻的值，两个顺序的观察确有不同。先打开 USD 时，17 个碰撞体都没有可见的 `newton:contactMargin` 属性。先导入 Newton 时，17 个碰撞体都可见插件回退值 `0.0`，无创作值。带时间采样的单块夹具在第二种顺序下也能同时具有采样和默认时刻的插件回退。独立观察放入 `independent_stage_observations`，不会把它们合并到加载器读取凭据中。

| 每组的探针 | 解析结果与探针边界 |
| --- | --- |
| Panda USD | 17 条记录，Steel 编译与回读成功。 |
| 省略属性、仅有时间采样、阻断默认值、显式 `-inf` 哨兵 | 四个夹具均无 `mujoco:margin`，Steel 编译与回读成功。 |
| 显式 `newton:contactMargin` 取 `0` 或 `0.003`，单独指定 `mjc:margin` 取 `0.004` | 三个夹具均在记录中保留对应值。Steel 在 `build` 拒绝，未调用场景编译。 |
| MJCF `features.xml` | 15 条记录。`ball_geom` 的 margin 为 0.002，gap 为 0.001，solref 为 [0.01, 1.0]。Steel 拒绝形状参数。球体记录存在不能证明它是第一个被拒绝的部件。 |
| SO100 原始 URDF | 解析器提供 URDF 和 SRDF 的读取摘要。MuJoCo Warp 在 `compile` 调用中因 `actfrcrange` 报错。 |
| Panda 默认 Agent | 在 `Empty-v1` 中重置并执行一步，回读 Steel 和 XML 摘要。工厂内部解析记录与直接编译调用状态不可见。 |

`probe --evidence` 或 `check_backend(..., evidence=True)` 只为本次尝试出具诊断。文件哈希来自检查。只有经核对的解析器或 Agent 摘要进入 `source_sha256`。USD 和 MJCF 目前没有这样的摘要。碰撞参数从实际提交给构建流程的同一次解析中复制，保留显式零与空映射的区别。公开记录没有精确的 USD 属性或 MJCF 继承来源，因此 `parameter_origin` 为 `unknown`。参数相等不足以证明来源。具体字段见 [API](api.md#probe-diagnostics)。

## 视觉映射和复用边界

- 探针中的碰撞序号只属于本次解析的构建器组、实体、连杆和碰撞列表。它不能充当视觉部件、分割编号、跨世界实例或缓存键。
- 当前共享场景的刚体 `ms4.vision.parts/v1` 生产者用实例名或 `实例名/连杆名` 标识视觉所有者。校验器还核对原生视觉记录类型与几何类型。一个标签可以覆盖多个部件，左右指爪可以引用相同文件。语义类别仍由应用提供。
- 从旧 PickCube 记录单独复制两个反例。交换世界 1 左右指爪的标签和分割编号，或者把方块的类型改成球体，再重算运行摘要。两者在修复前都可通过，修复后分别报告所有者或几何类型错误。四组原始及迁移后的 8 份记录保持通过。
- 这个检查只保证已记录的原生部件与视觉导出一致。`e849b804` 保留的 Builder 在编译后仍能被修改。若两方都读取同一份改写后的 Builder，单靠比对无法还原编译时的来源。编译时几何来源由 Core 单独处理。即使拥有编译时来源声明，也仍须用文件摘要、解析凭据和实际读取窗口分别回答内容与读取问题。
- 重新构建必须重新取得映射。相同树哈希允许复核文件内容，不能把一次编译、读取、纹理绑定或分割表继承到另一个会话。这里未证明像素级归因、GPU、动力学正确性或长期稳定性。

## 复核方法

Linux 上从含两个提交对象的资产工作树启动，使用项目已有开发环境。测试命令只选资产相关用例。这里选取的资产提交已包含下列全部运行代码和测试。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYOPENGL_PLATFORM=osmesa LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
qa=$(mktemp -d)
python -m examples.assets.qa_snapshot --out "$qa/check" \
  --base e849b804341a9f3b5bda2b944cb373a84a75c26f \
  --assets 0974c5d2959b1016033c13027c948670991e810a
cd "$qa/check"
export PYTHONPATH="$PWD"
python -m pytest -q -ra --tb=short -p no:cacheprovider \
  -m 'not gpu_sim and not menagerie' --junitxml="$qa/asset.xml" \
  tests/asset_manager tests/integration/test_usd_order.py tests/vision/test_asset_run.py
```

本轮 `09-checked` 的 302 项均通过，耗时 160.15 秒。JUnit 实际记录为资产 295 项、Core 顺序 2 项、视觉 5 项，零跳过。xArm6 原始模型与 Agent 的 MuJoCo Warp 运行各有一条 Newton 惯量修正警告。Ruff 检查和格式检查通过，严格 Pyright 零错误、零警告。Python 3.13.5，Newton 1.8.0，Warp 1.19.0，MuJoCo 与 MuJoCo Warp 3.17.0，usd-core 26.8。只使用 CPU。未运行训练或大规模物理基准。

### 直接运行命令行示例

在上述快照中继续执行。两份目录清单都置于新的临时目录。第二个探针应退出 1，并返回可解析的 JSON。

```bash
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
root=tests/assets/usd/converted/panda
python -m mani_skill.asset_manager --offline --local-root "$root" \
  pin lab/panda@fixture panda.usda -o "$out/panda.json"
python -m mani_skill.asset_manager --offline --local-root "$root" \
  --catalog "$out/panda.json" probe lab/panda@fixture \
  --backend newton.steel --evidence > "$out/panda-steel.json"

root=tests/assets/mjcf
python -m mani_skill.asset_manager --offline --local-root "$root" \
  pin lab/features@fixture features.xml -o "$out/mjcf.json"
status=0
python -m mani_skill.asset_manager --offline --local-root "$root" \
  --catalog "$out/mjcf.json" probe lab/features@fixture \
  --backend newton.steel --evidence > "$out/mjcf-steel.json" || status=$?
test "$status" = 1
python - "$out" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
panda, = json.loads((out / "panda-steel.json").read_bytes())
mjcf, = json.loads((out / "mjcf-steel.json").read_bytes())
assert panda["status"] == "compiled" and panda["solver"] == "SolverSteel"
e = panda["evidence"]
assert e["scene_compile"] == "returned" and e["model_device"] == "cpu"
assert len(e["parsed_collisions"]) == 17
assert all(c["engine_params"] == {} for c in e["parsed_collisions"])
assert mjcf["status"] == "failed" and "shape engine parameters" in mjcf["detail"]
assert mjcf["evidence"]["stage"] == "build"
assert mjcf["evidence"]["scene_compile"] == "not_called"
assert all(r["evidence"]["source_sha256"] is None for r in (panda, mjcf))
print(out)
PY
```

### 内部证据包

Linux 实验目录下的 `joint-r2/evidence/` 保留了下列文件。复制整个目录后，可执行 `python -I -B verify_evidence.py`。该命令只用标准库校验已保存的结果，不重新加载模型。摘要用于检查一致性，不能认证发布者。

| 文件 | 用途 |
| --- | --- |
| `14-matrix-repeat.json` | 原核心失败报告，文件 SHA-256 为 `a8f4d30485784d07260288f575c63292542a994e273adc2cf3f96c6483fda944`。 |
| `00-baseline.txt`、`01-admission.txt` | 旧断言在新核心上的预期红测及修复后的对应结果。 |
| `06-probe-release.txt`、`07-visual.txt` | 探针与视觉各自的专项测试。与最终批次有重叠。 |
| `usd-first.json`、`newton-first.json`、`order_checks.py` | 两种导入顺序的真实诊断及独立 USD 观察。采集脚本复用联合版测试的夹具生成函数。 |
| `visual-recheck.json`、`04-before-visual.txt` | 旧记录复核与两个错误映射的前后对比。 |
| `ms4-asset-snapshot.json`、`09-checked.xml`、`09-checked.txt` | 精确提交、包源码摘要、逐项结果与警告。 |
| `cli/`、`10-cli.txt` | 上述命令实际产生的清单、探针 JSON 和执行记录。 |

要重新采集顺序证据，在上述联合快照中把 `evidence` 变量设为证据包目录的绝对路径。每次调用使用新的输出文件。

```bash
export MS_ASSET_OFFLINE=1
for order in usd-first newton-first; do
  python "$evidence/order_checks.py" "$order" "$qa/$order.json"
done
python - "$qa" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
a, b = [json.loads((root / (k + ".json")).read_bytes()) for k in ("usd-first", "newton-first")]
assert a["snapshot"] == b["snapshot"] and a["checks"] == b["checks"]
PY
```
