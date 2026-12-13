<!-- 一次与相机导入边界相关的跨模块复验。保留通过与失败两类原始记录。 -->

# 转换版 Panda USD 的加载顺序差异

**联合 R2 已修复下述 Panda 反例。** [新进程复验](../assets/joint-r2.zh-CN.md)在两种顺序下均读到 17 条没有隐式覆盖的碰撞记录，Steel 均编译成功。显式声明的不支持参数仍会被拒绝。该结论仅覆盖所测 CPU 夹具和参数。原生 PickCube 使用内置 Panda URDF。

以下保留修复前的诊断记录。同一份转换版 Panda USD 在 Linux CPU 上经 `check_backend(..., "newton.steel")` 探测，曾因首次打开 USD 场景与加载 Newton 的先后产生不同结果。

## 观察结果

- 运行条件为 Python 3.13.5、USD 26.8、Newton 1.8.0、Warp 1.19.0。测试文件为 `tests/assets/usd/converted/panda/panda.usda`，含 Payload。22 个独立进程得到同一资源树摘要 `69a3fbd7c498caab4edc0e0372398c0266ec009859b6ed57a4f8bd7036a4c102`。
- 使用 `75836858 / 61362a95 / 6c615fd5` 进行 6 次检查，使用 `5c12f2e4 / 759d3a86 / f00f0399` 进行 16 次检查。版本顺序为核心、资产、视觉。第二组中的 10 次在完全排除视觉目录的核心与资产副本运行。剩余 6 次对照具体导入入口。
- 只比较带 `PhysicsCollisionAPI` 的 17 个碰撞部件。USD 关节也可带 `physics:collisionEnabled` 属性，不能靠该属性单独识别碰撞几何。17 个部件均无显式写入的 `newton:contactMargin`。比较 `GetAppliedSchemas()`、属性可见性、值、`HasAuthoredValueOpinion()` 以及解析后的 17 条碰撞记录。
- 表中的“编译”仅代表探针完成并读回 `SolverSteel`。没有用这份 USD 运行接触物理、视觉训练或任务评估。

| 各行均从新进程开始 | 有效余量字段 | 交给 Steel 的碰撞记录 | 结果 |
| --- | --- | --- | --- |
| 先打开 USD，再加载 Newton | 不可见 | 17 条均无该参数 | 编译 |
| 先用资产系统解析模型，再检查后端 | 不可见 | 17 条均无该参数 | 编译 |
| 先导入 Newton，再打开 USD | 0.0，未显式写入 | 全部带 `mujoco:margin=0.0` | 拒绝 |
| 先导入 `pxr.Usd`，再导入 Newton，随后打开场景 | 0.0，未显式写入 | 全部带该参数 | 拒绝 |
| 先导入 `mani_skill.vision` 或 `mani_skill.vision.env`，随后打开场景 | 不可见 | 17 条均无该参数 | 编译 |
| 先导入 Newton 专用 source、renderer 或核心 Newton 模拟器，再打开场景 | 0.0，未显式写入 | 全部带该参数 | 拒绝 |

只导入 `pxr.Usd` 与已经打开场景的结果不同。导入 Newton 在前时，可见 `NewtonCollisionAPI` 和未写入的零值。核心 `mani_skill/sim/core/loaders/usd.py` 的 `_engine_params` 会把可读取的有限值换算为 `mujoco:margin`。随后 `mani_skill/sim/newton/steel.py` 的 `validate_steel_records` 拒绝非空的引擎参数。上述事实解释了这两个路径的运行差异。没有对 USD 内部缓存或第三方库实现作更广泛的归因。

## 最短复现

按 [QA 指南](QA.zh-CN.md)进入指定副本或交接副本。使用带 USD 的 `$PY`，隐藏 CUDA。以下命令分别创建新解释器。第二组是故意保留的失败复现，不应作为正常验收的前置步骤。

```bash
"$PY" -m pytest -p no:cacheprovider -vv -k usd \
  tests/asset_manager/test_integration.py::test_probe_surfaces_current_backend_rejections
```

只执行拒绝测试，1 项通过。该测试本身预期 Steel 拒绝。

```bash
"$PY" -m pytest -p no:cacheprovider -vv -k usd \
  tests/asset_manager/test_integration.py::test_real_model_parse \
  tests/asset_manager/test_integration.py::test_probe_surfaces_current_backend_rejections \
  tests/asset_manager/test_recording.py::test_parse_observes_real_builders
```

先解析 USD 再执行相同拒绝检查，4 项通过、1 项失败，实际 `compiled` 与测试预期 `failed` 冲突。去掉所有视觉目录后仍有此差异，不带视觉的资产集成测试文件整组结果为 24 通过、1 失败。在完整测试进程中，其他测试模块收集时可能已导入 Newton。因此整组通过也不能排除这个顺序问题。

证据包内 `probes/usd-evidence/` 包含 22 次检查、版本、失败日志与汇总程序。该目录下的 `order.py` 检查不带视觉的路径，`order-vision.py` 还支持指定视觉模块。下面的 `U` 指向解压后的证据目录。工作目录应保持在联合源码根目录。

```bash
U="$EVIDENCE/probes/usd-evidence"
"$PY" "$U/order-vision.py" open,newton "$D/open-first.json"
"$PY" "$U/order-vision.py" newton,open "$D/newton-first.json"
"$PY" "$U/order-vision.py" mani_skill.vision.env,open "$D/public-first.json"
```

## 处理建议

1. **Core** 明确 USD 文件显式参数、模式默认值和引擎默认值的转换规则。使用同一文件、已显式写入零值的对照和非零余量对照，以两种进程顺序检查解析结果。不要直接忽略所有零值，显式零值可能有意设置。
2. **Asset** 在模型探针报告中区分源文件、解析后的有效参数与实际编译结果。版本摘要相同仍需记录解析环境和顺序。QA 保留两种进程顺序，避免用调整测试收集顺序隐藏失败。
3. **Vision** 在高层入口继续延迟加载后端。新增 [公开导入测试](../../tests/vision/test_imports.py)，单独启动解释器验证标定与包装器没有导入 Newton、USD、Torch、Gymnasium 或 OpenGL。首次绑定才使用 Newton 专用模块。视觉不改写 USD 属性、引擎参数、加载器或测试预期。
