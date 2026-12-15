# ManiSkill 4 资产管理使用与交接

本模块只在显式导入或调用时工作。现有机器人路径、PickCube 场景构造、物理参数和加载器接口保持原样。以下命令从项目根目录运行，使用已安装本分支依赖的 Linux Python 环境。

## R3 联合版

需要核对 Trimesh 实际返回给网格加载器的字节时，在独立的 CPU 示例中启用流观察。

```bash
qa=$(mktemp -d)
python -m examples.assets.reproduce_pickcube --out "$qa/mesh" --vision --trace-mesh-reads
python -m examples.assets.reproduce_pickcube --out "$qa/mesh" --verify
python -m mani_skill.asset_manager explain-run "$qa/mesh/original/run.json"
```

用 `resources[].stream_at` 查找出现完整读取的事件，再查看运行文件里的 `events[].observed_reads`，核对返回的字节数、完成读取的句柄数和流摘要。没有完整流证据的记录沿用 v1，包含完整流凭据的 v2 需要 R3 验证器。系统调用计数另用 `--trace-reads` 单独运行。详见[联合报告](joint-r3.zh-CN.md)。

远程资产可在子命令前指定 `--total-timeout 300 --lock-timeout 10`。单位为秒，前者包含同一资产各个文件、镜像和重试的耗时。读者不会等下载结束才看见旧目录的损坏。

新实验输出默认 0600。共享时可以在有组访问权限的受信结果目录下使用 `MS_ASSET_SHARED_OUTPUTS=1` 并为导出进程设定 umask 027。已有普通文件保留原有读写位。共享设置不影响私有缓存。请先检查数据分发许可和父目录权限。

## 第二阶段复现与诊断

```bash
qa=$(mktemp -d)
python -m examples.assets.reproduce_pickcube --out "$qa/run"
python -m examples.assets.reproduce_pickcube --out "$qa/run" --verify
python -m mani_skill.asset_manager explain-run "$qa/run/original/run.json" > "$qa/report.json"
```

`report.json` 的 `assets` 列出固定版本和来源，`events` 关联请求、实际求解器、环境代数和重建差异，`resources` 按逻辑文件列出证据。`read` 为 `unknown` 时，现有观测无法证明实际读取。需要 Linux 系统调用证据时给首次运行加 `--trace-reads`，该选项需要 `strace` 和跟踪新子进程的权限。

使用跨分支联合目录时先看[独立快照命令](reproduce.md)。详见[阶段交接与兼容性矩阵](phase2-handoff.zh-CN.md)、[实验记录规范](experiment-evidence.md)和[视觉接口提案](vision-integration.md)。

## 先看本次运行需要什么

```bash
out=$(mktemp -d)
python -m mani_skill.asset_manager list
python -m mani_skill.asset_manager plan panda table
python -m mani_skill.asset_manager --offline inspect panda table > "$out/graphs.json"
```

`plan` 只读目录定义，列出依赖顺序、版本、来源和分发条件。`fetch` 获取并核对清单中固定的文件。`inspect` 进一步解析模型内部引用，检查网格、材质、纹理、碰撞几何和关联描述文件。内置的 `panda`、`so100`、`xarm6_nogripper` 和 `table` 共固定 65 个文件，包含随包说明和许可文件。

内置版本按固定文件的名称和 SHA-256 计算。Panda 和桌面模型尚未确认单独的分发条款，对应字段保留为 `null`。来源、版本和许可证都有独立含义，详见[审计记录](audit.md)。

## 记录一次真实的 PickCube 运行

```bash
python -m examples.assets.record_pickcube --out "$out/pick" --backend newton.mj_warp
python -m mani_skill.asset_manager verify "$out/pick/assets.json" --strict-framework
```

示例在构造环境前后核对资源，读取机器人解析时的 URDF、SRDF 摘要以及构建器使用的文件路径，随后重置环境并执行一步。`assets.json` 记录资产，`runtime.json` 保存种子、运行配置和前一份清单的哈希。请一起归档。桌面的碰撞箱、方块、地面和目标由任务代码生成，单独保存 GLB 无法复原这些参数。

复验始终离线。默认情况下，框架版本、提交或未提交的包改动会产生警告。`--strict-framework` 会将这些差异视为错误，适用于同一干净提交。通过 wheel 安装时如缺少 Git 信息，该字段保留为空。清单校验可发现内容变化，不能证明文件的发布者身份。

## 固定本地资产

```bash
python -m examples.assets.local_model tests/assets/mjcf/features.xml \
  --id lab/features@fixture --out "$out/local"
python -m mani_skill.asset_manager --local-root tests/assets/mjcf \
  --catalog "$out/local/catalog.json" verify "$out/local/experiment.json"
```

这里的 `fixture` 是示例本地标签。将模型换成自己的文件时，请选择能覆盖所有关联资源的公共根目录。URDF 位于子目录且资源从根目录开始查找时，可使用 `pin` 命令的 `--package-dir .`。移动数据后只需重新绑定 `--local-root`。原有 `MS_ASSET_DIR` 仍指向 `data` 和 `demos` 的父目录。

## 外部模型与离线复用

```bash
catalog=examples/assets/xarm6.json
id=ms3/xarm6_nogripper@v0.1.1
python -m mani_skill.asset_manager --catalog "$catalog" plan "$id"
python -m mani_skill.asset_manager --catalog "$catalog" fetch "$id"
python -m mani_skill.asset_manager --catalog "$catalog" --offline inspect "$id" > "$out/xarm.json"
```

首次下载需要网络。已有匹配 ZIP 时，可直接执行
`python -m mani_skill.asset_manager --catalog "$catalog" --offline seed "$id" "$archive"`。
`archive` 应指向已获准使用的本地压缩包。外部 xArm6 示例固定了原始版本中的 18 个文件。内置模型有项目侧修订，两者使用独立身份。

用 `MS_ASSET_CACHE` 指定私有缓存目录，用 `MS_ASSET_OFFLINE=1` 禁止下载。只读挂载需保留对应锁文件。若离线检查发现损坏，保留原始诊断并在联网环境重新 `fetch`。若同一版本对应的定义发生冲突，应先核对来源和版本。`evict` 只接受精确版本。加载器有延迟读取时，在 `manager.acquire(...)` 上下文内完成构建和上传。

## 集成使用与限制

1. 用 `inspect` 检查实验输入，再用 `AssetRecorder.build_environment` 包装环境构造。[PickCube 联合录制示例](../ms4-validation/integration.md)把资产清单摘要、实际物理参数和双相机观测关联起来。运行结束后可离线验证文件。
2. 记录器当前通过共享 Newton 场景读取构建器证据。将来渲染与物理拆分后，建议由各自的资源读取方报告实际文件或字节摘要，并在上传完成前持有缓存读锁。
3. CPU 实测中，Panda 的 PickCube 在两个后端都能重置并执行一步。另有同种子对照测试，覆盖开启和关闭记录器时的两组并行环境、场景重建及重建前后的三步控制。SO100 的原始描述和默认 Agent 结果有差异，Steel 对 SO100 约束容量和 xArm6 关节摩擦仍有限制。完整结论、复现命令和 Gymnasium 测试收集问题见[迁移与集成说明](migration.md)。

[英文快速开始](README.md) · [API 和清单格式](api.md) · [开发日志](development.md) · [验收清单](acceptance.md)
