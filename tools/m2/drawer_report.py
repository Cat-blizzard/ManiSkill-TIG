"""Verify the shared drawer inputs and render results from all three backend runs."""

import hashlib
import json
import math

import numpy as np
from compare import phase_metrics
from protocol import represented_root_xyz


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(run, protocol):
    asset = run / "newton/drawer_cabinet.urdf"
    if hashlib.sha256(asset.read_bytes()).hexdigest() != protocol["urdf_sha256"]:
        raise ValueError("Drawer URDF differs from the pinned asset")
    phases = protocol["phases"]
    counts = [1, *(p["physics_steps"] for p in phases)]
    labels = np.repeat(["initial", *(p["name"] for p in phases)], counts)
    forces = np.repeat([0, *(p["force_N"] for p in phases)], counts)
    times = np.arange(len(forces)) / protocol["sim_hz"]
    yaw = protocol["root_yaw_rad"]
    expected_quat = np.array([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])
    cases = []
    newton = read(run / "newton/summary.json")
    if [c["config"] for c in newton] != ["default", "1e6-zeta1"]:
        raise ValueError("Expected one default and one local-candidate Newton replay")
    for case in newton:
        settings = case["settings"]
        if settings["device"] != "cpu":
            raise ValueError("Expected a CPU Newton replay")
        cases.append(
            (
                f"Newton CPU / {case['config']}",
                1,
                settings,
                run / "newton" / case["trace"],
                settings["range_m"],
                settings["drawer_mass_kg"],
                settings["dof_damping_Ns_m"],
            )
        )
    for backend, worlds in (("physx_cpu", 1), ("physx_cuda", 1024)):
        trace = run / "physx" / f"{backend}-{worlds}-direct-10N.npz"
        settings = read(trace.with_suffix(".json"))
        if (settings["backend"], settings["num_envs"]) != (backend, worlds):
            raise ValueError(f"Unexpected backend metadata for {trace.name}")
        if settings["provenance"]["packages"].get("mani-skill") != "3.0.1":
            raise ValueError("The drawer reference requires MS3 3.0.1")
        cases.append(
            (
                backend,
                worlds,
                settings,
                trace,
                settings["joint_limits_m"],
                settings["mass_kg"],
                settings["joint_damping"],
            )
        )

    results = []
    for label, worlds, settings, path, limits, mass, damping in cases:
        for key in ("urdf_sha256", "sim_hz", "control_hz"):
            if protocol[key] != settings[key]:
                raise ValueError(f"{label}: {key} differs from protocol")
        np.testing.assert_allclose(limits, protocol["range_m"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(mass, protocol["drawer_mass_kg"], rtol=1e-6)
        np.testing.assert_allclose(damping, protocol["dof_damping_Ns_m"], rtol=1e-6)
        np.testing.assert_allclose(
            settings["actual_initial_root_xyz"],
            represented_root_xyz(
                protocol["root_position_m"], settings.get("world0_offset_m", [0, 0, 0])
            ),
            rtol=0,
            atol=1e-6,
        )
        quat = np.array(settings["actual_initial_root_xyzw"])
        if np.dot(quat, expected_quat) < 0:
            quat = -quat
        np.testing.assert_allclose(quat, expected_quat, rtol=0, atol=1e-6)
        with np.load(path, allow_pickle=False) as trace:
            for key, expected in (
                ("phase", labels),
                ("force_N", forces),
                ("t_s", times),
            ):
                np.testing.assert_array_equal(
                    trace[key], expected, err_msg=f"{label}: {key}"
                )
            for key, initial in (
                ("qpos_m", "initial_q_m"),
                ("qvel_m_s", "initial_v_m_s"),
            ):
                arr = trace[key]
                if arr.shape != times.shape or not np.isfinite(arr).all():
                    raise ValueError(f"{label}: missing or non-finite {key} samples")
                np.testing.assert_allclose(arr[0], protocol[initial], rtol=0, atol=1e-7)
            opened, closed = phase_metrics(trace, limits)
        results.append(
            {
                "label": label,
                "worlds": worlds,
                "trace": path.relative_to(run).as_posix(),
                "samples": len(times),
                "open_peak_mm": float(opened["upper_excess_mm"]),
                "closed_peak_mm": float(closed["lower_excess_mm"]),
                "open_success_lost": int(opened["success_to_false_60hz"]),
                "settings": settings,
            }
        )
    return results


def write_report(run, manifest):
    spec = manifest["protocol"]
    rev = manifest["benchmark_source"]
    lines = [
        "# M2 · 抽屉 ±10 N 配对回放",
        "",
        f"运行入口提交 `{rev['commit']}`，工作区修改标记 `{rev['dirty']}`。"
        "各后端实际导入的版本、求解器参数及运行命令见 [manifest.json](manifest.json)。",
        "",
        f"资产 SHA-256 为 `{spec['urdf_sha256']}`。初态从闭合静止开始，沿滑轨先施加 "
        "+10 N，1.5 s 后立即改为 −10 N，再保持 1.5 s。物理步频 240 Hz，控制频率 60 Hz。"
        "已核对初始根位姿、关节位置和速度、质量、阻尼、限位及全部 721 个采样点的输入和时间。",
        "",
        "| 配置 | 环境数 | 开端最大越界 mm | 关端最大越界 mm | 持续拉开时判定由真变假次数 | 轨迹 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in manifest["results"]:
        lines.append(
            f"| {r['label']} | {r['worlds']} | {r['open_peak_mm']:.3f} | "
            f"{r['closed_peak_mm']:.3f} | {r['open_success_lost']} | [NPZ]({r['trace']}) |"
        )
    lines += [
        "",
        "越界量取第 0 个环境每个物理步的位置。判定取每个控制步的末帧，"
        "要求开度至少 75%、滑轨速度绝对值 ≤0.1 m/s。夹具的把手只作平移。",
        "PhysX GPU 在全局坐标中存储并行场景。根位置校验按该环境的实际偏移做一次"
        " float32 坐标往返；原始局部读数及环境偏移均保存在清单中。",
        "",
        "## 运行参数",
        "",
    ]
    for r in manifest["results"]:
        s = r["settings"]
        versions = ", ".join(f"{k} {v}" for k, v in s["provenance"]["packages"].items())
        if "solref" in s:
            params = f"限位 ke={s['ke']:g}，kd={s['kd']:g}，solref={s['solref']}"
        else:
            params = (
                f"滑轨阻尼 {s['joint_damping']:g}，驱动刚度 {s['drive_stiffness']:g}，"
                f"关节摩擦 {s['joint_friction']:g}"
            )
        lines.append(f"- **{r['label']}**　{params}。{versions}。")
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
