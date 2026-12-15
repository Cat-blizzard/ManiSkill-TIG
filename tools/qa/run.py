"""Run Linux QA profiles with isolated outputs, shared GPU locking and explicit gaps."""

import argparse
import fcntl
import json
import math
import os
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from tools.qa.exports import CORE, ROOT, SOURCES, git, install_probe
from tools.qa.packages import package_evidence
from tools.qa.reporting import (
    DeviceCheck,
    Report,
    Stage,
    compare,
    publish,
    read_receipt,
    receipt,
)

FAST = [
    "tests/qa",
    "tests/asset_manager/test_linux_reads.py::test_actual_reads_exclude_scanner",
    "tests/vision/test_calibration.py::test_cpu_calibration",
    "tests/integration/test_pickcube_recording.py::test_pickcube_recording",
    "tests/parity/test_metric_gate.py",
    "tests/agents/test_agent_core.py",
    "tests/envs/test_gymnasium.py",
    "tests/envs/test_backend_selection.py",
    "tests/envs/test_snapshot.py",
    "tests/parity/test_impact.py",
    "tests/parity/test_reference_manifest.py",
]
PY = sys.executable
INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError)


def matching_source(rev: str) -> str:
    """Reject stale or dirty production inputs when importing external evidence."""
    commit = git("rev-parse", "--verify", "--end-of-options", rev + "^{commit}")
    paths = ["--", "mani_skill", "benchmarks", "pyproject.toml", "uv.lock"]
    if git("diff", "--name-only", commit, *paths) or git(
        "status", "--porcelain", "--untracked-files=all", *paths
    ):
        raise ValueError(f"production files differ from {commit}")
    return commit


@contextmanager
def reserved(
    index: int, locks: Path, stage: DeviceCheck
) -> Generator[None, None, None]:
    """Hold the project lock through subprocess exit, declining busy or unknown devices."""
    with (locks / f"device-{index}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        row = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(index),
                "--query-gpu=uuid,name,driver_version,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        stage["device_check"] = row
        used, util = map(int, row.rsplit(",", 2)[1:])
        if not (0 <= used < 1100 and 0 <= util < 20):
            raise RuntimeError(f"device {index} busy: {row}")
        yield


def start(args: argparse.Namespace) -> Report:
    """Identify the initial checkout and record profile exclusions before any jobs."""
    gaps = [
        "Long soak, large PPO training, full physics suite and release qualification."
    ]
    profile = args.profile
    if args.profile == "integration":
        if getattr(args, "cpu_only", False):
            profile = "integration-cpu"
            gaps.append(
                "CPU-only selection excludes CUDA, device contrasts and QA-08 blocks."
            )
        gaps.append(
            "Integration selection only. No wheel, PPO, performance or live quick run."
        )
    elif args.profile != "full":
        gaps.append("CUDA, Menagerie, A–D integration and live quick physics.")
    if args.profile == "fast":
        gaps.append(
            "Wheel, PPO, lifetime sampling and tests outside the fast selection."
        )
    if args.locked_deps:
        gaps.append("Wheel resolves against preinstalled frozen dependencies.")
    return {
        "schema": 1,
        "profile": profile,
        "status": "incomplete",
        "started": datetime.now(timezone.utc).isoformat(),
        "commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "changes": git("status", "--porcelain"),
        "host": platform.node(),
        "system": platform.platform(),
        "python": sys.version,
        "cpu": next(
            (
                s
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            platform.machine(),
        ),
        **package_evidence(),
        "command": shlex.join([PY, "-m", "tools.qa.run", *sys.argv[1:]]),
        "uncovered": gaps,
        "stages": {},
        "samples": {},
        "physics": "Pending.",
        "comparison": "No previous report supplied.",
        "output": str(args.out),
    }


def _completed(stage: Stage, code: int, path: Path | None) -> Stage:
    """Once a child ran, a crash or broken receipt is a failure, never a prerequisite."""
    stage["exit"] = code
    reasons: list[str] = []
    process = "pytest" if path else "process"
    if code < 0:
        stage["signal"] = -code
        try:
            label = signal.Signals(-code).name
        except ValueError:
            label = "unknown signal"
        reasons.append(f"{process} terminated by signal {-code} ({label})")
    elif code:
        reasons.append(f"{process} exited with code {code}")
    if path is not None:
        stage["passed"] = False
        if path.is_file():
            stage["receipt"] = path.name
            try:
                data = read_receipt(path)
                stage = {**stage, **receipt(data)}
                if data["exit"] != code:
                    reasons.append(
                        f"receipt exit {data['exit']} disagrees with process exit {code}"
                    )
                if not stage["passed"] and not code:
                    reasons.append("unexpected pytest outcome or incomplete selection")
            except (OSError, ValueError, RecursionError) as error:
                reasons.append(f"invalid pytest receipt ({error})")
        else:
            reasons.append("missing pytest receipt")
        stage["passed"] = not reasons
    if reasons:
        stage["reason"] = ". ".join(reasons)
    else:
        stage.update(status="pass", severity="none")
    return stage


class Suite:
    """Collect receipts even if an earlier layer has failed."""

    def __init__(self, args: argparse.Namespace) -> None:
        """Reserve a fresh evidence directory outside source control."""
        self.args = args
        self.out: Path = args.out
        self.out.mkdir(parents=True, exist_ok=False)
        self.report = start(args)
        publish(self.out, self.report)

    def run(
        self,
        name: str,
        command: Sequence[str | Path],
        *,
        root: Path = ROOT,
        cuda: bool = False,
        tests: bool = False,
        extra: str = "",
    ) -> bool:
        """Run a single stage and persist its command, return code and named evidence."""
        print(f"Starting {name}", flush=True)
        stage: Stage = {
            "status": "fail",
            "severity": "high",
            "seconds": 0,
            "cwd": str(root),
            "command": shlex.join(list(map(str, command))),
            "log": f"{name}.log",
        }
        path = self.out / f"{name}.pytest.json"
        env = os.environ.copy()
        for key in ("PYTEST_ADDOPTS", "PYTHONOPTIMIZE", "PYTHONHOME"):
            env.pop(key, None)
        env.update(
            PYTHONPATH=str(root) + (os.pathsep + extra if extra else ""),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONNOUSERSITE="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            MS4_QA_RECEIPT=str(path),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=str(self.args.gpu) if cuda else "",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        if tests:
            # The asset tests use intentionally malformed responses from a private
            # loopback server. A proxy can replace those with its own HTTP 502.
            bypass = env.get("no_proxy", env.get("NO_PROXY", ""))
            if bypass.strip() != "*":
                bypass = ",".join(
                    dict.fromkeys(
                        item.strip()
                        for item in (
                            *bypass.split(","),
                            "localhost",
                            "127.0.0.1",
                            "[::1]",
                            "::1",
                        )
                        if item.strip()
                    )
                )
            env["NO_PROXY"] = env["no_proxy"] = bypass
        if root != ROOT or (tests and not cuda):
            render = dict(
                PYOPENGL_PLATFORM="osmesa",
                LIBGL_ALWAYS_SOFTWARE="1",
                GALLIUM_DRIVER="llvmpipe",
                LP_NUM_THREADS="1",
            )
            env.update(render)
            stage["render_environment"] = render
        stage["cuda_visible_devices"] = env["CUDA_VISIBLE_DEVICES"]
        stage["pythonpath"] = env["PYTHONPATH"].split(os.pathsep)
        start_time = time.monotonic()
        guard = (
            reserved(self.args.gpu, self.args.lock_dir, stage)
            if cuda
            else nullcontext()
        )
        with (self.out / stage["log"]).open("x") as log:
            try:
                with guard:
                    proc = subprocess.run(
                        command,
                        cwd=root,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=getattr(self.args, "pytest_timeout", None)
                        if tests
                        else None,
                    )
            except subprocess.TimeoutExpired as error:
                stage.update(
                    reason=f"pytest timed out after {error.timeout} seconds",
                    passed=False,
                )
            except (
                OSError,
                ValueError,
                RuntimeError,
                subprocess.SubprocessError,
            ) as error:
                stage.update(status="blocked", reason=str(error))
            else:
                stage = _completed(stage, proc.returncode, path if tests else None)
            if reason := stage.get("reason"):
                print(reason, file=log)
        stage["seconds"] = time.monotonic() - start_time
        self.report["stages"][name] = stage
        publish(self.out, self.report)
        return stage["status"] == "pass"

    def blocked(self, name: str, error: Exception) -> None:
        """Retain invalid prerequisites alongside independent completed stages."""
        message = f"{type(error).__name__} {error}"
        (self.out / f"{name}.log").write_text(message + "\n")
        self.report["stages"][name] = Stage(
            status="blocked",
            severity="high",
            seconds=0,
            reason=message,
            command=self.report["command"],
            log=f"{name}.log",
        )

    def pytest(
        self,
        name: str,
        selection: Sequence[str],
        *,
        root: Path = ROOT,
        python: str = PY,
        cuda: bool = False,
        extra: str = "",
    ) -> None:
        """Keep Gymnasium and agent tests in one collection and capture warning details."""
        if root != ROOT:
            for file in ("packages.py", "pytest_evidence.py"):
                install_probe(root, (ROOT / "tools/qa" / file).read_bytes(), name=file)
        optional = getattr(self.args, "optional_dir", None)
        if python == PY and not extra and optional:
            extra = str(optional)
        self.run(
            name,
            [
                python,
                "-m",
                "pytest",
                "-q",
                "-rsx",
                "--tb=short",
                "-p",
                "no:cacheprovider",
                "-p",
                "tools.qa.pytest_evidence",
                "-m",
                "gpu_sim" if cuda else "not gpu_sim",
                *selection,
            ],
            root=root,
            cuda=cuda,
            tests=True,
            extra=extra,
        )

    def stability(self, device: str) -> None:
        """Keep timing and retention as samples without inferring a leak threshold."""
        name = f"stability-{device}"
        path = self.out / f"{name}.json"
        if self.run(
            name,
            [
                PY,
                "-m",
                "tools.qa.stability",
                "--device",
                device,
                "--out",
                path,
                "--cycles",
                str(self.args.cycles),
            ],
            cuda=device == "cuda",
        ):
            self.report["samples"][device] = json.loads(path.read_text())

    def missing_probes(self, name: str, devices: Sequence[str]) -> bool:
        """Block dependent stages on missing receipts, keeping each primary error intact."""
        missing = [
            f"{device}/{case}/runtime.json"
            for device in devices
            for case in SOURCES
            if not (self.out / device / case / "runtime.json").is_file()
        ]
        if missing:
            self.blocked(name, FileNotFoundError(", ".join(missing)))
        return bool(missing)

    def matrix(self) -> None:
        """Test archived sources with no imports from sibling worktrees."""
        revision = self.args.revision
        try:
            if not revision:
                matching_source(CORE)
            else:
                revision = git(
                    "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"
                )
                self.report["integration_commit"] = revision
        except INPUT_ERRORS as error:
            self.blocked("matrix-input", error)
            self.report["uncovered"].append(
                "Pinned archives do not represent this checkout."
            )
            return
        with TemporaryDirectory() as temp:
            src = Path(temp) / "sources"
            command: list[str | Path] = [PY, "-m", "tools.qa.exports", "--out", src]
            if revision:
                command.extend(["--revision", revision])
            if not self.run("exports", command):
                self.report["uncovered"].append(
                    "Archive sources unavailable, matrix blocked."
                )
                return
            shutil.copyfile(src / "sources.json", self.out / "sources.json")
            integration_tests = (
                [
                    "tests/integration",
                    "tests/envs",
                    "tests/agents/test_agent_core.py",
                    "tests/sim/newton/test_control_step.py",
                    "tests/sim/newton/test_multi_axis_joint.py",
                ]
                if revision
                else []
            )
            self.pytest(
                "modules-cpu",
                ["tests/asset_manager", "tests/vision", *integration_tests],
                root=src / "D",
            )
            devices = ("cpu",) if self.args.cpu_only else ("cpu", "cuda")
            for device in devices:
                dest = self.out / device
                dest.mkdir()
                if device == "cuda":
                    self.pytest(
                        "modules-cuda",
                        ["tests/vision", *integration_tests],
                        root=src / "D",
                        cuda=True,
                    )
                for case in SOURCES:
                    self.run(
                        f"{device}-{case}",
                        [
                            PY,
                            "tools/qa/pickcube.py",
                            "run",
                            case,
                            "--device",
                            device,
                            "--out",
                            dest / case,
                        ],
                        root=src / case,
                        cuda=device == "cuda",
                    )
                if self.missing_probes(f"{device}-compare", [device]):
                    continue
                self.run(
                    f"{device}-compare",
                    [
                        PY,
                        "tools/qa/pickcube.py",
                        "compare",
                        "--device",
                        device,
                        "--out",
                        dest,
                    ],
                )
                comparison = dest / "comparison.json"
                if comparison.is_file():
                    data = json.loads(comparison.read_text())
                    self.report.setdefault("integration", {})[device] = data
                    stage = self.report["stages"][f"{device}-compare"]
                    stage["nodes"] = {
                        f"{pair}/{key}": metric["status"]
                        for pair, metrics in data.get("pairs", {}).items()
                        for key, metric in metrics.items()
                    }
                    stage["nodes"].update(
                        {
                            f"CD/{mode}/{boundary}": row["status"]
                            for mode, rows in data.get("frames", {}).items()
                            for boundary, row in rows.items()
                        }
                    )
                    if data["status"] == "review" and stage.get("exit") == 2:
                        stage["status"] = "review"
                    if stage.get("exit") == 0 and data["status"] != "pass":
                        stage.update(
                            status="fail",
                            severity="high",
                            reason="comparison verdict disagrees with exit",
                        )
                    message = f"See [{device} details]({device}/comparison.json)."
                    stage["reason"] = " ".join(
                        filter(None, (stage.get("reason"), message))
                    )
                for case in "CD":
                    file = dest / case / "camera-errors.json"
                    if file.is_file():
                        count = sum(map(len, json.loads(file.read_text()).values()))
                        if count:
                            self.report["stages"][f"{device}-{case}"]["reason"] = (
                                f"{count} camera failures. "
                                f"[Camera evidence]({device}/{case}/camera-errors.json)"
                            )

        if self.args.cpu_only or self.missing_probes("devices", ["cpu", "cuda"]):
            return
        self.run(
            "devices",
            [
                PY,
                "-m",
                "tools.qa.devices",
                "--runs",
                self.out,
                "--out",
                self.out / "devices.json",
            ],
        )

    def physics(self) -> None:
        """Require a complete matched quick run for full QA. Never accept a stale checkout."""
        args = self.args
        path = self.out / "physics.json"
        cmd: list[str | Path] = [PY, "-m", "tools.qa.physics", "--out", path]
        if args.profile == "full":
            candidate = args.candidate or self.out / "quick.json"
            if args.candidate:
                header = json.loads(candidate.read_text())["header"]
                rev = header["git"]["commit"]
                commit = matching_source(rev)
                self.report["imported_quick"] = {
                    "path": str(candidate),
                    "commit": commit,
                }
            else:
                self.run(
                    "quick",
                    [
                        PY,
                        "-m",
                        "benchmarks.report",
                        "--suite",
                        "quick",
                        "--out",
                        self.out / "quick.md",
                        "--gpu",
                        str(args.gpu),
                        "--ms3-python",
                        args.ms3_python,
                    ],
                    cuda=True,
                )
            cmd += ["--baseline", args.baseline, "--candidate", candidate]
        self.run("physics", cmd)
        if path.exists():
            evidence = json.loads(path.read_text())
            status = evidence["status"]
            self.report["physics"] = (
                f"[{status}](physics.json). Historical quick has 22 misses, 5 unexplained. "
                "The full physics suite remains open."
            )
            if status == "review":
                self.report["stages"]["physics"]["status"] = "review"

    def execute(self) -> int:
        """Run CPU first. Keep every requested layer visible in the final decision."""
        args = self.args
        if args.profile == "fast":
            self.pytest("cpu", FAST)
        elif args.profile == "integration":
            self.matrix()
        else:
            flags = ["--menagerie"] if args.profile == "full" else []
            self.pytest("cpu", ["tests", "--ignore=tests/examples", *flags])
            self.pytest(
                "ppo",
                ["tests/examples", "tests/envs/test_gymnasium.py"],
                python=args.ppo_python,
                extra=args.ppo_path,
            )
            self.run(
                "wheel",
                [
                    PY,
                    "tools/qa/wheel.py",
                    "--out",
                    self.out / "wheel",
                    *(["--locked-deps"] if args.locked_deps else []),
                ],
            )
            self.stability("cpu")
        if args.profile == "full":
            self.matrix()
            self.pytest(
                "gpu", ["tests", "--ignore=tests/examples", "--menagerie"], cuda=True
            )
            self.stability("cuda")
        report = self.report
        try:
            self.physics()
        except INPUT_ERRORS as error:
            self.blocked("physics-input", error)
            report["physics"] = (
                "Invalid quick inputs. See [details](physics-input.log)."
            )
        if args.previous:
            report["previous"] = str(args.previous)
            try:
                report["comparison"] = compare(
                    json.loads(args.previous.read_text()), report
                )
            except INPUT_ERRORS as error:
                report["comparison"] = "Invalid previous report."
                self.blocked("previous-input", error)
        bad = any(s["status"] != "pass" for s in report["stages"].values())
        if isinstance(report["comparison"], dict):
            bad |= bool(report["comparison"]["missing"] or report["comparison"]["new"])
        if (
            git("rev-parse", "HEAD") != report["commit"]
            or git("status", "--porcelain") != report["changes"]
        ):
            report["uncovered"].append("Checkout changed during execution.")
            bad = True
        report["status"] = "attention" if bad else "pass"
        publish(self.out, report)
        print(f"{report['status']} · {self.out}/report.md")
        return int(bad)


def main() -> int:
    """Parse explicit Linux prerequisites and reject ambiguous output locations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["fast", "standard", "full", "integration"])
    parser.add_argument(
        "--revision", help="Git object for the integration-only profile"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="explicit CPU subset of the integration profile",
    )
    parser.add_argument(
        "--pytest-timeout",
        type=float,
        help="optional limit in seconds per pytest process",
    )
    parser.add_argument("--ppo-python", default=PY)
    parser.add_argument("--ppo-path", default="")
    parser.add_argument(
        "--optional-dir",
        type=Path,
        help="Explicit support directory for pytest using this Python interpreter",
    )
    parser.add_argument("--locked-deps", action="store_true")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--lock-dir", type=Path)
    parser.add_argument("--baseline", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--candidate", type=Path)
    source.add_argument("--ms3-python", type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.pytest_timeout is not None and (
        not math.isfinite(args.pytest_timeout) or args.pytest_timeout <= 0
    ):
        parser.error("--pytest-timeout must be finite and positive")
    if args.optional_dir:
        args.optional_dir = args.optional_dir.resolve()
        if not args.optional_dir.is_dir():
            parser.error("--optional-dir must be an existing directory")
    if Path.cwd() != ROOT or args.out.is_relative_to(ROOT):
        parser.error("run at checkout root with a new output directory outside it")
    if (args.profile == "integration") != bool(args.revision):
        parser.error("supply --revision only with the integration profile")
    if args.cpu_only and (
        args.profile != "integration"
        or args.gpu is not None
        or args.lock_dir is not None
    ):
        parser.error("--cpu-only requires integration without GPU options")
    if args.profile in ("full", "integration") and not args.cpu_only:
        if (
            args.gpu is None
            or args.gpu < 0
            or not args.lock_dir
            or not args.lock_dir.is_dir()
        ):
            parser.error(
                "GPU profiles require --gpu INDEX and an existing shared --lock-dir"
            )
    if args.profile == "full":
        if not args.baseline or not (args.candidate or args.ms3_python):
            parser.error(
                "full requires --baseline and either --ms3-python or --candidate"
            )
        if args.ms3_python and not args.ms3_python.is_absolute():
            parser.error("--ms3-python must be absolute")
    return Suite(args).execute()


if __name__ == "__main__":
    raise SystemExit(main())
