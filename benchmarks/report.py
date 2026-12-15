"""Run the consistency and speed benchmarks and write one Markdown report.

Usage::

    python -m benchmarks.report --suite quick|full|menagerie [--gpu 2] [--out PATH]
        [--ms3-python PATH] [--ms3-plan-python PATH] [--record-ms3] [--only SECTION ...]
        [--no-capacity-check] [--save-work PATH]

Without ``--ms3-python`` the ManiSkill 3 side is read from the stored reference data in
``benchmarks/reference``. With it, the ManiSkill 3 side runs live in that interpreter's
environment; ``--record-ms3`` then rewrites the stored reference data. Motion plans
(the grasp's joint targets) are made in their own environment, ``--ms3-plan-python``
(see ``benchmarks/ms3-plan-env``); without it the stored plan is replayed.

The menagerie suite runs only the MJCF import checks, on models of MuJoCo Menagerie that
it downloads at a pinned commit (``benchmarks/common/menagerie.py``).

The report states results; the exit code is 0 unless a section failed to run. The tests
in ``tests/parity`` are what fails CI.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Generator, Literal

from benchmarks.common.run_info import REPO, git_info, gpu_info, package_versions

Suite = Literal["quick", "full", "menagerie"]
Status = Literal["pass", "exceeds", "recorded", "error"]

REFERENCE_DIR = REPO / "benchmarks" / "reference" / "ms3-3.0.1"

# (module under benchmarks.layers, suites it runs in). Order is report order.
SECTIONS: list[tuple[str, tuple[Suite, ...]]] = [
    ("compile_parity", ("quick", "full")),
    ("mjcf_import", ("quick", "full", "menagerie")),
    ("usd_import", ("quick", "full")),
    ("m1_tracking", ("quick", "full")),
    ("m1_drawer", ("quick", "full")),
    ("m1_force_limit", ("quick", "full")),
    ("basic", ("quick", "full")),
    ("limit", ("quick", "full")),
    ("impact", ("quick", "full")),
    ("loaded_box", ("full",)),
    ("grasp", ("quick", "full")),
    ("contact_frequency", ("full",)),
    ("tasks", ("quick", "full")),
    ("determinism", ("quick", "full")),
    ("throughput", ("quick", "full")),
]


def suite_modules(suite: str) -> list[str]:
    """Return the complete planned module sequence, independent of CLI filters."""
    return [name for name, suites in SECTIONS if suite in suites]


def finite_number(value: object) -> bool:
    """JSON booleans are not measurements, even though bool subclasses int."""
    try:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    except OverflowError:
        return False


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


@dataclass(frozen=True)
class Metric:
    """One scored observation, including in-tolerance controls."""

    case: str
    metric: str
    unit: str
    value: float | None
    threshold: float
    direction: Literal["max", "min"]
    unsettled: bool = False
    explained_by: str = ""

    def __post_init__(self) -> None:
        if not all(_label(v) for v in self.key + (self.unit,)):
            raise ValueError("missing or ambiguous metric identity")
        if self.direction not in ("max", "min") or not finite_number(self.threshold):
            raise ValueError(f"invalid tolerance for {self.key}")
        if type(self.unsettled) is not bool or type(self.explained_by) is not str:
            raise ValueError(f"invalid metric metadata for {self.key}")
        if self.unsettled:
            if (self.metric, self.unit, self.direction, self.value) != (
                "settle",
                "s",
                "max",
                None,
            ):
                raise ValueError(f"invalid unsettled time for {self.key}")
        elif not finite_number(self.value) or not finite_number(self.excess):
            raise ValueError(f"invalid score for {self.key}")
        if self.explained_by and (not self.explained_by.strip() or not self.failed):
            raise ValueError(f"explanation without a violation for {self.key}")

    @property
    def key(self) -> tuple[str, str]:
        return self.case, self.metric

    @property
    def excess(self) -> float | None:
        """Retain censored times separately. Never serialize a numeric infinity."""
        if self.value is None:
            return None
        delta = (
            self.value - self.threshold
            if self.direction == "max"
            else self.threshold - self.value
        )
        return max(delta, 0.0)

    @property
    def failed(self) -> bool:
        value = self.excess
        return value is None or value > 0


@dataclass
class Check:
    """One line of the summary table."""

    name: str
    status: Status
    detail: str = ""
    explained_by: str = ""
    """Report section that explains an "exceeds" line; empty means unexplained."""
    metrics: list[Metric] = field(default_factory=list[Metric])

    def validate_metrics(self) -> None:
        """A scored check must agree with its complete set of subcases."""
        if not self.metrics:
            return
        if len({m.key for m in self.metrics}) != len(self.metrics):
            raise ValueError(f"duplicate metric in {self.name}")
        expected = "exceeds" if any(m.failed for m in self.metrics) else "pass"
        if self.status != expected:
            raise ValueError(f"inconsistent metric status in {self.name}")

    def record(self) -> dict[str, Any]:
        """Retain the original shape for checks without structured scores."""
        row = asdict(self)
        if not self.metrics:
            del row["metrics"]
        return row


@dataclass
class Section:
    """What one benchmark layer contributes to the report."""

    title: str
    checks: list[Check] = field(default_factory=lambda: list[Check]())
    markdown: str = ""
    measurements: dict[str, Any] = field(default_factory=lambda: {})
    """Optional structured evidence included in the JSON companion."""


@dataclass
class Context:
    """Options every section receives."""

    suite: Suite
    work_dir: Path
    reference_dir: Path
    ms3_python: str | None
    record_ms3: bool
    gpu: int | None
    second_gpu: int | None = None
    """Physical index of a second GPU for the layer 4 cross-GPU rows, or None."""
    ms3_plan_python: str | None = None
    """Interpreter of the ManiSkill 3 planning environment (mplib needs numpy < 2), or
    None to read the stored plans."""
    notes: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())
    """Values sections share during one run, such as the ManiSkill 3 versions."""

    @property
    def live_ms3(self) -> bool:
        """Whether the ManiSkill 3 side runs now instead of being read from storage."""
        return self.ms3_python is not None


def default_out_path(commit: str) -> Path:
    """Return ``ms4-work/reports/parity-<commit>.md`` next to the repository, if that
    folder exists, else ``./parity-<commit>.md``."""
    reports = REPO.parent / "ms4-work" / "reports"
    name = f"parity-{commit[:7] or 'unknown'}.md"
    return reports / name if reports.is_dir() else Path.cwd() / name


def _status_cell(check: Check) -> str:
    if check.status != "exceeds":
        return check.status
    return (
        f"exceeds ({check.explained_by})"
        if check.explained_by
        else "exceeds (unexplained)"
    )


def render(
    sections: list[Section],
    header: dict[str, Any],
    seconds: float,
    suite: Suite,
    *,
    selected: list[str] | None = None,
) -> str:
    """Return the Markdown report."""
    git = header["git"]
    scope = (
        suite
        if selected is None or selected == suite_modules(suite)
        else f"{suite}, partial"
    )
    lines = [
        f"# MS4 parity report ({scope})",
        "",
        f"- Commit: `{git['commit']}` on `{git['branch']}`"
        + (" with uncommitted changes" if git["dirty"] else ""),
        "- Packages: "
        + ", ".join(
            f"{name} {version}" for name, version in header["versions"].items()
        ),
        f"- GPU: {header['gpu'].get('name', 'none')}"
        + (
            f" (index {header['gpu']['index']}, driver {header['gpu']['driver']})"
            if header["gpu"]
            else ""
        ),
        f"- ManiSkill 3 side: {header['ms3']}",
        f"- ManiSkill 3 motion plans: {header.get('ms3_plans', 'stored')}",
        f"- Newton overflow checks: {header.get('newton_capacity_check', 'unknown')}",
        f"- Reference data: MANIFEST sha256 `{header['manifest_sha256']}`",
        f"- Run time: {seconds:.0f} s",
        "",
        "## Summary",
        "",
        "| Section | Check | Result | Detail |",
        "|---|---|---|---|",
    ]
    if selected is not None:
        lines.insert(2, "- Selected modules: " + ", ".join(selected))
    for section in sections:
        for check in section.checks:
            lines.append(
                f"| {section.title} | {check.name} | {_status_cell(check)} | {check.detail} |"
            )
    counts = {
        status: sum(c.status == status for s in sections for c in s.checks)
        for status in ("pass", "exceeds", "recorded", "error")
    }
    unexplained = sum(
        c.status == "exceeds" and not c.explained_by for s in sections for c in s.checks
    )
    lines += [
        "",
        f"{counts['pass']} pass, {counts['exceeds']} exceed their tolerance "
        f"({unexplained} unexplained), {counts['recorded']} recorded only, "
        f"{counts['error']} failed to run.",
        "",
    ]
    for section in sections:
        lines += [f"## {section.title}", "", section.markdown.rstrip(), ""]
    return "\n".join(lines)


def manifest_sha256(reference_dir: Path) -> str:
    """Return the sha256 of the reference MANIFEST.json, or "none"."""
    import hashlib

    manifest = reference_dir / "MANIFEST.json"
    if not manifest.exists():
        return "none"
    return hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]


@contextmanager
def _capacity_check_env(enabled: bool) -> Generator[None, None, None]:
    # The same setting reaches in-process scenes and isolated benchmark workers.
    name = "MANISKILL_NEWTON_CHECK_CAPACITY"
    previous = os.environ.get(name)
    os.environ[name] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name)
        else:
            os.environ[name] = previous


@contextmanager
def _workspace(save: Path | None) -> Generator[Path, None, None]:
    """Preserve raw evidence on request, including on a failed run."""
    if save is None:
        with tempfile.TemporaryDirectory(prefix="ms4-parity-") as tmp:
            yield Path(tmp)
    else:
        save.mkdir(mode=0o700, parents=True, exist_ok=False)
        yield save.resolve()


def main(argv: list[str] | None = None) -> int:
    """Parse the command line, run the sections, write the report."""
    parser = argparse.ArgumentParser(
        description="Run the MS4 consistency and speed benchmarks."
    )
    parser.add_argument(
        "--suite", choices=("quick", "full", "menagerie"), default="quick"
    )
    parser.add_argument("--gpu", type=int, default=None, help="physical GPU index")
    parser.add_argument(
        "--second-gpu",
        type=int,
        default=None,
        help="physical index of a second GPU, for layer 4's cross-GPU comparison",
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--save-work",
        type=Path,
        metavar="PATH",
        help="keep worker inputs and outputs in a new private directory (may contain local paths)",
    )
    parser.add_argument("--ms3-python", default=None)
    parser.add_argument(
        "--ms3-plan-python",
        default=None,
        help="interpreter of benchmarks/ms3-plan-env, to make the motion plans anew",
    )
    parser.add_argument("--record-ms3", action="store_true")
    parser.add_argument(
        "--only", nargs="+", default=None, help="section modules to run"
    )
    parser.add_argument(
        "--no-capacity-check",
        action="store_true",
        help="disable Newton overflow checks for comparison measurements",
    )
    args = parser.parse_args(argv)
    available = suite_modules(args.suite)
    if args.only is not None:
        invalid = sorted(set(args.only) - set(available))
        if invalid:
            parser.error(
                f"unavailable in {args.suite}: {', '.join(invalid)}; "
                f"choose from {', '.join(available)}"
            )
    if args.record_ms3 and args.ms3_python is None:
        parser.error("--record-ms3 needs --ms3-python")
    if args.ms3_plan_python and args.ms3_python is None:
        parser.error("--ms3-plan-python needs --ms3-python")
    if args.save_work is not None and args.save_work.exists():
        parser.error("--save-work requires a new directory")
    if args.gpu is not None:
        # Before anything imports warp or torch.
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    start = time.perf_counter()
    header: dict[str, Any] = {
        "git": git_info(),
        "versions": package_versions(),
        "gpu": gpu_info(args.gpu),
        "ms3": f"live ({args.ms3_python})"
        if args.ms3_python
        else "stored reference data",
        "ms3_plans": f"live ({args.ms3_plan_python})"
        if args.ms3_plan_python
        else "stored",
        "manifest_sha256": manifest_sha256(REFERENCE_DIR),
        "newton_capacity_check": "off" if args.no_capacity_check else "on",
    }
    selected = [name for name in available if args.only is None or name in args.only]
    sections: list[Section] = []
    with (
        _capacity_check_env(not args.no_capacity_check),
        _workspace(args.save_work) as tmp,
    ):
        context = Context(
            suite=args.suite,
            work_dir=tmp,
            reference_dir=REFERENCE_DIR,
            ms3_python=args.ms3_python,
            record_ms3=args.record_ms3,
            gpu=args.gpu,
            second_gpu=args.second_gpu,
            notes={"newton_version": header["versions"].get("newton")},
            ms3_plan_python=args.ms3_plan_python,
        )
        for module_name in selected:
            section_start = time.perf_counter()
            try:
                module = importlib.import_module(f"benchmarks.layers.{module_name}")
                section: Section = module.run(context)
                if not section.checks:
                    raise ValueError(f"{module_name} returned no checks")
                # Fail only this section and retain a traceback for an invalid
                # measurement, instead of writing a non-standard NaN/Infinity.
                for check in section.checks:
                    check.validate_metrics()
                json.dumps(section.measurements, allow_nan=False)
            except Exception:  # one broken section must not hide the others
                section = Section(
                    title=module_name,
                    checks=[Check("run", "error", "see the section for the traceback")],
                    markdown="```\n" + traceback.format_exc() + "```",
                )
            section.markdown += (
                f"\n\n_Section time: {time.perf_counter() - section_start:.0f} s._"
            )
            sections.append(section)
            print(
                f"[report] {module_name}: {time.perf_counter() - start:.0f} s",
                flush=True,
            )
    seconds = time.perf_counter() - start
    text = render(sections, header, seconds, args.suite, selected=selected)
    out = args.out or default_out_path(header["git"]["commit"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "header": header,
                "suite": args.suite,
                "selection": {
                    name: section.title
                    for name, section in zip(selected, sections, strict=True)
                },
                "measurements": {
                    s.title: s.measurements for s in sections if s.measurements
                },
                "seconds": seconds,
                "checks": [
                    {"section": s.title, **c.record()}
                    for s in sections
                    for c in s.checks
                ],
            },
            indent=1,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print(f"[report] wrote {out} in {seconds:.0f} s")
    return int(
        any(check.status == "error" for section in sections for check in section.checks)
    )


if __name__ == "__main__":
    sys.exit(main())
