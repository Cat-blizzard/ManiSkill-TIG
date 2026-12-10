# The stored ManiSkill 3 reference data: every file is listed in MANIFEST.json with its
# sha256, nothing else is stored, the total stays small, and the data was recorded with
# the locked ManiSkill 3 environment in benchmarks/ms3-env (motion plans: the locked
# planning environment in benchmarks/ms3-plan-env, as are the task solutions).

import hashlib
import json
import re
from pathlib import Path

from benchmarks.common.ms3 import (
    LOCK,
    MANIFEST,
    PLAN_LOCK,
    recording_command,
    store_input,
)
from benchmarks.report import REFERENCE_DIR

MAX_BYTES = 5 * 1024 * 1024


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_reference_files_match_the_manifest() -> None:
    manifest = json.loads((REFERENCE_DIR / MANIFEST).read_text())
    listed: dict[str, dict[str, object]] = manifest["files"]
    stored = {
        path.relative_to(REFERENCE_DIR).as_posix()
        for path in REFERENCE_DIR.rglob("*")
        if path.is_file() and path.name != MANIFEST
    }
    assert stored == set(listed)
    for name, entry in listed.items():
        data = (REFERENCE_DIR / name).read_bytes()
        assert entry["sha256"] == _sha256(data), name
        assert entry["bytes"] == len(data), name


def test_reference_data_is_small_and_from_the_locked_environment() -> None:
    manifest = json.loads((REFERENCE_DIR / MANIFEST).read_text())
    total = sum(p.stat().st_size for p in REFERENCE_DIR.rglob("*") if p.is_file())
    assert total <= MAX_BYTES, total
    assert manifest["ms3"]["mani-skill"] == "3.0.1"
    assert manifest["ms3_env_lock_sha256"] == _sha256(LOCK.read_bytes())


def test_plans_are_from_the_locked_planning_environment() -> None:
    from benchmarks.scenes import tasks

    manifest = json.loads((REFERENCE_DIR / MANIFEST).read_text())
    plans = {
        name
        for name, entry in manifest["files"].items()
        if entry.get("environment") == "ms3-plan-env"
    }
    solutions = {f"tasks/{r.slug}.npz" for r in tasks.recordings()}
    assert plans == {"grasp/plan.npz", *solutions}
    assert manifest["ms3_plan_env_lock_sha256"] == _sha256(PLAN_LOCK.read_bytes())


def test_recorded_commands_hold_no_paths() -> None:
    # The manifest names the command that recorded each file, with the machine's
    # interpreters and output left out (common/ms3.py recording_command).
    manifest = json.loads((REFERENCE_DIR / MANIFEST).read_text())
    for name, entry in manifest["files"].items():
        command = entry.get("command", "")
        assert not re.search(r"(^|[\s=])(/|~|[A-Za-z]:\\)", command), name
    assert recording_command(
        ["--ms3-python", "/a/python", "--ms3-plan-python=/b/python", "--out", "/c.md"]
    ) == (
        "python -m benchmarks.report --ms3-python <ms3-python> "
        "--ms3-plan-python=<ms3-plan-python> --out <out>"
    )


def test_stored_json_uses_portable_keys_and_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_bytes(b'{\r\n "valid": true\r\n}')
    reference = tmp_path / "reference"
    store_input(
        reference, str(Path("subfolder") / "input.json"), source, "test", "test"
    )
    manifest = (reference / MANIFEST).read_bytes()
    entry = json.loads(manifest)["files"]["subfolder/input.json"]
    assert b"\r" not in manifest
    stored = (reference / "subfolder" / "input.json").read_bytes()
    assert stored == b'{\n "valid": true\n}\n'
    assert entry["sha256"] == _sha256(stored)
