"""Check distribution precedence and isolation using real child interpreters."""

import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

from tools.qa.exports import ROOT
from tools.qa.run import Suite


def _install(folder: Path, name: str, version: str) -> dict[str, str]:
    """Create a module and corresponding distribution with the requested spelling."""
    metadata = folder / f"ms4_test_probe-{version}.dist-info" / "METADATA"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    (folder / "ms4_test_probe.py").write_text(f"__version__ = {version!r}\n")
    return {"name": name, "version": version, "location": str(folder)}


def test_duplicate_precedence(tmp_path: Path) -> None:
    """Reversing two search paths must reverse the chosen import and all candidates."""
    first = _install(tmp_path / "first", "MS4-Test-Probe", "1.0")
    second = _install(tmp_path / "second", "ms4_test_probe", "2.0")
    code = """
import sys, json, importlib.metadata
sys.path[:0] = sys.argv[1:]
from tools.qa.packages import package_evidence
import ms4_test_probe
sys.modules["absent_test_dependency"] = None
result = package_evidence()
assert result["python_path"] == sys.path
assert ms4_test_probe.__version__ == importlib.metadata.version("ms4-test-probe")
print(json.dumps([ms4_test_probe.__version__, result]))
"""
    for a, b in ((first, second), (second, first)):
        output = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                code,
                ROOT,
                a["location"],
                b["location"],
            ],
            text=True,
        )
        version, evidence = json.loads(output)
        assert version == a["version"]
        assert evidence["packages"] == {a["name"]: version}
        assert evidence["duplicate_packages"] == {a["name"]: [a, b]}
        assert Path(evidence["loaded_modules"]["ms4_test_probe"]).parent == Path(
            a["location"]
        )


def test_optional_path_is_child_only(tmp_path: Path) -> None:
    """The optional directory belongs in the pytest receipt, never the launcher."""
    optional = tmp_path / "optional"
    _install(optional, "ms4-test-probe", "3.0")
    test = tmp_path / "test_import.py"
    test.write_text(
        "def test_import():\n"
        "    import ms4_test_probe\n"
        "    assert ms4_test_probe.__version__ == '3.0'\n"
    )
    suite = Suite(
        Namespace(
            profile="fast",
            out=tmp_path / "out",
            locked_deps=False,
            optional_dir=optional,
        )
    )
    suite.pytest("child", [str(test)])
    assert suite.report["stages"]["child"]["status"] == "pass"
    child = json.loads((suite.out / "child.pytest.json").read_text())
    parent = json.loads((suite.out / "report.json").read_text())
    assert child["packages"]["ms4-test-probe"] == "3.0"
    assert str(optional) in child["python_path"]
    assert "ms4-test-probe" not in parent["packages"]
    assert str(optional) not in parent["python_path"] and str(optional) not in sys.path
