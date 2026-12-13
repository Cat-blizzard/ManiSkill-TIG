"""Build disposable A–D exports from pinned Git objects without checking out branches."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Literal, TypedDict

ROOT = Path(__file__).resolve().parents[2]
PROBE = Path("tools/qa/pickcube.py")
CORE = "75836858103141831531d8afb41df695d1e749a7"
BASE = "6a595cf7ccd0f50500bfd7a7dec791bdb22b82b1"
ASSETS = "61362a95e965c4ee87d7ddb5190ef964b4d9ab88"
VISION = "abcf45a594769a29a1dd887e49390dbc622032e3"
SOURCES: dict[str, list[str]] = {
    "A": [CORE],
    "B": [CORE, ASSETS],
    "C": [CORE, VISION],
    "D": [CORE, ASSETS, VISION],
}


class ExportManifest(TypedDict):
    """Identify the exported commits, their embedded probe and the QA replacement."""

    sources: dict[str, list[str]]
    base: str | None
    added: dict[str, list[str]]
    qa: str
    probe_sha256: str
    integrated_probe_sha256: str | None


def git(*args: str) -> str:
    """Query the QA repository, never a sibling checkout."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def overlays(probe: Path) -> dict[str, list[str]]:
    """Refuse any non-additive change or path collision on the independent branches."""
    files = set(git("ls-tree", "-r", "--name-only", CORE).splitlines())
    added: dict[str, list[str]] = {}
    for tip in (ASSETS, VISION):
        if git("merge-base", CORE, tip) != BASE:
            raise ValueError(f"unreviewed branch point for {tip}")
        names: list[str] = []
        for row in git("diff", "--no-renames", "--name-status", BASE, tip).splitlines():
            status, name = row.split("\t")
            if status != "A" or name in files or name == str(probe):
                raise ValueError(f"unsafe overlay in {tip}: {row}")
            names.append(name)
            files.add(name)
        added[tip] = names
    return added


def install_probe(
    dest: Path,
    payload: bytes,
    *,
    name: Literal["pickcube.py", "packages.py", "pytest_evidence.py"] = "pickcube.py",
) -> str | None:
    """Install one QA file in a disposable tree and return any embedded digest."""
    target = dest / PROBE.with_name(name)
    for path in (dest, target.parent.parent, target.parent, target):
        if path.is_symlink():
            raise ValueError(f"refusing symlink in probe path: {path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    previous = None
    if target.exists():
        if not target.is_file() or target.stat().st_nlink != 1:
            raise ValueError(f"expected a single regular probe file: {target}")
        previous = hashlib.sha256(target.read_bytes()).hexdigest()
        target.unlink()
    with target.open("xb") as handle:
        handle.write(payload)
    return previous


def export(out: Path, revision: str | None = None) -> ExportManifest:
    """Export either additive branches or four activation modes on one integrated tree."""
    payload = (ROOT / PROBE).read_bytes()
    sources = SOURCES
    added: dict[str, list[str]]
    if revision is None:
        added = overlays(PROBE)
    else:
        commit = git(
            "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"
        )
        sources = {case: [commit] for case in SOURCES}
        added = {}
    out.mkdir(parents=True, exist_ok=False)
    manifest: ExportManifest = {
        "sources": sources,
        "base": BASE if revision is None else None,
        "added": added,
        "qa": git("rev-parse", "HEAD"),
        "probe_sha256": hashlib.sha256(payload).hexdigest(),
        "integrated_probe_sha256": None,
    }
    for case, revisions in sources.items():
        dest = out / case
        dest.mkdir()
        for rev in revisions:
            with subprocess.Popen(
                ["git", "archive", rev, "--", *added.get(rev, ())],
                cwd=ROOT,
                stdout=subprocess.PIPE,
            ) as archive:
                subprocess.run(
                    ["tar", "-xf", "-"], stdin=archive.stdout, cwd=dest, check=True
                )
                if archive.wait():
                    raise RuntimeError(f"git archive failed for {rev}")
        original = install_probe(dest, payload)
        if case == "A":
            manifest["integrated_probe_sha256"] = original
        elif original != manifest["integrated_probe_sha256"]:
            raise ValueError("inconsistent embedded probes across exported cases")
    (out / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision")
    args = parser.parse_args()
    export(args.out, args.revision)
