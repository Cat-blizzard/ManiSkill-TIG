"""Build disposable A–D exports from pinned Git objects without checking out branches."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = "75836858103141831531d8afb41df695d1e749a7"
BASE = "6a595cf7ccd0f50500bfd7a7dec791bdb22b82b1"
ASSETS = "61362a95e965c4ee87d7ddb5190ef964b4d9ab88"
VISION = "abcf45a594769a29a1dd887e49390dbc622032e3"
SOURCES = {
    "A": [CORE],
    "B": [CORE, ASSETS],
    "C": [CORE, VISION],
    "D": [CORE, ASSETS, VISION],
}


def git(*args: str) -> str:
    """Query the QA repository, never a sibling checkout."""
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def overlays(probe: Path) -> dict:
    """Refuse any non-additive change or path collision on the independent branches."""
    files = set(git("ls-tree", "-r", "--name-only", CORE).splitlines())
    added = {}
    for tip in (ASSETS, VISION):
        if git("merge-base", CORE, tip) != BASE:
            raise ValueError(f"unreviewed branch point for {tip}")
        names = []
        for row in git("diff", "--no-renames", "--name-status", BASE, tip).splitlines():
            status, name = row.split("\t")
            if status != "A" or name in files or name == str(probe):
                raise ValueError(f"unsafe overlay in {tip}: {row}")
            names.append(name)
            files.add(name)
        added[tip] = names
    return added


def export(out: Path, revision: str | None = None) -> dict:
    """Export either additive branches or four activation modes on one integrated tree."""
    probe = Path("tools/qa/pickcube.py")
    sources = SOURCES
    if revision is None:
        added = overlays(probe)
    else:
        commit = git(
            "rev-parse", "--verify", "--end-of-options", revision + "^{commit}"
        )
        sources = {case: [commit] for case in SOURCES}
        added = {}
    out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "sources": sources,
        "base": BASE if revision is None else None,
        "added": added,
        "qa": git("rev-parse", "HEAD"),
        "probe_sha256": hashlib.sha256((ROOT / probe).read_bytes()).hexdigest(),
    }
    (out / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for case, revisions in sources.items():
        dest = out / case
        dest.mkdir()
        for rev in revisions:
            with subprocess.Popen(
                ["git", "archive", rev, "--", *added.get(rev, [])],
                cwd=ROOT,
                stdout=subprocess.PIPE,
            ) as archive:
                subprocess.run(
                    ["tar", "-xf", "-"], stdin=archive.stdout, cwd=dest, check=True
                )
                if archive.wait():
                    raise RuntimeError(f"git archive failed for {rev}")
        (dest / probe).parent.mkdir(parents=True, exist_ok=True)
        if (dest / probe).exists():
            raise ValueError(
                "integration already supplies a probe, review before reuse"
            )
        shutil.copyfile(ROOT / probe, dest / probe)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision")
    args = parser.parse_args()
    export(args.out, args.revision)
