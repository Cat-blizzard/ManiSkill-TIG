"""Noninteractive JSON CLI. Run python -m mani_skill.asset_manager --help."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from typing import Any

from mani_skill import ASSET_DIR

from ._download import DownloadPolicy
from ._snapshot import record, write_atomic
from .cache import AssetCache
from .errors import AssetError
from .integration import check_backend
from .manager import AssetManager
from .model import AssetRef, AssetSpec, public_url
from .recording import AssetRecorder
from .registry import AssetRegistry
from .run import explain_run, verify_run
from .verification import verify_manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mani_skill.asset_manager",
        description="Resolve and verify ManiSkill assets on Linux. JSON goes to stdout.",
    )
    parser.add_argument(
        "--catalog",
        action="append",
        type=Path,
        default=[],
        help="extend built-ins in order",
    )
    parser.add_argument(
        "--local-root", type=Path, default=ASSET_DIR, help="root for local assets"
    )
    parser.add_argument("--cache-dir", type=Path, help="private managed cache root")
    parser.add_argument(
        "--offline", action="store_true", default=None, help="never download"
    )
    parser.add_argument(
        "--total-timeout",
        type=float,
        default=DownloadPolicy.total_timeout,
        metavar="SECONDS",
        help="total acquisition budget per remote asset, including retries and lock waits",
    )
    parser.add_argument(
        "--lock-timeout",
        type=float,
        default=DownloadPolicy.lock_timeout,
        metavar="SECONDS",
        help="cumulative lock wait per cache operation",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser(
        "list", help="query registered assets without downloads"
    )
    listing.add_argument("--kind")
    listing.add_argument("--origin", choices=["local", "builtin", "remote"])
    for name, summary in (
        (
            "plan",
            "show exact dependencies and terms without opening assets or downloading",
        ),
        ("fetch", "materialize a verified dependency plan"),
        ("inspect", "show source and complete resource graphs"),
        ("record", "parse URDF, MJCF or USD and save an experiment"),
        ("probe", "compile with a specific Newton CPU solver"),
    ):
        sub = commands.add_parser(name, help=summary)
        sub.add_argument("assets", nargs="+", metavar="ID[@VERSION]")
        if name == "record":
            sub.add_argument("-o", "--output", type=Path, required=True)
        if name == "probe":
            sub.add_argument(
                "--backend", required=True, choices=["newton.mj_warp", "newton.steel"]
            )
            sub.add_argument(
                "--agent", action="store_true", help="reset and step a built-in robot"
            )
            sub.add_argument(
                "--evidence",
                action="store_true",
                help="show inspected hashes, parsed collision parameters and compile stage",
            )
    verify = commands.add_parser("verify", help="check an experiment offline")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--strict-framework", action="store_true")
    for name, summary in (
        ("verify-run", "check ordered evidence offline"),
        ("explain-run", "verify and summarize file reads, builds and changes offline"),
    ):
        run = commands.add_parser(name, help=summary)
        run.add_argument("manifest", type=Path)
        run.add_argument("--strict-framework", action="store_true")
        run.add_argument("--manifest-sha256")
        run.add_argument("--run-sha256")
    pin = commands.add_parser(
        "pin", help="create a pinned catalog from a local entry point"
    )
    pin.add_argument("identity", metavar="ID@VERSION")
    pin.add_argument("entrypoint", help="path relative to --local-root")
    pin.add_argument("--name")
    pin.add_argument("--kind", default="model")
    for option in (
        "source",
        "revision",
        "license",
        "redistribution",
        "package-dir",
        "srdf",
    ):
        pin.add_argument("--" + option)
    pin.add_argument("-o", "--output", required=True, type=Path)
    for name, summary in (
        ("seed", "import a matching local ZIP into the cache"),
        ("cache-check", "verify an existing remote cache entry"),
        ("evict", "remove one exact remote version and its partials"),
    ):
        sub = commands.add_parser(name, help=summary)
        sub.add_argument(
            "identity", metavar="ID@VERSION" if name == "evict" else "ID[@VERSION]"
        )
        if name == "evict":
            sub.add_argument(
                "--no-wait", action="store_true", help="fail when currently leased"
            )
        if name == "seed":
            sub.add_argument("archive", type=Path)
    return parser


def _pin(args: argparse.Namespace) -> dict[str, Any]:
    ref = AssetRef.parse(args.identity)
    spec = AssetSpec(
        ref.id,
        ref.version,
        args.name or ref.id,
        args.kind,
        args.entrypoint,
        source=args.source,
        revision=args.revision,
        license=args.license,
        redistribution=args.redistribution,
        package_dir=args.package_dir,
        srdf=args.srdf,
    )
    manager = AssetManager(AssetRegistry([spec], local_root=args.local_root))
    frozen = manager.pin_local(ref)
    if args.output.resolve() in {
        (manager.registry.root(ref) / f.path).resolve() for f in frozen.files
    }:
        raise ValueError("the catalog output would overwrite an asset")
    write_atomic(args.output, json.loads(AssetRegistry([frozen]).dumps()))
    return {
        "catalog": str(args.output),
        "asset": str(ref),
        "tree_sha256": frozen.tree_sha256,
    }


def _run(args: argparse.Namespace) -> tuple[bool, object]:
    cmd = args.command
    if cmd in ("pin", "record") and args.output.resolve() in {
        path.resolve() for path in args.catalog
    }:
        raise ValueError("the output would overwrite an input catalog")
    if cmd == "pin":
        return True, _pin(args)
    registry = AssetRegistry.builtin(local_root=args.local_root)
    for path in args.catalog:
        registry.include(path)
    policy = DownloadPolicy(
        total_timeout=args.total_timeout, lock_timeout=args.lock_timeout
    )
    cache = AssetCache(args.cache_dir, offline=args.offline, policy=policy)
    manager = AssetManager(registry, cache=cache)
    if cmd == "list":
        return True, [
            {
                "id": a.id,
                "version": a.version,
                "kind": a.kind,
                "name": a.name,
                "origin": a.origin,
                "license": a.license,
            }
            for a in registry.list(kind=args.kind, origin=args.origin)
        ]
    if cmd == "plan":
        return True, [
            {
                "asset": str(s.ref),
                "entrypoint": s.entrypoint,
                "origin": s.origin,
                "kind": s.kind,
                "source": public_url(s.source) if s.source else None,
                "revision": s.revision,
                "license": s.license,
                "redistribution": s.redistribution,
                "backends": list(s.backends),
                "dependencies": [str(dep) for dep in s.dependencies],
                "pinned_files": len(s.files),
                "tree_sha256": s.tree_sha256,
                "archive_sha256": s.archive.sha256 if s.archive else None,
            }
            for s in registry.plan(*args.assets)
        ]
    if cmd == "fetch":
        with manager.acquire(*args.assets) as assets:
            return True, [
                {
                    "asset": str(a.spec.ref),
                    "path": str(a.path),
                    "tree_sha256": a.spec.tree_sha256,
                }
                for a in assets
            ]
    if cmd == "inspect":
        with manager.acquire(*args.assets) as assets:
            return True, [record(a, manager.scanner.scan(a)) for a in assets]
    if cmd == "explain-run":
        return True, explain_run(
            args.manifest,
            manager,
            strict_framework=args.strict_framework,
            manifest_sha256=args.manifest_sha256,
            run_sha256=args.run_sha256,
        )
    if cmd == "verify-run":
        result = verify_run(
            args.manifest,
            manager,
            strict_framework=args.strict_framework,
            manifest_sha256=args.manifest_sha256,
            run_sha256=args.run_sha256,
        )
        return result.ok, {"ok": result.ok, **asdict(result)}
    if cmd == "verify":
        result = verify_manifest(
            args.manifest, manager, strict_framework=args.strict_framework
        )
        return result.ok, {"ok": result.ok, **asdict(result)}
    if cmd == "record":
        recorder = AssetRecorder(manager)
        for key in args.assets:
            recorder.parse(key)
        recorder.save(args.output)
        return True, {
            "manifest": str(args.output),
            "sha256": recorder.manifest()["manifest_sha256"],
        }
    if cmd == "probe":
        reports = [
            check_backend(
                manager, key, args.backend, agent=args.agent, evidence=args.evidence
            )
            for key in args.assets
        ]
        rows = [asdict(x) for x in reports]
        if not args.evidence:
            for row in rows:
                del row["evidence"]  # Preserve the original compact JSON fields.
        return all(x.status in {"compiled", "stepped"} for x in reports), rows
    if cmd == "evict":
        spec = registry.get(AssetRef.parse(args.identity))
        return True, {
            "asset": str(spec.ref),
            "removed": cache.evict(spec, wait=not args.no_wait),
        }
    spec = registry.get(args.identity)
    entry = cache.seed(spec, args.archive) if cmd == "seed" else cache.check(spec)
    return True, {
        "asset": str(spec.ref),
        "path": str(entry),
        "tree_sha256": spec.tree_sha256,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            success, output = _run(args)
        print(
            json.dumps(
                output, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True
            )
        )
        return 0 if success else 1
    except (AssetError, ValueError, ImportError, OSError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
