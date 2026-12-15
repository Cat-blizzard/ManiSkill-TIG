# Linux acceptance checklist

The original checks below are retained. For current integration see the
[phase 2 gates](phase2-acceptance.md) and [QA handoff](phase2-handoff.zh-CN.md).

- [x] Verify independent baseline, worktrees, environment, public planning and audit.
- [x] Validate exact identities, deterministic catalogs, graph errors, paths and shipped files.
- [x] Verify downloads, interrupted transfers, concurrent access, atomic publication,
      offline hits and misses, corruption, version and archive safety.
- [x] Resolve URDF/SRDF, MJCF, USD, material and texture graphs. Diagnose missing
      resources and report the limits of backend compatibility.
- [x] Reproduce successful loads across directories and detect changes in model,
      transitive resource, dependency, provenance and version.
- [x] Exercise Panda, SO100, xArm6 and table through real existing import/build paths.
- [x] Test examples, CLI failures, distribution contents and isolated installation.
- [x] Check formatting, lint, types, regression scope and compatibility with newer core.
- [x] Document migration, API, limitations and integration choices. Verify a clean,
      self-contained series of commits and no edits outside the authorized scope.

## Maintainer checks

Run the [Linux regression commands](migration.md#reproduce-the-checks) in an
isolated environment. Preserve the exact tested revision and active extras with
the results. A missing optional dependency only justifies a skip in the
lightweight environment. Check the full stack separately.

| Contract | Repeatable evidence |
| --- | --- |
| Stable IDs, 65 package files, no eager downloads, graph and path failures | [Registry tests](../../tests/asset_manager/test_registry.py) |
| Interruption, crash, competing processes, read-only access, ZIP denial, pin conflicts | [HTTP and cache tests](../../tests/asset_manager/test_cache.py) |
| R3 deadlines, retry order, header trickles, worker exit | [Loopback transfer cases](../../tests/asset_manager/test_transfer.py) |
| R3 staging, lease contention, read-only integrity and process loss | [Concurrent cache](../../tests/asset_manager/test_cache_processes.py) and [permissions](../../tests/asset_manager/test_output_permissions.py) |
| R3 returned stream bytes, aliases, private child replay and tamper checks | [Stream evidence](../../tests/asset_manager/test_stream_reads.py) and [joint acceptance](joint-r3.zh-CN.md) |
| Direct and transitive file references, imports, custom reader scope | [Resource tests](../../tests/asset_manager/test_resources.py) and [USDZ cases](../../tests/asset_manager/test_usdz.py) |
| Normal agents, raw models, compilation and measured limitations | [CPU integration](../../tests/asset_manager/test_integration.py) and [backend results](migration.md#cpu-evidence) |
| Transactional load records, changed data, provenance, versions, relocation, real PickCube | [Experiment tests](../../tests/asset_manager/test_recording.py) |
| Command-line use, examples, empty cache and malformed requests | [CLI tests](../../tests/asset_manager/test_cli.py) |
| Live upstream request, two Python environments, packaging and newer core | [Development evidence](development.md) |

For the independent asset branch, verify the changes under
`mani_skill/asset_manager`, `tests/asset_manager`, `examples/assets` and `docs/assets`.
The original [asset work plan](PLAN.md) now lives alongside this checklist.
Re-run probes after any loader, asset or solver
change. Keep observed rejections visible in the handoff.
