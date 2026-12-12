# Asset development log

## 2026-12-12 · Baseline and audit

Verified the local and Linux clones and all worktrees before editing. The local
core head was `6a595cf7`. The Linux core branch initially pointed to `5ec6f7fb`.
Transferred the seven missing commits as objects, left core refs untouched, and
created independent `codex/ms4-assets` worktrees at `6a595cf7`. On the next
read the core branch had advanced to `2fd9715`. Its package diff touched the
Newton simulator, outside the asset module.

Kept the virtual environment and logs in the sibling directory
`ms4-assets-experiments`. Created an independent CPython 3.13.5 venv with private
copies of installed dependencies, excluding the editable package and path hooks.
Verified the import origin, pytest 9.1.1, Ruff 0.15.2, Pyright 1.1.411, Newton
1.8.0, MuJoCo 3.17.0, Warp 1.19.0 and usd-core 26.8. Directed caches to this
experiment and disabled GPU visibility. No dependency or configuration changes.

Enumerated tracked assets and XML references. All 50 distinct robot meshes
exist. The xArm6 OBJ also references its adjacent MTL. Compared the table
Git blob with MS3 and read the provenance records. See [audit](audit.md).

## Stage 1 · Catalog and identity

Implemented explicit registries with deterministic JSON, exact versions, local
root bindings, content-pinned package records, remote declarations and transactional
extensions. Dependencies resolve in deterministic order before file I/O. The
shipped catalog includes the 65 files and uses SHA-256 over sorted path and file
digest pairs. Preserved the three robot UIDs. No unverified license was inferred.

Linux `python -m pytest -q -p no:cacheprovider tests/asset_manager` passed 37 tests
(`logs/01-registry.txt`). Ruff and strict Pyright passed for the package. Checked
all shipped bytes, a 1,200-node dependency chain, ambiguity, missing versions,
cycles, directory changes, malformed JSON, symlink escape and changed or missing
files. The registry alone handles local and packaged paths. Remote acquisition
and discovery of additional referenced files are the next stages.
