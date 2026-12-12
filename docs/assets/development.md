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
