# Cache and CPU measurements

These are measurements on one Linux host with Python 3.13.5, two OpenMP
threads, one BLAS thread, a warm local filesystem and CPU simulation. They
are regression references, not guarantees. All network tests use loopback.
All damage and eviction are confined to private temporary directories.

## Reproduce the tests

```bash
python -m pytest -q tests/asset_manager/test_{cache,cache_processes,cli}.py
work=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m examples.assets.benchmark_assets --files 1000 --repeats 8 --out "$work/graph.json"
python -m examples.assets.benchmark_assets --files 4096 --repeats 3 --out "$work/large.json"
for solver in mj_warp steel; do
  python -m examples.assets.benchmark_assets --backend "newton.$solver" \
    --repeats 7 --out "$work/$solver.json"
  for arm in native manifest history; do
    python -m examples.assets.benchmark_assets --backend "newton.$solver" \
      --arm "$arm" --repeats 12 --out "$work/$solver-$arm.json"
  done
done
```

The benchmark checks the pinned graph and fails if a metadata-only callback
gets a read receipt. It warms each case once, rotates case order and keeps
wall time, process CPU time, /proc RSS before and after collection, and
process high-water samples. Collection and serialization are outside the
timed section. Use independent interpreter invocations for memory.

## Concurrency and recovery

* Six spawned workers made 12 requests for one 33-file ZIP after an HTTP
  interruption. A single Range request completed it. Only one extraction
  ran, and no tree appeared during the paused transfer. All workers
  returned the same pinned tree and only their one reader file was marked
  as verified bytes.
* A same-length change in `part/003.bin` failed offline with the path
  and checksum. Twelve competing repair clients made one further request
  and one extraction. A separate process received `CacheBusyError` for
  an active lease and could evict the version after the last release.
* A child exited with status 26 immediately after the sixth member was
  extracted. No public tree was visible. Offline lookup rejected the
  unfinished version. The next online fetch reused the verified archive,
  completed without another HTTP request and cleared its work directory.
* Files at 0444 and directories at 0555 supported offline verification
  without adding paths. Share the **whole preseeded cache**, including its
  lock files. An empty read-only root cannot be populated.
* An additional three-round stress run used nine spawned processes each.
  Six clients acquired two assets in alternating order with one shared
  dependency. Two clients evicted versions and one ran offline. Across
  all rounds, 1,080 online leases, 426 offline hits, 24 legitimate misses,
  240 eviction attempts, 120 removals and 9,036 payload comparisons
  completed. Three final trees verified after each round. Scheduling affects
  these counts. No partial reads were seen. The stress driver's optional
  multiprocessing manager required a shorter private TMPDIR for its Unix
  socket. The checked-in pytest cases use no such manager.

`resolve` releases the lock on return. Use `manager.acquire` around live
consumers, or `recorder.environment` through close for an owned task.
`cache.evict(spec, wait=False)` and `evict ID@VERSION --no-wait` fail
promptly if another client holds the version. Do not wait for exclusive
access from inside a lease you hold. Local files are never evicted.
The lock covers cooperating Linux processes. Concurrent external writers,
network filesystem semantics, power loss and unrelated deletion are outside
this test. Keep published releases immutable.

## File graph

A profile of 256 small buffers exposed repeated resolution of the root
and every declared path. The revised scanner resolves the root once,
checks containment at each hash, and captures size and SHA-256 from the
same file. It checks the logical binding again after hashing. It keeps no
cross-run stat-only digest cache.

The paired run compared `e5f78bb` and the revised scanner in the same
process, alternating order over eight samples of the **same** graph of 1,002
files, 8,504,697 bytes. The full run documents compared equal. The tree was
`a242a587c3e1c58476f539819a85b8f4bdc27d3ceef72da1be11729b5f96d0e7`.
Independent unpaired runs had shown noise in the opposite direction.

| Operation | Before median wall ms | Revised wall ms | Revised CPU ms |
| --- | ---: | ---: | ---: |
| Resolve with pins | 100.41 | 81.12 | 81.08 |
| Inspect with references | 381.48 | 229.54 | 229.39 |
| Pre/post checks and metadata callback | 895.73 | 526.02 | 525.63 |

A separate scale probe with 4,098 files, 8,863,833 bytes and three timed
samples measured 287.69, 1,020.23 and 2,074.75 ms respectively. The compact
history after four events took 1,866,818 bytes. Extrapolation to remote
filesystems, very large datasets or cold storage needs separate measurements.

## Repeated PickCube creation

Core `75836858`, two worlds with Panda and the table, seed 137, one
create/reset/close cycle per timed call. No sensor, strace, trajectory or
export I/O in this probe. The manifest arm constructs a fresh v1 recorder
and resets natively. The history arm retains ordered events and verifies
the reset through the owned session. Timings use seven samples per arm,
high-water marks use a separate warmup plus twelve samples per process.

| Backend | Arm | Wall median ms | CPU median ms | Process peak MiB | Post-GC RSS range MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| MJWarp | native | 541.68 | 555.81 | 669.54 | 603–650 |
| MJWarp | manifest | 620.88 | 635.77 | 680.77 | 616–645 |
| MJWarp | history | 667.27 | 685.20 | 674.52 | 590–611 |
| Steel | native | 483.61 | 482.73 | 619.36 | 535–538 |
| Steel | manifest | 542.80 | 542.23 | 613.33 | 541–544 |
| Steel | history | 633.28 | 632.71 | 614.10 | 532–568 |

History added about 126 ms and 150 ms per cycle in these paired trials.
The 16 events per backend shared one runtime configuration and one topology.
Compact histories were 46,095 and 47,307 bytes respectively. Process RSS
includes solver state, JIT, libraries and allocator retention. These data
cannot attribute a small memory difference to the recorder or rule out
long-run leaks. Keep detailed checkpoints at experiment boundaries, avoid
unnecessary per-step hashing, and rotate long runs at an application-defined
boundary. Never trade a missing measurement for an inferred positive read.
