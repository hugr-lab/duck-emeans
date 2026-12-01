# Ephyra bug hunt: report

Property-based tests of the emeans extension at commit 7a293e5 (`main`, v0.1.0 plus docs), DuckDB 2.0.0 CLI,
macOS arm64, with [Ephyra](https://github.com/datadog-labs/ephyra) (`d5f6fe8`). Each case runs a script in a
fresh `duckdb` process with the release build loaded (`src/driver.rs`, after the mssql extension's harness).
NOTES.md has the properties, the source of every expectation, and the triage log.

## Properties and runs

| Property | File | Cases | Result | Reach |
|---|---|---:|---|---|
| P1 closing-pass invariant (labels, obj length, centroid = mean of its rows), P2 FLOAT / DOUBLE / FLOAT[d] / integer inputs equal | tests/fit.rs | 900 | clean | 59 fractional passes, 283 spherical, 327 with a revival split |
| P4 `emeans_assign*` against a brute-force reference, ties | tests/assign.rs | 1,600 | finding 1 | 1,758 exact ties, 465 with exact float32 scores; 687 centroids-as-column |
| P5 `emeans_cluster_id` = `emeans_assign_point` over `emeans_agg`; `emeans_agg` independent of row order | tests/spatial.rs | 900 | clean | 632 with NULL or EMPTY points, 299 geographic, 564 with several partitions |
| P6 `emeans_trace(..., 'lloyd')` is Lloyd, frame by frame, train MSE | tests/lloyd.rs | 900 | clean | ~40% of cases skip a near-tie step; the others compare every step |
| P3 1 vs 8 threads bit-identical (`emeans`, `emeans_agg`, `emeans_stream`), P7 stream counts and passes | tests/threads.rs | 160 | clean | 22 of the last 80 split a batch across threads |
| P0 no crash or hang on hostile arguments, every function, under a 15 s deadline | tests/crash.rs | 4,500 | findings 2, 3 | 1,045 answered, 3,454 refused cleanly |

P0 also runs inside every other property. No INTERNAL error, signal or stray error line appeared anywhere.

## Findings

1. **`emeans_assign` breaks some exact ties by float32 rounding, not by the lower label** (intended; the docs
   overstate). Both centroids exactly 262080.01171875 from the query, label 2 returned. The kernel decides by
   float32 scores (docs/ALGORITHM.md, near-ties); website/docs/functions/assign.md says without condition "Equal
   distances go to the lower label". Fixed: the docs sentence; the case is pinned in `test/sql/emeans_assign.test`.
2. **`emeans_stream` with `nepochs := 1e6` runs ~7 minutes** (intended). One query per pass, ~0.4 ms each, linear;
   `max_execution_time`, Ctrl-C and `emeans_max_work` all stop it. Worth a docs line: the work measure (rows × k ×
   d) does not count the per-pass overhead.
3. **A constant `emeans()` call runs its whole fit while the query is planned** (real bug). DuckDB folds the call
   at bind / plan time: `EXPLAIN` prints the fitted result as a constant, `EXPLAIN` and `PREPARE` take the full
   fit's time, and in the CLI `max_execution_time` does not bound it (1 s deadline, 12.8 s run). This contradicts
   "every function that fits stops when ... passes max_execution_time". Likely fix: register `emeans`,
   `emeans_spherical` and `emeans_trace` with a stability DuckDB does not fold. `repro/fold_at_plan.py` fails on
   7a293e5. **Fixed** in the same pull request: the three functions are volatile (`test/sql/emeans_fold.test`).

Test bugs found and fixed along the way are listed in NOTES.md (an expected refusal, the spherical reference's
rounding, and three reach problems).

## Limits

- Tested on macOS arm64 only (Accelerate kernel). The portable kernel (`use_blas = 0`, Linux, Windows, WASM) was
  not driven by these properties.
- Small data for P1, P2, P4–P6 (n ≤ 40, d ≤ 5); large data only in P3 / P7. Values are dyadic and small by design,
  so float32 rounding is mostly exact; finding 1 came from the large end of the pool.
- Not covered: `emeans_stream` under a `memory_limit` (the SQL tests and `make test_interrupt` cover it), the
  stream's start and permutation against a model, quality of the clustering (CI's faiss comparison covers it).
- P6 skips steps with a near-tie between different centroids.

## Running

```sh
cd test/ephyra
cargo test --release                          # every property, default case counts
EPHYRA_SEED=7 EPHYRA_TESTS=2000 cargo test --release --test assign
EPHYRA_SHRINK_MAX_STEPS=300 EPHYRA_SHRINK_TIMEOUT_MS=60000   # cap shrinking for long runs
```

It needs `GEN=ninja make release` first (it drives `build/release/duckdb` with the build's extension; `EPH_DUCKDB`
and `EPH_EXT` override both). Failures go to `.ephyra/findings/<signature>.txt`, expected refusals to
`.ephyra/refusals/`.
