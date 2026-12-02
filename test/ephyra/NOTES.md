# Ephyra bug hunt: properties, sources, triage log

Property-based tests of the emeans extension with [Ephyra](https://github.com/datadog-labs/ephyra),
driving `build/release/duckdb` in a child process per case (`src/driver.rs`). Tested commit: see each finding.

Every expectation below has a source. A failure that contradicts none of them is not reported.

## Properties

| # | Property | Oracle | Source of the expectation |
|---|---|---|---|
| P1 | `emeans()` / `emeans_spherical()`: labels in 1..k (NULL only for rows a fractional single pass skipped), `len(obj)` = the recipe's `n_passes`, and every centroid with labelled rows is the mean of those rows (spherical: its direction) | invariant | docs/ALGORITHM.md "Closing: c_j = pass_sums_j / pass_counts_j where pass_counts_j > 0. Labels are the last pass's assignments"; README "Labels are 1-based ... they are the assignments of the last pass" |
| P2 | The same vectors as `FLOAT[]`, `DOUBLE[]` (values exact in float32), integer lists and `FLOAT[d]` arrays give the same result | metamorphic | README: these types are all accepted; the fit reads them as one float32 copy (docs/PLAN.md, SQL interface), so equal float32 data and seed give equal output: "the same seed gives the same result" |
| P3 | `emeans_threads` = 1 and = 8 give bit-identical results, also for batches large enough to be split | metamorphic | README Limits: "The result does not depend on the thread count"; docs settings: "The result is the same bits on any number of threads" |
| P4 | `emeans_assign` / `emeans_assign_spherical` / `emeans_assign_point` against a brute-force reference: the reported distance is the exact distance to the reported label, and no centroid is nearer beyond float32 rounding; equal distances go to the lower label | reference model | docs/ALGORITHM.md: chosen "by ‖c‖² − 2 x·c in float32 ... can pick a different centroid than exact arithmetic for near-ties; the distance to the chosen centroid ... is then recomputed exactly in double"; docs assign page: "Equal distances go to the lower label" |
| P5 | `emeans_cluster_id(g, k) OVER w` equals `emeans_assign_point(g, (emeans_agg(g, k) OVER w).centroids).label` row by row, and `emeans_agg`'s result does not depend on the order of the rows | metamorphic | README: "The two agree: emeans_cluster_id(geom, k) OVER w is the label emeans_assign_point(geom, (emeans_agg(geom, k) OVER w).centroids) gives"; "the result of a partition does not depend on the order of its rows (the points are sorted before clustering)" |
| P6 | `emeans_trace(..., 'lloyd', ...)`: from its own first frame, each frame is one Lloyd iteration of a local reference (assign to nearest, ties to the lower index, mean of assigned, empty clusters stay) | reference model | src/functions/emeans_trace.c: "'lloyd' uses full batches and a constant step of 1"; docs/ALGORITHM.md: "With α = 1 this is N_j = n_j and c_j = s_j / n_j, one Lloyd step" |
| P7 | `emeans_stream`: `sum(n)` = the non-NULL rows, `run.n` = that count, `len(run.obj)` = the recipe's passes, same result on 1 and 4 threads | invariant, metamorphic | docs stream page: "n: the rows assigned to the cluster in the closing pass" (the closing pass is full), "The same seed gives the same result, on any number of threads" |
| P0 | No crash anywhere: no INTERNAL / FATAL error, signal or hang, for valid or invalid input | crash | universal |

## Known, documented, not bugs

- Results differ from `NumpyEmeans` / numpy for the same seed (PCG32): no cross-implementation bit equality.
- `emeans_stream` and `emeans()` start and permute differently: no equality between them.
- A label is not always the nearest *final* centroid (labels come from the last pass while centroids move).
- Near-ties may pick a different centroid than exact arithmetic (float32 kernel).
- d ≤ 2: no revival. Spherical rows are not normalised.

## Triage log

### Finding 1: `emeans_assign` does not always give an exact tie to the lower label (docs overstate)

- Signature `p4:emeans_assign:tie_not_lowest_label`, commit 7a293e5. Shrunk:
  `emeans_assign([512.0625, 0.0625, 0.1875], [[1024, 0.125, 0.25], [0.125, 0, 0.125]])` returns label 2; both
  squared distances are exactly 262080.01171875. With the centroids swapped it returns label 1: the same centroid.
- Cause: the kernel picks by the float32 score ‖c‖² − 2 x·c with a strict `<` (src/core/assign.c, `pick_best`);
  ‖c₁‖² = 1048576.078125 is not a float32, so rounding decides the exact tie.
- Verdict: **intended behaviour, docs wrong.** docs/ALGORITHM.md and assign.h say a near-tie may pick another
  centroid than exact arithmetic; website/docs/functions/assign.md says without condition "Equal distances go to
  the lower label", which this contradicts. The fix is the docs sentence (ties go to the lower label when the
  float32 scores are equal, e.g. small coordinates). The property keeps checking ties where the kernel's
  scores are exact (|coordinates| ≤ 64): 465 such ties over 1,600 cases, all to the lowest label.
- Reproducer: the tie case in `test/sql/emeans_assign.test` (pins the behaviour; in the SQL suite, since it is
  intended). Docs fixed: website/docs/functions/assign.md (Next and 0.1.0) now states the condition.

### Finding 2: `emeans_stream` with a very large `nepochs` runs for minutes (intended)

- Signature `crash:hang` (P0, the 60 s case limit), commit 7a293e5. Shrunk: `emeans_stream('SELECT unnest([[0, 0],
  [1, 1], [10, 10]]) AS v', 2, nepochs := 1e6)`.
- Cause: one query per pass, about 0.4 ms each here (100 passes 0.29 s, 1,000 0.41 s, 5,000 2.10 s: linear), so a
  million passes take about 7 minutes. Not a deadlock.
- Verdict: **intended.** `max_execution_time` stops it (checked: 3 s), Ctrl-C does, and `emeans_max_work`
  refuses it up front (1.2e7 units against a 1e5 limit). Worth a docs line: the work measure (rows × k × d)
  does not count the per-pass query overhead, which dominates for tiny data and many passes.
- Docs: website/docs/functions/stream.md (Next and 0.1.0) now says each pass costs ~0.4 ms and that
  `emeans_max_work` does not count it; tests/crash.rs keeps 1e6 for the stream, which must stop at the deadline.

### Finding 3: a constant `emeans()` call runs its whole fit while the query is planned (real bug)

- Signature `crash:hang` (P0, with `max_execution_time = 15000` set: the call overran even that), commit 7a293e5.
  Shrunk: `SELECT emeans(<3 constant rows of d = 4000>, 3, 1e6, 0)`.
- Evidence: a stack sample during the run shows `emeans_fit` under `Binder::Bind` → `FunctionBinder::BindScalarFunction`
  → `FoldConstantArgument` → `ExpressionExecutor::EvaluateScalar`. `EXPLAIN SELECT emeans([[0, 0], [10, 10]], 1)`
  prints a plan whose projection is the fitted struct (`{'centroids': [[5.0, 5.0]], ...}`). With constant
  arguments DuckDB folds the call at bind / plan time, so:
  - `max_execution_time` does not bound it in the CLI (DuckDB enforces the deadline during execution only,
    duckdb/AGENTS.md): 1 s deadline, 12.8 s run (2e5 epochs), the deadline error only after the fit. The same
    fit over a table column stops at 1.0 s. (From Python the deadline did stop the constant call at ~1 s.)
  - `EXPLAIN` and `PREPARE` pay for the whole fit (11.8–12.3 s each).
  - Ctrl-C / `con.interrupt()` still stop it (interrupt flag, checked per step).
- Expected: README Limits and docs settings: "Every function that fits stops when its query is interrupted ... or
  passes max_execution_time". Planning a query should not run a fit.
- Verdict: **real bug.** Likely fix: register `emeans`, `emeans_spherical` and `emeans_trace` with a stability
  that DuckDB does not fold (`FunctionStability::VOLATILE`, or `CONSISTENT_WITHIN_QUERY`), so they run at
  execution, where the deadline applies. `emeans_recipe` and `emeans_assign*` are cheap; folding them is fine.
- Reproducer: `repro/fold_at_plan.py` (fails on 7a293e5 on both counts).
- **Fixed:** `emeans` and `emeans_spherical` (`src/cpp/emeans_cluster.cpp`, `SetVolatile`) and `emeans_trace`
  (`emeans_add_fit_overload`, `duckdb_scalar_function_set_volatile`) are volatile, which DuckDB never folds
  (`BoundFunctionExpression::IsFoldable`; `CONSISTENT_WITHIN_QUERY` would still be folded). Test first:
  `test/sql/emeans_fold.test` (EXPLAIN keeps the call) failed before, passes after; `repro/fold_at_plan.py` passes;
  the crash property's mask is gone and seed 3, which found it, is clean (the 1e6-epoch constant fits now stop at
  the deadline). Cost: DuckDB no longer merges two identical calls in one SELECT. The 0.1.0 docs carry it as a
  known issue.

### Test bugs fixed

- `error:FLOAT` (P1): a fractional single pass that rounds to zero rows is refused ("nepochs * n rounds to zero
  rows"), correctly; the property now expects that refusal exactly there (`.ephyra/refusals/zero_rows.txt`).
- P6 reach: ties between identical centroids (duplicate start rows) are decided by the lower index (bit-identical
  float32 scores), so they no longer skip a step; only near-ties between different centroids do (~40% of cases
  skip at least one step; the other steps are compared).
- P3 reach: 3 of 40 cases split a batch across threads; half the cases now take shapes that split (22 of 80).
- P0 deadline: legitimately long calls (nepochs := 1e6) are expected to stop at `max_execution_time` (15 s); only
  one that overruns the 60 s case limit counts as a hang. That is how finding 3 surfaced.
- `p4:emeans_assign_spherical:reported_not_exact`: the reference normalised the centroid in double; the extension
  scores against its float32 direction. The reference now rounds the direction to float32.
