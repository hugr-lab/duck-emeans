# Plan

e-means has no C or C++ source of its own: the reference is Python, with FAISS doing the nearest-centroid
search on CPU and Triton/CuTe kernels on GPU. This extension is a reimplementation in C11 of the
algorithm in `base.py` and `e_means.py` (about 1,100 lines together), against the stable DuckDB C
extension API, for DuckDB 2.0.

## SQL interface

The data goes through a LIST, as in `cpt`: the C API has no table-in/table-out functions, and e-means
needs the whole dataset for its random permutations anyway.

```sql
SELECT emeans(list(embedding ORDER BY id), 1000) FROM docs;
-- STRUCT(centroids LIST<LIST<FLOAT>>, labels LIST<INTEGER>, obj LIST<DOUBLE>,
--        batch_size BIGINT, alpha0 DOUBLE, n_splits INTEGER)

SELECT id, emeans_assign(embedding, c.centroids) FROM docs, (SELECT emeans(...) AS c FROM docs);
-- STRUCT(label INTEGER, distance DOUBLE)

SELECT emeans_recipe(1000000, 1000, 128, 2.0);
-- STRUCT(batch_size, alpha0, batch_law, n_passes, total_steps)
```

Overloads: `emeans(x, k)`, `emeans(x, k, nepochs)`, `emeans(x, k, nepochs, seed)`, and
`emeans_spherical(...)`. Vectors are accepted as `LIST<DOUBLE>`, `LIST<FLOAT>` and the fixed-size
`FLOAT[d]` array that the `vss` extension uses. Centroids come back as `LIST<LIST<FLOAT>>` first;
returning `FLOAT[d]` needs the bind callback to see `d`. `emeans_assign` converts a constant centroid
argument once in bind and caches the norms, so the hot path is a plain n × k × d loop.

## Core (`src/core/`, no DuckDB dependency)

- `recipe.c` (done): batch laws B = c · k^0.134749 · n^0.876473 · T^0.813344 with c = 0.035134
  (throughput) or 0.00439175 (quality; `auto` picks it for d ≤ 16), rounded to the nearest power of
  two and capped; step law α0 = 0.8244 · k^-0.4617 · B^0.9003 · n^-0.4498 · T^-0.1057 clamped to
  [1e-4, 1]; pass schedule; cosine schedule α = α0 · (0.1 + 0.9 · ½(1 + cos(π · step/total))).
- `rng.c` (done): PCG32 and a partial Fisher–Yates shuffle. Numpy's permutation cannot be matched
  bit for bit, so tests compare objectives and assignments, not centroid bits.
- `assign.c` (done, plain loop): exact nearest centroid, squared differences in double. Phase 5 replaces
  it with ‖x‖² + ‖c‖² − 2 x·c in blocked loops (64 rows × 64 centroids × d) so the compiler can
  vectorise. No BLAS.
- `emeans.c` (done): state is the centroid c_j and mass N_j (initially 2^-16). Per batch: assign, accumulate
  n_j and s_j; N_j ← (1 − α) N_j for all j; for n_j > 0, N_j += α n_j and
  c_j += (α n_j / N_j)(s_j / n_j − c_j). α = 1 is one Lloyd step. Every 5 steps: revival, with
  threshold τ ΣN_j / k (τ = 0.1, none for d ≤ 2), donors sampled with Gumbel keys
  log N_j − log(−log u), split at ±1e-4 relative offset with the mass halved. After the last pass the
  closing mean c_j = pass_sums_j / pass_counts_j; labels are the last pass's assignments. Spherical:
  normalised centroids, argmax dot product, objective Σ(2 − 2·sim).
- Budget: a scalar function cannot be interrupted, so the assignment loop charges a budget and a
  setting bounds it. Threads inside one call come later: DuckDB gives one `emeans()` call one thread,
  and the assignment is where the time goes.

## Phases

1. Scaffold (done): repository, build, CI, test gates, `emeans_recipe`.
2. Core (done): rng, assign kernel, the loop; C tests, Lloyd equivalence (B = n, α0 = 1 reproduces two
   Lloyd iterations computed by hand on a 6-point set), revival on a set with two dead initial centroids,
   closing means, determinism, fault injection, 8 threads under TSan.
3. SQL (done): `emeans`, `emeans_assign`, LIST and ARRAY inputs (arrays through the implicit cast),
   NULL handling, errors, the `emeans_max_work` setting, sqllogictests, a threads test.
4. Validation (done): the recipe matches faiss-cpu 1.16.0 for 220 shapes; the final objective is within
   1% of `NumpyEmeans` on Gaussian mixtures (n = 100k, d = 16 and 128, k = 256); `emeans_assign` agrees
   with `faiss.knn`; benchmark in docs/BENCHMARK.md (2.5× slower than FAISS at d = 16, 13× at d = 128).
5. Done: the blocked kernel, spherical, `emeans_assign` reusing prepared centroids within a chunk, the
   budget setting (phase 3). Not done: `FLOAT[d]` output, because the stable C API cannot set a return
   type at bind (cast in SQL instead); folding constant centroids at bind, because asking for a bind
   argument fails for scalar subqueries.
6. Done: threads inside one call (`src/core/parallel.c`: POSIX threads, Win32 threads, one thread in
   WASM), used only for batches with at least 4 million units of work per thread, and Accelerate's sgemm
   for the kernel on macOS. `emeans()` now beats NumpyEmeans on an M5 Pro (docs/BENCHMARK.md).
7. GPU, as a separate build that users choose: the community extension stays CPU-only, and a second
   build adds a GPU backend (Metal on Apple silicon; CUDA later). Built in four stages (below, "GPU"): the
   Metal backend, `SET emeans_gpu`, and a release binary for DuckDB v2.0.1 on osx_arm64 (`gpu.yml`). CUDA and
   the performance items at the end of stage 4 remain.
8. Done: the DuckDB-WASM demo (`web/`, GitHub Pages).
9. Done: the playground in the style of the e-means site's (Lloyd and e-means side by side with Voronoi
   cells, train and held-out test MSE over epochs, playback), in Scala.js and Laminar, on `emeans_trace`
   and the core's constant-step (Lloyd) mode.
10. Done: spatial clustering. `emeans_agg` (aggregate and window function over POINT geometries or vectors)
    and `emeans_assign_point`, after PostGIS's `ST_ClusterKMeans`; geographic CRSs on the sphere.
11. Done: the move from the stable C API to DuckDB's C++ API, keeping the numerical core in C (below).
12. Done: published in `duckdb/community-extensions` (duckdb/community-extensions#3633, merged 16 November
    2026), so `INSTALL emeans FROM community` installs v0.1.0 on DuckDB 2.0 (Linux x86-64 and arm64, macOS
    arm64, Windows MSVC and MinGW, the three WASM builds). Before it: the documentation site (`website/`,
    Docusaurus, as the mssql extension has; published at the root of hugr-lab.github.io/duck-emeans/ with the
    demos under /demo/, #24), `description.yml` brought up to date, and the v0.1.0 release, whose commit the
    community entry pins.
13. Done (merged in #22): streaming e-means for data larger than memory, as separate functions (below).
14. Later: e-means across machines with DuckDB Scales, once Scales is open source (planned for H1 2027;
    below).

## Moving to the C++ API

The stable C API was chosen so one binary would load in every DuckDB release. emeans targets DuckDB 2.0
only, so that advantage is small, and the C API keeps blocking things the C++ API has:

- Memory that spills. The C API's only allocator is `duckdb_malloc`, a heap wrapper: emeans's buffers
  (a float copy of the input, the aggregate's points) are invisible to `memory_limit` and cannot go to
  disk. The C++ API's `BufferManager` gives spillable, accounted blocks.
- A real `ST_ClusterKMeans`. A C++ window function (`ExtensionLoader::RegisterFunction(WindowFunction)`
  in v2.0.0), or an aggregate's window callback, which receives the current row (`idx_t rid`), can
  return each row's cluster id in one call, where the C API needs `emeans_assign_point` as a second.
- Argument types at bind (a GEOMETRY's CRS without the ANY parameter), return types at bind (`FLOAT[d]`
  centroids), interruptible queries (the work limit becomes optional), DuckDB's task scheduler (in place
  of the thread shim), and bind-time constant folding without the scalar-subquery failure.

The cost: the extension builds against DuckDB's C++ headers (the C++ extension template, DuckDB as a
submodule, compiled in CI), each DuckDB release needs a rebuild (the community pipeline does this), and
internal APIs can change between releases.

Stages, each with every SQL test passing:

1. Scaffold (done): the C++ template's build, DuckDB v2.0.0 as a submodule, and
   a C++ entry point that registers the existing C functions unchanged. Inside DuckDB a
   `duckdb_connection` is a `Connection *` (see `duckdb_connect` in `src/main/capi/v1/duckdb-c.cpp`), so
   the C++ `Load` hands the C registrations a `Connection` on the loader's database. The C sources
   include a shim `duckdb_extension.h`, so their calls bind to the C API inside DuckDB. The CRAP gate
   takes its SQL coverage from a DuckDB build with only the extension instrumented, so it scores the
   C++ as well as the C. The C API build stayed available (`make -f Makefile.capi`) until step 4.2.
2. Spilling memory (done): the input copy, the fit's workspace and the aggregate's points in
   `BufferManager` blocks (`src/include/emeans_mem.h`, `src/cpp/emeans_mem.cpp`). An aggregate state's
   block is pinned only inside a callback, so between callbacks it can go to `temp_directory`.
   `test/sql/emeans_memory.test` runs a `GROUP BY` whose states exceed `memory_limit`, and a single group that does.
   Since #61 the aggregate's fit spills as well: it asks DuckDB's `TemporaryMemoryManager` (`emeans_reserve`), and
   without enough memory runs `emeans_fit_external` (`src/core/external.c`), an external sort, k-means++ over
   blocks and passes fed to the core's stream, to the same bits (`test/sql/emeans_agg_external.test`).
3. `emeans_cluster_id(geom, k) OVER (...)` (done): the per-row id in one call, compared again with
   PostGIS (docs/POSTGIS.md). It is a DuckDB `WindowFunction` (`src/cpp/emeans_window.cpp`), like
   `ntile`: it asks for the partition bounds, puts its arguments in the window's collection, and fits
   each partition once, on the first row evaluated, behind a lock that the threads of a hash group
   share. The fit and the labels are emeans_agg's C code (`emeans_agg.h`), so the id equals
   `emeans_assign_point(geom, (emeans_agg(geom, k) OVER w).centroids)`, which the tests check row by row.
   An aggregate with only window callbacks (`window_init` and the batched `window` callback, as
   quantile uses) was tried first and does not work for `OVER (PARTITION BY ...)`: DuckDB's window
   self-join optimizer turns a partition-only window aggregate into a `GROUP BY` and a join without
   checking that the function can aggregate, and the plan fails with "missing a combine method".
4. Native C++ for the rest, in steps, each its own pull request:
   1. Interrupts (done): `emeans_params.interrupted`, asked once per step and per k-means++ centroid;
      the SQL functions pass the query's `ClientContext::IsInterrupted` (`emeans_query.h`), taken at
      bind. `emeans()`, `emeans_spherical()`, `emeans_trace()` and `emeans_cluster_id()` stop within a
      step of Ctrl-C or `con.interrupt()`, so `emeans_max_work` now defaults to 0 (no cap). A C API
      aggregate has no query, so `emeans_agg` kept a fixed limit until step 3.
   2. Remove the C API build (done): `Makefile.capi`, `duckdb_capi/`, `src/functions/emeans_capi.c`
      and the `duckdb_extension.h` shim are gone; the C glue includes `duckdb.h` directly, and
      CMakeLists.txt builds only inside DuckDB's build.
   3. `emeans_agg` as a C++ aggregate with a bind (done, `src/cpp/emeans_agg.cpp`): the callbacks pass
      DuckDB's vectors to the C state code as the C API's types, as DuckDB's own C API adapter does. The
      bind checks the points' type (a wrong one fails at bind, a fixed-size array is cast to a list) and
      takes `emeans_max_work`, `emeans_threads` and the query, so `emeans_agg` is limited, threaded and
      interruptible like `emeans()`. The parameter stays ANY: a GEOMETRY parameter would drop the CRS in
      the implicit cast, and the bind is what now rejects the types ANY lets through.
   4. DuckDB's task scheduler (done): `emeans_params.parallel` runs a batch's parts; the SQL functions
      make them tasks of a `TaskExecutor` that the calling thread works on too, so a fit inside a
      pipeline task never waits on a busy worker. The core keeps its pthreads fork-join for callers
      without a scheduler (the C tests). 200,000 × 64, k = 256: 0.22 s on one part, 0.07 s on eight,
      the same result.
   5. `FLOAT[d][]` centroids (done): `emeans()` and `emeans_spherical()` are registered in C++
      (`src/cpp/emeans_cluster.cpp`) with x as `LIST(ANY)`, so the bind sees the vectors' own type; a
      `FLOAT[]` parameter would have the binder cast the arrays to lists first and lose d. The bind casts x
      to what the C code reads and, for arrays, returns `FLOAT[d][]` centroids, cast from the `FLOAT[][]`
      the C code writes. A wrong x fails at bind.

   Still on the C API inside the extension: `emeans_assign`, `emeans_assign_spherical`,
   `emeans_assign_point`, `emeans_recipe`, `emeans_trace` and the settings. They work as they are; they
   would move to C++ only for a reason of their own.

## Streaming e-means: data larger than memory (done, #22)

`emeans()` takes the whole data set as one value, `list(embedding)`, and the fit keeps a float32 copy
pinned until it ends, because it reads rows at random. The data must therefore fit in memory twice:
10M × 768 is 30 GB as FLOAT plus 30 GB pinned. Stage 2 made that copy count against `memory_limit`; it
cannot make it spill.

e-means reads the data in a few passes (5 by default), each over a random permutation of the rows, and
each step needs only its batch. DuckDB can produce a shuffled pass out of core: its sort spills to
`temp_directory`. So the streaming functions let DuckDB order each pass and feed the core batch by batch,
holding one batch, the centroids and the workspace: O(B·d + k·d) memory instead of O(n·d).

They are separate functions, so `emeans()` and its results stay as they are
(`src/cpp/emeans_stream.cpp`, `test/sql/emeans_stream.test`, `test/sql/emeans_stream_memory.test`):

```sql
-- One row per cluster: cluster INTEGER, centroid FLOAT[d], n BIGINT (rows in the closing pass), and
-- run STRUCT(n, batch_size, alpha0, n_splits, obj DOUBLE[]), the same in every row.
SELECT * FROM emeans_stream('SELECT embedding FROM docs', 256, nepochs := 5, seed := 1234);
SELECT * FROM emeans_stream_spherical('SELECT embedding FROM docs', 256);

-- Labels are already a streaming operation: emeans_assign row by row.
SELECT id, (emeans_assign(embedding, c.centroids)).label
FROM docs, (SELECT list(centroid ORDER BY cluster) AS centroids FROM emeans_stream('SELECT embedding FROM docs', 256)) c;
```

The argument is a query that returns one column of vectors (`FLOAT[d]`, `FLOAT[]`, `DOUBLE[]`, any
numeric list or array); NULL vectors are left out. The bind prepares the query for its type and, for
lists, reads d from the first vector. A run, all on a connection of the function's own, in one read
transaction:

1. n and the number of distinct vectors, from one `GROUP BY v` (which spills; `count(DISTINCT v)` does
   not), and from n the recipe, as `emeans()` resolves it.
2. The start: k distinct vectors drawn without replacement in proportion to how many rows hold each, by
   Efraimidis–Spirakis keys ln(u) / copies with u from `hash(v, seed, -1)`, a top-N of k rows. Without
   repeated vectors this is a uniform draw of k rows, like the reference's random start; with them, a
   repeated row is drawn once, so no two centroids start equal. With fewer than k distinct vectors the
   start repeats them. "Distinct" is in the query's own type: two `DOUBLE[]` vectors that round to the same
   floats are two groups and can both be drawn (grouping on `v::FLOAT[d]` would change the keys of every
   non-FLOAT input). It is deterministic on any number of threads, which
   `USING SAMPLE reservoir(k ROWS) REPEATABLE (seed)` (the plan's first idea) is not.
3. Pass p: the rows ordered by `hash(v, j, seed, p)`, where j numbers the copies of a repeated vector (the
   `GROUP BY v` again, each group expanded to its copies), cast to `FLOAT[d]` (a vector of another length
   fails the cast) and streamed into the core. Without repeated vectors every row is copy 0 and the query
   is a plain sort with the same keys, so the result does not depend on which form ran. A single repeated
   vector puts every pass on the grouping form (2.4–3.9× slower than `emeans()` against 1.7–2.6×; see
   Speed). Expanding only the groups with more than one copy and passing the rest through as copy 0 would
   keep the keys and cut that cost; not measured, not done. A fractional pass
   stops reading once it has its rows. The pass query has no `LIMIT`: a `LIMIT` makes the sort a top-N,
   which keeps its rows in memory.
4. No extra closing pass: as in `emeans_fit`, the last pass is the closing one (its sums give the exact
   means and its counts the column `n`), so with emeans_fit's start and permutations the stream is
   emeans_fit bit for bit, which `test/c/test_core.c` checks (Euclidean and spherical, partial batches,
   chunks crossing batch boundaries).

The core's stepper (`emeans_stream_begin`, `_add`, `_end_pass`, `_finish` in `emeans.h`) runs the same
`run_batch` as `emeans_fit`: the batch's rows are copied into a B × d buffer in the workspace, and
`perm` holds 0 … B − 1, so the kernel indexes the buffer as it indexes the matrix. Rows can come in chunks
of any size; the stepper steps every B rows and on `_end_pass`. The workspace drops `perm` and the
k-means++ distances (2n × 8 bytes) for the buffer (B × d × 4).

What the prototype settled:

- **Running the passes.** A `Connection` on the caller's `DatabaseInstance` from inside the table
  function works, with no deadlock on the task scheduler. It is drained through DuckDB 2.0's
  `QueryResultStream`: while the query is not ready the calling thread runs its tasks one by one and
  checks the caller's interrupt between them; once it waits on workers or on its consumer, `Fetch`
  refills the result. (Waiting in `WaitForTask` in that state spins forever with `threads = 1`.) The
  connection does `USE` of the caller's default catalog and schema. It cannot see the caller's
  temporary tables or uncommitted rows; the tests show this.
- **The query as SQL text.** The query is spliced into subqueries (the source, the passes, the start), so
  it must parse on its own as a single `SELECT`, checked at bind: such a string has balanced parentheses,
  quotes and comments and cannot close the subquery around it or add a statement, and the newline the
  splices add ends a line comment at its end. The nested connection runs every query, the bind's
  included, in one `READ ONLY` transaction, so nothing it calls can write (a `nextval` in the query
  fails; before the bind was covered, it advanced a sequence even inside the caller's read-only
  transaction, found in the security review). The `USE` target quotes the caller's catalog and schema as
  identifiers. Every security setting DuckDB has (`enable_external_access`, `allowed_directories`,
  `lock_configuration`, ...) is global, so the nested connection is bound by them as the caller is.
- **Interrupts.** While this thread waits in `Fetch` for workers to sort a pass, it checks nothing, and a
  spilled sort can take minutes (found in review). A watcher thread for the length of the fit asks every
  50 ms whether the caller was interrupted or passed `max_execution_time` (`BlockingInterruptCheck`;
  `IsInterrupted` misses the deadline, found in review too, and in `emeans()` as well) and interrupts the
  nested connection. `con.interrupt()` from Python stops a long run (2M × 64, k = 256, 50 epochs) within
  0.1 s on one and eight threads, and on four with the table on disk under a 300 MB `memory_limit`, where
  every pass spills; the connection works afterwards (`make test_interrupt`, run in CI). WASM has no
  threads and keeps the checks between tasks.
- **The permutation key.** A hash of the vector needs no row identity, which a view or a query does not
  have. But keyed by `hash(v, seed, p)` alone, the copies of a repeated vector sort together: on data with
  few distinct vectors the start becomes k copies of one vector and batches hold a few vectors many
  times (found in review). Numbering the copies fixes that and keeps runs reproducible, since it only
  tells identical rows apart. `row_number() OVER (PARTITION BY v)` does the same but the window does not
  spill (the memory test needed over 80 MB); the `GROUP BY` and `unnest(range(copies))` form does.
  On 10,000 rows over 50 distinct points, k = 16, the objective is within 10% of `emeans()`'s, inside
  the spread of `emeans()` over seeds (tested). The same seed gives the same result on 1 and 4 threads
  (tested).
- **Speed.** On an M5 Pro, 18 threads, vectors without repeats: 200,000 × 64, k = 256: 0.41 s against
  0.16 s for `emeans()` (2.6×); 1M × 64, k = 256: 1.32 s against 0.77 s (1.7×); 1M × 128, k = 1024:
  3.9 s against 2.0 s (1.9×). With repeated vectors every pass also groups them, which made the same runs
  2.4–3.9× slower than `emeans()` when all passes grouped.
- **Memory.** The stream holds O(B·d + k·d), and B is not small: the batch law gives 524,288 rows for
  10M × 768, k = 1024, 5 epochs (a 1.6 GB buffer, 5% of the data), and 50 epochs over 2M × 64 give the
  same B (134 MB at d = 64), which crowded the sorts out of a 300 MB limit. `batch_size := ...` sets B
  and so bounds the buffer. `test/sql/emeans_stream_memory.test`: 1M × 32 (128 MB of FLOAT) in a
  database file, under `memory_limit = '60MB'` with one thread: `emeans()` fails with out-of-memory,
  `emeans_stream` completes. The floor is between 30 and 40 MB, so the test has 20 MB of margin. In an
  in-memory database the table itself competes for the limit: there the same run needed 60 MB, and how far
  a run gets near the floor varied from run to run, so the tests keep the table on disk. DuckDB's sort
  needs memory per thread: with four threads a plain sort of the same data fails at 50 and 80 MB, before
  the extension allocates anything large. So the floor under `memory_limit` is DuckDB's, and fewer threads
  lower it.
- **Results.** For the same seed the results differ from `emeans()` (another start, other permutations).
  On a 16-group mixture (20,000 × 8, k = 16) the objective measured after the fit is within 1% of
  `emeans()`'s (tested); the spherical variant finds the same centroids as `emeans_spherical()` on the
  axis test.

Not done here (`emeans_agg` has both, `src/core/seed.c`): k-means++ or k-means|| starts (one pass per centroid, or a few with k-means||, Bahmani et al.
2012), the batch-law and step overrides (`batch_size` is there), and comparing the stream with faiss-cpu
directly (it is compared with `emeans()`, which is).

Later, if wanted: an "IVF-Flat in SQL" example where `emeans_assign` gives the partition key (see
docs/QDRANT.md for how such an index compares).

## GPU (phase 7)

A second, separate build with a GPU backend; the community extension stays CPU-only. e-means makes many
sequential steps over small batches, so the per-step cost of a GPU (launch, synchronisation, transfers) decides
whether it pays: the reference needed custom Triton and CuTe kernels for it.

### What was measured (Apple M5 Pro, December 2026)

`bench/gpu/profile.c` times a whole `emeans_fit` (one thread, Accelerate) and the assignment kernel alone at the
same batch size and number of steps. The kernel is only part of a step; the rest is the exact distance of each row
in double, the per-cluster sums and the centroid update and refresh, all on the CPU:

| n × d, k | B | steps | fit | kernel | kernel's share | per step |
|---|---:|---:|---:|---:|---:|---:|
| 100,000 × 16, 256 | 512 | 392 | 0.07 s | 0.06 s | 86% | 0.18 ms |
| 1,000,000 × 128, 256 | 32,768 | 62 | 1.49 s | 0.72 s | 49% | 24.0 ms |
| 100,000 × 768, 256 | 4,096 | 50 | 0.51 s | 0.14 s | 27% | 10.3 ms |
| 100,000 × 1536, 1024 | 4,096 | 50 | 2.14 s | 1.07 s | 50% | 42.7 ms |

So a GPU kernel behind `emeans_kernel_nearest` alone gains at most about 2× (Amdahl): the backend has to run the
whole step. That is possible because the accumulation is a matrix product too: the per-cluster sums are
onehot(labels)ᵀ · X_batch, the counts its column sums.

`bench/gpu/mlx_step.py` (MLX 0.32, data resident on the GPU, each step synchronised) times one step at the same
shapes, (a) the kernel only, centroids up and labels back every step, and (b) the whole step on the GPU,
nothing coming back:

| B, d, k | CPU step (above) | GPU, kernel only | GPU, whole step |
|---|---:|---:|---:|
| 512, 16, 256 | 0.18 ms | 0.72 ms | 0.97 ms: 5× slower |
| 32,768, 128, 256 | 24.0 ms | 1.23 ms | 2.27 ms: ~10× faster |
| 4,096, 768, 256 | 10.3 ms | 0.84 ms | 0.56 ms: ~18× faster |
| 4,096, 1536, 1024 | 42.7 ms | 1.78 ms | 3.03 ms: ~14× faster |

With the batch gathered from all 1M × 128 rows through the pass's permutation (as the real step does) a whole
step takes 1.81 ms; uploading the 512 MB once takes 141 ms. End to end that fit would take about
0.14 + 62 × 0.002 ≈ 0.27 s on the GPU against 1.49 s on one CPU thread (1.23 s on 18): about 5×, more at
larger d and k. Below roughly 1e7 units of work per step (B × k × d) a step's fixed cost of ~0.7–1 ms makes the
GPU slower than the CPU, as at d = 16.

### Design

- **A step backend, not a kernel backend.** `emeans_params` gets an optional backend with: upload the rows once
  (`emeans()`; `emeans_stream` uploads each batch), run a step (gather the batch by the permutation, assign,
  sums and counts, EMA update, the batch objective), hand the masses and centroids to the CPU for revival every
  5 steps and take them back, and the closing sums. The loop, the recipe, the permutations, revival and the
  closing means stay in `src/core` (C11, no GPU dependency); the CPU path is unchanged.
- **Choose per call, by work.** Use the GPU only above a threshold of B × k × d per step (about 1e7 here, to
  measure per device), as the CPU already does for threads; below it, the CPU path.
- **Results are not the CPU's bits.** The GPU sums in float32 and computes the objective in float32, so the
  tests compare objectives and assignments within tolerance (as against FAISS), not bit equality; a fit is
  still deterministic on one device.
- **Apple silicon first**, through Metal (decided December 2026): Metal Performance Shaders for the two matrix
  products and small compute kernels (gather, argmin, update) whose source is compiled at run time from a string
  in the binary, so the extension stays one self-contained file with no dependency and needs no offline Metal
  compiler. The backend is Objective-C++ (`.mm`) calling the system frameworks directly; that also avoids the
  metal-cpp headers. MLX, the prototype's API, was the alternative: less code, but a large dependency and a
  `.metallib` to find at run time.
- **Stages**, each its own pull request: (1) a native Metal prototype of the whole step in `bench/gpu/`, checked
  against the CPU step and timed; (2) the step-backend interface in `src/core`, tested with a CPU backend that
  must reproduce `emeans_fit` bit for bit; (3) the Metal backend behind it in a separate build (`EMEANS_GPU`) and a
  setting to choose it; (4) packaging and CI.
- **CUDA** later, on Linux x86-64: cuBLAS for the products and the same two kernels. No NVIDIA GPU here, so
  design only until there is one to test on.
- **Distribution:** a separate artifact (for example `emeans-gpu-<duckdb>-osx_arm64`, a GitHub release asset),
  loaded instead of the community extension; same SQL functions, same results within tolerance. The community
  build is unchanged.

### Stage 1: the native step (`bench/gpu/metal_step.mm`, `make -C bench/gpu metal`)

The whole step in one command buffer over shared (unified) memory:

- a gather kernel through the permutation;
- MPS for the scores (Xb Cᵀ);
- an argmin kernel, one simdgroup per row: lower index on a tie, and the row's exact float distance;
- a stable counting sort of the rows by label, in three kernels and without atomics: rank within 256-row chunks,
  a prefix sum of the counts, then a scatter;
- a segmented-sum kernel: each cluster's rows summed in row order, then the EMA update.

The same inputs give the same bits on every run, which the bench checks. The sums are B × d work. The first
version used a one-hot product for them, B × k × d.

Against the same step on the CPU in double, from the same start, three steps per shape:

| B, d, k | labels agree | centroids (rel.) | step, native | step, MLX | step, native, queued |
|---|---:|---:|---:|---:|---:|
| 512, 16, 256 | 100% | 2e-7 | 0.26–0.47 ms | 0.67–0.81 ms | 0.04–0.06 ms |
| 32,768, 128, 256 (gathered from 1M rows) | 100% | 1e-6 | 1.8–2.9 ms | 2.1–2.4 ms | 1.1–2.3 ms |
| 4,096, 768, 256 | 99.97% | 0.54 in one cluster | 1.1–1.6 ms | 1.2 ms | 0.55–1.2 ms |
| 4,096, 1536, 1024 | 100% | 7e-7 | 2.9–3.6 ms (7–8 in some runs) | 4.6 ms | 2.9–3.2 ms |

- "Step" waits for each step, as `mlx_step.py`'s `mx.eval` does: the median of 100.
- "Queued" commits a run of steps and waits once, as a fit would run a pass; the best of three runs of 100,
  per step.
- The ranges are separate runs on an M5 Pro, with MLX run between them.
- The large shapes are bimodal from run to run, in both the native step and the MPS product alone. This looks
  like the GPU's clock state. It is not the code: a stored Cᵀ, to avoid `transposeRight`, changed nothing.
- The per-stage profile puts each stage in its own small command buffer, so it reads low clocks. It only ranks
  the stages: at large d the MPS product leads, then argmin and the segmented sum.

The labels are correct. At d = 768, 4 rows of 12,288 disagree with the CPU. They are float32 near-ties: the
GPU's centroid is within 9e-8 relative of the nearest, at the first step. After that, that one cluster's
centroid differs. The CPU kernel has the same property against exact arithmetic.

**Stage 1 conclusion:** the native step matches MLX or beats it, with no dependency beyond the system
frameworks. At d = 16 the queued step is 0.05 ms, so the fixed cost measured earlier was the per-step wait, not
the GPU. A fit has to queue a pass's steps and read the objective once per pass. A faster product is left for
later: Metal 4's tensor operations in MetalPerformancePrimitives, or a simdgroup-matrix kernel of our own.

### Stage 2: the step-backend interface (`emeans_backend` in `src/include/emeans.h`)

The core keeps the loop:

- the recipe and step schedule;
- the passes and their permutations;
- revival, frames and interrupts;
- the closing means.

A backend does each batch through `step`: it assigns the rows, adds their distances to the objective, and
moves the centroids and masses. `emeans_params.backend` picks one; NULL means `emeans_cpu_backend()`, the
existing code.

The rule a GPU backend needs: a step may be queued, and the core touches the shared state only after a
`sync`. The shared state is the centroids, masses, closing-pass labels and sums, and each step's objective,
which is added to the pass total in step order. The core syncs at four points:

- before a revival reads the masses (every 5 steps, when revival is on);
- before a frame;
- at the end of a stream's pass;
- before the closing means.

After a revival it calls `changed(j)` for each centroid it moved. A stream's rows live in a buffer that the next
batch overwrites, so `x_stable = 0` tells the backend to read them during `step`. A backend's error stops the fit
with its code and message.

Tests (`make test_core`):

- **A deferred backend:** it queues every step and replays the queue through the built-in backend at `sync`,
  as a GPU queue would. It reproduces `emeans_fit` bit for bit: centroids, labels, objectives, splits and every
  frame, for Euclidean, spherical, 4 threads, and revival.
- **Streams:** a stream through that backend matches too.
- **Missing syncs:** dropping the sync before revival, or the one before a frame, fails those tests.
- **Failures:** a failing `begin` or `step` returns its error, and `end` runs exactly once after a successful
  `begin`.
- **No change to results:** `emeans_fit` gives the same bits as before the refactor (a digest over four shapes,
  spherical and 4 threads included).

### Stage 3: the Metal backend (`src/gpu/emeans_metal.mm`, `EMEANS_GPU=ON make release`)

`emeans_gpu_backend()` (`src/include/emeans_gpu.h`) is an `emeans_backend` built from stage 1's kernels. It adds
the spherical case (the directions are computed on the GPU, and the distance is 2 − 2 x·u), the closing pass's
sums, counts and labels, and each step's objective reduced on the GPU in a fixed order.

- **Queueing.** The rows are copied to the GPU once, at `begin`. A stream instead copies each batch into its
  step's slot. Each step's row indices go to a ring of 8 slots, so a step waits only for the step 8 before it.
  `sync` waits for all of them, adds the objectives in step order, and hands back the centroids and masses (and
  the closing sums, counts and labels).
- **Builds.** CMake builds the backend with `-DEMEANS_GPU=ON` on macOS (Objective-C++, ARC, Foundation, Metal,
  MPS); other builds link `src/gpu/emeans_gpu_none.c`. The community build is unchanged.
- **The setting.** `emeans_gpu` takes `'off'` (default), `'on'` (an error without a GPU) or `'auto'`. `'auto'`
  uses the GPU for steps of at least 1e7 rows × k × d (`params.backend_min_work`). The setting applies to
  `emeans()`, `emeans_spherical()` and `emeans_stream`. `emeans_trace` and the POINT functions stay on the CPU:
  a frame syncs, and 2-D steps are far below the threshold.

A stage-2 bug the GPU found: the final frame synced after the closing means, and a GPU sync copies its own EMA
centroids over them. The final frame no longer syncs. The deferred test backend now keeps its own centroids and
masses and writes them back at each sync, as a GPU does, so it catches this kind of bug (checked by putting the
old sync back).

Tests (`make test_gpu`, CI on macOS, and in the CRAP gate's coverage):

- **Separable blobs:** the GPU matches the CPU in every label. Centroids agree within 2e-7, and objectives
  within 1e-4: at full batches, partial batches and in spherical mode (where the objective is within 1e-3,
  because 2 − 2 x·u cancels in float32).
- **Revival:** with two dead clusters, the GPU revives the same number as the CPU.
- **Uniform noise, 20,000 × 64, k = 100:** the objective is within 1%, and two GPU runs give the same bits.
- **Fractional passes:** a half pass leaves the skipped rows at label −1.
- **Streams:** a stream on the GPU matches the CPU within 2e-7.
- **Threshold and limits:** a step below `backend_min_work` runs on the CPU, bit for bit, and shapes beyond
  32-bit indices are refused.

The CRAP gate now scores the `.mm` file (lizard reads a `.cpp` copy). On a runner without a Metal device the test
skips, and the gate leaves the file out.

| 1,000,000 × 128, k = 256, 2 epochs (M5 Pro) | CPU, 18 threads | GPU |
|---|---:|---:|
| `emeans_fit` | 0.69 s | 0.30 s (`begin` 0.10 s: upload and shader compile) |
| `emeans()` in SQL, with the list read | 0.75 s | 0.48–0.61 s |
| `emeans_stream`, same data | 1.09 s | 1.08 s (the query and its sort dominate) |

Next (stage 4):

- packaging and CI for the GPU build;
- uploading the rows without a copy (`newBufferWithBytesNoCopy` on page-aligned memory);
- caching the compiled shaders per device;
- measuring the `'auto'` threshold per device;
- a faster product at large d.

### Stage 4: packaging and CI (`.github/workflows/gpu.yml`)

- **CI runs Metal.** GitHub's macOS arm64 runners have an "Apple Paravirtual device", and Metal and MPS work on it.
  The GPU tests run in CI, with the same results as on an M5 Pro (#35). This settles the first open question.
- **The workflow.** `gpu.yml` runs on every pull request and every push to main. It builds `EMEANS_GPU=ON` for
  DuckDB v2.0.1 on macOS arm64, then runs:
  - `make test_gpu`;
  - `make test_gpu_sql`: every SQL test, plus `test/sql/emeans_gpu_on.test`, which carries
    `require-env EMEANS_TEST_GPU`, so other builds skip it;
  - `make gpu_smoke`: the binary loaded into the released DuckDB 2.0.1 (the pip package), with `SET emeans_gpu =
    'on'`.

  It packages `emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz` with a SHA-256 checksum as an artifact. On a
  published release, a second job with `contents: write` attaches both files to the release.
- **Installing.** The release binary is not signed by DuckDB. Users start DuckDB with `-unsigned`, then
  `FORCE INSTALL './emeans.duckdb_extension'` and `LOAD emeans`; this was checked with DuckDB 2.0.1 from pip.
  `website/docs/gpu.md` has the steps. The community extension is unchanged.

Still to do (not packaging):

- Upload the rows without a copy (`newBufferWithBytesNoCopy` on page-aligned memory).
- Cache the compiled shaders per device: compiling and uploading the rows took 0.10 s of a 0.30 s fit.
- Measure the `'auto'` threshold on more than one device.
- A faster product at large d.
- A v2.0.0 GPU binary, if anyone needs one.
- A custom extension repository (`INSTALL emeans FROM '<url>'`) instead of a downloaded file.

### Open

1. The work threshold per device.
2. Whether `emeans_stream` (batches uploaded every step) can gain at all: as measured, its query and sort
   dominate.

## Later: e-means across machines with DuckDB Scales

[DuckDB Scales](https://duckdb.org/2026/12/01/duckdb-scales) (announced 1 December 2026; technical post at
ducklabs.com/news/2026/12/01/duckdb-scales) is an extension that runs one query on many machines. Today it exists
only inside Amazon Athena, as a preview; the open-source release is planned for H1 2027. Nothing below can be
tried before then.

What the announcement says:

- Data lives on object storage, in DuckLake or Iceberg. A coordinator splits the optimized logical plan into
  stages; each worker gets a self-contained SQL statement over specific input files and runs it with ordinary,
  multi-threaded DuckDB.
- Workers never talk to each other: they hand results between stages by writing files to object storage. An
  aggregation is pre-aggregated per worker, written out bucketed by a hash of the group key, and finalized one
  bucket per worker in the next stage. Failed tasks are rerun (tasks are idempotent).
- Every query also runs on one local DuckDB next to the coordinator, and the first to finish wins; a cluster query
  costs a few hundred milliseconds of fixed overhead. TPC-H at scale factor 100,000 (100 TB): a median of 57.1 s
  on 256 workers.
- It says nothing about how an extension's functions run on the workers: that is the first thing to settle.

What would and would not scale, as the functions are today (inference, to check):

- `emeans_assign`, `emeans_assign_spherical`, `emeans_assign_point`: one row at a time, so labelling a huge table
  against given centroids should spread over the workers as any scalar function does. This is the IVF use: fit
  centroids on a sample, label everything.
- `emeans(list(...))`: one fit needs all its rows on one node; nothing to gain.
- `emeans_agg ... GROUP BY`: groups spread over workers, but the aggregate's partial state is the group's points,
  so pre-aggregation saves nothing and every point is shuffled. Fine for many small groups, not for one large one.
- `emeans_stream`: runs the user's query on a connection of its own, once per pass. On a Scales worker, which
  plans a statement over given files, that connection may see nothing or not be allowed; and its passes are
  sorts of the whole table, which Scales would shuffle each time.

A distributed e-means would use the structure the step already has. For a batch, the update needs only, per
cluster j, the count n_j and the sum s_j of the batch's rows assigned to the current centroids (the EMA update,
docs/ALGORITHM.md). That is a mergeable partial state: each worker reads its files (or its share of a batch),
assigns them to the broadcast centroids and writes (j, n_j, s_j, objective); the coordinator sums the parts and
applies the update, revival and the cosine schedule. With a few hundred milliseconds per stage, a step must cover
a lot of data: the batch law's B grows as n^0.88, so at these sizes a pass is a few large steps (or, at α = 1,
one Lloyd iteration per stage). The closing pass is the same sums and counts over everything.

To settle first, once Scales is available:

1. Whether an extension's scalar and aggregate functions run on the workers, and how they are loaded there.
2. Whether a custom aggregate can expose a partial state that Scales serializes between stages (the per-cluster
   sums and counts above), or whether the steps have to be driven from outside as SQL, one stage per step.
3. Whether `emeans_stream`'s nested connection is possible on a worker at all, or whether a distributed fit
   needs its own entry point.
4. The cost: the number of steps × the per-stage overhead, against one node streaming the same data
   (`emeans_stream`), at sizes where both work.

## Risks

- Speed against FAISS: settled on macOS (docs/BENCHMARK.md). On Linux the portable kernel has not been
  measured against FAISS with OpenBLAS or MKL.
- Memory: the `list(embedding)` path holds the data once in DuckDB and once as float32 in the
  function; 10M × 128 is 10 GB + 5 GB. Since stage 2 the float32 copy is counted against
  `memory_limit`, but it is pinned for the whole fit, so it cannot spill. The window operator also
  keeps a partition's rows pinned, so `emeans_agg(...) OVER (PARTITION BY ...)` does not spill as the
  `GROUP BY` form does. `emeans_stream` (above) is the way past this for data larger than memory.
- Reference drift: blog, abstract and code disagree on the speed-up figures and on the scaling-law
  coefficients. Pin the FAISS commit the tests compare against.
