# CLAUDE.md

Guidance for coding agents working in this repository.

## What this is

`emeans`: a DuckDB loadable extension for e-means clustering (Bessa et al., arXiv 2611.09501): mini-batch
k-means with EMA centroid updates, batch size and step from fitted scaling laws, dead-cluster revival
and a closing mean pass. For DuckDB 2.0.1 (CI also builds 2.0.0), as a C++ extension built with DuckDB (the `duckdb`
submodule). The numerics and most SQL functions are C11, registered through DuckDB's C API from the C++
entry point; what needs the C++ API is in `src/cpp` (docs/PLAN.md, "Moving to the C++ API").

## Hard rules

- `src/core/` and `src/functions/` are C11. C++ goes in `src/cpp/` and follows the stages in
  docs/PLAN.md; do not add C++ elsewhere until a stage says so. The one exception is the Metal backend,
  Objective-C++ in `src/gpu/` (phase 7), behind the C interface `emeans_gpu.h`.
- `src/functions/` calls DuckDB's C API through `duckdb.h` inside the host (there is no separate C API
  build any more). Tests run on DuckDB 2.0.1 (the submodule); the distribution pipeline also builds and tests
  2.0.0.
- `src/core/` has no DuckDB dependency.
- The reference is `faiss/contrib/e_means/base.py` and `e_means.py` (MIT), not the paper: the shipped
  scaling-law coefficients differ from the paper's Table 2. Do not copy the Python; reimplement.
- Random permutations cannot match numpy bit for bit, so tests compare objectives and assignments
  against the reference, and exact values only where the arithmetic is deterministic (recipe, Lloyd
  special case with B = n and alpha0 = 1).

## Commands

```sh
GEN=ninja make release              # DuckDB + build/release/extension/emeans/emeans.duckdb_extension
make test_release                   # SQL tests in DuckDB's unittest
make test_core                      # C core tests under ASan/UBSan
make test_threads                   # core on 8 threads under ThreadSanitizer
make test_interrupt                 # emeans_stream stops on con.interrupt() (Python via uv); CI too
make crap                           # CRAP < 10 for every C and C++ function; CI fails otherwise
make compare_faiss                  # against faiss-cpu NumpyEmeans (uv, pinned Python 3.12 env); CI too
make bench                          # timings for docs/BENCHMARK.md; manual
make test_gpu                       # the Metal backend against the CPU (macOS; skips without a GPU); CI too
make test_gpu_sql                   # the SQL tests with the GPU-only ones (require-env EMEANS_TEST_GPU); GPU build
make gpu_smoke                      # the GPU build's binary in the released DuckDB 2.0.1 (pip, via uv)
EMEANS_GPU=ON GEN=ninja make release  # the build with the Metal backend (SET emeans_gpu); a plain build turns it off
```

Use `rtk` as a command prefix in this environment (see the user's global instructions).

## Where things are

- `src/core/recipe.c`: scaling laws, pass schedule, cosine step schedule. `rng.c`: PCG32 and the partial
  shuffle. `assign.c`: the blocked kernel (`emeans_kernel_*`, used everywhere) and the exact loop it is tested
  against. `emeans.c`: the loop, revival and closing (`emeans_fit`, Euclidean and spherical), one
  allocation per call; the kernel's transposed centroids are refreshed whenever a centroid moves.
  `parallel.c`: the fork-join used to split a large batch when the caller gives no `params.parallel`;
  the SQL functions give DuckDB's scheduler (`emeans_query_attach`, `src/cpp/emeans_query.cpp`), except
  `emeans_cluster_id`, whose fit and labels split on threads of its own (`emeans_agg_context.own_threads`): DuckDB's
  workers with rows of the partition wait for its fit. A fit takes `emeans_threads` divided by the fits running in
  its window hash group when it starts (at least 1): fewer threads at once, not a bound. On macOS the kernel uses Accelerate's
  `cblas_sgemm` (`EMEANS_USE_ACCELERATE`, set by CMake and the Makefile); `use_blas = 0` forces the
  portable loop, so the tests cover both.
- `src/core/seed.c` (`seed.h`): k-means|| seeding, one code for `emeans_fit` and `emeans_fit_external`, and
  `emeans_choose_seeding`, which picks it or k-means++ for `emeans_agg` from n, d, k and the settings (`emeans_agg_seeding`,
  `emeans_agg_seeding_threshold`): the choice must not depend on memory or threads, or the result would.
- `src/core/spatial.c`: for points (d <= 3), the kd order, the exact kd-tree nearest centroid that labels
  `emeans_agg`/`emeans_cluster_id` rows (in parts, as the labels' threads split them), and `emeans_seed_blocks`,
  k-means++ over blocks of rows with bounding boxes, used for d <= 3 at k >= 128 (`SEED_BLOCKS_MIN_K`; below it the
  full pass is faster). A bound only rules something out after lowering it by `EMEANS_BOUND_MARGIN`, so rounding
  never changes a label or a min_dist (test_kdtree_nearest, test_seed_blocks). The blocks only choose which rows to
  recompute: min_dist stays by row, and the draw goes through sums over chunks of `EMEANS_DRAW_ROWS` consecutive rows
  (`external.h`), of which the blocks recompute only those they touched. Every k-means++ fit (all rows, blocks,
  `emeans_fit_external`) sums and draws through the same chunks, so the seeds agree to the bit
  (test_external_matches_fit). Ordering the rows asks the query's
  interrupt callback on ranges of 65,536 rows or more.
- `src/core/external.c` (`external.h`): `emeans_fit_external`, the fit with its rows in an `emeans_store`'s blocks, for
  `emeans_agg` when `emeans_reserve` (DuckDB's `TemporaryMemoryManager`) does not grant a fit in memory. It must give
  `emeans_fit`'s result to the bit, or the answer would depend on free memory: a change to the seeding, the
  permutations or the sort in `emeans.c` or `geo.c` needs the same here. `SET debug_force_external = true` forces
  it in SQL.
- `src/core/geo.c`: WKB points, geographic CRSs, longitude/latitude to unit vectors, great-circle
  distance, the row sort. `src/functions/emeans_agg.c` (aggregate) and `emeans_geo.c`
  (`emeans_assign_point`) take the point as ANY: a GEOMETRY parameter would cast `GEOMETRY('OGC:CRS84')`
  to plain GEOMETRY and lose the CRS. Core DuckDB knows `OGC:CRS84` without the spatial extension, so the
  tests use it.
- `src/functions/*.c`: one file per SQL function (`emeans_cluster.c` is `emeans()`); `vec_io.c` reads
  lists of vectors into float matrices and writes nested lists. Labels are 1-based in SQL, 0-based in the core.
- `src/cpp/`: the C++ side. `emeans_extension.cpp` is the entry point; `emeans_cluster.cpp` registers
  `emeans()`/`emeans_spherical()` (bind: x as `LIST(ANY)`, `FLOAT[d][]` centroids for arrays) and
  `emeans_agg.cpp` the aggregate, both over the C code in `src/functions`; `emeans_mem.cpp` backs
  `emeans_mem.h` with the buffer manager (every row-sized buffer in `src/functions` comes from there);
  the blocks of `emeans_agg`'s states belong to the query (`emeans_block_own`), as DuckDB does not destroy a
  window's frame states after an error;
  `emeans_window.cpp` is `emeans_cluster_id`, a DuckDB `WindowFunction` that fits each partition with
  `emeans_agg`'s C code through `emeans_agg.h`. It must stay a `WindowFunction`: a window-only
  aggregate is rewritten into a GROUP BY by the window self-join optimizer and fails.
  `emeans_stream.cpp` is the table functions `emeans_stream`/`emeans_stream_spherical`: they run the user's query
  once per pass on a `Connection` of their own (one read transaction, the caller's default schema), ordered by
  `hash(v, seed, pass)`, and feed the core's stepper (`emeans_stream_begin` etc. in `emeans.h`, which runs
  `emeans_fit`'s step on a B x d row buffer). A pass query must not have a LIMIT: a top-N does not spill.
- `emeans_backend` (`emeans.h`): every batch step of a fit or stream goes through one; `params.backend` NULL means
  `emeans_cpu_backend()`, the code in `emeans.c`. A GPU backend may queue steps, so the core reads centroids,
  masses, labels and objectives only after the backend's `sync`; `test_backend_*` in `test/c/test_core.c` checks
  that with a backend that defers every step.
- `src/gpu/emeans_metal.mm`: the Metal backend (`emeans_gpu.h`), in builds with `EMEANS_GPU=ON` on macOS; other
  builds link `emeans_gpu_none.c`. The SQL setting `emeans_gpu` ('off', 'on', 'auto') picks it for `emeans()`,
  `emeans_spherical()` and `emeans_stream`. Its kernels are a string compiled at run time; `bench/gpu/` has the
  prototype and timings. Results agree with the CPU within float32 tolerance, not bit for bit (`test/gpu/test_gpu.c`).
  `.github/workflows/gpu.yml` builds and tests it on macOS arm64 for DuckDB v2.0.1 and attaches
  `emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz` to a published release; `website/docs/gpu.md` is the install page.
- `docs/PLAN.md`: the phased plan; `docs/ALGORITHM.md`: the formulas.
- `website/`: the documentation site (Docusaurus, as the mssql extension's), published by `pages.yml` at the
  root of https://hugr-lab.github.io/duck-emeans/ with the demos under `/demo/`. `cd website && npm ci &&
  npx docusaurus build` checks it (broken links and anchors fail); core-tests.yml runs that on every PR.
  `description.yml` is the community-extensions entry.
- `notebooks/emeans_explained.py`: a marimo notebook that annotates the formulas and checks the batch and step
  laws, computed in Python, against `emeans_recipe` (an assertion). `make notebook` runs it against the build and
  exports `build/notebook/index.html`; CI runs that, and `pages.yml` publishes it at `/notebook/`. The docs page
  `website/docs/explained.md` (KaTeX via remark-math/rehype-katex) carries the same formulas.
- `web/playground/`: the playground, Scala.js + Laminar built with Mill (`make -C web/playground test`,
  `make -C web/playground dist`); it reaches DuckDB through `web/playground-bridge.js`.
- `web/`: the browser demo. `demo-core.js` is pure and tested (`npm test`); `demo.js` is the page;
  `duckdb.js` pins DuckDB-WASM `1.33.1-dev114.0`, the build of DuckDB v2.0.0 (extensions only load in the
  release they were built for). `.github/workflows/pages.yml` deploys it with the `wasm_eh` build.

## Documentation for users

Which text to update and when (docs site, changelog, the page on hugr-lab.com/extensions) is in the skill
`extension-docs`. Use it before a pull request that changes what users see and before a release.

## Gotchas

- Include `duckdb.h`, never `duckdb_extension.h`: the latter turns every `duckdb_*` call into a lookup
  in a C API extension's function table, which this extension's C++ entry point never fills.
- Without `OVERRIDE_GIT_DESCRIBE=v2.0.1` a DuckDB 2.0 build is stamped with the commit hash, and the
  binary refuses to load into the released DuckDB.
- DuckDB 2.0 rejects `x -> ...` lambdas by default. Use `lambda x: ...` in tests and docs.
- `generate_series` has no DOUBLE overload; build grids from `range()`.
- The sqllogictest runner stops at the first failing file.
- Every C and C++ function stays at CRAP < 10 (`make crap`): small, single-purpose functions; core allocation
  through `emeans_malloc`/`emeans_calloc`/`emeans_realloc` so fault injection reaches the out-of-memory
  paths.
- No mutable global or static state in src/: calls run concurrently on DuckDB's threads.
- Long fits must stay interruptible: `emeans_fit` asks `params.interrupted` once per step and per
  seeded centroid. The SQL functions pass `emeans_query_interrupted` with the query captured at bind
  (`emeans_query.h`); a new loop over the rows needs a check too. `emeans_max_work` (default 0, none)
  caps the work up front.
- Expected values in tests must be derived from the model, not copied from output. Carry the arithmetic
  in a comment.
