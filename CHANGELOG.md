# Changelog

## Unreleased

- Fixed a crash in `emeans_agg` over a moving window frame on several threads (0.1.1 has it too): combining
  states pinned the source state in place, though DuckDB's window segment tree shares it between threads.
- Points (d <= 3) are faster at large k, with the same labels. `emeans_cluster_id` labels every row through
  a kd-tree over the centroids instead of a scan of all k, exact (the lowest index among equally near
  centroids, as before); geographic points are compared by chord length between unit vectors, which orders
  centroids as the great-circle distance does, so no `atan2` per pair. `emeans_assign_point` chooses by the
  same distances, so the two still agree. On 648,740 Swedish places (Overture), labelling alone: 9× faster
  in SWEREF99 TM at k = 1024, 145× on the sphere.
- k-means++ on points (`emeans_agg`, `emeans_cluster_id`) at k >= 128 revisits only the blocks of rows a new
  centroid can change: the rows are put in kd order in blocks of 64 with bounding boxes, and each row's distance to
  its nearest seed is exactly what the full pass gave. Below k = 128 the full pass is kept.
- k-means++ draws walk the rows in chunks of 64: the total weight is the chunks' sums added in order, so a fit
  recomputes only the sums of chunks whose rows changed, and no step runs over all rows on one thread. The start
  centroids stay the same for the same seed, except where a draw falls so close to the boundary between two rows that
  the rounding of the sums decides it. They do not depend on the thread count, nor on whether `emeans_agg` works from
  disk or in memory. `emeans_agg` over 1M planar points, one pass: at k = 4096 8.4 s with the
  full pass in row order (as on main before this change), 1.35 s now (4.1 s for the full pass alone); at k = 1024
  2.7 s and 1.17 s.
- Fixed memory that stayed allocated until the database closed when `emeans_agg` failed over a moving window frame
  (0.1.1 has it too): DuckDB does not destroy the frame states after an error, so the points' memory now belongs
  to the query and goes back when it ends.
- `emeans_agg(points, k [, nepochs [, seed]])`, an aggregate (and window function) over POINT geometries or
  vectors, and `emeans_assign_point(point, centroids)`: k-means on maps in the manner of PostGIS's
  `ST_ClusterKMeans`. Geographic CRSs are clustered on the sphere (antimeridian and poles included) with
  distances in metres; planar ones keep full precision in projected coordinates; results do not depend
  on row order or thread count.
- `emeans_agg` starts from k-means++ seeds (`seeding` in the core): on 2-D maps a random start
  left clusters up to 25% worse than PostGIS's `ST_ClusterKMeans`; with k-means++ they are within 3%.
  `emeans()` keeps the reference's random start.
- `emeans_trace()`: a run of e-means or Lloyd recorded as frames of centroids with train and held-out test
  MSE. The core gains `constant_step` (with full batches and alpha0 = 1, Lloyd) and a frame callback.
- The playground (`web/playground/`, Scala.js + Laminar): Lloyd and e-means side by side with Voronoi
  cells and the loss over epochs, run in DuckDB-WASM and replayed.
- Browser demo (`web/`, GitHub Pages): DuckDB-WASM with the `wasm_eh` build of the extension, clustering
  points in the plane and timing embedding-sized vectors (d up to 1536).
- Threads: a large batch's assignment is split across up to `emeans_threads` threads (default: DuckDB's
  `threads` setting), with identical results on any number. POSIX threads, Win32 threads, and one thread
  in WASM.
- `emeans_agg` and `emeans_cluster_id` choose the initial centroids of large sets of vectors (at least 128 dimensions,
  64 clusters and 2^28 values, 1 GB as float32) by k-means||, in about six passes over the rows instead of up to one
  per cluster. **Their results for such sets change**, for the same seed too; points and smaller sets keep theirs.
  `emeans_max_work` counts five passes for it, one for k-means++. The settings `emeans_agg_seeding` (`'auto'`, `'kmeans++'`,
  `'kmeans||'`) and `emeans_agg_seeding_threshold` (bytes, 1 GB) change the choice.
- `emeans_agg` works from disk when a fit does not get the memory it needs, as DuckDB's sorts and joins do (`memory_limit`,
  `operator_memory_limit`, `temp_directory`), with the same result: a million 128-d vectors, 512 MB, under a 200 MB
  limit. Before, it failed with an out-of-memory error.
- `emeans_agg` and `emeans_cluster_id` keep vectors as float32 rather than double, as the fit uses them: a
  million 128-d vectors peak at 2.26 GB instead of 3.26 GB, with the same results.
- Threads: a batch's per-cluster sums and centroid updates are split by ranges of clusters too, with the same
  results to the bit. A million 128-d vectors into 256 clusters on 18 threads: `emeans()` about 1.3x
  faster on a loaded machine (docs/BENCHMARK.md).
- macOS: the kernel's dot products go to Accelerate's `cblas_sgemm`. A million 128-d vectors into 256
  clusters: 1.23 s on 18 threads, 2.44 s on one (was 6.30 s); FAISS takes 2.52 s.
- A blocked distance kernel (8 rows × 256 centroids, centroids transposed, vectorised by the compiler),
  with the chosen centroid's distance recomputed exactly: `emeans()` is 2.3× to 5.4× faster (6.3 s for a
  million 128-d vectors into 256 clusters, was 33.8 s).
- `emeans_spherical()` and `emeans_assign_spherical()`: the cosine variant of the reference, for unit
  vectors; within 0.3% of `NumpyEmeans(spherical=True)`.
- `emeans_assign` prepares the centroids once per distinct list in a chunk, so constant centroids (a
  literal, parameter, scalar subquery or one-row cross join) cost once per 2048 rows: 0.4 s for 100,000
  rows against 256 × 128 centroids, was 4.7 s.
- Validation against faiss-cpu 1.16.0 (`make compare_faiss`, also in CI): the recipe matches for 220
  shapes, the final objective is within 1% of `NumpyEmeans` (−0.43% at d = 16, +0.36% at d = 128), and
  `emeans_assign` agrees with `faiss.knn`. Benchmark (`make bench`) in docs/BENCHMARK.md.
- SQL: `emeans(vectors, k [, nepochs [, seed]])` returns centroids, 1-based labels, the objective per pass,
  the batch size, alpha0 and the number of splits; `emeans_assign(vector, centroids)` returns the nearest
  centroid and the squared distance. Vectors as FLOAT, DOUBLE or integer lists or fixed-size arrays.
  The setting `emeans_max_work` (default 1e11) bounds the work of one call.
- The e-means loop in the C core (`emeans_fit`): EMA centroid updates on mini-batches with the cosine
  step schedule, dead-cluster revival every 5 steps, and the closing pass. PCG32 random numbers, exact
  nearest-centroid assignment, a work limit, one allocation per call. Not yet callable from SQL.
- Repository scaffold: C11 extension on the stable C API, CMake and Makefile, CI (distribution
  pipeline on DuckDB v2.0.0, core tests under ASan/UBSan and TSan, CRAP gate).
- `emeans_recipe(n, k, d, nepochs [, batch_law])`: batch size, initial step, law, number of passes and
  total steps from the scaling laws in `faiss/contrib/e_means/base.py`.
