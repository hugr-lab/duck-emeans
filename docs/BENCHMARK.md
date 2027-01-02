# Validation and benchmark

Measured on 12 November 2026 on an Apple M5 Pro (18 cores, macOS 27.3) against faiss-cpu 1.16.0, whose
`faiss.contrib.e_means.NumpyEmeans` is the reference implementation, with DuckDB 2.0.0. Reproduce with
`make compare_faiss` and `make bench`; both run in a pinned Python 3.12 environment through uv, and
`make compare_faiss` also runs in CI on Ubuntu.

The data are Gaussian mixtures: 2k centres drawn from N(0, 3²) in d dimensions, and every point a centre
plus N(0, 1) noise; for the spherical variant every point is then normalised. The objective is the mean
squared distance of each point to its nearest final centroid (spherical: the mean of 2 − 2 x·c over the
best centroid), computed the same way, with `faiss.knn`, for every method.

## Validation (`make compare_faiss`)

Recipes. For 220 shapes (n from 100 to 50 million, k from 1 to 1024, d from 2 to 768, nepochs from 0.5
to 25), `emeans_recipe` gives the same batch size and number of steps as the reference, and the same
alpha0 to within 1e-12 relative.

Quality, n = 100,000, k = 256, nepochs = 2, mean over seeds 1 to 3:

| variant | d | emeans() | NumpyEmeans | difference | Lloyd, 25 iterations |
|---|---|---:|---:|---:|---:|
| Euclidean | 16 | 41.153 | 41.331 | −0.43% | 42.471 |
| Euclidean | 128 | 614.495 | 612.193 | +0.38% | 639.730 |
| spherical | 128 | 0.5572 | 0.5589 | −0.30% | |

The gate is 1%. Single seeds vary by up to 1.1% in either direction, because the two implementations
draw different random numbers (PCG32 against numpy). Both beat Lloyd at 25 iterations after 2 epochs,
which is the paper's claim.

Assignment. `emeans_assign` against `faiss.knn` (L2), and `emeans_assign_spherical` against `faiss.knn`
(inner product), for all 100,000 points of the d = 128 sets and their 256 centroids: the same centroid
for every point. Each took 0.2 s.

## Speed (`make bench`)

Median of 3 runs, nepochs = 2, seed 1. `emeans()` is one SQL call; `emeans_threads` sets how many threads
it may use for a large batch, and the result is the same bits on any number.

| n | d | k | emeans(), 1 thread | emeans(), 18 threads | NumpyEmeans | Lloyd, 25 iterations |
|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 16 | 256 | 0.09 s | 0.09 s | 0.13 s | 0.51 s |
| 100,000 | 128 | 256 | 0.21 s | 0.12 s | 0.25 s | 0.29 s |
| 1,000,000 | 16 | 256 | 0.83 s | 0.35 s | 0.55 s | 5.10 s |
| 1,000,000 | 128 | 256 | 2.44 s | 1.23 s | 2.52 s | 2.68 s |

Embedding-sized vectors (sentence-transformer and OpenAI dimensions), n = 100,000, k = 256, with the
final objective of each:

| d | emeans(), 1 thread | emeans(), 18 threads | NumpyEmeans | Lloyd, 25 iterations | objective: emeans() / NumpyEmeans / Lloyd |
|---:|---:|---:|---:|---:|---:|
| 768 | 0.91 s | 0.67 s | 1.26 s | 0.38 s | 4055 / 4089 / 4320 |
| 1536 | 1.77 s | 1.48 s | 2.48 s | 0.86 s | 8209 / 8203 / 8583 |

At these dimensions FAISS's Lloyd is the fastest, because each of its iterations is one large sgemm over
all rows, but after 25 iterations its objective is 4% to 6% worse than either e-means after 2 epochs.
Threads helped `emeans()` less here: the assignment was split, but the per-batch accumulation and the
centroid updates, which grow with d, ran on one thread. Since 2026-12-29 they are split by ranges of
clusters too (Performance history, below); these rows have not been measured again.

NumpyEmeans and Lloyd ran with FAISS's default of 18 OpenMP threads; with one OpenMP thread NumpyEmeans
was about as fast at d = 128 (2.50 s), because its distances go to Accelerate's sgemm, which runs on the
M5's matrix units whatever the OpenMP thread count.

On macOS `emeans()` now does the same: the kernel hands the dot products of 64 rows against 1024 centroids
to `cblas_sgemm` from Accelerate, a system framework, so the extension needs no extra library. On Linux,
Windows and in WASM it uses the portable blocked loop (8 rows × 256 centroids, centroids transposed,
vectorised by the compiler). The distance to the chosen centroid is recomputed exactly in double either
way, so the objectives are exact.

A batch is split across threads only when it has at least 4 million units of work (rows × k × d) per
thread, so the many small calls of a `GROUP BY` stay on DuckDB's threads and do not oversubscribe the
cores. At d ≤ 16 the quality law picks small batches (4,096 rows at n = 1,000,000), which limits what
threads can do; FAISS has the same limit.

History of the n = 1,000,000, d = 128 row on this machine: 33.8 s with the first plain loop, 6.30 s with
the portable kernel, 2.44 s with Accelerate, 1.23 s with Accelerate on 18 threads. The portable kernel's
speed on Linux has not been measured here.

`emeans_assign` prepares the centroids for the kernel once per distinct list in a chunk of rows. When
they are a constant for the query (a literal, a parameter, a scalar subquery, a one-row cross join),
that is once per 2048 rows, and 100,000 rows against 256 × 128 centroids take 0.2 s. When every row
carries its own copy, as after a join with a table of per-group centroids, they are prepared for every
row: 8 s for the same 100,000 rows.

What the extension does better already: no data leaves DuckDB, the vectors can be any list or array
column, and many small clusterings in one query (`GROUP BY`) run in parallel across DuckDB's threads.

## Reading the input and combining (`emeans()`, `emeans_agg`)

Before these changes the profile gave reading the input lists about 2% of `emeans()` at n = 1,000,000,
d = 128 and less for `emeans_agg`, so the gain in time is small; the gain in memory is not:

- the list reader looks up the child vector, its validity and the element type once per call (once per chunk
  in the aggregate, with the k, nepochs and seed columns), finds NULL elements a 64-bit word at a time, and
  copies FLOAT lists with memcpy and DOUBLE lists in one loop;
- `emeans_agg`'s Combine hands the source state's blocks to the target instead of copying its points, and
  finalize reads each block once into the float32 matrix. Before, every point was copied into the target
  at least once more, and a growing block was held twice over; DuckDB combines even a one-thread aggregate's
  local state into the global one, so this applied on any number of threads.

Measured on 20 December 2026 on the Apple M5 Pro, DuckDB 2.0.1, as in the table above (k = 256, median of 3,
fresh processes, builds alternating, load average below 9), main at b61b413 against this change:

| call | n × d | threads | before | after | peak RSS before | after |
|---|---|---:|---:|---:|---:|---:|
| `emeans_agg`, FLOAT[] | 1,000,000 × 16 | 1 | 3.58 s | 3.49 s | 0.51 GB | 0.39 GB |
| `emeans_agg`, FLOAT[] | 1,000,000 × 16 | 18 | 1.15 s | 1.12 s | 0.61 GB | 0.46 GB |
| `emeans_agg`, FLOAT[] | 1,000,000 × 128 | 18 | 4.33 s | 4.07 s | 4.58 GB | 3.21 GB |
| `emeans_agg`, FLOAT[128] | 1,000,000 × 128 | 18 | 4.43 s | 4.54 s | 4.58 GB | 3.21 GB |
| `emeans()`, FLOAT[] | 1,000,000 × 128 | 1 | 4.35 s | 4.17 s | 2.36 GB | 2.36 GB |
| `emeans()`, FLOAT[] | 1,000,000 × 128 | 18 | 1.46 s | 1.28 s | 2.37 GB | 2.37 GB |
| `emeans()`, FLOAT[128] | 1,000,000 × 128 | 18 | 1.47 s | 1.36 s | 1.89 GB | 1.89 GB |

The FLOAT[128] aggregate at 18 threads is within its runs' spread (4.40 to 4.80 s). A FLOAT[d] column
reaches the C code through DuckDB's cast to FLOAT[] (`ArrayToList`), which these changes do not touch.
Results are the same to the byte. `SET preserve_insertion_order = false` made no difference to time or
peak memory for `emeans_agg` (a single aggregate row keeps no order).

`emeans_agg` kept every value of a vector as a double, though the list reader gives float32 values (DOUBLE
lists included) and the fit takes float32: since 2026-12-31 vectors are stored as those floats, and points
stay in double. Measured on 31 December 2026 on the same machine, 18 threads, k = 256, best of 3 alternating
runs, main at e722c6d against this change, on a loaded machine (load average 10 to 30):

| call | n × d | before | after | peak RSS before | after |
|---|---|---:|---:|---:|---:|
| `emeans_agg`, FLOAT[128] | 1,000,000 × 128 | 4.13 s | 3.74 s | 3.26 GB | 2.26 GB |
| `emeans_agg`, DOUBLE[] | 1,000,000 × 128 | 4.70 s | 5.39 s | 3.30 GB | 2.29 GB |
| `emeans_agg`, FLOAT[] | 1,000,000 × 16 | 1.78 s | 1.66 s | 0.69 GB | 0.57 GB |
| `emeans_cluster_id`, FLOAT[128] | 1,000,000 × 128 | 5.16 s | 4.92 s | 3.90 GB | 3.39 GB |

The times are within the load's noise (the DOUBLE[] row is one run each); points do not change. With
`memory_limit = '1.5GB'` the FLOAT[128] aggregate now peaks at 2.28 GB resident instead of 3.26 GB; at 1 GB it
still failed in finalize, which held the stored points, the float32 matrix and the matrix's sort buffer at
once (the next section). Results are the same to the byte.

## A fit that does not fit in memory (`emeans_agg`)

Since 2 January 2027 `emeans_agg` asks DuckDB for the memory of its fit and, when it does not get it, keeps its rows in
blocks that go to `temp_directory`. 1,000,000 × 128 FLOAT (512 MB) from a database file, two epochs, Apple M4 Max,
16 threads unless said, single runs; "before" is main at aa259f4 with the float32 states of #59. Every result is
the same to the byte.

| k | memory_limit | before | after | peak RSS before | after | temp files |
|---:|---|---:|---:|---:|---:|---:|
| 16 | 40 GB | 0.64 s | 0.63 s | 2.33 GB | 1.82 GB | 0 |
| 16 | 1 GB | out of memory | 2.6 s | | 1.48 GB | 0.25 GB |
| 16 | 200 MB, 4 threads | out of memory | 5.5 s | | 0.41 GB | 0.87 GB |
| 16 | 120 MB, 2 threads | out of memory | 9.9 s | | 0.26 GB | 0.94 GB |
| 256 | 40 GB | 1.82 s | 1.67 s | 2.33 GB | 1.83 GB | 0 |
| 256 | 400 MB | not run | 9.5 s | | 0.70 GB | 0.69 GB |

5,000,000 points on the sphere, k = 64: 4.2 s before and after without a limit; under 200 MB out of memory before, 4.3 s
after. In memory the peak is lower because the points are no longer in one block that doubles. The operating system's
file cache held the temp files here; a set much larger than the machine's memory has not been measured, and there
k-means++, which may read all rows once per centroid, will cost more. The k = 256 rows were measured with k-means++; see
the next section.

## k-means|| seeding (`emeans_agg`, `emeans_cluster_id`)

Since 2 January 2027 sets with d ≥ 128, k ≥ 64 and n × d ≥ 2^28 (1 GB as float32) start from k-means|| (Bahmani et al.
2012, `src/core/seed.c`): 5 rounds in which about k rows join the candidates, then k-means++ over the candidates, weighted
by the rows nearest to them. It reads the rows six times rather than up to k times, and computes about five times the
distances. "Before" is k-means++.

From disk, `emeans_agg(v, 256, 2)` over 2,200,000 × 128 FLOAT (1.1 GB) from a database file, Apple M4 Max, one or two runs:

| memory_limit | before | after |
|---|---:|---:|
| 40 GB | 3.7 to 4.0 s | 2.1 to 2.4 s |
| 800 MB | 18.0 s | 5.1 s |

In memory it depends on the kernel. With Accelerate (macOS) it is faster; the portable kernel (Linux) does not make up for
the distances. The core alone, sets below the threshold forced to either seeding, mixtures of 600 clusters, 5 epochs, gcc 13
-O3, single runs in containers on the M4 Max; x86-64 ran under emulation, so its times are only an indication, and a real
x86 machine has not been measured:

| n × d | k | threads | Linux arm64 | x86-64, emulated |
|---|---:|---:|---:|---:|
| 530,000 × 128 | 64 | 1 | 3.9 → 6.7 s | 4.5 → 7.7 s |
| 530,000 × 128 | 256 | 1 | 11.4 → 17.1 s | 13.2 → 20.9 s |
| 180,000 × 384 | 64 | 1 | 3.9 → 5.4 s | 4.4 → 5.9 s |
| 180,000 × 384 | 256 | 1 | 11.9 → 16.5 s | |
| 530,000 × 128 | 64 | 4 | 2.1 → 2.5 s | 1.8 → 2.7 s |
| 530,000 × 128 | 256 | 4 | 4.8 → 5.3 s | 4.4 → 5.8 s |

Hence the thresholds: below 1 GB a set mostly fits in memory, where Linux would only lose, and at smaller d it loses more
(d = 64, k = 256, one epoch on one thread, portable kernel on macOS: 4.1 → 8.7 s).

A prototype compared the quality after a whole fit of 5 epochs with k-means++ over 3 to 20 seeds: within 1% on
Gaussian blobs (k = 8 to 256), uniform points, 64-d mixtures, and one dense city among 300 small places. Two rounds
instead of five were 22% worse on the last one at k = 256, and k-means++ over a sample of 64 k rows 49%.

## k-means++ seeding (`emeans_agg`, `emeans_cluster_id`)

The aggregate and the window function start from k-means++ seeds, which take one pass over the rows per
centroid: n × k × d multiply-adds, more than a whole e-means fit at large k. Until 20 December 2026 that
pass ran on one thread, one row at a time, and at n = 1,000,000, d = 128, k = 256 the seeding was 99.7% of
the run (profiled with macOS `sample`), against 2% for reading the input. Three changes, with the same
seeds and results to the bit:

- the pass is split across `emeans_threads` parts, by the same rule as a batch (at least 4 million units of
  work, here n × d, per part), and the total weight is summed afterwards in row order on one thread (since January
  2027: each part sums its chunks of 64 rows, and one thread adds the chunks' sums in order), so the
  draws do not depend on the thread count;
- the distances are computed 8 rows at a time (`emeans_sq_dist_gather`): each row keeps its own sum, in the
  same order as `emeans_sq_dist`, so the dependent additions of 8 rows overlap. Every row goes through that
  block code, whichever rows it is computed with, so a compiler that fuses multiply-adds differently in
  the block than in `emeans_sq_dist` changes the last bits on that platform, never the thread independence;
- a row is passed over when the new centroid cannot come closer than the nearest one chosen
  (triangle inequality: squared distance between the two centroids at least 4 × the row's squared
  distance, with a 1e-6 margin for rounding). On mixtures of Gaussians it skips about 25% of the rows when k
  is half the number of true clusters and 85% when k is four times it. It needs 4 bytes per row more.

Measured on 20 December 2026 on the Apple M5 Pro (18 cores, macOS 27), DuckDB 2.0.1 (Python wheel), the
extension from main at 0cf6030 against this change; `emeans_agg(v, 256)` over a FLOAT[d] column of 512 centres
(uniform in [−3, 3] per coordinate) plus uniform noise in [−1, 1], default `memory_limit`, `preserve_insertion_order` on, `emeans_threads` =
`threads`. Median of 3, each run a fresh process, the two builds alternating, at a load average below 6 (the
machine had other work at times; runs at higher load were discarded and repeated):

| n | d | threads | before | after | speedup |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 16 | 1 | 3.42 s | 3.52 s | 0.97× |
| 1,000,000 | 16 | 18 | 1.94 s | 1.13 s | 1.7× |
| 1,000,000 | 128 | 1 | 20.4 s | 12.9 s | 1.6× |
| 1,000,000 | 128 | 18 | 17.7 s | 4.25 s | 4.2× |
| 250,000 | 768 | 1 | 38.6 s | 18.4 s | 2.1× |
| 250,000 | 768 | 18 | 36.9 s | 5.38 s | 6.9× |

Peak RSS is unchanged (3.67 GB at d = 128 on one thread). At d = 16 on one thread the test that passes a row
over costs more than it saves. After the change the seeding is still about 70% of the d = 128 run on 18
threads; a faster pass would need different arithmetic (float sums, or the |x|² − 2x·c + |c|² expansion
through BLAS), which changes the seeds.

### Performance history

- 2026-12-31, `emeans_agg` and `emeans_cluster_id` store vectors as float32, not double: 1,000,000 × 128,
  18 threads, peak RSS 3.26 → 2.26 GB for the aggregate and 3.90 → 3.39 GB for the window function (table in
  "Reading the input and combining"). Same results to the bit.
- 2026-12-29, the step after the assignment (per-cluster sums, closing sums, EMA update) split by ranges of
  clusters, each part adding its clusters' rows in row order: 1,000,000 × 128, k = 256, 18 threads,
  alternating runs against the previous build, best of 5, on a loaded machine (load average 13 to 32):
  `emeans()` 3.52 → 2.69 s, `emeans_agg` 8.50 → 7.93 s (medians 9.76 → 8.33 s; its k-means++ seeding is
  most of the rest). `emeans_stream`, points and one thread unchanged within noise. Same results to the bit.
- 2026-12-20, k-means++ seeding in parts, 8 rows at a time, triangle-inequality skip: `emeans_agg`
  1,000,000 × 128, k = 256, 18 threads 17.7 s → 4.25 s (table above). Same results to the bit.
- 2026-12-20, list reader looked up once per chunk, Combine without copying: `emeans_agg` 1,000,000 × 128,
  18 threads, peak RSS 4.58 → 3.21 GB, time within noise; `emeans()` 1.46 → 1.28 s (table above). Same
  results to the byte.
