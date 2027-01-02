---
title: Settings and limits
sidebar_position: 1
---

# Settings and limits

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `emeans_threads` | `BIGINT` | 0 | threads one call may use to assign a large batch; 0 means DuckDB's `threads` setting. The result does not depend on it |
| `emeans_max_work` | `DOUBLE` | 0 | the most work one call may do, in rows × k × d summed over all passes; 0 means no cap |
| `emeans_gpu` | `VARCHAR` | `'off'` | where `emeans()`, `emeans_spherical()` and `emeans_stream` run their steps: `'off'` on the CPU, `'on'` on the GPU, `'auto'` on the GPU for steps of at least 10⁷ rows × k × d. Only a build with the GPU backend has a GPU; the community build has none |
| `emeans_agg_seeding` | `VARCHAR` | `'auto'` | how `emeans_agg` and `emeans_cluster_id` choose the initial centroids: `'kmeans++'`, `'kmeans||'` or `'auto'`, by the size of the data. See [below](#initial-centroids) |
| `emeans_agg_seeding_threshold` | `DOUBLE` | 1073741824 | with `'auto'`, the bytes of a group's vectors (rows × dimensions × 4) from which on it uses k-means\|\|; 0 or more |

```sql
SET emeans_threads = 4;
SET emeans_max_work = 1e12;   -- fail up front instead of starting a fit that big
```

## GPU

A build of the extension with the Metal backend (macOS on Apple silicon; see [GPU build](../gpu.md)) can run
each step of a fit on the GPU. The community extension is built
without it, so there `'on'` fails and `'auto'` always uses the CPU.

```sql
SET emeans_gpu = 'auto';  -- the GPU for large steps, the CPU for small ones
```

The GPU sums in 32-bit floats. Its result agrees with the CPU's to about 1e-6 relative, not bit for bit:
labels can differ where a row is as near two centroids as float32 can tell. On one device the same call gives
the same result every time. Clustering a million 128-d vectors into 256 clusters, the fit itself took 0.30 s
on an Apple M5 Pro's GPU and 0.69 s on 18 CPU threads.

## Threads

A call splits a large batch into up to `emeans_threads` parts, run as tasks on DuckDB's own scheduler. A
batch is split only when it has at least 4 million units of work (rows × k × d) per thread, so the many
small calls of a `GROUP BY` stay on one thread each and do not oversubscribe the cores. The result is the
same bits on any number of threads.

`emeans_cluster_id` splits its fit (seeding included) and its labelling on threads it starts itself, not on
DuckDB's scheduler: DuckDB's workers with rows of the partition are waiting for the fit, so they could not run its
tasks. A fit that starts while other partitions of the same window hash group are being fitted takes
`emeans_threads` divided by the fits then running, at least one thread. That reduces oversubscription with
`PARTITION BY`, but it is not a bound: a fit keeps its share as others start and end, and partitions in
different hash groups do not count each other.

## Interrupts and time limits

Every function that fits stops when its query is interrupted (Ctrl-C in the CLI, `con.interrupt()` in
Python) or passes `max_execution_time`, with DuckDB's own error. The fit checks once per step (and once per
seeded centroid); `emeans_stream` also stops while DuckDB is still sorting a pass. The fitting functions are
volatile, so a call with constant arguments runs when the query runs, not while DuckDB plans it.

```sql
SET max_execution_time = 60000;   -- milliseconds
```

## Memory

The large buffers come from DuckDB's buffer manager: the float copy of `emeans()`'s input, the fit's
workspace, and `emeans_agg`'s points. They count against `memory_limit`, and a query that needs more than
the limit at once fails with DuckDB's out-of-memory error instead of taking the memory anyway.

- **`emeans()` and `emeans_spherical()`** keep the whole input as float32 (n × d × 4 bytes) for the fit,
  plus about 16 bytes per row of workspace, so the set must fit in memory twice.
- **`emeans_agg`** collects its points in blocks that can be written to `temp_directory`: 2,000
  groups of 50,000 2-D points (1.6 GB of state) ran under `memory_limit = '500MB'` at a peak RSS of
  730–910 MB. The fit of a group asks DuckDB for memory first, as DuckDB's sorts and joins do, so it keeps to
  `memory_limit`, `operator_memory_limit` and what other operators use. If it does not get enough, it keeps its rows
  on disk too. The result is the same either way. What must fit in memory is one batch (B × d floats), the centroids
  and 8 bytes per row. One million 128-d vectors (512 MB), k = 16, two epochs: 0.6 s in memory, 5.5 s under
  `memory_limit = '200MB'` on 4 threads.
  With k = 256 it was 1.7 s in memory and 9.5 s under 400 MB: k-means++, which chooses the initial centroids, reads the
  rows up to once per cluster. Sets of vectors from 1 GB on use k-means|| ([Initial centroids](#initial-centroids)), which reads them about six times: 2.2 million
  128-d vectors (1.1 GB), k = 256, took 2.1 to 2.4 s in memory and 5.1 s under 800 MB.
- **`emeans_stream`** holds a batch (B × d floats) and the centroids, and DuckDB's sort spills each pass.
  See [Streaming](../functions/stream.md#memory).
- The window forms (`emeans_agg(...) OVER`, `emeans_cluster_id`) fit in the same way, but DuckDB's window operator
  keeps a partition's rows in memory, and so does `emeans_cluster_id`, so they do not spill like the `GROUP BY` form.

## Initial centroids

`emeans_agg` and `emeans_cluster_id` have two ways to choose them, with clusters of about the same quality:

- **`'kmeans++'`** reads the rows up to once per cluster. In memory this is fast.
- **`'kmeans||'`** reads them about six times, but computes more distances. Use it when the rows do not fit in memory.

`'auto'` uses k-means|| for vectors of at least 128 dimensions, at least 64 clusters, and at least
`emeans_agg_seeding_threshold` bytes (1 GB by default), and k-means++ for everything else. It looks at the size of the data
and not at the free memory, so the result does not depend on the machine.

```sql
SET emeans_agg_seeding = 'kmeans++';        -- a large set that fits in memory, on Linux
SET emeans_agg_seeding_threshold = 256e6;   -- little memory: k-means|| from 256 MB on
RESET emeans_agg_seeding_threshold;
```

Both settings change the result, for the same seed too. On Linux, sets in memory took 11% to 71% longer with k-means||
in our measurements; on macOS, where Accelerate computes the distances, large sets were faster with it.

## Inputs

- Vectors are `FLOAT[]`, `DOUBLE[]` or integer lists, or fixed-size numeric arrays (`FLOAT[384]`), all of
  one length within a call.
- NaN and infinity are rejected.
- `k` is at most the number of vectors and below 2^31; `nepochs` is positive and at most 10^6; `seed` is
  in [0, 4294967295].
- Labels and cluster ids are 1-based in SQL.
