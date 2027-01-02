# duck-emeans

`emeans` is a DuckDB extension for e-means clustering: mini-batch k-means with exponential-moving-average
centroid updates, whose batch size and step come from fitted scaling laws (Bessa, Mazaré, Szilvasy,
Touvron, Picard, Douze and Jégou, [arXiv 2611.09501](https://arxiv.org/abs/2611.09501), reference code
in [faiss/contrib/e_means](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means)).
The paper reports Lloyd's 25-epoch loss beaten in 1.4 to 2.6 epochs.

It is a C++ extension for DuckDB 2.0, built against DuckDB's C++ API from the `duckdb` submodule, so a
binary loads only in the DuckDB release it was built for. The numerical core and most SQL functions are
C11 (the core has no DuckDB dependency); what needs the C++ API, such as the window function, spilling
memory and the streaming functions, is in `src/cpp`.

**[Documentation](https://hugr-lab.github.io/duck-emeans/)**: getting started, every SQL function, settings
and limits, the algorithm and the benchmarks. **[e-means explained](https://hugr-lab.github.io/duck-emeans/explained/)**
annotates every formula, with a [marimo](https://marimo.io) notebook that runs them against the extension
([rendered](https://hugr-lab.github.io/duck-emeans/notebook/); `uvx marimo edit --sandbox
notebooks/emeans_explained.py` to change the sliders).

**[The playground](https://hugr-lab.github.io/duck-emeans/demo/playground.html)**: Lloyd's k-means and e-means
side by side on 2-D data, with their Voronoi cells and the train and held-out test MSE over epochs, both
run by the extension compiled to WebAssembly inside DuckDB-WASM and then replayed. It follows the
[playground](https://e-means.github.io/playground.html) of the e-means authors, with the computation in
SQL. A [simpler demo](https://hugr-lab.github.io/duck-emeans/demo/) clusters points in the plane and times
embedding-sized vectors (d = 768 or 1536). Nothing is installed and no data leaves the page.

## Status

Done (see [the plan](docs/PLAN.md)): the C core with a vectorised distance kernel, threads and Accelerate
on macOS; the SQL functions below, with a cosine variant and spatial clustering of POINT geometries;
`emeans_stream` for data larger than memory; validation against the reference implementation in
faiss-cpu; comparisons with PostGIS and Qdrant; two browser demos; and the release in DuckDB's community
extensions. Still to come: a GPU build.

| Function | Returns |
|---|---|
| `emeans(vectors, k [, nepochs [, seed]])` | `STRUCT(centroids FLOAT[][], labels INTEGER[], obj DOUBLE[], batch_size, alpha0, n_splits)` |
| `emeans_assign(vector, centroids)` | `STRUCT(label INTEGER, sq_distance DOUBLE)`, the nearest centroid |
| `emeans_spherical(vectors, k [, nepochs [, seed]])` | as `emeans`, for unit vectors: by direction, unit centroids |
| `emeans_stream(query, k [, nepochs := 5, seed := 1234, batch_size := 0])` | table: one row per cluster, `cluster`, `centroid FLOAT[d]`, `n`, `run`; for data larger than memory |
| `emeans_stream_spherical(query, k [, ...])` | as `emeans_stream`, by direction |
| `emeans_assign_spherical(vector, centroids)` | `STRUCT(label INTEGER, similarity DOUBLE)`, the closest direction |
| `emeans_agg(points, k [, nepochs [, seed]])` | aggregate, also a window function: centroids of a group's POINT geometries or vectors |
| `emeans_cluster_id(points, k [, nepochs [, seed]]) OVER (...)` | window function: each row's 1-based cluster within its partition, like `ST_ClusterKMeans` |
| `emeans_assign_point(point, centroids)` | `STRUCT(label INTEGER, distance DOUBLE)`, a POINT's nearest centroid (metres for geographic CRSs) |
| `emeans_recipe(n, k, d, nepochs [, batch_law])` | the batch size, step, law, passes and steps e-means would use |
| `emeans_trace(train, test, k, nepochs, seed, method, frames_per_epoch, batch_size, revival)` | frames of a run (`'emeans'` or `'lloyd'`): centroids, train and test MSE; for playgrounds and teaching |

`vectors` is a list of equal-length vectors, as `FLOAT[]`, `DOUBLE[]`, integer lists or fixed-size arrays
such as `FLOAT[384]`; build it with `list(embedding ORDER BY id)`. Labels are 1-based, so
`centroids[labels[i]]` is row i's centroid, and they are the assignments of the last pass. `nepochs`
defaults to 5 and `seed` to 1234; the same seed gives the same result. The spherical functions assign by
the largest inner product with the centroid directions, for embeddings compared by cosine similarity;
like the reference they do not normalise the vectors, so pass unit vectors. Centroids come back with the
vectors' own shape: `FLOAT[384][]` for a list of `FLOAT[384]` (or any fixed-size numeric array), else
`FLOAT[][]`.

```sql
INSTALL emeans FROM community;
LOAD emeans;

-- Cluster every document's chunks into 8 topics, then label each chunk with its topic
CREATE TABLE topics AS
SELECT doc_id, emeans(list(embedding ORDER BY chunk_id), 8, 2.0) AS r
FROM chunks GROUP BY doc_id;

SELECT c.doc_id, c.chunk_id, (emeans_assign(c.embedding, t.r.centroids)).label AS topic
FROM chunks c JOIN topics t USING (doc_id);
```

The community repository has the latest accepted release. Releases are also in
[our own repository](https://hugr-lab.github.io/duck-emeans/getting-started/#our-own-repository), and builds of the
main branch are in [Early builds](https://hugr-lab.github.io/duck-emeans/getting-started/#early-builds).

## Spatial clustering

`emeans_cluster_id` gives every row its cluster within its window partition, in one call, the way
PostGIS's [`ST_ClusterKMeans`](https://postgis.net/docs/ST_ClusterKMeans.html) does:

```sql
-- PostGIS: ST_ClusterKMeans(geom, 8) OVER (PARTITION BY city), ids from 0
SELECT id, city, emeans_cluster_id(geom, 8) OVER (PARTITION BY city) AS cluster
FROM places;
```

`emeans_agg` gives the centroids instead, per group or per window partition:

```sql
SELECT city, (emeans_agg(geom, 8)).centroids FROM places GROUP BY city;
```

The two agree: `emeans_cluster_id(geom, k) OVER w` is the label
`emeans_assign_point(geom, (emeans_agg(geom, k) OVER w).centroids)` gives, the row's nearest final
centroid. After the closing pass every centroid is the mean of the points assigned to it, so this is
the cluster a converged k-means gives the row. That two-call form was the only way before the
extension moved to DuckDB's C++ API: the stable C API has no window functions, and an aggregate never
learns which row it is computed for.

Labels start at 1, so `centroids[cluster]` is the row's centroid; NULL points and `POINT EMPTY` get
NULL. `emeans_cluster_id` clusters the whole partition, like `ntile`, whatever the `ORDER BY` or frame.
Other differences from PostGIS: there is no `max_radius`, and the result of a partition does not depend
on the order of its rows (the points are sorted before clustering). Both functions start from k-means++
seeds, unlike `emeans()`.

Against PostGIS 3.7 the DuckDB side is as fast on 10,000 points and up to 8.5× faster on more, its clusters are within 3% of PostGIS's in
within-cluster variance, and it handles the antimeridian, NULLs and row order differently. See
[docs/POSTGIS.md](docs/POSTGIS.md) for the full comparison and the figure.

The coordinate system decides the geometry. For a geographic CRS (`OGC:CRS84`, `EPSG:4326`, `EPSG:4258`,
`EPSG:4269` and a few others; x is longitude) the points are clustered on the sphere, so clusters across
the antimeridian or around a pole are right, centroids come back as `[longitude, latitude]`, and
`emeans_assign_point` measures metres along the great circle. Any other CRS is planar: centroids and
distances are in its units, and projected coordinates keep their precision. Both also take vectors
(`FLOAT[]`, `DOUBLE[]`, integer lists, fixed-size arrays), labelled as `emeans_assign` labels them. Both
read `emeans_max_work` and `emeans_threads` as `emeans()` does. `emeans_agg_seeding` (`'auto'`, `'kmeans++'`, `'kmeans||'`) and
`emeans_agg_seeding_threshold` (bytes, for `'auto'`) say how they choose the initial centroids.

## Data larger than memory

`emeans()` needs the whole list in memory, twice: once as DuckDB holds it and once as float32 for the
fit. `emeans_stream` takes a query instead, runs it once per pass ordered by `hash(v, seed, pass)`, and
feeds the rows to the fit as they arrive, so it holds one batch and the centroids; DuckDB's sort spills
each pass to `temp_directory`. The batch is B × d floats, and the batch law makes B grow with n, k and
nepochs (524,288 rows for 10M × 768, k = 1024, 5 epochs: 1.6 GB); `batch_size := ...` sets B instead
(`run.batch_size` says what was used).

```sql
CREATE TABLE topics AS SELECT * FROM emeans_stream('SELECT embedding FROM chunks', 1024, nepochs := 3);

SELECT chunk_id, (emeans_assign(embedding, t.centroids)).label AS topic
FROM chunks, (SELECT list(centroid ORDER BY cluster) AS centroids FROM topics) t;
```

The query is a single `SELECT` returning one column of vectors; anything else (a second statement, a
write, SQL that does not parse on its own) is refused at bind. NULL vectors are left out. The query runs
on a connection of its own in one read-only transaction, so all passes see the same rows and nothing it
calls can write (a `nextval` fails); it sees committed data only, not the caller's temporary tables or
uncommitted rows. A run stops on Ctrl-C, `con.interrupt()` or the caller's `max_execution_time`, also
while DuckDB is still sorting a pass. The start and the order of the passes come from hashes of the
vectors, not from `emeans()`'s generator, so the result differs from `emeans()` for the same seed: in the
tests the objective is within 1% on a mixture without repeated vectors, and within 10% (inside the
spread of `emeans()` over seeds) on 50 points repeated 200 times. The same seed gives the same result.
Where both fit, the stream is 1.7–2.6× slower (the sorts); if any vector repeats, even once, every pass
also groups the vectors, and the stream is 2.4–3.9× slower. DuckDB's sort needs some memory per thread, so
under a tight `memory_limit` use fewer threads: 1M × 32 vectors (128 MB) cluster under a 60 MB limit on
one thread. See docs/PLAN.md, phase 13.

## How it compares

Against faiss-cpu's `NumpyEmeans` on Gaussian mixtures (n = 100,000, k = 256, 2 epochs), the final
objective is within 0.5% (−0.43% at d = 16, +0.38% at d = 128, −0.30% spherical), both beat Lloyd at 25
iterations, and the recipe matches for 220 shapes. On an Apple M5 Pro, `emeans()` clusters a million
128-d vectors into 256 clusters in 1.23 s on 18 threads (2.44 s on one), against 2.52 s for FAISS; on
macOS it uses Accelerate for the dot products. For embedding-sized vectors (100,000 of d = 768 or 1536)
it takes 0.67 s and 1.48 s, against 1.26 s and 2.48 s for FAISS's e-means, at the same objective. See
[docs/BENCHMARK.md](docs/BENCHMARK.md).

For nearest-neighbour search on 1536-d OpenAI embeddings, an IVF index built with `emeans` matches one
built with Lloyd's k-means in recall at half the build time, but both HNSW indexes, DuckDB's own (`vss`)
and Qdrant's, answer queries an order of magnitude faster at higher recall; `vss` is close to Qdrant at
100,000 vectors. See [docs/QDRANT.md](docs/QDRANT.md).

## Limits

Every function that fits stops when its query is interrupted (Ctrl-C in the CLI, `con.interrupt()` in
Python) or passes `max_execution_time`, with DuckDB's own error: the fit checks once per step. To also
cap the work up front, in units of rows × k × d summed over the passes:

```sql
SET emeans_max_work = 1e12;   -- default 0: no cap
```

A call splits a large batch, and each seeding pass of `emeans_agg`, into up to `emeans_threads` parts
(default 0, meaning DuckDB's `threads` setting), run as tasks on DuckDB's own scheduler. Small calls, such as one
per group in a `GROUP BY`, stay on one thread. The result does not depend on the thread count.

`emeans_cluster_id` is the exception: it fits a partition, seeding included, and labels its rows on threads it
starts itself, because DuckDB's workers with rows of that partition are waiting for the fit and could not run its
tasks. A fit that starts while other partitions of the same window hash group are being fitted takes
`emeans_threads` divided by the fits then running, at least one thread. That reduces oversubscription with
`PARTITION BY` but does not bound it: a fit keeps its share as others start and end, and partitions in different
hash groups do not count each other.

The large buffers come from DuckDB's buffer manager: the float copy of the input, the fit's workspace,
and `emeans_agg`'s points. They count against `memory_limit`. An aggregate's points can be written to
`temp_directory` when they do not fit, and so can the rows of its fit: like DuckDB's sorts and joins it asks
for memory first, also under `operator_memory_limit`, and works from disk only when it does not get it, with the
same result. It still needs a batch, the centroids and 8 bytes per row in memory. A query that needs more than
the limit at once fails with DuckDB's out-of-memory error. In one test, 2,000 groups of 50,000 2-D points (1.6 GB of
aggregate state) ran under `memory_limit = '500MB'` at a peak RSS of 730–910 MB, against 2.9 GB for the
earlier malloc build, and took about 40% longer for the spilling. A single `emeans()` fit still needs its
whole input in memory, as float32 (n × d × 4 bytes), plus about 16 bytes per row of workspace;
`emeans_stream` does not (above).

## Building

```sh
git clone --recurse-submodules https://github.com/hugr-lab/duck-emeans
cd duck-emeans
GEN=ninja make release      # builds DuckDB v2.0.1 from the submodule, then the extension
make test_release test_core test_threads
make test_interrupt        # emeans_stream stops on con.interrupt(); needs uv
make compare_faiss bench   # against faiss-cpu; needs uv
```

See [DEVELOPMENT.md](DEVELOPMENT.md).

`main` is protected: changes go through a pull request that passes every CI check (`test_core` on macOS
and Ubuntu, the CRAP gate, the faiss-cpu comparison with the interrupt test, the browser demos, the Linux
and Windows builds, which run the SQL tests, and the WASM build) and has one approving review.

## The browser demos

Both live in `web/`. `duckdb.js` starts DuckDB-WASM (the build of DuckDB v2.0.0) with unsigned extensions
allowed and loads `emeans.duckdb_extension.wasm`, the `wasm_eh` build from the distribution pipeline.

- `index.html` with `demo.js` is the simpler demo; `demo-core.js` holds its logic (`npm test`).
- `playground.html` is the playground: a Scala.js + Laminar app in `web/playground/` (Mill), which reaches
  DuckDB through `playground-bridge.js`. `make -C web/playground test` runs its tests on Node.

The Pages workflow builds both and publishes them under `/demo/`, with the documentation site
(`website/`, Docusaurus) at the root, after every successful build on `main`. To run them
locally (needs Java and Node):

```sh
gh run download <run-id> -n emeans-v2.0.0-extension-wasm_eh -D web/
make -C web/playground serve   # http://localhost:8099/playground.html
```

In the browser the extension runs on one thread, without Accelerate: 10,000 vectors of dimension 768
into 64 clusters take about 1 s in Chromium on an M5 Pro.

## Licence

MIT. The DuckDB headers are MIT (see [LICENSES](LICENSES/README.md)). The algorithm is reimplemented
from the MIT-licensed reference; no code is copied from it.
