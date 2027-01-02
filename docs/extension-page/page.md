---
description: k-means clustering in SQL: topics for embeddings, clusters of points on a map, and tables larger than memory.
license: MIT
docs: https://hugr-lab.github.io/duck-emeans/
---

## Clusters, without leaving SQL

Group embeddings into topics or places into areas where the data already is: no export to Python and no index to
build. You choose the number of clusters, and emeans finds the centres.

### Topics for embeddings

```sql
-- 64 topics, one row for each
CREATE TABLE topics AS
FROM emeans_stream(
  'SELECT embedding FROM chunks', 64);
```

The table is read as a stream, so it may be larger than memory.

### Places on a map

```sql
-- 8 clusters in every city
SELECT id, city,
  emeans_cluster_id(geom, 8)
    OVER (PARTITION BY city) AS cluster
FROM places;
```

Works on DuckDB's own `GEOMETRY` points, without the spatial extension.

## Use the result

### Give every row its topic

```sql
SELECT id, emeans_assign(embedding, (
  SELECT list(centroid ORDER BY cluster)
  FROM topics)).label AS topic
FROM chunks;
```

New rows get a topic the same way, without clustering again.

### Cluster each group on its own

```sql
-- centroids and labels per document
SELECT doc_id,
  emeans(list(embedding ORDER BY id), 8) AS r
FROM chunks
GROUP BY doc_id;
```

`r.labels` has the cluster of each vector, in the order of the list.

## What you get

- **Few passes over the data.** e-means is a mini-batch k-means that picks its batch size and step itself
  ([the paper](https://arxiv.org/abs/2611.09501)). A million vectors of 128 dimensions went into 256 clusters in 1.2 seconds
  on an Apple M5 Pro, with 2 passes: [benchmarks](https://hugr-lab.github.io/duck-emeans/performance).
- **Checked against the original.** On our test data the clusters are as tight as those of the authors' code in FAISS,
  within 1%.
- **Maps done right.** Longitude and latitude are clustered on the sphere, so a cluster may cross the 180th meridian.
  `emeans_assign_point` gives the distance to the centre in metres.
- **Like PostGIS.** `emeans_cluster_id` is used as `ST_ClusterKMeans` is.
  [How they differ](https://hugr-lab.github.io/duck-emeans/functions/spatial).
- **Cosine similarity.** `emeans_spherical` and `emeans_stream_spherical` cluster by direction.
- **The same result every time.** The same input and seed give the same clusters, on any number of threads.

There is nothing to set up. [The playground](https://hugr-lab.github.io/duck-emeans/demo/playground.html) runs the extension
in your browser, next to classic k-means.

## Good to know

- `emeans_agg` over a moving window frame (`ROWS BETWEEN ...`) can crash DuckDB in version 0.1.1. Run such a query after
  `SET threads = 1`. `GROUP BY` and `PARTITION BY` without a frame are not affected.
- `emeans` holds its input in memory twice. For large tables take `emeans_stream`: it is about twice as slow, and it sees
  committed data only, no temporary tables.
- Clusters are numbered from 1. There must be at least as many vectors or points as clusters.
- The functions for cosine similarity expect vectors of length 1 and do not normalise them.
- Of geometries, only points can be clustered. Take `ST_Centroid` of the spatial extension for others.
- Speed was measured on a Mac. On Linux and Windows the extension computes distances with other code, whose speed we have
  not compared.
