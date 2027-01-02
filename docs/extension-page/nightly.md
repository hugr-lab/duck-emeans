### Clusters in a moving window

`emeans_agg` now works over a moving frame on any number of threads. In version 0.1.1 such a query can crash DuckDB.
If the query fails, its memory is now free again at once, not only when the database is closed.

```sql
-- 3 centres of the 500 positions around each one
SELECT truck, id,
  emeans_agg(geom, 3) OVER (
    PARTITION BY truck ORDER BY id
    ROWS BETWEEN 250 PRECEDING
      AND 250 FOLLOWING).centroids AS centres
FROM positions;
```

### Groups larger than memory

If a group does not fit in memory, `emeans_agg` now works from disk, as the sorts and joins of DuckDB do. Version 0.1.1
stops with an error. The result is the same with any limit.

```sql
SET memory_limit = '200MB';
-- 1 million vectors of 128 dimensions: 512 MB
SELECT emeans_agg(embedding, 16, 2).centroids
FROM chunks;
```

### Large sets in less time

`emeans_agg` and `emeans_cluster_id` now choose their starting centres on several threads.

```sql
SELECT emeans_agg(embedding, 256).centroids
FROM chunks;
```

With 200,000 vectors of 128 dimensions this took 0.5 seconds instead of 2.5 on an Apple M5 Pro. The clusters are the
same.
