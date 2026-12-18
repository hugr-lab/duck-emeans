"""The GPU build's binary in the released DuckDB (the pip package): it loads, emeans_gpu = 'on' runs on the GPU,
and the result is right. make gpu_smoke (after EMEANS_GPU=ON make release) and the GPU workflow run it on the
binary they package.

usage: python gpu_smoke.py path/to/emeans.duckdb_extension
"""

import sys

import duckdb


def main(binary: str) -> None:
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{binary}'")
    con.execute("SET emeans_gpu = 'on'")
    # Two unit squares: each centroid is the mean of its square's four corners (exact in float32).
    (centroids,) = con.execute(
        "SELECT list_sort((emeans([[0, 0], [0, 1], [1, 0], [1, 1], [10, 10], [10, 11], [11, 10], [11, 11]], 2)).centroids)"
    ).fetchone()
    assert centroids == [[0.5, 0.5], [10.5, 10.5]], centroids
    (version,) = con.execute("SELECT version()").fetchone()
    print(f"gpu_smoke: {binary} on DuckDB {version}: emeans_gpu = 'on' gives {centroids}")


if __name__ == "__main__":
    main(sys.argv[1])
