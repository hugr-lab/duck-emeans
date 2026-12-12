---
title: GPU build
sidebar_position: 10.5
---

# GPU build

On a Mac with Apple silicon, a separate build of the extension can run every step of a fit on the GPU, through
Metal. It has the same functions as the community extension, plus a working
[`emeans_gpu` setting](./reference/settings.md#gpu). The community extension (`INSTALL emeans FROM community`)
is built without the GPU backend.

The GPU build exists for DuckDB v2.0.1 on macOS arm64 (`osx_arm64`) only.

## Install

A release that includes the GPU backend lists the binary and its checksum among its assets:
`emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz` and `.sha256` (see the
[releases](https://github.com/hugr-lab/duck-emeans/releases)).

```sh
TAG=vX.Y.Z   # a release whose assets include the GPU binary
curl -LO https://github.com/hugr-lab/duck-emeans/releases/download/$TAG/emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz
curl -LO https://github.com/hugr-lab/duck-emeans/releases/download/$TAG/emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz.sha256
shasum -a 256 -c emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz.sha256
gunzip -c emeans-gpu-v2.0.1-osx_arm64.duckdb_extension.gz > emeans.duckdb_extension
```

The file must be called `emeans.duckdb_extension`: DuckDB takes the extension's name from it. The binary is not
signed by DuckDB, so start DuckDB with `-unsigned` (or set `allow_unsigned_extensions` in a client's config):

```sql
-- duckdb -unsigned
FORCE INSTALL './emeans.duckdb_extension';  -- replaces an installed community build
LOAD emeans;
SET emeans_gpu = 'auto';
```

After that, `LOAD emeans` loads the GPU build. `INSTALL emeans FROM community` or `UPDATE EXTENSIONS` puts the
community build back; `FORCE INSTALL` the file again to return.

You can also load the file directly without installing it: `LOAD './emeans.duckdb_extension';`.

## When it pays

`'auto'` uses the GPU for a step of at least 10⁷ rows × k × d and the CPU below that, where the GPU's fixed cost per
step (about a millisecond) outweighs its speed. A batch of 32,768 rows of 128-d vectors into 256 clusters is
1.1 × 10⁹ units of work: the GPU. A batch of 512 rows of 16-d vectors into 256 clusters is 2 × 10⁶: the CPU.

| 1,000,000 × 128, k = 256, 2 epochs (Apple M5 Pro) | CPU, 18 threads | GPU |
|---|---:|---:|
| the fit | 0.69 s | 0.30 s |
| `emeans()` in SQL, with the list read | 0.75 s | 0.48–0.61 s |
| `emeans_stream` | 1.09 s | 1.08 s |

`emeans_stream` gains little: its time goes to the query and the sort of each pass. The GPU's memory is not counted
against `memory_limit`; the fit holds the rows on the GPU (n × d × 4 bytes) as well as in DuckDB's buffers.

## Results

The GPU sums in 32-bit floats, so its results agree with the CPU's within float32 rounding (centroids to about
1e-6 relative), not bit for bit. A row as near to two centroids as float32 can tell can get the other one, and on
data without clear clusters that can send the run down another path. On one device the same call gives the same
result every time.

`emeans_trace` and the POINT functions (`emeans_agg`, `emeans_cluster_id`) always run on the CPU.
