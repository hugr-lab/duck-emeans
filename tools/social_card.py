"""The social preview card (1280 x 640): a real e-means fit on the left, the name and one call on the right.

40,000 points from 14 Gaussian blobs of different spreads are clustered into 24 by emeans() in DuckDB; each
pixel of the left panel takes the colour of its nearest centroid's region (magma, by how dense the cluster is:
its points over its region's area), with the points drawn over it and the centroids as rings.

usage: uv run --no-project --python 3.12 --with duckdb==2.0.1 --with numpy --with matplotlib \
           python -I tools/social_card.py build/release/extension/emeans/emeans.duckdb_extension out.png
"""

import sys

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = 24
N = 40_000
BG = "#f9f6f0"
INK = "#1c1b17"
MUTED = "#57534e"


def points(rng: np.random.Generator) -> np.ndarray:
    """14 blobs in the unit square, spreads from tight to wide, sizes uneven."""
    centres = rng.uniform(0.12, 0.88, size=(14, 2))
    spreads = rng.uniform(0.02, 0.09, size=14)
    weights = rng.dirichlet(np.full(14, 1.5))
    which = rng.choice(14, size=N, p=weights)
    x = centres[which] + rng.normal(size=(N, 2)) * spreads[which, None]
    return np.clip(x, 0.0, 1.0).astype(np.float32)


def fit(binary: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{binary}'")
    con.execute("CREATE TABLE points AS SELECT * FROM (SELECT unnest(?) AS v)", [x.tolist()])
    centroids, labels = con.execute(
        f"SELECT (r).centroids, (r).labels FROM (SELECT emeans(list(v), {K}, 5.0, 7) AS r FROM points)"
    ).fetchone()
    return np.array(centroids), np.array(labels) - 1


def regions(centroids: np.ndarray, size: int) -> np.ndarray:
    """Each pixel's nearest centroid, on a size x size grid over the unit square (row 0 at the top)."""
    g = (np.arange(size) + 0.5) / size
    px = np.stack(np.meshgrid(g, 1.0 - g), axis=-1).reshape(-1, 2)
    d = ((px[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    return d.argmin(1).reshape(size, size)


def draw(x: np.ndarray, centroids: np.ndarray, labels: np.ndarray, out: str) -> None:
    size = 1024
    owner = regions(centroids, size)
    area = np.bincount(owner.ravel(), minlength=K) / owner.size
    density = np.bincount(labels, minlength=K) / np.maximum(area, 1e-9)
    rank = np.argsort(np.argsort(-density)) / (K - 1)  # densest 0 (dark) .. sparsest 1 (light)
    colours = matplotlib.colormaps["magma"](0.12 + 0.86 * rank)
    image = colours[owner]
    # region borders in the background colour
    edge = np.zeros(owner.shape, bool)
    edge[1:, :] |= owner[1:, :] != owner[:-1, :]
    edge[:, 1:] |= owner[:, 1:] != owner[:, :-1]
    image[edge] = matplotlib.colors.to_rgba(BG)

    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    ax = fig.add_axes((64 / 1280, 64 / 640, 512 / 1280, 512 / 640))
    ax.imshow(image, extent=(0, 1, 0, 1), interpolation="nearest")
    light = rank[labels] > 0.55
    ax.scatter(x[~light, 0], x[~light, 1], s=0.3, c="#f9f6f0", alpha=0.18, linewidths=0)
    ax.scatter(x[light, 0], x[light, 1], s=0.3, c=INK, alpha=0.22, linewidths=0)
    ax.scatter(centroids[:, 0], centroids[:, 1], s=46, facecolors="none", edgecolors=BG, linewidths=2.2)
    ax.scatter(centroids[:, 0], centroids[:, 1], s=46, facecolors="none", edgecolors=INK, linewidths=0.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    left = 632 / 1280
    fig.text(left, 1 - 165 / 640, "emeans", fontsize=60, fontweight="bold", color=INK, va="center")
    fig.text(left, 1 - 268 / 640, "e-means clustering in SQL,\nin DuckDB", fontsize=25, color=INK, va="center",
             linespacing=1.25)
    fig.text(left, 1 - 377 / 640, "SELECT emeans(list(v), k) FROM points", fontsize=14.5, family="monospace",
             color=MUTED, va="center")
    fig.text(left, 1 - 474 / 640, f"{K} clusters of {N:,} points", fontsize=13.5, color=MUTED, va="center")
    fig.text(left, 1 - 506 / 640, "Bessa et al. (arXiv:2611.09501)", fontsize=13.5, color=MUTED, va="center")
    fig.savefig(out, facecolor=BG)


def main(binary: str, out: str) -> None:
    rng = np.random.default_rng(11)
    x = points(rng)
    centroids, labels = fit(binary, x)
    draw(x, centroids, labels, out)
    print(f"social_card: {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
