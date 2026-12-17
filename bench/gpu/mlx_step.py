"""Phase 7 prototype: one e-means step on the Apple GPU with MLX, at the shapes of bench/gpu/profile.c.

(a) kernel only: the batch's rows are resident on the GPU; per step the centroids go up (k x d floats), the
    scores ||c||^2 - 2 x.c and their argmin are computed, and the labels come back (B ints) -- what a GPU kernel
    behind emeans_kernel_nearest would do.
(b) whole step: the same assignment, then the per-cluster sums as a second matrix product (onehot(labels)^T X),
    the counts, and the EMA update of masses and centroids, all on the GPU; nothing comes back.
Times are the median of 20 steps after 5 warm-up steps, each forced with mx.eval (a synchronisation).
Run: uv run --no-project --python 3.12 --with mlx --with numpy python bench/gpu/mlx_step.py
"""

import statistics
import time

import mlx.core as mx
import numpy as np

SHAPES = [(512, 16, 256), (32768, 128, 256), (4096, 768, 256), (4096, 1536, 1024)]  # (B, d, k)


def timed(step, reps=20, warm=5):
    for _ in range(warm):
        step()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        step()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


for b, d, k in SHAPES:
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal((b, d), dtype=np.float32))
    c_host = rng.standard_normal((k, d), dtype=np.float32)
    mass = mx.full((k,), 2.0**-16)
    c_dev = mx.array(c_host)
    mx.eval(x, mass, c_dev)

    def kernel_only():
        c = mx.array(c_host)  # upload the moved centroids
        scores = mx.sum(c * c, axis=1) - 2.0 * (x @ c.T)
        labels = mx.argmin(scores, axis=1)
        np.array(labels)  # bring the labels back (synchronises)

    def whole_step(alpha=0.5):
        global c_dev, mass
        scores = mx.sum(c_dev * c_dev, axis=1) - 2.0 * (x @ c_dev.T)
        labels = mx.argmin(scores, axis=1)
        onehot = (labels[:, None] == mx.arange(k)[None, :]).astype(mx.float32)
        counts = mx.sum(onehot, axis=0)
        sums = onehot.T @ x
        mass = (1 - alpha) * mass + alpha * counts
        w = mx.where(counts > 0, alpha * counts / mass, 0.0)[:, None]
        mean = sums / mx.maximum(counts, 1.0)[:, None]
        c_dev = (1 - w) * c_dev + w * mean
        mx.eval(c_dev, mass)

    # the CPU kernel's single-sgemm cost for comparison (numpy's matmul uses Accelerate on macOS)
    xn = np.array(x)

    def cpu_sgemm():
        s = (c_host * c_host).sum(1) - 2.0 * (xn @ c_host.T)
        s.argmin(1)

    print(f"B={b:6d} d={d:5d} k={k:5d}:  GPU kernel only {timed(kernel_only):7.2f} ms   "
          f"GPU whole step {timed(whole_step):7.2f} ms   CPU (numpy/Accelerate) scores+argmin {timed(cpu_sgemm):7.2f} ms")
