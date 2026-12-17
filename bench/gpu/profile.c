// Phase 7 profile: how much of an emeans_fit is the assignment kernel, the part a GPU backend would take over.
// For each shape, times the whole fit (one thread), then the kernel alone over the same number of batches of the
// same size (emeans_kernel_nearest, Accelerate on macOS). Build: make -C bench/gpu profile.
#include "assign.h"
#include "emeans.h"
#include "recipe.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

// Gaussian-ish mixture: 2k centres, uniform noise, deterministic.
static float *data(int64_t n, int64_t d, int64_t k) {
	float *x = malloc(sizeof(float) * (size_t)(n * d));
	uint64_t s = 42;
	for (int64_t i = 0; i < n * d; i++) {
		s = s * 6364136223846793005ULL + 1442695040888963407ULL;
		int64_t centre = (i / d) % (2 * k);
		x[i] = (float)((centre * 7919 + (i % d) * 104729) % 1000) / 100.0f + (float)(s >> 40) / (float)(1 << 24);
	}
	return x;
}

static void shape(int64_t n, int64_t d, int64_t k, double nepochs) {
	float *x = data(n, d, k);
	emeans_recipe r;
	char err[EMEANS_ERR_LEN];
	emeans_resolve_recipe(n, k, d, nepochs, EMEANS_LAW_AUTO, 0, 0, &r, err);
	float *centroids = malloc(sizeof(float) * (size_t)(k * d));
	int32_t *labels = malloc(sizeof(int32_t) * (size_t)n);
	double *obj = malloc(sizeof(double) * (size_t)r.n_passes);
	emeans_output out = {centroids, labels, obj, 0, r};
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = nepochs;
	double t0 = now();
	emeans_fit(x, n, d, k, &p, &out, err);
	double fit = now() - t0;

	// the kernel alone: total_steps batches of B rows against k centroids
	float *ct = malloc(sizeof(float) * (size_t)(k * d)), *bias = malloc(sizeof(float) * (size_t)k);
	emeans_kernel kn;
	emeans_kernel_init(&kn, ct, bias, k, d, 0);
	for (int64_t j = 0; j < k; j++) {
		emeans_kernel_set(&kn, j, centroids + j * d);
	}
	int64_t b = r.batch_size;
	int64_t *rows = malloc(sizeof(int64_t) * (size_t)b);
	int32_t *lab = malloc(sizeof(int32_t) * (size_t)b);
	float *scratch = malloc(sizeof(float) * (size_t)emeans_kernel_scratch(d));
	t0 = now();
	for (int64_t step = 0; step < r.total_steps; step++) {
		for (int64_t i = 0; i < b; i++) {
			rows[i] = (step * b + i) % n;
		}
		emeans_kernel_nearest(&kn, x, rows, b, lab, scratch);
	}
	double kernel = now() - t0;
	printf("n=%lld d=%lld k=%lld T=%.0f  B=%lld steps=%lld  fit %.3f s  kernel %.3f s (%.0f%%)  per step %.2f ms (kernel %.2f ms)\n",
	       (long long)n, (long long)d, (long long)k, nepochs, (long long)b, (long long)r.total_steps, fit, kernel,
	       100.0 * kernel / fit, 1e3 * fit / (double)r.total_steps, 1e3 * kernel / (double)r.total_steps);
	free(x), free(centroids), free(labels), free(obj), free(ct), free(bias), free(rows), free(lab), free(scratch);
}

int main(void) {
	shape(100000, 16, 256, 2);
	shape(1000000, 128, 256, 2);
	shape(100000, 768, 256, 2);
	shape(100000, 1536, 1024, 2);
	return 0;
}
