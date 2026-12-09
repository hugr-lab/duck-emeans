// The GPU backend (src/include/emeans_gpu.h) against the built-in CPU backend: `make test_gpu`, macOS with Metal.
// Not bit for bit: the GPU sums in float32, so the checks are within tolerance. Exact checks only where the
// arithmetic leaves no room: labels of well-separated blobs, the same bits on two GPU runs, counts.

#include "emeans.h"
#include "emeans_gpu.h"
#include "rng.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                                                                               \
	do {                                                                                                               \
		if (!(cond)) {                                                                                                 \
			failures++;                                                                                                \
			fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                       \
			fprintf(stderr, __VA_ARGS__);                                                                              \
			fprintf(stderr, "\n");                                                                                     \
		}                                                                                                              \
	} while (0)

typedef struct {
	float *centroids;
	int32_t *labels;
	double obj[16];
	emeans_output out;
	char err[EMEANS_ERR_LEN];
} result;

static int fit(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, result *r) {
	r->centroids = malloc(sizeof(float) * (size_t)(k * d));
	r->labels = malloc(sizeof(int32_t) * (size_t)n);
	r->out = (emeans_output) {r->centroids, r->labels, r->obj, 0, {0}};
	r->err[0] = '\0';
	return emeans_fit(x, n, d, k, p, &r->out, r->err);
}

static void release(result *r) {
	free(r->centroids);
	free(r->labels);
}

// n rows around `centres` well-separated centres (40 apart in coordinate c % d, noise below 1): every row's
// nearest centre is its own by a margin far above float32 rounding.
static float *blobs(int64_t n, int64_t d, int64_t centres) {
	float *x = malloc(sizeof(float) * (size_t)(n * d));
	for (int64_t i = 0; i < n; i++) {
		int64_t c = i % centres;
		for (int64_t t = 0; t < d; t++) {
			x[i * d + t] = (float)(0.4 * sin((double)(i * 7 + t * 13) * 1.37));
		}
		x[i * d + c % d] += 40.0f * (float)(1 + c / d);
	}
	return x;
}

static double max_rel(const float *a, const float *b, size_t count) {
	double worst = 0;
	for (size_t q = 0; q < count; q++) {
		worst = fmax(worst, fabs((double)a[q] - (double)b[q]) / (1.0 + fabs((double)b[q])));
	}
	return worst;
}

static double agreement(const int32_t *a, const int32_t *b, int64_t n) {
	int64_t same = 0;
	for (int64_t i = 0; i < n; i++) {
		same += a[i] == b[i];
	}
	return (double)same / (double)n;
}

// The same fit on the CPU and the GPU: labels (as a fraction that agree), centroids and objectives within tol.
static void compare(const char *what, const float *x, int64_t n, int64_t d, int64_t k, emeans_params *p,
                    double min_agree, double tol) {
	result cpu, gpu;
	p->backend = NULL;
	CHECK(fit(x, n, d, k, p, &cpu) == EMEANS_OK, "%s cpu: %s", what, cpu.err);
	p->backend = emeans_gpu_backend();
	CHECK(fit(x, n, d, k, p, &gpu) == EMEANS_OK, "%s gpu: %s", what, gpu.err);
	double agree = agreement(gpu.labels, cpu.labels, n);
	CHECK(agree >= min_agree, "%s: labels agree %.6f", what, agree);
	double c = max_rel(gpu.centroids, cpu.centroids, (size_t)(k * d));
	CHECK(c <= tol, "%s: centroids differ by %.3g", what, c);
	// Spherical distances, 2 - 2 x.u for rows close to their centroid, cancel in float32: there the objective is
	// good to about 1e-3 relative.
	double obj_tol = p->spherical ? 1e-3 : tol;
	for (int64_t q = 0; q < cpu.out.recipe.n_passes; q++) {
		double o = fabs(gpu.obj[q] - cpu.obj[q]) / fmax(fabs(cpu.obj[q]), 1e-30);
		CHECK(o <= obj_tol, "%s: objective of pass %lld differs by %.3g", what, (long long)q, o);
	}
	CHECK(gpu.out.n_splits == cpu.out.n_splits, "%s: %lld splits on the GPU, %lld on the CPU", what,
	      (long long)gpu.out.n_splits, (long long)cpu.out.n_splits);
	printf("  %-28s labels %.4f  centroids %.2g\n", what, agree, c);
	p->backend = NULL;
	release(&cpu);
	release(&gpu);
}

static void test_blobs(void) {
	enum { N = 6000, D = 16, K = 12 };
	float *x = blobs(N, D, K);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 3;
	p.init = x; // rows 0 .. K-1: one per centre
	compare("blobs", x, N, D, K, &p, 1.0, 1e-4);
	p.batch_size = 1000; // 6 full batches a pass
	compare("blobs, B = 1000", x, N, D, K, &p, 1.0, 1e-4);
	p.batch_size = 700; // a partial last batch
	p.nepochs = 2.5;
	compare("blobs, partial batches", x, N, D, K, &p, 1.0, 1e-4);
	// Spherical: the rows made unit length, as emeans_spherical expects; the centres stay apart in direction.
	for (int64_t i = 0; i < N; i++) {
		double s = 0;
		for (int64_t t = 0; t < D; t++) {
			s += (double)x[i * D + t] * x[i * D + t];
		}
		for (int64_t t = 0; t < D; t++) {
			x[i * D + t] = (float)(x[i * D + t] / sqrt(s));
		}
	}
	p.spherical = 1;
	compare("spherical", x, N, D, K, &p, 1.0, 1e-4);
	free(x);
}

// Revival: 10 centres and 12 centroids, two of them started far from every row. They are never assigned, their
// mass decays, and every 5 steps the core (on the CPU, after a sync) splits a live cluster into each.
static void test_revival(void) {
	enum { N = 4000, D = 8, K = 12 };
	float *x = blobs(N, D, 10);
	float init[K * D];
	memcpy(init, x, sizeof(float) * 10 * D);
	for (int t = 0; t < 2 * D; t++) {
		init[10 * D + t] = t < D ? 1e4f : -1e4f;
	}
	emeans_params p;
	emeans_default_params(&p);
	p.init = init;
	p.batch_size = 256;
	p.nepochs = 2;
	result cpu, gpu;
	CHECK(fit(x, N, D, K, &p, &cpu) == EMEANS_OK, "%s", cpu.err);
	p.backend = emeans_gpu_backend();
	CHECK(fit(x, N, D, K, &p, &gpu) == EMEANS_OK, "%s", gpu.err);
	// Which cluster a centre gives up is a draw on the masses, which are float32 on the GPU; compare the objective.
	double o = fabs(gpu.obj[1] - cpu.obj[1]) / cpu.obj[1];
	CHECK(o < 0.05, "objective %.6g on the GPU, %.6g on the CPU", gpu.obj[1], cpu.obj[1]);
	CHECK(gpu.out.n_splits >= 2 && cpu.out.n_splits >= 2, "splits: %lld on the GPU, %lld on the CPU",
	      (long long)gpu.out.n_splits, (long long)cpu.out.n_splits);
	for (int q = 0; q < K * D; q++) {
		CHECK(fabsf(gpu.centroids[q]) < 1000.0f, "centroid coordinate %d is %g: not revived", q, gpu.centroids[q]);
	}
	printf("  %-28s objective %.3g  splits %lld (CPU %lld)\n", "revival", o, (long long)gpu.out.n_splits,
	       (long long)cpu.out.n_splits);
	release(&cpu);
	release(&gpu);
	free(x);
}

// A larger shape of uniform noise: no cluster structure, so one float32 near-tie early sends the GPU's run down
// another path and the labels part ways; the objective still lands within 1%.
static void test_random(void) {
	enum { N = 20000, D = 64, K = 100 };
	float *x = malloc(sizeof(float) * N * D);
	emeans_rng rng;
	emeans_rng_seed(&rng, 7, 1);
	for (int q = 0; q < N * D; q++) {
		x[q] = (float)emeans_rng_open01(&rng);
	}
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 2;
	result cpu, gpu, again;
	CHECK(fit(x, N, D, K, &p, &cpu) == EMEANS_OK, "%s", cpu.err);
	p.backend = emeans_gpu_backend();
	CHECK(fit(x, N, D, K, &p, &gpu) == EMEANS_OK, "%s", gpu.err);
	CHECK(fit(x, N, D, K, &p, &again) == EMEANS_OK, "%s", again.err);
	double o = fabs(gpu.obj[1] - cpu.obj[1]) / cpu.obj[1];
	CHECK(o < 0.01, "objective %.8g on the GPU, %.8g on the CPU", gpu.obj[1], cpu.obj[1]);
	CHECK(memcmp(gpu.centroids, again.centroids, sizeof(float) * K * D) == 0 &&
	          memcmp(gpu.labels, again.labels, sizeof(int32_t) * N) == 0 && gpu.obj[1] == again.obj[1],
	      "two GPU runs give the same bits");
	printf("  %-28s labels %.4f  objective %.2g\n", "random 20000 x 64, k 100", agreement(gpu.labels, cpu.labels, N),
	       o);
	release(&cpu);
	release(&gpu);
	release(&again);
	free(x);
}

// Half a pass: the rows it skips keep label -1.
static void test_fractional(void) {
	enum { N = 3000, D = 4, K = 3 };
	float *x = blobs(N, D, K);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 0.5;
	p.init = x;
	p.backend = emeans_gpu_backend();
	result r;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_OK, "%s", r.err);
	int64_t unset = 0;
	for (int i = 0; i < N; i++) {
		unset += r.labels[i] == -1;
	}
	CHECK(unset == N / 2, "%lld rows without a label, expected %d", (long long)unset, N / 2);
	release(&r);
	free(x);
}

// A stream on the GPU (its rows copied in each step) against the same stream on the CPU.
static int stream(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, float *c, double *obj,
                  char *err) {
	emeans_output out = {c, NULL, obj, 0, {0}};
	emeans_stream *st;
	int rc = emeans_stream_begin(n, d, k, p, &out, &st, err);
	while (rc == EMEANS_OK && emeans_stream_wanted(st) >= 0) {
		int64_t m = emeans_stream_wanted(st);
		for (int64_t start = 0; rc == EMEANS_OK && start < m; start += 500) {
			rc = emeans_stream_add(st, x + start * d, m - start < 500 ? m - start : 500, err);
		}
		rc = rc == EMEANS_OK ? emeans_stream_end_pass(st, err) : rc;
	}
	rc = rc == EMEANS_OK ? emeans_stream_finish(st, NULL, err) : rc;
	emeans_stream_free(st);
	return rc;
}

static void test_stream(void) {
	enum { N = 6000, D = 16, K = 12 };
	float *x = blobs(N, D, K);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 2;
	p.batch_size = 1024;
	p.init = x;
	float cc[K * D], gc[K * D];
	double co[4], go[4];
	char err[EMEANS_ERR_LEN];
	CHECK(stream(x, N, D, K, &p, cc, co, err) == EMEANS_OK, "cpu: %s", err);
	p.backend = emeans_gpu_backend();
	CHECK(stream(x, N, D, K, &p, gc, go, err) == EMEANS_OK, "gpu: %s", err);
	CHECK(max_rel(gc, cc, K * D) < 1e-4, "centroids differ by %.3g", max_rel(gc, cc, K * D));
	CHECK(fabs(go[1] - co[1]) / co[1] < 1e-4, "objective %.8g, %.8g", go[1], co[1]);
	printf("  %-28s centroids %.2g\n", "stream", max_rel(gc, cc, K * D));
	free(x);
}

// backend_min_work: a step below it runs on the CPU, so the result is the CPU's bits.
static void test_min_work(void) {
	enum { N = 3000, D = 4, K = 3 };
	float *x = blobs(N, D, K);
	emeans_params p;
	emeans_default_params(&p);
	p.init = x;
	result cpu, small;
	CHECK(fit(x, N, D, K, &p, &cpu) == EMEANS_OK, "%s", cpu.err);
	p.backend = emeans_gpu_backend();
	p.backend_min_work = EMEANS_GPU_MIN_WORK; // B x 3 x 4 is far below it
	CHECK(fit(x, N, D, K, &p, &small) == EMEANS_OK, "%s", small.err);
	CHECK(memcmp(cpu.centroids, small.centroids, sizeof(float) * K * D) == 0 && cpu.obj[4] == small.obj[4],
	      "below the threshold the CPU runs");
	release(&cpu);
	release(&small);
	free(x);
}

static void test_shape_limits(void) {
	const emeans_backend *be = emeans_gpu_backend();
	float c[2] = {0, 0};
	double mass[1] = {1};
	emeans_backend_state st = {c, 1LL << 33, 2, 1, 1024, 0, 1, c, mass, NULL, mass, NULL, NULL};
	void *h = NULL;
	char err[EMEANS_ERR_LEN];
	CHECK(be->begin(be->ctx, &st, &h, err) == EMEANS_INVALID && strstr(err, "2^32"), "%s", err);
	char name[128];
	emeans_gpu_name(name, sizeof(name));
	CHECK(strlen(name) > 0 && strcmp(name, "none") != 0, "device %s", name);
}

int main(void) {
	char name[128];
	emeans_gpu_name(name, sizeof(name));
	if (!emeans_gpu_backend()) {
		printf("test_gpu: no GPU backend (%s); skipped\n", name);
		return 0;
	}
	printf("test_gpu on %s\n", name);
	test_blobs();
	test_revival();
	test_random();
	test_fractional();
	test_stream();
	test_min_work();
	test_shape_limits();
	if (failures) {
		fprintf(stderr, "%d checks failed\n", failures);
		return 1;
	}
	printf("test_gpu: all checks passed\n");
	return 0;
}
