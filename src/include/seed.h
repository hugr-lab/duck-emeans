#pragma once

// k-means|| seeding (src/core/seed.c; Bahmani et al. 2012, "Scalable K-Means++"): a few passes over the rows, where
// k-means++ may take one per centroid. Shared by emeans_fit and emeans_fit_external, which must draw the same seeds.

#include "emeans.h"

#include <stdint.h>

// The rows come in chunks of this many, the same ones whatever holds them: the float32 kernel may break a near-tie
// differently for other groups of rows.
#define EMEANS_SEED_CHUNK 256

typedef struct {
	int64_t n, d, k;
	const emeans_params *p; // seed, threads, parallel, interrupted and allocator
	double *min_dist;       // n, for the seeding to use: each row's squared distance to its nearest candidate
	int32_t *nearest;       // n, for the seeding to use: that candidate
	// Rows [lo, lo + count), count <= EMEANS_SEED_CHUNK, d floats each: in buf (room for a chunk) or in place, valid
	// until the next call with the same buf. Called on several threads. NULL with a message in err on failure.
	const float *(*rows)(void *ctx, int64_t lo, int64_t count, float *buf, char *err);
	void *ctx;
} emeans_seed_input;

// k x d seeds into c. Returns an EMEANS_* code, with a message in err. They do not depend on the number of threads.
int emeans_seed_parallel(const emeans_seed_input *in, float *c, char *err);

#define EMEANS_SEED_ROUNDS 5 // passes over the rows after the first one

// The bytes emeans_seed_parallel takes besides min_dist and nearest.
double emeans_seed_bytes(int64_t n, int64_t d, int64_t k, int threads);

#define EMEANS_SEED_PARALLEL_MIN_BYTES 1073741824.0 // the default min_bytes of emeans_choose_seeding: 1 GB

// The method for n x d rows: EMEANS_SEED_PARALLEL for many vectors, where it spares reads from disk, else
// EMEANS_SEED_PLUS_PLUS. min_bytes is the least size of the rows as float32, n x d x 4, for the former; it also takes
// d >= 128 and k >= 64. Only the sizes count: the result of a fit must not depend on the memory or threads there are.
emeans_seed_method emeans_choose_seeding(int64_t n, int64_t d, int64_t k, double min_bytes);

// fn on `parts` parts: on the caller's scheduler when p gives one, else on threads of our own; one part runs here.
void emeans_run_parts(const emeans_params *p, emeans_task_fn fn, void *arg, int parts);
