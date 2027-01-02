#include "seed.h"

#include "assign.h"
#include "emeans_alloc.h"
#include "external.h"
#include "parallel.h"
#include "rng.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// k-means||:
//
// 1. One row, drawn uniformly, is the first candidate.
// 2. In a round, every row is drawn on its own with probability k x its squared distance to the nearest candidate /
//    the sum of these distances, so about k rows join the candidates. One pass over the rows per round.
// 3. After the rounds a candidate weighs the number of rows nearest to it, and k-means++ over the weighted candidates,
//    which are in memory, gives the seeds.

#define INIT_STREAM 1       // the PCG stream of the initial-centroid draw, as in emeans.c
#define WORK_PER_THREAD 4e6 // as in emeans.c
#define CHECK_WORK 2e9      // rows x candidates x d per thread between two looks at p->interrupted
#define MAX_ROUNDS 20       // when a few far rows take all the weight, EMEANS_SEED_ROUNDS may give fewer than k

#define TAKEN (-1.0)         // the weight of a candidate that is a seed

// From these sizes on (docs/BENCHMARK.md, "k-means|| seeding").
#define PARALLEL_MIN_D 128
#define PARALLEL_MIN_K 64
#define PARALLEL_MIN_FLOATS 67108864.0 // n x d: 256 MB

emeans_seed_method emeans_choose_seeding(int64_t n, int64_t d, int64_t k) {
	int large = d >= PARALLEL_MIN_D && k >= PARALLEL_MIN_K && (double)n * (double)d >= PARALLEL_MIN_FLOATS;
	return large ? EMEANS_SEED_PARALLEL : EMEANS_SEED_PLUS_PLUS;
}

void emeans_run_parts(const emeans_params *p, emeans_task_fn fn, void *arg, int parts) {
	if (parts > 1 && p->parallel) {
		p->parallel(p->parallel_ctx, fn, arg, parts);
	} else if (parts > 1) {
		emeans_parallel_for(fn, arg, parts);
	} else {
		fn(arg, 0, 1);
	}
}

typedef struct {
	int rc;
	char err[EMEANS_ERR_LEN];
} part_result;

typedef struct {
	const emeans_seed_input *in;
	float *c; // the seeds
	char *err;
	void *block, *handle; // the one allocation the arrays below are carved from
	int64_t round_cap;    // the most candidates a round adds
	int64_t cap;          // the most candidates: the first one and EMEANS_SEED_ROUNDS full rounds
	int64_t count;        // the candidates so far
	float *cand;          // cap x d
	double *weight;       // cap: the rows nearest to each
	double *cand_dist;    // cap: k-means++ over the candidates, min_dist ...
	double *draw;         // ... times the weight
	double *gap;          // ... and seed_gap, k
	int32_t *cand_near;   // ... and nearest, cap
	int64_t *picks;       // round_cap: the rows a round drew
	emeans_kernel kernel; // over the candidates of the last round
	float *ct, *bias;     // its buffers, round_cap x d and round_cap
	part_result *results; // one per part
	char *part_block;     // per part: a chunk of rows, and the kernel's scratch
	int max_parts;
	int64_t from;         // the first candidate of the last round
	int64_t lo, hi;       // the chunks of rows being lowered
	emeans_rng rng;
} seeder;

static int min_int(double a, int b) {
	return a < (double)b ? (a < 1 ? 1 : (int)a) : b;
}

static int thread_count(int threads) {
	return min_int((double)threads, EMEANS_MAX_THREADS);
}

// Eight standard deviations above the k rows expected, so the cap does not bias the draws.
static int64_t round_capacity(int64_t n, int64_t k) {
	double most = ceil((double)k + 8 * sqrt((double)k) + 8);
	return most < (double)n ? (int64_t)most : n;
}

static double part_floats(int64_t d) {
	return (double)EMEANS_SEED_CHUNK * (double)d + (double)emeans_kernel_scratch(d);
}

double emeans_seed_bytes(int64_t n, int64_t d, int64_t k, int threads) {
	double round = (double)round_capacity(n, k), cap = 1 + EMEANS_SEED_ROUNDS * round, parts = thread_count(threads);
	return 8.0 * (3 * cap + (double)k + round) + parts * (double)sizeof(part_result) +
	       4.0 * (cap * (double)d + cap + round * (double)d + round + parts * part_floats(d));
}

static int check_stop(const seeder *s) {
	const emeans_params *p = s->in->p;
	if (p->interrupted && p->interrupted(p->interrupt_ctx)) {
		emeans_error(s->err, "interrupted");
		return EMEANS_INTERRUPTED;
	}
	return EMEANS_OK;
}

//===--------------------------------------------------------------------===//
// Memory
//===--------------------------------------------------------------------===//

static void *carve(char **cursor, int64_t count, size_t size) {
	void *p = *cursor;
	*cursor += (size_t)count * size;
	return p;
}

static char *take_block(seeder *s, double bytes) {
	const emeans_allocator *a = &s->in->p->allocator;
	if (bytes >= (double)(SIZE_MAX / 2)) {
		emeans_error(s->err, "out of memory");
		return NULL;
	}
	if (a->alloc) {
		return a->alloc(a->ctx, (size_t)bytes, &s->handle, s->err);
	}
	char *p = emeans_malloc((size_t)bytes);
	if (!p) {
		emeans_error(s->err, "out of memory");
	}
	return p;
}

// Ordered by alignment: 8 bytes, 4, and the messages.
static int seeder_open(seeder *s) {
	const emeans_seed_input *in = s->in;
	s->max_parts = thread_count(in->p->threads);
	s->round_cap = round_capacity(in->n, in->k);
	s->cap = 1 + EMEANS_SEED_ROUNDS * s->round_cap;
	char *cursor = take_block(s, emeans_seed_bytes(in->n, in->d, in->k, in->p->threads));
	s->block = cursor;
	if (!cursor) {
		return EMEANS_OOM;
	}
	s->weight = carve(&cursor, s->cap, sizeof(double));
	s->cand_dist = carve(&cursor, s->cap, sizeof(double));
	s->draw = carve(&cursor, s->cap, sizeof(double));
	s->gap = carve(&cursor, in->k, sizeof(double));
	s->picks = carve(&cursor, s->round_cap, sizeof(int64_t));
	s->cand = carve(&cursor, s->cap * in->d, sizeof(float));
	s->cand_near = carve(&cursor, s->cap, sizeof(int32_t));
	s->ct = carve(&cursor, s->round_cap * in->d, sizeof(float));
	s->bias = carve(&cursor, s->round_cap, sizeof(float));
	s->part_block = carve(&cursor, (int64_t)part_floats(in->d) * s->max_parts, sizeof(float));
	s->results = carve(&cursor, s->max_parts, sizeof(part_result));
	emeans_rng_seed(&s->rng, in->p->seed, INIT_STREAM);
	return EMEANS_OK;
}

static void seeder_close(seeder *s) {
	const emeans_allocator *a = &s->in->p->allocator;
	if (a->alloc && s->block) {
		a->release(a->ctx, s->handle);
	} else {
		free(s->block);
	}
}

//===--------------------------------------------------------------------===//
// The rounds
//===--------------------------------------------------------------------===//

// Lowers min_dist of a chunk of rows with the candidates of the last round. The kernel (float32) picks the nearest
// of them, and its distance is computed in double.
static int lower_chunk(const seeder *s, int64_t chunk, float *buf, char *err) {
	const emeans_seed_input *in = s->in;
	int64_t lo = chunk * EMEANS_SEED_CHUNK, count = in->n - lo < EMEANS_SEED_CHUNK ? in->n - lo : EMEANS_SEED_CHUNK;
	const float *x = in->rows(in->ctx, lo, count, buf, err);
	if (!x) {
		return EMEANS_OOM;
	}
	int64_t rows[EMEANS_SEED_CHUNK];
	int32_t label[EMEANS_SEED_CHUNK];
	for (int64_t i = 0; i < count; i++) {
		rows[i] = i;
	}
	emeans_kernel_nearest(&s->kernel, x, rows, count, label, buf + EMEANS_SEED_CHUNK * in->d);
	for (int64_t i = 0; i < count; i++) {
		int64_t c = s->from + label[i];
		double dist = emeans_sq_dist(x + i * in->d, s->cand + c * in->d, in->d);
		if (s->from == 0 || dist < in->min_dist[lo + i]) {
			in->min_dist[lo + i] = dist;
			in->nearest[lo + i] = (int32_t)c;
		}
	}
	return EMEANS_OK;
}

static void lower_part(void *arg, int part, int parts) {
	const seeder *s = arg;
	part_result *res = &s->results[part];
	float *buf = (float *)s->part_block + (int64_t)part_floats(s->in->d) * part;
	int64_t hi = s->lo + (s->hi - s->lo) * (part + 1) / parts;
	res->rc = EMEANS_OK;
	for (int64_t q = s->lo + (s->hi - s->lo) * part / parts; res->rc == EMEANS_OK && q < hi; q++) {
		res->rc = lower_chunk(s, q, buf, res->err);
	}
}

// The chunks [lo, hi), on several threads.
static int lower_slice(seeder *s, double chunk_work) {
	int parts = min_int(chunk_work * (double)(s->hi - s->lo) / WORK_PER_THREAD, s->max_parts);
	emeans_run_parts(s->in->p, lower_part, s, parts);
	for (int i = 0; i < parts; i++) {
		if (s->results[i].rc != EMEANS_OK) {
			snprintf(s->err, EMEANS_ERR_LEN, "%s", s->results[i].err);
			return s->results[i].rc;
		}
	}
	return EMEANS_OK;
}

// Lowers every row's distance with the candidates from s->from on. One pass over the rows.
static int lower_rows(seeder *s) {
	const emeans_seed_input *in = s->in;
	int64_t added = s->count - s->from;
	emeans_kernel_init(&s->kernel, s->ct, s->bias, added, in->d, 0);
	for (int64_t j = 0; j < added; j++) {
		emeans_kernel_set(&s->kernel, j, s->cand + (s->from + j) * in->d);
	}
	double chunk_work = (double)EMEANS_SEED_CHUNK * (double)added * (double)in->d;
	int64_t slice = s->max_parts * (int64_t)ceil(CHECK_WORK / chunk_work);
	int64_t chunks = (in->n + EMEANS_SEED_CHUNK - 1) / EMEANS_SEED_CHUNK;
	int rc = EMEANS_OK;
	for (s->lo = 0; rc == EMEANS_OK && s->lo < chunks; s->lo = s->hi) {
		s->hi = chunks - s->lo < slice ? chunks : s->lo + slice;
		rc = check_stop(s);
		rc = rc ? rc : lower_slice(s, chunk_work);
	}
	return rc;
}

static int add_candidate(seeder *s, int64_t row) {
	const float *x = s->in->rows(s->in->ctx, row, 1, (float *)s->part_block, s->err);
	if (!x) {
		return EMEANS_OOM;
	}
	memcpy(s->cand + s->count++ * s->in->d, x, (size_t)s->in->d * sizeof(float));
	return EMEANS_OK;
}

// The round's rows, drawn in row order on this thread so that they do not depend on the number of threads.
static int64_t draw_picks(seeder *s, double total) {
	const emeans_seed_input *in = s->in;
	int64_t room = s->cap - s->count < s->round_cap ? s->cap - s->count : s->round_cap;
	int64_t drawn = 0;
	for (int64_t i = 0; i < in->n && drawn < room; i++) {
		if (emeans_rng_open01(&s->rng) * total < (double)in->k * in->min_dist[i]) {
			s->picks[drawn++] = i;
		}
	}
	return drawn;
}

static int run_round(seeder *s, double total) {
	int64_t drawn = draw_picks(s, total);
	int rc = EMEANS_OK;
	s->from = s->count;
	for (int64_t q = 0; rc == EMEANS_OK && q < drawn; q++) {
		rc = add_candidate(s, s->picks[q]);
	}
	return rc || drawn == 0 ? rc : lower_rows(s);
}

static double sum_of(const double *v, int64_t count) {
	double total = 0;
	for (int64_t i = 0; i < count; i++) {
		total += v[i];
	}
	return total;
}

// Candidates until the rounds are over and there are k, or every row lies on one.
static int choose_candidates(seeder *s) {
	const emeans_seed_input *in = s->in;
	int rc = add_candidate(s, (int64_t)emeans_rng_below(&s->rng, (uint64_t)in->n));
	rc = rc ? rc : lower_rows(s);
	for (int round = 0; rc == EMEANS_OK && round < MAX_ROUNDS; round++) {
		double total = sum_of(in->min_dist, in->n);
		if (!(total > 0) || (round >= EMEANS_SEED_ROUNDS && s->count >= in->k)) {
			break;
		}
		rc = run_round(s, total);
	}
	return rc;
}

//===--------------------------------------------------------------------===//
// k-means++ over the candidates
//===--------------------------------------------------------------------===//

// Each candidate's weight. Rows drawn uniformly make up for candidates missing to k: they weigh nothing, so they are
// seeds only once every other candidate is one.
static int weigh(seeder *s) {
	const emeans_seed_input *in = s->in;
	memset(s->weight, 0, (size_t)s->cap * sizeof(double));
	for (int64_t i = 0; i < in->n; i++) {
		s->weight[in->nearest[i]]++;
	}
	int rc = EMEANS_OK;
	while (rc == EMEANS_OK && s->count < in->k) {
		rc = add_candidate(s, (int64_t)emeans_rng_below(&s->rng, (uint64_t)in->n));
	}
	return rc;
}

typedef struct {
	const emeans_seed_rows *rows;
	int64_t count;
} cand_task;

static void lower_cand_part(void *arg, int part, int parts) {
	const cand_task *t = arg;
	int64_t lo = t->count * part / parts;
	emeans_seed_lower(t->rows, lo, t->count * (part + 1) / parts - lo);
}

// Candidate `at` is seed j: the candidates' distances to the nearest seed.
static void take_seed(seeder *s, int64_t j, int64_t at) {
	int64_t d = s->in->d;
	memcpy(s->c + j * d, s->cand + at * d, (size_t)d * sizeof(float));
	s->weight[at] = TAKEN;
	for (int64_t m = 0; m < j; m++) {
		s->gap[m] = emeans_sq_dist(s->c + j * d, s->c + m * d, d);
	}
	emeans_seed_rows r = {s->cand, d, s->cand_dist, s->cand_near, s->gap, s->c + j * d, j};
	cand_task t = {&r, s->count};
	emeans_run_parts(s->in->p, lower_cand_part, &t,
	                 min_int((double)s->count * (double)d / WORK_PER_THREAD, s->max_parts));
}

// The q-th candidate that is not a seed.
static int64_t untaken(const seeder *s, int64_t q) {
	int64_t at = 0;
	while (s->weight[at] == TAKEN || q-- > 0) {
		at++;
	}
	return at;
}

// Candidate for seed j, drawn with its probability proportional to s->draw; when nothing weighs anything, uniformly
// from those that are not seeds yet.
static int64_t draw_candidate(seeder *s, int64_t j) {
	double total = sum_of(s->draw, s->count);
	if (!(total > 0)) {
		return untaken(s, (int64_t)emeans_rng_below(&s->rng, (uint64_t)(s->count - j)));
	}
	double target = emeans_rng_open01(&s->rng) * total;
	int64_t last = 0;
	int64_t at = emeans_seed_land(s->draw, s->count, 0, &target, &last);
	return at < 0 ? last : at;
}

static int reduce(seeder *s) {
	memcpy(s->draw, s->weight, (size_t)s->count * sizeof(double));
	int rc = EMEANS_OK;
	for (int64_t j = 0; rc == EMEANS_OK && j < s->in->k; j++) {
		take_seed(s, j, draw_candidate(s, j));
		for (int64_t i = 0; i < s->count; i++) {
			s->draw[i] = s->weight[i] == TAKEN ? 0 : s->weight[i] * s->cand_dist[i];
		}
		rc = check_stop(s);
	}
	return rc;
}

int emeans_seed_parallel(const emeans_seed_input *in, float *c, char *err) {
	seeder s = {.in = in, .c = c, .err = err};
	int rc = seeder_open(&s);
	rc = rc ? rc : choose_candidates(&s);
	rc = rc ? rc : weigh(&s);
	rc = rc ? rc : reduce(&s);
	seeder_close(&s);
	return rc;
}
