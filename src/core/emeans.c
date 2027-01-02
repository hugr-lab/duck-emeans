#include "emeans.h"

#include "assign.h"
#include "emeans_alloc.h"
#include "external.h"
#include "parallel.h"
#include "rng.h"
#include "seed.h"
#include "spatial.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INIT_MASS 1.52587890625e-05 // 2^-16: the mass every cluster starts with
#define REVIVE_EVERY 5              // steps between dead-cluster checks
#define SPLIT_EPSILON 1e-4f         // relative offset between the two halves of a split
#define INIT_STREAM 1               // PCG stream of the initial-centroid draw
#define PASS_STREAM 2               // ... of the pass permutations
#define REVIVE_STREAM 3             // ... of the donor sampling
#define WORK_PER_THREAD 4e6         // rows x k x d below which another thread costs more than it saves

typedef struct {
	double key;
	int32_t index;
} donor_key;

// Every buffer of one call, carved from one allocation (so out-of-memory has a single path).
typedef struct {
	void *block;
	void *handle;         // the allocator's, for release
	double *mass;         // N_j, k
	double *sum;          // s_j of the current batch, k x d
	double *pass_sum;     // sums of the closing pass, k x d
	double *batch_dist;   // B
	int64_t *count;       // n_j of the current batch, k
	int64_t *pass_count;  // counts of the closing pass, k
	int64_t *perm;        // the pass permutation, n; streaming: 0, 1, ..., B - 1
	double *min_dist;     // seeding: each row's squared distance to the nearest chosen centroid, n
	double *draw_sum;     // k-means++: the sum of min_dist over each chunk of EMEANS_DRAW_ROWS rows
	double *seed_gap;     // k-means++: squared distance from the newest centroid to each chosen before it, k
	int64_t *seed_order;  // k-means++ on points: the rows in kd order, n (min_dist stays by row)
	int64_t *seed_start;  // ... block b is seed_order[seed_start[b], seed_start[b + 1]), blocks + 1
	double *seed_max;     // ... the largest min_dist in each block
	float *seed_box;      // ... each block's bounding box: d lows, then d highs
	int64_t *seed_touched; // ... the chunks whose draw_sum is out of date, and a flag per chunk
	uint8_t *seed_dirty;
	float *rows;          // streaming: the rows of the batch being filled, B x d
	donor_key *keys;      // k
	int32_t *batch_label; // B
	int32_t *nearest;     // seeding: the chosen centroid (or candidate) each row is nearest to, n
	int32_t *targets;     // dead clusters at a revival, k
	float *unit;          // spherical: the centroid directions, k x d
	float *scratch;       // the kernel's scratch, one block per part of a batch (batch_parts), not per thread
	emeans_kernel kernel; // ct (d x k) and bias (k) of the assignment centroids
} workspace;

typedef struct {
	const float *x;
	int64_t n, d, k;
	uint32_t seed;
	int spherical;
	int threads;
	int64_t scratch_floats; // per part of a batch
	int64_t perm_len;       // rows in ws.perm: n, or B when streaming
	int64_t min_len;        // rows in ws.min_dist: n, or 0 when streaming
	int64_t nearest_len;    // rows in ws.nearest: n when seeding (k-means++ on blocks: 0), else 0
	int64_t seed_rows;      // rows in ws.seed_order: n for k-means++ on points (d <= 3), else 0
	int64_t seed_blocks;    // room for blocks in the seed_* arrays (0 when seed_rows is 0)
	int64_t row_floats;     // floats in ws.rows: 0, or B x d when streaming
	const emeans_params *params;
	int64_t rows_done;      // rows assigned so far, for the epoch of a frame
	emeans_recipe recipe;
	emeans_output *out;
	workspace ws;
	emeans_rng revive_rng;
	int64_t step;
	int stopped; // the caller's interrupted() said so
	const emeans_backend *be;
	void *bh;   // the backend's handle
	int failed; // the backend's EMEANS_* code, with its message in err
	char *err;
} run_state;

// Whether to stop: once the backend has failed, or the caller's callback has said so, without asking it again.
static int stopping(run_state *s) {
	const emeans_params *p = s->params;
	s->stopped = s->stopped || (p->interrupted && p->interrupted(p->interrupt_ctx));
	return s->stopped || s->failed;
}

// Keeps the first failure of a backend call.
static void backend_rc(run_state *s, int rc) {
	s->failed = s->failed ? s->failed : rc;
}

static void backend_sync(run_state *s) {
	if (!s->failed) {
		backend_rc(s, s->be->sync(s->bh, s->err));
	}
}

void emeans_default_params(emeans_params *p) {
	p->nepochs = 5.0;
	p->seed = 1234;
	p->law = EMEANS_LAW_AUTO;
	p->batch_size = 0;
	p->alpha0 = 0;
	p->unused_threshold = -1;
	p->init = NULL;
	p->seeding = EMEANS_SEED_RANDOM;
	p->max_work = 0;
	p->spherical = 0;
	p->threads = 1;
	p->constant_step = 0;
	p->on_frame = NULL;
	p->frame_ctx = NULL;
	p->frame_every = 0;
	p->allocator = (emeans_allocator) {NULL, NULL, NULL};
	p->interrupted = NULL;
	p->interrupt_ctx = NULL;
	p->parallel = NULL;
	p->parallel_ctx = NULL;
	p->backend = NULL;
	p->backend_min_work = 0;
}

//===--------------------------------------------------------------------===//
// Checks and the workspace
//===--------------------------------------------------------------------===//

static int resolve(run_state *s, const emeans_params *p, char *err) {
	if (emeans_resolve_recipe(s->n, s->k, s->d, p->nepochs, p->law, p->batch_size, p->alpha0, &s->recipe, err)) {
		return EMEANS_INVALID;
	}
	if (p->unused_threshold >= 0) {
		s->recipe.unused_threshold = p->unused_threshold;
	}
	return EMEANS_OK;
}

static int all_finite(const float *v, size_t count) {
	for (size_t i = 0; i < count; i++) {
		if (!isfinite(v[i])) {
			return 0;
		}
	}
	return 1;
}

static int check_input(const run_state *s, const emeans_params *p, char *err) {
	if (s->k > INT32_MAX) {
		return emeans_error(err, "k must be below 2^31");
	}
	if (s->x && !all_finite(s->x, (size_t)(s->n * s->d))) { // a stream checks its rows as they come
		return emeans_error(err, "x contains NaN or infinity");
	}
	if (p->init && !all_finite(p->init, (size_t)(s->k * s->d))) {
		return emeans_error(err, "init contains NaN or infinity");
	}
	return EMEANS_OK;
}

// Passes of n x k x d work that choosing the centroids takes.
static double seeding_passes(const emeans_params *p) {
	if (p->init || p->seeding == EMEANS_SEED_RANDOM) {
		return 0;
	}
	return p->seeding == EMEANS_SEED_PARALLEL ? EMEANS_SEED_ROUNDS : 1;
}

static int check_budget(const run_state *s, const emeans_params *p, char *err) {
	double rows = emeans_total_rows(s->n, p->nepochs) + seeding_passes(p) * (double)s->n;
	double work = rows * (double)s->k * (double)s->d;
	if (p->max_work > 0 && work > p->max_work) {
		snprintf(err, EMEANS_ERR_LEN, "work limit exceeded: rows x k x d over all passes is %.4g, the limit %.4g",
		         work, p->max_work);
		return EMEANS_BUDGET_EXCEEDED;
	}
	return EMEANS_OK;
}

static int prepare(run_state *s, const emeans_params *p, char *err) {
	int rc = resolve(s, p, err);
	if (rc == EMEANS_OK) {
		rc = check_input(s, p, err);
	}
	if (rc == EMEANS_OK) {
		rc = check_budget(s, p, err);
	}
	return rc;
}

static int batch_parts(const run_state *s, int64_t count);

// Ordered by alignment: 8-byte arrays, the 16-byte keys, then the 4-byte arrays. The kernel's scratch is one block
// per part a batch of b rows splits into (assign_part), not per thread: a small fit, one of many in a GROUP BY,
// would otherwise zero emeans_threads blocks it never touches.
static double workspace_bytes(const run_state *s, int64_t b) {
	double k = (double)s->k, kd = k * (double)s->d;
	double scratch = (double)batch_parts(s, b) * (double)s->scratch_floats;
	double per_row = 8.0 * ((double)s->perm_len + (double)s->min_len + (double)s->seed_rows) + 4.0 * (double)s->nearest_len;
	double chunks = (double)emeans_draw_chunks(s->min_len), seed_chunks = (double)emeans_draw_chunks(s->seed_rows);
	per_row += 8.0 * chunks + 9.0 * seed_chunks;
	double blocks = (double)s->seed_blocks, per_block = 8.0 * (2.0 * blocks + (s->seed_rows ? 1.0 : 0.0));
	return 8.0 * (2.0 * kd + 2.0 * k + (double)b) + 8.0 * 2.0 * k + per_row + per_block + (double)sizeof(donor_key) * k +
	       4.0 * ((double)b + k) + 4.0 * (2.0 * kd + scratch + (double)s->row_floats) + 4.0 * (kd + k) +
	       4.0 * 2.0 * (double)s->d * blocks;
}

static void *carve(char **cursor, int64_t count, size_t size) {
	void *p = *cursor;
	*cursor += (size_t)count * size;
	return p;
}

// The workspace's one allocation, zeroed: from params->allocator when it has one, else calloc.
static char *workspace_block(run_state *s, double bytes, char *err) {
	const emeans_allocator *a = &s->params->allocator;
	if (bytes >= (double)(SIZE_MAX / 2)) {
		emeans_error(err, "out of memory");
		return NULL;
	}
	if (!a->alloc) {
		char *p = emeans_calloc(1, (size_t)bytes);
		if (!p) {
			emeans_error(err, "out of memory");
		}
		return p;
	}
	char *p = a->alloc(a->ctx, (size_t)bytes, &s->ws.handle, err);
	return p ? memset(p, 0, (size_t)bytes) : NULL;
}

static void workspace_free(run_state *s) {
	const emeans_allocator *a = &s->params->allocator;
	if (a->alloc) {
		a->release(a->ctx, s->ws.handle);
	} else {
		free(s->ws.block);
	}
}

static int workspace_alloc(run_state *s, int64_t b, char *err) {
	workspace *ws = &s->ws;
	int64_t d = s->d, k = s->k;
	char *cursor = workspace_block(s, workspace_bytes(s, b), err);
	ws->block = cursor;
	if (!cursor) {
		return 1;
	}
	ws->mass = carve(&cursor, k, sizeof(double));
	ws->sum = carve(&cursor, k * d, sizeof(double));
	ws->pass_sum = carve(&cursor, k * d, sizeof(double));
	ws->batch_dist = carve(&cursor, b, sizeof(double));
	ws->count = carve(&cursor, k, sizeof(int64_t));
	ws->pass_count = carve(&cursor, k, sizeof(int64_t));
	ws->perm = carve(&cursor, s->perm_len, sizeof(int64_t));
	ws->min_dist = carve(&cursor, s->min_len, sizeof(double));
	ws->draw_sum = carve(&cursor, emeans_draw_chunks(s->min_len), sizeof(double));
	ws->seed_gap = carve(&cursor, k, sizeof(double));
	ws->seed_order = carve(&cursor, s->seed_rows, sizeof(int64_t));
	ws->seed_start = carve(&cursor, s->seed_rows ? s->seed_blocks + 1 : 0, sizeof(int64_t));
	ws->seed_max = carve(&cursor, s->seed_blocks, sizeof(double));
	ws->seed_touched = carve(&cursor, emeans_draw_chunks(s->seed_rows), sizeof(int64_t));
	ws->keys = carve(&cursor, k, sizeof(donor_key));
	ws->batch_label = carve(&cursor, b, sizeof(int32_t));
	ws->nearest = carve(&cursor, s->nearest_len, sizeof(int32_t));
	ws->targets = carve(&cursor, k, sizeof(int32_t));
	ws->unit = carve(&cursor, k * d, sizeof(float));
	ws->scratch = carve(&cursor, batch_parts(s, b) * s->scratch_floats, sizeof(float));
	ws->rows = carve(&cursor, s->row_floats, sizeof(float));
	float *ct = carve(&cursor, k * d, sizeof(float));
	float *bias = carve(&cursor, k, sizeof(float));
	ws->seed_box = carve(&cursor, 2 * d * s->seed_blocks, sizeof(float));
	ws->seed_dirty = carve(&cursor, emeans_draw_chunks(s->seed_rows), sizeof(uint8_t));
	emeans_kernel_init(&ws->kernel, ct, bias, k, d, s->spherical);
	return 0;
}

//===--------------------------------------------------------------------===//
// One batch: assign, accumulate, EMA update
//===--------------------------------------------------------------------===//

// The kernel's copy of centroid j: the centroid itself, or (spherical) its direction.
static void refresh(run_state *s, int64_t j) {
	const float *c = s->out->centroids + j * s->d;
	if (s->spherical) {
		float *u = s->ws.unit + j * s->d;
		emeans_normalize(c, u, s->d);
		c = u;
	}
	emeans_kernel_set(&s->ws.kernel, j, c);
}

typedef struct {
	run_state *s;
	const int64_t *rows;
	int64_t count;
} batch_task;

// Labels from the kernel for rows [lo, hi) of the batch; each distance recomputed exactly for the centroid
// chosen. Ranges are disjoint, and the kernel and centroids are only read, so parts can run concurrently.
static void assign_part(void *arg, int part, int parts) {
	const batch_task *t = arg;
	run_state *s = t->s;
	workspace *ws = &s->ws;
	int64_t lo = t->count * part / parts, hi = t->count * (part + 1) / parts;
	emeans_kernel_nearest(&ws->kernel, s->x, t->rows + lo, hi - lo, ws->batch_label + lo,
	                      ws->scratch + part * s->scratch_floats);
	for (int64_t i = lo; i < hi; i++) {
		const float *row = s->x + t->rows[i] * s->d;
		int64_t j = ws->batch_label[i];
		ws->batch_dist[i] = s->spherical ? 2.0 - 2.0 * emeans_dot(row, ws->unit + j * s->d, s->d)
		                                 : emeans_sq_dist(row, s->out->centroids + j * s->d, s->d);
	}
}

// As many threads as `work` (multiply-adds) calls for: at least WORK_PER_THREAD each, and at most s->threads.
static int parts_for(const run_state *s, double work) {
	double by_work = work / WORK_PER_THREAD;
	return by_work < (double)s->threads ? (by_work < 1 ? 1 : (int)by_work) : s->threads;
}

// A batch: count rows against k centroids.
static int batch_parts(const run_state *s, int64_t count) {
	return parts_for(s, (double)count * (double)s->k * (double)s->d);
}

static void run_parts(const run_state *s, emeans_task_fn fn, void *arg, int parts) {
	emeans_run_parts(s->params, fn, arg, parts);
}

static void assign_batch(run_state *s, const int64_t *rows, int64_t count) {
	batch_task t = {s, rows, count};
	run_parts(s, assign_part, &t, batch_parts(s, count));
}

static void add_row(double *sum, const float *row, int64_t d) {
	for (int64_t t = 0; t < d; t++) {
		sum[t] += (double)row[t];
	}
}

// The batch objective, in row order.
static double batch_obj(const double *dist, int64_t count) {
	double obj = 0;
	for (int64_t i = 0; i < count; i++) {
		obj += dist[i];
	}
	return obj;
}

// In the closing pass: each row's label.
static void record_labels(run_state *s, const int64_t *rows, int64_t count) {
	for (int64_t i = 0; s->out->labels && i < count; i++) {
		s->out->labels[rows[i]] = s->ws.batch_label[i];
	}
}

// n_j and s_j for clusters [lo, hi), adding the batch's rows in row order, as one thread would.
static void sum_clusters(run_state *s, const int64_t *rows, int64_t count, int64_t lo, int64_t hi) {
	workspace *ws = &s->ws;
	for (int64_t i = 0; i < count; i++) {
		int64_t j = ws->batch_label[i];
		if (j >= lo && j < hi) {
			ws->count[j]++;
			add_row(ws->sum + j * s->d, s->x + rows[i] * s->d, s->d);
		}
	}
}

// In the closing pass: cluster j's batch sum and count into those the closing means are taken from.
static void record_closing(workspace *ws, int64_t j, int64_t d) {
	ws->pass_count[j] += ws->count[j];
	for (int64_t u = 0; u < d; u++) {
		ws->pass_sum[j * d + u] += ws->sum[j * d + u];
	}
}

// c <- (1 - w) c + w * mean, and the batch sum back to zero. With w = 1 (alpha = 1) c is the mean exactly.
static void move_centroid(float *c, double *sum, int64_t d, double w, double n) {
	for (int64_t t = 0; t < d; t++) {
		c[t] = (float)((1.0 - w) * (double)c[t] + w * (sum[t] / n));
		sum[t] = 0;
	}
}

// N_j <- (1 - alpha) N_j; if cluster j is in the batch also N_j += alpha n_j, and the centroid moves by
// alpha n_j / N_j towards the batch mean.
static void update_cluster(run_state *s, int64_t j, double alpha) {
	workspace *ws = &s->ws;
	ws->mass[j] *= 1.0 - alpha;
	if (ws->count[j] == 0) {
		return;
	}
	double nj = (double)ws->count[j];
	ws->mass[j] += alpha * nj;
	move_centroid(s->out->centroids + j * s->d, ws->sum + j * s->d, s->d, alpha * nj / ws->mass[j], nj);
	refresh(s, j);
	ws->count[j] = 0;
}

typedef struct {
	run_state *s;
	const int64_t *rows;
	int64_t count;
	double alpha;
	int closing;
} step_task;

// The step after the labels for clusters [lo, hi): sums, closing records and the EMA update. A part writes
// only its own clusters' counts, sums, masses, centroids and kernel columns, so parts can run concurrently,
// and each cluster's arithmetic is in the order of the single-threaded step.
static void step_part(void *arg, int part, int parts) {
	const step_task *t = arg;
	run_state *s = t->s;
	int64_t lo = s->k * part / parts, hi = s->k * (part + 1) / parts;
	sum_clusters(s, t->rows, t->count, lo, hi);
	for (int64_t j = lo; j < hi; j++) {
		if (t->closing && s->ws.count[j] > 0) {
			record_closing(&s->ws, j, s->d);
		}
		update_cluster(s, j, t->alpha);
	}
}

// As many parts as the batch's assignment has, and at most one per cluster.
static int step_parts(const run_state *s, int64_t count) {
	int parts = batch_parts(s, count);
	return (int64_t)parts > s->k ? (int)s->k : parts;
}

//===--------------------------------------------------------------------===//
// The built-in backend: its handle is the run state
//===--------------------------------------------------------------------===//

static int cpu_begin(void *ctx, const emeans_backend_state *state, void **handle, char *err) {
	(void)ctx, (void)err;
	*handle = state->core;
	return EMEANS_OK;
}

static int cpu_step(void *handle, const int64_t *rows, int64_t count, double alpha, int closing, double *obj,
                    char *err) {
	(void)err;
	run_state *s = handle;
	assign_batch(s, rows, count);
	*obj += batch_obj(s->ws.batch_dist, count);
	if (closing) {
		record_labels(s, rows, count);
	}
	step_task t = {s, rows, count, alpha, closing};
	run_parts(s, step_part, &t, step_parts(s, count));
	return EMEANS_OK;
}

static int cpu_sync(void *handle, char *err) {
	(void)handle, (void)err;
	return EMEANS_OK;
}

static void cpu_changed(void *handle, int64_t j) {
	refresh(handle, j);
}

static void cpu_end(void *handle) {
	(void)handle;
}

static const emeans_backend cpu_backend = {cpu_begin, cpu_step, cpu_sync, cpu_changed, cpu_end, NULL};

const emeans_backend *emeans_cpu_backend(void) {
	return &cpu_backend;
}

// params.backend, unless a step has less work than params.backend_min_work.
static const emeans_backend *pick_backend(const run_state *s) {
	const emeans_params *p = s->params;
	double work = (double)s->recipe.batch_size * (double)s->k * (double)s->d;
	return p->backend && work >= p->backend_min_work ? p->backend : &cpu_backend;
}

static int backend_begin(run_state *s) {
	emeans_backend_state st = {s->x,
	                           s->n,
	                           s->d,
	                           s->k,
	                           s->recipe.batch_size,
	                           s->spherical,
	                           s->row_floats == 0,
	                           s->out->centroids,
	                           s->ws.mass,
	                           s->out->labels,
	                           s->ws.pass_sum,
	                           s->ws.pass_count,
	                           s};
	s->be = pick_backend(s);
	return s->be->begin(s->be->ctx, &st, &s->bh, s->err);
}

//===--------------------------------------------------------------------===//
// Revival: a cluster whose mass fell below tau times the mean mass takes half of a live one
//===--------------------------------------------------------------------===//

static double total_mass(const double *mass, int64_t k) {
	double total = 0;
	for (int64_t j = 0; j < k; j++) {
		total += mass[j];
	}
	return total;
}

// The dead clusters, in index order.
static int64_t collect_targets(run_state *s, double thresh) {
	int64_t n = 0;
	for (int64_t j = 0; j < s->k; j++) {
		if (s->ws.mass[j] < thresh) {
			s->ws.targets[n++] = (int32_t)j;
		}
	}
	return n;
}

static int by_key_descending(const void *a, const void *b) {
	const donor_key *x = a;
	const donor_key *y = b;
	if (x->key != y->key) {
		return x->key > y->key ? -1 : 1;
	}
	return x->index - y->index;
}

// The live clusters, ordered by a Gumbel key log N_j - log(-log u): sorting by it draws donors without
// replacement with probability proportional to their mass.
static int64_t collect_donors(run_state *s, double thresh) {
	int64_t n = 0;
	for (int64_t j = 0; j < s->k; j++) {
		double mass = s->ws.mass[j];
		if (mass >= thresh && mass > 0) {
			double u = emeans_rng_open01(&s->revive_rng);
			s->ws.keys[n].key = log(mass) - log(-log(u));
			s->ws.keys[n++].index = (int32_t)j;
		}
	}
	qsort(s->ws.keys, (size_t)n, sizeof(donor_key), by_key_descending);
	return n;
}

// The donor keeps half its mass and moves by -eps (relative), the dead cluster gets the other half at
// +eps; the sign alternates by pair. If the two still coincide in coordinate 0, the child moves one ULP.
static void split(run_state *s, int64_t src, int64_t dst, int64_t pair) {
	double *mass = s->ws.mass;
	mass[src] /= 2;
	mass[dst] = mass[src];
	float sign = pair % 2 == 0 ? 1.0f : -1.0f;
	float *cs = s->out->centroids + src * s->d;
	float *ct = s->out->centroids + dst * s->d;
	for (int64_t t = 0; t < s->d; t++) {
		float v = cs[t];
		cs[t] = v * (1.0f - SPLIT_EPSILON * sign);
		ct[t] = v * (1.0f + SPLIT_EPSILON * sign);
	}
	if (cs[0] == ct[0]) {
		ct[0] = nextafterf(ct[0], INFINITY);
	}
	s->be->changed(s->bh, src);
	s->be->changed(s->bh, dst);
}

static void revive(run_state *s) {
	double tau = s->recipe.unused_threshold;
	if (!(tau > 0)) {
		return;
	}
	backend_sync(s);
	if (s->failed) {
		return;
	}
	double thresh = tau * total_mass(s->ws.mass, s->k) / (double)s->k;
	int64_t n_targets = collect_targets(s, thresh);
	if (n_targets == 0) {
		return;
	}
	int64_t n_donors = collect_donors(s, thresh);
	int64_t pairs = n_targets < n_donors ? n_targets : n_donors;
	for (int64_t i = 0; i < pairs; i++) {
		split(s, s->ws.keys[i].index, s->ws.targets[i], i);
	}
	s->out->n_splits += pairs;
}

//===--------------------------------------------------------------------===//
// Passes
//===--------------------------------------------------------------------===//

static void emit_frame(run_state *s, int final) {
	const emeans_params *p = s->params;
	if (!final) { // the final frame shows the closing means, which a sync would overwrite with the backend's
		backend_sync(s);
	}
	if (p->on_frame && !s->failed) {
		emeans_frame f = {(double)s->rows_done / (double)s->n, s->step, s->out->centroids, final};
		p->on_frame(p->frame_ctx, &f);
	}
}

static double step_alpha(const run_state *s) {
	return s->params->constant_step ? s->recipe.alpha0
	                                : emeans_scheduled_alpha(s->recipe.alpha0, s->step, s->recipe.total_steps);
}

// One step through the backend; its objective is added to *obj by the next sync.
static void run_batch(run_state *s, const int64_t *rows, int64_t count, int closing, double *obj) {
	backend_rc(s, s->be->step(s->bh, rows, count, step_alpha(s), closing, obj, s->err));
	if ((s->step + 1) % REVIVE_EVERY == 0) {
		revive(s);
	}
	s->step++;
	s->rows_done += count;
	if (s->params->frame_every > 0 && s->step % s->params->frame_every == 0) {
		emit_frame(s, 0);
	}
}

static void run_pass(run_state *s, int64_t pass, int64_t rows, int closing) {
	emeans_rng rng;
	emeans_rng_seed(&rng, emeans_epoch_seed(s->seed, pass), PASS_STREAM);
	emeans_shuffle_prefix(&rng, s->ws.perm, s->n, rows);
	int64_t b = s->recipe.batch_size;
	s->out->obj[pass] = 0;
	for (int64_t start = 0; start < rows && !stopping(s); start += b) {
		run_batch(s, s->ws.perm + start, rows - start < b ? rows - start : b, closing, &s->out->obj[pass]);
	}
}

//===--------------------------------------------------------------------===//
// Initial centroids
//===--------------------------------------------------------------------===//

static void copy_row(run_state *s, int64_t j, int64_t row) {
	memcpy(s->out->centroids + j * s->d, s->x + row * s->d, (size_t)s->d * sizeof(float));
}

// Rows per chunk of a seeding part: the rows that may come closer are gathered, through buffers on the stack.
#define SEED_CHUNK 256

// A row can only come closer to centroid j than to its nearest chosen centroid m if
// |c_j - c_m| < 2 |x - c_m| (triangle inequality), that is seed_gap[m] < 4 min_dist. The margin covers the
// rounding of both sides (relative 1e-14 at most for these double sums), so a row passed over is one whose
// distance, computed, would not have been smaller: the seeds are those of computing every row.
#define SEED_MARGIN (1.0 + 1e-6)

static int may_come_closer(const emeans_seed_rows *r, int64_t i) {
	return r->j == 0 || r->seed_gap[r->nearest[i]] < 4.0 * SEED_MARGIN * r->min_dist[i];
}

int emeans_seed_reaches(const emeans_seed_rows *r, int64_t lo, int64_t count) {
	for (int64_t i = lo; i < lo + count; i++) {
		if (may_come_closer(r, i)) {
			return 1;
		}
	}
	return 0;
}

// At most SEED_CHUNK rows.
static void seed_chunk(const emeans_seed_rows *r, int64_t lo, int64_t count) {
	int64_t rows[SEED_CHUNK];
	double dist[SEED_CHUNK];
	int64_t m = 0;
	for (int64_t i = lo; i < lo + count; i++) {
		rows[m] = i;
		m += may_come_closer(r, i);
	}
	emeans_sq_dist_gather(r->x, r->d, rows, m, r->centroid, dist);
	for (int64_t q = 0; q < m; q++) {
		int64_t i = rows[q];
		if (r->j == 0 || dist[q] < r->min_dist[i]) {
			r->min_dist[i] = dist[q];
			r->nearest[i] = (int32_t)r->j;
		}
	}
}

void emeans_seed_lower(const emeans_seed_rows *r, int64_t lo, int64_t count) {
	for (int64_t done = 0; done < count; done += SEED_CHUNK) {
		seed_chunk(r, lo + done, count - done < SEED_CHUNK ? count - done : SEED_CHUNK);
	}
}

typedef struct {
	run_state *s;
	int64_t j; // the centroid just chosen
} seed_task;

int64_t emeans_draw_chunks(int64_t n) {
	return (n + EMEANS_DRAW_ROWS - 1) / EMEANS_DRAW_ROWS;
}

double emeans_draw_chunk_sum(const double *weights, int64_t count) {
	double sum = 0;
	for (int64_t i = 0; i < count; i++) {
		sum += weights[i];
	}
	return sum;
}

double emeans_draw_total(const double *chunk_sum, int64_t chunks) {
	return emeans_draw_chunk_sum(chunk_sum, chunks);
}

int64_t emeans_draw_chunk(const double *chunk_sum, int64_t chunks, double *target) {
	int64_t last = 0;
	for (int64_t c = 0; c < chunks; c++) {
		last = chunk_sum[c] > 0 ? c : last;
		if (*target <= chunk_sum[c] && chunk_sum[c] > 0) {
			return c;
		}
		*target -= chunk_sum[c];
	}
	*target = INFINITY;
	return last;
}

// draw_sum of chunk c from min_dist.
static void sum_chunk(const run_state *s, int64_t c) {
	int64_t lo = c * EMEANS_DRAW_ROWS, count = s->n - lo < EMEANS_DRAW_ROWS ? s->n - lo : EMEANS_DRAW_ROWS;
	s->ws.draw_sum[c] = emeans_draw_chunk_sum(s->ws.min_dist + lo, count);
}

// The part's rows, SEED_CHUNK at a time, then their chunks' sums while the rows are in cache. Parts take whole
// chunks of EMEANS_DRAW_ROWS and the rest is only read, so parts can run concurrently.
static void seed_part(void *arg, int part, int parts) {
	seed_task *t = arg;
	run_state *s = t->s;
	const emeans_seed_rows r = {s->x,           s->d, s->ws.min_dist, s->ws.nearest, s->ws.seed_gap,
	                            s->out->centroids + t->j * s->d, t->j};
	int64_t chunks = emeans_draw_chunks(s->n);
	int64_t hi = chunks * (part + 1) / parts * EMEANS_DRAW_ROWS;
	hi = hi < s->n ? hi : s->n;
	for (int64_t lo = chunks * part / parts * EMEANS_DRAW_ROWS; lo < hi; lo += SEED_CHUNK) {
		int64_t count = hi - lo < SEED_CHUNK ? hi - lo : SEED_CHUNK;
		seed_chunk(&r, lo, count);
		for (int64_t c = lo / EMEANS_DRAW_ROWS; c * EMEANS_DRAW_ROWS < lo + count; c++) {
			sum_chunk(s, c);
		}
	}
}

// The squared distances from centroid j to each centroid chosen before it.
static void seed_gaps(run_state *s, int64_t j) {
	const float *c = s->out->centroids;
	for (int64_t m = 0; m < j; m++) {
		s->ws.seed_gap[m] = emeans_sq_dist(c + j * s->d, c + m * s->d, s->d);
	}
}

// Lowers each row's distance to the nearest chosen centroid with centroid j; returns the new total. The
// distances and the chunks' sums are computed in parts, passing over rows that cannot come closer, and the total
// from the chunks' sums in order on this thread, so the draws do not depend on the number of threads.
static double update_min_dist(run_state *s, int64_t j) {
	seed_task t = {s, j};
	seed_gaps(s, j);
	int parts = parts_for(s, (double)s->n * (double)s->d);
	run_parts(s, seed_part, &t, parts);
	return emeans_draw_total(s->ws.draw_sum, emeans_draw_chunks(s->n));
}

int64_t emeans_seed_land(const double *weights, int64_t count, int64_t base, double *target, int64_t *last) {
	for (int64_t i = 0; i < count; i++) {
		*last = weights[i] > 0 ? base + i : *last;
		*target -= weights[i];
		if (*target <= 0 && weights[i] > 0) {
			return i;
		}
	}
	return -1;
}

// The row a draw lands on when rows are weighted by min_dist, through the chunks' sums (EMEANS_DRAW_ROWS); the
// last row with weight if rounding runs past the end. A total of 0 (every row on a centroid already) gives a uniform draw.
static int64_t weighted_row(run_state *s, emeans_rng *rng, double total) {
	if (!(total > 0)) {
		return (int64_t)emeans_rng_below(rng, (uint64_t)s->n);
	}
	double target = emeans_rng_open01(rng) * total;
	int64_t c = emeans_draw_chunk(s->ws.draw_sum, emeans_draw_chunks(s->n), &target), lo = c * EMEANS_DRAW_ROWS;
	int64_t last = lo, count = s->n - lo < EMEANS_DRAW_ROWS ? s->n - lo : EMEANS_DRAW_ROWS;
	int64_t row = emeans_seed_land(s->ws.min_dist + lo, count, lo, &target, &last);
	return row < 0 ? last : lo + row;
}

// k-means++ on points (d <= 3): the rows in blocks of a kd order (emeans_seed_blocks, spatial.h), so a new
// centroid only recomputes the rows of the blocks it can change, and the sums of the chunks those rows are in.
// min_dist is kept by row and the draw is the full pass's (weighted_row), so the seeds are the full pass's to the
// bit, as emeans_fit_external's are.
static emeans_seed_blocks seed_blocks(run_state *s) {
	return (emeans_seed_blocks) {.x = s->x,
	                             .n = s->n,
	                             .d = s->d,
	                             .order = s->ws.seed_order,
	                             .start = s->ws.seed_start,
	                             .min_dist = s->ws.min_dist,
	                             .max = s->ws.seed_max,
	                             .box = s->ws.seed_box,
	                             .chunk_rows = EMEANS_DRAW_ROWS,
	                             .dirty = s->ws.seed_dirty,
	                             .touched = s->ws.seed_touched,
	                             .interrupted = s->params->interrupted,
	                             .interrupt_ctx = s->params->interrupt_ctx};
}

static double seed_blocks_total(run_state *s, emeans_seed_blocks *sb, int64_t j) {
	emeans_seed_blocks_update(sb, s->out->centroids + j * s->d, j == 0);
	for (int64_t t = 0; t < sb->n_touched; t++) {
		sum_chunk(s, sb->touched[t]);
		sb->dirty[sb->touched[t]] = 0;
	}
	sb->n_touched = 0;
	return emeans_draw_total(s->ws.draw_sum, emeans_draw_chunks(s->n));
}

static void init_plus_plus_blocks(run_state *s, emeans_rng *rng) {
	emeans_seed_blocks sb = seed_blocks(s);
	emeans_seed_blocks_prepare(&sb);
	if (sb.stopped || stopping(s)) {
		s->stopped = 1;
		return;
	}
	copy_row(s, 0, (int64_t)emeans_rng_below(rng, (uint64_t)s->n));
	double total = seed_blocks_total(s, &sb, 0);
	for (int64_t j = 1; j < s->k && !stopping(s); j++) {
		copy_row(s, j, weighted_row(s, rng, total));
		total = seed_blocks_total(s, &sb, j);
	}
}

// k-means++ (Arthur and Vassilvitskii 2007): a uniform first centroid, then each next one drawn with
// probability proportional to its squared distance from the nearest centroid chosen so far. One pass
// over the rows per centroid, like a pass of the loop; on points, over the blocks that can change.
static void init_plus_plus(run_state *s, emeans_rng *rng) {
	if (s->seed_rows > 0) {
		init_plus_plus_blocks(s, rng);
		return;
	}
	copy_row(s, 0, (int64_t)emeans_rng_below(rng, (uint64_t)s->n));
	double total = update_min_dist(s, 0);
	for (int64_t j = 1; j < s->k && !stopping(s); j++) {
		copy_row(s, j, weighted_row(s, rng, total));
		total = update_min_dist(s, j);
	}
}

static const float *rows_in_place(void *ctx, int64_t lo, int64_t count, float *buf, char *err) {
	const run_state *s = ctx;
	(void)count;
	(void)buf;
	(void)err;
	return s->x + lo * s->d;
}

// k-means|| (seed.c).
static void init_parallel(run_state *s) {
	emeans_seed_input in = {s->n, s->d, s->k, s->params, s->ws.min_dist, s->ws.nearest, rows_in_place, s};
	int rc = emeans_seed_parallel(&in, s->out->centroids, s->err);
	s->stopped = rc == EMEANS_INTERRUPTED;
	backend_rc(s, rc); // ends the run, whatever the reason
}

static void init_centroids(run_state *s, const emeans_params *p) {
	if (p->init) {
		memcpy(s->out->centroids, p->init, (size_t)(s->k * s->d) * sizeof(float));
		return;
	}
	if (p->seeding == EMEANS_SEED_PARALLEL) {
		init_parallel(s);
		return;
	}
	emeans_rng rng;
	emeans_rng_seed(&rng, s->seed, INIT_STREAM);
	if (p->seeding == EMEANS_SEED_PLUS_PLUS) {
		init_plus_plus(s, &rng);
		return;
	}
	emeans_shuffle_prefix(&rng, s->ws.perm, s->n, s->k);
	for (int64_t j = 0; j < s->k; j++) {
		copy_row(s, j, s->ws.perm[j]);
	}
}

static void init_state(run_state *s) {
	s->ws.kernel.inner_product = s->spherical;
	for (int64_t j = 0; j < s->k; j++) {
		s->ws.mass[j] = INIT_MASS;
		if (s->spherical) {
			emeans_normalize(s->out->centroids + j * s->d, s->out->centroids + j * s->d, s->d);
		}
		refresh(s, j);
	}
	for (int64_t i = 0; s->out->labels && i < s->n; i++) {
		s->out->labels[i] = -1;
	}
	s->out->n_splits = 0;
	emeans_rng_seed(&s->revive_rng, s->seed, REVIVE_STREAM);
}

// Every centroid that was assigned rows in the closing pass becomes their exact mean; spherical centroids,
// assigned or not, then become directions.
static void close_centroids(run_state *s) {
	workspace *ws = &s->ws;
	for (int64_t j = 0; j < s->k; j++) {
		float *c = s->out->centroids + j * s->d;
		for (int64_t t = 0; ws->pass_count[j] > 0 && t < s->d; t++) {
			c[t] = (float)(ws->pass_sum[j * s->d + t] / (double)ws->pass_count[j]);
		}
		if (s->spherical) {
			emeans_normalize(c, c, s->d);
		}
	}
}

static void run_passes(run_state *s, const emeans_params *p) {
	emit_frame(s, 0);
	int64_t passes = s->recipe.n_passes;
	for (int64_t pass = 0; pass < passes && !stopping(s); pass++) {
		run_pass(s, pass, emeans_pass_rows(s->n, p->nepochs, pass), pass == passes - 1);
	}
	backend_sync(s);
	if (!s->stopped && !s->failed) {
		close_centroids(s);
		emit_frame(s, 1);
	}
}

static void run(run_state *s, const emeans_params *p) {
	init_centroids(s, p);
	if (s->failed) { // there are no centroids
		return;
	}
	init_state(s);
	backend_rc(s, backend_begin(s));
	if (!s->failed) {
		run_passes(s, p);
		s->be->end(s->bh);
	}
}

// The fit's result code: the backend's failure first, then an interrupt.
static int run_result(const run_state *s, char *err) {
	if (s->failed) {
		return s->failed;
	}
	if (s->stopped) {
		emeans_error(err, "interrupted");
		return EMEANS_INTERRUPTED;
	}
	return EMEANS_OK;
}

static int clamp_threads(int threads) {
	return threads < 1 ? 1 : (threads > EMEANS_MAX_THREADS ? EMEANS_MAX_THREADS : threads);
}

// Below this k the full pass is faster than ordering the rows into blocks first: on 1M 2-D points on one thread,
// 0.21 s against 0.28 s at k = 64 and 0.68 s against 0.43 s at k = 256 (VGSML, #38).
#define SEED_BLOCKS_MIN_K 128

// k-means++ runs on blocks for points (d <= 3) at k >= SEED_BLOCKS_MIN_K when it runs at all; the full pass's
// nearest array (the triangle-inequality skip, #39) is then not needed.
static void plan_seed_blocks(run_state *s, const emeans_params *p) {
	if (p->seeding == EMEANS_SEED_PLUS_PLUS && !p->init && s->d <= 3 && s->k >= SEED_BLOCKS_MIN_K) {
		s->seed_rows = s->n;
		s->seed_blocks = emeans_seed_blocks_room(s->n);
		s->nearest_len = 0;
	}
}

static run_state fit_state(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, emeans_output *out,
                           char *err) {
	return (run_state) {.x = x,
	                    .n = n,
	                    .d = d,
	                    .k = k,
	                    .seed = p->seed,
	                    .spherical = p->spherical != 0,
	                    .threads = clamp_threads(p->threads),
	                    .scratch_floats = emeans_kernel_scratch(d),
	                    .perm_len = n,
	                    .min_len = n,
	                    .nearest_len = seeding_passes(p) > 0 ? n : 0,
	                    .params = p,
	                    .out = out,
	                    .err = err};
}

int emeans_fit_plan(int64_t n, int64_t d, int64_t k, const emeans_params *p, emeans_recipe *recipe, double *workspace,
                    char *err) {
	run_state s = fit_state(NULL, n, d, k, p, NULL, err);
	int rc = prepare(&s, p, err);
	if (rc == EMEANS_OK) {
		plan_seed_blocks(&s, p);
		*recipe = s.recipe;
		*workspace = workspace_bytes(&s, s.recipe.batch_size);
		*workspace += !p->init && p->seeding == EMEANS_SEED_PARALLEL ? emeans_seed_bytes(n, d, k, p->threads) : 0;
	}
	return rc;
}

int emeans_fit(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, emeans_output *out,
               char *err) {
	if (!x || !p || !out) {
		return emeans_error(err, "x, params and output must not be NULL");
	}
	run_state s = fit_state(x, n, d, k, p, out, err);
	int rc = prepare(&s, p, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	plan_seed_blocks(&s, p);
	if (workspace_alloc(&s, s.recipe.batch_size, err)) {
		return EMEANS_OOM;
	}
	run(&s, p);
	workspace_free(&s);
	out->recipe = s.recipe;
	return run_result(&s, err);
}

//===--------------------------------------------------------------------===//
// Streaming: the same run, with the rows of each pass handed in by the caller in the pass's order
//===--------------------------------------------------------------------===//

struct emeans_stream {
	run_state s;
	emeans_params params; // a copy: s.params points here
	int64_t pass;         // the pass being fed; recipe.n_passes once all are done
	int64_t wanted;       // rows the pass still takes
	int64_t fill;         // rows in ws.rows
	double pass_obj;
	int begun;            // the backend has begun, so it must end
};

static int stream_check(const emeans_params *p, const emeans_output *out, char *err) {
	if (!p || !out || !out->centroids || !out->obj) {
		return emeans_error(err, "params, output, centroids and obj must not be NULL");
	}
	if (!p->init) {
		return emeans_error(err, "a stream needs its initial centroids in params.init");
	}
	return EMEANS_OK;
}

static void stream_start_pass(emeans_stream *st) {
	st->wanted = emeans_pass_rows(st->s.n, st->params.nepochs, st->pass);
	st->pass_obj = 0;
}

// The run state, the workspace (perm holding 0, 1, ..., B - 1, so a batch is the buffer's rows in order)
// and the start, as emeans_fit has them before its first pass.
static int stream_setup(emeans_stream *st, emeans_output *out, char *err) {
	run_state *s = &st->s;
	s->err = err;
	s->seed = st->params.seed;
	s->spherical = st->params.spherical != 0;
	s->threads = clamp_threads(st->params.threads);
	s->scratch_floats = emeans_kernel_scratch(s->d);
	s->params = &st->params;
	s->out = out;
	int rc = prepare(s, &st->params, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	int64_t b = s->recipe.batch_size;
	s->perm_len = b;
	s->row_floats = b * s->d;
	if (workspace_alloc(s, b, err)) {
		return EMEANS_OOM;
	}
	for (int64_t i = 0; i < b; i++) {
		s->ws.perm[i] = i;
	}
	s->x = s->ws.rows;
	init_centroids(s, &st->params);
	init_state(s);
	rc = backend_begin(s);
	if (rc != EMEANS_OK) {
		return rc;
	}
	st->begun = 1;
	emit_frame(s, 0);
	stream_start_pass(st);
	return s->failed;
}

int emeans_stream_begin(int64_t n, int64_t d, int64_t k, const emeans_params *p, emeans_output *out,
                        emeans_stream **stream, char *err) {
	*stream = NULL;
	int rc = stream_check(p, out, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	emeans_stream *st = emeans_calloc(1, sizeof(emeans_stream));
	if (!st) {
		emeans_error(err, "out of memory");
		return EMEANS_OOM;
	}
	st->params = *p;
	st->s.n = n;
	st->s.d = d;
	st->s.k = k;
	rc = stream_setup(st, out, err);
	if (rc != EMEANS_OK) {
		emeans_stream_free(st);
		return rc;
	}
	*stream = st;
	return EMEANS_OK;
}

int64_t emeans_stream_wanted(const emeans_stream *st) {
	return st->pass < st->s.recipe.n_passes ? st->wanted : -1;
}

int64_t emeans_stream_pass(const emeans_stream *st) {
	return st->pass;
}

const emeans_recipe *emeans_stream_recipe(const emeans_stream *st) {
	return &st->s.recipe;
}

// The step on the buffered rows, if there are any; the last pass is the closing one.
static int stream_step(emeans_stream *st, char *err) {
	run_state *s = &st->s;
	if (st->fill == 0) {
		return EMEANS_OK;
	}
	s->err = err;
	if (stopping(s)) {
		return run_result(s, err);
	}
	run_batch(s, s->ws.perm, st->fill, st->pass == s->recipe.n_passes - 1, &st->pass_obj);
	st->fill = 0;
	return s->failed;
}

// Copies up to `count` rows into the buffer, as many as fit and the pass still takes; returns how many.
static int64_t stream_copy(emeans_stream *st, const float *rows, int64_t count) {
	run_state *s = &st->s;
	int64_t room = s->recipe.batch_size - st->fill;
	int64_t take = count < room ? count : room;
	take = take < st->wanted ? take : st->wanted;
	memcpy(s->ws.rows + st->fill * s->d, rows, (size_t)(take * s->d) * sizeof(float));
	st->fill += take;
	st->wanted -= take;
	return take;
}

int emeans_stream_add(emeans_stream *st, const float *rows, int64_t count, char *err) {
	int64_t d = st->s.d;
	if (st->pass >= st->s.recipe.n_passes) {
		return emeans_error(err, "the stream has had all its passes");
	}
	if (count > 0 && !all_finite(rows, (size_t)(count * d))) {
		return emeans_error(err, "x contains NaN or infinity");
	}
	int rc = EMEANS_OK;
	while (rc == EMEANS_OK && count > 0 && st->wanted > 0) {
		int64_t taken = stream_copy(st, rows, count);
		rows += taken * d;
		count -= taken;
		rc = st->fill == st->s.recipe.batch_size ? stream_step(st, err) : EMEANS_OK;
	}
	return rc;
}

int emeans_stream_end_pass(emeans_stream *st, char *err) {
	if (st->pass >= st->s.recipe.n_passes) {
		return emeans_error(err, "the stream has had all its passes");
	}
	if (st->wanted > 0) {
		snprintf(err, EMEANS_ERR_LEN, "pass %lld ended %lld rows short: the data changed during the fit",
		         (long long)st->pass, (long long)st->wanted);
		return EMEANS_INVALID;
	}
	int rc = stream_step(st, err);
	if (rc == EMEANS_OK) {
		backend_sync(&st->s);
		rc = st->s.failed;
	}
	if (rc == EMEANS_OK) {
		st->s.out->obj[st->pass++] = st->pass_obj;
		if (st->pass < st->s.recipe.n_passes) {
			stream_start_pass(st);
		}
	}
	return rc;
}

int emeans_stream_finish(emeans_stream *st, int64_t *counts, char *err) {
	run_state *s = &st->s;
	if (st->pass < s->recipe.n_passes) {
		return emeans_error(err, "the stream has passes left");
	}
	s->err = err;
	close_centroids(s);
	emit_frame(s, 1);
	if (s->failed) {
		return s->failed;
	}
	if (counts) {
		memcpy(counts, s->ws.pass_count, (size_t)s->k * sizeof(int64_t));
	}
	s->out->recipe = s->recipe;
	return EMEANS_OK;
}

void emeans_stream_free(emeans_stream *st) {
	if (st && st->begun) {
		st->s.be->end(st->s.bh);
	}
	if (st && st->s.ws.block) {
		workspace_free(&st->s);
	}
	free(st);
}
