#include "external.h"

#include "assign.h"
#include "emeans_alloc.h"
#include "geo.h"
#include "parallel.h"
#include "recipe.h"
#include "rng.h"
#include "seed.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// emeans_fit on rows that stay in blocks of an emeans_store, pinned a few at a time:
//
// 1. An external sort into emeans_sort_rows' order: sorted runs, then merges.
// 2. k-means++ over the sorted rows, block by block, with emeans_fit's own steps (external.h), or k-means|| (seed.h).
// 3. Per pass, emeans_fit's permutation. Reading rows in its order would read a block per row, so the pass's
//    positions are cut into ranges: one scan of the rows appends each to its range's list, and a list at a time is
//    put in order in memory and fed to the core's stream, which gives emeans_fit's result for rows in that order.
//
// Functions return EMEANS_OK or another EMEANS_* code with a message in err. A failure leaves blocks pinned;
// releasing the lists that hold them, as emeans_fit_external does at its end, covers those too.

#define INIT_STREAM 1       // PCG streams as in emeans.c: the initial-centroid draw
#define PASS_STREAM 2       // ... and the pass permutations
#define WORK_PER_THREAD 4e6 // as in emeans.c, here rows x d of a seeding pass
#define SEED_ROW_BYTES (sizeof(double) + sizeof(int32_t)) // min_dist and nearest

//===--------------------------------------------------------------------===//
// Rows in blocks: appended in order, read in order
//===--------------------------------------------------------------------===//

typedef struct {
	void *handle; // NULL once released
	int64_t n;
} row_block;

typedef struct {
	const emeans_store *st;
	size_t row_bytes;
	int64_t per_block; // every block but the last has this many
	row_block *blocks;
	int64_t count, cap;
	char *open; // the last block's data while it takes rows
} row_list;

// A list of rows of row_bytes each. per_row >= row_bytes bounds the rows of a block to block_bytes / per_row.
static row_list list_of(const emeans_store *st, size_t row_bytes, size_t per_row) {
	int64_t fit = (int64_t)(st->block_bytes / per_row);
	return (row_list) {st, row_bytes, fit > 0 ? fit : 1, NULL, 0, 0, NULL};
}

static void list_close(row_list *l) {
	if (l->open) {
		l->st->unpin(l->st->ctx, l->blocks[l->count - 1].handle);
		l->open = NULL;
	}
}

static void list_free(row_list *l) {
	for (int64_t b = 0; b < l->count; b++) {
		if (l->blocks[b].handle) {
			l->st->release(l->st->ctx, l->blocks[b].handle);
		}
	}
	free(l->blocks);
	l->blocks = NULL;
	l->count = l->cap = 0;
	l->open = NULL;
}

static int out_of_memory(char *err) {
	emeans_error(err, "out of memory");
	return EMEANS_OOM;
}

static int list_reserve(row_list *l, char *err) {
	if (l->count < l->cap) {
		return EMEANS_OK;
	}
	int64_t cap = l->cap ? 2 * l->cap : 8;
	row_block *grown = emeans_realloc(l->blocks, (size_t)cap * sizeof(row_block));
	if (!grown) {
		return out_of_memory(err);
	}
	l->blocks = grown;
	l->cap = cap;
	return EMEANS_OK;
}

// A new last block, open. A row wider than a block gets a block of its size.
static int list_open(row_list *l, char *err) {
	int rc = list_reserve(l, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	size_t bytes = l->row_bytes > l->st->block_bytes ? l->row_bytes : l->st->block_bytes;
	void *handle = NULL;
	l->open = l->st->alloc(l->st->ctx, bytes, &handle, err);
	if (!l->open) {
		return EMEANS_OOM;
	}
	l->blocks[l->count++] = (row_block) {handle, 0};
	return EMEANS_OK;
}

// Room for one more row at the end, in *row.
static int list_add(row_list *l, char **row, char *err) {
	if (l->open && l->blocks[l->count - 1].n == l->per_block) {
		list_close(l);
	}
	int rc = l->open ? EMEANS_OK : list_open(l, err);
	if (rc == EMEANS_OK) {
		*row = l->open + (size_t)l->blocks[l->count - 1].n++ * l->row_bytes;
	}
	return rc;
}

static int list_pin(const row_list *l, int64_t b, char **data, char *err) {
	*data = l->st->pin(l->st->ctx, l->blocks[b].handle, err);
	return *data ? EMEANS_OK : EMEANS_OOM;
}

static void list_unpin(const row_list *l, int64_t b) {
	l->st->unpin(l->st->ctx, l->blocks[b].handle);
}

// Reads a closed list's rows in order. With `consume`, a block is released once it has been read.
typedef struct {
	row_list *l;
	int consume;
	int64_t block, i;
	char *data;
} row_reader;

static void reader_leave_block(row_reader *r) {
	list_unpin(r->l, r->block);
	if (r->consume) {
		r->l->st->release(r->l->st->ctx, r->l->blocks[r->block].handle);
		r->l->blocks[r->block].handle = NULL;
	}
	r->data = NULL;
	r->block++;
	r->i = 0;
}

// The next row in *row, good until the next call; NULL after the last one.
static int reader_next(row_reader *r, const char **row, char *err) {
	if (r->data && r->i == r->l->blocks[r->block].n) {
		reader_leave_block(r);
	}
	*row = NULL;
	if (r->block == r->l->count) {
		return EMEANS_OK;
	}
	if (!r->data) {
		int rc = list_pin(r->l, r->block, &r->data, err);
		if (rc != EMEANS_OK) {
			return rc;
		}
	}
	*row = r->data + (size_t)r->i++ * r->l->row_bytes;
	return EMEANS_OK;
}

//===--------------------------------------------------------------------===//
// The run
//===--------------------------------------------------------------------===//

typedef struct {
	const emeans_row_source *source;
	int64_t n, d, k;
	const emeans_params *p;
	const emeans_store *st;
	double budget;
	emeans_recipe recipe;
	char *err;
	row_list x; // the rows, sorted
} ext_fit;

static int check_stop(const ext_fit *f) {
	if (f->p->interrupted && f->p->interrupted(f->p->interrupt_ctx)) {
		emeans_error(f->err, "interrupted");
		return EMEANS_INTERRUPTED;
	}
	return EMEANS_OK;
}

// A pinned block of a x b elements of `size` bytes.
static int store_array(const ext_fit *f, int64_t a, int64_t b, size_t size, void **data, void **handle) {
	size_t bytes;
	*data = NULL;
	if (emeans_array_bytes(a, b, size, &bytes)) {
		return out_of_memory(f->err);
	}
	*data = f->st->alloc(f->st->ctx, bytes, handle, f->err);
	return *data ? EMEANS_OK : EMEANS_OOM;
}

static void store_free(const ext_fit *f, void *handle) {
	if (handle) {
		f->st->release(f->st->ctx, handle);
	}
}

static row_list list_of_rows(const ext_fit *f) {
	// No more rows to a block than a block of seeding state can hold.
	size_t row = (size_t)f->d * sizeof(float);
	return list_of(f->st, row, row > SEED_ROW_BYTES ? row : SEED_ROW_BYTES);
}

static int64_t clamp(double v, int64_t lo, int64_t hi) {
	return v < (double)lo ? lo : (v > (double)hi ? hi : (int64_t)v);
}

//===--------------------------------------------------------------------===//
// 1. The external sort
//===--------------------------------------------------------------------===//

typedef struct {
	row_list *lists; // each sorted; together, in order, the rows of the source
	int64_t count;
} run_set;

// Fills x with the source's next `want` rows.
static int read_rows(const ext_fit *f, float *x, int64_t want) {
	for (int64_t have = 0, got = 0; have < want; have += got) {
		if (f->source->next(f->source->ctx, x + have * f->d, want - have, &got, f->err)) {
			return EMEANS_OOM; // the caller's block could not be read back
		}
		if (got <= 0) {
			return emeans_error(f->err, "the source has fewer rows than it said");
		}
	}
	for (int64_t i = 0; i < want * f->d; i++) {
		if (!isfinite(x[i])) {
			return emeans_error(f->err, "x contains NaN or infinity");
		}
	}
	return EMEANS_OK;
}

static int write_rows(const ext_fit *f, const float *x, int64_t count, row_list *out) {
	for (int64_t i = 0; i < count; i++) {
		char *row;
		int rc = list_add(out, &row, f->err);
		if (rc != EMEANS_OK) {
			return rc;
		}
		memcpy(row, x + i * f->d, out->row_bytes);
	}
	list_close(out);
	return EMEANS_OK;
}

// The source in sorted runs of run_rows, through x and tmp of that size.
static int fill_runs(const ext_fit *f, float *x, float *tmp, int64_t run_rows, run_set *runs) {
	int rc = EMEANS_OK;
	for (int64_t lo = 0; rc == EMEANS_OK && lo < f->n; lo += run_rows) {
		int64_t count = f->n - lo < run_rows ? f->n - lo : run_rows;
		rc = check_stop(f);
		rc = rc ? rc : read_rows(f, x, count);
		if (rc == EMEANS_OK) {
			emeans_sort_rows(x, tmp, count, f->d);
			row_list *run = &runs->lists[runs->count++];
			*run = list_of_rows(f);
			rc = write_rows(f, x, count, run);
		}
	}
	return rc;
}

// Runs of a quarter of the budget: a run is sorted through a buffer of its size.
static int make_runs(const ext_fit *f, run_set *runs) {
	int64_t run_rows = clamp(f->budget / 4 / (4.0 * (double)f->d), 1, f->n);
	runs->lists = emeans_calloc((size_t)((f->n + run_rows - 1) / run_rows), sizeof(row_list));
	if (!runs->lists) {
		return out_of_memory(f->err);
	}
	void *x, *tmp = NULL, *hx = NULL, *ht = NULL;
	int rc = store_array(f, run_rows, f->d, sizeof(float), &x, &hx);
	rc = rc ? rc : store_array(f, run_rows, f->d, sizeof(float), &tmp, &ht);
	rc = rc ? rc : fill_runs(f, x, tmp, run_rows, runs);
	store_free(f, hx);
	store_free(f, ht);
	return rc;
}

typedef struct {
	row_reader reader;
	const char *row; // its smallest row not merged yet
} merge_input;

typedef struct {
	int64_t d;
	merge_input *in;
	int64_t *heap; // the inputs that have rows left, the one with the smallest row first
	int64_t size;
} merger;

// Whether input a's row goes before input b's. Equal rows go in the order of the inputs, so that the merge is
// stable, as emeans_sort_rows is: rows that compare equal may differ in the sign of a zero.
static int goes_before(const merger *m, int64_t a, int64_t b) {
	const float *ra = (const float *)m->in[a].row, *rb = (const float *)m->in[b].row;
	return a < b ? emeans_row_less_equal(ra, rb, m->d) : !emeans_row_less_equal(rb, ra, m->d);
}

static void sift_down(merger *m, int64_t i) {
	for (int64_t child = 2 * i + 1; child < m->size; child = 2 * i + 1) {
		if (child + 1 < m->size && goes_before(m, m->heap[child + 1], m->heap[child])) {
			child++;
		}
		if (!goes_before(m, m->heap[child], m->heap[i])) {
			return;
		}
		int64_t t = m->heap[i];
		m->heap[i] = m->heap[child];
		m->heap[child] = t;
		i = child;
	}
}

static int merge_start(merger *m, row_list *lists, int64_t count, char *err) {
	for (int64_t j = 0; j < count; j++) {
		m->in[j].reader = (row_reader) {&lists[j], 1, 0, 0, NULL};
		int rc = reader_next(&m->in[j].reader, &m->in[j].row, err);
		if (rc != EMEANS_OK) {
			return rc;
		}
		m->heap[m->size++] = j; // no list is empty
	}
	for (int64_t i = m->size / 2 - 1; i >= 0; i--) {
		sift_down(m, i);
	}
	return EMEANS_OK;
}

// The smallest row to the end of out, and its input on to the next one.
static int merge_step(merger *m, row_list *out, char *err) {
	merge_input *in = &m->in[m->heap[0]];
	char *row;
	int rc = list_add(out, &row, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	memcpy(row, in->row, out->row_bytes);
	rc = reader_next(&in->reader, &in->row, err);
	if (!in->row) {
		m->heap[0] = m->heap[--m->size];
	}
	sift_down(m, 0);
	return rc;
}

static int merge_rows(const ext_fit *f, merger *m, row_list *out) {
	int rc = EMEANS_OK;
	for (int64_t i = 0; rc == EMEANS_OK && m->size > 0; i++) {
		rc = i % out->per_block == 0 ? check_stop(f) : EMEANS_OK;
		rc = rc ? rc : merge_step(m, out, f->err);
	}
	list_close(out);
	return rc;
}

// Sorted lists, in the order of their rows in the source, into out. They are emptied.
static int merge_lists(const ext_fit *f, row_list *lists, int64_t count, row_list *out) {
	merger m = {f->d, emeans_calloc((size_t)count, sizeof(merge_input)), emeans_calloc((size_t)count, sizeof(int64_t)),
	            0};
	int rc = m.in && m.heap ? merge_start(&m, lists, count, f->err) : out_of_memory(f->err);
	rc = rc ? rc : merge_rows(f, &m, out);
	free(m.in);
	free(m.heap);
	for (int64_t j = 0; j < count; j++) {
		list_free(&lists[j]);
	}
	return rc;
}

// Merges each `fan` neighbouring runs into one.
static int merge_round(const ext_fit *f, run_set *runs, int64_t fan) {
	int64_t merged = 0;
	int rc = EMEANS_OK;
	for (int64_t lo = 0; rc == EMEANS_OK && lo < runs->count; lo += fan) {
		row_list out = list_of_rows(f);
		rc = merge_lists(f, runs->lists + lo, runs->count - lo < fan ? runs->count - lo : fan, &out);
		runs->lists[merged++] = out; // its place is free: merged <= lo
	}
	runs->count = rc ? runs->count : merged;
	return rc;
}

// A block of each run merged at once, and one of the result, in half the budget.
static int sort_rows(ext_fit *f) {
	run_set runs = {NULL, 0};
	int64_t fan = clamp(f->budget / 2 / (double)f->st->block_bytes - 1, 2, INT32_MAX);
	int rc = make_runs(f, &runs);
	while (rc == EMEANS_OK && runs.count > 1) {
		rc = merge_round(f, &runs, fan);
	}
	if (rc == EMEANS_OK) {
		f->x = runs.lists[0];
		runs.count = 0;
	}
	for (int64_t r = 0; r < runs.count; r++) {
		list_free(&runs.lists[r]);
	}
	free(runs.lists);
	return rc;
}

//===--------------------------------------------------------------------===//
// 2. k-means++
//===--------------------------------------------------------------------===//

// min_dist and nearest of the rows of `per` neighbouring blocks of x, in a block of their own.
typedef struct {
	const ext_fit *f;
	float *c;         // k x d, the centroids chosen so far
	double *seed_gap; // k
	void **handles;   // of the groups
	int64_t groups, per;
	int64_t j;         // the centroid just chosen
	double *chunk_sum; // the sum of min_dist over each chunk of EMEANS_DRAW_ROWS rows, in memory
} seeding;

typedef struct {
	int rc;
	char err[EMEANS_ERR_LEN];
} part_result;

typedef struct {
	const seeding *s;
	part_result *results; // one per part
} seed_task;

static int64_t group_rows(const seeding *s) {
	return s->per * s->f->x.per_block;
}

static int64_t group_count(const seeding *s, int64_t g) {
	int64_t lo = g * group_rows(s);
	return s->f->n - lo < group_rows(s) ? s->f->n - lo : group_rows(s);
}

static int group_pin(const seeding *s, int64_t g, double **min_dist, char *err) {
	*min_dist = s->f->st->pin(s->f->st->ctx, s->handles[g], err);
	return *min_dist ? EMEANS_OK : EMEANS_OOM;
}

static void group_unpin(const seeding *s, int64_t g) {
	s->f->st->unpin(s->f->st->ctx, s->handles[g]);
}

// Block b of x, whose rows' state is r's; x is read only if a row may come closer.
static int seed_block(const row_list *x, int64_t b, emeans_seed_rows *r, char *err) {
	int64_t count = x->blocks[b].n;
	if (!emeans_seed_reaches(r, 0, count)) {
		return EMEANS_OK;
	}
	char *data;
	int rc = list_pin(x, b, &data, err);
	if (rc == EMEANS_OK) {
		r->x = (const float *)data;
		emeans_seed_lower(r, 0, count);
		list_unpin(x, b);
	}
	return rc;
}

static int seed_group(const seeding *s, int64_t g, char *err) {
	const ext_fit *f = s->f;
	double *min_dist;
	int rc = group_pin(s, g, &min_dist, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	int32_t *nearest = (int32_t *)(min_dist + group_rows(s));
	for (int64_t q = 0; rc == EMEANS_OK && q < s->per && g * s->per + q < f->x.count; q++) {
		int64_t at = q * f->x.per_block;
		emeans_seed_rows r = {NULL,        f->d, min_dist + at, nearest + at, s->seed_gap, s->c + s->j * f->d,
		                      s->j};
		rc = seed_block(&f->x, g * s->per + q, &r, err);
	}
	group_unpin(s, g);
	return rc;
}

static void seed_part(void *arg, int part, int parts) {
	const seed_task *t = arg;
	part_result *res = &t->results[part];
	int64_t hi = t->s->groups * (part + 1) / parts;
	for (int64_t g = t->s->groups * part / parts; res->rc == EMEANS_OK && g < hi; g++) {
		res->rc = seed_group(t->s, g, res->err);
	}
}

static int seed_parts(const seeding *s) {
	int64_t most = s->f->p->threads < EMEANS_MAX_THREADS ? s->f->p->threads : EMEANS_MAX_THREADS;
	most = most < s->groups ? most : s->groups;
	return (int)clamp((double)s->f->n * (double)s->f->d / WORK_PER_THREAD, 1, most < 1 ? 1 : most);
}

// The chunks' sums of min_dist and their total, as emeans_fit adds them: each chunk's rows in row order from 0 (a
// chunk may span two groups), then the chunks in order. The draws depend on the last bit.
static int sum_min_dist(const seeding *s, double *total) {
	int64_t chunks = emeans_draw_chunks(s->f->n);
	memset(s->chunk_sum, 0, (size_t)chunks * sizeof(double));
	for (int64_t g = 0; g < s->groups; g++) {
		double *min_dist;
		int rc = group_pin(s, g, &min_dist, s->f->err);
		if (rc != EMEANS_OK) {
			return rc;
		}
		int64_t base = g * group_rows(s);
		for (int64_t i = 0; i < group_count(s, g); i++) {
			s->chunk_sum[(base + i) / EMEANS_DRAW_ROWS] += min_dist[i];
		}
		group_unpin(s, g);
	}
	*total = emeans_draw_total(s->chunk_sum, chunks);
	return EMEANS_OK;
}

// min_dist and nearest after centroid j, and min_dist's new total.
static int lower_min_dist(const seeding *s, part_result *results, double *total) {
	const ext_fit *f = s->f;
	for (int64_t m = 0; m < s->j; m++) {
		s->seed_gap[m] = emeans_sq_dist(s->c + s->j * f->d, s->c + m * f->d, f->d);
	}
	int parts = seed_parts(s);
	memset(results, 0, (size_t)parts * sizeof(part_result));
	seed_task t = {s, results};
	emeans_run_parts(f->p, seed_part, &t, parts);
	for (int i = 0; i < parts; i++) {
		if (results[i].rc != EMEANS_OK) {
			snprintf(f->err, EMEANS_ERR_LEN, "%s", results[i].err);
			return results[i].rc;
		}
	}
	return sum_min_dist(s, total);
}

// Lands the draw among rows [lo, hi) of group g; sets *row and returns 1 when it lands.
static int land_in_group(const seeding *s, int64_t g, int64_t lo, int64_t hi, double *target, int64_t *row, int *rc) {
	double *min_dist;
	*rc = group_pin(s, g, &min_dist, s->f->err);
	if (*rc != EMEANS_OK) {
		return 0;
	}
	int64_t base = g * group_rows(s), end = base + group_rows(s);
	int64_t from = lo > base ? lo : base, to = hi < end ? hi : end;
	int64_t at = emeans_seed_land(min_dist + (from - base), to - from, from, target, row);
	group_unpin(s, g);
	*row = at < 0 ? *row : from + at;
	return at >= 0;
}

// weighted_row of emeans.c: the chunk from the sums in memory, then its rows, in one group or two.
static int draw_row(const seeding *s, emeans_rng *rng, double total, int64_t *row) {
	if (!(total > 0)) {
		*row = (int64_t)emeans_rng_below(rng, (uint64_t)s->f->n);
		return EMEANS_OK;
	}
	double target = emeans_rng_open01(rng) * total;
	int64_t lo = emeans_draw_chunk(s->chunk_sum, emeans_draw_chunks(s->f->n), &target) * EMEANS_DRAW_ROWS;
	int64_t hi = s->f->n - lo < EMEANS_DRAW_ROWS ? s->f->n : lo + EMEANS_DRAW_ROWS;
	*row = lo; // the last row with weight so far
	int rc = EMEANS_OK;
	for (int64_t g = lo / group_rows(s); g * group_rows(s) < hi; g++) {
		if (land_in_group(s, g, lo, hi, &target, row, &rc) || rc != EMEANS_OK) {
			break;
		}
	}
	return rc;
}

// Row `row` as centroid j.
static int take_centroid(seeding *s, int64_t j, int64_t row) {
	const row_list *x = &s->f->x;
	char *data;
	int rc = list_pin(x, row / x->per_block, &data, s->f->err);
	if (rc == EMEANS_OK) {
		memcpy(s->c + j * s->f->d, data + (size_t)(row % x->per_block) * x->row_bytes, x->row_bytes);
		list_unpin(x, row / x->per_block);
		s->j = j;
	}
	return rc;
}

// init_plus_plus of emeans.c.
static int choose_centroids(seeding *s, part_result *results) {
	emeans_rng rng;
	emeans_rng_seed(&rng, s->f->p->seed, INIT_STREAM);
	double total;
	int rc = take_centroid(s, 0, (int64_t)emeans_rng_below(&rng, (uint64_t)s->f->n));
	rc = rc ? rc : lower_min_dist(s, results, &total);
	for (int64_t j = 1; rc == EMEANS_OK && j < s->f->k; j++) {
		int64_t row = 0;
		rc = check_stop(s->f);
		rc = rc ? rc : draw_row(s, &rng, total, &row);
		rc = rc ? rc : take_centroid(s, j, row);
		rc = rc ? rc : lower_min_dist(s, results, &total);
	}
	return rc;
}

static int alloc_groups(seeding *s) {
	const ext_fit *f = s->f;
	size_t block = f->x.per_block * SEED_ROW_BYTES;
	s->per = clamp((double)(f->st->block_bytes / block), 1, f->x.count);
	s->groups = (f->x.count + s->per - 1) / s->per;
	size_t bytes = (size_t)s->per * block > f->st->block_bytes ? (size_t)s->per * block : f->st->block_bytes;
	s->handles = emeans_calloc((size_t)s->groups, sizeof(void *));
	if (!s->handles) {
		return out_of_memory(f->err);
	}
	for (int64_t g = 0; g < s->groups; g++) {
		if (!f->st->alloc(f->st->ctx, bytes, &s->handles[g], f->err)) {
			s->handles[g] = NULL;
			return EMEANS_OOM;
		}
		group_unpin(s, g);
	}
	return EMEANS_OK;
}

static void free_groups(seeding *s) {
	for (int64_t g = 0; s->handles && g < s->groups; g++) {
		store_free(s->f, s->handles[g]);
	}
	free(s->handles);
}

// emeans_fit's k-means++ start into c.
static int seed_plus_plus(const ext_fit *f, float *c) {
	seeding s = {f, c, emeans_calloc((size_t)f->k, sizeof(double)), NULL, 0, 0, 0,
	             emeans_calloc((size_t)emeans_draw_chunks(f->n), sizeof(double))};
	part_result *results = emeans_calloc(EMEANS_MAX_THREADS, sizeof(part_result));
	int rc = s.seed_gap && s.chunk_sum && results ? alloc_groups(&s) : out_of_memory(f->err);
	rc = rc ? rc : choose_centroids(&s, results);
	free_groups(&s);
	free(s.seed_gap);
	free(s.chunk_sum);
	free(results);
	return rc;
}

// Rows [lo, lo + count) of the sorted rows, into buf. By the store's read, not a pin: a chunk of rows may begin or end
// inside a block that another thread reads too.
static const float *read_sorted(void *ctx, int64_t lo, int64_t count, float *buf, char *err) {
	const row_list *x = ctx;
	char *dst = (char *)buf;
	for (int64_t done = 0; done < count;) {
		int64_t b = (lo + done) / x->per_block, at = (lo + done) % x->per_block;
		int64_t take = count - done < x->per_block - at ? count - done : x->per_block - at;
		size_t bytes = (size_t)take * x->row_bytes;
		if (x->st->read(x->st->ctx, x->blocks[b].handle, (size_t)at * x->row_bytes, bytes, dst, err)) {
			return NULL;
		}
		dst += bytes;
		done += take;
	}
	return buf;
}

// emeans_fit's k-means|| start into c (seed.c). The 12 bytes per row that it needs are pinned.
static int seed_parallel(const ext_fit *f, float *c) {
	void *min_dist, *nearest = NULL, *hm = NULL, *hn = NULL;
	int rc = store_array(f, f->n, 1, sizeof(double), &min_dist, &hm);
	rc = rc ? rc : store_array(f, f->n, 1, sizeof(int32_t), &nearest, &hn);
	if (rc == EMEANS_OK) {
		row_list x = f->x;
		emeans_seed_input in = {f->n, f->d, f->k, f->p, min_dist, nearest, read_sorted, &x};
		rc = emeans_seed_parallel(&in, c, f->err);
	}
	store_free(f, hm);
	store_free(f, hn);
	return rc;
}

//===--------------------------------------------------------------------===//
// 3. The passes
//===--------------------------------------------------------------------===//

typedef struct {
	const ext_fit *f;
	emeans_stream *stream;
	int64_t *position; // n: each row's position in the pass
	float *buffer;     // range x d: a range's rows in their order
	int64_t range;     // positions per range
	row_list *lists;   // per range: records of a row's place in the range (int32_t) and the row
	int64_t ranges;
} passes;

// Ranges for `rows` positions: each in half of the `room` bytes, with an open block for each in the other half while
// the rows are distributed. When that cannot be, the number that needs the least of both together.
static int64_t pick_ranges(int64_t rows, double row_bytes, double room, double block) {
	double bytes = (double)rows * row_bytes;
	double ranges = room > 0 ? ceil(bytes / (room / 2)) : INFINITY;
	if (ranges * block > room / 2) {
		ranges = ceil(sqrt(bytes / block));
	}
	int64_t least = (rows + INT32_MAX - 1) / INT32_MAX; // a place in a range is an int32_t
	return clamp(ranges, least, rows);
}

// The bytes of the stream (its batch with labels and distances, and k x d sums, centroids and their copies) and of the
// permutation.
static double pass_bytes(int64_t n, int64_t d, int64_t k, const emeans_recipe *recipe) {
	return 8.0 * (double)n + (double)recipe->batch_size * (4.0 * (double)d + 12.0) + 40.0 * (double)k * (double)d;
}

#define LEAST_BLOCKS 8 // for a merge of two runs, or a few ranges

double emeans_external_least(int64_t n, int64_t d, int64_t k, const emeans_params *p, const emeans_recipe *recipe,
                             size_t block_bytes) {
	double passes = pass_bytes(n, d, k, recipe), seeding = 0;
	if (!p->init && p->seeding == EMEANS_SEED_PARALLEL) {
		seeding = (double)SEED_ROW_BYTES * (double)n + emeans_seed_bytes(n, d, k, p->threads);
	}
	return (passes > seeding ? passes : seeding) + LEAST_BLOCKS * (double)block_bytes;
}

// The inverse of a permutation of 0..n-1, in place, cycle by cycle; an entry that is done is kept as its complement.
static void invert(int64_t *perm, int64_t n) {
	for (int64_t s = 0; s < n; s++) {
		int64_t i = s, v = perm[s];
		while (v >= 0) {
			int64_t next = perm[v];
			perm[v] = ~i;
			i = v;
			v = next;
		}
	}
	for (int64_t i = 0; i < n; i++) {
		perm[i] = ~perm[i];
	}
}

// The pass's permutation, as emeans_fit draws it, and from it each row's position.
static void draw_positions(const passes *ps, int64_t pass, int64_t rows) {
	emeans_rng rng;
	emeans_rng_seed(&rng, emeans_epoch_seed(ps->f->p->seed, pass), PASS_STREAM);
	emeans_shuffle_prefix(&rng, ps->position, ps->f->n, rows);
	invert(ps->position, ps->f->n);
}

static int put_record(const passes *ps, int64_t position, const char *row) {
	row_list *l = &ps->lists[position / ps->range];
	int32_t place = (int32_t)(position % ps->range);
	char *record;
	int rc = list_add(l, &record, ps->f->err);
	if (rc == EMEANS_OK) {
		memcpy(record, &place, sizeof(place));
		memcpy(record + sizeof(place), row, l->row_bytes - sizeof(place));
	}
	return rc;
}

// Each row that the pass takes into the list of its range.
static int distribute(const passes *ps, int64_t rows) {
	ext_fit *f = (ext_fit *)ps->f; // the reader does not change a list it does not consume
	row_reader r = {&f->x, 0, 0, 0, NULL};
	const char *row;
	int rc = reader_next(&r, &row, f->err);
	for (int64_t i = 0; rc == EMEANS_OK && row; i++) {
		rc = i % f->x.per_block == 0 ? check_stop(f) : EMEANS_OK;
		if (rc == EMEANS_OK && ps->position[i] < rows) {
			rc = put_record(ps, ps->position[i], row);
		}
		rc = rc ? rc : reader_next(&r, &row, f->err);
	}
	if (r.data) {
		list_unpin(&f->x, r.block);
	}
	for (int64_t q = 0; q < ps->ranges; q++) {
		list_close(&ps->lists[q]);
	}
	return rc;
}

// A range's rows, put in order and handed to the stream. Its list is emptied.
static int feed_range(const passes *ps, row_list *l) {
	row_reader r = {l, 1, 0, 0, NULL};
	size_t bytes = (size_t)ps->f->d * sizeof(float);
	int64_t count = 0;
	const char *record;
	int rc = reader_next(&r, &record, ps->f->err);
	for (; rc == EMEANS_OK && record; count++) {
		int32_t place;
		memcpy(&place, record, sizeof(place));
		memcpy(ps->buffer + place * ps->f->d, record + sizeof(place), bytes);
		rc = reader_next(&r, &record, ps->f->err);
	}
	list_free(l);
	return rc ? rc : emeans_stream_add(ps->stream, ps->buffer, count, ps->f->err);
}

static int run_pass(const passes *ps, int64_t pass) {
	int64_t rows = emeans_stream_wanted(ps->stream);
	draw_positions(ps, pass, rows);
	int rc = distribute(ps, rows);
	for (int64_t q = 0; rc == EMEANS_OK && q < ps->ranges; q++) {
		rc = feed_range(ps, &ps->lists[q]);
	}
	return rc ? rc : emeans_stream_end_pass(ps->stream, ps->f->err);
}

static int alloc_lists(passes *ps) {
	ps->lists = emeans_calloc((size_t)ps->ranges, sizeof(row_list));
	if (!ps->lists) {
		ps->ranges = 0;
		return out_of_memory(ps->f->err);
	}
	size_t record = sizeof(int32_t) + (size_t)ps->f->d * sizeof(float);
	for (int64_t q = 0; q < ps->ranges; q++) {
		ps->lists[q] = list_of(ps->f->st, record, record);
	}
	return EMEANS_OK;
}

// Not always the first one: 1.5 epochs are a pass over half the rows and then one over all.
static int64_t longest_pass(const ext_fit *f) {
	int64_t most = 0;
	for (int64_t pass = 0; pass < f->recipe.n_passes; pass++) {
		int64_t rows = emeans_pass_rows(f->n, f->p->nepochs, pass);
		most = rows > most ? rows : most;
	}
	return most;
}

static int stream_passes(const ext_fit *f, emeans_stream *stream) {
	passes ps = {.f = f, .stream = stream};
	int64_t rows = longest_pass(f);
	double room = f->budget - pass_bytes(f->n, f->d, f->k, &f->recipe);
	ps.ranges = pick_ranges(rows, 4.0 * (double)f->d, room, (double)f->st->block_bytes);
	ps.range = (rows + ps.ranges - 1) / ps.ranges;
	void *position, *buffer = NULL, *hp = NULL, *hb = NULL;
	int rc = alloc_lists(&ps);
	rc = rc ? rc : store_array(f, f->n, 1, sizeof(int64_t), &position, &hp);
	rc = rc ? rc : store_array(f, ps.range, f->d, sizeof(float), &buffer, &hb);
	if (rc == EMEANS_OK) {
		ps.position = position;
		ps.buffer = buffer;
	}
	for (int64_t pass = 0; rc == EMEANS_OK && pass < f->recipe.n_passes; pass++) {
		rc = run_pass(&ps, pass);
	}
	for (int64_t q = 0; q < ps.ranges; q++) {
		list_free(&ps.lists[q]);
	}
	free(ps.lists);
	store_free(f, hp);
	store_free(f, hb);
	return rc ? rc : emeans_stream_finish(stream, NULL, f->err);
}

// The passes from the start c.
static int fit_from(const ext_fit *f, const float *c, emeans_output *out) {
	emeans_params p = *f->p;
	p.init = c;
	p.seeding = EMEANS_SEED_RANDOM;
	emeans_stream *stream;
	int rc = emeans_stream_begin(f->n, f->d, f->k, &p, out, &stream, f->err);
	rc = rc ? rc : stream_passes(f, stream);
	emeans_stream_free(stream);
	out->recipe = f->recipe;
	return rc;
}

static int fit_sorted(const ext_fit *f, emeans_output *out) {
	if (f->p->init) {
		return fit_from(f, f->p->init, out);
	}
	size_t bytes;
	float *c = emeans_array_bytes(f->k, f->d, sizeof(float), &bytes) ? NULL : emeans_malloc(bytes);
	int rc = c ? EMEANS_OK : out_of_memory(f->err);
	rc = rc ? rc : (f->p->seeding == EMEANS_SEED_PARALLEL ? seed_parallel(f, c) : seed_plus_plus(f, c));
	rc = rc ? rc : fit_from(f, c, out);
	free(c);
	return rc;
}

int emeans_fit_external(const emeans_row_source *source, int64_t n, int64_t d, int64_t k, const emeans_params *p,
                        const emeans_store *store, double budget, emeans_output *out, char *err) {
	if (!p->init && p->seeding == EMEANS_SEED_RANDOM) {
		return emeans_error(err, "an external fit needs a seeding method or init");
	}
	ext_fit f = {.source = source, .n = n, .d = d, .k = k, .p = p, .st = store, .budget = budget, .err = err};
	double workspace;
	int rc = emeans_fit_plan(n, d, k, p, &f.recipe, &workspace, err);
	rc = rc ? rc : sort_rows(&f);
	rc = rc ? rc : fit_sorted(&f, out);
	list_free(&f.x);
	return rc;
}
