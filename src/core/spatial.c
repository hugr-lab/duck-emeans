#include "spatial.h"

#include "assign.h"
#include "emeans_alloc.h"
#include "recipe.h"

#include <math.h>
#include <string.h>

#define CENTROID_LEAF 8 // centroids per leaf of the nearest-centroid tree
#define SEED_LEAF 64    // rows per block of k-means++

double emeans_sq_dist_d(const double *a, const double *b, int64_t d) {
	double sum = 0;
	for (int64_t t = 0; t < d; t++) {
		double diff = a[t] - b[t];
		sum += diff * diff;
	}
	return sum;
}

//===--------------------------------------------------------------------===//
// kd order
//===--------------------------------------------------------------------===//

static double coord(emeans_coords c, int64_t row, int64_t axis) {
	return c.f ? (double)c.f[row * c.d + axis] : c.g[row * c.d + axis];
}

static void swap_idx(int64_t *idx, int64_t a, int64_t b) {
	int64_t t = idx[a];
	idx[a] = idx[b];
	idx[b] = t;
}

static double median3(double a, double b, double c) {
	return fmax(fmin(a, b), fmin(fmax(a, b), c));
}

// A position in [lo, hi) from a hash of the range (SplitMix64's finalizer): the same range gives the same
// position, so the tree does not depend on anything but the points.
static int64_t pivot_at(int64_t lo, int64_t hi, uint64_t salt) {
	uint64_t z = ((uint64_t)lo * 0x9E3779B97F4A7C15u) ^ ((uint64_t)hi + salt * 0xBF58476D1CE4E5B9u);
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
	z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
	z ^= z >> 31;
	return lo + (int64_t)(z % (uint64_t)(hi - lo));
}

// Moves the nth smallest coordinate along axis to idx[nth], smaller ones before it and larger ones after
// it. Three-way partitions, so many equal coordinates (repeated points) cost no more than distinct ones.
// The pivot is the median of three elements at hashed positions: the first, middle and last elements are
// the largest in every round on points along a V or a parabola, and the selection would be quadratic.
static void select_nth(emeans_coords c, int64_t axis, int64_t *idx, int64_t lo, int64_t hi, int64_t nth) {
	while (hi - lo > 1) {
		double p = median3(coord(c, idx[pivot_at(lo, hi, 1)], axis), coord(c, idx[pivot_at(lo, hi, 2)], axis),
		                   coord(c, idx[pivot_at(lo, hi, 3)], axis));
		int64_t lt = lo, i = lo, gt = hi;
		while (i < gt) {
			double v = coord(c, idx[i], axis);
			if (v < p) {
				swap_idx(idx, lt++, i++);
			} else if (v > p) {
				swap_idx(idx, i, --gt);
			} else {
				i++;
			}
		}
		if (nth >= lt && nth < gt) {
			return;
		}
		lo = nth < lt ? lo : gt;
		hi = nth < lt ? lt : hi;
	}
}

// The coordinate with the largest spread over idx[lo, hi); the first of equal spreads.
static int64_t widest_axis(emeans_coords c, const int64_t *idx, int64_t lo, int64_t hi) {
	int64_t best = 0;
	double best_spread = -1;
	for (int64_t a = 0; a < c.d; a++) {
		double mn = INFINITY, mx = -INFINITY;
		for (int64_t i = lo; i < hi; i++) {
			double v = coord(c, idx[i], a);
			mn = fmin(mn, v);
			mx = fmax(mx, v);
		}
		if (mx - mn > best_spread) {
			best_spread = mx - mn;
			best = a;
		}
	}
	return best;
}

typedef struct {
	emeans_coords c;
	int64_t *idx;
	int64_t leaf;
	int8_t *axis;
	double *split;
	int64_t *starts;
	int64_t leaves;
	int (*interrupted)(void *ctx); // NULL: never asked
	void *interrupt_ctx;
	int stopped; // interrupted: the order and the leaves are incomplete
} kd_build;

// Ranges of at least this many rows ask whether the query was interrupted before they are split: ordering 10^8
// rows takes tens of seconds, a range of 2^16 well under a millisecond.
#define KD_CHECK_ROWS 65536

static int kd_interrupted(kd_build *b, int64_t lo, int64_t hi) {
	b->stopped = b->stopped || (hi - lo >= KD_CHECK_ROWS && b->interrupted && b->interrupted(b->interrupt_ctx));
	return b->stopped;
}

static void build_range(kd_build *b, int64_t lo, int64_t hi, int64_t node) {
	if (kd_interrupted(b, lo, hi)) {
		return;
	}
	if (hi - lo <= b->leaf) {
		if (b->starts) {
			b->starts[b->leaves] = lo;
		}
		b->leaves++;
		return;
	}
	int64_t axis = widest_axis(b->c, b->idx, lo, hi), mid = lo + (hi - lo) / 2;
	select_nth(b->c, axis, b->idx, lo, hi, mid);
	if (b->axis) {
		b->axis[node] = (int8_t)axis;
		b->split[node] = coord(b->c, b->idx[mid], axis);
	}
	build_range(b, lo, mid, 2 * node);
	build_range(b, mid, hi, 2 * node + 1);
}

// Splitting halves a range of size m into floor(m / 2) and ceil(m / 2) until it is at most leaf, so a
// node at depth t holds at most ceil(n / 2^t) points; internal nodes are numbered below 2^depth.
int64_t emeans_kd_nodes(int64_t n, int64_t leaf) {
	int64_t slots = 1, size = n;
	while (size > leaf) {
		size = size - size / 2;
		slots *= 2;
	}
	return slots;
}

// A leaf comes from splitting a range of more than leaf points, so it holds at least (leaf + 1) / 2.
int64_t emeans_kd_max_leaves(int64_t n, int64_t leaf) {
	return n <= leaf ? 1 : n / ((leaf + 1) / 2);
}

int64_t emeans_kd_order(emeans_coords c, int64_t *idx, int64_t n, int64_t leaf, int8_t *axis, double *split,
                        int64_t *starts) {
	kd_build b = {c, idx, leaf, axis, split, starts, 0, NULL, NULL, 0};
	build_range(&b, 0, n, 1);
	if (starts) {
		starts[b.leaves] = n;
	}
	return b.leaves;
}

//===--------------------------------------------------------------------===//
// Nearest centroid
//===--------------------------------------------------------------------===//

int emeans_kdtree_build(emeans_kdtree *t, const double *c, int64_t k, int64_t d, char *err) {
	int64_t slots = emeans_kd_nodes(k, CENTROID_LEAF);
	*t = (emeans_kdtree) {c, k, d, emeans_malloc((size_t)k * sizeof(int64_t)), emeans_malloc((size_t)slots),
	                      emeans_malloc((size_t)slots * sizeof(double))};
	if (!t->idx || !t->axis || !t->split) {
		emeans_kdtree_free(t);
		return emeans_error(err, "out of memory");
	}
	for (int64_t j = 0; j < k; j++) {
		t->idx[j] = j;
	}
	emeans_kd_order((emeans_coords) {NULL, c, d}, t->idx, k, CENTROID_LEAF, t->axis, t->split, NULL);
	return 0;
}

void emeans_kdtree_free(emeans_kdtree *t) {
	free(t->idx);
	free(t->axis);
	free(t->split);
	t->idx = NULL;
	t->axis = NULL;
	t->split = NULL;
}

typedef struct {
	const emeans_kdtree *t;
	const double *q;
	double best;
	int64_t label;
} kd_query;

static void scan_leaf(kd_query *s, int64_t lo, int64_t hi) {
	for (int64_t i = lo; i < hi; i++) {
		int64_t j = s->t->idx[i];
		double d = emeans_sq_dist_d(s->q, s->t->c + j * s->t->d, s->t->d);
		if (d < s->best || (d == s->best && j < s->label)) {
			s->best = d;
			s->label = j;
		}
	}
}

// The near side first; the far side unless its splitting plane is already farther than the best.
static void search(kd_query *s, int64_t lo, int64_t hi, int64_t node) {
	if (hi - lo <= CENTROID_LEAF) {
		scan_leaf(s, lo, hi);
		return;
	}
	int64_t mid = lo + (hi - lo) / 2;
	double diff = s->q[s->t->axis[node]] - s->t->split[node];
	int left_first = diff < 0;
	if (left_first) {
		search(s, lo, mid, 2 * node);
	} else {
		search(s, mid, hi, 2 * node + 1);
	}
	if (diff * diff * (1.0 - EMEANS_BOUND_MARGIN) > s->best) {
		return;
	}
	if (left_first) {
		search(s, mid, hi, 2 * node + 1);
	} else {
		search(s, lo, mid, 2 * node);
	}
}

int64_t emeans_kdtree_nearest(const emeans_kdtree *t, const double *q) {
	kd_query s = {t, q, INFINITY, -1};
	search(&s, 0, t->k, 1);
	return s.label;
}

//===--------------------------------------------------------------------===//
// k-means++ in blocks
//===--------------------------------------------------------------------===//

int64_t emeans_seed_blocks_room(int64_t n) {
	return emeans_kd_max_leaves(n, SEED_LEAF);
}

static void block_box(emeans_seed_blocks *sb, int64_t b) {
	float *lo = sb->box + 2 * sb->d * b, *hi = lo + sb->d;
	for (int64_t t = 0; t < sb->d; t++) {
		lo[t] = INFINITY;
		hi[t] = -INFINITY;
	}
	for (int64_t q = sb->start[b]; q < sb->start[b + 1]; q++) {
		const float *r = sb->x + sb->order[q] * sb->d;
		for (int64_t t = 0; t < sb->d; t++) {
			lo[t] = fminf(lo[t], r[t]);
			hi[t] = fmaxf(hi[t], r[t]);
		}
	}
}

// Blocks boxed between interrupt checks.
#define BOX_CHECK_BLOCKS 4096

static int boxes_interrupted(const emeans_seed_blocks *sb, int64_t b) {
	return b % BOX_CHECK_BLOCKS == 0 && sb->interrupted && sb->interrupted(sb->interrupt_ctx);
}

void emeans_seed_blocks_prepare(emeans_seed_blocks *sb) {
	for (int64_t i = 0; i < sb->n; i++) {
		sb->order[i] = i;
	}
	kd_build k = {{sb->x, NULL, sb->d}, sb->order, SEED_LEAF, NULL, NULL, sb->start, 0, sb->interrupted,
	              sb->interrupt_ctx, 0};
	build_range(&k, 0, sb->n, 1);
	sb->start[k.leaves] = sb->n;
	sb->blocks = k.leaves;
	sb->stopped = k.stopped;
	for (int64_t b = 0; !sb->stopped && b < sb->blocks; b++) {
		sb->stopped = boxes_interrupted(sb, b);
		block_box(sb, b);
	}
}

// Squared distance from c to block b's box: per coordinate no more than any row's difference from c, so
// (with the margin) no more than any row's emeans_sq_dist.
static double box_sq_dist(const emeans_seed_blocks *sb, int64_t b, const float *c) {
	const float *lo = sb->box + 2 * sb->d * b, *hi = lo + sb->d;
	double sum = 0;
	for (int64_t t = 0; t < sb->d; t++) {
		double below = (double)lo[t] - (double)c[t], above = (double)c[t] - (double)hi[t];
		double v = fmax(fmax(below, above), 0.0);
		sum += v * v;
	}
	return sum;
}

static void refresh_block(emeans_seed_blocks *sb, int64_t b, const float *c, int first) {
	double mx = 0, sum = 0;
	for (int64_t q = sb->start[b]; q < sb->start[b + 1]; q++) {
		double d = emeans_sq_dist(sb->x + sb->order[q] * sb->d, c, sb->d);
		sb->min_dist[q] = first || d < sb->min_dist[q] ? d : sb->min_dist[q];
		mx = fmax(mx, sb->min_dist[q]);
		sum += sb->min_dist[q];
	}
	sb->max[b] = mx;
	sb->sum[b] = sum;
}

double emeans_seed_blocks_update(emeans_seed_blocks *sb, const float *c, int first) {
	double total = 0;
	for (int64_t b = 0; b < sb->blocks; b++) {
		if (first || box_sq_dist(sb, b, c) * (1.0 - EMEANS_BOUND_MARGIN) < sb->max[b]) {
			refresh_block(sb, b, c, first);
		}
		total += sb->sum[b];
	}
	return total;
}

// The row of block b (which has weight) the remaining target lands on; its last row with weight if
// rounding runs past it.
static int64_t row_in_block(const emeans_seed_blocks *sb, int64_t b, double target) {
	int64_t last = sb->start[b];
	for (int64_t q = sb->start[b]; q < sb->start[b + 1]; q++) {
		double w = sb->min_dist[q];
		last = w > 0 ? q : last;
		target -= w;
		if (target <= 0 && w > 0) {
			return sb->order[q];
		}
	}
	return sb->order[last];
}

int64_t emeans_seed_blocks_draw(const emeans_seed_blocks *sb, double target) {
	int64_t last = 0;
	for (int64_t b = 0; b < sb->blocks; b++) {
		last = sb->sum[b] > 0 ? b : last;
		if (target <= sb->sum[b] && sb->sum[b] > 0) {
			return row_in_block(sb, b, target);
		}
		target -= sb->sum[b];
	}
	return row_in_block(sb, last, INFINITY);
}
