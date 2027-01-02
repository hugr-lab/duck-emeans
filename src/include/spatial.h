#pragma once

// Spatial helpers for low-dimensional points (2-D map coordinates, or 3-D unit vectors on the sphere).
// No DuckDB dependency.
//
// emeans_kd_order puts points in the order of a kd-tree's leaves: each range is split at its median along
// its widest coordinate until it holds at most `leaf` points. k-means++ uses the leaves as blocks of rows
// with tight bounding boxes; emeans_kdtree uses the splits to find nearest centroids.
//
// emeans_kdtree_nearest is exact: it returns the label a scan over all centroids gives with
// emeans_sq_dist_d and a strict '<' (the lowest index among equally near centroids). A subtree is skipped
// only when the squared distance to its splitting plane, less a relative margin of 1e-9, exceeds the best
// distance so far; the plane is never farther than any centroid behind it, and the margin keeps that true
// after rounding, whether or not the compiler contracts the sums into fused multiply-adds.

#include <stdint.h>

// The relative margin by which a lower bound is lowered before it rules a block or subtree out.
#define EMEANS_BOUND_MARGIN 1e-9

// Points as rows of d coordinates, in float (f) or double (g); exactly one of the two is set.
typedef struct {
	const float *f;
	const double *g;
	int64_t d;
} emeans_coords;

// Squared Euclidean distance in double, summed over the coordinates in order.
double emeans_sq_dist_d(const double *a, const double *b, int64_t d);

// Slots in the axis and split arrays emeans_kd_order fills for n points (nodes are numbered from 1, the
// children of node i are 2i and 2i + 1), and an upper bound on its number of leaves.
int64_t emeans_kd_nodes(int64_t n, int64_t leaf);
int64_t emeans_kd_max_leaves(int64_t n, int64_t leaf);

// Reorders idx[0, n) into kd-tree leaf order and returns the number of leaves. axis and split
// (emeans_kd_nodes slots each) receive the tree's splits when not NULL; starts (leaves + 1 entries)
// receives the leaf boundaries when not NULL, starts[leaves] = n. leaf >= 1.
int64_t emeans_kd_order(emeans_coords c, int64_t *idx, int64_t n, int64_t leaf, int8_t *axis, double *split,
                        int64_t *starts);

// A kd-tree over k centroids in double (k x d, d <= 3), which it does not own.
typedef struct {
	const double *c;
	int64_t k, d;
	int64_t *idx;
	int8_t *axis;
	double *split;
} emeans_kdtree;

// Builds the tree with emeans_malloc; 1 with err set when out of memory. Free it with emeans_kdtree_free.
int emeans_kdtree_build(emeans_kdtree *t, const double *c, int64_t k, int64_t d, char *err);
void emeans_kdtree_free(emeans_kdtree *t);

// The 0-based index of the centroid nearest to q (d coordinates).
int64_t emeans_kdtree_nearest(const emeans_kdtree *t, const double *q);

// k-means++ over points in blocks. The rows are put in kd order and cut into blocks of at most 64 with
// their bounding boxes. A centroid lowers min_dist only for rows nearer to it than to every earlier one, so
// a block whose box is farther from it (less EMEANS_BOUND_MARGIN) than the block's largest min_dist is left
// as it is: every min_dist stays exactly what a pass over all rows with emeans_sq_dist gives. min_dist is
// kept by row, not in kd order, so the caller sums and draws from it in row order as the full pass does, and
// the seeds are the full pass's to the bit. The caller provides the arrays (n rows, room blocks from
// emeans_seed_blocks_room) and x, n, d.
typedef struct {
	const float *x;   // n x d
	int64_t n, d;
	int64_t *order;   // the rows in kd order, n
	int64_t *start;   // block b is order[start[b], start[b + 1]), room + 1
	double *min_dist; // squared distance to the nearest centroid so far, n, by row
	double *max;      // the largest min_dist of each block, room
	float *box;       // each block's box: d lows, then d highs, 2 d room
	// The chunks of chunk_rows consecutive rows in which a min_dist changed: dirty flags a chunk (zeroed, one per
	// chunk) and touched lists them, n_touched of them. The caller recomputes those chunks' sums, clears their flags
	// and n_touched.
	int64_t chunk_rows;
	uint8_t *dirty;
	int64_t *touched;
	int64_t n_touched;
	int64_t blocks;   // set by emeans_seed_blocks_prepare
	// Asked while the rows are put in order and boxed (NULL: never); when it says so, prepare stops early and sets
	// stopped, and the blocks must not be used.
	int (*interrupted)(void *ctx);
	void *interrupt_ctx;
	int stopped;
} emeans_seed_blocks;

int64_t emeans_seed_blocks_room(int64_t n);
void emeans_seed_blocks_prepare(emeans_seed_blocks *sb);

// Lowers min_dist with centroid c (first: sets it), in the blocks it can change, and adds the chunks of the rows
// whose min_dist changed to touched.
void emeans_seed_blocks_update(emeans_seed_blocks *sb, const float *c, int first);
