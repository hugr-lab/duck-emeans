#pragma once

// A fit whose rows need not all be in memory (src/core/external.c): emeans_fit's result to the bit, with the rows
// in blocks that the caller may move to disk while they are not pinned. Also what external.c shares with emeans.c.

#include "emeans.h"

#include <stddef.h>
#include <stdint.h>

// Blocks that may leave memory while they are not pinned. alloc gives a pinned block (contents undefined) and its
// handle; pin may move it. Pins are not counted: a block is pinned once at a time, by one thread, though different
// blocks may be pinned and unpinned on several threads at once. read copies bytes [at, at + bytes) of a block to dst,
// on any number of threads at once. alloc and pin return NULL, and read 1, with a message in err (EMEANS_ERR_LEN
// bytes).
typedef struct {
	void *(*alloc)(void *ctx, size_t bytes, void **handle, char *err);
	void *(*pin)(void *ctx, void *handle, char *err);
	void (*unpin)(void *ctx, void *handle);
	int (*read)(void *ctx, void *handle, size_t at, size_t bytes, void *dst, char *err);
	void (*release)(void *ctx, void *handle); // pinned or not
	size_t block_bytes;                       // the size that is cheapest to move
	void *ctx;
} emeans_store;

// The rows, read once, in any order. next writes up to max rows (d floats each) to rows and their number to *count:
// 0 after the last one. Returns 0, or 1 with a message in err.
typedef struct {
	int (*next)(void *ctx, float *rows, int64_t max, int64_t *count, char *err);
	void *ctx;
} emeans_row_source;

// The result of emeans_sort_rows and then emeans_fit over the source's n rows, to the bit, in about `budget` bytes of
// pinned memory: it is a goal, not a bound. emeans_external_least is needed whatever the budget. Every pass writes its
// rows once and reads them twice; k-means++ reads the rows that may come closer once per centroid, k-means|| reads all
// of them about six times.
//
// p needs a seeding method or init: a random start is not implemented. out->labels is not used. A backend sees a
// stream (emeans_backend_state.x_stable is 0).
int emeans_fit_external(const emeans_row_source *source, int64_t n, int64_t d, int64_t k, const emeans_params *p,
                        const emeans_store *store, double budget, emeans_output *out, char *err);

// The bytes an external fit needs at least, about: a few blocks, and the larger of a pass (a batch of B x d floats, the
// centroids, 8 bytes per row for the permutation) and k-means|| (12 bytes per row and about 6 k x d floats).
double emeans_external_least(int64_t n, int64_t d, int64_t k, const emeans_params *p, const emeans_recipe *recipe,
                             size_t block_bytes);

// What emeans_fit would use for n x d rows: the recipe, and the bytes of its workspace (the rows and labels are the
// caller's). Fails as emeans_fit does for the same sizes and parameters.
int emeans_fit_plan(int64_t n, int64_t d, int64_t k, const emeans_params *p, emeans_recipe *recipe, double *workspace,
                    char *err);

//===--------------------------------------------------------------------===//
// k-means++ steps, shared with emeans.c so that both draw the same seeds
//===--------------------------------------------------------------------===//

// Rows being seeded, and centroid j, just chosen.
typedef struct {
	const float *x;
	int64_t d;
	double *min_dist;       // each row's squared distance to the nearest centroid chosen so far
	int32_t *nearest;       // that centroid
	const double *seed_gap; // squared distance from centroid j to each chosen before it
	const float *centroid;
	int64_t j;
} emeans_seed_rows;

// Whether any of rows [lo, lo + count) may be closer to centroid j than to its nearest one. Does not read x.
int emeans_seed_reaches(const emeans_seed_rows *r, int64_t lo, int64_t count);
// Lowers min_dist of rows [lo, lo + count) with centroid j (centroid 0 sets it).
void emeans_seed_lower(const emeans_seed_rows *r, int64_t lo, int64_t count);
// The draw of a row with probability proportional to its weight, over rows that come in pieces: target starts at
// u x the total, last at 0. Returns the index in weights the draw lands on, or -1 to go on with the next piece;
// after the last piece the draw is row `last` (base + index), where rounding ran past the end.
int64_t emeans_seed_land(const double *weights, int64_t count, int64_t base, double *target, int64_t *last);

// k-means++ draws walk the rows in chunks of EMEANS_DRAW_ROWS: a chunk's sum is its rows' weights added in row
// order from 0, and the total is the chunks' sums added in chunk order. A fit that recomputes only some rows' weights
// then recomputes only their chunks' sums, and every fit (emeans_fit on all rows or on blocks, emeans_fit_external)
// draws the same rows. The draw: emeans_draw_chunk finds the chunk, then emeans_seed_land its row, with last at the
// chunk's first row.
#define EMEANS_DRAW_ROWS 64
int64_t emeans_draw_chunks(int64_t n);
double emeans_draw_chunk_sum(const double *weights, int64_t count);
double emeans_draw_total(const double *chunk_sum, int64_t chunks);
// The chunk a draw with 0 < target <= total lands in, target lowered by the sums of the chunks before it. If rounding
// runs past the end, the last chunk with weight, and target becomes INFINITY (the chunk's last row with weight).
int64_t emeans_draw_chunk(const double *chunk_sum, int64_t chunks, double *target);
