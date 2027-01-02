// emeans_agg(points, k [, nepochs [, seed]]) -> STRUCT(centroids DOUBLE[][], obj DOUBLE[], batch_size BIGINT,
//                                                   alpha0 DOUBLE, n_splits BIGINT, n BIGINT, geographic BOOLEAN)
//
// An aggregate: the e-means clustering of a group's points, for GROUP BY and as a window function over a
// partition (... OVER (PARTITION BY region)). points is a POINT GEOMETRY or a vector (FLOAT[] or DOUBLE[]).
// With a geographic CRS (OGC:CRS84, EPSG:4326 and others, see geo.h; x is longitude) the points are
// clustered on the sphere and the centroids are [longitude, latitude]; otherwise on (x, y), or on the
// vector. NULL points are skipped, and a group of none gives NULL. The points are sorted before
// clustering, so the result does not depend on the order rows arrive in. Label rows with
// emeans_assign_point(point, centroids) for geometries, emeans_assign(vector, centroids) for vectors.
//
// The state and the callbacks; src/cpp/emeans_agg.cpp registers the aggregate, with a bind that takes
// emeans_max_work, emeans_threads and the query (emeans_agg_context), so a fit is limited, threaded and
// interruptible as emeans() is.

#include "duckdb.h"

#include "assign.h"
#include "emeans_agg.h"
#include "emeans.h"
#include "emeans_functions.h"
#include "emeans_query.h"
#include "geo.h"
#include "seed.h"
#include "spatial.h"
#include "vec_io.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_FIELDS 7

// Points of a full block, or that Combine took over from another state: a block of n x dim values (value_size),
// unpinned between callbacks.
typedef struct {
	emeans_block *block;
	int64_t n;
} agg_part;

// A group's points live in emeans_mem.h blocks, dim values each as given: (x, y) or (longitude, latitude) as
// doubles, or the vector as the float32 values the list reader gives (value_size). Update appends to the
// state's own block (own of cap rows), which doubles up to DuckDB's block size and then joins the parts, unpinned
// (seal), so a group of any size needs no large allocation and holds one block in memory. Combine moves the source's
// blocks onto the target's parts without copying a point. A callback pins the states it touches and unpins them before
// it returns, so between callbacks the buffer manager may write every block to temp_directory (pin_list).
//
// Finalize asks DuckDB's memory manager for what a fit in memory takes (emeans_reserve). If it gets it, it reads the
// points into one float32 matrix and sorts and fits that; if not, emeans_fit_external does the same with the rows in
// blocks that can be spilled. Both give the same result to the bit, so it does not depend on the memory there is.
typedef struct {
	emeans_block *block;
	void *rows; // the block's data while pinned, NULL otherwise
	int64_t own, cap, dim;
	int64_t n; // own and parts together
	agg_part *parts;
	int64_t n_parts, parts_cap;
	int64_t k;
	double nepochs;
	uint32_t seed;
	int geographic;
	int geometry; // the points were POINT geometries
	int has_args;
	int listed;     // on the pin_list of the running callback
	int contiguous; // never sealed: emeans_cluster_id labels its points in one block
} agg_state;

// Bytes per stored value: geometries keep their coordinates in double, vectors their float32 values.
static size_t value_size(const agg_state *s) {
	return s->geometry ? sizeof(double) : sizeof(float);
}

//===--------------------------------------------------------------------===//
// Pinning
//===--------------------------------------------------------------------===//

// The states one callback has touched, each once; unpin_all unpins the block that each has by then.
typedef struct {
	emeans_mem *mem;
	agg_state **states;
	idx_t n;
	emeans_blocks *owner; // of the blocks the states get (emeans_block_own)
} pin_list;

static void list_state(agg_state *s, pin_list *pins) {
	if (!s->listed) {
		pins->states[pins->n++] = s;
		s->listed = 1;
	}
}

static int pin_state(agg_state *s, pin_list *pins, char *err) {
	if (!s->block || s->rows) {
		return 0;
	}
	if (emeans_block_pin(s->block, err)) {
		return 1;
	}
	s->rows = emeans_block_data(s->block);
	list_state(s, pins);
	return 0;
}

static void unpin_all(pin_list *pins) {
	for (idx_t i = 0; i < pins->n; i++) {
		agg_state *s = pins->states[i];
		if (s->block) { // none when it has just been sealed
			emeans_block_unpin(s->block);
		}
		s->rows = NULL;
		s->listed = 0;
	}
	pins->n = 0;
}

//===--------------------------------------------------------------------===//
// Building a state
//===--------------------------------------------------------------------===//

// The arguments of a row or of another state: the first fixes them, and they may not change.
static int set_args(agg_state *s, int64_t k, double nepochs, uint32_t seed, int geographic, char *err) {
	if (!s->has_args) {
		s->k = k;
		s->nepochs = nepochs;
		s->seed = seed;
		s->geographic = geographic;
		s->has_args = 1;
		return 0;
	}
	if (s->k != k || s->nepochs != nepochs || s->seed != seed || s->geographic != geographic) {
		return emeans_error(err, "k, nepochs and seed must be the same for every row of a group");
	}
	return 0;
}

// Room for `need` parts on s.
static int reserve_parts(agg_state *s, int64_t need, char *err) {
	if (need <= s->parts_cap) {
		return 0;
	}
	int64_t cap = need > 2 * s->parts_cap ? need : 2 * s->parts_cap;
	agg_part *grown = emeans_array_realloc(s->parts, cap, 1, sizeof(agg_part));
	if (!grown) {
		return emeans_error(err, "out of memory");
	}
	s->parts = grown;
	s->parts_cap = cap;
	return 0;
}

// The points that fill a block: as many as fit in DuckDB's block size, at least one.
static int64_t full_block(const agg_state *s, const pin_list *pins) {
	if (s->contiguous) {
		return INT64_MAX;
	}
	int64_t fit = (int64_t)(emeans_mem_block_bytes(pins->mem) / ((size_t)s->dim * value_size(s)));
	return fit > 0 ? fit : 1;
}

// A pinned block for cap points; a full one has exactly DuckDB's block size (emeans_mem_block_bytes).
static emeans_block *points_block(const agg_state *s, int64_t cap, int64_t full, emeans_mem *mem, char *err) {
	size_t block = emeans_mem_block_bytes(mem), size = value_size(s);
	if (cap == full && (size_t)s->dim * size <= block) {
		return emeans_block_alloc(mem, block, err);
	}
	return emeans_array_block(mem, cap, s->dim, size, err);
}

// A block for at least `need` points, doubling up to `full`, with the points so far copied over. s is pinned (or has
// no block yet), and the new block is pinned and on the list.
static int grow(agg_state *s, int64_t need, int64_t full, pin_list *pins, char *err) {
	int64_t cap = need > 2 * s->cap ? need : 2 * s->cap;
	cap = cap < full ? cap : full;
	emeans_block *grown = points_block(s, cap, full, pins->mem, err);
	if (!grown) {
		return 1;
	}
	emeans_block_own(pins->owner, grown);
	void *rows = emeans_block_data(grown);
	if (s->own) {
		memcpy(rows, s->rows, (size_t)(s->own * s->dim) * value_size(s));
	}
	list_state(s, pins);
	emeans_block_free(s->block);
	s->block = grown;
	s->rows = rows;
	s->cap = cap;
	return 0;
}

// The own block, full and pinned, becomes a part, and the state has no own block until the next point.
static int seal(agg_state *s, char *err) {
	if (reserve_parts(s, s->n_parts + 1, err)) {
		return 1;
	}
	emeans_block_unpin(s->block);
	s->parts[s->n_parts++] = (agg_part) {s->block, s->own};
	s->block = NULL;
	s->rows = NULL;
	s->own = s->cap = 0;
	return 0;
}

static int set_dim(agg_state *s, int64_t dim, char *err) {
	if (s->dim != 0 && s->dim != dim) {
		snprintf(err, EMEANS_ERR_LEN, "points have %lld dimensions, earlier ones %lld", (long long)dim,
		         (long long)s->dim);
		return 1;
	}
	s->dim = dim;
	return 0;
}

// Room for more points on s's own block, pinned: how many of `count`, or 0 with an error.
static int64_t make_room(agg_state *s, int64_t count, int64_t full, pin_list *pins, char *err) {
	if (pin_state(s, pins, err) || (s->own == full && seal(s, err))) {
		return 0;
	}
	int64_t take = count < full - s->own ? count : full - s->own;
	return s->own + take > s->cap && grow(s, s->own + take, full, pins, err) ? 0 : take;
}

// count rows of dim values (value_size) onto s's own block, growing it and sealing it when it is full.
static int append_rows(agg_state *s, const void *rows, int64_t count, int64_t dim, pin_list *pins, char *err) {
	if (set_dim(s, dim, err)) {
		return 1;
	}
	size_t row = (size_t)dim * value_size(s);
	const int64_t full = full_block(s, pins);
	for (int64_t done = 0; done < count;) {
		int64_t take = make_room(s, count - done, full, pins, err);
		if (take == 0) {
			return 1;
		}
		memcpy((char *)s->rows + (size_t)s->own * row, (const char *)rows + (size_t)done * row, (size_t)take * row);
		s->own += take;
		s->n += take;
		done += take;
	}
	return 0;
}

// The GEOMETRY argument's CRS: geographic or not.
static int column_is_geographic(duckdb_vector vec) {
	duckdb_logical_type type = duckdb_vector_get_column_type(vec);
	char *crs = duckdb_get_type_id(type) == DUCKDB_TYPE_GEOMETRY ? duckdb_geometry_type_get_crs(type) : NULL;
	int geographic = emeans_crs_is_geographic(crs);
	duckdb_free(crs);
	duckdb_destroy_logical_type(&type);
	return geographic;
}

static int is_geometry(duckdb_vector vec) {
	duckdb_logical_type type = duckdb_vector_get_column_type(vec);
	int geometry = duckdb_get_type_id(type) == DUCKDB_TYPE_GEOMETRY;
	duckdb_destroy_logical_type(&type);
	return geometry;
}

// What reaches the ANY overload must be a GEOMETRY or a list of numbers (an INTEGER[] literal, say).
static int check_points_type(duckdb_vector vec, char *err) {
	if (is_geometry(vec) || emeans_is_numeric_list(vec)) {
		return 0;
	}
	return emeans_error(err, "points must be POINT geometries or lists of numbers");
}

// One POINT geometry's coordinates into xy. Returns 0, 1 to skip an empty point, or 2 with an error.
static int read_geometry(duckdb_vector vec, idx_t row, int geographic, double *xy, char *err) {
	duckdb_string_t s = ((duckdb_string_t *)duckdb_vector_get_data(vec))[row];
	int kind = emeans_wkb_point((const uint8_t *)duckdb_string_t_data(&s), duckdb_string_t_length(s), &xy[0], &xy[1]);
	if (kind != EMEANS_WKB_POINT) {
		return kind == EMEANS_WKB_EMPTY ? 1
		                                : 2 * emeans_error(err, "takes POINT geometries; use ST_Centroid for others");
	}
	if (geographic && (xy[1] < -90 || xy[1] > 90)) {
		snprintf(err, EMEANS_ERR_LEN, "latitude %g is outside [-90, 90]; geographic points are (longitude, latitude)",
		         xy[1]);
		return 2;
	}
	return 0;
}

// The chunk's argument columns (points, k, nepochs, seed), looked up once per chunk: their data and validity.
// A column the call leaves out has neither.
#define N_ARGS 4
typedef struct {
	const void *data[N_ARGS];
	uint64_t *validity[N_ARGS];
	idx_t count;
} arg_columns;

static void arg_columns_init(arg_columns *a, duckdb_data_chunk input) {
	a->count = duckdb_data_chunk_get_column_count(input);
	for (idx_t col = 0; col < N_ARGS && col < a->count; col++) {
		duckdb_vector vec = duckdb_data_chunk_get_vector(input, col);
		a->data[col] = duckdb_vector_get_data(vec);
		a->validity[col] = duckdb_vector_get_validity(vec);
	}
}

static bool arg_valid(const arg_columns *a, idx_t col, idx_t row) {
	return col < a->count && duckdb_validity_row_is_valid(a->validity[col], row);
}

static int read_args(const arg_columns *a, idx_t row, int64_t *k, double *nepochs, uint32_t *seed, char *err) {
	*k = ((const int64_t *)a->data[1])[row];
	*nepochs = arg_valid(a, 2, row) ? ((const double *)a->data[2])[row] : 5.0;
	int64_t s = arg_valid(a, 3, row) ? ((const int64_t *)a->data[3])[row] : 1234;
	if (s < 0 || s > (int64_t)UINT32_MAX) {
		snprintf(err, EMEANS_ERR_LEN, "seed must be in [0, 4294967295], got %lld", (long long)s);
		return 1;
	}
	*seed = (uint32_t)s;
	return 0;
}

typedef struct {
	duckdb_vector points;
	int geometry;
	int geographic;
	arg_columns args;
	emeans_list_reader reader; // the points, when they are vectors
	emeans_buffer buf; // a vector point, as read: stored as it is
	double xy[2];      // a geometry point, as read
	pin_list pins;
} update_ctx;

// The row's point in *point (ctx->xy or ctx->buf). Returns 0, 1 to skip it, or 2 with an error.
static int read_point(update_ctx *ctx, idx_t row, const void **point, int64_t *dim, char *err) {
	if (ctx->geometry) {
		*dim = 2;
		*point = ctx->xy;
		return read_geometry(ctx->points, row, ctx->geographic, ctx->xy, err);
	}
	*point = NULL;
	if (emeans_list_reader_vector(&ctx->reader, row, &ctx->buf, dim, err)) {
		return 2;
	}
	*point = ctx->buf.data;
	return 0;
}

static int update_row(idx_t row, update_ctx *ctx, agg_state *s, char *err) {
	if (!arg_valid(&ctx->args, 0, row) || !arg_valid(&ctx->args, 1, row)) {
		return 0;
	}
	int64_t k, dim = 0;
	double nepochs;
	uint32_t seed;
	const void *point;
	int rc = read_point(ctx, row, &point, &dim, err);
	if (rc != 0) {
		return rc == 2;
	}
	s->geometry = ctx->geometry;
	return read_args(&ctx->args, row, &k, &nepochs, &seed, err) ||
	       set_args(s, k, nepochs, seed, ctx->geographic, err) || append_rows(s, point, 1, dim, &ctx->pins, err);
}

// The context for a chunk's rows. Returns 0, or 1 with err when the points are neither geometries nor lists of
// numbers; the context is to be freed either way.
static int update_ctx_init(update_ctx *ctx, duckdb_data_chunk input, pin_list pins, char *err) {
	memset(ctx, 0, sizeof(*ctx));
	ctx->points = duckdb_data_chunk_get_vector(input, 0);
	ctx->geometry = is_geometry(ctx->points);
	ctx->geographic = column_is_geographic(ctx->points);
	ctx->pins = pins;
	arg_columns_init(&ctx->args, input);
	if (check_points_type(ctx->points, err)) {
		return 1;
	}
	if (!ctx->geometry) {
		emeans_list_reader_init(&ctx->reader, ctx->points);
	}
	return 0;
}

static void update_ctx_free(update_ctx *ctx) {
	unpin_all(&ctx->pins);
	emeans_buffer_free(&ctx->buf);
}

int emeans_agg_update(duckdb_data_chunk input, void **states, const emeans_agg_context *c, char *err) {
	idx_t count = duckdb_data_chunk_get_size(input);
	pin_list pins = {c->mem, malloc((count ? count : 1) * sizeof(agg_state *)), 0, c->owner};
	if (!pins.states) {
		return emeans_error(err, "out of memory");
	}
	update_ctx ctx;
	int rc = update_ctx_init(&ctx, input, pins, err);
	for (idx_t row = 0; rc == 0 && row < count; row++) {
		rc = update_row(row, &ctx, (agg_state *)states[row], err);
	}
	update_ctx_free(&ctx);
	free(pins.states);
	return rc;
}

// The source's own block, then its parts, in that order: the order its points would have been copied in.
static void move_parts(agg_state *src, agg_state *dst) {
	if (src->block) {
		dst->parts[dst->n_parts++] = (agg_part) {src->block, src->own};
	}
	for (int64_t p = 0; p < src->n_parts; p++) {
		dst->parts[dst->n_parts++] = src->parts[p];
	}
	dst->n += src->n;
	free(src->parts);
	memset(src, 0, sizeof(*src));
}

typedef struct {
	agg_state *dst;
	int64_t n, dim; // of the block being copied
	pin_list *pins;
	char *err;
} copy_ctx;

static int copy_rows(const void *rows, void *arg) {
	copy_ctx *c = arg;
	return append_rows(c->dst, rows, c->n, c->dim, c->pins, c->err);
}

static int copy_block(const emeans_block *block, int64_t n, copy_ctx *c) {
	c->n = n;
	return n > 0 && emeans_block_read(block, copy_rows, c, c->err);
}

// The source's points copied onto the target's own block. The source is only read, never pinned in place: a
// window's segment tree combines the same states into many frames (AggregateCombineType::PRESERVE_INPUT), on
// several threads at once.
static int copy_points(const agg_state *src, agg_state *dst, pin_list *pins, char *err) {
	copy_ctx c = {dst, 0, src->dim, pins, err};
	int rc = copy_block(src->block, src->own, &c);
	for (int64_t p = 0; rc == 0 && p < src->n_parts; p++) {
		rc = copy_block(src->parts[p].block, src->parts[p].n, &c);
	}
	return rc;
}

// The source's points become the target's. Destructive (DuckDB's hash and ungrouped aggregates): in O(1) of the
// points, their blocks change hands, unpinned. Otherwise copied, as the source must keep them.
static int combine_one(agg_state *src, agg_state *dst, int destructive, pin_list *pins, char *err) {
	if (src->n == 0) {
		return 0;
	}
	dst->geometry = src->geometry;
	if (set_args(dst, src->k, src->nepochs, src->seed, src->geographic, err) || set_dim(dst, src->dim, err)) {
		return 1;
	}
	if (!destructive) {
		return copy_points(src, dst, pins, err);
	}
	return reserve_parts(dst, dst->n_parts + src->n_parts + 1, err) || (move_parts(src, dst), 0);
}

int emeans_agg_combine(void **sources, void **targets, idx_t count, int destructive, const emeans_agg_context *c,
                       char *err) {
	agg_state *pinned[1]; // the target, when copying
	pin_list pins = {c->mem, pinned, 0, c->owner};
	int rc = 0;
	for (idx_t i = 0; rc == 0 && i < count; i++) {
		rc = combine_one((agg_state *)sources[i], (agg_state *)targets[i], destructive, &pins, err);
		unpin_all(&pins);
	}
	return rc;
}

//===--------------------------------------------------------------------===//
// Finalize
//===--------------------------------------------------------------------===//

// How the stored points become the float32 matrix the core clusters: unit vectors for a geographic CRS;
// otherwise offsets from the smallest coordinates, so that projected coordinates keep their precision (a
// northing of 6,500,000 m is only good to 0.5 m as a float) and the result does not depend on row order.
typedef struct {
	int64_t dim;      // of the clustered matrix
	double origin[2]; // planar points: subtracted before, added back after
	int planar;
} layout;

// Calls fn on each block of s's points in turn: the own block (pinned by the caller), then each part, pinned
// while fn reads it.
typedef void (*rows_fn)(const agg_state *s, const void *rows, int64_t n, void *arg);

static int each_block(agg_state *s, rows_fn fn, void *arg, char *err) {
	fn(s, s->rows, s->own, arg);
	for (int64_t p = 0; p < s->n_parts; p++) {
		if (emeans_block_pin(s->parts[p].block, err)) {
			return 1;
		}
		fn(s, emeans_block_data(s->parts[p].block), s->parts[p].n, arg);
		emeans_block_unpin(s->parts[p].block);
	}
	return 0;
}

// Planar points: the smallest coordinates.
static void lower_origin(const agg_state *s, const void *points, int64_t n, void *arg) {
	const double *rows = points;
	layout *l = arg;
	for (int64_t i = 0; i < n; i++) {
		l->origin[0] = rows[i * s->dim] < l->origin[0] ? rows[i * s->dim] : l->origin[0];
		l->origin[1] = rows[i * s->dim + 1] < l->origin[1] ? rows[i * s->dim + 1] : l->origin[1];
	}
}

// s is pinned. Returns 0, or 1 with err when a part cannot be read back.
static int make_layout(agg_state *s, int geometry, layout *l, char *err) {
	*l = (layout) {s->geographic ? 3 : s->dim, {INFINITY, INFINITY}, geometry && !s->geographic};
	if (!l->planar) {
		l->origin[0] = l->origin[1] = 0;
		return 0;
	}
	return each_block(s, lower_origin, l, err);
}

typedef struct {
	const layout *l;
	float *x; // where the next block's rows go
} matrix_fill;

// Points: unit vectors on the sphere, or offsets from the origin.
static void points_to_matrix(const agg_state *s, const double *rows, int64_t n, const matrix_fill *f) {
	for (int64_t i = 0; i < n; i++) {
		const double *r = rows + i * s->dim;
		if (s->geographic) {
			emeans_lonlat_to_unit(r[0], r[1], f->x + i * 3);
			continue;
		}
		for (int64_t t = 0; t < s->dim; t++) {
			f->x[i * s->dim + t] = (float)(r[t] - (f->l->planar && t < 2 ? f->l->origin[t] : 0.0));
		}
	}
}

// Vectors are stored as the float32 values the matrix takes.
static void rows_to_matrix(const agg_state *s, const void *rows, int64_t n, void *arg) {
	matrix_fill *f = arg;
	if (s->geometry) {
		points_to_matrix(s, rows, n, f);
	} else if (n > 0) { // a state with only combined parts has no own rows: rows is NULL
		memcpy(f->x, rows, (size_t)(n * s->dim) * sizeof(float));
	}
	f->x += n * f->l->dim;
}

static int to_matrix(agg_state *s, const layout *l, float *x, char *err) {
	matrix_fill f = {l, x};
	return each_block(s, rows_to_matrix, &f, err);
}

// The centroids for output: [longitude, latitude] for geographic runs, (x, y) or the vector otherwise.
static double *output_centroids(const agg_state *s, const layout *l, const float *c, int64_t *cols) {
	*cols = s->geographic ? 2 : s->dim;
	double *out = emeans_array_malloc(s->k, *cols, sizeof(double));
	for (int64_t j = 0; out && j < s->k; j++) {
		if (s->geographic) {
			emeans_unit_to_lonlat(c + j * 3, &out[j * 2], &out[j * 2 + 1]);
			continue;
		}
		for (int64_t t = 0; t < s->dim; t++) {
			out[j * s->dim + t] = (double)c[j * s->dim + t] + (l->planar && t < 2 ? l->origin[t] : 0.0);
		}
	}
	return out;
}

static int write_result(duckdb_vector result, idx_t row, const agg_state *s, const layout *l, const emeans_output *o,
                        char *err) {
	int64_t cols;
	double *centroids = output_centroids(s, l, o->centroids, &cols);
	int rc = !centroids ? emeans_error(err, "out of memory")
	                    : emeans_write_matrix_f64(duckdb_struct_vector_get_child(result, 0), row, centroids, s->k, cols,
	                                              err) ||
	                          emeans_write_doubles(duckdb_struct_vector_get_child(result, 1), row, o->obj,
	                                               o->recipe.n_passes, err);
	free(centroids);
	((int64_t *)duckdb_vector_get_data(duckdb_struct_vector_get_child(result, 2)))[row] = o->recipe.batch_size;
	((double *)duckdb_vector_get_data(duckdb_struct_vector_get_child(result, 3)))[row] = o->recipe.alpha0;
	((int64_t *)duckdb_vector_get_data(duckdb_struct_vector_get_child(result, 4)))[row] = o->n_splits;
	((int64_t *)duckdb_vector_get_data(duckdb_struct_vector_get_child(result, 5)))[row] = s->n;
	((bool *)duckdb_vector_get_data(duckdb_struct_vector_get_child(result, 6)))[row] = s->geographic != 0;
	return rc;
}

// What a fit gives back, k x dim centroids and the objective of each pass.
typedef struct {
	float *c;
	double *obj;
} fit_buffers;

static int alloc_fit(fit_buffers *b, const agg_state *s, int64_t dim, int64_t passes, char *err) {
	b->c = emeans_array_malloc(s->k, dim, sizeof(float));
	b->obj = emeans_array_malloc(passes, 1, sizeof(double));
	return !b->c || !b->obj ? emeans_error(err, "out of memory") : 0;
}

static void free_fit(fit_buffers *b) {
	free(b->c);
	free(b->obj);
}

// emeans_agg_seeding for the state's points.
static emeans_seed_method seed_method(const agg_state *s, const emeans_agg_context *c) {
	switch (c->seeding) {
	case EMEANS_AGG_SEEDING_PLUS_PLUS:
		return EMEANS_SEED_PLUS_PLUS;
	case EMEANS_AGG_SEEDING_PARALLEL:
		return EMEANS_SEED_PARALLEL;
	default:
		return emeans_choose_seeding(s->n, s->dim, s->k, c->seeding_threshold);
	}
}

static void fit_params(const agg_state *s, const emeans_agg_context *c, emeans_params *p) {
	emeans_default_params(p);
	p->nepochs = s->nepochs;
	p->seed = s->seed;
	p->spherical = s->geographic;
	p->max_work = c->max_work;
	p->threads = c->threads;
	// Unlike emeans() and the reference, k-means++ seeding, or k-means|| for many vectors: on 2-D maps, where the
	// reference turns revival off, a random start left clusters up to 25% worse than PostGIS (docs/POSTGIS.md).
	p->seeding = seed_method(s, c);
	p->allocator = emeans_mem_allocator(c->mem);
	emeans_query_attach(p, c->query);
	if (c->own_threads) {
		p->parallel = NULL; // emeans_parallel_for: DuckDB's workers may be waiting for this fit (emeans_agg.h)
	}
}

// The points as one sorted float32 matrix, a pinned block, or NULL with an error. The sort buffer goes back before the
// fit, which takes its own workspace.
static emeans_block *sorted_matrix(agg_state *s, const layout *l, emeans_mem *mem, char *err) {
	emeans_block *x = emeans_array_block(mem, s->n, l->dim, sizeof(float), err);
	emeans_block *tmp = x ? emeans_array_block(mem, s->n, l->dim, sizeof(float), err) : NULL;
	int rc = !tmp || to_matrix(s, l, emeans_block_data(x), err);
	if (rc == 0) {
		emeans_sort_rows(emeans_block_data(x), emeans_block_data(tmp), s->n, l->dim);
	}
	emeans_block_free(tmp);
	if (rc) {
		emeans_block_free(x);
		return NULL;
	}
	return x;
}

static int fit_in_memory(agg_state *s, const layout *l, const emeans_params *p, emeans_mem *mem, emeans_output *out,
                         char *err) {
	emeans_block *x = sorted_matrix(s, l, mem, err);
	int rc = !x || emeans_fit(emeans_block_data(x), s->n, l->dim, s->k, p, out, err) != EMEANS_OK;
	emeans_block_free(x);
	return rc;
}

// The points for emeans_fit_external, in the order of each_block: the own block (pinned by the caller), then the
// parts, pinned while they are read.
typedef struct {
	agg_state *s;
	const layout *l;
	int64_t part; // -1: the own block
	int64_t at;   // rows of it already read
} points_source;

static int read_part(points_source *src, int64_t count, float *rows, char *err) {
	agg_state *s = src->s;
	emeans_block *b = src->part < 0 ? NULL : s->parts[src->part].block;
	if (b && emeans_block_pin(b, err)) {
		return 1;
	}
	const char *data = b ? emeans_block_data(b) : s->rows;
	matrix_fill fill = {src->l, rows};
	rows_to_matrix(s, data + (size_t)(src->at * s->dim) * value_size(s), count, &fill);
	if (b) {
		emeans_block_unpin(b);
	}
	src->at += count;
	return 0;
}

static int next_points(void *ctx, float *rows, int64_t max, int64_t *count, char *err) {
	points_source *src = ctx;
	const agg_state *s = src->s;
	int64_t left = (src->part < 0 ? s->own : s->parts[src->part].n) - src->at;
	while (left == 0 && src->part + 1 < s->n_parts) {
		src->part++;
		src->at = 0;
		left = s->parts[src->part].n;
	}
	*count = left < max ? left : max;
	return *count > 0 && read_part(src, *count, rows, err);
}

static int fit_external(agg_state *s, const layout *l, const emeans_params *p, emeans_mem *mem, double budget,
                        emeans_output *out, char *err) {
	points_source points = {s, l, -1, 0};
	emeans_row_source source = {next_points, &points};
	emeans_store store = emeans_mem_store(mem);
	return emeans_fit_external(&source, s->n, l->dim, s->k, p, &store, budget, out, err) != EMEANS_OK;
}

// The seeding settings, which fit_params reads. The threshold is checked whatever the method is; NaN fails it too.
static int check_seeding(const emeans_agg_context *c, char *err) {
	if (c->seeding == EMEANS_AGG_SEEDING_BAD) {
		return emeans_error(err, "emeans_agg_seeding must be 'auto', 'kmeans++' or 'kmeans||'");
	}
	if (!(c->seeding_threshold >= 0)) {
		return emeans_error(err, "emeans_agg_seeding_threshold must be a number of bytes, 0 or more");
	}
	return 0;
}

// The fit of a state's points: in canonical form and sorted, so the result does not depend on the order
// rows arrived in. In memory when DuckDB grants what that takes, else with the rows in blocks; the result is the
// same. s is pinned; on success b holds the centroids in b->c and out describes the run.
static int fit_model(agg_state *s, const emeans_agg_context *c, const layout *l, fit_buffers *b,
                     emeans_output *out, char *err) {
	if (check_seeding(c, err)) {
		return 1;
	}
	emeans_params p;
	fit_params(s, c, &p);
	emeans_recipe recipe;
	double workspace;
	if (emeans_fit_plan(s->n, l->dim, s->k, &p, &recipe, &workspace, err) ||
	    alloc_fit(b, s, l->dim, recipe.n_passes, err)) {
		return 1;
	}
	*out = (emeans_output) {b->c, NULL, b->obj, 0, recipe};
	double matrix = (double)s->n * (double)l->dim * sizeof(float);
	double least = emeans_external_least(s->n, l->dim, s->k, &p, &recipe, emeans_mem_block_bytes(c->mem));
	emeans_grant g = emeans_reserve(c->query, matrix + (matrix > workspace ? matrix : workspace), least);
	int rc = g.fits ? fit_in_memory(s, l, &p, c->mem, out, err)
	                : fit_external(s, l, &p, c->mem, g.granted, out, err);
	emeans_reservation_free(g.held);
	return rc;
}

static int fit_state(agg_state *s, const emeans_agg_context *c, duckdb_vector result, idx_t row, char *err) {
	layout l;
	fit_buffers b = {NULL, NULL};
	emeans_output out;
	int rc = make_layout(s, s->geometry, &l, err) || fit_model(s, c, &l, &b, &out, err) ||
	         write_result(result, row, s, &l, &out, err);
	free_fit(&b);
	return rc;
}

int emeans_agg_finalize(void **states, idx_t count, duckdb_vector result, idx_t offset,
                        const emeans_agg_context *c, char *err) {
	agg_state *pinned[1];
	pin_list pins = {c->mem, pinned, 0, c->owner};
	int rc = 0;
	for (idx_t i = 0; rc == 0 && i < count; i++) {
		agg_state *s = (agg_state *)states[i];
		if (s->n == 0) {
			emeans_set_struct_null(result, offset + i, N_FIELDS);
			continue;
		}
		rc = pin_state(s, &pins, err) || fit_state(s, c, result, offset + i, err);
		unpin_all(&pins);
	}
	return rc;
}

//===--------------------------------------------------------------------===//
// emeans_cluster_id: one state per window frame (emeans_agg.h)
//===--------------------------------------------------------------------===//

size_t emeans_points_size(void) {
	return sizeof(agg_state);
}

void emeans_points_init(void *state) {
	memset(state, 0, sizeof(agg_state));
}

void emeans_points_free(void *state) {
	agg_state *s = state;
	emeans_block_free(s->block);
	for (int64_t p = 0; p < s->n_parts; p++) {
		emeans_block_free(s->parts[p].block);
	}
	free(s->parts);
}

int emeans_points_add(void *state, duckdb_data_chunk input, idx_t first, idx_t end, emeans_mem *mem, bool *kept,
                      char *err) {
	agg_state *s = state;
	agg_state *pinned[1];
	update_ctx ctx;
	s->contiguous = 1;
	int rc = update_ctx_init(&ctx, input, (pin_list) {mem, pinned, 0, NULL}, err);
	for (idx_t row = first; rc == 0 && row < end; row++) {
		int64_t before = s->n;
		rc = update_row(row, &ctx, s, err);
		kept[row - first] = s->n > before;
	}
	update_ctx_free(&ctx);
	return rc;
}

// A window state's labels, its rows split into parts on threads of the extension's own (emeans_parallel_for):
// DuckDB's workers may be waiting for this very partition. Each row is labelled alone, with the code it always
// had, so the labels do not depend on the number of parts.
typedef struct {
	const agg_state *s;
	const double *q;         // geometries: the centroids as (x, y), or as unit vectors on the sphere
	const emeans_kernel *kn; // vectors
	float *scratch;          // vectors: per part, the kernel's scratch
	int64_t part_floats;
	int32_t *labels;
	void *query;  // asked every LABEL_CHECK_ROWS rows whether the query was interrupted (emeans_query.h)
	int *stopped; // per part: set when it stopped for an interrupt (one slot each, so parts write no shared flag)
	const emeans_kdtree *tree; // geometries: over q, built once and only read by the parts
} label_job;

// Rows labelled between interrupt checks: CLAUDE.md asks a check of every loop over the rows, and a block of 64 rows
// against 1,024 centroids on the sphere takes a few milliseconds.
#define LABEL_CHECK_ROWS 64

// Labels as emeans_assign_point gives them for emeans_agg's centroids: the nearest by squared distance in double
// (emeans_sq_dist_d), the lowest index among equally near ones, found with the kd-tree over the centroids instead
// of a scan of all k (#38). Planar: on (x, y).
static void planar_rows(const label_job *job, int64_t lo, int64_t hi) {
	const agg_state *s = job->s;
	const double *rows = s->rows;
	for (int64_t i = lo; i < hi; i++) {
		job->labels[i] = (int32_t)emeans_kdtree_nearest(job->tree, rows + 2 * i) + 1;
	}
}

// The same along the sphere: on the unit vectors, by chord length, which orders centroids as the great-circle
// distance does, so no atan2 per pair.
static void geographic_rows(const label_job *job, int64_t lo, int64_t hi) {
	const agg_state *s = job->s;
	const double *rows = s->rows;
	for (int64_t i = lo; i < hi; i++) {
		double p[3];
		emeans_lonlat_to_unit_d(rows[2 * i], rows[2 * i + 1], p);
		job->labels[i] = (int32_t)emeans_kdtree_nearest(job->tree, p) + 1;
	}
}

// Vectors as emeans_assign labels them: the float32 kernel against the float centroids, one row per call.
static void vector_rows(const label_job *job, int64_t lo, int64_t hi, float *scratch) {
	const float *rows = job->s->rows;
	for (int64_t i = lo; i < hi; i++) {
		emeans_kernel_nearest(job->kn, rows, &i, 1, &job->labels[i], scratch);
		job->labels[i]++;
	}
}

static void label_rows(const label_job *job, int part, int64_t lo, int64_t hi) {
	if (!job->s->geometry) {
		vector_rows(job, lo, hi, job->scratch + part * job->part_floats);
	} else if (job->s->geographic) {
		geographic_rows(job, lo, hi);
	} else {
		planar_rows(job, lo, hi);
	}
}

static void label_part(void *arg, int part, int parts) {
	const label_job *job = arg;
	int64_t hi = job->s->n * (part + 1) / parts;
	for (int64_t lo = job->s->n * part / parts; lo < hi; lo += LABEL_CHECK_ROWS) {
		if (emeans_query_interrupted(job->query)) {
			job->stopped[part] = 1;
			return;
		}
		label_rows(job, part, lo, hi - lo < LABEL_CHECK_ROWS ? hi : lo + LABEL_CHECK_ROWS);
	}
}

// As many parts as the labelling has work for (n x k x dimension), at least 4e6 units each, at most `threads`.
static int label_parts(const agg_state *s, int threads) {
	double by_work = (double)s->n * (double)s->k * (double)(s->geometry ? 3 : s->dim) / 4e6;
	int most = threads < EMEANS_MAX_THREADS ? threads : EMEANS_MAX_THREADS;
	return by_work < (double)most ? (by_work < 1 ? 1 : (int)by_work) : most;
}

static int label_vectors(label_job *job, const float *c, int parts, char *err) {
	const agg_state *s = job->s;
	job->part_floats = emeans_kernel_scratch(s->dim);
	float *ct = emeans_array_malloc(s->k, s->dim, sizeof(float)), *bias = emeans_array_malloc(s->k, 1, sizeof(float));
	job->scratch = emeans_array_malloc(parts, job->part_floats, sizeof(float));
	int rc = !ct || !bias || !job->scratch ? emeans_error(err, "out of memory") : 0;
	if (rc == 0) {
		emeans_kernel kn;
		emeans_kernel_init(&kn, ct, bias, s->k, s->dim, 0);
		for (int64_t j = 0; j < s->k; j++) {
			emeans_kernel_set(&kn, j, c + j * s->dim);
		}
		job->kn = &kn;
		emeans_parallel_for(label_part, job, parts);
	}
	free(ct);
	free(bias);
	free(job->scratch);
	return rc;
}

// The centroids' unit vectors in q, from [longitude, latitude] pairs.
static double *unit_centroids(const double *c, int64_t k) {
	double *q = emeans_array_malloc(k, 3, sizeof(double));
	for (int64_t j = 0; q && j < k; j++) {
		emeans_lonlat_to_unit_d(c[2 * j], c[2 * j + 1], q + 3 * j);
	}
	return q;
}

// The kd-tree over job->q (2 coordinates, or 3 on the sphere), built once, then the parts' lookups in it.
static int label_with_tree(label_job *job, int parts, char *err) {
	emeans_kdtree tree;
	if (emeans_kdtree_build(&tree, job->q, job->s->k, job->s->geographic ? 3 : 2, err)) {
		return 1;
	}
	job->tree = &tree;
	emeans_parallel_for(label_part, job, parts);
	emeans_kdtree_free(&tree);
	return 0;
}

static int label_points(label_job *job, const layout *l, const float *c, int parts, char *err) {
	int64_t cols;
	double *centroids = output_centroids(job->s, l, c, &cols);
	double *q = centroids && job->s->geographic ? unit_centroids(centroids, job->s->k) : NULL;
	int rc = !centroids || (job->s->geographic && !q) ? emeans_error(err, "out of memory") : 0;
	if (rc == 0) {
		job->q = job->s->geographic ? q : centroids;
		rc = label_with_tree(job, parts, err);
	}
	free(q);
	free(centroids);
	return rc;
}

// Whether any part stopped for an interrupt.
static int any_stopped(const int *stopped, int parts) {
	int any = 0;
	for (int p = 0; p < parts; p++) {
		any |= stopped[p];
	}
	return any;
}

// The labels, or 1 with err: out of memory, or interrupted (the caller asks emeans_query_interrupted which).
static int label_state(const agg_state *s, const layout *l, const float *c, const emeans_agg_context *ctx,
                       int32_t *labels, char *err) {
	int parts = label_parts(s, ctx->threads);
	int *stopped = calloc((size_t)parts, sizeof(int));
	if (!stopped) {
		return emeans_error(err, "out of memory");
	}
	label_job job = {s, NULL, NULL, NULL, 0, labels, ctx->query, stopped, NULL};
	int rc = s->geometry ? label_points(&job, l, c, parts, err) : label_vectors(&job, c, parts, err);
	if (rc == 0 && any_stopped(stopped, parts)) {
		rc = emeans_error(err, "interrupted while labelling");
	}
	free(stopped);
	return rc;
}

int64_t emeans_points_count(const void *state) {
	return ((const agg_state *)state)->n;
}

// A window frame's state is built by emeans_points_add alone and never combined, so it has no parts: the
// label_* functions read all n points from the own block.
int emeans_points_label(void *state, const emeans_agg_context *c, int32_t *labels, char *err) {
	agg_state *s = state;
	agg_state *pinned[1];
	pin_list pins = {c->mem, pinned, 0, c->owner};
	if (pin_state(s, &pins, err)) {
		return 1;
	}
	layout l;
	fit_buffers b = {NULL, NULL};
	emeans_output out;
	// make_layout reads the points, so after the pin
	int rc = make_layout(s, s->geometry, &l, err) || fit_model(s, c, &l, &b, &out, err) ||
	         label_state(s, &l, b.c, c, labels, err);
	free_fit(&b);
	unpin_all(&pins);
	return rc;
}
