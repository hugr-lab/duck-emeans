#pragma once

// SQL surface: registration of every function set, and the helpers they share.

#include "duckdb.h"
#include "emeans.h"
#include "emeans_agg.h"
#include "emeans_mem.h"

#include <stdbool.h>

// Adds one overload to a set, with an optional bind callback and extra info (the emeans_mem, for functions
// with large buffers). NULL arguments reach the callback (special handling), so optional parameters can
// treat NULL as "use the default".
bool emeans_add_overload(duckdb_scalar_function_set set, const char *name, duckdb_logical_type *params,
                         idx_t n_params, duckdb_logical_type ret, duckdb_scalar_function_t fn,
                         duckdb_scalar_function_bind_t bind, void *extra_info);
// The same for a function that fits: volatile, so DuckDB never folds a call with constant arguments while it
// binds or optimizes the query. A fold would run the whole fit there, where max_execution_time does not apply,
// and EXPLAIN and PREPARE would pay for it (test/sql/emeans_fold.test).
bool emeans_add_fit_overload(duckdb_scalar_function_set set, const char *name, duckdb_logical_type *params,
                             idx_t n_params, duckdb_logical_type ret, duckdb_scalar_function_t fn,
                             duckdb_scalar_function_bind_t bind, void *extra_info);

// Every function and setting of the extension; false if one failed to register. mem is the database's
// buffer manager (emeans_mem.h).
bool emeans_register_all(duckdb_connection connection, emeans_mem *mem);

bool emeans_register_settings(duckdb_connection connection, emeans_mem *mem);

// emeans_max_work and the thread count (emeans_threads, 0 meaning DuckDB's threads), captured at bind as
// the function's bind data by emeans_bind_settings.
typedef struct {
	double max_work;
	int threads;
	int gpu;     // emeans_gpu: EMEANS_GPU_OFF, _ON, _AUTO, or _BAD for a value that is none of them
	int seeding; // emeans_agg_seeding: EMEANS_AGG_SEEDING_*
	double seeding_threshold; // emeans_agg_seeding_threshold, bytes
	void *query; // emeans_query.h, for interrupts
} emeans_settings;
enum { EMEANS_GPU_OFF = 0, EMEANS_GPU_ON = 1, EMEANS_GPU_AUTO = 2, EMEANS_GPU_BAD = 3 };
void emeans_bind_settings(duckdb_bind_info info);
// The same from a client context, for binds on the C++ side.
void emeans_settings_read(duckdb_client_context context, emeans_settings *s);
// emeans_gpu into p: 'on' the GPU backend for every step, 'auto' for steps of at least EMEANS_GPU_MIN_WORK
// (emeans_gpu.h) when there is a GPU, 'off' none. Returns 0, or 1 with a message in err ('on' in a build or on a
// machine without a GPU, or a value that is not one of the three).
int emeans_settings_gpu(const emeans_settings *s, emeans_params *p, char *err);
bool emeans_register_recipe(duckdb_connection connection, emeans_mem *mem);
// emeans() (spherical = 0) and emeans_spherical() over a chunk of their arguments, x as LIST(LIST(FLOAT or
// DOUBLE)); the result's centroids are LIST(LIST(FLOAT)). Returns 0, or 1 with a message in err.
int emeans_cluster_chunk(duckdb_data_chunk input, duckdb_vector output, const emeans_settings *settings,
                         emeans_mem *mem, int spherical, char *err);
bool emeans_register_assign(duckdb_connection connection, emeans_mem *mem);
bool emeans_register_trace(duckdb_connection connection, emeans_mem *mem);

// emeans_assign_point(GEOMETRY, DOUBLE[][]): the scalar callback, registered with emeans_assign.
void emeans_assign_geometry(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output);
