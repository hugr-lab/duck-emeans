#include "vec_io.h"

#include "emeans_alloc.h"
#include "recipe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

emeans_buffer emeans_managed_buffer(emeans_mem *mem) {
	return (emeans_buffer) {NULL, 0, 1, mem, NULL};
}

void emeans_buffer_free(emeans_buffer *b) {
	if (b->managed) {
		emeans_block_free(b->block);
		b->block = NULL;
	} else {
		free(b->data);
	}
	b->data = NULL;
	b->cap = 0;
}

void *emeans_array_malloc(int64_t a, int64_t b, size_t size) {
	size_t bytes;
	return emeans_array_bytes(a, b, size, &bytes) ? NULL : malloc(bytes);
}

void *emeans_array_realloc(void *p, int64_t a, int64_t b, size_t size) {
	size_t bytes;
	return emeans_array_bytes(a, b, size, &bytes) ? NULL : realloc(p, bytes);
}

emeans_block *emeans_array_block(emeans_mem *mem, int64_t a, int64_t b, size_t size, char *err) {
	size_t bytes;
	if (emeans_array_bytes(a, b, size, &bytes)) {
		emeans_error(err, "out of memory: the size does not fit in size_t");
		return NULL;
	}
	return emeans_block_alloc(mem, bytes, err);
}

// count floats fit in size_t (emeans_buffer_reserve checked).
static int reserve_block(emeans_buffer *b, size_t count, char *err) {
	emeans_block *grown = emeans_block_alloc(b->mem, count * sizeof(float), err);
	if (!grown) {
		return 1;
	}
	float *data = emeans_block_data(grown);
	if (b->cap) {
		memcpy(data, b->data, b->cap * sizeof(float));
	}
	emeans_block_free(b->block);
	b->block = grown;
	b->data = data;
	b->cap = count;
	return 0;
}

int emeans_buffer_reserve(emeans_buffer *b, int64_t rows, int64_t cols, char *err) {
	size_t bytes;
	if (emeans_array_bytes(rows, cols, sizeof(float), &bytes)) {
		return emeans_error(err, "out of memory: the size does not fit in size_t");
	}
	size_t count = bytes / sizeof(float);
	if (count <= b->cap) {
		return 0;
	}
	if (b->managed) {
		return reserve_block(b, count, err);
	}
	float *grown = realloc(b->data, count * sizeof(float));
	if (!grown) {
		return emeans_error(err, "out of memory");
	}
	b->data = grown;
	b->cap = count;
	return 0;
}

bool emeans_row_is_valid(duckdb_vector vec, idx_t row) {
	return duckdb_validity_row_is_valid(duckdb_vector_get_validity(vec), row);
}

void emeans_set_row_null(duckdb_vector vec, idx_t row) {
	duckdb_vector_ensure_validity_writable(vec);
	duckdb_validity_set_row_invalid(duckdb_vector_get_validity(vec), row);
}

void emeans_set_struct_null(duckdb_vector out, idx_t row, idx_t n_fields) {
	emeans_set_row_null(out, row);
	for (idx_t i = 0; i < n_fields; i++) {
		emeans_set_row_null(duckdb_struct_vector_get_child(out, i), row);
	}
}

//===--------------------------------------------------------------------===//
// Reading
//===--------------------------------------------------------------------===//

static void element_kind_of(duckdb_vector list_vec, emeans_list_reader *r) {
	duckdb_logical_type type = duckdb_vector_get_column_type(duckdb_list_vector_get_child(list_vec));
	r->type = duckdb_get_type_id(type);
	r->divisor = 1.0;
	if (r->type == DUCKDB_TYPE_DECIMAL) {
		r->type = duckdb_decimal_internal_type(type);
		r->divisor = pow(10.0, duckdb_decimal_scale(type));
	}
	duckdb_destroy_logical_type(&type);
}

static double signed_at(const void *data, duckdb_type type, uint64_t i) {
	switch (type) {
	case DUCKDB_TYPE_TINYINT:
		return ((const int8_t *)data)[i];
	case DUCKDB_TYPE_SMALLINT:
		return ((const int16_t *)data)[i];
	case DUCKDB_TYPE_INTEGER:
		return ((const int32_t *)data)[i];
	case DUCKDB_TYPE_BIGINT:
		return (double)((const int64_t *)data)[i];
	default:
		return NAN;
	}
}

static double unsigned_at(const void *data, duckdb_type type, uint64_t i) {
	switch (type) {
	case DUCKDB_TYPE_UTINYINT:
		return ((const uint8_t *)data)[i];
	case DUCKDB_TYPE_USMALLINT:
		return ((const uint16_t *)data)[i];
	case DUCKDB_TYPE_UINTEGER:
		return ((const uint32_t *)data)[i];
	case DUCKDB_TYPE_UBIGINT:
		return (double)((const uint64_t *)data)[i];
	default:
		return signed_at(data, type, i);
	}
}

// Floating types, HUGEINT (upper * 2^64 + lower), or the integer types.
static double number_at(const void *data, duckdb_type type, uint64_t i) {
	switch (type) {
	case DUCKDB_TYPE_FLOAT:
		return ((const float *)data)[i];
	case DUCKDB_TYPE_DOUBLE:
		return ((const double *)data)[i];
	case DUCKDB_TYPE_HUGEINT:
		return (double)((const duckdb_hugeint *)data)[i].upper * 18446744073709551616.0 +
		       (double)((const duckdb_hugeint *)data)[i].lower;
	default:
		return unsigned_at(data, type, i);
	}
}

bool emeans_is_numeric_list(duckdb_vector vec) {
	duckdb_logical_type type = duckdb_vector_get_column_type(vec);
	bool list = duckdb_get_type_id(type) == DUCKDB_TYPE_LIST;
	duckdb_destroy_logical_type(&type);
	if (!list) {
		return false;
	}
	emeans_list_reader r;
	element_kind_of(vec, &r);
	duckdb_hugeint zero[1] = {{0, 0}};
	return !isnan(number_at(zero, r.type, 0) / r.divisor);
}

void emeans_list_reader_init(emeans_list_reader *r, duckdb_vector list_vec) {
	duckdb_vector child = duckdb_list_vector_get_child(list_vec);
	r->entries = (const duckdb_list_entry *)duckdb_vector_get_data(list_vec);
	r->validity = duckdb_vector_get_validity(list_vec);
	r->data = duckdb_vector_get_data(child);
	r->child_validity = duckdb_vector_get_validity(child);
	element_kind_of(list_vec, r);
}

bool emeans_list_reader_valid(const emeans_list_reader *r, idx_t row) {
	return duckdb_validity_row_is_valid(r->validity, row);
}

// The bits [bit, bit + count) of a 64-bit word, count >= 1.
static uint64_t bit_mask(uint64_t bit, uint64_t count) {
	return (count == 64 ? ~(uint64_t)0 : (((uint64_t)1 << count) - 1)) << bit;
}

static uint64_t lowest_bit(uint64_t x) {
	uint64_t b = 0;
	while (!(x & 1)) {
		x >>= 1;
		b++;
	}
	return b;
}

// The first NULL among elements [offset, offset + length), relative to offset, or -1: a 64-bit word at a time.
static int64_t first_null(const uint64_t *validity, uint64_t offset, uint64_t length) {
	for (uint64_t i = 0; validity && i < length;) {
		uint64_t bit = (offset + i) % 64;
		uint64_t take = length - i < 64 - bit ? length - i : 64 - bit;
		uint64_t missing = ~validity[(offset + i) / 64] & bit_mask(bit, take);
		if (missing) {
			return (int64_t)(i + lowest_bit(missing) - bit);
		}
		i += take;
	}
	return -1;
}

static void doubles_to_floats(const double *src, uint64_t length, float *dst) {
	for (uint64_t i = 0; i < length; i++) {
		dst[i] = (float)src[i];
	}
}

// Any other element type, one element at a time: the type's value over the DECIMAL divisor.
static void numbers_to_floats(const emeans_list_reader *r, uint64_t offset, uint64_t length, float *dst) {
	for (uint64_t i = 0; i < length; i++) {
		dst[i] = (float)(number_at(r->data, r->type, offset + i) / r->divisor);
	}
}

// length elements from offset, as float, into dst. FLOAT and DOUBLE (the common types) in one tight loop; the
// result is the same as numbers_to_floats, which divides by 1 for them.
static void copy_elements(const emeans_list_reader *r, uint64_t offset, uint64_t length, float *dst) {
	switch (r->divisor == 1.0 ? r->type : DUCKDB_TYPE_INVALID) {
	case DUCKDB_TYPE_FLOAT:
		memcpy(dst, (const float *)r->data + offset, (size_t)length * sizeof(float));
		return;
	case DUCKDB_TYPE_DOUBLE:
		doubles_to_floats((const double *)r->data + offset, length, dst);
		return;
	default:
		numbers_to_floats(r, offset, length, dst);
	}
}

// Whether every float is finite: a NaN or an infinity has every exponent bit set. Branch-free, so it vectorizes.
static bool all_finite(const float *x, uint64_t length) {
	uint32_t bad = 0;
	for (uint64_t i = 0; i < length; i++) {
		uint32_t bits;
		memcpy(&bits, &x[i], sizeof(bits));
		bad |= (bits & 0x7f800000u) == 0x7f800000u;
	}
	return bad == 0;
}

// Vector `index` of the reader's list vector into dst, which holds d floats. `pos` (1-based) names it in errors.
static int read_one(const emeans_list_reader *r, idx_t index, int64_t d, float *dst, int64_t pos, char *err) {
	if (!emeans_list_reader_valid(r, index)) {
		snprintf(err, EMEANS_ERR_LEN, "vector %lld is NULL", (long long)pos);
		return 1;
	}
	duckdb_list_entry e = r->entries[index];
	if ((int64_t)e.length != d) {
		snprintf(err, EMEANS_ERR_LEN, "vector %lld has %llu elements, expected %lld", (long long)pos,
		         (unsigned long long)e.length, (long long)d);
		return 1;
	}
	int64_t null_at = first_null(r->child_validity, e.offset, e.length);
	if (null_at >= 0) {
		snprintf(err, EMEANS_ERR_LEN, "vector %lld has a NULL at element %lld", (long long)pos, (long long)null_at + 1);
		return 1;
	}
	copy_elements(r, e.offset, e.length, dst);
	if (!all_finite(dst, e.length)) {
		snprintf(err, EMEANS_ERR_LEN, "vector %lld contains NaN or infinity", (long long)pos);
		return 1;
	}
	return 0;
}

// The dimension: the length of the first vector, which must be valid and non-empty.
static int first_length(const emeans_list_reader *r, uint64_t offset, const char *what, int64_t *d, char *err) {
	*d = emeans_list_reader_valid(r, offset) ? (int64_t)r->entries[offset].length : 0;
	if (*d == 0) {
		snprintf(err, EMEANS_ERR_LEN, "the first vector of %s is NULL or empty", what);
		return 1;
	}
	return 0;
}

int emeans_read_matrix(duckdb_vector outer, idx_t row, const char *what, emeans_buffer *buf, int64_t *n,
                       int64_t *d, char *err) {
	duckdb_list_entry e = ((const duckdb_list_entry *)duckdb_vector_get_data(outer))[row];
	*n = (int64_t)e.length;
	if (*n == 0) {
		snprintf(err, EMEANS_ERR_LEN, "%s has no vectors", what);
		return 1;
	}
	emeans_list_reader r;
	emeans_list_reader_init(&r, duckdb_list_vector_get_child(outer));
	if (first_length(&r, e.offset, what, d, err) || emeans_buffer_reserve(buf, *n, *d, err)) {
		return 1;
	}
	for (int64_t i = 0; i < *n; i++) {
		if (read_one(&r, e.offset + (idx_t)i, *d, buf->data + i * *d, i + 1, err)) {
			return 1;
		}
	}
	return 0;
}

int emeans_list_reader_vector(const emeans_list_reader *r, idx_t row, emeans_buffer *buf, int64_t *d, char *err) {
	*d = (int64_t)r->entries[row].length;
	if (*d == 0) {
		return emeans_error(err, "the vector is empty");
	}
	if (emeans_buffer_reserve(buf, *d, 1, err)) {
		return 1;
	}
	return read_one(r, row, *d, buf->data, 1, err);
}

int emeans_read_vector(duckdb_vector vec, idx_t row, emeans_buffer *buf, int64_t *d, char *err) {
	emeans_list_reader r;
	emeans_list_reader_init(&r, vec);
	return emeans_list_reader_vector(&r, row, buf, d, err);
}

//===--------------------------------------------------------------------===//
// Writing
//===--------------------------------------------------------------------===//

int emeans_list_append(duckdb_vector out, idx_t row, idx_t count, idx_t *start, char *err) {
	*start = duckdb_list_vector_get_size(out);
	if (duckdb_list_vector_reserve(out, *start + count) != DuckDBSuccess) {
		return emeans_error(err, "out of memory");
	}
	duckdb_list_vector_set_size(out, *start + count);
	duckdb_list_entry *entries = (duckdb_list_entry *)duckdb_vector_get_data(out);
	entries[row].offset = *start;
	entries[row].length = count;
	return 0;
}

static void *child_data(duckdb_vector out) {
	return duckdb_vector_get_data(duckdb_list_vector_get_child(out));
}

// Rows first .. first + rows - 1 of the list vector `inner` as consecutive lists of cols elements each, in one
// reserve; returns in *start where the elements begin in inner's child, which may have moved.
static int append_rows(duckdb_vector inner, idx_t first, idx_t rows, idx_t cols, idx_t *start, char *err) {
	*start = duckdb_list_vector_get_size(inner);
	if (duckdb_list_vector_reserve(inner, *start + rows * cols) != DuckDBSuccess) {
		return emeans_error(err, "out of memory");
	}
	duckdb_list_vector_set_size(inner, *start + rows * cols);
	duckdb_list_entry *entries = (duckdb_list_entry *)duckdb_vector_get_data(inner);
	for (idx_t r = 0; r < rows; r++) {
		entries[first + r].offset = *start + r * cols;
		entries[first + r].length = cols;
	}
	return 0;
}

// A rows x cols matrix of `size`-byte elements into row `row` of a LIST(LIST(T)) vector.
static int write_matrix(duckdb_vector out, idx_t row, const void *m, int64_t rows, int64_t cols, size_t size,
                        char *err) {
	idx_t first, start;
	if (emeans_list_append(out, row, (idx_t)rows, &first, err)) {
		return 1;
	}
	duckdb_vector inner = duckdb_list_vector_get_child(out);
	if (append_rows(inner, first, (idx_t)rows, (idx_t)cols, &start, err)) {
		return 1;
	}
	memcpy((char *)child_data(inner) + start * size, m, (size_t)(rows * cols) * size);
	return 0;
}

int emeans_write_matrix(duckdb_vector out, idx_t row, const float *m, int64_t rows, int64_t cols, char *err) {
	return write_matrix(out, row, m, rows, cols, sizeof(float), err);
}

int emeans_write_matrix_f64(duckdb_vector out, idx_t row, const double *m, int64_t rows, int64_t cols, char *err) {
	return write_matrix(out, row, m, rows, cols, sizeof(double), err);
}

// Labels as 1-based cluster numbers, so centroids[label] works in SQL; -1 (not seen) becomes NULL.
int emeans_write_labels(duckdb_vector out, idx_t row, const int32_t *labels, int64_t n, char *err) {
	idx_t start;
	if (emeans_list_append(out, row, (idx_t)n, &start, err)) {
		return 1;
	}
	duckdb_vector child = duckdb_list_vector_get_child(out);
	int32_t *data = (int32_t *)duckdb_vector_get_data(child);
	for (int64_t i = 0; i < n; i++) {
		data[start + (idx_t)i] = labels[i] + 1;
		if (labels[i] < 0) {
			emeans_set_row_null(child, start + (idx_t)i);
		}
	}
	return 0;
}

int emeans_write_doubles(duckdb_vector out, idx_t row, const double *v, int64_t n, char *err) {
	idx_t start;
	if (emeans_list_append(out, row, (idx_t)n, &start, err)) {
		return 1;
	}
	memcpy((double *)child_data(out) + start, v, (size_t)n * sizeof(double));
	return 0;
}

duckdb_logical_type emeans_list_type(duckdb_type element) {
	duckdb_logical_type child = duckdb_create_logical_type(element);
	duckdb_logical_type list = duckdb_create_list_type(child);
	duckdb_destroy_logical_type(&child);
	return list;
}

duckdb_logical_type emeans_matrix_type(duckdb_type element) {
	duckdb_logical_type inner = emeans_list_type(element);
	duckdb_logical_type outer = duckdb_create_list_type(inner);
	duckdb_destroy_logical_type(&inner);
	return outer;
}
