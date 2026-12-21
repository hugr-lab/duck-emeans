#pragma once

// Allocation in src/core goes through these wrappers. In normal builds they are plain libc calls.
// Test builds define EMEANS_FAULT_INJECTION: the n-th allocation after emeans_fail_countdown = n then
// fails, so test/c/test_core.c can exercise every out-of-memory path and check (under ASan/LSan) that
// each one reports an error and frees what it had allocated. The countdown is the only global mutable
// state, and it exists only in those single-threaded test builds.

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef EMEANS_FAULT_INJECTION
extern long emeans_fail_countdown;
static inline int emeans_alloc_fails(void) {
	return emeans_fail_countdown > 0 && --emeans_fail_countdown == 0;
}
#else
static inline int emeans_alloc_fails(void) {
	return 0;
}
#endif

static inline void *emeans_malloc(size_t size) {
	return emeans_alloc_fails() ? NULL : malloc(size);
}

static inline void *emeans_calloc(size_t count, size_t size) {
	return emeans_alloc_fails() ? NULL : calloc(count, size);
}

static inline void *emeans_realloc(void *ptr, size_t size) {
	return emeans_alloc_fails() ? NULL : realloc(ptr, size);
}

// The bytes of an array of a x b elements of `size` bytes, into *bytes. Returns 0, or 1 when a count is negative
// or the product does not fit in size_t, where it would wrap to a small number and an allocation of that size
// would be overrun. size_t is 32 bits in the WASM build, so there the limit is 4 GiB.
static inline int emeans_array_bytes(int64_t a, int64_t b, size_t size, size_t *bytes) {
	if (a < 0 || b < 0) {
		return 1;
	}
	uint64_t ua = (uint64_t)a, ub = (uint64_t)b;
	if (ub && ua > SIZE_MAX / ub) {
		return 1;
	}
	size_t count = (size_t)(ua * ub);
	if (size && count > SIZE_MAX / size) {
		return 1;
	}
	*bytes = count * size;
	return 0;
}
