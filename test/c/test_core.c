// Standalone tests for the numerical core (src/core), built with ASan/UBSan by `make test_core`.
// No DuckDB involved. Every expected value is derived from the formulas in recipe.h, with the
// arithmetic in a comment; none is copied from the program's output.

#include "assign.h"
#include "emeans.h"
#include "emeans_alloc.h"
#include "external.h"
#include "geo.h"
#include "parallel.h"
#include "recipe.h"
#include "rng.h"
#include "seed.h"
#include "spatial.h"

#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures = 0;

#ifdef EMEANS_FAULT_INJECTION
long emeans_fail_countdown = 0;
#endif

#define CHECK(cond, ...)                                                                                               \
	do {                                                                                                               \
		if (!(cond)) {                                                                                                 \
			failures++;                                                                                                \
			fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                                       \
			fprintf(stderr, __VA_ARGS__);                                                                              \
			fprintf(stderr, "\n");                                                                                     \
		}                                                                                                              \
	} while (0)

#define CHECK_NEAR(a, b, tol) CHECK(fabs((a) - (b)) <= (tol), "%s = %.12g, expected %.12g", #a, (double)(a), (double)(b))

// emeans_array_bytes: a x b x size when it fits in size_t, an error when it would wrap or a count is negative.
static void test_array_bytes(void) {
	size_t bytes = 1;
	CHECK(emeans_array_bytes(3, 5, 8, &bytes) == 0 && bytes == 120, "3 x 5 x 8 = %zu", bytes);
	CHECK(emeans_array_bytes(0, 5, 8, &bytes) == 0 && bytes == 0, "an empty array");
	CHECK(emeans_array_bytes(5, 0, 8, &bytes) == 0 && bytes == 0, "no columns");
	CHECK(emeans_array_bytes(-1, 5, 8, &bytes) == 1 && emeans_array_bytes(5, -1, 8, &bytes) == 1, "negative counts");
	// The largest products that fit: SIZE_MAX / 3 bytes (or INT64_MAX, if size_t is wider than int64).
	const int64_t third = (int64_t)(SIZE_MAX / 3 > INT64_MAX ? INT64_MAX : SIZE_MAX / 3);
	CHECK(emeans_array_bytes(third, 1, 1, &bytes) == 0 && bytes == (size_t)third, "a large count of bytes");
	CHECK(emeans_array_bytes(INT64_MAX, INT64_MAX, 1, &bytes) == 1, "a x b wraps");
	// count x size wraps: 2^61 doubles are 2^64 bytes (and 2^61 elements do not fit a 32-bit size_t at all).
	CHECK(emeans_array_bytes((int64_t)1 << 61, 1, 8, &bytes) == 1, "x size wraps");
	CHECK(emeans_array_bytes((int64_t)1 << 30, 1, 8, &bytes) == (SIZE_MAX < UINT64_MAX), "8 GiB: fits only in 64 bits");
	CHECK(emeans_array_bytes(1, 1, 0, &bytes) == 0 && bytes == 0, "zero-size elements");
}

// Sizes near INT64_MAX, which emeans_recipe takes from SQL without data: no int64 overflow.
static void test_recipe_extremes(void) {
	emeans_recipe r;
	char err[EMEANS_ERR_LEN];
	// n = k = d = 2^63 - 1, two epochs: two full passes of ceil(n / B) steps each. (n + B - 1) / B used to wrap
	// to a negative count.
	CHECK(emeans_resolve_recipe(INT64_MAX, INT64_MAX, INT64_MAX, 2.0, EMEANS_LAW_THROUGHPUT, 0, 0, &r, err) == 0, "%s",
	      err);
	int64_t full = INT64_MAX / r.batch_size + (INT64_MAX % r.batch_size != 0);
	CHECK(r.total_steps == 2 * full && r.total_steps > 0, "total_steps %lld, expected 2 x %lld",
	      (long long)r.total_steps, (long long)full);
	// 10^6 epochs of n = 2^63 - 1 rows in batches of one: 10^6 x (2^63 - 1) steps do not fit in int64.
	CHECK(emeans_resolve_recipe(INT64_MAX, 2, 2, 1e6, EMEANS_LAW_THROUGHPUT, 1, 0, &r, err) == 1 &&
	          strstr(err, "more than 2^63 - 1 steps") != NULL,
	      "%s", err);
	// The largest schedule that fits: (2^63 - 1) / 10^6 rows, 10^6 epochs, batches of one.
	const int64_t rows = INT64_MAX / 1000000;
	CHECK(emeans_resolve_recipe(rows, 2, 2, 1e6, EMEANS_LAW_THROUGHPUT, 1, 0, &r, err) == 0 &&
	          r.total_steps == rows * 1000000,
	      "%s", err);
	// The batch law at n = k = 2^63 - 1 and 10^6 epochs is about 4e22 rows: rounded to 2^62, then capped to n / 2.
	CHECK(emeans_resolve_recipe(INT64_MAX, INT64_MAX, 2, 1e6, EMEANS_LAW_THROUGHPUT, 0, 0, &r, err) == 0 &&
	          r.batch_size == (INT64_C(1) << 62),
	      "batch %lld", (long long)r.batch_size);
}

static void test_round_pow2(void) {
	// Geometric nearest: for 3, 3/2 = 1.5 is not below 4/3 = 1.33, so 4; for 5, 5/4 = 1.25 is below 8/5 = 1.6, so 4;
	// for 6, 6/4 = 1.5 is not below 8/6 = 1.33, so 8. 4*sqrt(2) is the tie, which rounds up.
	CHECK(emeans_round_pow2(0.5) == 1, "0.5");
	CHECK(emeans_round_pow2(1) == 1, "1");
	CHECK(emeans_round_pow2(3) == 4, "3");
	CHECK(emeans_round_pow2(5) == 4, "5");
	CHECK(emeans_round_pow2(6) == 8, "6");
	CHECK(emeans_round_pow2(4 * sqrt(2.0)) == 8, "tie");
	CHECK(emeans_round_pow2(1024) == 1024, "1024");
	// 1024 * sqrt(2) = 1448.15: 1448 rounds down, 1449 up.
	CHECK(emeans_round_pow2(1448) == 1024, "1448");
	CHECK(emeans_round_pow2(1449) == 2048, "1449");
	// 2^63 does not fit in int64: anything from 2^62 up rounds to 2^62 (a recipe at n near INT64_MAX gets there).
	CHECK(emeans_round_pow2(0x1p62) == (INT64_C(1) << 62), "2^62");
	CHECK(emeans_round_pow2(1e30) == (INT64_C(1) << 62), "1e30");
}

static void test_passes(void) {
	// T = 2.5, n = 10: [10, 5, 10]. T = 0.5: [5]. T = 1.25: 2.5 rounds to 2 (ties-to-even): [2, 10].
	// T = 1.35: 3.5 rounds to 4: [4, 10]. T = 3: [10, 10, 10].
	CHECK(emeans_n_passes(10, 2.5) == 3, "2.5 passes");
	CHECK(emeans_pass_rows(10, 2.5, 0) == 10 && emeans_pass_rows(10, 2.5, 1) == 5 && emeans_pass_rows(10, 2.5, 2) == 10,
	      "2.5 rows");
	CHECK(emeans_pass_rows(10, 2.5, 3) == -1 && emeans_pass_rows(10, 2.5, -1) == -1, "out of range");
	CHECK(emeans_n_passes(10, 0.5) == 1 && emeans_pass_rows(10, 0.5, 0) == 5, "0.5");
	CHECK(emeans_n_passes(10, 1.25) == 2 && emeans_pass_rows(10, 1.25, 0) == 2 && emeans_pass_rows(10, 1.25, 1) == 10,
	      "1.25");
	CHECK(emeans_pass_rows(10, 1.35, 0) == 4, "1.35");
	CHECK(emeans_n_passes(10, 3.0) == 3 && emeans_pass_rows(10, 3.0, 1) == 10, "3.0");
}

static void test_schedule(void) {
	// alpha0 * (0.1 + 0.9 * cosine): step 0 gives alpha0, the middle gives 0.55 alpha0, the end 0.1 alpha0.
	CHECK_NEAR(emeans_scheduled_alpha(0.5, 0, 10), 0.5, 1e-15);
	CHECK_NEAR(emeans_scheduled_alpha(0.5, 5, 10), 0.275, 1e-15);
	CHECK_NEAR(emeans_scheduled_alpha(0.5, 10, 10), 0.05, 1e-15);
	CHECK_NEAR(emeans_scheduled_alpha(0.5, 12, 10), 0.05, 1e-15); // clamped to total_steps
	CHECK_NEAR(emeans_scheduled_alpha(0.5, 0, 0), 0.5, 1e-15);   // total_steps 0 behaves as 1
	// (1234 * 1000003 + 3) = 1234003705 < 2^32; (2^32 - 1) * 1000003 + 7 mod 2^32 = 4293967300.
	CHECK(emeans_epoch_seed(1234, 3) == 1234003705u, "seed");
	CHECK(emeans_epoch_seed(4294967295u, 7) == 4293967300u, "seed wrap");
}

static void test_law_names(void) {
	emeans_batch_law law;
	CHECK(emeans_parse_batch_law("quality", &law) == 0 && law == EMEANS_LAW_QUALITY, "quality");
	CHECK(emeans_parse_batch_law("throughput", &law) == 0 && law == EMEANS_LAW_THROUGHPUT, "throughput");
	CHECK(emeans_parse_batch_law("auto", &law) == 0 && law == EMEANS_LAW_AUTO, "auto");
	CHECK(emeans_parse_batch_law("Quality", &law) == 1, "case sensitive");
	CHECK(strcmp(emeans_batch_law_name(EMEANS_LAW_THROUGHPUT), "throughput") == 0, "name");
}

static void test_recipe_laws(void) {
	emeans_recipe r;
	char err[EMEANS_ERR_LEN];
	// n = 1e6, k = 1000, d = 128, T = 2: auto picks throughput (d > 16).
	//   raw B = 0.035134 * 1000^0.134749 * 1e6^0.876473 * 2^0.813344 = 28421.93 -> 32768 (cap round_pow2(5e5) = 524288)
	//   alpha0 = 0.8244 * 1000^-0.4617 * 32768^0.9003 * 1e6^-0.4498 * 2^-0.1057 = 0.73397064
	//   2 passes of ceil(1e6 / 32768) = 31 steps: 62
	CHECK(emeans_resolve_recipe(1000000, 1000, 128, 2.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.law == EMEANS_LAW_THROUGHPUT && r.batch_size == 32768, "B = %lld", (long long)r.batch_size);
	CHECK_NEAR(r.alpha0, 0.7339706421, 1e-9);
	CHECK(r.n_passes == 2 && r.total_steps == 62, "steps %lld", (long long)r.total_steps);
	CHECK_NEAR(r.unused_threshold, 0.1, 0);
	// Same with d = 16: auto picks quality. raw B = 0.00439175 * (same factors) = 3552.74 -> 4096 (cap n/2 = 5e5)
	//   alpha0 = 0.8244 * 1000^-0.4617 * 4096^0.9003 * 1e6^-0.4498 * 2^-0.1057 = 0.11288254; 2 * ceil(1e6 / 4096) = 490
	CHECK(emeans_resolve_recipe(1000000, 1000, 16, 2.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.law == EMEANS_LAW_QUALITY && r.batch_size == 4096 && r.total_steps == 490, "quality");
	CHECK_NEAR(r.alpha0, 0.1128825402, 1e-9);
	// Forcing throughput at d = 16 gives the d = 128 recipe.
	CHECK(emeans_resolve_recipe(1000000, 1000, 16, 2.0, EMEANS_LAW_THROUGHPUT, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 32768, "forced throughput");
	CHECK_NEAR(r.alpha0, 0.7339706421, 1e-9);
}

static void test_recipe_small(void) {
	emeans_recipe r;
	char err[EMEANS_ERR_LEN];
	// n = 100, k = 10, d = 3, T = 5 (quality): raw B = 0.00439175 * 10^0.134749 * 100^0.876473 * 5^0.813344 = 1.2556,
	//   1.2556 / 1 < 2 / 1.2556 so B = 1. alpha0 = 0.8244 * 10^-0.4617 * 1 * 100^-0.4498 * 5^-0.1057 = 0.030266127.
	//   5 passes of 100 steps.
	CHECK(emeans_resolve_recipe(100, 10, 3, 5.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 1 && r.n_passes == 5 && r.total_steps == 500, "small");
	CHECK_NEAR(r.alpha0, 0.0302661272, 1e-9);
	// n = 1000, k = 1, d = 2, T = 5: raw B = 0.00439175 * 1 * 1000^0.876473 * 5^0.813344 = 6.9272 -> 8 (6.93/4 = 1.73
	//   is not below 8/6.93 = 1.15); cap n/2 = 500. alpha0 = 0.8244 * 8^0.9003 * 1000^-0.4498 * 5^-0.1057 = 0.20225943.
	//   5 * ceil(1000 / 8) = 625 steps. d = 2: no revival.
	CHECK(emeans_resolve_recipe(1000, 1, 2, 5.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 8 && r.total_steps == 625, "k = 1");
	CHECK_NEAR(r.alpha0, 0.2022594253, 1e-9);
	CHECK_NEAR(r.unused_threshold, 0.0, 0);
	// n = 10, k = 2, d = 3, T = 2.5: raw B = 0.0764 -> 1; passes [10, 5, 10] = 25 steps;
	//   alpha0 = 0.8244 * 2^-0.4617 * 10^-0.4498 * 2.5^-0.1057 = 0.19288132.
	CHECK(emeans_resolve_recipe(10, 2, 3, 2.5, EMEANS_LAW_AUTO, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 1 && r.n_passes == 3 && r.total_steps == 25, "fractional");
	CHECK_NEAR(r.alpha0, 0.1928813225, 1e-9);
	// Below one pass: T = 0.5 on 10 rows is one pass of 5 rows, B = 1, so 5 steps.
	CHECK(emeans_resolve_recipe(10, 2, 3, 0.5, EMEANS_LAW_AUTO, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.n_passes == 1 && r.total_steps == 5, "half a pass: %lld steps", (long long)r.total_steps);
	// At the bound, T = 1e6 on 10 rows with B = 1: 1e6 passes of 10 steps, in constant time.
	CHECK(emeans_resolve_recipe(10, 2, 3, 1e6, EMEANS_LAW_AUTO, 1, 0, &r, err) == 0, "%s", err);
	CHECK(r.n_passes == 1000000 && r.total_steps == 10000000, "1e6 passes");
}

static void test_recipe_caps_and_clamps(void) {
	emeans_recipe r;
	char err[EMEANS_ERR_LEN];
	// Throughput cap: n = 7, k = 1, T = 100: raw B = 0.035134 * 7^0.876473 * 100^0.813344 = 8.14 -> 8, but the cap is
	//   round_pow2(3.5) = 4 (3.5 / 2 = 1.75 is not below 4 / 3.5 = 1.14).
	CHECK(emeans_resolve_recipe(7, 1, 100, 100.0, EMEANS_LAW_THROUGHPUT, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 4, "throughput cap gives %lld", (long long)r.batch_size);
	// Quality cap: same shape, raw B = 1.02 -> 1 is below n / 2 = 3; with k = 7 it is still 1.
	CHECK(emeans_resolve_recipe(7, 1, 100, 100.0, EMEANS_LAW_QUALITY, 0, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 1, "quality cap");
	// A given batch size is capped at n; alpha0 then comes from the step law at that batch:
	//   n = 100, k = 10, T = 5, B = 50: 0.8244 * 10^-0.4617 * 50^0.9003 * 100^-0.4498 * 5^-0.1057 = 1.03 -> clamped to 1.
	CHECK(emeans_resolve_recipe(100, 10, 3, 5.0, EMEANS_LAW_AUTO, 50, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 50 && r.alpha0 == 1.0 && r.total_steps == 10, "given B");
	CHECK(emeans_resolve_recipe(100, 10, 3, 5.0, EMEANS_LAW_AUTO, 1000, 0, &r, err) == 0, "%s", err);
	CHECK(r.batch_size == 100 && r.total_steps == 5, "B capped at n");
	// Lower clamp: n = 1e9, k = 1e6, T = 50, B = 1: 0.8244 * 1e6^-0.4617 * 1e9^-0.4498 * 50^-0.1057 = 9.4e-8 -> 1e-4.
	CHECK(emeans_resolve_recipe(1000000000, 1000000, 3, 50.0, EMEANS_LAW_AUTO, 1, 0, &r, err) == 0, "%s", err);
	CHECK(r.alpha0 == 1e-4, "alpha0 lower clamp %g", r.alpha0);
	// A given alpha0 is used as is.
	CHECK(emeans_resolve_recipe(100, 10, 3, 5.0, EMEANS_LAW_AUTO, 0, 0.42, &r, err) == 0, "%s", err);
	CHECK(r.alpha0 == 0.42 && r.batch_size == 1, "given alpha0");
}

static void test_recipe_errors(void) {
	emeans_recipe r;
	char err[EMEANS_ERR_LEN];
	CHECK(emeans_resolve_recipe(0, 1, 1, 1.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "n must"), "n");
	CHECK(emeans_resolve_recipe(10, 0, 1, 1.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "k must be"), "k");
	CHECK(emeans_resolve_recipe(10, 11, 1, 1.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "exceed"), "k > n");
	CHECK(emeans_resolve_recipe(10, 2, 0, 1.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "d must"), "d");
	CHECK(emeans_resolve_recipe(10, 2, 1, 0.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "nepochs"), "T = 0");
	CHECK(emeans_resolve_recipe(10, 2, 1, -1.0, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1, "T < 0");
	CHECK(emeans_resolve_recipe(10, 2, 1, NAN, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1, "T nan");
	CHECK(emeans_resolve_recipe(10, 2, 1, INFINITY, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1, "T inf");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1e6 + 1, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "at most"),
	      "T above the bound");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1e19, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1, "T beyond int64");
	// 0.01 * 10 = 0.1 rounds to zero rows.
	CHECK(emeans_resolve_recipe(10, 2, 1, 0.01, EMEANS_LAW_AUTO, 0, 0, &r, err) == 1 && strstr(err, "zero rows"), "T tiny");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1.0, (emeans_batch_law)7, 0, 0, &r, err) == 1 && strstr(err, "batch_law"),
	      "law");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1.0, EMEANS_LAW_AUTO, -1, 0, &r, err) == 1 && strstr(err, "batch_size"),
	      "B < 0");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1.0, EMEANS_LAW_AUTO, 0, 1.5, &r, err) == 1 && strstr(err, "alpha0"),
	      "alpha0 > 1");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1.0, EMEANS_LAW_AUTO, 0, -0.1, &r, err) == 1, "alpha0 < 0");
	CHECK(emeans_resolve_recipe(10, 2, 1, 1.0, EMEANS_LAW_AUTO, 0, NAN, &r, err) == 1, "alpha0 nan");
}

//===--------------------------------------------------------------------===//
// rng, assign
//===--------------------------------------------------------------------===//

static int is_permutation(const int64_t *perm, int64_t n) {
	int seen[64] = {0};
	for (int64_t i = 0; i < n; i++) {
		if (perm[i] < 0 || perm[i] >= n || seen[perm[i]]++) {
			return 0;
		}
	}
	return 1;
}

static void test_rng(void) {
	emeans_rng a, b, c;
	emeans_rng_seed(&a, 42, 1);
	emeans_rng_seed(&b, 42, 1);
	emeans_rng_seed(&c, 42, 2);
	int same = 1, differs = 0;
	for (int i = 0; i < 100; i++) {
		uint32_t x = emeans_rng_next(&a);
		same &= x == emeans_rng_next(&b);
		differs |= x != emeans_rng_next(&c);
	}
	CHECK(same && differs, "same seed and stream repeat, another stream differs");
	// bound 1 is always 0; bound 2^63 + 1 rejects about half the draws (2^64 mod bound = 2^63 - 1).
	CHECK(emeans_rng_below(&a, 1) == 0, "below 1");
	int hits[5] = {0};
	for (int i = 0; i < 500; i++) {
		uint64_t big = emeans_rng_below(&a, (1ULL << 63) + 1);
		CHECK(big <= (1ULL << 63), "below 2^63 + 1");
		hits[emeans_rng_below(&a, 5)]++;
	}
	CHECK(hits[0] && hits[1] && hits[2] && hits[3] && hits[4], "every value below 5 is drawn");
	double lo = 1, hi = 0;
	for (int i = 0; i < 1000; i++) {
		double u = emeans_rng_open01(&a);
		lo = fmin(lo, u);
		hi = fmax(hi, u);
	}
	CHECK(lo > 0 && hi < 1 && lo < 0.01 && hi > 0.99, "open01 in (0, 1): %g .. %g", lo, hi);
	int64_t perm[10];
	emeans_shuffle_prefix(&a, perm, 10, 10);
	CHECK(is_permutation(perm, 10), "full shuffle");
	emeans_shuffle_prefix(&a, perm, 10, 3);
	CHECK(is_permutation(perm, 10), "a prefix shuffle leaves a permutation");
	emeans_shuffle_prefix(&a, perm, 10, 0);
	CHECK(perm[0] == 0 && perm[9] == 9, "m = 0 is the identity");
}

static void test_assign(void) {
	// Rows (0,0), (2,0), (1,0) against centroids (0,0), (2,0): row 2 is 1 from both, the tie goes to 0.
	const float x[] = {0, 0, 2, 0, 1, 0};
	const float c[] = {0, 0, 2, 0};
	const int64_t rows[] = {2, 0, 1};
	int32_t labels[3];
	double dist[3];
	emeans_assign(x, 2, rows, 3, c, 2, labels, dist);
	CHECK(labels[0] == 0 && dist[0] == 1.0, "tie: label %d dist %g", labels[0], dist[0]);
	CHECK(labels[1] == 0 && dist[1] == 0.0 && labels[2] == 1 && dist[2] == 0.0, "exact hits");
	// (3, 4) to the origin: 9 + 16.
	const float p[] = {3, 4};
	CHECK(emeans_sq_dist(p, c, 2) == 25.0, "sq_dist");
}

//===--------------------------------------------------------------------===//
// emeans_fit
//===--------------------------------------------------------------------===//

typedef struct {
	float centroids[64 * 32];
	int32_t labels[8192];
	double obj[16];
	emeans_output out;
	char err[EMEANS_ERR_LEN];
} fit_result;

static int fit(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, fit_result *r) {
	r->out.centroids = r->centroids;
	r->out.labels = r->labels;
	r->out.obj = r->obj;
	r->err[0] = '\0';
	return emeans_fit(x, n, d, k, p, &r->out, r->err);
}

// Six points on the x axis, 0 1 2 3 10 11, from centroids 0 and 1.
static const float LINE[] = {0, 0, 1, 0, 2, 0, 3, 0, 10, 0, 11, 0};
static const float LINE_INIT[] = {0, 0, 1, 0};

static void line_params(emeans_params *p, double nepochs) {
	emeans_default_params(p);
	p->init = LINE_INIT;
	p->batch_size = 6;
	p->alpha0 = 1.0;
	p->nepochs = nepochs;
}

static void test_fit_one_lloyd_step(void) {
	// One pass, one batch of all rows, alpha = alpha0 = 1 at step 0: one Lloyd step and then the closing
	// mean, which is the same thing. Assignment: 0 -> c0; 1, 2, 3, 10, 11 -> c1, mean 27 / 5 = 5.4.
	// Objective against the initial centroids: 0 + 0 + 1 + 4 + 81 + 100 = 186.
	emeans_params p;
	fit_result r;
	line_params(&p, 1.0);
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK_NEAR(r.centroids[0], 0.0, 0);
	CHECK_NEAR(r.centroids[2], 5.4, 1e-6);
	CHECK(r.labels[0] == 0 && r.labels[1] == 1 && r.labels[5] == 1, "labels");
	CHECK_NEAR(r.obj[0], 186.0, 1e-9);
	CHECK(r.out.recipe.total_steps == 1 && r.out.n_splits == 0, "one step, no revival (d = 2)");
}

static void test_fit_two_lloyd_steps(void) {
	// Two passes of one batch each. Step 0 has alpha = 1: c = (0, 5.4), as above. The closing pass assigns
	// against those (0, 1, 2 -> c0, since 2 is 2 from 0 and 3.4 from 5.4; 3, 10, 11 -> c1) and its closing
	// means replace whatever the alpha = 0.55 step did: c = (1, 8), two Lloyd iterations exactly.
	// Objective of pass 1: 0 + 1 + 4 + 2.4^2 + 4.6^2 + 5.6^2 = 63.28.
	emeans_params p;
	fit_result r;
	line_params(&p, 2.0);
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK_NEAR(r.centroids[0], 1.0, 1e-6);
	CHECK_NEAR(r.centroids[1], 0.0, 0);
	CHECK_NEAR(r.centroids[2], 8.0, 1e-6);
	int expected[] = {0, 0, 0, 1, 1, 1};
	for (int i = 0; i < 6; i++) {
		CHECK(r.labels[i] == expected[i], "label %d is %d", i, r.labels[i]);
	}
	CHECK_NEAR(r.obj[0], 186.0, 1e-9);
	CHECK_NEAR(r.obj[1], 63.28, 1e-4);
}

static void test_fit_fractional_pass(void) {
	// nepochs = 0.5 on 6 rows: one pass of 3 rows; the other 3 keep label -1.
	emeans_params p;
	fit_result r;
	line_params(&p, 0.5);
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
	int labelled = 0;
	for (int i = 0; i < 6; i++) {
		labelled += r.labels[i] >= 0;
	}
	CHECK(labelled == 3 && r.out.recipe.n_passes == 1, "%d rows labelled", labelled);
}

// n points around 3 centres (0, 0, 0, 0), (20, 0, 0, 0) and (0, 20, 0, 0), with deterministic noise in
// [-1, 1]. Row i belongs to centre i % 3.
static void make_blobs(float *x, int64_t n, int64_t d) {
	for (int64_t i = 0; i < n; i++) {
		for (int64_t t = 0; t < d; t++) {
			x[i * d + t] = (float)sin((double)(i * 7 + t * 13) * 1.37);
		}
		x[i * d] += (i % 3 == 1) ? 20.0f : 0.0f;
		x[i * d + 1] += (i % 3 == 2) ? 20.0f : 0.0f;
	}
}

static int pure_blobs(const int32_t *labels, int64_t n) {
	for (int64_t i = 3; i < n; i++) {
		if (labels[i] != labels[i % 3]) {
			return 0;
		}
	}
	return labels[0] != labels[1] && labels[1] != labels[2] && labels[0] != labels[2];
}

// After the closing pass every centroid with rows is their mean.
static double closing_error(const float *x, int64_t n, int64_t d, int64_t k, const fit_result *r) {
	double worst = 0;
	for (int64_t j = 0; j < k; j++) {
		for (int64_t t = 0; t < d; t++) {
			double sum = 0;
			int64_t count = 0;
			for (int64_t i = 0; i < n; i++) {
				sum += r->labels[i] == j ? x[i * d + t] : 0;
				count += r->labels[i] == j;
			}
			worst = count ? fmax(worst, fabs(sum / (double)count - r->centroids[j * d + t])) : worst;
		}
	}
	return worst;
}

static void test_fit_blobs(void) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 3;
	fit_result r, again;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK(pure_blobs(r.labels, N), "each blob is one cluster");
	CHECK(r.obj[2] < r.obj[0], "the objective falls: %g -> %g", r.obj[0], r.obj[2]);
	CHECK(closing_error(x, N, D, K, &r) < 1e-5, "closing means, error %g", closing_error(x, N, D, K, &r));
	CHECK(fit(x, N, D, K, &p, &again) == EMEANS_OK, "%s", again.err);
	CHECK(memcmp(r.centroids, again.centroids, sizeof(float) * K * D) == 0 &&
	          memcmp(r.labels, again.labels, sizeof(int32_t) * N) == 0,
	      "the same seed gives the same result");
}

// 10 points near (0, 0, 0) and 10 near (10, 0, 0), alternating, and four initial centroids, two of them
// far from every point: those two are never assigned, their mass decays from 2^-16, and every 5 steps
// revival hands them half of a live cluster. The first cluster has x = 0 exactly, so splitting it gives
// two centroids with the same coordinate 0, and the child is moved one ULP.
static void make_dead_start(float *x, float *init) {
	for (int i = 0; i < 20; i++) {
		x[i * 3] = i % 2 ? 10.0f + 0.1f * (float)(i % 5) : 0.0f;
		x[i * 3 + 1] = 0.05f * (float)(i % 3);
		x[i * 3 + 2] = 0.0f;
	}
	const float start[] = {0, 0, 0, 10, 0, 0, 1000, 1000, 1000, -1000, -1000, -1000};
	memcpy(init, start, sizeof(start));
}

static void test_fit_revival(void) {
	float x[60], init[12];
	make_dead_start(x, init);
	emeans_params p;
	emeans_default_params(&p);
	p.init = init;
	p.nepochs = 1;
	fit_result r;
	CHECK(fit(x, 20, 3, 4, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK(r.out.n_splits >= 2, "%lld splits", (long long)r.out.n_splits);
	for (int t = 0; t < 12; t++) {
		CHECK(fabsf(r.centroids[t]) < 20.0f, "centroid coordinate %d is %g", t, r.centroids[t]);
	}
	// tau = 0 turns revival off: the far centroids stay exactly where they started.
	p.unused_threshold = 0;
	CHECK(fit(x, 20, 3, 4, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK(r.out.n_splits == 0 && r.centroids[6] == 1000.0f && r.centroids[11] == -1000.0f, "no revival");
}

static void test_fit_errors(void) {
	emeans_params p;
	fit_result r;
	line_params(&p, 2.0);
	CHECK(fit(LINE, 6, 2, 7, &p, &r) == EMEANS_INVALID && strstr(r.err, "exceed"), "k > n: %s", r.err);
	r.out.centroids = r.centroids;
	CHECK(emeans_fit(NULL, 6, 2, 2, &p, &r.out, r.err) == EMEANS_INVALID && strstr(r.err, "NULL"), "NULL x");
	float bad[12];
	memcpy(bad, LINE, sizeof(bad));
	bad[7] = NAN;
	CHECK(fit(bad, 6, 2, 2, &p, &r) == EMEANS_INVALID && strstr(r.err, "x contains"), "NaN: %s", r.err);
	bad[7] = 0;
	bad[0] = INFINITY;
	CHECK(fit(bad, 6, 2, 2, &p, &r) == EMEANS_INVALID, "infinity");
	const float bad_init[] = {0, 0, NAN, 0};
	p.init = bad_init;
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_INVALID && strstr(r.err, "init contains"), "%s", r.err);
	// k = 2^31 is rejected before x is read: n = k so the shape is valid, and LINE is far too short.
	line_params(&p, 1.0);
	CHECK(fit(LINE, 2147483648LL, 1, 2147483648LL, &p, &r) == EMEANS_INVALID && strstr(r.err, "2^31"), "%s", r.err);
	// 2 passes of 6 rows x k 2 x d 2 = 48 units of work.
	line_params(&p, 2.0);
	p.max_work = 47;
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_BUDGET_EXCEEDED && strstr(r.err, "is 48"), "%s", r.err);
	p.max_work = 48;
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_OK, "at the limit: %s", r.err);
}

static void test_fit_out_of_memory(void) {
	enum { N = 30, D = 4 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	fit_result r;
	long fail_at = 1;
	for (; fail_at < 10; fail_at++) {
		emeans_fail_countdown = fail_at;
		int rc = fit(x, N, D, 3, &p, &r);
		if (rc == EMEANS_OK) {
			break;
		}
		CHECK(rc == EMEANS_OOM && strstr(r.err, "out of memory"), "allocation %ld: %s", fail_at, r.err);
	}
	emeans_fail_countdown = 0;
	CHECK(fail_at == 2, "one allocation per call, succeeded at %ld", fail_at);
}

//===--------------------------------------------------------------------===//
// The blocked kernel, normalisation, the spherical variant
//===--------------------------------------------------------------------===//

// k = 1100 crosses both the 256- and the 1024-centroid block; 61 rows leave partial 8- and 64-row blocks.
static int kernel_disagreements(int use_blas) {
	enum { N = 61, D = 7, K = 1100 };
	static float x[N * D], c[K * D], ct[D * K], bias[K];
	int64_t rows[N];
	for (int i = 0; i < N * D; i++) {
		x[i] = (float)sin(i * 0.37) * 3.0f;
	}
	for (int i = 0; i < K * D; i++) {
		c[i] = (float)cos(i * 0.91) * 3.0f;
	}
	emeans_kernel kn;
	emeans_kernel_init(&kn, ct, bias, K, D, 0);
	kn.use_blas = use_blas;
	for (int j = 0; j < K; j++) {
		emeans_kernel_set(&kn, j, c + j * D);
	}
	for (int i = 0; i < N; i++) {
		rows[i] = N - 1 - i; // out of order, as a permutation would be
	}
	int32_t fast[N], exact[N];
	double dist[N];
	float *scratch = malloc((size_t)emeans_kernel_scratch(D) * sizeof(float));
	emeans_kernel_nearest(&kn, x, rows, N, fast, scratch);
	free(scratch);
	emeans_assign(x, D, rows, N, c, K, exact, dist);
	int differ = 0;
	for (int i = 0; i < N; i++) {
		// A disagreement is allowed only for a float32 near-tie.
		double gap = emeans_sq_dist(x + rows[i] * D, c + fast[i] * D, D) - dist[i];
		differ += fast[i] != exact[i] && gap > 1e-4 * dist[i];
	}
	return differ;
}

static void test_kernel_matches_exact(void) {
	CHECK(kernel_disagreements(0) == 0, "portable kernel differs from the exact loop");
	if (emeans_kernel_has_blas()) {
		CHECK(kernel_disagreements(1) == 0, "Accelerate kernel differs from the exact loop");
	}
	CHECK(emeans_kernel_scratch(7) >= EMEANS_ROW_BLOCK * EMEANS_COL_BLOCK, "scratch");
	// The last centroid wins for a row equal to it: bias 1, dots 1 and 0 against a = (1, 0) and (0, 1).
	float two_c[] = {0, 1, 1, 0}, two_ct[4], two_bias[2], row[] = {1, 0};
	float *scratch = malloc((size_t)emeans_kernel_scratch(2) * sizeof(float));
	emeans_kernel two;
	emeans_kernel_init(&two, two_ct, two_bias, 2, 2, 0);
	emeans_kernel_set(&two, 0, two_c);
	emeans_kernel_set(&two, 1, two_c + 2);
	int64_t first = 0;
	int32_t label;
	emeans_kernel_nearest(&two, row, &first, 1, &label, scratch);
	CHECK(label == 1 && two_bias[0] == 1.0f, "label %d", label);
	// Inner product: bias 0, (1, 0) prefers (1, 0) to (0, 1).
	two.inner_product = 1;
	emeans_kernel_set(&two, 0, two_c);
	emeans_kernel_set(&two, 1, two_c + 2);
	emeans_kernel_nearest(&two, row, &first, 1, &label, scratch);
	CHECK(label == 1 && two_bias[0] == 0.0f && two_bias[1] == 0.0f, "inner product label %d", label);
	free(scratch);
}

static void count_part(void *arg, int part, int parts) {
	int *hits = arg;
	hits[part] += parts;
}

static void test_parallel_for(void) {
	// Every part runs once and sees the clamped part count: 5 parts, then 0 clamped to 1, 1000 to 64.
	int hits[EMEANS_MAX_THREADS] = {0};
	emeans_parallel_for(count_part, hits, 5);
	CHECK(hits[0] == 5 && hits[4] == 5 && hits[5] == 0, "5 parts");
	memset(hits, 0, sizeof(hits));
	emeans_parallel_for(count_part, hits, 0);
	CHECK(hits[0] == 1 && hits[1] == 0, "0 parts runs one");
	memset(hits, 0, sizeof(hits));
	emeans_parallel_for(count_part, hits, 1000);
	CHECK(hits[0] == EMEANS_MAX_THREADS && hits[EMEANS_MAX_THREADS - 1] == EMEANS_MAX_THREADS, "clamped to 64");
}

// The assignment of a large batch is split across threads; the labels, centroids and objectives must be the
// same bits on any number of threads. One batch of all 6000 rows: 6000 x 64 x 32 = 12.3e6 units, 3 parts.
static void reverse_parts(void *ctx, emeans_task_fn fn, void *arg, int parts) {
	++*(int *)ctx;
	for (int part = parts - 1; part >= 0; part--) {
		fn(arg, part, parts);
	}
}

static void test_fit_threads_same_result(void) {
	enum { N = 6000, D = 32, K = 64 };
	float *x = malloc(sizeof(float) * N * D);
	for (int i = 0; i < N * D; i++) {
		x[i] = (float)sin(i * 0.311) + (float)((i / D) % 7) * 3.0f;
	}
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 2;
	p.batch_size = N;
	static fit_result one, many;
	CHECK(fit(x, N, D, K, &p, &one) == EMEANS_OK, "%s", one.err);
	p.threads = 4;
	CHECK(fit(x, N, D, K, &p, &many) == EMEANS_OK, "%s", many.err);
	CHECK(memcmp(one.centroids, many.centroids, sizeof(float) * K * D) == 0 &&
	          memcmp(one.labels, many.labels, sizeof(int32_t) * N) == 0 && one.obj[1] == many.obj[1],
	      "1 and 4 threads give different results");
	// A caller's runner, here running the parts one after another in reverse order: the same result.
	int calls = 0;
	p.parallel = reverse_parts;
	p.parallel_ctx = &calls;
	CHECK(fit(x, N, D, K, &p, &many) == EMEANS_OK, "%s", many.err);
	CHECK(calls > 0, "the caller's runner was used");
	CHECK(memcmp(one.centroids, many.centroids, sizeof(float) * K * D) == 0 &&
	          memcmp(one.labels, many.labels, sizeof(int32_t) * N) == 0 && one.obj[1] == many.obj[1],
	      "the caller's runner gives a different result");
	free(x);
}

static void test_normalize(void) {
	// (3, 4) has norm 5; (1e30, 1e30) would overflow a float norm, but scales first: each becomes 1/sqrt(2).
	float v[] = {3, 4}, big[] = {1e30f, -1e30f}, zero[] = {0, 0}, out[2];
	emeans_normalize(v, out, 2);
	CHECK_NEAR(out[0], 0.6, 1e-7);
	CHECK_NEAR(out[1], 0.8, 1e-7);
	emeans_normalize(big, big, 2);
	CHECK_NEAR(big[0], 1 / sqrt(2.0), 1e-7);
	CHECK_NEAR(big[1], -1 / sqrt(2.0), 1e-7);
	emeans_normalize(zero, out, 2);
	CHECK(out[0] == 0 && out[1] == 0, "zero stays zero");
	// (1, 2, 2) . (2, 0, 1) = 4.
	const float a[] = {1, 2, 2}, b[] = {2, 0, 1};
	CHECK(emeans_dot(a, b, 3) == 4.0, "dot");
}

// Unit vectors near three directions in 3-D: e1, e2 and e3, tilted by small angles. Row i belongs to
// direction i % 3.
static void make_directions(float *x, int64_t n) {
	for (int64_t i = 0; i < n; i++) {
		float v[3] = {0.1f * (float)sin(i * 1.7), 0.1f * (float)cos(i * 2.3), 0.1f * (float)sin(i * 0.9)};
		v[i % 3] += 1.0f;
		emeans_normalize(v, x + i * 3, 3);
	}
}

static void test_fit_spherical(void) {
	enum { N = 150, D = 3, K = 3 };
	float x[N * D];
	make_directions(x, N);
	emeans_params p;
	emeans_default_params(&p);
	p.spherical = 1;
	p.nepochs = 3;
	fit_result r;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK(pure_blobs(r.labels, N), "each direction is one cluster");
	for (int j = 0; j < K; j++) {
		CHECK_NEAR(emeans_dot(r.centroids + j * D, r.centroids + j * D, D), 1.0, 1e-6);
	}
	// The objective is the sum of 2 - 2 x.c: between 0 and 4 per row, small for tight directions.
	CHECK(r.obj[2] >= 0 && r.obj[2] < 0.1 * N, "obj %g", r.obj[2]);
	// Each centroid is the normalised mean of its rows: the mean's direction, so x.c is largest for its own.
	double own = emeans_dot(x, r.centroids + r.labels[0] * D, D);
	CHECK(own > 0.95, "row 0 to its centroid: %g", own);
}

//===--------------------------------------------------------------------===//
// Lloyd mode and frames
//===--------------------------------------------------------------------===//

typedef struct {
	int count;
	double epochs[16];
	int64_t steps[16];
	float last[4];
	int finals;
} frame_log;

static void log_frame(void *ctx, const emeans_frame *f) {
	frame_log *log = ctx;
	log->epochs[log->count] = f->epoch;
	log->steps[log->count++] = f->step;
	memcpy(log->last, f->centroids, sizeof(log->last));
	log->finals += f->final;
}

static void test_fit_lloyd_mode_and_frames(void) {
	// Lloyd from centroids 0 and 1 on 0 1 2 3 10 11 (x axis): (0, 5.4), then (1, 8), then 3 is 2 from 1 and 5
	// from 8, so (0 + 1 + 2 + 3) / 4 = 1.5 and (10 + 11) / 2 = 10.5.
	emeans_params p;
	fit_result r;
	frame_log log = {0};
	line_params(&p, 3.0);
	p.constant_step = 1;
	p.unused_threshold = 0;
	p.on_frame = log_frame;
	p.frame_ctx = &log;
	p.frame_every = 1;
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
	CHECK_NEAR(r.centroids[0], 1.5, 1e-6);
	CHECK_NEAR(r.centroids[2], 10.5, 1e-6);
	// Frames: the start, one per step (one batch per pass), and the final: epochs 0, 1, 2, 3 and 3.
	CHECK(log.count == 5 && log.finals == 1, "%d frames", log.count);
	CHECK(log.epochs[0] == 0 && log.epochs[1] == 1 && log.epochs[3] == 3 && log.epochs[4] == 3, "epochs");
	CHECK(log.steps[0] == 0 && log.steps[4] == 3, "steps");
	CHECK(log.last[0] == r.centroids[0] && log.last[2] == r.centroids[2], "the final frame is the result");
	// Without on_frame nothing is called; frame_every 0 still gives the first and the final frame.
	frame_log quiet = {0};
	p.frame_every = 0;
	p.frame_ctx = &quiet;
	CHECK(fit(LINE, 6, 2, 2, &p, &r) == EMEANS_OK && quiet.count == 2, "%d frames", quiet.count);
}

//===--------------------------------------------------------------------===//
// Geometry
//===--------------------------------------------------------------------===//

static void test_wkb_points(void) {
	// The WKB DuckDB writes for POINT(1 2), POINT Z(1 2 3), POINT EMPTY and LINESTRING(0 0, 1 1).
	static const uint8_t point[] = {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0, 0, 0, 0, 0, 0, 0, 0x40};
	static const uint8_t point_z[] = {1, 0xe9, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 0, 0, 0, 0,
	                                  0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 8, 0x40};
	static const uint8_t empty[] = {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xf8, 0x7f, 0, 0, 0, 0, 0, 0, 0xf8, 0x7f};
	static const uint8_t line[] = {1, 2, 0, 0, 0, 2, 0, 0, 0};
	// Big-endian POINT(1 2), and extended WKB with an SRID (4326 = 0x10e6) before the coordinates.
	static const uint8_t big[] = {0, 0, 0, 0, 1, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 0};
	static const uint8_t srid[] = {1, 1, 0, 0, 0x20, 0xe6, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0xf0, 0x3f,
	                               0, 0, 0, 0, 0, 0, 0, 0x40};
	double x = 0, y = 0;
	CHECK(emeans_wkb_point(point, sizeof(point), &x, &y) == EMEANS_WKB_POINT && x == 1 && y == 2, "point");
	CHECK(emeans_wkb_point(point_z, sizeof(point_z), &x, &y) == EMEANS_WKB_POINT && x == 1 && y == 2, "point z");
	CHECK(emeans_wkb_point(big, sizeof(big), &x, &y) == EMEANS_WKB_POINT && x == 1 && y == 2, "big-endian");
	CHECK(emeans_wkb_point(srid, sizeof(srid), &x, &y) == EMEANS_WKB_POINT && x == 1 && y == 2, "srid");
	CHECK(emeans_wkb_point(empty, sizeof(empty), &x, &y) == EMEANS_WKB_EMPTY, "empty");
	CHECK(emeans_wkb_point(line, sizeof(line), &x, &y) == EMEANS_WKB_NOT_POINT, "linestring");
	CHECK(emeans_wkb_point(point, 10, &x, &y) == EMEANS_WKB_MALFORMED, "short");
	CHECK(emeans_wkb_point(point, 3, &x, &y) == EMEANS_WKB_MALFORMED, "shorter");
	static const uint8_t bad_order[] = {7, 1, 0, 0, 0};
	CHECK(emeans_wkb_point(bad_order, sizeof(bad_order), &x, &y) == EMEANS_WKB_MALFORMED, "byte order");
}

static void test_sphere(void) {
	CHECK(emeans_crs_is_geographic("OGC:CRS84") && emeans_crs_is_geographic("EPSG:4326"), "geographic");
	CHECK(!emeans_crs_is_geographic("EPSG:3006") && !emeans_crs_is_geographic(NULL), "planar");
	// Stockholm (18.07 E, 59.33 N) there and back; (0, 0) is the x axis; the north pole is z.
	float v[3];
	double lon, lat;
	emeans_lonlat_to_unit(18.07, 59.33, v);
	emeans_unit_to_lonlat(v, &lon, &lat);
	CHECK_NEAR(lon, 18.07, 1e-5);
	CHECK_NEAR(lat, 59.33, 1e-5);
	emeans_lonlat_to_unit(0, 0, v);
	CHECK(v[0] == 1 && fabsf(v[1]) < 1e-7f && fabsf(v[2]) < 1e-7f, "(0, 0)");
	float pole[3], equator[3], across[3], near_across[3];
	emeans_lonlat_to_unit(0, 90, pole);
	// A quarter of the great circle: R pi / 2 = 10,007,557 m.
	CHECK_NEAR(emeans_great_circle_m(v, pole), EMEANS_EARTH_RADIUS_M * 3.14159265358979 / 2, 1);
	// Across the antimeridian: 179.9 E and 179.9 W are 0.2 degrees apart, R 0.2 pi / 180 = 22,239 m.
	emeans_lonlat_to_unit(179.9, 0, across);
	emeans_lonlat_to_unit(-179.9, 0, near_across);
	CHECK_NEAR(emeans_great_circle_m(across, near_across), EMEANS_EARTH_RADIUS_M * 0.2 * 3.14159265358979 / 180, 2);
	emeans_lonlat_to_unit(10, 0, equator);
	CHECK(emeans_great_circle_m(equator, equator) == 0, "same point");
}

static void test_sort_rows(void) {
	// Rows of 2: (2, 1), (1, 5), (2, 0), (1, 5), (0, 9) sort to (0, 9), (1, 5), (1, 5), (2, 0), (2, 1).
	float rows[] = {2, 1, 1, 5, 2, 0, 1, 5, 0, 9}, tmp[10];
	const float sorted[] = {0, 9, 1, 5, 1, 5, 2, 0, 2, 1};
	emeans_sort_rows(rows, tmp, 5, 2);
	CHECK(memcmp(rows, sorted, sizeof(sorted)) == 0, "sorted rows");
	float one[] = {3, 4}, t1[2];
	emeans_sort_rows(one, t1, 1, 2);
	CHECK(one[0] == 3 && one[1] == 4, "one row");
	// Four rows: the result ends in rows after an even number of passes, in tmp after an odd one.
	float four[] = {4, 3, 2, 1}, t4[4];
	emeans_sort_rows(four, t4, 4, 1);
	CHECK(four[0] == 1 && four[3] == 4, "four rows");
	float three[] = {3, 1, 2}, t3[3];
	emeans_sort_rows(three, t3, 3, 1);
	CHECK(three[0] == 1 && three[1] == 2 && three[2] == 3, "three rows");
}

//===--------------------------------------------------------------------===//
// k-means++ seeding
//===--------------------------------------------------------------------===//

static void test_kmeans_plus_plus(void) {
	// Nine points near 0 and one at 100 (x axis), k = 2, one pass of one batch with alpha0 = 1 so the
	// result is one Lloyd step from the seeds. Whichever point seeds first, the second seed is drawn with
	// weight proportional to squared distance: from a seed near 0 the point at 100 carries
	// 100^2 / (100^2 + sum of the others' squares <= 9 * 0.8^2) > 99.9% of the weight. So for every seed the
	// clusters are {near 0} and {100}: centroids 0.4 and 100.
	float x[20];
	for (int i = 0; i < 9; i++) {
		x[2 * i] = 0.1f * (float)i;
		x[2 * i + 1] = 0;
	}
	x[18] = 100;
	x[19] = 0;
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 1;
	p.batch_size = 10;
	p.alpha0 = 1;
	int separated = 0;
	for (uint32_t seed = 0; seed < 20; seed++) {
		fit_result r;
		p.seed = seed;
		CHECK(fit(x, 10, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
		float lo = fminf(r.centroids[0], r.centroids[2]), hi = fmaxf(r.centroids[0], r.centroids[2]);
		separated += fabsf(lo - 0.4f) < 1e-5f && hi == 100.0f;
	}
	CHECK(separated == 20, "k-means++ separated the far point for %d of 20 seeds", separated);
	// Identical points: every distance is 0 after the first seed, and the draw falls back to uniform.
	float same[8] = {5, 5, 5, 5, 5, 5, 5, 5};
	fit_result r;
	p.seed = 1;
	p.batch_size = 0;
	p.alpha0 = 0;
	CHECK(fit(same, 4, 2, 3, &p, &r) == EMEANS_OK && r.centroids[0] == 5 && r.centroids[4] == 5, "identical points");
	// k-means++ counts one more pass in the work limit: 10 rows x k 2 x d 2 = 40 for seeding, 40 for the pass.
	p.seed = 0;
	p.max_work = 79;
	CHECK(fit(x, 10, 2, 2, &p, &r) == EMEANS_BUDGET_EXCEEDED, "budget counts the seeding pass");
	p.max_work = 80;
	CHECK(fit(x, 10, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
}

// emeans_sq_dist_gather interleaves rows but keeps each row's chain of additions, so it agrees with
// emeans_sq_dist for whole blocks of 8 rows and for a last block filled up by repeating its last row (19 =
// 2 x 8 + 3, the rows out of order). To the last bit with Apple clang; a compiler may fuse the multiply-adds
// of one and not the other, which changes the last bits only (relative 1e-12 here, sums of 7 terms near 10).
static void test_sq_dist_gather(void) {
	enum { N = 19, D = 7 };
	float x[N * D], c[D];
	for (int i = 0; i < N * D; i++) {
		x[i] = (float)sin(i * 0.731) * 3.0f;
	}
	for (int t = 0; t < D; t++) {
		c[t] = (float)cos(t * 1.9);
	}
	int64_t rows[N];
	for (int i = 0; i < N; i++) {
		rows[i] = (i * 7) % N;
	}
	double out[N];
	emeans_sq_dist_gather(x, D, rows, N, c, out);
	for (int i = 0; i < N; i++) {
		double one = emeans_sq_dist(x + rows[i] * D, c, D);
		CHECK(fabs(out[i] - one) <= 1e-12 * one, "row %d: %.17g, emeans_sq_dist %.17g", i, out[i], one);
	}
	emeans_sq_dist_gather(x, D, rows, 0, c, out); // nothing to do
}

// k-means++ computes the distances of a seeding pass in parts once n x d reaches two parts' work (2 x 4e6), and
// sums them in row order: the same seeds and result, to the bit, on 1 and 4 threads. 8190 rows x d 1000 =
// 8.19e6 is two parts' work, so 4 threads make two parts of 4095 rows (15 chunks of 256 and one of 255) where
// 1 thread makes one of 8190 (31 chunks and one of 254): the last block is partial in both, 7 rows and 6.
static void test_kmeans_plus_plus_threads(void) {
	enum { N = 8190, D = 1000, K = 2 };
	float *x = malloc((size_t)N * D * sizeof(float));
	CHECK(x != NULL, "out of memory");
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 1;
	static fit_result one, four;
	CHECK(fit(x, N, D, K, &p, &one) == EMEANS_OK, "%s", one.err);
	p.threads = 4;
	CHECK(fit(x, N, D, K, &p, &four) == EMEANS_OK, "%s", four.err);
	CHECK(memcmp(one.centroids, four.centroids, K * D * sizeof(float)) == 0, "centroids differ on 4 threads");
	CHECK(memcmp(one.obj, four.obj, (size_t)one.out.recipe.n_passes * sizeof(double)) == 0, "objective differs");
	free(x);
}

// k-means|| on the rows of test_kmeans_plus_plus. The far point has over 99% of the weight seen from a row near 0, and a
// row joins with probability k = 2 times its share, so it joins in the first round unless it is the first candidate. In
// that case each of the 9 rows near 0 joins with probability 2/9 per round, and rounds go on until there are 2
// candidates: none joins in 20 rounds with probability (7/9)^180, below 1e-19. So k-means++ over the candidates starts
// from both groups, or draws the other one with over 99.9%, as there.
static void test_seed_parallel(void) {
	float x[20] = {0};
	for (int i = 0; i < 9; i++) {
		x[2 * i] = 0.1f * (float)i;
	}
	x[18] = 100;
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PARALLEL;
	p.nepochs = 1;
	p.batch_size = 10;
	p.alpha0 = 1;
	int separated = 0;
	fit_result r;
	for (uint32_t seed = 0; seed < 20; seed++) {
		p.seed = seed;
		CHECK(fit(x, 10, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
		float lo = fminf(r.centroids[0], r.centroids[2]), hi = fmaxf(r.centroids[0], r.centroids[2]);
		separated += fabsf(lo - 0.4f) < 1e-5f && hi == 100.0f;
	}
	CHECK(separated == 20, "k-means|| separated the far point for %d of 20 seeds", separated);
	// Every row a seed: n = k = 10 distinct rows in batches of all rows, so the objective is 0.
	CHECK(fit(x, 10, 2, 10, &p, &r) == EMEANS_OK && r.obj[0] == 0, "k = n: objective %g, %s", r.obj[0], r.err);
	// Identical rows: the sum of the distances is 0 after the first candidate, and the others are drawn uniformly.
	float same[8] = {5, 5, 5, 5, 5, 5, 5, 5};
	CHECK(fit(same, 4, 2, 3, &p, &r) == EMEANS_OK && r.centroids[0] == 5 && r.centroids[4] == 5, "identical rows");
	// The work limit counts its 5 rounds: 10 rows x k 2 x d 2 = 40 for each, and 40 for the pass.
	p.max_work = 239;
	CHECK(fit(x, 10, 2, 2, &p, &r) == EMEANS_BUDGET_EXCEEDED, "the limit counts the rounds");
	p.max_work = 240;
	CHECK(fit(x, 10, 2, 2, &p, &r) == EMEANS_OK, "%s", r.err);
}

// The method depends on the sizes alone: k-means|| from the given bytes (by default 2^30, 2097152 x 128 x 4), d = 128
// and k = 64 on.
static void test_choose_seeding(void) {
	CHECK(emeans_choose_seeding(2097152, 128, 64, EMEANS_SEED_PARALLEL_MIN_BYTES) == EMEANS_SEED_PARALLEL, "all three reached");
	CHECK(emeans_choose_seeding(2097151, 128, 64, EMEANS_SEED_PARALLEL_MIN_BYTES) == EMEANS_SEED_PLUS_PLUS, "one row less");
	CHECK(emeans_choose_seeding(1000000000, 127, 64, 0) == EMEANS_SEED_PLUS_PLUS, "fewer dimensions");
	CHECK(emeans_choose_seeding(1000000000, 128, 63, 0) == EMEANS_SEED_PLUS_PLUS, "fewer clusters");
}

// The same seeds on 1 and 4 threads: a round of 8000 rows x about 20 candidates x d 100 is
// about 16e6, up to 4 parts of 4e6.
static void test_seed_parallel_threads(void) {
	enum { N = 8000, D = 100, K = 20 };
	float *x = malloc((size_t)N * D * sizeof(float));
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PARALLEL;
	p.nepochs = 1;
	static fit_result one, four;
	CHECK(fit(x, N, D, K, &p, &one) == EMEANS_OK, "%s", one.err);
	p.threads = 4;
	CHECK(fit(x, N, D, K, &p, &four) == EMEANS_OK, "%s", four.err);
	CHECK(memcmp(one.centroids, four.centroids, K * D * sizeof(float)) == 0 && one.obj[0] == four.obj[0],
	      "differs on 4 threads");
	free(x);
}

//===--------------------------------------------------------------------===//
// Spatial: kd order, nearest centroid, k-means++ on blocks
//===--------------------------------------------------------------------===//

// A small LCG for test data (state passed in, no globals): values in [0, 1).
static double lcg01(uint64_t *state) {
	*state = *state * 6364136223846793005ULL + 1442695040888963407ULL;
	return (double)(*state >> 11) / 9007199254740992.0;
}

static void test_kd_order(void) {
	// 1000 points, a quarter of them repeats of one point; leaves of at most 64. A range above 64 is
	// halved, so every leaf holds 32 to 64 points (1000 -> 500 -> 250 -> 125 -> 62 or 63), and the leaves
	// are a permutation of the points in order.
	enum { N = 1000, D = 2, LEAF = 64 };
	static float x[N * D];
	uint64_t st = 7;
	for (int i = 0; i < N * D; i++) {
		x[i] = i % 4 == 0 ? 0.5f : (float)lcg01(&st);
	}
	int64_t idx[N], starts[N + 1], seen[N] = {0};
	for (int i = 0; i < N; i++) {
		idx[i] = i;
	}
	int64_t leaves = emeans_kd_order((emeans_coords) {x, NULL, D}, idx, N, LEAF, NULL, NULL, starts);
	CHECK(leaves == 16 && leaves <= emeans_kd_max_leaves(N, LEAF), "%lld leaves", (long long)leaves);
	CHECK(starts[0] == 0 && starts[leaves] == N, "leaf bounds");
	for (int64_t b = 0; b < leaves; b++) {
		int64_t m = starts[b + 1] - starts[b];
		CHECK(m >= 32 && m <= LEAF, "leaf %lld holds %lld", (long long)b, (long long)m);
	}
	for (int i = 0; i < N; i++) {
		seen[idx[i]]++;
	}
	int dup = 0;
	for (int i = 0; i < N; i++) {
		dup += seen[i] != 1;
	}
	CHECK(dup == 0, "not a permutation: %d", dup);
	// Node slots: 1000 > 64 for depths 0..3 (1000, 500, 250, 125), so 2^4 = 16; at most leaf points, 1.
	CHECK(emeans_kd_nodes(N, LEAF) == 16 && emeans_kd_nodes(64, LEAF) == 1, "node slots");
	CHECK(emeans_kd_max_leaves(64, LEAF) == 1 && emeans_kd_max_leaves(1000, LEAF) == 31, "leaf bound");
}

// Points along a steep V, in the order of x: y = 4 |x - 0.5| spreads over [0, 2] against x's [0, 1), so the root
// splits on y. The first and last points of a range are the highest and the middle one the lowest, so a median of
// those three is the maximum in every round, and the selection was quadratic: 4.8 s for 200,000 points on a
// release build. With hashed positions it takes milliseconds; 2 s of CPU leaves room for the sanitizers.
static void test_kd_order_v(void) {
	enum { N = 200000, D = 2, LEAF = 64 };
	double *x = malloc(sizeof(double) * N * D);
	int64_t *idx = malloc(sizeof(int64_t) * N);
	int64_t nodes = emeans_kd_nodes(N, LEAF);
	int8_t *axis = malloc((size_t)nodes + 1);
	double *split = malloc(sizeof(double) * (size_t)(nodes + 1));
	for (int i = 0; i < N; i++) {
		x[i * D] = (double)i / N;
		x[i * D + 1] = 4.0 * fabs((double)i / N - 0.5);
		idx[i] = i;
	}
	clock_t start = clock();
	emeans_kd_order((emeans_coords) {NULL, x, D}, idx, N, LEAF, axis, split, NULL);
	double cpu = (double)(clock() - start) / CLOCKS_PER_SEC;
	CHECK(cpu < 2.0, "kd order of %d points on a V took %.2f s of CPU", N, cpu);
	// The root splits at the median along y: no point of the first half above the split, none of the second below.
	int bad = axis[1] != 1;
	for (int i = 0; i < N; i++) {
		double y = x[idx[i] * D + 1];
		bad += i < N / 2 ? y > split[1] : y < split[1];
	}
	CHECK(bad == 0, "root split on axis %d: %d points on the wrong side", axis[1], bad);
	free(x);
	free(idx);
	free(axis);
	free(split);
}

static int64_t brute_nearest(const double *c, int64_t k, int64_t d, const double *q) {
	int64_t best = 0;
	double best_d = INFINITY;
	for (int64_t j = 0; j < k; j++) {
		double dist = emeans_sq_dist_d(q, c + j * d, d);
		if (dist < best_d) {
			best_d = dist;
			best = j;
		}
	}
	return best;
}

// The tree against a scan of every centroid, on queries at random, on centroids themselves and halfway
// between two (exact ties), with repeated centroids (ties again): the same label every time.
static int64_t kdtree_disagreements(int64_t k, int64_t d, uint64_t seed) {
	static double c[2000 * 3];
	uint64_t st = seed;
	for (int64_t i = 0; i < k * d; i++) {
		c[i] = i % 7 == 0 && i >= d ? c[i - d] : floor(lcg01(&st) * 64.0) / 4.0; // a grid: many ties
	}
	emeans_kdtree t;
	char err[EMEANS_ERR_LEN];
	if (emeans_kdtree_build(&t, c, k, d, err)) {
		return -1;
	}
	int64_t bad = 0;
	for (int64_t i = 0; i < 3000; i++) {
		double q[3];
		int64_t a = (int64_t)(lcg01(&st) * (double)k), b = (int64_t)(lcg01(&st) * (double)k);
		for (int64_t u = 0; u < d; u++) {
			q[u] = i % 3 == 0 ? lcg01(&st) * 16.0 : i % 3 == 1 ? c[a * d + u] : 0.5 * (c[a * d + u] + c[b * d + u]);
		}
		bad += emeans_kdtree_nearest(&t, q) != brute_nearest(c, k, d, q);
	}
	emeans_kdtree_free(&t);
	return bad;
}

static void test_kdtree_nearest(void) {
	const int64_t ks[] = {1, 5, 8, 9, 100, 2000};
	for (int i = 0; i < 6; i++) {
		for (int64_t d = 2; d <= 3; d++) {
			int64_t bad = kdtree_disagreements(ks[i], d, (uint64_t)(11 * i + d));
			CHECK(bad == 0, "k %lld d %lld: %lld labels differ from the scan", (long long)ks[i], (long long)d,
			      (long long)bad);
		}
	}
	// Out of memory: each of the three allocations in turn fails and is reported, nothing leaks.
	double c[6] = {0, 0, 1, 1, 2, 2};
	for (long fail_at = 1; fail_at <= 3; fail_at++) {
		emeans_kdtree t;
		char err[EMEANS_ERR_LEN] = "";
		emeans_fail_countdown = fail_at;
		CHECK(emeans_kdtree_build(&t, c, 3, 2, err) == 1 && strstr(err, "out of memory"), "allocation %ld", fail_at);
	}
	emeans_fail_countdown = 0;
}

// The blocks against a pass over all rows: after each of 60 centroids (rows, and points between rows),
// every row's min_dist, kept by row, is exactly what the pass computes with emeans_sq_dist and '<', and every chunk
// (16 rows here) with a row whose min_dist changed is flagged and listed once.
static int64_t seed_blocks_disagreements(int64_t d, uint64_t seed) {
	enum { N = 3000, J = 60 };
	static float x[N * 3], c[3];
	static int64_t order[N], start[N + 1];
	enum { CHUNK = 16, CHUNKS = (N + CHUNK - 1) / CHUNK };
	static double min_dist[N], mx[N], ref[N];
	static float box[2 * 3 * N];
	static uint8_t dirty[CHUNKS];
	static int64_t touched[CHUNKS];
	memset(dirty, 0, sizeof(dirty));
	uint64_t st = seed;
	for (int64_t i = 0; i < N * d; i++) {
		x[i] = i % 5 == 0 && i >= d ? x[i - d] : (float)(floor(lcg01(&st) * 4.0) * 10.0 + lcg01(&st));
	}
	emeans_seed_blocks sb = {.x = x, .n = N, .d = d, .order = order, .start = start, .min_dist = min_dist, .max = mx,
	                         .box = box, .chunk_rows = CHUNK, .dirty = dirty, .touched = touched};
	emeans_seed_blocks_prepare(&sb);
	int64_t bad = sb.blocks > emeans_seed_blocks_room(N);
	for (int64_t j = 0; j < J; j++) {
		int64_t r = (int64_t)(lcg01(&st) * N);
		for (int64_t t = 0; t < d; t++) {
			c[t] = j % 2 ? x[r * d + t] : (float)(lcg01(&st) * 40.0);
		}
		emeans_seed_blocks_update(&sb, c, j == 0);
		for (int64_t i = 0; i < N; i++) {
			double dist = emeans_sq_dist(x + i * d, c, d);
			int changed = j == 0 || dist < ref[i];
			ref[i] = changed ? dist : ref[i];
			bad += min_dist[i] != ref[i];
			bad += changed && !dirty[i / CHUNK]; // a chunk left out would keep a stale sum
		}
		bad += sb.n_touched > CHUNKS;
		for (int64_t t = 0; t < sb.n_touched; t++) {
			bad += !dirty[touched[t]];
			dirty[touched[t]] = 0;
		}
		for (int64_t c2 = 0; c2 < CHUNKS; c2++) {
			bad += dirty[c2]; // every flagged chunk is on the list
		}
		sb.n_touched = 0;
	}
	return bad;
}

// emeans_draw_chunk over chunk sums 0, 2 and 3 (total 5): a target in (0, 2] lands in chunk 1 and keeps its value,
// one in (2, 5] lands in chunk 2 less 2; past the total (rounding), the last chunk with weight, 2, and a target of
// infinity, which takes that chunk's last row with weight. Chunk 0, with no weight, is never the answer.
static void test_draw_chunk(void) {
	const double sums[3] = {0, 2, 3};
	double t = 1e-300;
	CHECK(emeans_draw_chunk(sums, 3, &t) == 1 && t == 1e-300, "first chunk with weight");
	t = 2;
	CHECK(emeans_draw_chunk(sums, 3, &t) == 1 && t == 2, "the end of chunk 1");
	t = 2.5;
	CHECK(emeans_draw_chunk(sums, 3, &t) == 2 && t == 0.5, "chunk 2: 2.5 - 2 = %g", t);
	t = 6;
	CHECK(emeans_draw_chunk(sums, 3, &t) == 2 && isinf(t), "past the total");
	const double tail[2] = {4, 0};
	t = 5;
	CHECK(emeans_draw_chunk(tail, 2, &t) == 0 && isinf(t), "the last chunk with weight is not the last chunk");
	CHECK(emeans_draw_chunks(0) == 0 && emeans_draw_chunks(64) == 1 && emeans_draw_chunks(65) == 2, "chunk count");
}

static void test_seed_blocks(void) {
	for (int64_t d = 1; d <= 3; d++) {
		int64_t bad = seed_blocks_disagreements(d, (uint64_t)(5 + d));
		CHECK(bad == 0, "d %lld: %lld min_dist values differ from a full pass", (long long)d, (long long)bad);
	}
}

// emeans_seed_blocks_prepare stops when asked: on a range of 65,536 rows or more before it is split (the root of 70,000
// rows here, so no leaf is cut), and while the boxes are drawn (at block 0, for 100 rows). The blocks are then marked
// stopped.
static int always(void *ctx) {
	(void)ctx;
	return 1;
}

static void test_seed_blocks_interrupted(void) {
	enum { N = 70000 };
	static float x[N * 2];
	static int64_t order[N], start[N + 1];
	static double min_dist[N], mx[N];
	static float box[2 * 2 * N];
	static uint8_t dirty[N];
	static int64_t touched[N];
	uint64_t st = 9;
	for (int i = 0; i < N * 2; i++) {
		x[i] = (float)lcg01(&st);
	}
	emeans_seed_blocks big = {.x = x, .n = N, .d = 2, .order = order, .start = start, .min_dist = min_dist,
	                          .max = mx, .box = box, .chunk_rows = 64, .dirty = dirty, .touched = touched,
	                          .interrupted = always};
	emeans_seed_blocks_prepare(&big);
	CHECK(big.stopped && big.blocks == 0, "70,000 rows: stopped %d, %lld blocks", big.stopped, (long long)big.blocks);
	emeans_seed_blocks small = {.x = x, .n = 100, .d = 2, .order = order, .start = start, .min_dist = min_dist,
	                          .max = mx, .box = box, .chunk_rows = 64, .dirty = dirty, .touched = touched,
	                          .interrupted = always};
	emeans_seed_blocks_prepare(&small);
	CHECK(small.stopped, "100 rows: not stopped while boxing");
	emeans_seed_blocks never = {.x = x, .n = 100, .d = 2, .order = order, .start = start, .min_dist = min_dist,
	                          .max = mx, .box = box, .chunk_rows = 64, .dirty = dirty, .touched = touched,
	                          .interrupted = NULL};
	emeans_seed_blocks_prepare(&never);
	CHECK(!never.stopped && never.blocks == 2, "no callback: %lld blocks", (long long)never.blocks);
	// The fit on blocks (d = 2, k = 128 >= SEED_BLOCKS_MIN_K) returns EMEANS_INTERRUPTED: 1,000 rows (fit_result
	// holds 8,192 labels), so the order completes and the boxes stop at block 0.
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 1;
	p.interrupted = always;
	static fit_result r;
	CHECK(fit(x, 1000, 2, 128, &p, &r) == EMEANS_INTERRUPTED, "fit on blocks: %s", r.err);
}

static int cmp_float2(const void *a, const void *b) {
	const float *u = a, *v = b;
	return u[0] != v[0] ? (u[0] < v[0] ? -1 : 1) : (u[1] < v[1] ? -1 : u[1] > v[1]);
}

static void test_kmeans_plus_plus_blocks(void) {
	// k = n distinct points in the plane, over many blocks of the kd order: a chosen point has min_dist 0
	// and cannot be drawn again, so k-means++ picks every point once, unless a block was wrongly left
	// stale. One Lloyd step (one batch of all rows, alpha0 = 1) then keeps each centroid on its own point,
	// its nearest. So the sorted centroids are the sorted points, for every seed.
	enum { N = 600, D = 2 };
	static float x[N * D], cx[N * D];
	for (int i = 0; i < N; i++) {
		x[2 * i] = (float)(i % 30) + 0.25f * (float)(i % 7);
		x[2 * i + 1] = (float)(i / 30) * 1.5f;
	}
	memcpy(cx, x, sizeof(x));
	qsort(cx, N, 2 * sizeof(float), cmp_float2);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 1;
	p.batch_size = N;
	p.alpha0 = 1;
	static fit_result r;
	for (uint32_t seed = 1; seed <= 3; seed++) {
		p.seed = seed;
		CHECK(fit(x, N, D, N, &p, &r) == EMEANS_OK, "%s", r.err);
		qsort(r.centroids, N, 2 * sizeof(float), cmp_float2);
		CHECK(memcmp(r.centroids, cx, sizeof(cx)) == 0, "seed %u: k-means++ did not pick every point once", seed);
	}
	// Four blobs 1000 apart with spread 1, 150 points each, k = 4: once one blob has a centroid, its points
	// weigh at most 150 * 2 against 150 * 1000^2 for each other blob, so the seeds land in four blobs (the
	// chance of a repeat is below 1e-5 per draw) and the centroids end on the blob centres.
	enum { M = 600 };
	static float y[M * D];
	uint64_t st = 3;
	for (int i = 0; i < M; i++) {
		y[2 * i] = (float)(1000 * (i % 2)) + (float)lcg01(&st);
		y[2 * i + 1] = (float)(1000 * ((i / 2) % 2)) + (float)lcg01(&st);
	}
	int found = 0;
	for (uint32_t seed = 0; seed < 10; seed++) {
		p.seed = seed;
		CHECK(fit(y, M, D, 4, &p, &r) == EMEANS_OK, "%s", r.err);
		int corners = 0;
		for (int j = 0; j < 4; j++) {
			float cxj = r.centroids[2 * j], cyj = r.centroids[2 * j + 1];
			corners |= 1 << ((cxj > 500) + 2 * (cyj > 500));
		}
		found += corners == 15;
	}
	CHECK(found == 10, "one centroid per blob for %d of 10 seeds", found);
}

static void test_kmeans_plus_plus_wide(void) {
	// Above three dimensions k-means++ keeps the full pass over the rows: the far point of
	// test_kmeans_plus_plus in four dimensions (the other two zero), centroids 0.4 and 100 for every seed.
	float x[40] = {0};
	for (int i = 0; i < 9; i++) {
		x[4 * i] = 0.1f * (float)i;
	}
	x[36] = 100;
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 1;
	p.batch_size = 10;
	p.alpha0 = 1;
	int separated = 0;
	for (uint32_t seed = 0; seed < 20; seed++) {
		fit_result r;
		p.seed = seed;
		CHECK(fit(x, 10, 4, 2, &p, &r) == EMEANS_OK, "%s", r.err);
		float lo = fminf(r.centroids[0], r.centroids[4]), hi = fmaxf(r.centroids[0], r.centroids[4]);
		separated += fabsf(lo - 0.4f) < 1e-5f && hi == 100.0f;
	}
	CHECK(separated == 20, "k-means++ separated the far point for %d of 20 seeds", separated);
}

// A caller's allocator: emeans_fit takes its workspace from it, returns it, and passes its error on. The
// allocator hands out garbage-filled memory, so the result matching calloc's shows the fit zeroes it.
typedef struct {
	int allocs, releases;
	int fail;
} counting_allocator;

static void *counting_alloc(void *ctx, size_t bytes, void **handle, char *err) {
	counting_allocator *a = ctx;
	if (a->fail) {
		snprintf(err, EMEANS_ERR_LEN, "the pool is empty");
		return NULL;
	}
	a->allocs++;
	*handle = malloc(bytes);
	if (*handle) {
		memset(*handle, 0xA5, bytes);
	}
	return *handle;
}

static void counting_release(void *ctx, void *handle) {
	((counting_allocator *)ctx)->releases++;
	free(handle);
}

static void test_fit_allocator(void) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	fit_result plain, pooled;
	CHECK(fit(x, N, D, K, &p, &plain) == EMEANS_OK, "%s", plain.err);
	counting_allocator a = {0, 0, 0};
	p.allocator = (emeans_allocator) {counting_alloc, counting_release, &a};
	CHECK(fit(x, N, D, K, &p, &pooled) == EMEANS_OK, "%s", pooled.err);
	CHECK(a.allocs == 1 && a.releases == 1, "%d allocations, %d releases", a.allocs, a.releases);
	CHECK(memcmp(plain.centroids, pooled.centroids, sizeof(float) * K * D) == 0 &&
	          memcmp(plain.labels, pooled.labels, sizeof(int32_t) * N) == 0,
	      "the allocator does not change the result");
	a.fail = 1;
	CHECK(fit(x, N, D, K, &p, &pooled) == EMEANS_OOM && strcmp(pooled.err, "the pool is empty") == 0, "%s",
	      pooled.err);
	CHECK(a.releases == 1, "nothing released after a failed allocation");
}

// The caller's interrupted() stops a fit: asked during k-means++ and once per step, never again after it
// says yes, and the fit returns EMEANS_INTERRUPTED with the workspace released.
typedef struct {
	int calls;
	int stop_at; // say yes on this call
} stop_counter;

static int stop_after(void *ctx) {
	stop_counter *c = ctx;
	return ++c->calls >= c->stop_at;
}

static void test_fit_interrupted(void) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	counting_allocator a = {0, 0, 0};
	p.allocator = (emeans_allocator) {counting_alloc, counting_release, &a};
	fit_result r;
	stop_counter never = {0, 1 << 30};
	p.interrupted = stop_after;
	p.interrupt_ctx = &never;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_OK, "%s", r.err);
	// k - 1 = 2 asks in k-means++, then one per pass and one per step.
	CHECK(never.calls > K - 1, "asked %d times", never.calls);
	for (int stop_at = 1; stop_at <= never.calls; stop_at += never.calls / 4 + 1) {
		stop_counter c = {0, stop_at};
		p.interrupt_ctx = &c;
		CHECK(fit(x, N, D, K, &p, &r) == EMEANS_INTERRUPTED && strcmp(r.err, "interrupted") == 0,
		      "stop at call %d: %s", stop_at, r.err);
		CHECK(c.calls == stop_at, "not asked again after yes: %d calls", c.calls);
	}
	CHECK(a.allocs == a.releases, "%d allocations, %d releases", a.allocs, a.releases);
}


//===--------------------------------------------------------------------===//
// emeans_stream
//===--------------------------------------------------------------------===//

typedef struct {
	float centroids[64 * 32];
	double obj[16];
	int64_t counts[64];
	emeans_output out;
	char err[EMEANS_ERR_LEN];
} stream_result;

// Feeds every pass the rows of emeans_fit's permutation for it (seed stream 2, the pass seed from
// emeans_epoch_seed, as src/core/emeans.c draws it), `chunk` rows per call, and finishes the stream.
static int stream_fit(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, int64_t chunk,
                      stream_result *r) {
	r->out = (emeans_output) {r->centroids, NULL, r->obj, 0, {0}};
	r->err[0] = '\0';
	emeans_stream *st;
	int rc = emeans_stream_begin(n, d, k, p, &r->out, &st, r->err);
	int64_t *perm = malloc(sizeof(int64_t) * (size_t)n);
	float *rows = malloc(sizeof(float) * (size_t)(chunk * d));
	for (int64_t pass = 0; rc == EMEANS_OK && emeans_stream_wanted(st) >= 0; pass++) {
		emeans_rng rng;
		int64_t m = emeans_stream_wanted(st);
		emeans_rng_seed(&rng, emeans_epoch_seed(p->seed, pass), 2);
		emeans_shuffle_prefix(&rng, perm, n, m);
		for (int64_t start = 0; rc == EMEANS_OK && start < m; start += chunk) {
			int64_t c = m - start < chunk ? m - start : chunk;
			for (int64_t i = 0; i < c; i++) {
				memcpy(rows + i * d, x + perm[start + i] * d, sizeof(float) * (size_t)d);
			}
			rc = emeans_stream_add(st, rows, c, r->err);
		}
		rc = rc == EMEANS_OK ? emeans_stream_end_pass(st, r->err) : rc;
	}
	rc = rc == EMEANS_OK ? emeans_stream_finish(st, r->counts, r->err) : rc;
	emeans_stream_free(st);
	free(perm);
	free(rows);
	return rc;
}

// Given emeans_fit's start and permutations, a stream is emeans_fit, bit for bit: the same step on the same
// batches. 2.5 epochs on 300 rows: passes of 300, 150 and 300 rows; B = 16 leaves partial batches, chunks
// of 7 rows cross batch boundaries, and d = 4 keeps revival on.
static void check_stream_matches_fit(int spherical) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 2.5;
	p.batch_size = 16;
	p.spherical = spherical;
	p.init = x + 10 * D; // rows 10, 11 and 12: one from each blob
	static fit_result f;
	static stream_result s;
	CHECK(fit(x, N, D, K, &p, &f) == EMEANS_OK, "%s", f.err);
	CHECK(stream_fit(x, N, D, K, &p, 7, &s) == EMEANS_OK, "%s", s.err);
	CHECK(memcmp(f.centroids, s.centroids, sizeof(float) * K * D) == 0, "centroids (spherical %d)", spherical);
	CHECK(f.obj[0] == s.obj[0] && f.obj[1] == s.obj[1] && f.obj[2] == s.obj[2], "objectives");
	CHECK(f.out.n_splits == s.out.n_splits && s.out.recipe.total_steps == f.out.recipe.total_steps, "steps");
	for (int j = 0; j < K; j++) {
		int64_t count = 0;
		for (int i = 0; i < N; i++) {
			count += f.labels[i] == j;
		}
		CHECK(s.counts[j] == count, "cluster %d: %lld rows, the fit's labels say %lld", j, (long long)s.counts[j],
		      (long long)count);
	}
}

static void test_stream_matches_fit(void) {
	check_stream_matches_fit(0);
	check_stream_matches_fit(1);
}

static void test_stream_errors(void) {
	emeans_params p;
	emeans_stream *st;
	stream_result r;
	r.out = (emeans_output) {r.centroids, NULL, r.obj, 0, {0}};
	line_params(&p, 1.0);
	p.init = NULL;
	CHECK(emeans_stream_begin(6, 2, 2, &p, &r.out, &st, r.err) == EMEANS_INVALID && strstr(r.err, "init") && !st,
	      "no start: %s", r.err);
	line_params(&p, 1.0);
	CHECK(emeans_stream_begin(6, 2, 7, &p, &r.out, &st, r.err) == EMEANS_INVALID && strstr(r.err, "exceed"),
	      "k > n: %s", r.err);
	CHECK(emeans_stream_begin(6, 2, 2, &p, NULL, &st, r.err) == EMEANS_INVALID, "no output");
	CHECK(emeans_stream_begin(6, 2, 2, &p, &r.out, &st, r.err) == EMEANS_OK, "%s", r.err);
	// One pass of 6 rows: 4 is short; a NaN is refused; finishing early is refused.
	CHECK(emeans_stream_add(st, LINE, 2, r.err) == EMEANS_OK && emeans_stream_wanted(st) == 4, "4 left");
	const float bad[] = {0, NAN};
	CHECK(emeans_stream_add(st, bad, 1, r.err) == EMEANS_INVALID && strstr(r.err, "NaN"), "%s", r.err);
	CHECK(emeans_stream_finish(st, NULL, r.err) == EMEANS_INVALID && strstr(r.err, "passes left"), "%s", r.err);
	CHECK(emeans_stream_end_pass(st, r.err) == EMEANS_INVALID && strstr(r.err, "4 rows short"), "%s", r.err);
	// The rest of the rows, and more than the pass takes: the extra rows are ignored.
	const float rest[] = {2, 0, 3, 0, 10, 0, 11, 0, 500, 0, 600, 0};
	CHECK(emeans_stream_add(st, rest, 6, r.err) == EMEANS_OK && emeans_stream_wanted(st) == 0, "%s", r.err);
	CHECK(emeans_stream_end_pass(st, r.err) == EMEANS_OK && emeans_stream_wanted(st) == -1, "%s", r.err);
	CHECK(emeans_stream_pass(st) == 1 && emeans_stream_recipe(st)->n_passes == 1, "one pass done");
	CHECK(emeans_stream_add(st, LINE, 1, r.err) == EMEANS_INVALID && strstr(r.err, "all its passes"), "%s", r.err);
	CHECK(emeans_stream_end_pass(st, r.err) == EMEANS_INVALID, "no pass to end");
	// One Lloyd step from (0, 1), as test_fit_one_lloyd_step: (0, 5.4), with 1 and 5 rows.
	CHECK(emeans_stream_finish(st, r.counts, r.err) == EMEANS_OK, "%s", r.err);
	CHECK_NEAR(r.centroids[2], 5.4, 1e-6);
	CHECK(r.counts[0] == 1 && r.counts[1] == 5, "counts %lld %lld", (long long)r.counts[0], (long long)r.counts[1]);
	CHECK_NEAR(r.obj[0], 186.0, 1e-9);
	emeans_stream_free(st);
	emeans_stream_free(NULL);
}

static void test_stream_out_of_memory(void) {
	// Two allocations: the stream, then its workspace.
	emeans_params p;
	stream_result r;
	line_params(&p, 2.0);
	long fail_at = 1;
	for (; fail_at < 10; fail_at++) {
		emeans_fail_countdown = fail_at;
		int rc = stream_fit(LINE, 6, 2, 2, &p, 6, &r);
		if (rc == EMEANS_OK) {
			break;
		}
		CHECK(rc == EMEANS_OOM && strstr(r.err, "out of memory"), "allocation %ld: %s", fail_at, r.err);
	}
	emeans_fail_countdown = 0;
	CHECK(fail_at == 3, "two allocations per stream, succeeded at %ld", fail_at);
}

static void test_stream_interrupted(void) {
	// Asked once per step: 2 passes of one batch each, so the second ask stops the second step.
	emeans_params p;
	stream_result r;
	line_params(&p, 2.0);
	stop_counter c = {0, 2};
	p.interrupted = stop_after;
	p.interrupt_ctx = &c;
	CHECK(stream_fit(LINE, 6, 2, 2, &p, 6, &r) == EMEANS_INTERRUPTED && strcmp(r.err, "interrupted") == 0, "%s",
	      r.err);
	CHECK(c.calls == 2, "%d asks", c.calls);
}

// Every allocation fails in turn, and every ask of interrupted() stops the fit.
static void test_seed_parallel_failures(void) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PARALLEL;
	fit_result r;
	int oom = 0;
	for (int rc = EMEANS_OOM; rc == EMEANS_OOM && oom < 10; oom += rc == EMEANS_OOM) {
		emeans_fail_countdown = oom + 1;
		rc = fit(x, N, D, K, &p, &r);
		emeans_fail_countdown = 0;
		CHECK(rc == EMEANS_OK || strstr(r.err, "out of memory"), "%s", r.err);
	}
	CHECK(oom == 2, "the workspace and the seeding, %d allocations", oom);
	counting_allocator a = {0, 0, 0};
	p.allocator = (emeans_allocator) {counting_alloc, counting_release, &a};
	stop_counter never = {0, 1 << 30};
	p.interrupted = stop_after;
	p.interrupt_ctx = &never;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_OK && a.allocs == 2, "%d allocations: %s", a.allocs, r.err);
	for (int stop_at = 1; stop_at <= never.calls; stop_at++) {
		stop_counter c = {0, stop_at};
		p.interrupt_ctx = &c;
		CHECK(fit(x, N, D, K, &p, &r) == EMEANS_INTERRUPTED && c.calls == stop_at, "stop at %d, asked %d times: %s",
		      stop_at, c.calls, r.err);
	}
	CHECK(a.allocs == a.releases, "%d allocations, %d releases", a.allocs, a.releases);
}

//===--------------------------------------------------------------------===//
// emeans_fit_external
//===--------------------------------------------------------------------===//

// A store whose blocks move whenever they are unpinned, the old bytes overwritten and freed, so a pointer kept over
// an unpin reads garbage (or is caught by ASan). It counts the pinned bytes and can fail its n-th alloc or pin.
typedef struct {
	char *data;
	size_t bytes;
	int pins;
} moving_block;

typedef struct {
	_Atomic int64_t pinned, peak; // bytes
	_Atomic int64_t live;         // blocks
	_Atomic int64_t calls;        // of alloc and pin
	int64_t fail_at;              // > 0: that call fails
} moving_store;

static int moving_fails(moving_store *m, char *err) {
	if (++m->calls == m->fail_at) {
		snprintf(err, EMEANS_ERR_LEN, "no block for you");
		return 1;
	}
	return 0;
}

static void *moving_pinned(moving_store *m, moving_block *b) {
	if (b->pins++ == 0) {
		int64_t now = m->pinned += (int64_t)b->bytes;
		m->peak = now > m->peak ? now : m->peak;
	}
	return b->data;
}

static void *moving_alloc(void *ctx, size_t bytes, void **handle, char *err) {
	if (moving_fails(ctx, err)) {
		return NULL;
	}
	moving_block *b = malloc(sizeof(*b));
	*b = (moving_block) {malloc(bytes), bytes, 0};
	memset(b->data, 0xAB, bytes); // not zeroed: nothing may rely on it
	*handle = b;
	((moving_store *)ctx)->live++;
	return moving_pinned(ctx, b);
}

// Copies without a pin of the block, as DuckDB's store reads through a pin of its own, so parts may read one block at
// once. Do not count on ThreadSanitizer to notice parts that pin a shared block instead: the atomic count of calls in
// moving_fails orders them, which can hide the race. The CHECK in moving_pin is what catches it, when two pins overlap.
static int moving_read(void *ctx, void *handle, size_t at, size_t bytes, void *dst, char *err) {
	const moving_block *b = handle;
	CHECK(at + bytes <= b->bytes, "read past the end of a block");
	if (moving_fails(ctx, err)) {
		return 1;
	}
	memcpy(dst, b->data + at, bytes);
	return 0;
}

static void *moving_pin(void *ctx, void *handle, char *err) {
	CHECK(((moving_block *)handle)->pins == 0, "pinned a block that is pinned: DuckDB's blocks do not count pins");
	return moving_fails(ctx, err) ? NULL : moving_pinned(ctx, handle);
}

static void moving_unpin(void *ctx, void *handle) {
	moving_store *m = ctx;
	moving_block *b = handle;
	CHECK(b->pins > 0, "unpinned a block that is not pinned");
	if (--b->pins == 0) {
		char *moved = malloc(b->bytes);
		memcpy(moved, b->data, b->bytes);
		memset(b->data, 0xCD, b->bytes);
		free(b->data);
		b->data = moved;
		m->pinned -= (int64_t)b->bytes;
	}
}

static void moving_release(void *ctx, void *handle) {
	moving_store *m = ctx;
	moving_block *b = handle;
	m->pinned -= b->pins > 0 ? (int64_t)b->bytes : 0;
	m->live--;
	free(b->data);
	free(b);
}

// The rows of x in pieces of at most `piece`; fails once `fail_after` rows are out (when > 0).
typedef struct {
	const float *x;
	int64_t n, d, piece, at, fail_after;
} array_source;

static int array_next(void *ctx, float *rows, int64_t max, int64_t *count, char *err) {
	array_source *a = ctx;
	if (a->fail_after > 0 && a->at >= a->fail_after) {
		return emeans_error(err, "the rows are gone");
	}
	int64_t left = a->n - a->at, c = max < a->piece ? max : a->piece;
	*count = c < left ? c : left;
	memcpy(rows, a->x + a->at * a->d, sizeof(float) * (size_t)(*count * a->d));
	a->at += *count;
	return 0;
}

typedef struct {
	size_t block_bytes;
	double budget;
	int64_t fail_at;
	moving_store store; // as the fit left it
} external_setup;

static int external(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, external_setup *e,
                    fit_result *r) {
	memset(&e->store, 0, sizeof(e->store));
	e->store.fail_at = e->fail_at;
	array_source a = {x, n, d, 7, 0, 0};
	emeans_row_source source = {array_next, &a};
	emeans_store st = {moving_alloc, moving_pin, moving_unpin, moving_read, moving_release, e->block_bytes, &e->store};
	r->out = (emeans_output) {r->centroids, NULL, r->obj, 0, {0}};
	r->err[0] = '\0';
	int rc = emeans_fit_external(&source, n, d, k, p, &st, e->budget, &r->out, r->err);
	CHECK(e->store.live == 0 && e->store.pinned == 0, "%lld blocks left, %lld bytes pinned (rc %d: %s)",
	      (long long)e->store.live, (long long)e->store.pinned, rc, r->err);
	return rc;
}

// emeans_sort_rows, then emeans_fit.
static int sorted_fit(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, fit_result *r) {
	size_t bytes = sizeof(float) * (size_t)(n * d);
	float *rows = malloc(bytes), *tmp = malloc(bytes);
	memcpy(rows, x, bytes);
	emeans_sort_rows(rows, tmp, n, d);
	int rc = fit(rows, n, d, k, p, r);
	free(rows);
	free(tmp);
	return rc;
}

static void check_external(const float *x, int64_t n, int64_t d, int64_t k, const emeans_params *p, const char *what) {
	static fit_result f, e;
	CHECK(sorted_fit(x, n, d, k, p, &f) == EMEANS_OK, "%s: %s", what, f.err);
	// Blocks from less than a row to all rows; budgets from nothing (two rows to a block, merges two at a time) to
	// everything (one run, one range).
	const size_t blocks[] = {8, 256, 4096, 1 << 20};
	const double budgets[] = {0, 20000, 1e9};
	for (int b = 0; b < 4; b++) {
		for (int m = 0; m < 3; m++) {
			external_setup s = {blocks[b], budgets[m], 0, {0}};
			CHECK(external(x, n, d, k, p, &s, &e) == EMEANS_OK, "%s: %s", what, e.err);
			int same = memcmp(f.centroids, e.centroids, sizeof(float) * (size_t)(k * d)) == 0 &&
			           memcmp(f.obj, e.obj, sizeof(double) * (size_t)f.out.recipe.n_passes) == 0 &&
			           f.out.n_splits == e.out.n_splits &&
			           memcmp(&f.out.recipe, &e.out.recipe, sizeof(emeans_recipe)) == 0;
			CHECK(same, "%s: block %zu, budget %g: not emeans_fit's result", what, blocks[b], budgets[m]);
		}
	}
}

static void test_external_matches_fit(void) {
	enum { N = 1000, D = 5 };
	static float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 2.5; // passes of 1000, 500 and 1000 rows
	p.batch_size = 64;
	check_external(x, N, D, 12, &p, "k-means++");
	check_external(x, N * D, 1, 12, &p, "one dimension"); // the same numbers; a row is smaller than its seeding state
	p.seeding = EMEANS_SEED_PARALLEL;
	check_external(x, N, D, 12, &p, "k-means||");
	check_external(x, N * D, 1, 40, &p, "k-means||, one dimension");
	check_external(x, 50, D, 50, &p, "k-means||, every row a seed");
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.spherical = 1;
	check_external(x, N, D, 7, &p, "spherical");
	p.spherical = 0;
	p.init = x;
	check_external(x, N, D, 3, &p, "a given start");
	p.init = NULL;
	p.nepochs = 0.5;
	check_external(x, N, D, 4, &p, "half a pass");
	p.nepochs = 1.5; // passes of 500 and 1000 rows: the last one is the longest
	check_external(x, N, D, 4, &p, "one and a half");
	p.nepochs = 2;
	check_external(x, 1, D, 1, &p, "one row");
	// Points: emeans_fit seeds d <= 3 at k >= SEED_BLOCKS_MIN_K (128) on blocks of a kd order, the external fit with
	// the full pass; the blocks keep min_dist by row and draw from it in row order, so the seeds are the same.
	check_external(x, N * D / 2, 2, 128, &p, "points, d = 2, k = 128 (seeding on blocks)");
	check_external(x, N * D / 3, 3, 200, &p, "points, d = 3, k = 200 (seeding on blocks)");
	// Few distinct rows, and zeros of both signs, which compare equal: the merges must keep the source's order. The
	// draws fall back to uniform ones once every row lies on a centroid (k is above the 2 distinct rows), and without
	// revival the centroids that get no rows stay the rows drawn, signs of zero included.
	p.unused_threshold = 0;
	for (int64_t i = 0; i < N * D; i++) {
		x[i] = i % D < 3 ? (float)((i / D) * 7919 % 2) : ((i / D) * 31 % 5 < 2 ? -0.0f : 0.0f);
	}
	check_external(x, N, D, 10, &p, "repeated rows");
	p.seeding = EMEANS_SEED_PARALLEL;
	check_external(x, N, D, 10, &p, "k-means||, repeated rows");
}

static void test_external_threads(void) {
	// A seeding pass of 250,000 x 32 = 8e6 multiply-adds splits into two parts (4e6 each at least).
	enum { N = 250000, D = 32, K = 3 };
	float *x = malloc(sizeof(float) * N * D);
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	p.nepochs = 1;
	static fit_result one, many;
	external_setup s = {1 << 16, 4e6, 0, {0}};
	CHECK(external(x, N, D, K, &p, &s, &one) == EMEANS_OK, "%s", one.err);
	// The pinned bytes stay near what the header says: the batch (B x d floats and 12 bytes a row; B is at most
	// 32768 here), 8 bytes a row, the budget, and the centroids' few kB. All rows are 32 MB.
	double bound = (double)one.out.recipe.batch_size * (4 * D + 12) + 8.0 * N + 2 * 4e6;
	CHECK((double)s.store.peak < bound && one.out.recipe.batch_size <= 32768, "%lld bytes pinned, bound %.0f",
	      (long long)s.store.peak, bound);
	p.threads = 4;
	CHECK(external(x, N, D, K, &p, &s, &many) == EMEANS_OK, "%s", many.err);
	CHECK(memcmp(one.centroids, many.centroids, sizeof(float) * K * D) == 0, "the same on 4 threads");
	int calls = 0;
	p.parallel = reverse_parts;
	p.parallel_ctx = &calls;
	CHECK(external(x, N, D, K, &p, &s, &many) == EMEANS_OK, "%s", many.err);
	CHECK(calls > 0 && one.obj[0] == many.obj[0], "%d calls of the caller's scheduler", calls);
	// A failure in a part of the seeding reaches the caller.
	int64_t all = s.store.calls;
	for (int64_t at = all / 50; at < all; at += all / 7) {
		s.fail_at = at;
		CHECK(external(x, N, D, K, &p, &s, &many) == EMEANS_OOM && strstr(many.err, "no block"), "%s", many.err);
	}
	// k-means|| cuts the rows every 256, and a block of 50,000 bytes holds 390 rows of 128: threads share blocks. A round
	// is 250,000 x about 3 candidates x 32 = 24e6, enough for 4 parts.
	external_setup shared = {50000, 4e6, 0, {0}};
	p.seeding = EMEANS_SEED_PARALLEL;
	CHECK(external(x, N, D, K, &p, &shared, &many) == EMEANS_OK, "%s", many.err);
	p.threads = 1;
	CHECK(external(x, N, D, K, &p, &shared, &one) == EMEANS_OK, "%s", one.err);
	CHECK(memcmp(one.centroids, many.centroids, sizeof(float) * K * D) == 0, "k-means|| the same on 4 threads");
	free(x);
}

static void check_external_failures(emeans_seed_method seeding) {
	enum { N = 60, D = 3, K = 4 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.seeding = seeding;
	p.nepochs = 1;
	p.batch_size = 16;
	static fit_result r;
	external_setup s = {64, 500, 0, {0}};
	CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_OK, "%s", r.err);
	// Every alloc and pin of the store in turn, then every allocation of the core.
	int64_t calls = s.store.calls;
	for (s.fail_at = 1; s.fail_at <= calls; s.fail_at++) {
		CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_OOM && strcmp(r.err, "no block for you") == 0,
		      "call %lld: %s", (long long)s.fail_at, r.err);
	}
	s.fail_at = 0;
	long at = 1;
	for (int rc = EMEANS_OOM; rc == EMEANS_OOM && at < 1000; at++) {
		emeans_fail_countdown = at;
		rc = external(x, N, D, K, &p, &s, &r);
		emeans_fail_countdown = 0;
		CHECK(rc == EMEANS_OK || (rc == EMEANS_OOM && strstr(r.err, "out of memory")), "allocation %ld: %s", at,
		      r.err);
	}
	CHECK(at > 10 && at < 1000, "%ld allocations", at);
	// Interrupted at every ask in turn.
	stop_counter never = {0, 1 << 30};
	p.interrupted = stop_after;
	p.interrupt_ctx = &never;
	CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_OK, "%s", r.err);
	for (int stop_at = 1; stop_at <= never.calls; stop_at++) {
		stop_counter c = {0, stop_at};
		p.interrupt_ctx = &c;
		CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_INTERRUPTED && strcmp(r.err, "interrupted") == 0,
		      "stop at %d: %s", stop_at, r.err);
	}
}

static void test_external_failures(void) {
	check_external_failures(EMEANS_SEED_PLUS_PLUS);
	check_external_failures(EMEANS_SEED_PARALLEL);
}

static void test_external_errors(void) {
	enum { N = 60, D = 3, K = 4 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	static fit_result r;
	external_setup s = {64, 500, 0, {0}};
	CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_INVALID && strstr(r.err, "a seeding method or init"), "%s", r.err);
	p.seeding = EMEANS_SEED_PLUS_PLUS;
	CHECK(external(x, N, D, N + 1, &p, &s, &r) == EMEANS_INVALID && strstr(r.err, "exceed"), "%s", r.err);
	// 6 passes (5 and the seeding) x 60 rows x 4 x 3 = 4320.
	p.max_work = 4319;
	CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_BUDGET_EXCEEDED, "%s", r.err);
	p.max_work = 4320;
	CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_OK, "%s", r.err);
	x[100] = NAN;
	CHECK(external(x, N, D, K, &p, &s, &r) == EMEANS_INVALID && strstr(r.err, "NaN"), "%s", r.err);
	moving_store m = {0};
	emeans_store st = {moving_alloc, moving_pin, moving_unpin, moving_read, moving_release, 64, &m};
	array_source a = {x, 30, D, 7, 0, 0};
	emeans_row_source source = {array_next, &a};
	CHECK(emeans_fit_external(&source, N, D, K, &p, &st, 500, &r.out, r.err) == EMEANS_INVALID &&
	          strstr(r.err, "fewer rows"),
	      "%s", r.err);
	a = (array_source) {x, N, D, 7, 0, 14};
	CHECK(emeans_fit_external(&source, N, D, K, &p, &st, 500, &r.out, r.err) == EMEANS_OOM && strstr(r.err, "gone"),
	      "%s", r.err);
	CHECK(m.live == 0, "%lld blocks left", (long long)m.live);
}

//===--------------------------------------------------------------------===//
// Step backends
//===--------------------------------------------------------------------===//

// A backend that queues every step and runs the queue, through the built-in backend, only at sync: what a GPU
// backend does. Like a GPU it keeps its own centroids and masses and writes them over the core's at each sync. If the core read the centroids, masses, labels, closing sums or objective before a sync, its
// result would differ from emeans_fit's. When x is not stable (a stream's buffer) a step runs at once, as the
// contract says it must read its rows before returning.
typedef struct {
	const int64_t *rows; // a copy: the core reuses its permutation
	int64_t count;
	double alpha;
	int closing;
	double *obj;
} queued_step;

typedef struct {
	void *inner;
	emeans_backend_state state;
	float shadow_c[64 * 32]; // the "device's" centroids and masses: a sync writes them over the core's, as a GPU
	double shadow_mass[64];  // backend's does, so a core change not announced by changed() is lost
	int x_stable;
	queued_step queue[4096];
	int64_t queued;
	int64_t syncs, ends, early_changes; // early: changed() with steps still queued
	int64_t fail_at_step;               // > 0: the n-th step fails (test_backend_failure)
	int64_t steps;
	int fail_begin;
} deferred;

// The "device's" state after its steps: the core's centroids and masses as the built-in backend left them.
static void snapshot(deferred *q) {
	const emeans_backend_state *st = &q->state;
	memcpy(q->shadow_c, st->centroids, sizeof(float) * (size_t)(st->k * st->d));
	memcpy(q->shadow_mass, st->mass, sizeof(double) * (size_t)st->k);
}

static const emeans_backend *cpu(void) {
	return emeans_cpu_backend();
}

static int deferred_begin(void *ctx, const emeans_backend_state *state, void **handle, char *err) {
	deferred *q = ctx;
	if (q->fail_begin) {
		snprintf(err, EMEANS_ERR_LEN, "no device");
		return EMEANS_INVALID;
	}
	q->x_stable = state->x_stable;
	q->state = *state;
	memcpy(q->shadow_c, state->centroids, sizeof(float) * (size_t)(state->k * state->d));
	memcpy(q->shadow_mass, state->mass, sizeof(double) * (size_t)state->k);
	*handle = q;
	return cpu()->begin(NULL, state, &q->inner, err);
}

static int deferred_step(void *handle, const int64_t *rows, int64_t count, double alpha, int closing, double *obj,
                         char *err) {
	deferred *q = handle;
	if (++q->steps == q->fail_at_step) {
		snprintf(err, EMEANS_ERR_LEN, "device lost");
		return EMEANS_OOM;
	}
	if (!q->x_stable) {
		int rc = cpu()->step(q->inner, rows, count, alpha, closing, obj, err);
		snapshot(q);
		return rc;
	}
	int64_t *copy = malloc((size_t)count * sizeof(int64_t));
	memcpy(copy, rows, (size_t)count * sizeof(int64_t));
	q->queue[q->queued++] = (queued_step) {copy, count, alpha, closing, obj};
	return EMEANS_OK;
}

static int deferred_sync(void *handle, char *err) {
	deferred *q = handle;
	const emeans_backend_state *st = &q->state;
	size_t kd = (size_t)(st->k * st->d);
	memcpy(st->centroids, q->shadow_c, sizeof(float) * kd);
	memcpy(st->mass, q->shadow_mass, sizeof(double) * (size_t)st->k);
	int rc = EMEANS_OK;
	for (int64_t i = 0; i < q->queued; i++) {
		queued_step *st = &q->queue[i];
		rc = rc ? rc : cpu()->step(q->inner, st->rows, st->count, st->alpha, st->closing, st->obj, err);
		free((void *)st->rows);
	}
	q->queued = 0;
	q->syncs++;
	snapshot(q);
	return rc ? rc : cpu()->sync(q->inner, err);
}

static void deferred_changed(void *handle, int64_t j) {
	deferred *q = handle;
	q->early_changes += q->queued > 0;
	const emeans_backend_state *st = &q->state;
	memcpy(q->shadow_c + j * st->d, st->centroids + j * st->d, sizeof(float) * (size_t)st->d);
	q->shadow_mass[j] = st->mass[j];
	cpu()->changed(q->inner, j);
}

static void deferred_end(void *handle) {
	deferred *q = handle;
	for (int64_t i = 0; i < q->queued; i++) {
		free((void *)q->queue[i].rows);
	}
	q->queued = 0;
	q->ends++;
	cpu()->end(q->inner);
}

static emeans_backend deferred_backend(deferred *q) {
	memset(q, 0, sizeof(*q));
	return (emeans_backend) {deferred_begin, deferred_step, deferred_sync, deferred_changed, deferred_end, q};
}

// Frames as a checksum of their centroids, to compare two runs' frames.
typedef struct {
	int count;
	double sums[64];
} frame_sums;

static void sum_frame(void *ctx, const emeans_frame *f) {
	frame_sums *log = ctx;
	double s = 0;
	for (int i = 0; i < 12; i++) {
		s += f->centroids[i] * (double)(i + 1);
	}
	log->sums[log->count++] = s;
}

// The same fit with the built-in backend and with the deferred one: the same bits.
static void check_deferred_matches(const float *x, int64_t n, int64_t d, int64_t k, emeans_params *p,
                                   const char *what) {
	static fit_result a, b;
	frame_sums fa = {0}, fb = {0};
	deferred q;
	emeans_backend be = deferred_backend(&q);
	p->on_frame = sum_frame;
	p->frame_ctx = &fa;
	p->backend = NULL;
	CHECK(fit(x, n, d, k, p, &a) == EMEANS_OK, "%s: %s", what, a.err);
	p->frame_ctx = &fb;
	p->backend = &be;
	CHECK(fit(x, n, d, k, p, &b) == EMEANS_OK, "%s: %s", what, b.err);
	int64_t passes = a.out.recipe.n_passes;
	CHECK(memcmp(a.centroids, b.centroids, sizeof(float) * (size_t)(k * d)) == 0, "%s: centroids", what);
	CHECK(memcmp(a.labels, b.labels, sizeof(int32_t) * (size_t)n) == 0, "%s: labels", what);
	CHECK(memcmp(a.obj, b.obj, sizeof(double) * (size_t)passes) == 0, "%s: objectives", what);
	CHECK(a.out.n_splits == b.out.n_splits, "%s: splits %lld, %lld", what, (long long)a.out.n_splits,
	      (long long)b.out.n_splits);
	CHECK(fa.count == fb.count && memcmp(fa.sums, fb.sums, sizeof(double) * (size_t)fa.count) == 0, "%s: frames",
	      what);
	CHECK(q.ends == 1 && q.queued == 0 && q.early_changes == 0, "%s: %lld ends, %lld early changes", what,
	      (long long)q.ends, (long long)q.early_changes);
	CHECK(q.syncs < a.out.recipe.total_steps, "%s: %lld syncs for %lld steps: steps were queued", what,
	      (long long)q.syncs, (long long)a.out.recipe.total_steps);
	p->on_frame = NULL;
	p->backend = NULL;
}

static void test_backend_deferred_matches_fit(void) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 2.5;
	p.batch_size = 16;
	p.frame_every = 7;
	check_deferred_matches(x, N, D, K, &p, "blobs");
	p.spherical = 1;
	check_deferred_matches(x, N, D, K, &p, "spherical");
	p.spherical = 0;
	p.threads = 4;
	check_deferred_matches(x, N, D, K, &p, "4 threads");
	// Revival every 5 steps: the core must sync before it reads the masses, and say which centroids it moved.
	float dead[60], init[12];
	make_dead_start(dead, init);
	emeans_default_params(&p);
	p.init = init;
	p.nepochs = 3;
	check_deferred_matches(dead, 20, 3, 4, &p, "revival");
	CHECK(p.unused_threshold < 0, "revival on by default above d = 2");
}

// A stream hands each step its batch buffer, so the deferred backend runs steps at once; still the same bits.
static void test_backend_stream(void) {
	enum { N = 300, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.nepochs = 2.5;
	p.batch_size = 16;
	p.init = x + 10 * D;
	static fit_result f;
	static stream_result s;
	deferred q;
	emeans_backend be = deferred_backend(&q);
	CHECK(fit(x, N, D, K, &p, &f) == EMEANS_OK, "%s", f.err);
	p.backend = &be;
	CHECK(stream_fit(x, N, D, K, &p, 7, &s) == EMEANS_OK, "%s", s.err);
	CHECK(memcmp(f.centroids, s.centroids, sizeof(float) * K * D) == 0, "centroids");
	CHECK(f.obj[0] == s.obj[0] && f.obj[1] == s.obj[1] && f.obj[2] == s.obj[2], "objectives");
	CHECK(q.ends == 1 && !q.x_stable, "%lld ends", (long long)q.ends);
}

// A failing backend: the fit or stream returns its code and message, and end is called once (not at all when
// begin failed).
static void test_backend_failure(void) {
	enum { N = 30, D = 4, K = 3 };
	float x[N * D];
	make_blobs(x, N, D);
	emeans_params p;
	emeans_default_params(&p);
	p.batch_size = 4;
	fit_result r;
	deferred q;
	emeans_backend be = deferred_backend(&q);
	p.backend = &be;
	q.fail_at_step = 3;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_OOM && strstr(r.err, "device lost"), "step: %s", r.err);
	CHECK(q.steps == 3 && q.ends == 1 && q.queued == 0, "stops at the failure: %lld steps", (long long)q.steps);
	be = deferred_backend(&q);
	q.fail_begin = 1;
	CHECK(fit(x, N, D, K, &p, &r) == EMEANS_INVALID && strstr(r.err, "no device"), "begin: %s", r.err);
	CHECK(q.ends == 0, "no end without a begin");
	static stream_result s;
	p.init = x;
	CHECK(stream_fit(x, N, D, K, &p, 7, &s) == EMEANS_INVALID && strstr(s.err, "no device"), "stream begin: %s",
	      s.err);
	be = deferred_backend(&q);
	q.fail_at_step = 2;
	CHECK(stream_fit(x, N, D, K, &p, 7, &s) == EMEANS_OOM && strstr(s.err, "device lost"), "stream: %s", s.err);
	CHECK(q.ends == 1, "stream: %lld ends", (long long)q.ends);
}

int main(void) {
	test_array_bytes();
	test_round_pow2();
	test_recipe_extremes();
	test_passes();
	test_schedule();
	test_law_names();
	test_recipe_laws();
	test_recipe_small();
	test_recipe_caps_and_clamps();
	test_recipe_errors();
	test_rng();
	test_assign();
	test_fit_one_lloyd_step();
	test_fit_two_lloyd_steps();
	test_fit_fractional_pass();
	test_fit_blobs();
	test_fit_revival();
	test_fit_errors();
	test_fit_out_of_memory();
	test_fit_allocator();
	test_fit_interrupted();
	test_kernel_matches_exact();
	test_parallel_for();
	test_fit_threads_same_result();
	test_fit_lloyd_mode_and_frames();
	test_wkb_points();
	test_sphere();
	test_sort_rows();
	test_kmeans_plus_plus();
	test_sq_dist_gather();
	test_kmeans_plus_plus_threads();
	test_seed_parallel();
	test_choose_seeding();
	test_seed_parallel_threads();
	test_seed_parallel_failures();
	test_kd_order();
	test_kd_order_v();
	test_kdtree_nearest();
	test_draw_chunk();
	test_seed_blocks();
	test_kmeans_plus_plus_blocks();
	test_kmeans_plus_plus_wide();
	test_seed_blocks_interrupted();
	test_normalize();
	test_fit_spherical();
	test_stream_matches_fit();
	test_stream_errors();
	test_stream_out_of_memory();
	test_stream_interrupted();
	test_external_matches_fit();
	test_external_threads();
	test_external_failures();
	test_external_errors();
	test_backend_deferred_matches_fit();
	test_backend_stream();
	test_backend_failure();
	if (failures) {
		fprintf(stderr, "%d checks failed\n", failures);
		return 1;
	}
	printf("test_core: all checks passed\n");
	return 0;
}
