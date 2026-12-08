// Phase 7, stage 1 (docs/PLAN.md, "GPU"): one whole e-means step in Metal, checked against the same step on the CPU
// and timed at the shapes of bench/gpu/profile.c.
//
// The step, encoded in one command buffer over buffers in shared (unified) memory, so nothing is copied:
//   gather   Xb = X[perm[s*B .. s*B+B)]            (a kernel)
//   norms    cn_j = |c_j|^2                         (a kernel)
//   scores   S = Xb C^T                             (MPS matrix multiplication)
//   argmin   label_i = argmin_j cn_j - 2 S_ij, and the row's exact squared distance to it, in float (a kernel)
//   rank     a stable counting sort of the rows by label, in three kernels with no atomics:
//            rank (each row's place among the earlier rows of its 256-row chunk with its label, and the count of
//            every label in every chunk), scan (exclusive prefix sum of the counts, label-major), scatter
//   segsum   per cluster, its rows summed in row order, then the EMA: n_j = segment length,
//            c_j += (a n_j / N_j)(Sum_j / n_j - c_j), with N_j <- (1-a) N_j + a n_j   (a kernel; mass in its own)
// Everything is deterministic: the same inputs give the same bits on every run.
// The shader source is compiled at run time from the string below (no offline Metal compiler, no .metallib).
//
// Build and run: make -C bench/gpu metal   (clang++ -fobjc-arc, Metal, MetalPerformanceShaders, Foundation)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

static const uint32_t kChunk = 256; // rows per rank threadgroup
static const uint32_t kScan = 1024; // threads in the scan's single threadgroup

static const char *kShaders = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant uint CHUNK = 256;
constant uint SCAN = 1024;

kernel void gather(device const float *x [[buffer(0)]], device const uint *perm [[buffer(1)]],
                   device float *xb [[buffer(2)]], constant uint &d [[buffer(3)]], constant uint &offset [[buffer(4)]],
                   uint2 g [[thread_position_in_grid]]) {
	xb[g.y * d + g.x] = x[(ulong)perm[offset + g.y] * d + g.x];
}

kernel void norms(device const float *c [[buffer(0)]], device float *cn [[buffer(1)]], constant uint &d [[buffer(2)]],
                  uint j [[thread_position_in_grid]]) {
	float s = 0;
	for (uint t = 0; t < d; t++) { float v = c[j * d + t]; s += v * v; }
	cn[j] = s;
}

// One simdgroup per row: lane l scans the clusters l, l + 32, ...; the lower index wins a tie (strict <, then the
// smaller index in the reduction), as the CPU kernel does. Then the row's exact squared distance, lanes over columns.
kernel void argmin(device const float *s [[buffer(0)]], device const float *cn [[buffer(1)]],
                   device const float *xb [[buffer(2)]], device const float *c [[buffer(3)]],
                   device int *label [[buffer(4)]], device float *dist [[buffer(5)]],
                   constant uint &k [[buffer(6)]], constant uint &d [[buffer(7)]], constant uint &b [[buffer(8)]],
                   uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
	uint i = gid / 32;
	if (i >= b) return;
	float best = INFINITY;
	uint bj = 0xffffffffu;
	for (uint j = lane; j < k; j += 32) {
		float v = cn[j] - 2.0f * s[i * k + j];
		if (v < best) { best = v; bj = j; }
	}
	float m = simd_min(best);
	uint j = simd_min(best == m ? bj : 0xffffffffu);
	float e = 0;
	for (uint t = lane; t < d; t += 32) { float u = xb[i * d + t] - c[j * d + t]; e += u * u; }
	e = simd_sum(e);
	if (lane == 0) { label[i] = int(j); dist[i] = e; }
}

// One threadgroup per chunk of CHUNK rows. rank[i] = how many earlier rows of the chunk share row i's label;
// cnt[j * nchunks + chunk] = how many rows of the chunk have label j. The threadgroup owns its chunk's column of
// cnt, so it clears it itself.
kernel void rank(device const int *label [[buffer(0)]], device uint *rnk [[buffer(1)]], device uint *cnt [[buffer(2)]],
                 constant uint &b [[buffer(3)]], constant uint &k [[buffer(4)]], constant uint &nchunks [[buffer(5)]],
                 uint chunk [[threadgroup_position_in_grid]], uint li [[thread_position_in_threadgroup]]) {
	threadgroup int lab[CHUNK];
	uint i = chunk * CHUNK + li;
	lab[li] = i < b ? label[i] : -1;
	for (uint j = li; j < k; j += CHUNK) cnt[j * nchunks + chunk] = 0;
	threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
	if (i >= b) return;
	int me = lab[li];
	uint before = 0, after = 0;
	for (uint l = 0; l < li; l++) before += lab[l] == me;
	for (uint l = li + 1; l < CHUNK; l++) after += lab[l] == me;
	rnk[i] = before;
	if (after == 0) cnt[uint(me) * nchunks + chunk] = before + 1;
}

// Exclusive prefix sum of m counts in one threadgroup of SCAN threads; off[m] = the total.
kernel void scan(device const uint *cnt [[buffer(0)]], device uint *off [[buffer(1)]], constant uint &m [[buffer(2)]],
                 uint li [[thread_position_in_threadgroup]]) {
	threadgroup uint part[SCAN];
	uint per = (m + SCAN - 1) / SCAN, lo = min(li * per, m), hi = min(lo + per, m);
	uint s = 0;
	for (uint q = lo; q < hi; q++) s += cnt[q];
	part[li] = s;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint w = 1; w < SCAN; w <<= 1) {
		uint v = li >= w ? part[li - w] : 0;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		part[li] += v;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	uint run = part[li] - s;
	for (uint q = lo; q < hi; q++) { off[q] = run; run += cnt[q]; }
	if (li == SCAN - 1) off[m] = part[li];
}

kernel void scatter(device const int *label [[buffer(0)]], device const uint *rnk [[buffer(1)]],
                    device const uint *off [[buffer(2)]], device uint *idx [[buffer(3)]],
                    constant uint &nchunks [[buffer(4)]], uint i [[thread_position_in_grid]]) {
	idx[off[uint(label[i]) * nchunks + i / CHUNK] + rnk[i]] = i;
}

// Thread (t, j): column t of cluster j, its rows summed in row order. Reads the mass; the next kernel writes it.
kernel void segsum(device float *c [[buffer(0)]], device const float *mass [[buffer(1)]],
                   device const float *xb [[buffer(2)]], device const uint *idx [[buffer(3)]],
                   device const uint *off [[buffer(4)]], constant uint &d [[buffer(5)]],
                   constant uint &nchunks [[buffer(6)]], constant float &alpha [[buffer(7)]],
                   uint2 g [[thread_position_in_grid]]) {
	uint t = g.x, j = g.y;
	uint lo = off[j * nchunks], hi = off[(j + 1) * nchunks];
	if (hi == lo) return;
	float s = 0;
	for (uint r = lo; r < hi; r++) s += xb[idx[r] * d + t];
	float n = float(hi - lo);
	float m = (1.0f - alpha) * mass[j] + alpha * n;
	float w = alpha * n / m;
	c[j * d + t] = (1.0f - w) * c[j * d + t] + w * (s / n);
}

kernel void mass(device float *mass [[buffer(0)]], device const uint *off [[buffer(1)]],
                 constant uint &nchunks [[buffer(2)]], constant float &alpha [[buffer(3)]], uint j [[thread_position_in_grid]]) {
	float n = float(off[(j + 1) * nchunks] - off[j * nchunks]);
	mass[j] = (1.0f - alpha) * mass[j] + alpha * n;
}
)METAL";

enum Stage { GATHER, NORMS, SCORES, ARGMIN, RANK, SCAN, SCATTER, SEGSUM, MASS, NSTAGES };
static const char *kStageNames[NSTAGES] = {"gather", "norms", "scores (MPS)", "argmin+dist", "rank",
                                           "scan",   "scatter", "segsum",     "mass"};

struct Gpu {
	id<MTLDevice> dev;
	id<MTLCommandQueue> queue;
	id<MTLComputePipelineState> pipe[NSTAGES];
	id<MTLBuffer> x, perm, xb, c, cn, s, label, dist, rnk, cnt, off, idx, mass;
	MPSMatrixMultiplication *scores;
	MPSMatrix *mXb, *mC, *mS;
	uint32_t n, d, k, b, nchunks, m;
};

static id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
	NSError *err = nil;
	id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
	if (!p) {
		fprintf(stderr, "pipeline %s: %s\n", name, err.localizedDescription.UTF8String);
		exit(1);
	}
	return p;
}

static id<MTLBuffer> buffer(id<MTLDevice> dev, size_t bytes) {
	return [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
}

static MPSMatrix *matrix(id<MTLBuffer> buf, uint32_t rows, uint32_t cols) {
	MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
	                                                                 rowBytes:cols * sizeof(float)
	                                                                 dataType:MPSDataTypeFloat32];
	return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

static Gpu make_gpu(const float *x, uint32_t n, uint32_t d, uint32_t k, uint32_t b, const uint32_t *perm, size_t nperm,
                    const float *c0) {
	Gpu g{};
	g.n = n, g.d = d, g.k = k, g.b = b;
	g.nchunks = (b + kChunk - 1) / kChunk;
	g.m = k * g.nchunks;
	g.dev = MTLCreateSystemDefaultDevice();
	g.queue = [g.dev newCommandQueue];
	NSError *err = nil;
	id<MTLLibrary> lib = [g.dev newLibraryWithSource:[NSString stringWithUTF8String:kShaders] options:nil error:&err];
	if (!lib) {
		fprintf(stderr, "shaders: %s\n", err.localizedDescription.UTF8String);
		exit(1);
	}
	const char *fn[NSTAGES] = {"gather", "norms", nullptr, "argmin", "rank", "scan", "scatter", "segsum", "mass"};
	for (int st = 0; st < NSTAGES; st++) {
		if (fn[st]) {
			g.pipe[st] = pipeline(g.dev, lib, fn[st]);
		}
	}
	g.x = buffer(g.dev, (size_t)n * d * 4);
	memcpy(g.x.contents, x, (size_t)n * d * 4);
	g.perm = buffer(g.dev, nperm * 4);
	memcpy(g.perm.contents, perm, nperm * 4);
	g.xb = buffer(g.dev, (size_t)b * d * 4);
	g.c = buffer(g.dev, (size_t)k * d * 4);
	memcpy(g.c.contents, c0, (size_t)k * d * 4);
	g.cn = buffer(g.dev, (size_t)k * 4);
	g.s = buffer(g.dev, (size_t)b * k * 4);
	g.label = buffer(g.dev, (size_t)b * 4);
	g.dist = buffer(g.dev, (size_t)b * 4);
	g.rnk = buffer(g.dev, (size_t)b * 4);
	g.cnt = buffer(g.dev, (size_t)g.m * 4);
	g.off = buffer(g.dev, ((size_t)g.m + 1) * 4);
	g.idx = buffer(g.dev, (size_t)b * 4);
	g.mass = buffer(g.dev, (size_t)k * 4);
	std::fill((float *)g.mass.contents, (float *)g.mass.contents + k, std::ldexp(1.0f, -16));
	g.mXb = matrix(g.xb, b, d);
	g.mC = matrix(g.c, k, d);
	g.mS = matrix(g.s, b, k);
	g.scores = [[MPSMatrixMultiplication alloc] initWithDevice:g.dev transposeLeft:NO transposeRight:YES resultRows:b
	                                             resultColumns:k interiorColumns:d alpha:1.0 beta:0.0];
	return g;
}

static void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, MTLSize grid) {
	[enc setComputePipelineState:p];
	NSUInteger w = std::min<NSUInteger>(p.maxTotalThreadsPerThreadgroup, grid.width * grid.height);
	MTLSize group = grid.height > 1 ? MTLSizeMake(std::min<NSUInteger>(grid.width, 32), std::max<NSUInteger>(1, w / 32), 1)
	                                : MTLSizeMake(w, 1, 1);
	[enc dispatchThreads:grid threadsPerThreadgroup:group];
}

static void buffers(id<MTLComputeCommandEncoder> enc, std::initializer_list<id<MTLBuffer>> bufs) {
	NSUInteger at = 0;
	for (id<MTLBuffer> b : bufs) {
		[enc setBuffer:b offset:0 atIndex:at++];
	}
}

static void bytes(id<MTLComputeCommandEncoder> enc, NSUInteger at, const void *v) {
	[enc setBytes:v length:4 atIndex:at];
}

// Encodes one compute stage (everything but the MPS product) into enc.
static void encode(Gpu &g, id<MTLComputeCommandEncoder> enc, int st, const uint32_t *offset, const float *alpha) {
	switch (st) {
	case GATHER:
		buffers(enc, {g.x, g.perm, g.xb}), bytes(enc, 3, &g.d), bytes(enc, 4, offset);
		dispatch(enc, g.pipe[st], MTLSizeMake(g.d, g.b, 1));
		break;
	case NORMS:
		buffers(enc, {g.c, g.cn}), bytes(enc, 2, &g.d);
		dispatch(enc, g.pipe[st], MTLSizeMake(g.k, 1, 1));
		break;
	case ARGMIN:
		buffers(enc, {g.s, g.cn, g.xb, g.c, g.label, g.dist}), bytes(enc, 6, &g.k), bytes(enc, 7, &g.d),
		    bytes(enc, 8, &g.b);
		dispatch(enc, g.pipe[st], MTLSizeMake((NSUInteger)g.b * 32, 1, 1));
		break;
	case RANK:
		buffers(enc, {g.label, g.rnk, g.cnt}), bytes(enc, 3, &g.b), bytes(enc, 4, &g.k), bytes(enc, 5, &g.nchunks);
		[enc setComputePipelineState:g.pipe[st]];
		[enc dispatchThreadgroups:MTLSizeMake(g.nchunks, 1, 1) threadsPerThreadgroup:MTLSizeMake(kChunk, 1, 1)];
		break;
	case SCAN:
		buffers(enc, {g.cnt, g.off}), bytes(enc, 2, &g.m);
		[enc setComputePipelineState:g.pipe[st]];
		[enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kScan, 1, 1)];
		break;
	case SCATTER:
		buffers(enc, {g.label, g.rnk, g.off, g.idx}), bytes(enc, 4, &g.nchunks);
		dispatch(enc, g.pipe[st], MTLSizeMake(g.b, 1, 1));
		break;
	case SEGSUM:
		buffers(enc, {g.c, g.mass, g.xb, g.idx, g.off}), bytes(enc, 5, &g.d), bytes(enc, 6, &g.nchunks),
		    bytes(enc, 7, alpha);
		dispatch(enc, g.pipe[st], MTLSizeMake(g.d, g.k, 1));
		break;
	case MASS:
		buffers(enc, {g.mass, g.off}), bytes(enc, 2, &g.nchunks), bytes(enc, 3, alpha);
		dispatch(enc, g.pipe[st], MTLSizeMake(g.k, 1, 1));
		break;
	}
}

// Encodes stages [from, to) into cb: compute stages share an encoder, the MPS product sits between two.
static void encode_range(Gpu &g, id<MTLCommandBuffer> cb, int from, int to, uint32_t offset, float alpha) {
	id<MTLComputeCommandEncoder> enc = nil;
	for (int st = from; st < to; st++) {
		if (st == SCORES) {
			[enc endEncoding];
			enc = nil;
			[g.scores encodeToCommandBuffer:cb leftMatrix:g.mXb rightMatrix:g.mC resultMatrix:g.mS];
			continue;
		}
		if (!enc) {
			enc = [cb computeCommandEncoder];
		}
		encode(g, enc, st, &offset, &alpha);
	}
	[enc endEncoding];
}

// One step on the GPU; returns the batch objective (the rows' squared distances, summed on the CPU).
static double gpu_step(Gpu &g, uint32_t offset, float alpha) {
	id<MTLCommandBuffer> cb = [g.queue commandBuffer];
	encode_range(g, cb, 0, NSTAGES, offset, alpha);
	[cb commit];
	[cb waitUntilCompleted];
	const float *dist = (const float *)g.dist.contents;
	double obj = 0;
	for (uint32_t i = 0; i < g.b; i++) {
		obj += dist[i];
	}
	return obj;
}

// The same step on the CPU, in double from the float data: the reference.
static double cpu_step(const std::vector<float> &x, uint32_t d, uint32_t k, const uint32_t *rows, uint32_t b,
                       std::vector<float> &c, std::vector<double> &mass, std::vector<int> &label, float alpha) {
	std::vector<double> sum((size_t)k * d, 0.0);
	std::vector<uint32_t> n(k, 0);
	double obj = 0;
	for (uint32_t i = 0; i < b; i++) {
		const float *r = &x[(size_t)rows[i] * d];
		double best = INFINITY;
		int bj = 0;
		for (uint32_t j = 0; j < k; j++) {
			double e = 0;
			for (uint32_t t = 0; t < d; t++) {
				double u = (double)r[t] - c[(size_t)j * d + t];
				e += u * u;
			}
			if (e < best) {
				best = e;
				bj = (int)j;
			}
		}
		label[i] = bj;
		obj += best;
		n[bj]++;
		for (uint32_t t = 0; t < d; t++) {
			sum[(size_t)bj * d + t] += r[t];
		}
	}
	for (uint32_t j = 0; j < k; j++) {
		mass[j] = (1.0 - alpha) * mass[j] + alpha * n[j];
		if (n[j] == 0) {
			continue;
		}
		double w = alpha * n[j] / mass[j];
		for (uint32_t t = 0; t < d; t++) {
			size_t q = (size_t)j * d + t;
			c[q] = (float)((1.0 - w) * c[q] + w * (sum[q] / n[j]));
		}
	}
	return obj;
}

// Profile: each stage in its own command buffer, GPU time (GPUEndTime - GPUStartTime) per stage, median of 10.
static void profile_stages(Gpu &g) {
	std::vector<std::vector<double>> t(NSTAGES);
	for (int rep = 0; rep < 12; rep++) {
		for (int st = 0; st < NSTAGES; st++) {
			id<MTLCommandBuffer> cb = [g.queue commandBuffer];
			encode_range(g, cb, st, st + 1, 0, 0.3f);
			[cb commit];
			[cb waitUntilCompleted];
			if (rep >= 2) {
				t[st].push_back(1e3 * (cb.GPUEndTime - cb.GPUStartTime));
			}
		}
	}
	printf("   GPU time per stage:");
	for (int st = 0; st < NSTAGES; st++) {
		std::sort(t[st].begin(), t[st].end());
		printf("  %s %.3f", kStageNames[st], t[st][t[st].size() / 2]);
	}
	printf(" ms\n");
}

// Determinism: the same step from the same state, twice, gives the same centroids bit for bit.
static bool deterministic(Gpu &g) {
	size_t kd = (size_t)g.k * g.d;
	std::vector<float> c0((float *)g.c.contents, (float *)g.c.contents + kd), m0((float *)g.mass.contents,
	                                                                            (float *)g.mass.contents + g.k);
	std::vector<float> first;
	for (int rep = 0; rep < 2; rep++) {
		memcpy(g.c.contents, c0.data(), kd * 4);
		memcpy(g.mass.contents, m0.data(), g.k * 4);
		gpu_step(g, 0, 0.3f);
		std::vector<float> now((float *)g.c.contents, (float *)g.c.contents + kd);
		if (rep == 0) {
			first = now;
		} else if (memcmp(first.data(), now.data(), kd * 4) != 0) {
			return false;
		}
	}
	return true;
}

static std::vector<float> blobs(uint32_t n, uint32_t d, uint32_t centres, std::mt19937 &rng) {
	std::normal_distribution<float> noise(0.0f, 1.0f);
	std::vector<float> mu((size_t)centres * d), x((size_t)n * d);
	for (auto &v : mu) {
		v = 3.0f * noise(rng);
	}
	for (uint32_t i = 0; i < n; i++) {
		for (uint32_t t = 0; t < d; t++) {
			x[(size_t)i * d + t] = mu[(size_t)(i % centres) * d + t] + noise(rng);
		}
	}
	return x;
}

static void shape(uint32_t n, uint32_t b, uint32_t d, uint32_t k) {
	std::mt19937 rng(7);
	std::vector<float> x = blobs(n, d, 2 * k, rng);
	std::vector<uint32_t> perm(n);
	std::iota(perm.begin(), perm.end(), 0u);
	std::shuffle(perm.begin(), perm.end(), rng);
	std::vector<float> c0((size_t)k * d);
	for (uint32_t j = 0; j < k; j++) {
		std::memcpy(&c0[(size_t)j * d], &x[(size_t)perm[j] * d], d * 4);
	}
	uint32_t steps = n / b; // batches in a pass
	Gpu g = make_gpu(x.data(), n, d, k, b, perm.data(), perm.size(), c0.data());

	// Check: three steps on both, from the same start; labels and centroids after each.
	std::vector<float> c = c0;
	std::vector<double> mass(k, std::ldexp(1.0, -16));
	std::vector<int> label(b);
	double worst = 0, obj_rel = 0, max_gap = 0;
	int first_step = -1;
	uint32_t agree = 0, total = 0;
	for (uint32_t s = 0; s < 3 && s < steps; s++) {
		float alpha = 0.5f;
		// the GPU's own centroids before the step: a disagreement is judged against what the GPU assigned to
		std::vector<float> before((const float *)g.c.contents, (const float *)g.c.contents + c.size());
		double og = gpu_step(g, s * b, alpha);
		double oc = cpu_step(x, d, k, &perm[(size_t)s * b], b, c, mass, label, alpha);
		const int *gl = (const int *)g.label.contents;
		for (uint32_t i = 0; i < b; i++) {
			agree += gl[i] == label[i];
			if (gl[i] != label[i] && first_step < 0) {
				first_step = (int)s;
			}
			if (gl[i] != label[i]) {
				// exact squared distances to both labels, from the centroids the step started from
				const float *r = &x[(size_t)perm[(size_t)s * b + i] * d];
				double e[2] = {0, 0};
				int js[2] = {gl[i], label[i]};
				for (int q = 0; q < 2; q++) {
					for (uint32_t t = 0; t < d; t++) {
						double u = (double)r[t] - before[(size_t)js[q] * d + t];
						e[q] += u * u;
					}
				}
				// the GPU's label must be nearest within float32 rounding of the scores: |e_gpu - e_best| / e_best
				double best = INFINITY;
				for (uint32_t j = 0; j < k; j++) {
					double ej = 0;
					for (uint32_t t = 0; t < d; t++) {
						double u = (double)r[t] - before[(size_t)j * d + t];
						ej += u * u;
					}
					best = std::min(best, ej);
				}
				max_gap = std::max(max_gap, (e[0] - best) / best);
			}
		}
		total += b;
		const float *gc = (const float *)g.c.contents;
		for (size_t q = 0; q < c.size(); q++) {
			worst = std::max(worst, (double)std::fabs(gc[q] - c[q]) / (1.0 + std::fabs(c[q])));
		}
		obj_rel = std::max(obj_rel, std::fabs(og - oc) / oc);
	}
	// Time 100 steps after the checked ones, cycling through the batches. Synced: each step waits for the GPU, as
	// mlx_step.py's mx.eval does; the median. Queued: as a fit would run a pass, every step committed at once and
	// one wait at the end; the best of three, per step.
	const uint32_t kTimed = 100;
	auto at = [&](uint32_t q) { return (3 + q % (steps - 3)) * b; };
	std::vector<double> ts;
	for (uint32_t q = 0; q < kTimed; q++) {
		auto t0 = std::chrono::steady_clock::now();
		gpu_step(g, at(q), 0.3f);
		ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	}
	std::sort(ts.begin(), ts.end());
	double piped = INFINITY;
	for (int rep = 0; rep < 3; rep++) {
		auto t0 = std::chrono::steady_clock::now();
		id<MTLCommandBuffer> last = nil;
		for (uint32_t q = 0; q < kTimed; q++) {
			last = [g.queue commandBuffer];
			encode_range(g, last, 0, NSTAGES, at(q), 0.3f);
			[last commit];
		}
		[last waitUntilCompleted];
		piped = std::min(piped, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kTimed);
	}
	profile_stages(g);
	bool same = deterministic(g);
	printf("n=%7u B=%6u d=%5u k=%5u  labels agree %.4f%% (first disagreement at step %d; GPU labels within %.1e of the nearest)  centroid rel diff "
	       "%.2e  objective rel diff %.2e  deterministic %s  step %.2f ms, queued %.2f ms\n",
	       n, b, d, k, 100.0 * agree / total, first_step, max_gap, worst, obj_rel, same ? "yes" : "NO", ts[ts.size() / 2], piped);
}

int main() {
	@autoreleasepool {
		printf("%s\n", MTLCreateSystemDefaultDevice().name.UTF8String);
		shape(100000, 512, 16, 256);
		shape(1000000, 32768, 128, 256);
		shape(100000, 4096, 768, 256);
		shape(100000, 4096, 1536, 1024);
	}
	return 0;
}
