// Phase 7, stage 1 (docs/PLAN.md, "GPU"): one whole e-means step in Metal, checked against the same step on the CPU
// and timed at the shapes of bench/gpu/profile.c.
//
// The step, encoded in one command buffer over buffers in shared (unified) memory, so nothing is copied:
//   gather   Xb = X[perm[s*B .. s*B+B)]            (a kernel)
//   norms    cn_j = |c_j|^2                         (a kernel)
//   scores   S = Xb C^T                             (MPS matrix multiplication)
//   argmin   label_i = argmin_j cn_j - 2 S_ij, and the row's exact squared distance to it, in float (a kernel)
//   onehot   OH_ij = [label_i == j]                 (a kernel)
//   sums     Sum = OH^T Xb                          (MPS matrix multiplication: deterministic, unlike atomics)
//   update   n_j = column count, N_j <- (1-a) N_j + a n_j, c_j += (a n_j / N_j)(Sum_j / n_j - c_j)   (a kernel)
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

static const char *kShaders = R"METAL(
#include <metal_stdlib>
using namespace metal;

// xb has d + 1 columns: the row, then a 1, so the sums product also counts each cluster's rows.
kernel void gather(device const float *x [[buffer(0)]], device const uint *perm [[buffer(1)]],
                   device float *xb [[buffer(2)]], constant uint &d [[buffer(3)]], constant uint &offset [[buffer(4)]],
                   uint2 g [[thread_position_in_grid]]) {
	xb[g.y * (d + 1) + g.x] = g.x < d ? x[(ulong)perm[offset + g.y] * d + g.x] : 1.0f;
}

kernel void norms(device const float *c [[buffer(0)]], device float *cn [[buffer(1)]], constant uint &d [[buffer(2)]],
                  uint j [[thread_position_in_grid]]) {
	float s = 0;
	for (uint t = 0; t < d; t++) { float v = c[j * d + t]; s += v * v; }
	cn[j] = s;
}

// The lower index wins a tie (strict <), as the CPU kernel does.
kernel void argmin(device const float *s [[buffer(0)]], device const float *cn [[buffer(1)]],
                   device const float *xb [[buffer(2)]], device const float *c [[buffer(3)]],
                   device int *label [[buffer(4)]], device float *dist [[buffer(5)]],
                   constant uint &k [[buffer(6)]], constant uint &d [[buffer(7)]], uint i [[thread_position_in_grid]]) {
	float best = INFINITY;
	int bj = 0;
	for (uint j = 0; j < k; j++) {
		float v = cn[j] - 2.0f * s[i * k + j];
		if (v < best) { best = v; bj = int(j); }
	}
	label[i] = bj;
	float e = 0;
	for (uint t = 0; t < d; t++) { float u = xb[i * (d + 1) + t] - c[bj * d + t]; e += u * u; }
	dist[i] = e;
}

kernel void onehot(device const int *label [[buffer(0)]], device float *oh [[buffer(1)]], constant uint &k [[buffer(2)]],
                   uint2 g [[thread_position_in_grid]]) {
	oh[g.y * k + g.x] = label[g.y] == int(g.x) ? 1.0f : 0.0f;
}

// sum has d + 1 columns: the per-cluster sums, then the count (from xb's column of 1s).
kernel void update(device float *c [[buffer(0)]], device float *mass [[buffer(1)]], device const float *sum [[buffer(2)]],
                   device const int *label [[buffer(3)]], constant uint &d [[buffer(4)]], constant uint &b [[buffer(5)]],
                   constant float &alpha [[buffer(6)]], uint j [[thread_position_in_grid]]) {
	uint n = uint(sum[j * (d + 1) + d] + 0.5f);
	float m = (1.0f - alpha) * mass[j] + alpha * float(n);
	mass[j] = m;
	if (n == 0) return;
	float w = alpha * float(n) / m;
	for (uint t = 0; t < d; t++) {
		float mean = sum[j * (d + 1) + t] / float(n);
		c[j * d + t] = (1.0f - w) * c[j * d + t] + w * mean;
	}
}
)METAL";

struct Gpu {
	id<MTLDevice> dev;
	id<MTLCommandQueue> queue;
	id<MTLComputePipelineState> gather, norms, argmin, onehot, update;
	id<MTLBuffer> x, perm, xb, c, cn, s, label, dist, oh, sum, mass;
	MPSMatrixMultiplication *scores, *sums;
	MPSMatrix *mXb, *mXb1, *mC, *mS, *mOH, *mSum;
	uint32_t n, d, k, b;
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

static MPSMatrix *matrix(id<MTLBuffer> buf, uint32_t rows, uint32_t cols, uint32_t stride = 0) {
	MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols
	                                                                 rowBytes:(stride ? stride : cols) * sizeof(float)
	                                                                 dataType:MPSDataTypeFloat32];
	return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

static Gpu make_gpu(const float *x, uint32_t n, uint32_t d, uint32_t k, uint32_t b, const uint32_t *perm, size_t nperm,
                    const float *c0) {
	Gpu g{};
	g.n = n, g.d = d, g.k = k, g.b = b;
	g.dev = MTLCreateSystemDefaultDevice();
	g.queue = [g.dev newCommandQueue];
	NSError *err = nil;
	id<MTLLibrary> lib = [g.dev newLibraryWithSource:[NSString stringWithUTF8String:kShaders] options:nil error:&err];
	if (!lib) {
		fprintf(stderr, "shaders: %s\n", err.localizedDescription.UTF8String);
		exit(1);
	}
	g.gather = pipeline(g.dev, lib, "gather");
	g.norms = pipeline(g.dev, lib, "norms");
	g.argmin = pipeline(g.dev, lib, "argmin");
	g.onehot = pipeline(g.dev, lib, "onehot");
	g.update = pipeline(g.dev, lib, "update");
	g.x = buffer(g.dev, (size_t)n * d * 4);
	memcpy(g.x.contents, x, (size_t)n * d * 4);
	g.perm = buffer(g.dev, nperm * 4);
	memcpy(g.perm.contents, perm, nperm * 4);
	g.xb = buffer(g.dev, (size_t)b * (d + 1) * 4);
	g.c = buffer(g.dev, (size_t)k * d * 4);
	memcpy(g.c.contents, c0, (size_t)k * d * 4);
	g.cn = buffer(g.dev, (size_t)k * 4);
	g.s = buffer(g.dev, (size_t)b * k * 4);
	g.label = buffer(g.dev, (size_t)b * 4);
	g.dist = buffer(g.dev, (size_t)b * 4);
	g.oh = buffer(g.dev, (size_t)b * k * 4);
	g.sum = buffer(g.dev, (size_t)k * (d + 1) * 4);
	g.mass = buffer(g.dev, (size_t)k * 4);
	std::fill((float *)g.mass.contents, (float *)g.mass.contents + k, std::ldexp(1.0f, -16));
	g.mXb = matrix(g.xb, b, d, d + 1);           // the scores read the first d columns
	g.mXb1 = matrix(g.xb, b, d + 1, d + 1);      // the sums read all d + 1
	g.mC = matrix(g.c, k, d);
	g.mS = matrix(g.s, b, k);
	g.mOH = matrix(g.oh, b, k);
	g.mSum = matrix(g.sum, k, d + 1, d + 1);
	g.scores = [[MPSMatrixMultiplication alloc] initWithDevice:g.dev transposeLeft:NO transposeRight:YES resultRows:b
	                                             resultColumns:k interiorColumns:d alpha:1.0 beta:0.0];
	g.sums = [[MPSMatrixMultiplication alloc] initWithDevice:g.dev transposeLeft:YES transposeRight:NO resultRows:k
	                                           resultColumns:d + 1 interiorColumns:b alpha:1.0 beta:0.0];
	return g;
}

static void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, MTLSize grid) {
	[enc setComputePipelineState:p];
	NSUInteger w = std::min<NSUInteger>(p.maxTotalThreadsPerThreadgroup, grid.width * grid.height);
	MTLSize group = grid.height > 1 ? MTLSizeMake(std::min<NSUInteger>(grid.width, 32), std::max<NSUInteger>(1, w / 32), 1)
	                                : MTLSizeMake(w, 1, 1);
	[enc dispatchThreads:grid threadsPerThreadgroup:group];
}

// One step on the GPU; returns the batch objective (the rows' squared distances, summed on the CPU).
static double gpu_step(Gpu &g, uint32_t offset, float alpha) {
	id<MTLCommandBuffer> cb = [g.queue commandBuffer];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	[enc setBuffer:g.x offset:0 atIndex:0];
	[enc setBuffer:g.perm offset:0 atIndex:1];
	[enc setBuffer:g.xb offset:0 atIndex:2];
	[enc setBytes:&g.d length:4 atIndex:3];
	[enc setBytes:&offset length:4 atIndex:4];
	dispatch(enc, g.gather, MTLSizeMake(g.d + 1, g.b, 1));
	[enc setBuffer:g.c offset:0 atIndex:0];
	[enc setBuffer:g.cn offset:0 atIndex:1];
	[enc setBytes:&g.d length:4 atIndex:2];
	dispatch(enc, g.norms, MTLSizeMake(g.k, 1, 1));
	[enc endEncoding];
	[g.scores encodeToCommandBuffer:cb leftMatrix:g.mXb rightMatrix:g.mC resultMatrix:g.mS];
	enc = [cb computeCommandEncoder];
	[enc setBuffer:g.s offset:0 atIndex:0];
	[enc setBuffer:g.cn offset:0 atIndex:1];
	[enc setBuffer:g.xb offset:0 atIndex:2];
	[enc setBuffer:g.c offset:0 atIndex:3];
	[enc setBuffer:g.label offset:0 atIndex:4];
	[enc setBuffer:g.dist offset:0 atIndex:5];
	[enc setBytes:&g.k length:4 atIndex:6];
	[enc setBytes:&g.d length:4 atIndex:7];
	dispatch(enc, g.argmin, MTLSizeMake(g.b, 1, 1));
	[enc setBuffer:g.label offset:0 atIndex:0];
	[enc setBuffer:g.oh offset:0 atIndex:1];
	[enc setBytes:&g.k length:4 atIndex:2];
	dispatch(enc, g.onehot, MTLSizeMake(g.k, g.b, 1));
	[enc endEncoding];
	[g.sums encodeToCommandBuffer:cb leftMatrix:g.mOH rightMatrix:g.mXb1 resultMatrix:g.mSum];
	enc = [cb computeCommandEncoder];
	[enc setBuffer:g.c offset:0 atIndex:0];
	[enc setBuffer:g.mass offset:0 atIndex:1];
	[enc setBuffer:g.sum offset:0 atIndex:2];
	[enc setBuffer:g.label offset:0 atIndex:3];
	[enc setBytes:&g.d length:4 atIndex:4];
	[enc setBytes:&g.b length:4 atIndex:5];
	[enc setBytes:&alpha length:4 atIndex:6];
	dispatch(enc, g.update, MTLSizeMake(g.k, 1, 1));
	[enc endEncoding];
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
	const char *names[] = {"gather", "norms", "scores (MPS)", "argmin+dist", "onehot", "sums (MPS)", "update"};
	std::vector<std::vector<double>> t(7);
	float alpha = 0.3f;
	uint32_t offset = 0;
	for (int rep = 0; rep < 12; rep++) {
		for (int st = 0; st < 7; st++) {
			id<MTLCommandBuffer> cb = [g.queue commandBuffer];
			if (st == 2) {
				[g.scores encodeToCommandBuffer:cb leftMatrix:g.mXb rightMatrix:g.mC resultMatrix:g.mS];
			} else if (st == 5) {
				[g.sums encodeToCommandBuffer:cb leftMatrix:g.mOH rightMatrix:g.mXb1 resultMatrix:g.mSum];
			} else {
				id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
				switch (st) {
				case 0:
					[enc setBuffer:g.x offset:0 atIndex:0]; [enc setBuffer:g.perm offset:0 atIndex:1];
					[enc setBuffer:g.xb offset:0 atIndex:2]; [enc setBytes:&g.d length:4 atIndex:3];
					[enc setBytes:&offset length:4 atIndex:4];
					dispatch(enc, g.gather, MTLSizeMake(g.d + 1, g.b, 1)); break;
				case 1:
					[enc setBuffer:g.c offset:0 atIndex:0]; [enc setBuffer:g.cn offset:0 atIndex:1];
					[enc setBytes:&g.d length:4 atIndex:2];
					dispatch(enc, g.norms, MTLSizeMake(g.k, 1, 1)); break;
				case 3:
					[enc setBuffer:g.s offset:0 atIndex:0]; [enc setBuffer:g.cn offset:0 atIndex:1];
					[enc setBuffer:g.xb offset:0 atIndex:2]; [enc setBuffer:g.c offset:0 atIndex:3];
					[enc setBuffer:g.label offset:0 atIndex:4]; [enc setBuffer:g.dist offset:0 atIndex:5];
					[enc setBytes:&g.k length:4 atIndex:6]; [enc setBytes:&g.d length:4 atIndex:7];
					dispatch(enc, g.argmin, MTLSizeMake(g.b, 1, 1)); break;
				case 4:
					[enc setBuffer:g.label offset:0 atIndex:0]; [enc setBuffer:g.oh offset:0 atIndex:1];
					[enc setBytes:&g.k length:4 atIndex:2];
					dispatch(enc, g.onehot, MTLSizeMake(g.k, g.b, 1)); break;
				case 6:
					[enc setBuffer:g.c offset:0 atIndex:0]; [enc setBuffer:g.mass offset:0 atIndex:1];
					[enc setBuffer:g.sum offset:0 atIndex:2]; [enc setBuffer:g.label offset:0 atIndex:3];
					[enc setBytes:&g.d length:4 atIndex:4]; [enc setBytes:&g.b length:4 atIndex:5];
					[enc setBytes:&alpha length:4 atIndex:6];
					dispatch(enc, g.update, MTLSizeMake(g.k, 1, 1)); break;
				}
				[enc endEncoding];
			}
			[cb commit];
			[cb waitUntilCompleted];
			if (rep >= 2) t[st].push_back(1e3 * (cb.GPUEndTime - cb.GPUStartTime));
		}
	}
	printf("   GPU time per stage:");
	for (int st = 0; st < 7; st++) {
		std::sort(t[st].begin(), t[st].end());
		printf("  %s %.3f", names[st], t[st][t[st].size() / 2]);
	}
	printf(" ms\n");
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
	uint32_t steps = std::min<uint32_t>(n / b, 30);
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
	// Time: the remaining steps.
	std::vector<double> ts;
	for (uint32_t s = 3; s < steps; s++) {
		auto t0 = std::chrono::steady_clock::now();
		gpu_step(g, s * b, 0.3f);
		ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
	}
	std::sort(ts.begin(), ts.end());
	profile_stages(g);
	printf("n=%7u B=%6u d=%5u k=%5u  labels agree %.4f%% (first disagreement at step %d; GPU labels within %.1e of the nearest)  centroid rel diff "
	       "%.2e  objective rel diff %.2e  step %.2f ms\n",
	       n, b, d, k, 100.0 * agree / total, first_step, max_gap, worst, obj_rel, ts.empty() ? 0.0 : ts[ts.size() / 2]);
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
