// The Metal step backend (emeans_gpu.h; docs/PLAN.md, phase 7, stage 3): each step of a fit runs on the GPU in one
// command buffer, over buffers in shared (unified) memory. The kernels are bench/gpu/metal_step.mm's (stage 1):
//   gather   Xb = the step's rows                   (from the rows uploaded at begin, or the stream's batch)
//   norms    cn_j = |c_j|^2, or (spherical) u_j = c_j / |c_j| and cn_j = 0
//   scores   S = Xb C^T, or Xb U^T                  (MPS matrix multiplication)
//   argmin   label_i = argmin_j cn_j - 2 S_ij, and the row's distance (spherical: 2 - 2 x.u)
//   rank, scan, scatter: a stable counting sort of the rows by label (no atomics)
//   segsum   each cluster's rows summed in row order, then the EMA; mass: N_j <- (1 - a) N_j + a n_j
//   objsum   the batch objective, in a fixed order; labels: the closing pass's labels by row
// Every step is deterministic. Steps are queued: a step waits only for the step that used its ring slot kRing steps
// before, and sync waits for all. The shader source is compiled when a fit begins.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "emeans_gpu.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

namespace {

constexpr uint32_t kChunk = 256;     // rows per rank threadgroup
constexpr uint32_t kScan = 1024;     // threads of the scan's and objsum's single threadgroup
constexpr uint32_t kRing = 8;        // steps in flight
constexpr uint32_t kObjSlots = 4096; // step objectives held on the GPU between syncs

const char *kShaders = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant uint CHUNK = 256;
constant uint SCAN = 1024;

kernel void gather(device const float *x [[buffer(0)]], device const uint *rows [[buffer(1)]],
                   device float *xb [[buffer(2)]], constant uint &d [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
	xb[g.y * d + g.x] = x[(ulong)rows[g.y] * d + g.x];
}

// Thread j: |c_j|^2 (Euclidean), or the direction u_j and 0 (spherical), scaled by the largest magnitude first so
// the norm cannot overflow, as emeans_normalize does; zero stays zero.
kernel void norms(device const float *c [[buffer(0)]], device float *cn [[buffer(1)]], device float *u [[buffer(2)]],
                  constant uint &d [[buffer(3)]], constant uint &spherical [[buffer(4)]], uint j [[thread_position_in_grid]]) {
	device const float *cj = c + j * d;
	if (!spherical) {
		float s = 0;
		for (uint t = 0; t < d; t++) s += cj[t] * cj[t];
		cn[j] = s;
		return;
	}
	float big = 0;
	for (uint t = 0; t < d; t++) big = max(big, fabs(cj[t]));
	float s = 0;
	for (uint t = 0; big > 0 && t < d; t++) { float v = cj[t] / big; s += v * v; }
	float inv = big > 0 ? 1.0f / (big * sqrt(s)) : 0.0f;
	for (uint t = 0; t < d; t++) u[j * d + t] = cj[t] * inv;
	cn[j] = 0;
}

// One simdgroup per row; the lower index wins a tie. a is the matrix the scores were taken against (c or u).
kernel void argmin(device const float *s [[buffer(0)]], device const float *cn [[buffer(1)]],
                   device const float *xb [[buffer(2)]], device const float *a [[buffer(3)]],
                   device int *label [[buffer(4)]], device float *dist [[buffer(5)]],
                   constant uint &k [[buffer(6)]], constant uint &d [[buffer(7)]], constant uint &b [[buffer(8)]],
                   constant uint &spherical [[buffer(9)]],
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
	for (uint t = lane; t < d; t += 32) {
		float xv = xb[i * d + t], av = a[j * d + t];
		e += spherical ? xv * av : (xv - av) * (xv - av);
	}
	e = simd_sum(e);
	if (lane == 0) { label[i] = int(j); dist[i] = spherical ? 2.0f - 2.0f * e : e; }
}

// One threadgroup per chunk of CHUNK rows: each row's rank among the chunk's earlier rows with its label, and the
// count of every label in the chunk (cnt is label-major). A threadgroup clears its own column first.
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

// Exclusive prefix sum of m counts; off[m] = the total.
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

// Thread (t, j): column t of cluster j, its rows summed in row order, then the EMA. The closing pass also adds the
// sum to pass_sum. Reads the mass; the next kernel writes it.
kernel void segsum(device float *c [[buffer(0)]], device const float *mass [[buffer(1)]],
                   device const float *xb [[buffer(2)]], device const uint *idx [[buffer(3)]],
                   device const uint *off [[buffer(4)]], constant uint &d [[buffer(5)]],
                   constant uint &nchunks [[buffer(6)]], constant float &alpha [[buffer(7)]],
                   device float *pass_sum [[buffer(8)]], constant uint &closing [[buffer(9)]],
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
	if (closing) pass_sum[j * d + t] += s;
}

kernel void mass(device float *mass [[buffer(0)]], device const uint *off [[buffer(1)]],
                 constant uint &nchunks [[buffer(2)]], constant float &alpha [[buffer(3)]],
                 device uint *pass_count [[buffer(4)]], constant uint &closing [[buffer(5)]],
                 uint j [[thread_position_in_grid]]) {
	uint n = off[(j + 1) * nchunks] - off[j * nchunks];
	mass[j] = (1.0f - alpha) * mass[j] + alpha * float(n);
	if (closing) pass_count[j] += n;
}

// The batch objective into obj[slot]: strided partial sums, then a fixed tree.
kernel void objsum(device const float *dist [[buffer(0)]], device float *obj [[buffer(1)]], constant uint &b [[buffer(2)]],
                   constant uint &slot [[buffer(3)]], uint li [[thread_position_in_threadgroup]]) {
	threadgroup float part[SCAN];
	float s = 0;
	for (uint i = li; i < b; i += SCAN) s += dist[i];
	part[li] = s;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint w = SCAN / 2; w > 0; w >>= 1) {
		if (li < w) part[li] += part[li + w];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (li == 0) obj[slot] = part[0];
}

kernel void labels(device const int *label [[buffer(0)]], device const uint *rows [[buffer(1)]],
                   device int *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
	out[rows[i]] = label[i];
}
)METAL";

enum Kernel { GATHER, NORMS, ARGMIN, RANK, SCAN, SCATTER, SEGSUM, MASS, OBJSUM, LABELS, NKERNELS };
const char *kKernelNames[NKERNELS] = {"gather",  "norms",  "argmin", "rank",   "scan",
                                      "scatter", "segsum", "mass",   "objsum", "labels"};

// A step's own inputs: its row indices (and a stream's rows), and the command buffer that last used them.
struct Slot {
	id<MTLBuffer> rows;
	id<MTLBuffer> xrows;
	id<MTLCommandBuffer> cb;
};

// A queued step's objective: obj slot `slot` is added to *obj at the next sync.
struct Pending {
	double *obj;
	uint32_t slot;
};

struct Fit {
	emeans_backend_state st;
	uint32_t n, d, k, b, nchunks, m, spherical;
	id<MTLDevice> dev;
	id<MTLCommandQueue> queue;
	id<MTLComputePipelineState> pipe[NKERNELS];
	id<MTLBuffer> x, xb, c, u, cn, s, label, dist, rnk, cnt, off, idx, mass, pass_sum, pass_count, labels, obj;
	MPSMatrixMultiplication *scores;
	MPSMatrix *mXb, *mA, *mS;
	Slot ring[kRing];
	std::vector<Pending> pending;
	uint64_t steps;
	bool closing_dirty;
	id<MTLCommandBuffer> last;
};

int fail(char *err, int rc, const char *fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(err, EMEANS_ERR_LEN, fmt, ap);
	va_end(ap);
	return rc;
}

//===--------------------------------------------------------------------===//
// Begin: shaders, buffers, uploads
//===--------------------------------------------------------------------===//

int compile(Fit *f, char *err) {
	NSError *e = nil;
	id<MTLLibrary> lib = [f->dev newLibraryWithSource:@(kShaders) options:nil error:&e];
	if (!lib) {
		return fail(err, EMEANS_INVALID, "GPU: shaders: %s", e.localizedDescription.UTF8String);
	}
	for (int q = 0; q < NKERNELS; q++) {
		id<MTLFunction> fn = [lib newFunctionWithName:@(kKernelNames[q])];
		f->pipe[q] = [f->dev newComputePipelineStateWithFunction:fn error:&e];
		if (!f->pipe[q]) {
			return fail(err, EMEANS_INVALID, "GPU: kernel %s: %s", kKernelNames[q], e.localizedDescription.UTF8String);
		}
	}
	return EMEANS_OK;
}

struct BufferSpec {
	id<MTLBuffer> __strong *buf;
	double bytes;
};

// A shared buffer of at least 16 bytes, zeroed; nil when it is over the device's limit or cannot be had.
id<MTLBuffer> shared_buffer(id<MTLDevice> dev, double bytes) {
	bytes = bytes < 16 ? 16 : bytes;
	if (bytes > (double)dev.maxBufferLength) {
		return nil;
	}
	id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)bytes options:MTLResourceStorageModeShared];
	if (buf) {
		memset(buf.contents, 0, (size_t)bytes);
	}
	return buf;
}

int allocate_specs(Fit *f, const BufferSpec *specs, size_t count, char *err) {
	for (size_t q = 0; q < count; q++) {
		*specs[q].buf = shared_buffer(f->dev, specs[q].bytes);
		if (!*specs[q].buf) {
			return fail(err, EMEANS_OOM, "GPU: a buffer of %.0f bytes does not fit the device (its limit is %llu)",
			            specs[q].bytes, (unsigned long long)f->dev.maxBufferLength);
		}
	}
	return EMEANS_OK;
}

int allocate(Fit *f, char *err) {
	double n = f->n, d = f->d, k = f->k, b = f->b, m = f->m;
	const BufferSpec specs[] = {{&f->x, f->st.x_stable ? n * d * 4 : 0},
	                            {&f->xb, b * d * 4},
	                            {&f->c, k * d * 4},
	                            {&f->u, f->spherical ? k * d * 4 : 0},
	                            {&f->cn, k * 4},
	                            {&f->s, b * k * 4},
	                            {&f->label, b * 4},
	                            {&f->dist, b * 4},
	                            {&f->rnk, b * 4},
	                            {&f->cnt, m * 4},
	                            {&f->off, (m + 1) * 4},
	                            {&f->idx, b * 4},
	                            {&f->mass, k * 4},
	                            {&f->pass_sum, k * d * 4},
	                            {&f->pass_count, k * 4},
	                            {&f->labels, f->st.labels ? n * 4 : 0},
	                            {&f->obj, kObjSlots * 4.0}};
	int rc = allocate_specs(f, specs, sizeof(specs) / sizeof(specs[0]), err);
	for (uint32_t q = 0; rc == EMEANS_OK && q < kRing; q++) {
		const BufferSpec slot[] = {{&f->ring[q].rows, b * 4}, {&f->ring[q].xrows, f->st.x_stable ? 0 : b * d * 4}};
		rc = allocate_specs(f, slot, 2, err);
	}
	return rc;
}

MPSMatrix *matrix(id<MTLBuffer> buf, uint32_t rows, uint32_t cols) {
	MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
	                                                                  columns:cols
	                                                                 rowBytes:cols * sizeof(float)
	                                                                 dataType:MPSDataTypeFloat32];
	return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

// The scores product: every step computes all B rows (a partial batch's extra rows are ignored).
void make_product(Fit *f) {
	f->mXb = matrix(f->xb, f->b, f->d);
	f->mA = matrix(f->spherical ? f->u : f->c, f->k, f->d);
	f->mS = matrix(f->s, f->b, f->k);
	f->scores = [[MPSMatrixMultiplication alloc] initWithDevice:f->dev
	                                              transposeLeft:NO
	                                             transposeRight:YES
	                                                 resultRows:f->b
	                                              resultColumns:f->k
	                                            interiorColumns:f->d
	                                                      alpha:1.0
	                                                       beta:0.0];
}

void upload(Fit *f) {
	const emeans_backend_state *st = &f->st;
	if (st->x_stable) {
		memcpy(f->x.contents, st->x, (size_t)f->n * f->d * sizeof(float));
	}
	memcpy(f->c.contents, st->centroids, (size_t)f->k * f->d * sizeof(float));
	float *mass = (float *)f->mass.contents;
	for (uint32_t j = 0; j < f->k; j++) {
		mass[j] = (float)st->mass[j];
	}
	if (st->labels) {
		memcpy(f->labels.contents, st->labels, (size_t)f->n * sizeof(int32_t));
	}
}

int check_shape(const emeans_backend_state *st, char *err) {
	if (st->n > UINT32_MAX || st->batch > UINT32_MAX || st->d > UINT32_MAX || st->k > UINT32_MAX) {
		return fail(err, EMEANS_INVALID, "GPU: at most 2^32 - 1 rows, columns and clusters");
	}
	if ((double)st->k * (double)((st->batch + kChunk - 1) / kChunk) >= (double)UINT32_MAX) {
		return fail(err, EMEANS_INVALID, "GPU: k x B / %u must be below 2^32", kChunk);
	}
	return EMEANS_OK;
}

int setup(Fit *f, char *err) {
	int rc = compile(f, err);
	rc = rc == EMEANS_OK ? allocate(f, err) : rc;
	if (rc == EMEANS_OK) {
		make_product(f);
		upload(f);
	}
	return rc;
}

// The device, after checking that the shape fits its 32-bit indices.
int open_device(const emeans_backend_state *st, id<MTLDevice> __strong *dev, char *err) {
	int rc = check_shape(st, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	*dev = MTLCreateSystemDefaultDevice();
	return *dev ? EMEANS_OK : fail(err, EMEANS_INVALID, "GPU: no Metal device");
}

Fit *new_fit(const emeans_backend_state *st, id<MTLDevice> dev) {
	Fit *f = new (std::nothrow) Fit();
	if (!f) {
		return nullptr;
	}
	f->st = *st;
	f->n = (uint32_t)st->n, f->d = (uint32_t)st->d, f->k = (uint32_t)st->k, f->b = (uint32_t)st->batch;
	f->nchunks = (f->b + kChunk - 1) / kChunk;
	f->m = f->k * f->nchunks;
	f->spherical = st->spherical ? 1 : 0;
	f->dev = dev;
	f->queue = [dev newCommandQueue];
	return f;
}

int metal_begin(void *ctx, const emeans_backend_state *st, void **handle, char *err) {
	(void)ctx;
	id<MTLDevice> dev = nil;
	int rc = open_device(st, &dev, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	Fit *f = new_fit(st, dev);
	if (!f) {
		return fail(err, EMEANS_OOM, "out of memory");
	}
	rc = setup(f, err);
	if (rc != EMEANS_OK) {
		delete f;
		return rc;
	}
	*handle = f;
	return EMEANS_OK;
}

//===--------------------------------------------------------------------===//
// A step
//===--------------------------------------------------------------------===//

void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, MTLSize grid) {
	[enc setComputePipelineState:p];
	NSUInteger w = MIN(p.maxTotalThreadsPerThreadgroup, grid.width * grid.height);
	MTLSize group = grid.height > 1 ? MTLSizeMake(MIN(grid.width, (NSUInteger)32), MAX((NSUInteger)1, w / 32), 1)
	                                : MTLSizeMake(w, 1, 1);
	[enc dispatchThreads:grid threadsPerThreadgroup:group];
}

void groups(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, NSUInteger count, NSUInteger size) {
	[enc setComputePipelineState:p];
	[enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(size, 1, 1)];
}

void buffers(id<MTLComputeCommandEncoder> enc, std::initializer_list<id<MTLBuffer>> bufs) {
	NSUInteger at = 0;
	for (id<MTLBuffer> buf : bufs) {
		[enc setBuffer:buf offset:0 atIndex:at++];
	}
}

void bytes(id<MTLComputeCommandEncoder> enc, NSUInteger at, const void *v) {
	[enc setBytes:v length:4 atIndex:at];
}

struct StepArgs {
	const Slot *slot;
	uint32_t count;
	float alpha;
	uint32_t closing;
	uint32_t obj_slot;
};

// gather and norms, before the product.
void encode_before(Fit *f, id<MTLCommandBuffer> cb, const StepArgs &a) {
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	buffers(enc, {f->st.x_stable ? f->x : a.slot->xrows, a.slot->rows, f->xb}), bytes(enc, 3, &f->d);
	dispatch(enc, f->pipe[GATHER], MTLSizeMake(f->d, a.count, 1));
	buffers(enc, {f->c, f->cn, f->spherical ? f->u : f->c}), bytes(enc, 3, &f->d), bytes(enc, 4, &f->spherical);
	dispatch(enc, f->pipe[NORMS], MTLSizeMake(f->k, 1, 1));
	[enc endEncoding];
}

// argmin and the counting sort.
void encode_assign(Fit *f, id<MTLComputeCommandEncoder> enc, const StepArgs &a) {
	buffers(enc, {f->s, f->cn, f->xb, f->spherical ? f->u : f->c, f->label, f->dist});
	bytes(enc, 6, &f->k), bytes(enc, 7, &f->d), bytes(enc, 8, &a.count), bytes(enc, 9, &f->spherical);
	dispatch(enc, f->pipe[ARGMIN], MTLSizeMake((NSUInteger)a.count * 32, 1, 1));
	buffers(enc, {f->label, f->rnk, f->cnt}), bytes(enc, 3, &a.count), bytes(enc, 4, &f->k), bytes(enc, 5, &f->nchunks);
	groups(enc, f->pipe[RANK], f->nchunks, kChunk);
	buffers(enc, {f->cnt, f->off}), bytes(enc, 2, &f->m);
	groups(enc, f->pipe[SCAN], 1, kScan);
	buffers(enc, {f->label, f->rnk, f->off, f->idx}), bytes(enc, 4, &f->nchunks);
	dispatch(enc, f->pipe[SCATTER], MTLSizeMake(a.count, 1, 1));
}

// The update, the objective and the closing labels.
void encode_update(Fit *f, id<MTLComputeCommandEncoder> enc, const StepArgs &a) {
	buffers(enc, {f->c, f->mass, f->xb, f->idx, f->off}), bytes(enc, 5, &f->d), bytes(enc, 6, &f->nchunks);
	bytes(enc, 7, &a.alpha), [enc setBuffer:f->pass_sum offset:0 atIndex:8], bytes(enc, 9, &a.closing);
	dispatch(enc, f->pipe[SEGSUM], MTLSizeMake(f->d, f->k, 1));
	buffers(enc, {f->mass, f->off}), bytes(enc, 2, &f->nchunks), bytes(enc, 3, &a.alpha);
	[enc setBuffer:f->pass_count offset:0 atIndex:4], bytes(enc, 5, &a.closing);
	dispatch(enc, f->pipe[MASS], MTLSizeMake(f->k, 1, 1));
	buffers(enc, {f->dist, f->obj}), bytes(enc, 2, &a.count), bytes(enc, 3, &a.obj_slot);
	groups(enc, f->pipe[OBJSUM], 1, kScan);
	if (a.closing && f->st.labels) {
		buffers(enc, {f->label, a.slot->rows, f->labels});
		dispatch(enc, f->pipe[LABELS], MTLSizeMake(a.count, 1, 1));
	}
}

void encode_step(Fit *f, id<MTLCommandBuffer> cb, const StepArgs &a) {
	encode_before(f, cb, a);
	[f->scores encodeToCommandBuffer:cb leftMatrix:f->mXb rightMatrix:f->mA resultMatrix:f->mS];
	id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
	encode_assign(f, enc, a);
	encode_update(f, enc, a);
	[enc endEncoding];
}

int finished(id<MTLCommandBuffer> cb, char *err) {
	if (!cb) {
		return EMEANS_OK;
	}
	[cb waitUntilCompleted];
	if (cb.status == MTLCommandBufferStatusError) {
		return fail(err, EMEANS_INVALID, "GPU: %s", cb.error.localizedDescription.UTF8String);
	}
	return EMEANS_OK;
}

// Waits for every queued step and adds their objectives, in step order.
int drain(Fit *f, char *err) {
	int rc = EMEANS_OK;
	for (Slot &slot : f->ring) {
		int r = finished(slot.cb, err);
		rc = rc == EMEANS_OK ? r : rc;
		slot.cb = nil;
	}
	const float *obj = (const float *)f->obj.contents;
	for (const Pending &p : f->pending) {
		*p.obj += (double)obj[p.slot];
	}
	f->pending.clear();
	f->last = nil;
	return rc;
}

// The slot's row indices: the step's rows, or (a stream) 0, 1, ..., with its rows copied beside them.
void fill_slot(Fit *f, Slot &slot, const int64_t *rows, uint32_t count) {
	uint32_t *idx = (uint32_t *)slot.rows.contents;
	for (uint32_t i = 0; i < count; i++) {
		idx[i] = f->st.x_stable ? (uint32_t)rows[i] : i;
	}
	float *xr = f->st.x_stable ? nullptr : (float *)slot.xrows.contents;
	for (uint32_t i = 0; xr && i < count; i++) {
		memcpy(xr + (size_t)i * f->d, f->st.x + rows[i] * f->d, f->d * sizeof(float));
	}
}

int metal_step(void *handle, const int64_t *rows, int64_t count, double alpha, int closing, double *obj, char *err) {
	Fit *f = (Fit *)handle;
	Slot &slot = f->ring[f->steps % kRing];
	int rc = f->pending.size() == kObjSlots ? drain(f, err) : finished(slot.cb, err);
	if (rc != EMEANS_OK) {
		return rc;
	}
	fill_slot(f, slot, rows, (uint32_t)count);
	StepArgs a = {&slot, (uint32_t)count, (float)alpha, closing ? 1u : 0u, (uint32_t)f->pending.size()};
	id<MTLCommandBuffer> cb = [f->queue commandBuffer];
	encode_step(f, cb, a);
	[cb commit];
	slot.cb = cb;
	f->pending.push_back({obj, a.obj_slot});
	f->steps++;
	f->closing_dirty = f->closing_dirty || closing;
	return EMEANS_OK;
}

//===--------------------------------------------------------------------===//
// Sync, changed, end
//===--------------------------------------------------------------------===//

// The closing pass's sums, counts and labels into the core's, and the GPU's back to zero.
void hand_back_closing(Fit *f) {
	const emeans_backend_state *st = &f->st;
	float *sum = (float *)f->pass_sum.contents;
	uint32_t *count = (uint32_t *)f->pass_count.contents;
	for (size_t q = 0; q < (size_t)f->k * f->d; q++) {
		st->pass_sum[q] += (double)sum[q];
		sum[q] = 0;
	}
	for (uint32_t j = 0; j < f->k; j++) {
		st->pass_count[j] += count[j];
		count[j] = 0;
	}
	if (st->labels) {
		memcpy(st->labels, f->labels.contents, (size_t)f->n * sizeof(int32_t));
	}
	f->closing_dirty = false;
}

int metal_sync(void *handle, char *err) {
	Fit *f = (Fit *)handle;
	int rc = drain(f, err);
	memcpy(f->st.centroids, f->c.contents, (size_t)f->k * f->d * sizeof(float));
	const float *mass = (const float *)f->mass.contents;
	for (uint32_t j = 0; j < f->k; j++) {
		f->st.mass[j] = (double)mass[j];
	}
	if (f->closing_dirty) {
		hand_back_closing(f);
	}
	return rc;
}

void metal_changed(void *handle, int64_t j) {
	Fit *f = (Fit *)handle;
	memcpy((float *)f->c.contents + j * f->d, f->st.centroids + j * f->d, f->d * sizeof(float));
	((float *)f->mass.contents)[j] = (float)f->st.mass[j];
}

void metal_end(void *handle) {
	Fit *f = (Fit *)handle;
	char ignored[EMEANS_ERR_LEN];
	drain(f, ignored);
	delete f;
}

// The entry points run on the caller's threads (DuckDB's), which have no autorelease pool of their own.
int pooled_begin(void *ctx, const emeans_backend_state *st, void **handle, char *err) {
	@autoreleasepool {
		return metal_begin(ctx, st, handle, err);
	}
}

int pooled_step(void *handle, const int64_t *rows, int64_t count, double alpha, int closing, double *obj, char *err) {
	@autoreleasepool {
		return metal_step(handle, rows, count, alpha, closing, obj, err);
	}
}

int pooled_sync(void *handle, char *err) {
	@autoreleasepool {
		return metal_sync(handle, err);
	}
}

void pooled_end(void *handle) {
	@autoreleasepool {
		metal_end(handle);
	}
}

const emeans_backend kMetal = {pooled_begin, pooled_step, pooled_sync, metal_changed, pooled_end, nullptr};

} // namespace

extern "C" const emeans_backend *emeans_gpu_backend(void) {
	@autoreleasepool {
		return MTLCreateSystemDefaultDevice() ? &kMetal : nullptr;
	}
}

extern "C" void emeans_gpu_name(char *name, size_t len) {
	@autoreleasepool {
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		snprintf(name, len, "%s", dev ? dev.name.UTF8String : "none");
	}
}
