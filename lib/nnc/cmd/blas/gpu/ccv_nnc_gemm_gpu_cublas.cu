extern "C" {
#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
}
#include <nnc/gpu/ccv_nnc_compat.h>

#ifdef HAVE_CUDA

#define GGML_CUDA_DMMV_X 32
#define GGML_CUDA_MMV_Y 1
#define WARP_SIZE 32

// This is a kernel rewrote from ggml. Note that we kept the name, but specialize it for F16 only.
template <int qk, int qr> // qk / qr is always 1, but we will keep it this way.
static __global__ void dequantize_mul_mat_vec(const half* __restrict__ x, const half* __restrict__ y, half* __restrict__ dst, const int ncols, const int nrows)
{
	// qk = quantized weights per x block
	// qr = number of quantized weights per data value in x block
	const int row = blockIdx.x * blockDim.y + threadIdx.y;

	if (row >= nrows) {
		return;
	}

	const int tid = threadIdx.x;

	const int iter_stride = 2 * GGML_CUDA_DMMV_X;
	const int vals_per_iter = iter_stride / WARP_SIZE; // num quantized vals per thread and i iter
	const int y_offset = qr == 1 ? 1 : qk / 2;

// partial sum for each thread
	half2 tmp = {0.0f, 0.0f}; // two sums for f16 to take advantage of half2 intrinsics

	for (int i = 0; i < ncols; i += iter_stride) {
		const int col = i + vals_per_iter * tid;
		const int ib = (row*ncols + col) / qk; // x block index
		const int iqs = (col % qk) / qr; // x quant index
		const int iybs = col - col % qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
		for (int j = 0; j < vals_per_iter; j += 2) {
			// process 2 vals per j iter
			// dequantize
			// for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
			half2 v;
			// automatic half -> float type cast if dfloat == float
			v.x = x[ib + iqs + 0];
			v.y = x[ib + iqs + 1];

			// matrix multiplication
			// for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
			tmp += __hmul2(v, {
				y[iybs + iqs + j / qr + 0],
				y[iybs + iqs + j / qr + y_offset]
			});
		}
	}

	// sum up partial sums and write back result
#pragma unroll
	for (int mask = 16; mask > 0; mask >>= 1) {
		tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 32);
	}

	if (tid == 0) {
		dst[row] = tmp.x + tmp.y;
	}
}

template <int qk, int qr> // qk / qr is always 1, but we will keep it this way.
static __global__ void dequantize_mul_mat_vec_add_bias(const half* __restrict__ x, const half* __restrict__ y, const half* __restrict__ bias, half* __restrict__ dst, const int ncols, const int nrows)
{
	// qk = quantized weights per x block
	// qr = number of quantized weights per data value in x block
	const int row = blockIdx.x * blockDim.y + threadIdx.y;

	if (row >= nrows) {
		return;
	}

	const int tid = threadIdx.x;

	const int iter_stride = 2 * GGML_CUDA_DMMV_X;
	const int vals_per_iter = iter_stride / WARP_SIZE; // num quantized vals per thread and i iter
	const int y_offset = qr == 1 ? 1 : qk / 2;

// partial sum for each thread
	half2 tmp = {0.0f, 0.0f}; // two sums for f16 to take advantage of half2 intrinsics

	for (int i = 0; i < ncols; i += iter_stride) {
		const int col = i + vals_per_iter * tid;
		const int ib = (row*ncols + col) / qk; // x block index
		const int iqs = (col % qk) / qr; // x quant index
		const int iybs = col - col % qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
		for (int j = 0; j < vals_per_iter; j += 2) {
			// process 2 vals per j iter
			// dequantize
			// for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
			half2 v;
			// automatic half -> float type cast if dfloat == float
			v.x = x[ib + iqs + 0];
			v.y = x[ib + iqs + 1];

			// matrix multiplication
			// for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
			tmp += __hmul2(v, {
				y[iybs + iqs + j / qr + 0],
				y[iybs + iqs + j / qr + y_offset]
			});
		}
	}

	// sum up partial sums and write back result
#pragma unroll
	for (int mask = 16; mask > 0; mask >>= 1) {
		tmp += __shfl_xor_sync(0xffffffff, tmp, mask, 32);
	}

	if (tid == 0) {
		dst[row] = bias[row] + tmp.x + tmp.y;
	}
}

// ---- W8A8 INT8 GEMM (SM75 experimental) ----
//
// When CCV_GEMM_INT8=1 and a q6p/q8p palette weight GEMM is large enough, we
// skip the FP16 decode entirely: the palette is decoded straight to INT8 (one
// byte per element + one FP16 scale per output feature), the FP16 activation is
// quantized per-row to INT8, cuBLAS runs an INT8 tensor-core GEMM with INT32
// accumulate (CUBLAS_COMPUTE_32I), and a final epilogue applies the per-row /
// per-output-feature scales (and bias) back to FP16.  Everything else falls
// back to the regular FP16 decode path.

// -1: unset, 0: off, 1: forced on for any palette layout.
static int _ccv_nnc_gemm_int8_env(void)
{
	static int cached = -2;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8");
		cached = v ? (atoi(v) != 0) : -1;
	}
	return cached;
}

static int _ccv_nnc_gemm_int8_enabled(void)
{
	// On by default: a palette weight that reaches the GEMM as QX is already
	// INT8 in memory, so expanding it to FP16 first doubles the bytes moved and
	// halves the tensor-core rate.  The layout guard lives in the gate below --
	// on its own this only says "the INT8 path is allowed".
	return _ccv_nnc_gemm_int8_env() != 0;
}

// 0x900 (CCV_NNC_QX_8I_ROWWISE) weights are already an INT8 matrix plus a per-
// output-feature FP16 scale, so the INT8 GEMM can read the checkpoint bytes in
// place instead of materializing FP16 weights every step (see
// ccv_nnc_compat_8i_rowwise_int8_scale).  On by default; =0 restores the FP16
// decode path for A/B.
static int _ccv_nnc_gemm_int8_row_alias(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_ROW_ALIAS");
		cached = v ? (atoi(v) != 0) : 1;
	}
	return cached;
}

// The Turing s8 tensor-op tile iterator needs the contraction dim contiguous:
// only [N,K] (transpose_w != 0) weights feed it directly.  A [K,N] checkpoint
// would otherwise demote to the ~45 TOPS DP4A cuBLAS path, i.e. worse than the
// 80 TOPS FP16 GEMM it replaces, so by default such a weight is decoded once and
// transposed into [N,K] (see _ccv_nnc_gemm_i8_transpose_nk) and then runs at
// 128 TOPS like every other palette weight.  =0 keeps the old behaviour (DP4A).
static int _ccv_nnc_gemm_int8_nn_transpose(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_NN_TRANSPOSE");
		cached = v ? (atoi(v) != 0) : 1;
	}
	return cached;
}

// Pad the INT8 activation to 128 rows so the 128-row CTA does not idle on small
// M (the text encoder GEMMs run M = 77 tokens).  The padded rows are zeroed, the
// GEMM computes them for free, and the epilogue still writes only the real rows.
// =0 restores the DP4A demotion for M < 128.
static int _ccv_nnc_gemm_int8_pad_m(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_PAD_M");
		cached = v ? (atoi(v) != 0) : 1;
	}
	return cached;
}

static int _ccv_nnc_gemm_int8_min_tile(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_MIN_TILE");
		cached = v ? atoi(v) : 65536; // K * N threshold, 256x256 default
		if (cached <= 0)
			cached = 1;
	}
	return cached;
}

// ---- Decoded-weight cache (CCV_GEMM_INT8_CACHE_MB) ----
//
// Every INT8 GEMM currently re-decodes its weight from the checkpoint codec
// (palette for q6p/q8p, packed Q_K for i4x), which costs a full read of the
// DiT's ~5.2 GB of weights per sampling step.  The decode is a pure function of
// (weight bytes, codec params, layout), so the decoded INT8 matrix plus its
// per-row scale can be cached on device and reused across steps.
//
// The cache is a single bump-allocated device pool: a miss decodes straight
// into the pool (no extra copy), a hit hands out the cached pointers, and when
// the pool is exhausted the whole generation is dropped and restarted (the
// per-step weight traversal is sequential, so a generational reset behaves like
// an LRU over a working set slightly larger than the pool).
//
// The key carries the tensor address *and* the codec/layout parameters
// (count / reserved / row_len / subtype / transpose) because ccv recycles
// device addresses between model loads and a bare pointer comparison would
// alias a different tensor onto a stale decode.
#define CCV_INT8_CACHE_MAX_ENTRIES 1024

typedef struct {
	uintptr_t data;
	size_t count;
	int reserved;
	size_t row_len;
	int subtype;
	int transpose_w;
	size_t off;
	size_t bytes;
	int valid;
} _ccv_nnc_int8_cache_entry_t;

static struct {
	void* buf;
	size_t cap;
	size_t used;
	_ccv_nnc_int8_cache_entry_t entries[CCV_INT8_CACHE_MAX_ENTRIES];
	int n;
	long hits;
	long misses;
	long streamed;			/* weights that did not fit the pool and were decoded from scratch */
	int streamed_entries;
	int failed;
} _ccv_nnc_int8_cache_state = { 0, 0, 0, {{0}}, 0, 0, 0, 0, 0, 0 };

static int _ccv_nnc_gemm_int8_cache_mb(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_CACHE_MB");
		cached = v ? atoi(v) : 0;
		if (cached < 0)
			cached = 0;
	}
	return cached;
}

// Default sizing is "auto": the pool holds the *decoded* INT8 weights (1 byte per
// parameter), which is what lets a step stop re-streaming the palette source.
// A fixed MB per resolution never matched; sizing from the VRAM that is free when
// the first weight is decoded does, and a failed cudaMalloc just disables it.
//
// The margin is deliberately not "whatever is free": the graph that runs after the
// first decode still has to allocate its activations, and on a reference-image +
// shuffle edit those live in *both* copies at once (measured on the 11 GB card:
// tensor count 1560 -> 3497, residency 11263 MB, free 0 MB).  A pool sized off the
// free list with a 2 GB margin then squeezed the activation allocator into a
// [VRAM-STOP].  Two independent brakes:
//   1. size the pool from free minus a margin that covers one full activation copy,
//      and never past a fraction of the card (the pool is a cache, not the model);
//   2. keep it reclaimable -- see _ccv_nnc_int8_cache_evict below, registered with
//      the residency guard so the pool is the first thing to go, never the request.
#define CCV_INT8_CACHE_AUTO_MARGIN_MB 3072
#define CCV_INT8_CACHE_MAX_POOL_PCT 55
// After the guard has had to evict once, the pool is clearly competing with the
// graph: re-enter with a much smaller claim instead of repeating the same squeeze.
#define CCV_INT8_CACHE_EVICT_MARGIN_MB 4096
#define CCV_INT8_CACHE_EVICT_POOL_PCT 25
static int _ccv_nnc_gemm_int8_cache_auto(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_CACHE_MB");
		cached = (!v || strncasecmp(v, "auto", 4) == 0) ? 1 : 0;
	}
	return cached;
}

// Pinning (default) keeps a stable resident subset across steps.  A cyclic weight
// sweep has zero reuse under LRU unless the pool holds the whole model, but a
// pinned prefix hits *every* step, so a partial pool still removes exactly that
// fraction of the per-step weight stream.  CCV_GEMM_INT8_CACHE_RESET=1 restores
// the old generational wipe for A/B.
static int _ccv_nnc_gemm_int8_cache_pin(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_CACHE_RESET");
		cached = (v && atoi(v) != 0) ? 0 : 1;
	}
	return cached;
}

static int _ccv_nnc_int8_cache_key_eq(const _ccv_nnc_int8_cache_entry_t* const e, const uintptr_t data, const size_t count, const int reserved, const size_t row_len, const int subtype, const int transpose_w)
{
	return e->valid && e->data == data && e->count == count && e->reserved == reserved &&
		e->row_len == row_len && e->subtype == subtype && e->transpose_w == transpose_w;
}

// Lookup: returns 1 and fills the output pointers on a hit.
static int _ccv_nnc_int8_cache_lookup(const uintptr_t data, const size_t count, const int reserved, const size_t row_len, const int subtype, const int transpose_w, void** const out_i8, void** const out_scale)
{
	if (_ccv_nnc_gemm_int8_cache_mb() <= 0 || _ccv_nnc_int8_cache_state.failed)
		return 0;
	for (int i = 0; i < _ccv_nnc_int8_cache_state.n; i++)
	{
		_ccv_nnc_int8_cache_entry_t* const e = _ccv_nnc_int8_cache_state.entries + i;
		if (_ccv_nnc_int8_cache_key_eq(e, data, count, reserved, row_len, subtype, transpose_w))
		{
			++_ccv_nnc_int8_cache_state.hits;
			*out_i8 = (void*)((unsigned char*)_ccv_nnc_int8_cache_state.buf + e->off);
			*out_scale = (void*)((unsigned char*)_ccv_nnc_int8_cache_state.buf + e->off + ((count + 15) & ~(size_t)15));
			return 1;
		}
	}
	++_ccv_nnc_int8_cache_state.misses;
	return 0;
}

static int _ccv_nnc_int8_cache_evicted = 0;

// Set once the pool has proven it cannot hit in this pipeline; stays set so the
// next sizing attempt cannot take the same memory back (see _reserve).
static int _ccv_nnc_int8_cache_zero_hit = 0;

// Streamed entries to observe before concluding the pool has a 0% hit rate: one
// full model sweep is ~2k entries on Qwen-Image, so 1024 is a half-sweep probe.
#define CCV_INT8_CACHE_ZERO_HIT_PROBE 1024

// Hand the decoded-weight pool back to the driver.  Registered with the residency
// guard, so this runs only when an allocation the graph actually needs would
// otherwise be refused: the pool is a speed cache, the activation is the request.
// need_bytes == 0 is the "what could you free?" query used for accounting and must
// not disturb residency.
static size_t _ccv_nnc_int8_cache_evict(size_t need_bytes)
{
	if (_ccv_nnc_int8_cache_state.buf == 0)
		return 0;
	const size_t held = _ccv_nnc_int8_cache_state.cap;
	if (need_bytes == 0)
		return held;
	// Weight pointers into this buffer may still be referenced by GEMMs queued on
	// other streams; the guard calls this right before an allocation, so draining is
	// the only safe order and this path is not on the per-step hot loop.
	cudaDeviceSynchronize();
	void* const buf = _ccv_nnc_int8_cache_state.buf;
	if (cudaFree(buf) != cudaSuccess)
	{
		cudaGetLastError();
		return 0;
	}
	_ccv_nnc_int8_cache_state.buf = 0;
	_ccv_nnc_int8_cache_state.cap = 0;
	_ccv_nnc_int8_cache_state.used = 0;
	_ccv_nnc_int8_cache_state.n = 0;
	// Not "failed": a later decode should get a chance at a smaller pool.  The
	// eviction count is what keeps that retry from taking the same bite again.
	_ccv_nnc_int8_cache_state.failed = 0;
	memset(_ccv_nnc_int8_cache_state.entries, 0, sizeof(_ccv_nnc_int8_cache_state.entries));
	++_ccv_nnc_int8_cache_evicted;
	fprintf(stderr, "[I8-EVICT] freed=%ldMB need=%ldMB evictions=%d (pool is reclaimable; next sizing drops to %d%%/%dMB margin)\n",
		(long)(held >> 20), (long)(need_bytes >> 20), _ccv_nnc_int8_cache_evicted,
		CCV_INT8_CACHE_EVICT_POOL_PCT, CCV_INT8_CACHE_EVICT_MARGIN_MB);
	fflush(stderr);
	return held;
}

// Reserve space for one decoded weight (INT8 payload + FP16 per-row scale).
// Returns 1 with the device pointers when the entry fits in the pool.
static int _ccv_nnc_int8_cache_reserve(const uintptr_t data, const size_t count, const int reserved, const size_t row_len, const int subtype, const int transpose_w, const size_t scale_rows, void** const out_i8, void** const out_scale)
{
	const int auto_size = _ccv_nnc_gemm_int8_cache_auto();
	const int mb = auto_size ? -1 : _ccv_nnc_gemm_int8_cache_mb();
	if (mb == 0 || _ccv_nnc_int8_cache_state.failed || _ccv_nnc_int8_cache_zero_hit)
		return 0;
	// Zero-hit self-disable.  The key includes the weight pointer, so a pipeline
	// that re-marshals weights every step (turbo i4x streams them from host through
	// a rotating buffer) can never hit the pinned prefix.  Measured on
	// 1024x1536/8 steps: hits=0, entries=63/1024, streamed=58055, i.e. 1.79 GB of
	// pool held for a 0% hit rate -- while the reference-image edit was already
	// sitting at free=0MB.  Probe once after a full sweep's worth of streaming and
	// hand the pool back.
	if (_ccv_nnc_int8_cache_state.hits == 0 &&
		_ccv_nnc_int8_cache_state.streamed_entries >= CCV_INT8_CACHE_ZERO_HIT_PROBE &&
		_ccv_nnc_int8_cache_state.buf != 0)
	{
		_ccv_nnc_int8_cache_zero_hit = 1;
		const size_t held = _ccv_nnc_int8_cache_state.cap;
		_ccv_nnc_int8_cache_evict(1);
		fprintf(stderr, "[I8-EVICT] zero-hit pool disabled: held=%ldMB after %d streamed entries with hits=0 (the key follows the weight pointer, which this pipeline rotates every step)\n",
			(long)(held >> 20), _ccv_nnc_int8_cache_state.streamed_entries);
		fflush(stderr);
		return 0;
	}
	const size_t payload = (count + 15) & ~(size_t)15;
	const size_t scale = ((scale_rows * sizeof(__half)) + 15) & ~(size_t)15;
	const size_t need = payload + scale;
	if (_ccv_nnc_int8_cache_state.buf == 0)
	{
		size_t cap;
		if (auto_size)
		{
			size_t free_mem = 0, total_mem = 0;
			if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess)
			{
				cudaGetLastError();
				_ccv_nnc_int8_cache_state.failed = 1;
				return 0;
			}
			const size_t margin = (size_t)(_ccv_nnc_int8_cache_evicted ?
				(CCV_INT8_CACHE_EVICT_MARGIN_MB + (CCV_INT8_CACHE_EVICT_MARGIN_MB >> 2)) : CCV_INT8_CACHE_AUTO_MARGIN_MB) << 20;
			cap = (free_mem > margin) ? ((free_mem - margin) & ~((size_t)63 << 20)) : 0;
			const int pct = _ccv_nnc_int8_cache_evicted ? CCV_INT8_CACHE_EVICT_POOL_PCT : CCV_INT8_CACHE_MAX_POOL_PCT;
			const size_t hard_cap = (total_mem / 100) * pct;
			if (cap > hard_cap)
				cap = hard_cap & ~((size_t)63 << 20);
			if (cap < ((size_t)256 << 20))
			{
				// Not enough headroom to be worth holding a partial model.  Leaving
				// the pool off costs a decode per step but never an OOM.
				_ccv_nnc_int8_cache_state.failed = 1;
				if (getenv("CCV_GEMM_INT8_DIAG"))
					fprintf(stderr, "[INT8-CACHE] auto: free=%zuMB < margin+256MB, cache off\n", free_mem >> 20);
				return 0;
			}
		} else
			cap = (size_t)mb << 20;
		if (cudaMalloc(&_ccv_nnc_int8_cache_state.buf, cap) != cudaSuccess)
		{
			cudaGetLastError();
			_ccv_nnc_int8_cache_state.failed = 1;
			if (getenv("CCV_GEMM_INT8_DIAG"))
				fprintf(stderr, "[INT8-CACHE] cudaMalloc(%zu MB) failed, cache disabled\n", cap >> 20);
			return 0;
		}
		_ccv_nnc_int8_cache_state.cap = cap;
		// From here on the pool is reclaimable: the residency guard will hand the
		// whole buffer back before it ever refuses an activation.
		ccv_nnc_vram_set_evict_hook(_ccv_nnc_int8_cache_evict);
		if (getenv("CCV_GEMM_INT8_DIAG"))
			fprintf(stderr, "[INT8-CACHE] pool %zu MB (%s)%s\n", cap >> 20, auto_size ? "auto" : "fixed",
				_ccv_nnc_gemm_int8_cache_pin() ? ", pinned prefix" : ", generational reset");
	}
	if (need > _ccv_nnc_int8_cache_state.cap)
		return 0;  // single tensor larger than the pool: stream it through scratch
	if (_ccv_nnc_int8_cache_state.used + need > _ccv_nnc_int8_cache_state.cap ||
		_ccv_nnc_int8_cache_state.n >= CCV_INT8_CACHE_MAX_ENTRIES)
	{
		// Pinned prefix: stop admitting, keep what already fits.  Those entries are
		// decoded once and then hit on every following step, so the per-step stream
		// shrinks by exactly the resident fraction.  Wiping instead would restart
		// the sweep from scratch and hit rate stays at zero for any partial pool.
		if (_ccv_nnc_gemm_int8_cache_pin())
		{
			_ccv_nnc_int8_cache_state.streamed += need;
			++_ccv_nnc_int8_cache_state.streamed_entries;
			return 0;
		}
		_ccv_nnc_int8_cache_state.used = 0;
		for (int i = 0; i < _ccv_nnc_int8_cache_state.n; i++)
			_ccv_nnc_int8_cache_state.entries[i].valid = 0;
		_ccv_nnc_int8_cache_state.n = 0;
	}
	_ccv_nnc_int8_cache_entry_t* const e = _ccv_nnc_int8_cache_state.entries + _ccv_nnc_int8_cache_state.n;
	*e = (_ccv_nnc_int8_cache_entry_t){
		.data = data, .count = count, .reserved = reserved, .row_len = row_len,
		.subtype = subtype, .transpose_w = transpose_w,
		.off = _ccv_nnc_int8_cache_state.used, .bytes = need, .valid = 0,
	};
	_ccv_nnc_int8_cache_state.used += need;
	++_ccv_nnc_int8_cache_state.n;
	*out_i8 = (void*)((unsigned char*)_ccv_nnc_int8_cache_state.buf + e->off);
	*out_scale = (void*)((unsigned char*)_ccv_nnc_int8_cache_state.buf + e->off + payload);
	return 1;
}

static void _ccv_nnc_int8_cache_commit(void)
{
	if (_ccv_nnc_int8_cache_state.n > 0)
		_ccv_nnc_int8_cache_state.entries[_ccv_nnc_int8_cache_state.n - 1].valid = 1;
}

// Dynamic fallback threshold on M:  the W8A8 path pays a fixed per-call cost
// (decode K*N weights, quantize M*K activations) that only amortizes once M is
// large enough; below it cuBLAS FP16 is strictly faster.  Kept env-tunable so it
// can be calibrated per checkpoint family.
// INT32 accumulator tile budget in MB: c_i32 is N*M*4 bytes (679 MB at
// 13824 tokens x N=12288) and only one N-slice has to be live at a time, so
// the GEMM is split along N and the epilogue consumes each slice in turn.
// 0 disables tiling (single monolithic accumulation).
static int _ccv_nnc_gemm_int8_c_tile_mb(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_C_TILE_MB");
		cached = v ? atoi(v) : 0;
		if (cached < 0)
			cached = 0;
	}
	return cached;
}

// Wall-clock attribution for the INT8 GEMM path: with CCV_GEMM_STATS=1 each
// fused GEMM + epilogue is bracketed by CUDA events and the accumulated time
// is printed periodically, so the step budget can be split between this path
// and everything else (attention, weight streaming, normalization).
static int _ccv_nnc_gemm_stats_on(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_STATS");
		cached = v ? (atoi(v) != 0) : 0;
	}
	return cached;
}

static cudaEvent_t _ccv_nnc_gemm_stats_ev[2] = { 0, 0 };
static double _ccv_nnc_gemm_stats_total_ms = 0;
static long _ccv_nnc_gemm_stats_calls = 0;
static long _ccv_nnc_gemm_stats_fp16_calls = 0;
static double _ccv_nnc_gemm_stats_fp16_deq_mb = 0;

static void _ccv_nnc_gemm_stats_begin(void)
{
	if (_ccv_nnc_gemm_stats_ev[0] == 0)
	{
		cudaEventCreate(&_ccv_nnc_gemm_stats_ev[0]);
		cudaEventCreate(&_ccv_nnc_gemm_stats_ev[1]);
	}
	cudaEventRecord(_ccv_nnc_gemm_stats_ev[0]);
}

static void _ccv_nnc_gemm_stats_end(const int b_rows, const int a_cols, const int b_cols, const int c_tile_n)
{
	float ms = 0;
	cudaEventRecord(_ccv_nnc_gemm_stats_ev[1]);
	cudaEventSynchronize(_ccv_nnc_gemm_stats_ev[1]);
	cudaEventElapsedTime(&ms, _ccv_nnc_gemm_stats_ev[0], _ccv_nnc_gemm_stats_ev[1]);
	_ccv_nnc_gemm_stats_total_ms += ms;
	++_ccv_nnc_gemm_stats_calls;
	if ((_ccv_nnc_gemm_stats_calls % 64) == 0)
		fprintf(stderr, "[GEMM-STATS] calls=%ld total=%.1fms avg=%.3fms last: M=%d K=%d N=%d tile=%d\n",
			_ccv_nnc_gemm_stats_calls, _ccv_nnc_gemm_stats_total_ms,
			_ccv_nnc_gemm_stats_total_ms / (double)_ccv_nnc_gemm_stats_calls, b_rows, a_cols, b_cols, c_tile_n);
}

static int _ccv_nnc_gemm_int8_min_m(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_MIN_M");
		cached = v ? atoi(v) : 8;
	}
	return cached;
}

// [rows, cols] -> [cols, rows] INT8 transpose for the W8A8 path.
//
// The palette decoder can only write the checkpoint's physical row-major layout,
// and the s8 tensor-op B operand needs the contraction dim contiguous, so a [K,N]
// weight has to be flipped into [N,K] before it can run at 128 TOPS.  The palette
// payload is read fully coalesced by the decoder; this pass is the only strided
// part and it runs once per weight (then the decoded cache keeps the result), so
// an unvectorized 32x32 shared-memory tile is enough: 65 MB per DiT layer moves at
// roughly L2 bandwidth, ~0.5 ms, versus a per-step DP4A demotion costing ~65 ms.
static __global__ void _ccv_nnc_gemm_i8_transpose_nk(const int8_t* const __restrict__ src, int8_t* const __restrict__ dst, const int rows, const int cols)
{
	__shared__ int8_t tile[32][33];
	const int x = (int)(blockIdx.x * 32 + threadIdx.x);
	const int y = (int)(blockIdx.y * 32 + threadIdx.y);
#pragma unroll
	for (int j = 0; j < 4; ++j)
	{
		const int yj = y + j * 8;
		if (x < cols && yj < rows)
			tile[threadIdx.y + j * 8][threadIdx.x] = src[(size_t)yj * (size_t)cols + (size_t)x];
	}
	__syncthreads();
	// Transposed write: dst[cols][rows], so the block's row axis is src's column
	// axis.  Banking is why the tile carries the 33-byte pad.
#pragma unroll
	for (int j = 0; j < 4; ++j)
	{
		const int yd = (int)(blockIdx.x * 32 + threadIdx.y + j * 8);
		const int xd = (int)(blockIdx.y * 32 + threadIdx.x);
		if (yd < cols && xd < rows)
			dst[(size_t)yd * (size_t)rows + (size_t)xd] = tile[threadIdx.x][threadIdx.y + j * 8];
	}
}

// Pass 1: per-row max |activation| (float bits are monotonically ordered for
// non-negative floats, so atomicMax on __float_as_int(fabsf(v)) works, init 0).
static __global__ void _ccv_nnc_gemm_i8_rowmax(const half* const __restrict__ a, const int rows, const int cols, int* const __restrict__ row_max_bits)
{
	CUDA_1D_KERNEL_LOOP(k, (size_t)rows * cols)
		atomicMax(&row_max_bits[k / cols], __float_as_int(fabsf(__half2float(a[k]))));
}

// Pass 2: write INT8 activations (symmetric quantization to [-127, 127]) plus a
// per-row FP16 scale.
static __global__ void _ccv_nnc_gemm_i8_rowwrite(const half* const __restrict__ a, const int rows, const int cols, const int* const __restrict__ row_max_bits, int8_t* const __restrict__ a_q, __half* const __restrict__ a_scale)
{
	CUDA_1D_KERNEL_LOOP(k, (size_t)rows * cols)
	{
		const int row = k / cols;
		const float m = __int_as_float(row_max_bits[row]);
		const float inv = m > 0.f ? (127.f / m) : 1.f;
		a_q[k] = (int8_t)__float2int_rn(__half2float(a[k]) * inv);
		if (k % cols == 0)
			a_scale[row] = __float2half(m > 0.f ? (m * (1.f / 127.f)) : 1.f);
	}
}

// Epilogue: out[j][i] = C_int32[j][i] * a_scale[j] * w_scale[i] (+ bias[i]),
// where j indexes activation rows and i indexes output features (cols).
static __global__ void _ccv_nnc_gemm_i8_epilogue(const int* const __restrict__ c_i32, const __half* const __restrict__ a_scale, const __half* const __restrict__ w_scale, const __half* const __restrict__ bias, const int rows, const int cols, const int out_cols, __half* const __restrict__ out)
{
	CUDA_1D_KERNEL_LOOP(o, (size_t)rows * cols)
	{
		const int j = o / cols;
		const int i = o % cols;
		float v = (float)c_i32[o] * __half2float(a_scale[j]) * __half2float(w_scale[i]);
		if (bias)
			v += __half2float(bias[i]);
		out[(size_t)j * (size_t)out_cols + i] = __float2half(v);
	}
}

// Vectorized pass 1 (cols % 256 == 0, 16-byte aligned): one warp reduces 256
// contiguous halves (8 halves / 16 B per lane) and issues a single atomicMax per
// chunk instead of one per element.  On SM75 the scalar version was ~4096
// contended atomics per row, which dominated the W8A8 path for M > 1k.
static __global__ void _ccv_nnc_gemm_i8_rowmax_v(const __half* const __restrict__ a, const int rows, const int cols, int* const __restrict__ row_max_bits)
{
	const int lane = (int)(threadIdx.x & 31);
	const int warps = (int)(blockDim.x >> 5);
	const int chunks_per_row = cols >> 8;
	const size_t chunks = (size_t)rows * chunks_per_row;
	for (size_t c = (size_t)blockIdx.x * warps + (threadIdx.x >> 5); c < chunks; c += (size_t)gridDim.x * warps)
	{
		const int row = (int)(c / chunks_per_row);
		const __half* const p = a + (size_t)row * (size_t)cols + (size_t)(c % chunks_per_row) * 256 + lane * 8;
		const uint4 raw = *(const uint4*)p;
		const __half2 h0 = *(__half2*)&raw.x;
		const __half2 h1 = *(__half2*)&raw.y;
		const __half2 h2 = *(__half2*)&raw.z;
		const __half2 h3 = *(__half2*)&raw.w;
		float a0 = fabsf(__half2float(__low2half(h0))), a1 = fabsf(__half2float(__high2half(h0)));
		float a2 = fabsf(__half2float(__low2half(h1))), a3 = fabsf(__half2float(__high2half(h1)));
		float a4 = fabsf(__half2float(__low2half(h2))), a5 = fabsf(__half2float(__high2half(h2)));
		float a6 = fabsf(__half2float(__low2half(h3))), a7 = fabsf(__half2float(__high2half(h3)));
		int m = __float_as_int(fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7))));
		#pragma unroll
		for (int off = 16; off; off >>= 1)
			m = max(m, __shfl_down_sync(0xffffffff, m, off));
		if (lane == 0 && m > 0)
			atomicMax(&row_max_bits[row], m);
	}
}

// Vectorized pass 2 counterpart: 8 halves in, 8 INT8 out (one 16 B load and one
// 8 B store per lane), scale written once per row by chunk 0.
static __global__ void _ccv_nnc_gemm_i8_rowwrite_v(const __half* const __restrict__ a, const int rows, const int cols, const int* const __restrict__ row_max_bits, int8_t* const __restrict__ a_q, __half* const __restrict__ a_scale)
{
	const int lane = (int)(threadIdx.x & 31);
	const int warps = (int)(blockDim.x >> 5);
	const int chunks_per_row = cols >> 8;
	const size_t chunks = (size_t)rows * chunks_per_row;
	for (size_t c = (size_t)blockIdx.x * warps + (threadIdx.x >> 5); c < chunks; c += (size_t)gridDim.x * warps)
	{
		const int row = (int)(c / chunks_per_row);
		const float m = __int_as_float(row_max_bits[row]);
		const float inv = m > 0.f ? (127.f / m) : 1.f;
		const size_t off = (size_t)row * (size_t)cols + (size_t)(c % chunks_per_row) * 256 + (size_t)lane * 8;
		const uint4 raw = *(const uint4*)(a + off);
		const __half2 h0 = *(__half2*)&raw.x, h1 = *(__half2*)&raw.y, h2 = *(__half2*)&raw.z, h3 = *(__half2*)&raw.w;
		char o[8];
		float v;
		v = __half2float(__low2half(h0));  o[0] = (char)__float2int_rn(v * inv);
		v = __half2float(__high2half(h0)); o[1] = (char)__float2int_rn(v * inv);
		v = __half2float(__low2half(h1));  o[2] = (char)__float2int_rn(v * inv);
		v = __half2float(__high2half(h1)); o[3] = (char)__float2int_rn(v * inv);
		v = __half2float(__low2half(h2));  o[4] = (char)__float2int_rn(v * inv);
		v = __half2float(__high2half(h2)); o[5] = (char)__float2int_rn(v * inv);
		v = __half2float(__low2half(h3));  o[6] = (char)__float2int_rn(v * inv);
		v = __half2float(__high2half(h3)); o[7] = (char)__float2int_rn(v * inv);
		*(long long*)(a_q + off) = *(const long long*)o;
		if (lane == 0 && c % chunks_per_row == 0)
			a_scale[row] = __float2half(m > 0.f ? (m * (1.f / 127.f)) : 1.f);
	}
}

// Vectorized epilogue (cols % 8 == 0): 8 INT32 in (2 x 16 B) and 8 halves out
// (1 x 16 B) per thread, so the M*N traffic is full-width instead of scalar.
static __global__ void _ccv_nnc_gemm_i8_epilogue_v(const int* const __restrict__ c_i32, const __half* const __restrict__ a_scale, const __half* const __restrict__ w_scale, const __half* const __restrict__ bias, const int rows, const int cols, const int out_cols, __half* const __restrict__ out)
{
	const int chunks_per_row = cols >> 3;
	const size_t chunks = (size_t)rows * chunks_per_row;
	for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x; c < chunks; c += (size_t)gridDim.x * blockDim.x)
	{
		const int row = (int)(c / chunks_per_row);
		const int col0 = (int)(c % chunks_per_row) * 8;
		const int* const ci = c_i32 + (size_t)row * (size_t)cols + col0;
		const uint4 r0 = *(const uint4*)ci;
		const uint4 r1 = *(const uint4*)(ci + 4);
		const __half* const w = w_scale + col0;
		const uint4 ws = *(const uint4*)w;
		const float as = __half2float(a_scale[row]);
		const __half2 w0 = *(__half2*)&ws.x, w1 = *(__half2*)&ws.y, w2 = *(__half2*)&ws.z, w3 = *(__half2*)&ws.w;
		__half2 o[4];
		float s0 = as * __half2float(__low2half(w0)), s1 = as * __half2float(__high2half(w0));
		float s2 = as * __half2float(__low2half(w1)), s3 = as * __half2float(__high2half(w1));
		float s4 = as * __half2float(__low2half(w2)), s5 = as * __half2float(__high2half(w2));
		float s6 = as * __half2float(__low2half(w3)), s7 = as * __half2float(__high2half(w3));
		o[0] = __floats2half2_rn((float)(int)r0.x * s0, (float)(int)r0.y * s1);
		o[1] = __floats2half2_rn((float)(int)r0.z * s2, (float)(int)r0.w * s3);
		o[2] = __floats2half2_rn((float)(int)r1.x * s4, (float)(int)r1.y * s5);
		o[3] = __floats2half2_rn((float)(int)r1.z * s6, (float)(int)r1.w * s7);
		if (bias)
		{
			const uint4 bs = *(const uint4*)(bias + col0);
			const __half2 b0 = *(__half2*)&bs.x, b1 = *(__half2*)&bs.y, b2 = *(__half2*)&bs.z, b3 = *(__half2*)&bs.w;
			o[0] = __hadd2(o[0], b0);
			o[1] = __hadd2(o[1], b1);
			o[2] = __hadd2(o[2], b2);
			o[3] = __hadd2(o[3], b3);
		}
		__half2* const dst = (__half2*)(out + (size_t)row * (size_t)out_cols + col0);
		dst[0] = o[0]; dst[1] = o[1]; dst[2] = o[2]; dst[3] = o[3];
	}
}

// ---------------------------------------------------------------------------
// CUTLASS s8 tensor-op GEMM (Turing / SM75).
//
// cuBLAS's INT8 path on this part dispatches the legacy integer kernel
//   cutlass1x::gemm::IgemmTraits<RowMajor, RowMajor, Shape<128,32,32>,
//     int, FragmentMultiplyAdd<int,int,true>>
// i.e. the CUDA-core DP4A path, and tops out at ~43 TOPS.  The tensor-op s8
// kernel reaches ~128 TOPS on the same shapes (2.9x).  Results stay bit
// identical to CUBLAS_COMPUTE_32I: the accumulator is int32, integer addition
// is exact in any order, and the magnitudes here (<= 127*127*12288 ~ 2.0e8)
// never reach the saturating range.
//
// Enable with CCV_GEMM_INT8_IMPL=cutlass (default) or =cublas to force the
// legacy path back.
#if defined(HAVE_CUDA_SM75) || defined(HAVE_CUDA_SM80)
#include "cutlass/gemm/device/gemm.h"
#define CCV_GEMM_HAS_CUTLASS 1
#endif

#ifndef CCV_CUTLASS_I8_STAGES
#define CCV_CUTLASS_I8_STAGES 2
#endif
#if CCV_CUTLASS_I8_STAGES < 2 || CCV_CUTLASS_I8_STAGES > 4
#error "CCV_CUTLASS_I8_STAGES must be 2, 3 or 4"
#endif

#ifdef CCV_GEMM_HAS_CUTLASS
// Pipeline depth of the s8 tensor-op GEMM.
//
// The 128x128x64 CTA tile costs 16 KB of shared memory per stage on sm75
// (A 128x64 int8 = 8 KB, B 64x128 int8 = 8 KB), so the CTA fits
//   2 stages = 32 KB   (the historical default, half of the SM's 64 KB)
//   3 stages = 48 KB   (fits the 48 KB non-opt-in shared-memory limit)
//   4 stages = 64 KB   (needs the 64 KB opt-in carve-out on sm75)
// A deeper K pipeline removes the "wait for the smem fill before the next MMA
// group" bubble that the 2-stage ring forces on every 64-element K slice.
//
// Build-time only, defaults to the shipped value so an unmodified build is
// byte-for-byte the same kernel:  make ... CCV_CUTLASS_I8_STAGES=3
#define CCV_CUTLASS_I8_GEMM_T(BLAYOUT, STAGES) \
	cutlass::gemm::device::Gemm<int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::BLAYOUT, int32_t, cutlass::layout::RowMajor, int32_t, \
		cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75, \
		cutlass::gemm::GemmShape<128, 128, 64>, \
		cutlass::gemm::GemmShape<64, 64, 64>, \
		cutlass::gemm::GemmShape<8, 8, 16>, \
		cutlass::epilogue::thread::LinearCombination<int32_t, 1, int32_t, int32_t>, \
		cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, STAGES>
// s8 tensor-op on SM75 only has the B-column-major (NT) layout instantiated: the
// B-row-major (NN) tile iterator would need an 8-bit ldmatrix.trans, which does
// not exist before sm80, so [K,N] weights cannot be fed to the tensor core
// directly.  They are instead transposed once into [N,K] at decode time
// (CCV_GEMM_INT8_NN_TRANSPOSE, default on) so this single instantiation serves
// the whole chain at 128 TOPS.
typedef CCV_CUTLASS_I8_GEMM_T(ColumnMajor, CCV_CUTLASS_I8_STAGES) _ccv_nnc_cutlass_i8_nt_t;
#endif

// ---------------------------------------------------------------------------
// INT8 GEMM dispatch accounting.
//
// The 8-step DiT loop has been observed alternating between ~0.18 s and ~1.2 s
// per step at an identical token count, i.e. ~128 vs ~19 effective TFLOPS.  The
// 128/19 = 6.8 ratio is exactly "CUTLASS s8 engaged" vs "cuBLAS Igemm engaged",
// so the per-step cost is governed by *which* path each of the ~224 GEMMs lands
// on, not by any single kernel.  These counters make that visible without a
// profiler, because every rejection is classified instead of being silently
// folded into one "not eligible" boolean.
//
//   CCV_GEMM_INT8_STATS=N   cumulative summary every N GEMM calls
//                           (unset = off; 256 is a good value, one DiT step at
//                           512x768 is ~224 calls)
//
// One line per print, so it reads as a per-step dispatch fingerprint:
//   [I8-DISPATCH] calls=448 gate_off=0 gate_rej=0 cut_ok=436 cut_kmajor=12 ...
// ---------------------------------------------------------------------------
typedef struct {
	long calls;			/* every GEMM that reached the INT8 gate */
	long gate_off;			/* weight not an INT8/8I-ROWWISE_X source */
	long gate_rej;			/* INT8 source but some gate condition failed */
	long gate_rej_types;		/* not fp16 in / fp16 out */
	long gate_rej_subtype;		/* palette subtype outside the whitelist */
	long gate_rej_layout;		/* transpose_a / batching / accumulate / non-contiguous */
	long gate_rej_align;		/* a_cols%4 or b_cols%4 */
	long gate_rej_smallm;		/* b_rows < min_m */
	long gate_rej_smalltile;	/* a_cols * w_cols < min_tile */
	long cut_ok;			/* CUTLASS s8 tensor-op ran */
	long cut_not_eligible;		/* never reached the CUTLASS gate (tiled / transpose_a / M<128 / forced cublas) */
	long cut_kmajor;		/* declined: [K,N] weight layout */
	long cut_align;			/* declined: M/N/K alignment */
	long cut_canimpl;		/* declined: can_implement() */
	long cut_ws;			/* declined: non-zero workspace */
	long cut_init;			/* declined: initialize() */
	long cut_run;			/* declined: run() */
	long cublas_fallback;		/* cutlass declined, cuBLAS 32I took it */
	long skipped_by_mask;		/* CCV_GEMM_INT8_SKIP bit 8 */
	long nn_flip;			/* [K,N] weight transposed into [N,K] before the GEMM */
	long pad_m;			/* activation zero-padded up to 128 rows */
} _ccv_nnc_gemm_i8_stats_t;

static _ccv_nnc_gemm_i8_stats_t s_i8_stats;
static int s_i8_stats_every = -1;

static int _ccv_nnc_gemm_i8_stats_every(void)
{
	if (s_i8_stats_every < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_STATS");
		s_i8_stats_every = v ? atoi(v) : 0;
	}
	return s_i8_stats_every;
}

// Called once per GEMM at the end of dispatch accounting.  Prints cumulatively
// so a long-running server still shows totals on its last line.
static void _ccv_nnc_gemm_i8_stats_report(const int every, const int force)
{
	if (!force && !every)
		return;
	if (!force && (s_i8_stats.calls % every) != 0)
		return;
	fprintf(stderr, "[I8-DISPATCH] calls=%ld gate_off=%ld gate_rej=%ld (types=%ld subtype=%ld layout=%ld align=%ld smallm=%ld smalltile=%ld) "
		"cut_ok=%ld cut_not_eligible=%ld cut_declined=%ld (kmajor=%ld align=%ld canimpl=%ld ws=%ld init=%ld run=%ld) cublas=%ld skip_mask=%ld nn_flip=%ld pad_m=%ld stages=%d\n",
		s_i8_stats.calls, s_i8_stats.gate_off, s_i8_stats.gate_rej,
		s_i8_stats.gate_rej_types, s_i8_stats.gate_rej_subtype, s_i8_stats.gate_rej_layout,
		s_i8_stats.gate_rej_align, s_i8_stats.gate_rej_smallm, s_i8_stats.gate_rej_smalltile,
		s_i8_stats.cut_ok, s_i8_stats.cut_not_eligible,
		s_i8_stats.cut_kmajor + s_i8_stats.cut_align + s_i8_stats.cut_canimpl + s_i8_stats.cut_ws + s_i8_stats.cut_init + s_i8_stats.cut_run,
		s_i8_stats.cut_kmajor, s_i8_stats.cut_align, s_i8_stats.cut_canimpl,
		s_i8_stats.cut_ws, s_i8_stats.cut_init, s_i8_stats.cut_run,
		s_i8_stats.cublas_fallback, s_i8_stats.skipped_by_mask,
		s_i8_stats.nn_flip, s_i8_stats.pad_m,
		(int)CCV_CUTLASS_I8_STAGES);
	// Residency of the decoded-weight pool decides how many weight bytes every
	// step has to re-decode (pin=1 keeps a fixed resident prefix, str= are the
	// entries that did not fit and stream through scratch on every step).
	fprintf(stderr, "[I8-RESIDENT] pin=%d pool=%zuMB resident=%zuMB entries=%d/%d hits=%ld streamed=%ld entries_miss=%d reclaimable=1 evictions=%d\n",
		_ccv_nnc_gemm_int8_cache_pin(), _ccv_nnc_int8_cache_state.cap >> 20, _ccv_nnc_int8_cache_state.used >> 20,
		_ccv_nnc_int8_cache_state.n, (int)CCV_INT8_CACHE_MAX_ENTRIES,
		_ccv_nnc_int8_cache_state.hits, _ccv_nnc_int8_cache_state.streamed >> 20,
		_ccv_nnc_int8_cache_state.streamed_entries, _ccv_nnc_int8_cache_evicted);
	fflush(stderr);
}

static int _ccv_nnc_gemm_int8_impl(void)
{
	static int s_impl = -1;
	if (s_impl < 0)
	{
		const char* const v = getenv("CCV_GEMM_INT8_IMPL");
		s_impl = (v && strncasecmp(v, "cublas", 6) == 0) ? 0 : 1;
	}
	return s_impl;
}

// C[M,N] = A[M,K] * W, with W either [K,N] row-major (w_k_major) or [N,K] row-major
// (i.e. K x N column-major).  Returns 0 when the shape/layout is not servable by
// this instantiation, so the caller can fall back to cuBLAS.
static int _ccv_nnc_gemm_i8_cutlass(const int8_t* const a, const int8_t* const w, int* const c,
	const int M, const int N, const int K, const int w_k_major, const int apply, cudaStream_t stream)
{
#ifdef CCV_GEMM_HAS_CUTLASS
	if (!apply)
		return 0;
	// s8 tensor-op alignment: K along the contraction must be a multiple of 16,
	// and every operand's trailing dimension has to be 16-byte aligned.
	if ((M % 8) != 0 || (N % 8) != 0 || (K % 16) != 0)
	{
		++s_i8_stats.cut_align;
		return 0;
	}
	if (w_k_major ? ((N % 16) != 0) : ((K % 16) != 0))
	{
		++s_i8_stats.cut_align;
		return 0;
	}
	static int s_reported = 0;
	int ok = 0;
	if (w_k_major)
	{
		// [K,N] weights: this instantiation only carries the B-column-major (NT)
		// tile iterator.  Every hit here is a GEMM demoted from 128 TOPS to the
		// ~45 TOPS cuBLAS Igemm/DP4A path, so count them separately.
		++s_i8_stats.cut_kmajor;
		return 0;
	}
	{
		static _ccv_nnc_cutlass_i8_nt_t s_gemm;
		_ccv_nnc_cutlass_i8_nt_t::Arguments args({M, N, K}, {a, K}, {w, K}, {c, N}, {c, N}, {1, 0});
		const cutlass::Status st = s_gemm.can_implement(args);
		if (st != cutlass::Status::kSuccess)
		{
			++s_i8_stats.cut_canimpl;
			if (!s_reported)
			{
				s_reported = 1;
				fprintf(stderr, "[CUTLASS-I8] can_implement failed (%d %s) M=%d N=%d K=%d ldb=K stages=%d\n", (int)st, cutlassGetStatusString(st), M, N, K, (int)CCV_CUTLASS_I8_STAGES);
			}
			return 0;
		}
		if (s_gemm.get_workspace_size(args) != 0)
		{
			++s_i8_stats.cut_ws;
			if (!s_reported)
			{
				s_reported = 1;
				fprintf(stderr, "[CUTLASS-I8] needs workspace %zu, M=%d N=%d K=%d\n", s_gemm.get_workspace_size(args), M, N, K);
			}
			return 0;
		}
		if (s_gemm.initialize(args, nullptr, stream) != cutlass::Status::kSuccess)
		{
			++s_i8_stats.cut_init;
			return 0;
		}
		ok = (s_gemm.run(stream) == cutlass::Status::kSuccess);
		if (!ok)
			++s_i8_stats.cut_run;
		static long s_cut_ok = 0;
		if (ok && !s_reported)
		{
			s_reported = 1;
			fprintf(stderr, "[CUTLASS-I8] engaged (M=%d N=%d K=%d stages=%d smem_per_stage=16KB)\n", M, N, K, (int)CCV_CUTLASS_I8_STAGES);
		}
		if (ok)
		{
			++s_cut_ok;
			++s_i8_stats.cut_ok;
		}
	}
	return ok;
#else
	(void)a; (void)w; (void)c; (void)M; (void)N; (void)K; (void)w_k_major; (void)apply; (void)stream;
	return 0;
#endif
}

static inline void _ccv_nnc_gbmm_and_bias(cublasHandle_t cublas, const void* const ones, const unsigned char* const a, const int a_datatype, const int a_nd, const int* const adim, const int* const astride, const unsigned char* const w, const int w_datatype, const int w_nd, const int* const wdim, const int* const wstride, unsigned char* const bias, const int bias_datatype, const int bias_nd, const int* const biasdim, const int* const biasstride, unsigned char* const b, const int b_datatype, const int b_nd, const int* const bdim, const int* const bstride, const int b_batch_size, const cublasOperation_t transa, const cublasOperation_t transb, const int lda_inc, const int ldb_inc, const int a_batch_inc, const int w_batch_inc, const int bias_batch_inc, const int b_batch_inc, const int b_rows, const int b_cols, const int a_cols, const int bias_rows_inc, const int b_rows_inc, const int reduced_precision)
{
	static const half one_f16 = 1;
	static const float one_f32 = 1;
	static const double one_f64 = 1;
	static const double zero_f64 = 0;
	const void* zero = &zero_f64;
	const void* one;
	switch (ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision))
	{
		case CUBLAS_COMPUTE_16F:
			one = &one_f16;
			break;
		case CUBLAS_COMPUTE_32F:
		case CUBLAS_COMPUTE_32F_FAST_TF32:
			one = &one_f32;
			break;
		case CUBLAS_COMPUTE_64F:
			one = &one_f64;
			break;
		default:
			assert(0);
	}
	if (b_nd <= 3)
	{
		if (b_batch_size == 1)
		{
			CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, b_cols, b_rows, 1, one, bias, ccv_nnc_cuda_datatype(bias_datatype), bias_rows_inc, ones, ccv_nnc_cuda_datatype(b_datatype), 1, zero, b, ccv_nnc_cuda_datatype(b_datatype), b_rows_inc, ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, transb, b_cols, b_rows, a_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, one, b, ccv_nnc_cuda_datatype(b_datatype), b_rows_inc, ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
		} else {
			CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, b_cols, b_rows, 1, one, bias, ccv_nnc_cuda_datatype(bias_datatype), bias_rows_inc, bias_batch_inc, ones, ccv_nnc_cuda_datatype(b_datatype), 1, 0, zero, b, ccv_nnc_cuda_datatype(b_datatype), b_rows_inc, b_batch_inc, b_batch_size, ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, transa, transb, b_cols, b_rows, a_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, w_batch_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, a_batch_inc, one, b, ccv_nnc_cuda_datatype(b_datatype), b_rows_inc, b_batch_inc, b_batch_size, ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
		}
		return;
	}
	int i;
	const int dim = bdim[0];
	if (a_nd > 3)
		{ assert(adim[0] == 1 || dim == adim[0]); }
	if (w_nd > 3)
		{ assert(wdim[0] == 1 || dim == wdim[0]); }
	if (bias_nd > 3)
		{ assert(biasdim[0] == 1 || dim == biasdim[0]); }
	for (i = 0; i < dim; i++)
	{
		_ccv_nnc_gbmm_and_bias(cublas, ones,
			(a_nd > 3 && adim[0] > 1) ? a + CCV_GET_DATA_TYPE_SIZE(a_datatype) * i * astride[0] : a, a_datatype, a_nd > 3 ? a_nd - 1 : a_nd, a_nd > 3 ? adim + 1 : adim, a_nd > 3 ? astride + 1 : astride,
			(w_nd > 3 && wdim[0] > 1) ? w + CCV_GET_DATA_TYPE_SIZE(w_datatype) * i * wstride[0] : w, w_datatype, w_nd > 3 ? w_nd - 1 : w_nd, w_nd > 3 ? wdim + 1 : wdim, w_nd > 3 ? wstride + 1 : wstride,
			bias_nd > 3 ? bias + CCV_GET_DATA_TYPE_SIZE(bias_datatype) * i * biasstride[0] : bias, bias_datatype, bias_nd > 3 ? bias_nd - 1 : bias_nd, bias_nd > 3 ? biasdim + 1 : biasdim, bias_nd > 3 ? biasstride + 1 : biasstride,
			b + CCV_GET_DATA_TYPE_SIZE(b_datatype) * i * bstride[0], b_datatype, b_nd - 1, bdim + 1, bstride + 1, b_batch_size, transa, transb, lda_inc, ldb_inc, a_batch_inc, w_batch_inc, bias_batch_inc, b_batch_inc, b_rows, b_cols, a_cols, bias_rows_inc, b_rows_inc, reduced_precision);
	}
}

static inline void _ccv_nnc_gbmm(cublasHandle_t cublas, const unsigned char* const a, const int a_datatype, const int a_nd, const int* const adim, const int* const astride, const unsigned char* const w, const int w_datatype, const int w_nd, const int* const wdim, const int* const wstride, unsigned char* const b, const int b_datatype, const int b_nd, const int* const bdim, const int* const bstride, const int b_batch_size, const cublasOperation_t transa, const cublasOperation_t transb, const int lda_inc, const int ldb_inc, const int a_batch_inc, const int w_batch_inc, const int b_batch_inc, const int b_rows, const int b_cols, const int a_cols, const int b_rows_inc, int reduced_precision)
{
	static const half one_f16 = 1;
	static const float one_f32 = 1;
	static const double one_f64 = 1;
	static const double zero_f64 = 0;
	const void* zero = &zero_f64;
	const void* one;
	switch (ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision))
	{
		case CUBLAS_COMPUTE_16F:
			one = &one_f16;
			break;
		case CUBLAS_COMPUTE_32F:
		case CUBLAS_COMPUTE_32F_FAST_TF32:
			one = &one_f32;
			break;
		case CUBLAS_COMPUTE_64F:
			one = &one_f64;
			break;
		default:
			assert(0);
	}
	if (b_nd <= 3)
	{
		if (b_batch_size == 1)
		{
			CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, transb, b_cols, b_rows, a_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, zero, b, ccv_nnc_cuda_datatype(b_datatype), b_rows_inc, ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
		} else {
			CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, transa, transb, b_cols, b_rows, a_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, w_batch_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, a_batch_inc, zero, b, ccv_nnc_cuda_datatype(b_datatype), b_rows_inc, b_batch_inc, b_batch_size, ccv_nnc_cuda_compute_datatype(b_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
		}
		return;
	}
	int i;
	const int dim = bdim[0];
	if (a_nd > 3)
		{ assert(adim[0] == 1 || dim == adim[0]); }
	if (w_nd > 3)
		{ assert(wdim[0] == 1 || dim == wdim[0]); }
	for (i = 0; i < dim; i++)
	{
		_ccv_nnc_gbmm(cublas,
			(a_nd > 3 && adim[0] > 1) ? a + CCV_GET_DATA_TYPE_SIZE(a_datatype) * i * astride[0] : a, a_datatype, a_nd > 3 ? a_nd - 1 : a_nd, a_nd > 3 ? adim + 1 : adim, a_nd > 3 ? astride + 1 : astride,
			(w_nd > 3 && wdim[0] > 1) ? w + CCV_GET_DATA_TYPE_SIZE(w_datatype) * i * wstride[0] : w, w_datatype, w_nd > 3 ? w_nd - 1 : w_nd, w_nd > 3 ? wdim + 1 : wdim, w_nd > 3 ? wstride + 1 : wstride,
			b + CCV_GET_DATA_TYPE_SIZE(b_datatype) * i * bstride[0], b_datatype, b_nd - 1, bdim + 1, bstride + 1, b_batch_size, transa, transb, lda_inc, ldb_inc, a_batch_inc, w_batch_inc, b_batch_inc, b_rows, b_cols, a_cols, b_rows_inc, reduced_precision);
	}
}

static int _ccv_nnc_gemm_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2);
	const ccv_nnc_tensor_view_t* a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* w = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* bias = input_size > 2 ? (const ccv_nnc_tensor_view_t*)inputs[2] : 0;
	assert(output_size == 1);
	ccv_nnc_tensor_view_t* b = (ccv_nnc_tensor_view_t*)outputs[0];
	assert(!bias || (bias->info.dim[1] == 0 || bias->info.dim[2] == 0 || bias->info.dim[3] == 0)); // It is a 1-d array
	int a_batch_size, a_rows, a_cols, a_batch_inc, a_rows_inc, a_cols_inc;
	int w_batch_size, w_rows, w_cols, w_batch_inc, w_rows_inc, w_cols_inc;
	int b_batch_size, b_rows, b_cols, b_batch_inc, b_rows_inc, b_cols_inc;
	const static int no_transpose[2] = {};
	ccv_nnc_tensor_get_matrix_params(a->info, CCV_IS_TENSOR_VIEW(a) ? a->stride : 0, a->info.dim, cmd.info.blas.transpose_a, &a_batch_size, &a_rows, &a_cols, &a_batch_inc, &a_rows_inc, &a_cols_inc);
	ccv_nnc_tensor_get_matrix_params(w->info, CCV_IS_TENSOR_VIEW(w) ? w->stride : 0, w->info.dim, cmd.info.blas.transpose_b, &w_batch_size, &w_rows, &w_cols, &w_batch_inc, &w_rows_inc, &w_cols_inc);
	ccv_nnc_tensor_get_matrix_params(b->info, CCV_IS_TENSOR_VIEW(b) ? b->stride : 0, b->info.dim, no_transpose, &b_batch_size, &b_rows, &b_cols, &b_batch_inc, &b_rows_inc, &b_cols_inc);
	assert(a_batch_size == b_batch_size);
	assert(a_batch_size == b_batch_size || a_batch_size == 1);
	if (a_batch_size == 1 && b_batch_size > 1)
		a_batch_inc = 0;
	assert(w_batch_size == a_batch_size || w_batch_size == 1);
	if (w_batch_size == 1 && b_batch_size > 1)
		w_batch_inc = 0;
	assert(a_rows == b_rows);
	assert(a_cols == w_rows);
	assert(w_cols == b_cols);
	const int transpose_a = ccv_nnc_is_matrix_transpose(a->info, cmd.info.blas.transpose_a);
	const int transpose_w = ccv_nnc_is_matrix_transpose(w->info, cmd.info.blas.transpose_b);

	int astride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
	int wstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
	int bstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
	const int* astride;
	if (CCV_IS_TENSOR_VIEW(a))
		astride = a->stride;
	else {
		ccv_nnc_tensor_get_stride(a->info.dim, astride_from_dim);
		astride = astride_from_dim;
	}
	const int* wstride;
	if (CCV_IS_TENSOR_VIEW(w))
		wstride = w->stride;
	else {
		ccv_nnc_tensor_get_stride(w->info.dim, wstride_from_dim);
		wstride = wstride_from_dim;
	}
	const int* bstride;
	if (CCV_IS_TENSOR_VIEW(b))
		bstride = b->stride;
	else {
		ccv_nnc_tensor_get_stride(b->info.dim, bstride_from_dim);
		bstride = bstride_from_dim;
	}
	ccv_nnc_tensor_prefetch_async((ccv_nnc_tensor_t*)a, stream_context);
	ccv_nnc_tensor_prefetch_async((ccv_nnc_tensor_t*)w, stream_context);
	if (bias)
		ccv_nnc_tensor_prefetch_async((ccv_nnc_tensor_t*)bias, stream_context);
	const cublasOperation_t transa = transpose_w ? CUBLAS_OP_T : CUBLAS_OP_N;
	const cublasOperation_t transb = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
	const int lda_inc = transpose_w ? w_cols_inc : w_rows_inc;
	const int ldb_inc = transpose_a ? a_cols_inc : a_rows_inc;
	size_t a_data_size = 0;
	int a_datatype = a->info.datatype;
	if (CCV_GET_DATA_TYPE(a->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t a_params = a->info;
		a_datatype = (a_params.datatype & 0xff) << 12;
		a_data_size = ccv_nnc_compat_qx_dense_data_size(a_params);
	}
	const int is_downcast = ((cmd.info.blas.flags & CCV_NNC_GEMM_16F) && a_datatype == CCV_16F);
	size_t w_data_size = 0;
	int w_datatype = w->info.datatype;
	if (CCV_GET_DATA_TYPE(w->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t w_params = w->info;
		w_datatype = (w_params.datatype & 0xff) << 12;
		w_data_size = ccv_nnc_compat_qx_dense_data_size(w_params);
	}
	const size_t cublas_size = ccv_nnc_cublas_workspace_size_in_bytes(inputs, input_size, outputs, output_size);
	// W8A8 INT8 GEMM path (opt-in, experimental): contiguous FP16 activation /
	// output, q6p/q8p palette weight, large enough GEMM, and none of the
	// transpose / batch / accumulate / downcast complications.  The dense weight
	// is [out, in] row-major, so output features run along rows regardless of
	// the GEMM's internal transpose flag.
	const int w_subtype = CCV_GET_DATA_TYPE(w->info.datatype) == CCV_QX ? (w->info.datatype & 0xf00) : 0;
	// 8i_rowwise_x (packed Q_K/IQ) weights can ride the same INT8 GEMM when the
	// codec is H256-packed: the stored matrix is W R, so we only rotate the
	// activation by R256 (its own inverse) and feed the stored values straight in.
	const int w_packed = (w_subtype == CCV_NNC_QX_8I_ROWWISE_X);
	const int w_h256 = w_packed && ((w->info.reserved & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256) != 0);
	// Layout: the 128 TOPS CUTLASS s8 entry carries only the B-column-major (NT,
	// transpose_w != 0) tile iterator.  A [K,N] (NN) weight is transposed once into
	// [N,K] right after its decode instead of being demoted to the ~45 TOPS DP4A
	// path, so the FP16 GEMM stays what it should be here -- a fallback, not a
	// destination.
	const int normalize_nn = (transpose_w == 0) && _ccv_nnc_gemm_int8_nn_transpose();
	// Small-M (text encoder: 77 tokens) would idle a 128-row CTA and get demoted to
	// DP4A.  Zero-padding the activation to 128 rows buys back the tensor core for a
	// memset of (128 - M) * K bytes.  Break-even is 128/M = 128/45 = 2.84, i.e.
	// M >= 45, so only M in [64, 128) is padded to 128 -- a 16-row GEMM would lose.
	//
	// The same tile also requires M % 8 == 0, and that used to be a *hard* decline
	// with no padding at all: a 1024x1536 edit runs M=150 tokens, 150 % 8 == 6, so
	// every single GEMM in the DiT declined CUTLASS and fell back to cuBLAS DP4A
	// (45 TOPS instead of 128).  Rounding M up to the next multiple of 8 costs at
	// most 7 rows of zeros (~5% of a 150-row activation) and keeps the s8 tensor
	// op in play for every shape that is not already a multiple of 8.
	int m_eff = b_rows;
	if (!transpose_a && _ccv_nnc_gemm_int8_pad_m() && b_rows >= 8)
	{
		if (b_rows >= 64 && b_rows < 128)
			m_eff = 128;
		else if ((b_rows % 8) != 0)
			m_eff = (b_rows + 7) & ~7;
	}
	const int int8_layout_ok = (transpose_w != 0) || normalize_nn || (_ccv_nnc_gemm_int8_env() > 0);
	const int use_int8_gemm = _ccv_nnc_gemm_int8_enabled() && int8_layout_ok &&
		a_datatype == CCV_16F && w_datatype == CCV_16F && b->info.datatype == CCV_16F &&
		(w_subtype == 0x600 || w_subtype == 0x800 || w_subtype == CCV_NNC_QX_8I_ROWWISE_X ||
		 // Plain rowwise (0x900) rides the same path: its INT8 payload binds in
		 // place and its per-row scale is the per-output-feature factor.
		 w_subtype == CCV_NNC_QX_8I_ROWWISE) &&
		// H256 rotation works on 256-element blocks, so the packed row length must
		// be a multiple of 256 (the codec already guarantees this).
		(!w_h256 || (a_cols % 256) == 0) &&
		!transpose_a && !is_downcast && !(cmd.info.blas.flags & CCV_NNC_ACCUMULATE_OUTPUT) &&
		a_batch_size == 1 && w_batch_size == 1 && b_batch_size == 1 &&
		ccv_nnc_tensor_nd(a->info.dim) <= 2 && ccv_nnc_tensor_nd(w->info.dim) == 2 && ccv_nnc_tensor_nd(b->info.dim) <= 2 &&
		CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(w) && CCV_IS_TENSOR_CONTIGUOUS(b) &&
		(!bias || (bias->info.datatype == CCV_16F && CCV_IS_TENSOR_CONTIGUOUS(bias) && ccv_nnc_tensor_nd(bias->info.dim) == 1)) &&
		// CUBLAS_COMPUTE_32I requires lda/ldb/ldc (the leading dimensions, in
		// elements) to be multiples of 4: lda_inc = K or N, ldb_inc = K, ldc = N.
		(a_cols % 4 == 0) && (b_cols % 4 == 0) &&
		b_rows >= _ccv_nnc_gemm_int8_min_m() && (uint64_t)a_cols * w_cols >= (uint64_t)_ccv_nnc_gemm_int8_min_tile();
	if (!use_int8_gemm)
	{
		// Classify the rejection instead of collapsing it into one boolean: the
		// per-step cost of the DiT swings 6.8x between dispatch tiers, so knowing
		// *which* condition rejects is the whole point.
		++s_i8_stats.calls;
		if (!_ccv_nnc_gemm_int8_enabled())
			++s_i8_stats.gate_off;
		else if (w_subtype == 0)
			++s_i8_stats.gate_off;
		else
		{
			++s_i8_stats.gate_rej;
			if (!int8_layout_ok)
				++s_i8_stats.gate_rej_layout;
			else if (!(a_datatype == CCV_16F && w_datatype == CCV_16F && b->info.datatype == CCV_16F))
				++s_i8_stats.gate_rej_types;
			else if (!(w_subtype == 0x600 || w_subtype == 0x800 || w_subtype == CCV_NNC_QX_8I_ROWWISE_X || w_subtype == CCV_NNC_QX_8I_ROWWISE))
				++s_i8_stats.gate_rej_subtype;
			else if (!(!transpose_a && !is_downcast && !(cmd.info.blas.flags & CCV_NNC_ACCUMULATE_OUTPUT) &&
				a_batch_size == 1 && w_batch_size == 1 && b_batch_size == 1 &&
				ccv_nnc_tensor_nd(a->info.dim) <= 2 && ccv_nnc_tensor_nd(w->info.dim) == 2 && ccv_nnc_tensor_nd(b->info.dim) <= 2 &&
				CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(w) && CCV_IS_TENSOR_CONTIGUOUS(b) &&
				(!bias || (bias->info.datatype == CCV_16F && CCV_IS_TENSOR_CONTIGUOUS(bias) && ccv_nnc_tensor_nd(bias->info.dim) == 1)) &&
				(!w_h256 || (a_cols % 256) == 0)))
				++s_i8_stats.gate_rej_layout;
			else if (!((a_cols % 4 == 0) && (b_cols % 4 == 0)))
				++s_i8_stats.gate_rej_align;
			else if (!(b_rows >= _ccv_nnc_gemm_int8_min_m()))
				++s_i8_stats.gate_rej_smallm;
			else
				++s_i8_stats.gate_rej_smalltile;
		}
	}
	else
		++s_i8_stats.calls;
	if (!use_int8_gemm && w_subtype != 0)
	{
		const char* const qx_skip_diag = getenv("CCV_GEMM_INT8_DIAG");
		if (qx_skip_diag && atoi(qx_skip_diag) != 0)
			fprintf(stderr, "[QX-SKIP] subtype=0x%03x res=0x%x M=%d K=%d N=%d enabled=%d dt_a=0x%x dt_w=0x%x dt_b=0x%x nd=%d/%d/%d contig=%d%d%d ta=%d downcast=%d accum=%d bs=%d/%d/%d bias=%d(%d) min_m=%d a_cols4=%d b_cols4=%d prod=%llu min_tile=%d\n",
				w_subtype, w->info.reserved, b_rows, a_cols, b_cols, _ccv_nnc_gemm_int8_enabled(),
				a->info.datatype, w->info.datatype, b->info.datatype,
				ccv_nnc_tensor_nd(a->info.dim), ccv_nnc_tensor_nd(w->info.dim), ccv_nnc_tensor_nd(b->info.dim),
				CCV_IS_TENSOR_CONTIGUOUS(a) ? 1 : 0, CCV_IS_TENSOR_CONTIGUOUS(w) ? 1 : 0, CCV_IS_TENSOR_CONTIGUOUS(b) ? 1 : 0,
				transpose_a ? 1 : 0, is_downcast ? 1 : 0, (cmd.info.blas.flags & CCV_NNC_ACCUMULATE_OUTPUT) ? 1 : 0,
				a_batch_size, w_batch_size, b_batch_size,
				bias ? 1 : 0, bias ? bias->info.datatype : 0, _ccv_nnc_gemm_int8_min_m(),
				(a_cols % 4 == 0) ? 1 : 0, (b_cols % 4 == 0) ? 1 : 0,
				(unsigned long long)a_cols * (unsigned long long)w_cols, _ccv_nnc_gemm_int8_min_tile());
	}
	if (use_int8_gemm)
	{
		cudaStream_t stream = ccv_nnc_stream_context_get_stream(stream_context);
		const size_t a_count = (size_t)m_eff * a_cols; // M*K (M zero-padded to 128 when needed)
		const size_t w_count = (size_t)w_rows * w_cols; // K*N
		const size_t b_count = (size_t)b_rows * b_cols; // M*N
		// Tile the output-feature dimension: the INT32 accumulator only has to
		// hold one N-slice at a time, cutting c_i32 from N*M*4 to tile*M*4.
		int c_tile_n = b_cols;
		{
			const int mb = _ccv_nnc_gemm_int8_c_tile_mb();
			if (mb > 0 && (size_t)b_cols * (size_t)b_rows * 4 > ((size_t)mb << 20))
			{
				c_tile_n = (int)(((size_t)mb << 20) / ((size_t)b_rows * 4));
				c_tile_n = (c_tile_n / 128) * 128;
				if (c_tile_n < 128)
					c_tile_n = 128;
				// Keep the slices exact so no ragged tail has to be handled.
				if (c_tile_n > b_cols || b_cols % c_tile_n != 0)
					c_tile_n = b_cols;
			}
		}
		// Output-feature tiling bounds the INT32 accumulator so the 1024x1536 case
		// (c_i32 = 302 MB) still fits beside 8.4 GB of INT8 weights.  It used to
		// demote the GEMM to the DP4A fallback; it no longer does, because the
		// CUTLASS NT entry takes LDC from its arguments and is simply handed the
		// tile width instead of the full N.
		const size_t c_count = (size_t)m_eff * (size_t)c_tile_n;
		// scratch layout: [cublas | a_i8(MK) | w_i8(KN) | w_i8_nn(NK) | c_i32(4MN) | a_scale(2M) | w_scale(2N) | row_max(4M)]
		// each section is padded to a 4-byte boundary so the int32 buffers stay aligned.
		// H256-packed weights need a rotated activation, but the rotation is folded into
		// the INT8 quantization below, so no rotated FP16 copy is ever materialized.
		const size_t a_rot_size = 0;
		// The NN path decodes into one weight-sized buffer and transposes into the
		// other, so only it needs the second region.
		const size_t w_nn_size = normalize_nn ? ((w_count + 15) & ~(size_t)15) : 0;
		size_t scratch_off = cublas_size;
		const size_t scratch_size = cublas_size +
			(((a_count + 15) & ~(size_t)15) + 16) + ((w_count + 3) & ~(size_t)3) + w_nn_size +
			((c_count * 4 + 3) & ~(size_t)3) + ((a_rows * sizeof(__half) + 3) & ~(size_t)3) +
			((w_cols * sizeof(__half) + 3) & ~(size_t)3) + ((a_rows * sizeof(int) + 3) & ~(size_t)3) + a_rot_size;
		void* const scratch = ccv_nnc_stream_context_get_workspace(stream_context, scratch_size, CCV_TENSOR_GPU_MEMORY);
		scratch_off = (scratch_off + 15) & ~(size_t)15;
		int8_t* const a_i8 = (int8_t*)((unsigned char*)scratch + scratch_off); scratch_off += (a_count + 15) & ~(size_t)15;
		int8_t* const w_i8_scratch = (int8_t*)((unsigned char*)scratch + scratch_off); scratch_off += (w_count + 3) & ~(size_t)3;
		int8_t* const w_i8_nn_dst = normalize_nn ? (int8_t*)((unsigned char*)scratch + scratch_off) : 0; scratch_off += w_nn_size;
		int* const c_i32 = (int*)((unsigned char*)scratch + scratch_off); scratch_off += (c_count * 4 + 3) & ~(size_t)3;
		__half* const a_scale = (__half*)((unsigned char*)scratch + scratch_off); scratch_off += (a_rows * sizeof(__half) + 3) & ~(size_t)3;
		__half* const w_scale_scratch = (__half*)((unsigned char*)scratch + scratch_off); scratch_off += (w_cols * sizeof(__half) + 3) & ~(size_t)3;
		int* const row_max = (int*)((unsigned char*)scratch + scratch_off); scratch_off += (a_rows * sizeof(int) + 3) & ~(size_t)3;
		ccv_nnc_tensor_param_t w_params = w->info;
		// Decode q6p/q8p palette weight straight to INT8 (1 byte/element) plus a
		// per-output-feature FP16 scale.  The dense weight is [K(in), N(out)]
		// row-major when transa=OP_N (transpose_w=0) and [N(out), K(in)] when
		// transa=OP_T (transpose_w=1); output features run along columns in the
		// former and along rows in the latter, so scale_along_rows follows
		// transpose_w.  row_len is the physical row width (dim[1]) either way.
		const int diag8 = getenv("CCV_GEMM_INT8_DIAG") ? 1 : 0;
		static int s_int8_seq = 0;
		++s_int8_seq;
		if (diag8)
			fprintf(stderr, "[INT8-GEMM] #%d M=%d K=%d N=%d trw=%d packed=%d h256=%d wsub=0x%03x fmt=0x%x\n", s_int8_seq, b_rows, a_cols, b_cols, transpose_w, w_packed, w_h256, w_subtype, w_params.reserved);
		// Experiment only: CCV_GEMM_INT8_SKIP is a bitmask (1 decode, 2 rotate,
		// 4 activation quantize, 8 cublas) used to attribute the INT8 path's time.
		static int s_skip_mask = -1;
		if (s_skip_mask < 0)
		{
			const char* const m = getenv("CCV_GEMM_INT8_SKIP");
			s_skip_mask = m ? atoi(m) : 0;
		}
		// Decoded-weight cache: on a hit the pointers come from the pool and the
		// decode pass is skipped entirely; on a miss the decode writes straight
		// into the pool so no extra copy is needed.
		const size_t w_row_len = (size_t)w_params.dim[1];
		const size_t w_scale_rows = transpose_w ? ((w_count + w_row_len - 1) / w_row_len) : w_row_len;
		// w_i8 always ends up holding an [N,K] matrix (K contiguous) except on the
		// 0x900 in-place bind, which is already [N,K] in the checkpoint.  When the
		// checkpoint is [K,N] the decoder still writes its physical layout into
		// w_i8_scratch and the transpose pass lands in w_i8_nn_dst (or the cache
		// entry, which then keeps the normalized copy).
		int8_t* w_i8 = normalize_nn ? w_i8_nn_dst : w_i8_scratch;
		__half* w_scale = w_scale_scratch;
		// Decode destination: the physical-layout scratch buffer on the NN path,
		// otherwise straight into the final buffer.
		int8_t* const w_dec_scratch = normalize_nn ? w_i8_scratch : 0;
		int cache_hit = 0, cache_reserved = 0;
		// 0x900 binds in place: the payload is already the INT8 [K, N] matrix and
		// the checkpoint carries the per-output-feature FP16 scale right after it,
		// so nothing is decoded and no cache entry is taken.
		int rowwise_bound = 0;
		if (!w_packed && w_subtype == CCV_NNC_QX_8I_ROWWISE && transpose_w &&
			_ccv_nnc_gemm_int8_row_alias() && ccv_nnc_tensor_nd(w_params.dim) == 2 &&
			(size_t)w_params.dim[1] == (size_t)a_cols && (size_t)w_params.dim[0] == (size_t)b_cols)
		{
			const void* const row_scale = ccv_nnc_compat_8i_rowwise_int8_scale(w->data.u8, w_params, (size_t)a_cols, (size_t)b_cols);
			if (row_scale)
			{
				rowwise_bound = 1;
				w_i8 = (int8_t*)w->data.u8;
				w_scale = (__half*)row_scale;
				if (diag8)
					fprintf(stderr, "[INT8-GEMM] #%d rowwise bound in place: N=%d K=%d scale_off=%zu\n", s_int8_seq, b_cols, a_cols, (size_t)((const uint8_t*)row_scale - (const uint8_t*)w->data.u8));
			} else if (diag8) {
				fprintf(stderr, "[INT8-GEMM] #%d rowwise bind rejected: dim=[%d,%d] K=%d N=%d reserved=0x%x dt=0x%x\n", s_int8_seq, w_params.dim[0], w_params.dim[1], a_cols, b_cols, w_params.reserved, w_params.datatype);
			}
		}
		if (!rowwise_bound && !(s_skip_mask & 1))
		{
			uintptr_t w_key = (uintptr_t)w->data.u8;
			if (_ccv_nnc_int8_cache_lookup(w_key, w_count, w_params.reserved, w_row_len, w_subtype, transpose_w, (void**)&w_i8, (void**)&w_scale))
				cache_hit = 1;
			// Decoded-cache admission is budget driven: on this 11.2 GB box the
			// resident set already exceeds physical VRAM, so holding a decoded
			// FP16/INT8 copy in the cache is exactly what pushes weights out to
			// host memory (~30 MB/s effective under WSL2/WDDM).  When the budget
			// says we are over, skip the cache and decode into the per-call
			// scratch instead -- slower per call, but residency stays bounded.
			else if (!ccv_nnc_vram_over_budget(w_count + w_scale_rows * sizeof(__half)) &&
				_ccv_nnc_int8_cache_reserve(w_key, w_count, w_params.reserved, w_row_len, w_subtype, transpose_w, w_scale_rows, (void**)&w_i8, (void**)&w_scale))
				cache_reserved = 1;
			else
			{
				w_i8 = normalize_nn ? w_i8_nn_dst : w_i8_scratch;
				w_scale = w_scale_scratch;
			}
		}
		const int decoded = rowwise_bound ? 0 : ((s_skip_mask & 1 || cache_hit) ? 0 : (w_packed ?
			ccv_nnc_compat_decode_8i_rowwise_x_int8_colwise(w->data.u8, w_params, w_dec_scratch ? w_dec_scratch : w_i8, w_scale, w_params.dim[1], transpose_w != 0, stream_context) :
			ccv_nnc_compat_decode_qx_int8_colwise(w->data.u8, w_params, w_dec_scratch ? w_dec_scratch : w_i8, w_scale, w_params.dim[1], transpose_w != 0, stream_context)));
		// [K,N] -> [N,K]: the decoder can only write the checkpoint's physical
		// layout, and the s8 tensor-op B operand needs K contiguous.  Skipped on a
		// cache hit because the entry already holds the normalized copy.
		if (normalize_nn && decoded == 0 && !cache_hit && !rowwise_bound && !(s_skip_mask & 1))
		{
			const dim3 grid((unsigned)((w_cols + 31) / 32), (unsigned)((((int)a_cols) + 31) / 32));
			const dim3 block(32, 8);
			_ccv_nnc_gemm_i8_transpose_nk<<<grid, block, 0, stream>>>(w_dec_scratch, w_i8, a_cols, w_cols);
			++s_i8_stats.nn_flip;
		}
		if (cache_reserved)
		{
			if (decoded == 0)
				_ccv_nnc_int8_cache_commit();
			else
			{
				// the decode refused this layout: drop the reservation
				--_ccv_nnc_int8_cache_state.n;
				_ccv_nnc_int8_cache_state.used = _ccv_nnc_int8_cache_state.entries[_ccv_nnc_int8_cache_state.n].off;
				w_i8 = normalize_nn ? w_i8_nn_dst : w_i8_scratch;
				w_scale = w_scale_scratch;
			}
		}
		const half* a_src = (const half*)a->data.f16;
		int int8_ok = (decoded == 0);
		if (diag8)
			fprintf(stderr, "[INT8-GEMM] #%d decoded=%d\n", s_int8_seq, decoded);
		if (int8_ok)
		{
			if (!(s_skip_mask & 4))
			{
				if (w_h256 && !(s_skip_mask & 2))
				{
					// Rotation folded into quantization: no rotated FP16 copy, no extra pass.
					int8_ok = (ccv_nnc_compat_quantize_i8_rows_h256(a_src, a_i8, a_scale, a_rows, a_cols, stream_context) == 0);
					if (!int8_ok)
						goto int8_fallback;
				} else {
					CUDA_ENFORCE(cudaMemsetAsync(row_max, 0, (size_t)a_rows * sizeof(int), stream));
					// Vectorized when the row length is a multiple of 256 and both the
					// source and the INT8 destination are 16-byte aligned.
					const int vec_ok = (a_cols % 256 == 0) && (((size_t)a_src & 15) == 0) && (((size_t)a_i8 & 15) == 0);
					if (vec_ok)
					{
						const int chunks = (a_rows * (a_cols >> 8) + 7) / 8;
						_ccv_nnc_gemm_i8_rowmax_v<<<chunks < 65535 ? chunks : 65535, 256, 0, stream>>>(a_src, a_rows, a_cols, row_max);
						_ccv_nnc_gemm_i8_rowwrite_v<<<chunks < 65535 ? chunks : 65535, 256, 0, stream>>>(a_src, a_rows, a_cols, row_max, a_i8, a_scale);
					} else {
						_ccv_nnc_gemm_i8_rowmax<<<CUDA_GET_BLOCKS(a_count), CUDA_NUM_THREADS, 0, stream>>>(a_src, a_rows, a_cols, row_max);
						_ccv_nnc_gemm_i8_rowwrite<<<CUDA_GET_BLOCKS(a_count), CUDA_NUM_THREADS, 0, stream>>>(a_src, a_rows, a_cols, row_max, a_i8, a_scale);
					}
				}
			}
			// Rows [b_rows, m_eff) are the zero-padding that keeps a 128-row CTA busy
			// on small M; they are computed and then discarded by the epilogue.
			if (int8_ok && m_eff > b_rows)
			{
				CUDA_ENFORCE(cudaMemsetAsync(a_i8 + (size_t)b_rows * (size_t)a_cols, 0, (size_t)(m_eff - b_rows) * (size_t)a_cols, stream));
				++s_i8_stats.pad_m;
			}
			cublasHandle_t cublas = ccv_nnc_stream_context_get_cublas(stream_context);
			ccv_nnc_stream_context_set_cublas_workspace(cublas, stream_context, cublas_size);
			static const int one_i32 = 1;
			static const int zero_i32 = 0;
			const int stats_on = _ccv_nnc_gemm_stats_on();
			if (stats_on)
				_ccv_nnc_gemm_stats_begin();
			const __half* const bias_f16 = bias ? (const __half*)bias->data.f16 : 0;
			const int epi_vec = (c_tile_n % 8 == 0) && (b_cols % 8 == 0) && (((size_t)c_i32 & 15) == 0) && (((size_t)w_scale & 15) == 0) &&
				(((size_t)bias_f16 & 15) == 0 || bias_f16 == 0) && (((size_t)b->data.f16 & 15) == 0);
			for (int n0 = 0; n0 < b_cols; n0 += c_tile_n)
			{
				const int tn = (n0 + c_tile_n <= b_cols) ? c_tile_n : (b_cols - n0);
				// A slice starts n0 output features into the weight matrix.  After the
				// NN normalization both layouts are [N,K] with K contiguous, so the
				// feature stride is always K.
				const int w_nk = (transpose_w != 0) || normalize_nn;
				const size_t a_off = (size_t)n0 * (size_t)(w_nk ? a_cols : 1);
				const cublasOperation_t w_op = w_nk ? CUBLAS_OP_T : CUBLAS_OP_N;
				const int w_ld = w_nk ? a_cols : lda_inc;
				if (!(s_skip_mask & 8))
				{
					// CUTLASS s8 tensor-op first (~2.9x over the cuBLAS Igemm/DP4A
					// path).  The accumulator slice is a narrower problem with the
					// weight offset a_off and LDC = tn, so tiling is orthogonal.
					// M is already padded up to 128 when it would otherwise idle a CTA.
					const int cutlass_ok = !transpose_a && (m_eff >= 128) && (_ccv_nnc_gemm_int8_impl() != 0);
					if (cutlass_ok && _ccv_nnc_gemm_i8_cutlass(a_i8, w_i8 + a_off, c_i32, m_eff, tn, a_cols, w_nk ? 0 : 1, cutlass_ok, stream))
					{
						// CUTLASS s8 tensor-op took it.
					} else
					{
						++s_i8_stats.cublas_fallback;
						if (!cutlass_ok)
							++s_i8_stats.cut_not_eligible;
						// ldc is the tile width, not the full N: c_i32 is a compact
						// [b_rows, tn] accumulator, so passing b_rows_inc (= b_cols)
						// strides every row past the buffer and overruns the scratch
						// by b_rows * (b_cols - tn).  Only reachable when output
						// tiling is on, which is why it went unnoticed.
						CUBLAS_ENFORCE(cublasGemmEx(cublas, w_op, transb, tn, b_rows, a_cols, &one_i32, (const int8_t*)w_i8 + a_off, CUDA_R_8I, w_ld, a_i8, CUDA_R_8I, ldb_inc, &zero_i32, c_i32, CUDA_R_32I, tn, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
					}
					_ccv_nnc_gemm_i8_stats_report(_ccv_nnc_gemm_i8_stats_every(), 0);
				} else
					++s_i8_stats.skipped_by_mask;
				const __half* const w_tile = w_scale + n0;
				const __half* const bias_tile = bias_f16 ? bias_f16 + n0 : 0;
				__half* const out_tile = (__half*)b->data.f16 + n0;
				if (epi_vec && (tn % 8 == 0))
				{
					const size_t chunks = ((size_t)b_rows * (size_t)(tn >> 3) + 255) / 256;
					_ccv_nnc_gemm_i8_epilogue_v<<<chunks < 65535 ? chunks : 65535, 256, 0, stream>>>(c_i32, a_scale, w_tile, bias_tile, b_rows, tn, b_cols, out_tile);
				} else {
					_ccv_nnc_gemm_i8_epilogue<<<CUDA_GET_BLOCKS((size_t)b_rows * (size_t)tn), CUDA_NUM_THREADS, 0, stream>>>(c_i32, a_scale, w_tile, bias_tile, b_rows, tn, b_cols, out_tile);
				}
			}
			if (stats_on)
				_ccv_nnc_gemm_stats_end(b_rows, a_cols, b_cols, c_tile_n);
			if (diag8)
			{
				const cudaError_t e = cudaDeviceSynchronize();
				fprintf(stderr, "[INT8-GEMM] #%d done: %s\n", s_int8_seq, cudaGetErrorString(e));
			}
			{
				static int s_diag = 0;
				static int s_diag_call = -1;
				if (!s_diag)
				{
					s_diag = 1;
					fprintf(stderr, "[GEMM-DIAG] INT8 GEMM path available (default on for NT palette weights; CCV_GEMM_INT8=0 disables, =1 forces every layout)\n");
					const char* const v = getenv("CCV_GEMM_INT8_DIAG");
					s_diag_call = v ? (atoi(v) != 0) : 0;
				}
				if (s_diag_call)
					fprintf(stderr, "[GEMM-DIAG] INT8 GEMM: M=%d K=%d N=%d subtype=0x%03x format=0x%x h256=%d cache=%s pool_used=%zuMB hits=%ld misses=%ld ctile=%d c_i32=%zuMB\n", b_rows, a_cols, b_cols, w_subtype, w_params.reserved, w_h256,
						cache_hit ? "hit" : (cache_reserved ? "miss" : "off"),
						_ccv_nnc_int8_cache_state.used >> 20, _ccv_nnc_int8_cache_state.hits, _ccv_nnc_int8_cache_state.misses, c_tile_n, (c_count * 4) >> 20);
			}
			return CCV_NNC_EXEC_SUCCESS;
		}
int8_fallback:;
		// decode returned nonzero (unexpected with the q6p/q8p gate) -> fall
		// through to the regular FP16 decode path below.
	}
	if (_ccv_nnc_gemm_stats_on())
	{
		++_ccv_nnc_gemm_stats_fp16_calls;
		_ccv_nnc_gemm_stats_fp16_deq_mb += (double)(a_data_size + w_data_size) / 1048576.0;
		if ((_ccv_nnc_gemm_stats_fp16_calls % 32) == 0)
			fprintf(stderr, "[GEMM-STATS] fp16-fallback calls=%ld qx-dequant=%.0fMB (int8 calls=%ld gemm_ms=%.1f) last: M=%d K=%d N=%d\n",
				_ccv_nnc_gemm_stats_fp16_calls, _ccv_nnc_gemm_stats_fp16_deq_mb, _ccv_nnc_gemm_stats_calls, _ccv_nnc_gemm_stats_total_ms, b_rows, a_cols, b_cols);
	}
	void* workspace = 0;
	if (a_data_size + w_data_size > 0)
		workspace = ccv_nnc_stream_context_get_workspace(stream_context, cublas_size + a_data_size + w_data_size, CCV_TENSOR_GPU_MEMORY);
	unsigned char* a_data = a->data.u8;
	if (CCV_GET_DATA_TYPE(a->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t a_params = a->info;
		a_data = (unsigned char*)workspace + cublas_size;
		ccv_nnc_compat_decode_qx(a->data.u8, a_params, a_data, stream_context);
	}
	unsigned char* w_data = w->data.u8;
	if (CCV_GET_DATA_TYPE(w->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t w_params = w->info;
		w_data = (unsigned char*)workspace + cublas_size + a_data_size;
		ccv_nnc_compat_decode_qx(w->data.u8, w_params, w_data, stream_context);
	}
	// Check if we can shortcut this and use dequantize_mul_mat_vec which will be faster for gmmv.
	if (CCV_IS_TENSOR_CONTIGUOUS(a) && a_datatype == CCV_16F && a_batch_size == 1 &&
		CCV_IS_TENSOR_CONTIGUOUS(w) && w_datatype == CCV_16F && w_batch_size == 1 &&
		(!bias || (bias->info.datatype == CCV_16F && CCV_IS_TENSOR_CONTIGUOUS(bias))) &&
		((a_rows == 1 && transpose_w && (w_cols % GGML_CUDA_DMMV_X) == 0) || (!transpose_a && w_cols == 1 && (a_rows % GGML_CUDA_DMMV_X) == 0)))
	{
		cudaStream_t stream = ccv_nnc_stream_context_get_stream(stream_context);
		if (a_rows == 1 && transpose_w)
		{
			const int block_num_y = (w_cols + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y;
			const dim3 block_nums(block_num_y, 1, 1);
			const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
			if (bias)
				dequantize_mul_mat_vec_add_bias<1, 1>
					<<<block_nums, block_dims, 0, stream>>>((half*)w_data, (half*)a_data, (half*)bias->data.f16, (half*)b->data.f16, w_rows, w_cols);
			else
				dequantize_mul_mat_vec<1, 1>
					<<<block_nums, block_dims, 0, stream>>>((half*)w_data, (half*)a_data, (half*)b->data.f16, w_rows, w_cols);
		} else {
			const int block_num_y = (a_rows + GGML_CUDA_MMV_Y - 1) / GGML_CUDA_MMV_Y;
			const dim3 block_nums(block_num_y, 1, 1);
			const dim3 block_dims(WARP_SIZE, GGML_CUDA_MMV_Y, 1);
			if (bias)
				dequantize_mul_mat_vec_add_bias<1, 1>
					<<<block_nums, block_dims, 0, stream>>>((half*)a_data, (half*)w_data, (half*)bias->data.f16, (half*)b->data.f16, a_cols, a_rows);
			else
				dequantize_mul_mat_vec<1, 1>
					<<<block_nums, block_dims, 0, stream>>>((half*)a_data, (half*)w_data, (half*)b->data.f16, a_cols, a_rows);
		}
		return CCV_NNC_EXEC_SUCCESS;
	}
	cublasHandle_t cublas = ccv_nnc_stream_context_get_cublas(stream_context);
	ccv_nnc_stream_context_set_cublas_workspace(cublas, stream_context, cublas_size);
	if (bias)
	{
		int bias_batch_size, bias_rows, bias_cols, bias_batch_inc, bias_rows_inc, bias_cols_inc;
		ccv_nnc_tensor_get_matrix_params(bias->info, CCV_IS_TENSOR_VIEW(bias) ? bias->stride : 0, bias->info.dim, no_transpose, &bias_batch_size, &bias_rows, &bias_cols, &bias_batch_inc, &bias_rows_inc, &bias_cols_inc);
		assert(bias_batch_size == b_batch_size || bias_batch_size == 1);
		if (bias_batch_size == 1 && b_batch_size > 1)
			bias_batch_inc = 0;
		assert(bias_cols == b_cols);
		const int* biasstride;
		int biasstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		if (CCV_IS_TENSOR_VIEW(bias))
			biasstride = bias->stride;
		else {
			ccv_nnc_tensor_get_stride(bias->info.dim, biasstride_from_dim);
			biasstride = biasstride_from_dim;
		}
		const void* const device_ones = ccv_nnc_stream_context_get_ones(stream_context, b_rows, b->info.datatype);
		_ccv_nnc_gbmm_and_bias(cublas, device_ones, a_data, a_datatype, ccv_nnc_tensor_nd(a->info.dim), a->info.dim, astride, w_data, w_datatype, ccv_nnc_tensor_nd(w->info.dim), w->info.dim, wstride, bias->data.u8, bias->info.datatype, ccv_nnc_tensor_nd(bias->info.dim), bias->info.dim, biasstride, b->data.u8, b->info.datatype, ccv_nnc_tensor_nd(b->info.dim), b->info.dim, bstride, b_batch_size, transa, transb, lda_inc, ldb_inc, a_batch_inc, w_batch_inc, bias_batch_inc, b_batch_inc, b_rows, b_cols, a_cols, bias_rows_inc, b_rows_inc, is_downcast);
	} else {
		_ccv_nnc_gbmm(cublas, a_data, a_datatype, ccv_nnc_tensor_nd(a->info.dim), a->info.dim, astride, w_data, w_datatype, ccv_nnc_tensor_nd(w->info.dim), w->info.dim, wstride, b->data.u8, b->info.datatype, ccv_nnc_tensor_nd(b->info.dim), b->info.dim, bstride, b_batch_size, transa, transb, lda_inc, ldb_inc, a_batch_inc, w_batch_inc, b_batch_inc, b_rows, b_cols, a_cols, b_rows_inc, is_downcast);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

static inline void _ccv_nnc_gbmm_dbias(cublasHandle_t cublas, const int flags, const void* const device_ones, const unsigned char* const g, const int g_datatype, const int g_nd, const int* const gdim, const int* const gstride, unsigned char* const dbias, const int dbias_datatype, const int dbias_nd, const int* const dbiasdim, const int* const dbiasstride, const int g_batch_size, const int dbias_batch_size, const int g_batch_inc, const int dbias_batch_inc, const int dbias_rows, const int dbias_cols, const int g_rows, const int g_rows_inc, const int dbias_rows_inc, const int reduced_precision)
{
	static const half one_f16 = 1;
	static const float one_f32 = 1;
	static const double one_f64 = 1;
	static const double zero_f64 = 0;
	const void* zero = &zero_f64;
	const void* one;
	switch (ccv_nnc_cuda_compute_datatype(dbias_datatype, reduced_precision))
	{
		case CUBLAS_COMPUTE_16F:
			one = &one_f16;
			break;
		case CUBLAS_COMPUTE_32F:
		case CUBLAS_COMPUTE_32F_FAST_TF32:
			one = &one_f32;
			break;
		case CUBLAS_COMPUTE_64F:
			one = &one_f64;
			break;
		default:
			assert(0);
	}
	int i;
	if (g_nd <= 3)
	{
		if (g_batch_size > 1 && dbias_batch_size == g_batch_size)
		{
			if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
				CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dbias_cols, dbias_rows, g_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, device_ones, ccv_nnc_cuda_datatype(dbias_datatype), g_rows, 0, zero, dbias, ccv_nnc_cuda_datatype(dbias_datatype), dbias_rows_inc, dbias_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(dbias_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			else
				CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dbias_cols, dbias_rows, g_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, device_ones, ccv_nnc_cuda_datatype(dbias_datatype), g_rows, 0, one, dbias, ccv_nnc_cuda_datatype(dbias_datatype), dbias_rows_inc, dbias_batch_inc, dbias_batch_size, ccv_nnc_cuda_compute_datatype(dbias_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
		} else {
			if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
				CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dbias_cols, dbias_rows, g_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, device_ones, ccv_nnc_cuda_datatype(dbias_datatype), g_rows, zero, dbias, ccv_nnc_cuda_datatype(dbias_datatype), dbias_rows_inc, ccv_nnc_cuda_compute_datatype(dbias_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			else
				CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dbias_cols, dbias_rows, g_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, device_ones, ccv_nnc_cuda_datatype(dbias_datatype), g_rows, one, dbias, ccv_nnc_cuda_datatype(dbias_datatype), dbias_rows_inc, ccv_nnc_cuda_compute_datatype(dbias_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			// We cannot use strided batched alternative because on write, the data could race to the same position
			for (i = 1; i < g_batch_size; i++)
				CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N, dbias_cols, dbias_rows, g_rows, one, g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * g_batch_inc, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, device_ones, ccv_nnc_cuda_datatype(dbias_datatype), g_rows, one, dbias, ccv_nnc_cuda_datatype(dbias_datatype), dbias_rows_inc, ccv_nnc_cuda_compute_datatype(dbias_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
		}
		return;
	}
	const int dim = gdim[0];
	if (dbias_nd > 3)
		{ assert(dbiasdim[0] == 1 || dim == dbiasdim[0]); }
	for (i = 0; i < dim; i++)
	{
		const int flags_override = (i == 0 || (i * dbiasstride[0] > 0 && dbias_nd > 3)) ? flags : (flags | CCV_NNC_ACCUMULATE_OUTPUT);
		_ccv_nnc_gbmm_dbias(cublas, flags_override, device_ones,
			g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * gstride[0], g_datatype, g_nd - 1, gdim + 1, gstride + 1,
			dbias_nd > 3 ? dbias + CCV_GET_DATA_TYPE_SIZE(dbias_datatype) * i * dbiasstride[0] : dbias, dbias_datatype, dbias_nd > 3 ? dbias_nd - 1 : dbias_nd, dbias_nd > 3 ? dbiasdim + 1 : dbiasdim, dbias_nd > 3 ? dbiasstride + 1 : dbiasstride,
			g_batch_size, dbias_batch_size, g_batch_inc, dbias_batch_inc, dbias_rows, dbias_cols, g_rows, g_rows_inc, dbias_rows_inc, reduced_precision);
	}
}

static inline void _ccv_nnc_gbmm_dw(cublasHandle_t cublas, const int flags, const unsigned char* const g, const int g_datatype, const int g_nd, const int* const gdim, const int* const gstride, const unsigned char* const a, const int a_datatype, const int a_nd, const int* const adim, const int* const astride, unsigned char* const dw, const int dw_datatype, const int dw_nd, const int* const dwdim, const int* const dwstride, const int g_batch_size, const int dw_batch_size, const int transpose_a, const int transpose_w, const int g_batch_inc, const int a_batch_inc, const int dw_batch_inc, const int dw_rows, const int dw_cols, const int a_rows, const int g_rows_inc, const int a_cols_inc, const int a_rows_inc, const int dw_cols_inc, const int dw_rows_inc, const int reduced_precision)
{
	static const half one_f16 = 1;
	static const float one_f32 = 1;
	static const double one_f64 = 1;
	static const double zero_f64 = 0;
	const void* zero = &zero_f64;
	const void* one;
	switch (ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision))
	{
		case CUBLAS_COMPUTE_16F:
			one = &one_f16;
			break;
		case CUBLAS_COMPUTE_32F:
		case CUBLAS_COMPUTE_32F_FAST_TF32:
			one = &one_f32;
			break;
		case CUBLAS_COMPUTE_64F:
			one = &one_f64;
			break;
		default:
			assert(0);
	}
	int i;
	if (g_nd <= 3)
	{
		if (g_batch_size > 1 && g_batch_size == dw_batch_size)
		{
			if (transpose_w)
			{
				const cublasOperation_t transa = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
				const int lda_inc = transpose_a ? a_cols_inc : a_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, transa, CUBLAS_OP_T, dw_rows, dw_cols, a_rows, one, a, ccv_nnc_cuda_datatype(a_datatype), lda_inc, a_batch_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, zero, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_cols_inc, dw_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, transa, CUBLAS_OP_T, dw_rows, dw_cols, a_rows, one, a, ccv_nnc_cuda_datatype(a_datatype), lda_inc, a_batch_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, one, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_cols_inc, dw_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			} else {
				const cublasOperation_t transb = transpose_a ? CUBLAS_OP_N : CUBLAS_OP_T;
				const int ldb_inc = transpose_a ? a_cols_inc : a_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, transb, dw_cols, dw_rows, a_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, a_batch_inc, zero, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_rows_inc, dw_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_N, transb, dw_cols, dw_rows, a_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, a_batch_inc, one, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_rows_inc, dw_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
		} else {
			if (transpose_w)
			{
				const cublasOperation_t transa = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
				const int lda_inc = transpose_a ? a_cols_inc : a_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, CUBLAS_OP_T, dw_rows, dw_cols, a_rows, one, a, ccv_nnc_cuda_datatype(a_datatype), lda_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, zero, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_cols_inc, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, CUBLAS_OP_T, dw_rows, dw_cols, a_rows, one, a, ccv_nnc_cuda_datatype(a_datatype), lda_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, one, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_cols_inc, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				for (i = 1; i < g_batch_size; i++)
					CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, CUBLAS_OP_T, dw_rows, dw_cols, a_rows, one, a + CCV_GET_DATA_TYPE_SIZE(a_datatype) * i * a_batch_inc, ccv_nnc_cuda_datatype(a_datatype), lda_inc, g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * g_batch_inc, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, one, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_cols_inc, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			} else {
				const cublasOperation_t transb = transpose_a ? CUBLAS_OP_N : CUBLAS_OP_T;
				const int ldb_inc = transpose_a ? a_cols_inc : a_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, transb, dw_cols, dw_rows, a_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, zero, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_rows_inc, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, transb, dw_cols, dw_rows, a_rows, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, a, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, one, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_rows_inc, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				for (i = 1; i < g_batch_size; i++)
					CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_N, transb, dw_cols, dw_rows, a_rows, one, g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * g_batch_inc, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, a + CCV_GET_DATA_TYPE_SIZE(a_datatype) * i * a_batch_inc, ccv_nnc_cuda_datatype(a_datatype), ldb_inc, one, dw, ccv_nnc_cuda_datatype(dw_datatype), dw_rows_inc, ccv_nnc_cuda_compute_datatype(dw_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
		}
		return;
	}
	const int dim = gdim[0];
	if (a_nd > 3)
		{ assert(adim[0] == 1 || dim == adim[0]); }
	if (dw_nd > 3)
		{ assert(dwdim[0] == 1 || dim == dwdim[0]); }
	for (i = 0; i < dim; i++)
	{
		const int flags_override = (i == 0 || (i * dwstride[0] > 0 && dw_nd > 3)) ? flags : (flags | CCV_NNC_ACCUMULATE_OUTPUT);
		_ccv_nnc_gbmm_dw(cublas, flags_override,
			g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * gstride[0], g_datatype, g_nd - 1, gdim + 1, gstride + 1,
			a_nd > 3 ? a + CCV_GET_DATA_TYPE_SIZE(a_datatype) * i * astride[0] : a, a_datatype, a_nd > 3 ? a_nd - 1 : a_nd, a_nd > 3 ? adim + 1 : adim, a_nd > 3 ? astride + 1 : astride,
			dw_nd > 3 ? dw + CCV_GET_DATA_TYPE_SIZE(dw_datatype) * i * dwstride[0] : dw, dw_datatype, dw_nd > 3 ? dw_nd - 1 : dw_nd, dw_nd > 3 ? dwdim + 1 : dwdim, dw_nd > 3 ? dwstride + 1 : dwstride,
			g_batch_size, dw_batch_size, transpose_a, transpose_w, g_batch_inc, a_batch_inc, dw_batch_inc, dw_rows, dw_cols, a_rows, g_rows_inc, a_cols_inc, a_rows_inc, dw_cols_inc, dw_rows_inc, reduced_precision);
	}
}

static inline void _ccv_nnc_gbmm_h(cublasHandle_t cublas, const int flags, const unsigned char* const g, const int g_datatype, const int g_nd, const int* const gdim, const int* const gstride, const unsigned char* const w, const int w_datatype, const int w_nd, const int* const wdim, const int* const wstride, unsigned char* const h, const int h_datatype, const int h_nd, const int* const hdim, const int* const hstride, const int g_batch_size, const int h_batch_size, const int transpose_h, const int transpose_w, const int g_batch_inc, const int w_batch_inc, const int h_batch_inc, const int h_rows, const int h_cols, const int g_cols, const int g_rows_inc, const int w_cols_inc, const int w_rows_inc, const int h_cols_inc, const int h_rows_inc, const int reduced_precision)
{
	static const half one_f16 = 1;
	static const float one_f32 = 1;
	static const double one_f64 = 1;
	static const double zero_f64 = 0;
	const void* zero = &zero_f64;
	const void* one;
	switch (ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision))
	{
		case CUBLAS_COMPUTE_16F:
			one = &one_f16;
			break;
		case CUBLAS_COMPUTE_32F:
		case CUBLAS_COMPUTE_32F_FAST_TF32:
			one = &one_f32;
			break;
		case CUBLAS_COMPUTE_64F:
			one = &one_f64;
			break;
		default:
			assert(0);
	}
	int i;
	if (g_nd <= 3)
	{
		if (g_batch_size > 1 && g_batch_size == h_batch_size)
		{
			if (transpose_h)
			{
				const cublasOperation_t transb = transpose_w ? CUBLAS_OP_T : CUBLAS_OP_N;
				const int ldb_inc = transpose_w ? w_cols_inc : w_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_T, transb, h_rows, h_cols, g_cols, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, w, ccv_nnc_cuda_datatype(w_datatype), ldb_inc, w_batch_inc, zero, h, ccv_nnc_cuda_datatype(h_datatype), h_cols_inc, h_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, CUBLAS_OP_T, transb, h_rows, h_cols, g_cols, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, w, ccv_nnc_cuda_datatype(w_datatype), ldb_inc, w_batch_inc, one, h, ccv_nnc_cuda_datatype(h_datatype), h_cols_inc, h_batch_inc, g_batch_size, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			} else {
				const cublasOperation_t transa = transpose_w ? CUBLAS_OP_N : CUBLAS_OP_T;
				const int lda_inc = transpose_w ? w_cols_inc : w_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, transa, CUBLAS_OP_N, h_cols, h_rows, g_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, w_batch_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, zero, h, ccv_nnc_cuda_datatype(h_datatype), h_rows_inc, h_batch_inc, h_batch_size, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmStridedBatchedEx(cublas, transa, CUBLAS_OP_N, h_cols, h_rows, g_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, w_batch_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, g_batch_inc, one, h, ccv_nnc_cuda_datatype(h_datatype), h_rows_inc, h_batch_inc, h_batch_size, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
		} else {
			if (transpose_h)
			{
				const cublasOperation_t transb = transpose_w ? CUBLAS_OP_T : CUBLAS_OP_N;
				const int ldb_inc = transpose_w ? w_cols_inc : w_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_T, transb, h_rows, h_cols, g_cols, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, w, ccv_nnc_cuda_datatype(w_datatype), ldb_inc, zero, h, ccv_nnc_cuda_datatype(h_datatype), h_cols_inc, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_T, transb, h_rows, h_cols, g_cols, one, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, w, ccv_nnc_cuda_datatype(w_datatype), ldb_inc, one, h, ccv_nnc_cuda_datatype(h_datatype), h_cols_inc, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				for (i = 1; i < g_batch_size; i++)
					CUBLAS_ENFORCE(cublasGemmEx(cublas, CUBLAS_OP_T, transb, h_rows, h_cols, g_cols, one, g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * g_batch_inc, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, w + CCV_GET_DATA_TYPE_SIZE(w_datatype) * i * w_batch_inc, ccv_nnc_cuda_datatype(w_datatype), ldb_inc, one, h, ccv_nnc_cuda_datatype(h_datatype), h_cols_inc, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			} else {
				const cublasOperation_t transa = transpose_w ? CUBLAS_OP_N : CUBLAS_OP_T;
				const int lda_inc = transpose_w ? w_cols_inc : w_rows_inc;
				if (!(flags & CCV_NNC_ACCUMULATE_OUTPUT)) // reset the gradients to 0
					CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, CUBLAS_OP_N, h_cols, h_rows, g_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, zero, h, ccv_nnc_cuda_datatype(h_datatype), h_rows_inc, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				else
					CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, CUBLAS_OP_N, h_cols, h_rows, g_cols, one, w, ccv_nnc_cuda_datatype(w_datatype), lda_inc, g, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, one, h, ccv_nnc_cuda_datatype(h_datatype), h_rows_inc, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
				for (i = 1; i < g_batch_size; i++)
					CUBLAS_ENFORCE(cublasGemmEx(cublas, transa, CUBLAS_OP_N, h_cols, h_rows, g_cols, one, w + CCV_GET_DATA_TYPE_SIZE(w_datatype) * i * w_batch_inc, ccv_nnc_cuda_datatype(w_datatype), lda_inc, g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * g_batch_inc, ccv_nnc_cuda_datatype(g_datatype), g_rows_inc, one, h, ccv_nnc_cuda_datatype(h_datatype), h_rows_inc, ccv_nnc_cuda_compute_datatype(h_datatype, reduced_precision), CUBLAS_GEMM_DEFAULT_TENSOR_OP));
			}
		}
		return;
	}
	const int dim = gdim[0];
	if (w_nd > 3)
		{ assert(wdim[0] == 1 || dim == wdim[0]); }
	if (h_nd > 3)
		{ assert(hdim[0] == 1 || dim == hdim[0]); }
	for (i = 0; i < dim; i++)
	{
		const int flags_override = (i == 0 || (i * hstride[0] > 0 && h_nd > 3)) ? flags : (flags | CCV_NNC_ACCUMULATE_OUTPUT);
		_ccv_nnc_gbmm_h(cublas, flags_override,
			g + CCV_GET_DATA_TYPE_SIZE(g_datatype) * i * gstride[0], g_datatype, g_nd - 1, gdim + 1, gstride + 1,
			w_nd > 3 ? w + CCV_GET_DATA_TYPE_SIZE(w_datatype) * i * wstride[0] : w, w_datatype, w_nd > 3 ? w_nd - 1 : w_nd, w_nd > 3 ? wdim + 1 : wdim, w_nd > 3 ? wstride + 1 : wstride,
			h_nd > 3 ? h + CCV_GET_DATA_TYPE_SIZE(h_datatype) * i * hstride[0] : h, h_datatype, h_nd > 3 ? h_nd - 1 : h_nd, h_nd > 3 ? hdim + 1 : hdim, h_nd > 3 ? hstride + 1 : hstride,
			g_batch_size, h_batch_size, transpose_h, transpose_w, g_batch_inc, w_batch_inc, h_batch_inc, h_rows, h_cols, g_cols, g_rows_inc, w_cols_inc, w_rows_inc, h_cols_inc, h_rows_inc, reduced_precision);
	}
}

static int _ccv_nnc_gemm_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	// inputs: gradient, forw prop input, [w]
	// outputs: [output gradient], weight updates, bias updates
	assert(input_size >= 2 && output_size >= 1);
	const ccv_nnc_tensor_view_t* g = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* dw = (ccv_nnc_tensor_view_t*)outputs[1];
	ccv_nnc_tensor_view_t* bias = output_size > 2 ? (ccv_nnc_tensor_view_t*)outputs[2] : 0;
	assert(!bias || (bias->info.dim[1] == 0 || bias->info.dim[2] == 0 || bias->info.dim[3] == 0)); // It is a 2-d or 3-d array.
	cublasHandle_t cublas = ccv_nnc_stream_context_get_cublas(stream_context);
	const size_t cublas_size = ccv_nnc_cublas_workspace_size_in_bytes(inputs, input_size, outputs, output_size);
	ccv_nnc_stream_context_set_cublas_workspace(cublas, stream_context, cublas_size);
	int g_batch_size, g_rows, g_cols, g_batch_inc, g_rows_inc, g_cols_inc;
	const static int no_transpose[2] = {};
	ccv_nnc_tensor_get_matrix_params(g->info, CCV_IS_TENSOR_VIEW(g) ? g->stride : 0, g->info.dim, no_transpose, &g_batch_size, &g_rows, &g_cols, &g_batch_inc, &g_rows_inc, &g_cols_inc);
	const int is_downcast = ((cmd.info.blas.flags & CCV_NNC_GEMM_16F) && g->info.datatype == CCV_16F);
	if (bias)
	{
		int bias_batch_size, bias_rows, bias_cols, bias_batch_inc, bias_rows_inc, bias_cols_inc;
		ccv_nnc_tensor_get_matrix_params(bias->info, CCV_IS_TENSOR_VIEW(bias) ? bias->stride : 0, bias->info.dim, no_transpose, &bias_batch_size, &bias_rows, &bias_cols, &bias_batch_inc, &bias_rows_inc, &bias_cols_inc);
		assert(bias_cols == g_cols);
		assert(bias_batch_size == 1 || bias_batch_size == g_batch_size);
		if (bias_batch_size == 1 && g_batch_size > 1)
			bias_batch_inc = 0;
		int gstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		int biasstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		const int* gstride;
		if (CCV_IS_TENSOR_VIEW(g))
			gstride = g->stride;
		else {
			ccv_nnc_tensor_get_stride(g->info.dim, gstride_from_dim);
			gstride = gstride_from_dim;
		}
		const int* biasstride;
		if (CCV_IS_TENSOR_VIEW(bias))
			biasstride = bias->stride;
		else {
			ccv_nnc_tensor_get_stride(bias->info.dim, biasstride_from_dim);
			biasstride = biasstride_from_dim;
		}
		const void* const device_ones = ccv_nnc_stream_context_get_ones(stream_context, g_rows, bias->info.datatype);
		_ccv_nnc_gbmm_dbias(cublas, flags, device_ones, g->data.u8, g->info.datatype, ccv_nnc_tensor_nd(g->info.dim), g->info.dim, gstride, bias->data.u8, bias->info.datatype, ccv_nnc_tensor_nd(bias->info.dim), bias->info.dim, biasstride, g_batch_size, bias_batch_size, g_batch_inc, bias_batch_inc, bias_rows, bias_cols, g_rows, g_rows_inc, bias_rows_inc, is_downcast);
	}
	size_t a_data_size = 0;
	int a_datatype = inputs[1] ? inputs[1]->info.datatype : 0;
	if (dw && CCV_GET_DATA_TYPE(inputs[1]->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t a_params = inputs[1]->info;
		a_datatype = (a_params.datatype & 0xff) << 12;
		a_data_size = ccv_nnc_compat_qx_dense_data_size(a_params);
	}
	size_t w_data_size = 0;
	int w_datatype = inputs[2] ? inputs[2]->info.datatype : 0;
	ccv_nnc_tensor_view_t* h = (ccv_nnc_tensor_view_t*)outputs[0];
	if (h && CCV_GET_DATA_TYPE(inputs[2]->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t w_params = inputs[2]->info;
		w_datatype = (w_params.datatype & 0xff) << 12;
		w_data_size = ccv_nnc_compat_qx_dense_data_size(w_params);
	}
	void* workspace = 0;
	if (a_data_size + w_data_size > 0)
		workspace = ccv_nnc_stream_context_get_workspace(stream_context, cublas_size + a_data_size + w_data_size, CCV_TENSOR_GPU_MEMORY);
	if (dw)
	{
		const ccv_nnc_tensor_view_t* a = (const ccv_nnc_tensor_view_t*)inputs[1];
		unsigned char* a_data = a->data.u8;
		if (CCV_GET_DATA_TYPE(a->info.datatype) == CCV_QX)
		{
			ccv_nnc_tensor_param_t a_params = a->info;
			a_data = (unsigned char*)workspace + cublas_size;
			ccv_nnc_compat_decode_qx(a->data.u8, a_params, a_data, stream_context);
		}
		const int transpose_a = ccv_nnc_is_matrix_transpose(a->info, cmd.info.blas.transpose_a);
		const int transpose_w = ccv_nnc_is_matrix_transpose(dw->info, cmd.info.blas.transpose_b);
		int a_batch_size, a_rows, a_cols, a_batch_inc, a_rows_inc, a_cols_inc;
		int dw_batch_size, dw_rows, dw_cols, dw_batch_inc, dw_rows_inc, dw_cols_inc;
		ccv_nnc_tensor_get_matrix_params(a->info, CCV_IS_TENSOR_VIEW(a) ? a->stride : 0, a->info.dim, cmd.info.blas.transpose_a, &a_batch_size, &a_rows, &a_cols, &a_batch_inc, &a_rows_inc, &a_cols_inc);
		ccv_nnc_tensor_get_matrix_params(dw->info, CCV_IS_TENSOR_VIEW(dw) ? dw->stride : 0, dw->info.dim, cmd.info.blas.transpose_b, &dw_batch_size, &dw_rows, &dw_cols, &dw_batch_inc, &dw_rows_inc, &dw_cols_inc);
		assert(a_rows == g_rows);
		assert(a_cols == dw_rows);
		assert(dw_cols == g_cols);
		assert(a_batch_size == g_batch_size || a_batch_size == 1);
		if (a_batch_size == 1 && g_batch_size > 1)
			a_batch_inc = 0;
		assert(dw_batch_size == g_batch_size || dw_batch_size == 1);
		if (dw_batch_size == 1 && g_batch_size > 1)
			dw_batch_inc = 0;
		int gstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		int astride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		int dwstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		const int* gstride;
		if (CCV_IS_TENSOR_VIEW(g))
			gstride = g->stride;
		else {
			ccv_nnc_tensor_get_stride(g->info.dim, gstride_from_dim);
			gstride = gstride_from_dim;
		}
		const int* astride;
		if (CCV_IS_TENSOR_VIEW(a))
			astride = a->stride;
		else {
			ccv_nnc_tensor_get_stride(a->info.dim, astride_from_dim);
			astride = astride_from_dim;
		}
		const int* dwstride;
		if (CCV_IS_TENSOR_VIEW(dw))
			dwstride = dw->stride;
		else {
			ccv_nnc_tensor_get_stride(dw->info.dim, dwstride_from_dim);
			dwstride = dwstride_from_dim;
		}
		_ccv_nnc_gbmm_dw(cublas, flags, g->data.u8, g->info.datatype, ccv_nnc_tensor_nd(g->info.dim), g->info.dim, gstride, a_data, a_datatype, ccv_nnc_tensor_nd(a->info.dim), a->info.dim, astride, dw->data.u8, dw->info.datatype, ccv_nnc_tensor_nd(dw->info.dim), dw->info.dim, dwstride, g_batch_size, dw_batch_size, transpose_a, transpose_w, g_batch_inc, a_batch_inc, dw_batch_inc, dw_rows, dw_cols, a_rows, g_rows_inc, a_cols_inc, a_rows_inc, dw_cols_inc, dw_rows_inc, is_downcast);
	}
	if (h)
	{
		const int transpose_h = ccv_nnc_is_matrix_transpose(h->info, cmd.info.blas.transpose_a);
		const ccv_nnc_tensor_view_t* w = (const ccv_nnc_tensor_view_t*)inputs[2];
		unsigned char* w_data = w->data.u8;
		if (CCV_GET_DATA_TYPE(w->info.datatype) == CCV_QX)
		{
			ccv_nnc_tensor_param_t w_params = w->info;
			w_data = (unsigned char*)workspace + cublas_size + a_data_size;
			ccv_nnc_compat_decode_qx(w->data.u8, w_params, w_data, stream_context);
		}
		const int transpose_w = ccv_nnc_is_matrix_transpose(w->info, cmd.info.blas.transpose_b);
		int h_batch_size, h_rows, h_cols, h_batch_inc, h_rows_inc, h_cols_inc;
		int w_batch_size, w_rows, w_cols, w_batch_inc, w_rows_inc, w_cols_inc;
		ccv_nnc_tensor_get_matrix_params(h->info, CCV_IS_TENSOR_VIEW(h) ? h->stride : 0, h->info.dim, cmd.info.blas.transpose_a, &h_batch_size, &h_rows, &h_cols, &h_batch_inc, &h_rows_inc, &h_cols_inc);
		ccv_nnc_tensor_get_matrix_params(w->info, CCV_IS_TENSOR_VIEW(w) ? w->stride : 0, w->info.dim, cmd.info.blas.transpose_b, &w_batch_size, &w_rows, &w_cols, &w_batch_inc, &w_rows_inc, &w_cols_inc);
		assert(h_rows == g_rows);
		assert(h_cols == w_rows);
		assert(w_cols == g_cols);
		assert(h_batch_size == g_batch_size || h_batch_size == 1);
		if (h_batch_size == 1 && g_batch_size > 1)
			h_batch_inc = 0;
		assert(w_batch_size == g_batch_size || w_batch_size == 1);
		if (w_batch_size == 1 && g_batch_size > 1)
			w_batch_inc = 0;
		int gstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		int wstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		int hstride_from_dim[CCV_NNC_MAX_DIM_ALLOC];
		const int* gstride;
		if (CCV_IS_TENSOR_VIEW(g))
			gstride = g->stride;
		else {
			ccv_nnc_tensor_get_stride(g->info.dim, gstride_from_dim);
			gstride = gstride_from_dim;
		}
		const int* wstride;
		if (CCV_IS_TENSOR_VIEW(w))
			wstride = w->stride;
		else {
			ccv_nnc_tensor_get_stride(w->info.dim, wstride_from_dim);
			wstride = wstride_from_dim;
		}
		const int* hstride;
		if (CCV_IS_TENSOR_VIEW(h))
			hstride = h->stride;
		else {
			ccv_nnc_tensor_get_stride(h->info.dim, hstride_from_dim);
			hstride = hstride_from_dim;
		}
		_ccv_nnc_gbmm_h(cublas, flags, g->data.u8, g->info.datatype, ccv_nnc_tensor_nd(g->info.dim), g->info.dim, gstride, w_data, w_datatype, ccv_nnc_tensor_nd(w->info.dim), w->info.dim, wstride, h->data.u8, h->info.datatype, ccv_nnc_tensor_nd(h->info.dim), h->info.dim, hstride, g_batch_size, h_batch_size, transpose_h, transpose_w, g_batch_inc, w_batch_inc, h_batch_inc, h_rows, h_cols, g_cols, g_rows_inc, w_cols_inc, w_rows_inc, h_cols_inc, h_rows_inc, is_downcast);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

#endif

REGISTER_COMMAND_BACKEND(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_CUBLAS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_CUDA
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_QX | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gemm_forw;
#endif
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GEMM_BACKWARD, CCV_NNC_BACKEND_GPU_CUBLAS)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_CUDA
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_QX | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gemm_back;
#endif
}
