#include "ccv_nnc_compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <cufile.h> // For GPUDirect Storage
extern "C" {
#include <sys/mman.h>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#endif
#include <nnc/ccv_nnc_easy.h>
#include <nnc/_ccv_nnc_stream.h>
#include "3rdparty/khash/khash.h"
}

static void cutrigmp(void);
static int cudevicemap(const int device_id);

#ifdef HAVE_CUDNN
struct cudnn_free_list_s {
	cudnnHandle_t cudnn; // Can be reused cudnn handle.
	struct cudnn_free_list_s* next;
};
KHASH_MAP_INIT_INT(cudnn_free, struct cudnn_free_list_s*);
static pthread_mutex_t g_cudnn_mutex = PTHREAD_MUTEX_INITIALIZER;
static khash_t(cudnn_free)* g_cudnn = 0;

static cudnnHandle_t cudnn_get(int type)
{
	const int device_id = cudevicemap(CCV_STREAM_GET_DEVICE_ID(type));
	CCV_STREAM_SET_DEVICE_ID(type, device_id);
	pthread_mutex_lock(&g_cudnn_mutex);
	if (!g_cudnn)
		g_cudnn = kh_init(cudnn_free);
	khiter_t i = kh_get(cudnn_free, g_cudnn, type);
	cudnnHandle_t cudnn;
	if (i != kh_end(g_cudnn))
	{
		struct cudnn_free_list_s* item = kh_val(g_cudnn, i);
		cudnn = item->cudnn;
		if (item->next)
			kh_val(g_cudnn, i) = item->next;
		else
			kh_del(cudnn_free, g_cudnn, i);
		pthread_mutex_unlock(&g_cudnn_mutex);
		ccfree(item);
	} else {
		pthread_mutex_unlock(&g_cudnn_mutex);
		cudnnCreate(&cudnn);
		if (!cudnn)
		{
			cutrigmp(); // Trigger memory pressure. And then do it again.
			CUDNN_ENFORCE(cudnnCreate(&cudnn));
		}
	}
	return cudnn;
}

static void cudnn_save(int type, cudnnHandle_t cudnn)
{
	const int device_id = cudevicemap(CCV_STREAM_GET_DEVICE_ID(type));
	CCV_STREAM_SET_DEVICE_ID(type, device_id);
	pthread_mutex_lock(&g_cudnn_mutex);
	int ret;
	khiter_t i = kh_put(cudnn_free, g_cudnn, type, &ret);
	struct cudnn_free_list_s* const item = (struct cudnn_free_list_s*)ccmalloc(sizeof(struct cudnn_free_list_s));
	item->cudnn = cudnn;
	item->next = ret == 0 ? kh_val(g_cudnn, i) : 0;
	kh_val(g_cudnn, i) = item;
	pthread_mutex_unlock(&g_cudnn_mutex);
}

static void cudnn_pressure(const int device_id)
{
	pthread_mutex_lock(&g_cudnn_mutex);
	if (g_cudnn)
	{
		khiter_t k;
		for (k = kh_begin(g_cudnn); k != kh_end(g_cudnn); ++k)
		{
			if (!kh_exist(g_cudnn, k))
				continue;
			const int type = kh_key(g_cudnn, k);
			const int this_device_id = CCV_TENSOR_GET_DEVICE_ID(type);
			if (this_device_id != device_id) // Only free for a particular device.
				continue;
			struct cudnn_free_list_s* item = kh_val(g_cudnn, k);
			while (item)
			{
				CUDNN_ENFORCE(cudnnDestroy(item->cudnn));
				struct cudnn_free_list_s* next = item->next;
				ccfree(item);
				item = next;
			}
			kh_del(cudnn_free, g_cudnn, k);
		}
	}
	pthread_mutex_unlock(&g_cudnn_mutex);
}
#endif

cublasHandle_t cublas_get(const int type)
{
	cublasHandle_t cublas;
	cublasCreate(&cublas);
	if (!cublas)
	{
		cutrigmp(); // Trigger memory pressure. And then do it again.
		CUBLAS_ENFORCE(cublasCreate(&cublas));
	}
	return cublas;
}

void cusetprofiler(int state)
{
	if (state)
		{ CUDA_ENFORCE(cudaProfilerStart()); }
	else
		{ CUDA_ENFORCE(cudaProfilerStop()); }
}

typedef struct {
	int device_id;
	cump_f func;
	void* ctx;
} cump_t;

static pthread_mutex_t g_mp_mutex = PTHREAD_MUTEX_INITIALIZER;
static ccv_array_t* g_mp_h;
static int g_mp_slot;

int curegmp(int device_id, cump_f func, void* const context)
{
	assert(func);
	pthread_mutex_lock(&g_mp_mutex);
	if (!g_mp_h)
	{
		g_mp_h = ccv_array_new(sizeof(cump_t), 1, 0);
		g_mp_slot = -1;
	}
	cump_t mp = {
		device_id, func, context,
	};
	int slot = g_mp_slot;
	if (g_mp_slot >= 0)
	{
		assert(g_mp_slot < g_mp_h->rnum);
		*(cump_t*)ccv_array_get(g_mp_h, g_mp_slot) = mp;
		int i;
		for (i = g_mp_slot + 1; i < g_mp_h->rnum; i++)
			if (((cump_t*)ccv_array_get(g_mp_h, i))->func == 0)
			{
				g_mp_slot = i;
				break;
			}
		if (g_mp_slot == slot)
			g_mp_slot = -1; // Cannot find a slot.
	} else {
		ccv_array_push(g_mp_h, &mp);
		slot = g_mp_h->rnum - 1;
	}
	pthread_mutex_unlock(&g_mp_mutex);
	return slot;
}

void cuunregmp(const int slot)
{
	pthread_mutex_lock(&g_mp_mutex);
	assert(slot < g_mp_h->rnum);
	*(cump_t*)ccv_array_get(g_mp_h, slot) = (cump_t){};
	if (g_mp_slot < 0 || slot < g_mp_slot)
		g_mp_slot = slot;
	pthread_mutex_unlock(&g_mp_mutex);
}

static int cuda_device_map[64] = {
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};

static int cuda_device_reverse_map[64] = {
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
	-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
};

void cusetdevicemap(const int* const device_map, const int size)
{
	int i;
	for (i = 0; i < sizeof(cuda_device_reverse_map) / sizeof(cuda_device_reverse_map[0]); i++)
		cuda_device_reverse_map[i] = -1;
	for (i = size; i < sizeof(cuda_device_map) / sizeof(cuda_device_map[0]); i++)
		cuda_device_map[i] = -1;
	for (i = 0; i < ccv_min(sizeof(cuda_device_map) / sizeof(cuda_device_map[0]), size); i++)
	{
		cuda_device_map[i] = device_map[i];
		cuda_device_reverse_map[device_map[i]] = i;
	}
}

static int cudevicemap(const int device_id)
{
	if (device_id >= sizeof(cuda_device_map) / sizeof(cuda_device_map[0]))
		return device_id;
	const int new_device_id = cuda_device_map[device_id];
	if (new_device_id < 0)
		return device_id;
	return new_device_id;
}

static int cudevicereversemap(const int device_id)
{
	if (device_id >= sizeof(cuda_device_reverse_map) / sizeof(cuda_device_reverse_map[0]))
		return device_id;
	const int new_device_id = cuda_device_reverse_map[device_id];
	if (new_device_id < 0)
		return device_id;
	return new_device_id;
}

static void cutrigmp(void)
{
	int device_id;
	CUDA_ENFORCE(cudaGetDevice(&device_id));
	pthread_mutex_lock(&g_mp_mutex);
	int i;
	for (i = 0; i < g_mp_h->rnum; i++)
	{
		cump_t* const mp = (cump_t*)ccv_array_get(g_mp_h, i);
		if (mp->device_id == device_id && mp->func)
			mp->func(cudevicereversemap(device_id), mp->ctx);
	}
	pthread_mutex_unlock(&g_mp_mutex);
	// Set back the device id.
	CUDA_ENFORCE(cudaSetDevice(device_id));
#ifdef HAVE_CUDNN
	cudnn_pressure(device_id);
#endif
}

void* cumalloc(int device, size_t size)
{
	void* ptr = 0;
	CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
	cudaError_t error = cudaMalloc(&ptr, size);
	if (error == cudaErrorMemoryAllocation)
	{
		cutrigmp(); // Trigger memory pressure. And then do it again.
		cudaError_t error = cudaMalloc(&ptr, size);
		if (error != cudaSuccess)
			return 0;
	} else if (error != cudaSuccess)
		return 0;
	return ptr;
}

void* cumallocmanaged(int device, size_t size)
{
	void* ptr = 0;
	CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
	cudaError_t error = cudaMallocManaged(&ptr, size);
	if (error == cudaErrorMemoryAllocation)
	{
		cutrigmp(); // Trigger memory pressure. And then do it again.
		cudaError_t error = cudaMallocManaged(&ptr, size);
		if (error != cudaSuccess)
			return 0;
	} else if (error != cudaSuccess) // If doesn't support this, return 0.
		return 0;
	return ptr;
}

void cumemadvisereadmostly(int device, void* ptr, size_t size)
{
	device = cudevicemap(device);
	CUDA_ENFORCE(cudaSetDevice(device));
#if CUDA_VERSION >= 13000
	// CUDA 13.0 removed the deprecated device-ordinal forms of the managed-memory
	// hints; the runtime API now takes a cudaMemLocation (device ordinal).
	cudaMemLocation location = { .type = cudaMemLocationTypeDevice, .id = device };
	cudaMemAdvise(ptr, size, cudaMemAdviseSetReadMostly, location);
	// Also prefer a particular device.
	cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, location);
#else
	cudaMemAdvise(ptr, size, cudaMemAdviseSetReadMostly, device);
	// Also prefer a particular device.
	cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, device);
#endif
}

void cumemadvisecpuowned(int device, void* ptr, size_t size)
{
	device = cudevicemap(device);
	CUDA_ENFORCE(cudaSetDevice(device));
#if CUDA_VERSION >= 13000
	cudaMemLocation host_location = { .type = cudaMemLocationTypeHost, .id = 0 };
	cudaMemLocation device_location = { .type = cudaMemLocationTypeDevice, .id = device };
	cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, host_location);
	cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device_location);
#else
	cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
	cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device);
#endif
}

void cufree(int device, void* ptr)
{
	CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
	CUDA_ENFORCE(cudaFree(ptr));
}

void cudevice(int device)
{
	if (device >= 0)
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
}

void cumemcpy(void* dest, const int dest_type, const void* src, const int src_type, size_t n)
{
	if (n <= 0)
		return;
	if (CCV_TENSOR_GET_MEMORY(src_type) == CCV_TENSOR_CPU_MEMORY && CCV_TENSOR_GET_MEMORY(dest_type) == CCV_TENSOR_GPU_MEMORY) {
		const int device_b = CCV_TENSOR_GET_DEVICE_ID(dest_type);
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device_b)));
		CUDA_ENFORCE(cudaMemcpy(dest, src, n, cudaMemcpyHostToDevice));
	} else if (CCV_TENSOR_GET_MEMORY(src_type) == CCV_TENSOR_GPU_MEMORY && CCV_TENSOR_GET_MEMORY(dest_type) == CCV_TENSOR_CPU_MEMORY) {
		const int device_a = CCV_TENSOR_GET_DEVICE_ID(src_type);
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device_a)));
		CUDA_ENFORCE(cudaMemcpy(dest, src, n, cudaMemcpyDeviceToHost));
	} else if (CCV_TENSOR_GET_MEMORY(src_type) == CCV_TENSOR_CPU_MEMORY && CCV_TENSOR_GET_MEMORY(dest_type) == CCV_TENSOR_CPU_MEMORY)
		CUDA_ENFORCE(cudaMemcpy(dest, src, n, cudaMemcpyHostToHost));
	else if (CCV_TENSOR_GET_MEMORY(src_type) == CCV_TENSOR_GPU_MEMORY && CCV_TENSOR_GET_MEMORY(dest_type) == CCV_TENSOR_GPU_MEMORY) {
		const int device_a = CCV_TENSOR_GET_DEVICE_ID(src_type);
		const int device_b = CCV_TENSOR_GET_DEVICE_ID(dest_type);
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device_b)));
		if (device_a == device_b)
			CUDA_ENFORCE(cudaMemcpy(dest, src, n, cudaMemcpyDeviceToDevice));
		else
			CUDA_ENFORCE(cudaMemcpyPeer(dest, cudevicemap(device_b), src, cudevicemap(device_a), n));
	}
}

void* cuhostalloc(size_t size)
{
	void* ptr = 0;
	cudaHostAlloc(&ptr, size, cudaHostAllocPortable);
	return ptr;
}

void cuhostfree(void* ptr)
{
	cudaFreeHost(ptr);
}

int curegister(void* ptr, size_t size)
{
	return cudaSuccess == cudaHostRegister(ptr, size, cudaHostRegisterPortable);
}

void cuunregister(void* ptr)
{
	CUDA_ENFORCE(cudaHostUnregister(ptr));
}

// ---------------------------------------------------------------------------
// Block-level double buffered weight upload on a dedicated copy stream.
//
// Uploading a checkpoint tensor on a box without GPUDirect Storage used to be
// one blocking hop: mmap the whole tensor, cudaMemcpy(H2D), munmap. Reads and
// copies never overlapped and every tensor needed its own full-size mapping.
// For a model that does not fit in VRAM (17GB DiT on 10GB) the weights get
// re-streamed on nearly every step, so that serial read+copy is a large part of
// the step time.
//
// This path instead streams the tensor in fixed blocks through two pinned
// staging buffers on their own non-blocking copy stream: while the GPU copies
// block i out of stage A, the CPU is already reading block i+1 into stage B.
// A block therefore costs max(read, copy) instead of read + copy, and no
// per-tensor mmap/munmap pair is needed.
//
// Knobs: CCV_UPLOAD_CHUNK_MB (default 128), CCV_UPLOAD_LOG to print throughput.
// Set CCV_UPLOAD_BLOCKS=0 to force the old mmap path.
// ---------------------------------------------------------------------------
#define CCV_UPLOAD_STAGES 2

typedef struct {
	int device;
	size_t chunk;
	int usable;
	cudaStream_t stream;
	void* stage[CCV_UPLOAD_STAGES];
	cudaEvent_t copied[CCV_UPLOAD_STAGES];
} ccv_upload_pipe_t;

static ccv_upload_pipe_t* g_upload_pipe = 0;

static size_t ccv_upload_chunk_bytes(void)
{
	static size_t cached = 0;
	if (cached)
		return cached;
	int mb = 128;
	const char* env = getenv("CCV_UPLOAD_CHUNK_MB");
	if (env && atoi(env) > 0)
		mb = atoi(env);
	if (mb < 4)
		mb = 4;
	cached = (size_t)mb * 1024 * 1024;
	return cached;
}

static void ccv_upload_pipe_release(ccv_upload_pipe_t* pipe)
{
	if (!pipe)
		return;
	for (int i = 0; i < CCV_UPLOAD_STAGES; i++)
	{
		if (pipe->stage[i])
			cudaFreeHost(pipe->stage[i]);
		if (pipe->usable)
			cudaEventDestroy(pipe->copied[i]);
	}
	if (pipe->usable)
		cudaStreamDestroy(pipe->stream);
	free(pipe);
}

static ccv_upload_pipe_t* ccv_upload_pipe_get(const int device, const size_t chunk)
{
	if (g_upload_pipe && g_upload_pipe->device != device)
	{
		ccv_upload_pipe_release(g_upload_pipe);
		g_upload_pipe = 0;
	}
	if (!g_upload_pipe)
	{
		ccv_upload_pipe_t* pipe = (ccv_upload_pipe_t*)calloc(1, sizeof(ccv_upload_pipe_t));
		pipe->device = device;
		pipe->chunk = chunk;
		const cudaError_t stream_err = cudaStreamCreateWithFlags(&pipe->stream, cudaStreamNonBlocking);
		if (stream_err != cudaSuccess)
		{
			free(pipe);
			return 0;
		}
		pipe->usable = 1;
		for (int i = 0; i < CCV_UPLOAD_STAGES; i++)
		{
			const cudaError_t alloc_err = cudaHostAlloc(&pipe->stage[i], chunk, cudaHostAllocPortable);
			const cudaError_t ev_err = (alloc_err == cudaSuccess) ? cudaEventCreateWithFlags(&pipe->copied[i], cudaEventDisableTiming) : alloc_err;
			if (alloc_err != cudaSuccess || ev_err != cudaSuccess)
			{
				if (alloc_err != cudaSuccess && pipe->stage[i])
					cudaFreeHost(pipe->stage[i]);
				pipe->stage[i] = 0;
				fprintf(stderr, "ccv: block upload unavailable (pinned alloc failed), falling back to mmap\n");
				cudaGetLastError();
				ccv_upload_pipe_release(pipe);
				return 0;
			}
		}
		g_upload_pipe = pipe;
	}
	return g_upload_pipe;
}

// Uploads [file_offset, file_offset + size) into device memory at buf.
// Returns 1 on success, 0 when the caller should fall back to the mmap path.
static int cufileupload_blocks(const int fd, const off_t file_offset, void* const buf, const size_t size)
{
	if (getenv("CCV_UPLOAD_BLOCKS") && atoi(getenv("CCV_UPLOAD_BLOCKS")) == 0)
		return 0;
	int device = 0;
	if (cudaGetDevice(&device) != cudaSuccess)
		return 0;
	const size_t chunk = ccv_upload_chunk_bytes();
	ccv_upload_pipe_t* pipe = ccv_upload_pipe_get(device, chunk);
	if (!pipe)
		return 0;
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	size_t done = 0;
	int stage = 0;
	int inflight[CCV_UPLOAD_STAGES] = { 0, 0 };
	while (done < size)
	{
		const size_t left = size - done;
		const size_t len = (left < chunk) ? left : chunk;
		if (inflight[stage])
		{
			// Stage is only reusable once the GPU is done copying out of it.
			if (cudaEventSynchronize(pipe->copied[stage]) != cudaSuccess)
				return 0;
			inflight[stage] = 0;
		}
		const ssize_t got = pread(fd, pipe->stage[stage], len, file_offset + (off_t)done);
		if (got != (ssize_t)len)
			return 0; // short read: let the mmap path retry the whole tensor
		if (cudaMemcpyAsync((uint8_t*)buf + done, pipe->stage[stage], len, cudaMemcpyHostToDevice, pipe->stream) != cudaSuccess)
			return 0;
		if (cudaEventRecord(pipe->copied[stage], pipe->stream) != cudaSuccess)
			return 0;
		inflight[stage] = 1;
		// Next iteration reads the other stage while this copy is still running.
		done += len;
		stage = (stage + 1) % CCV_UPLOAD_STAGES;
	}
	if (cudaStreamSynchronize(pipe->stream) != cudaSuccess)
		return 0;
	if (getenv("CCV_UPLOAD_LOG"))
	{
		clock_gettime(CLOCK_MONOTONIC, &t1);
		const double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1000000.0;
		fprintf(stderr, "ccv: upload %.1f MB in %.1f ms (%.2f GB/s, chunk %zu MB)\n",
			(double)size / 1048576.0, ms, ms > 0 ? ((double)size / 1073741824.0) / (ms / 1000.0) : 0.0, chunk / 1048576);
	}
	return 1;
}

void cufileread(const int fd, const off_t file_offset, void* const buf, const size_t size)
{
	// GPUDirect Storage (GDS) is only usable when the nvidia-fs kernel module and
	// the cuFile driver are available. On machines without them (no /dev/gds*, no
	// nvidia-fs module), cuFileHandleRegister always fails with an internal error.
	// Detect this once and fall back to the block upload instead of logging a
	// spurious error on every checkpoint load.
	static int gds_usable = -1; // -1 = probe, 0 = unavailable, 1 = usable
	if (gds_usable == -1)
	{
		CUfileError_t init = cuFileDriverOpen();
		gds_usable = (init.err == CU_FILE_SUCCESS) ? 1 : 0;
	}
	if (gds_usable != 1 && cufileupload_blocks(fd, file_offset, buf, size))
		return;
	if (gds_usable != 1)
	{
		void* bufptr = mmap(0, size, PROT_READ, MAP_PRIVATE, fd, file_offset);
		if (bufptr != MAP_FAILED)
		{
			madvise(bufptr, size, MADV_WILLNEED);
			cumemcpy(buf, CCV_TENSOR_GPU_MEMORY, bufptr, CCV_TENSOR_CPU_MEMORY, size);
			munmap(bufptr, size);
		}
		return;
	}
	CUfileDescr_t file_descr = {
		.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD,
		.handle = {
			.fd = fd,
		},
		.fs_ops = 0,
	};
	CUfileHandle_t file_handle;
	const CUfileError_t status = cuFileHandleRegister(&file_handle, &file_descr);
	if (status.err != CU_FILE_SUCCESS)
	{
		// GDS not actually usable (driver open succeeded but handle register
		// failed: no nvidia-fs / GDS device). Fall back to the block upload path.
		if (!cufileupload_blocks(fd, file_offset, buf, size))
		{
			void* bufptr = mmap(0, size, PROT_READ, MAP_PRIVATE, fd, file_offset);
			madvise(bufptr, size, MADV_WILLNEED);
			cumemcpy(buf, CCV_TENSOR_GPU_MEMORY, bufptr, CCV_TENSOR_CPU_MEMORY, size);
			munmap(bufptr, size);
		}
#ifdef __linux__
		if (getenv("CCV_FADVISE_DONTNEED"))
			posix_fadvise(fd, file_offset, size, POSIX_FADV_DONTNEED);
#endif
		return;
	}
	cuFileRead(file_handle, buf, size, file_offset, 0);
	cuFileHandleDeregister(file_handle);
}

typedef struct {
	cudaStream_t stream;
	cublasHandle_t cublas;
	struct {
		int n;
		__half* data;
	} ones_16;
	struct {
		int n;
		__nv_bfloat16* data;
	} ones_bf16;
	struct {
		int n;
		float* data;
	} ones_32;
	struct {
		int n;
		double* data;
	} ones_64;
	size_t workspace_size;
	void* workspace;
#ifdef HAVE_CUDNN
	cudnnHandle_t cudnn;
	void* rngs; // user-allocated GPU memory that will hold random number generator states.
#endif
	int mp_hook; // Hook into memory pressure, if used.
} ccv_nnc_stream_context_device_local_t;

typedef struct {
#ifdef HAVE_NCCL
	ncclComm_t* comms;
	int comm_count;
#endif
} ccv_nnc_stream_resource_container_compat_t;

typedef struct {
	ccv_nnc_stream_context_t super;
	struct {
		size_t workspace_size;
		void* workspace;
	} cpu;
	union {
		ccv_nnc_stream_context_device_local_t _inline_gpu;
		struct {
			ccv_nnc_stream_context_device_local_t* _heap_gpus;
			int _heap_gpu_size;
		};
	};
} ccv_nnc_stream_context_compat_t;

static void _ccv_nnc_device_local_drain(const int device, void* context)
{
	ccv_nnc_stream_context_device_local_t* const device_local = (ccv_nnc_stream_context_device_local_t*)context;
	if (device_local->workspace)
	{
		cufree(device, device_local->workspace);
		device_local->workspace_size = 0;
		device_local->workspace = 0;
	}
#ifdef HAVE_CUDNN
	if (device_local->cudnn)
	{
		CUDNN_ENFORCE(cudnnDestroy(device_local->cudnn));
		device_local->cudnn = 0;
	}
#endif
}

static ccv_nnc_stream_context_device_local_t* _ccv_nnc_stream_compat_device_local(ccv_nnc_stream_context_compat_t* const stream_compat)
{
	int device_id = CCV_STREAM_GET_DEVICE_ID(stream_compat->super.type);
	if (device_id == CCV_STREAM_GET_DEVICE_ID(CCV_COMPUTE_DEVICE_ANY))
	{
		CUDA_ENFORCE(cudaGetDevice(&device_id));
		if (stream_compat->_heap_gpu_size <= device_id)
		{
			if (!stream_compat->_heap_gpus)
				stream_compat->_heap_gpus = (ccv_nnc_stream_context_device_local_t*)cccalloc(device_id + 1, sizeof(ccv_nnc_stream_context_device_local_t));
			else {
				stream_compat->_heap_gpus = (ccv_nnc_stream_context_device_local_t*)ccrealloc(stream_compat->_heap_gpus, sizeof(ccv_nnc_stream_context_device_local_t) * (device_id + 1));
				memset(stream_compat->_heap_gpus + stream_compat->_heap_gpu_size, 0, sizeof(ccv_nnc_stream_context_device_local_t) * (device_id + 1 - stream_compat->_heap_gpu_size));
			}
			stream_compat->_heap_gpu_size = device_id + 1;
		}
		return stream_compat->_heap_gpus + device_id;
	} else {
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device_id)));
		return &stream_compat->_inline_gpu;
	}
}

static ccv_nnc_stream_context_compat_t* _ccv_nnc_default_stream_compat()
{
	static __thread ccv_nnc_stream_context_compat_t ccv_nnc_per_thread_gpu_stream_context = {
		.super = {
			.type = CCV_STREAM_CONTEXT_GPU | CCV_COMPUTE_DEVICE_ANY,
		},
	};
	return &ccv_nnc_per_thread_gpu_stream_context;
}

typedef struct {
	ccv_nnc_stream_signal_t super;
	cudaEvent_t event;
} ccv_nnc_stream_compat_signal_t;

ccv_nnc_stream_signal_t* ccv_nnc_init_stream_signal(ccv_nnc_stream_signal_t* const signal)
{
	assert(CCV_STREAM_GET_CONTEXT(((int*)signal)[0]) == CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_stream_compat_signal_t* compat_signal = (ccv_nnc_stream_compat_signal_t*)ccrealloc(signal, sizeof(ccv_nnc_stream_compat_signal_t));
	const int device = CCV_STREAM_GET_DEVICE_ID(compat_signal->super.type);
	CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
	CUDA_ENFORCE(cudaEventCreateWithFlags(&compat_signal->event, cudaEventDisableTiming));
	return (ccv_nnc_stream_signal_t*)compat_signal;
}

void ccv_nnc_stream_compat_emit_signal(const ccv_nnc_stream_context_t* const stream, const ccv_nnc_stream_signal_t* const signal)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	ccv_nnc_stream_compat_signal_t* compat_signal = (ccv_nnc_stream_compat_signal_t*)signal;
	CUDA_ENFORCE(cudaEventRecord(compat_signal->event, device_local->stream));
}

void ccv_nnc_stream_compat_wait_signal(const ccv_nnc_stream_context_t* const stream, const ccv_nnc_stream_signal_t* const signal)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	ccv_nnc_stream_compat_signal_t* compat_signal = (ccv_nnc_stream_compat_signal_t*)signal;
	CUDA_ENFORCE(cudaStreamWaitEvent(device_local->stream, compat_signal->event, 0));
}

void ccv_nnc_deinit_stream_signal(ccv_nnc_stream_signal_t* const signal)
{
	ccv_nnc_stream_compat_signal_t* compat_signal = (ccv_nnc_stream_compat_signal_t*)signal;
	const int device = CCV_STREAM_GET_DEVICE_ID(compat_signal->super.type);
	CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
	CUDA_ENFORCE(cudaEventDestroy(compat_signal->event));
}

int ccv_nnc_gpu_device_count(void)
{
	int count = 0;
	CUDA_ENFORCE(cudaGetDeviceCount(&count));
	return count;
}

ccv_nnc_cuda_device_prop_t ccv_nnc_gpu_device_props(void)
{
	static __thread ccv_nnc_cuda_device_prop_t* device_props = 0;
	int device_id;
	CUDA_ENFORCE(cudaGetDevice(&device_id));
	if (device_props)
		return device_props[device_id];
	device_props = (ccv_nnc_cuda_device_prop_t*)ccmalloc(sizeof(ccv_nnc_cuda_device_prop_t) * ccv_nnc_gpu_device_count());
	cudaDeviceProp prop;
	CUDA_ENFORCE(cudaGetDeviceProperties(&prop, device_id));
	ccv_nnc_cuda_device_prop_t device_prop;
	device_prop.major = prop.major;
	device_prop.minor = prop.minor;
	device_prop.multi_processor_count = prop.multiProcessorCount;
	device_props[device_id] = device_prop;
	return device_prop;
}

extern "C" int ccv_cuda_is_sm8x(void)
{
	const ccv_nnc_cuda_device_prop_t props = ccv_nnc_gpu_device_props();
	return props.major == 8 && props.minor > 0;
}

extern "C" int ccv_cuda_is_sm75(void)
{
	const ccv_nnc_cuda_device_prop_t props = ccv_nnc_gpu_device_props();
	return props.major == 7 && props.minor == 5;
}

ccv_nnc_stream_context_t* ccv_nnc_init_stream_context(ccv_nnc_stream_context_t* const stream_context)
{
	assert(CCV_STREAM_GET_CONTEXT(((int*)stream_context)[0]) == CCV_STREAM_CONTEXT_GPU);
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)ccrealloc(stream_context, sizeof(ccv_nnc_stream_context_compat_t));
	const ccv_nnc_stream_context_t super = stream_compat->super;
	memset(stream_compat, 0, sizeof(ccv_nnc_stream_context_compat_t));
	stream_compat->super = super;
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	CUDA_ENFORCE(cudaStreamCreate(&device_local->stream));
	return (ccv_nnc_stream_context_t*)stream_compat;
}

// ---------------------------------------------------------------------------
// VRAM budget accounting (SM75 / 11.2 GB box).
//
// The resident set (text encoder 8.78 GB + DiT 4.12 GB + VAE 0.66 GB = 13.56 GB)
// does not fit in 11.0 GB usable VRAM.  When it exceeds, WSL2/WDDM silently
// pages tensors out to host memory and every later use pays a page-fault round
// trip -- measured at ~30 MB/s effective (8.7 GB / 283.87 s), which shows up as
// "100% util, 77 W" and turns a 6 s stage into 280 s.  Nothing in ccv can stop
// another graph from staying resident, but it can keep an explicit budget so the
// parts that *can* adapt (INT8 decode-cache admission, per-stage logging) ask
// first instead of discovering it through paging.
//
//   CCV_VRAM_BUDGET_MB : budget in MiB, default = total - 512 MiB headroom.
//   CCV_VRAM_DIAG=1    : log every guarded site with used/free numbers.
// ---------------------------------------------------------------------------
static size_t s_ccv_nnc_vram_total = 0;
static size_t s_ccv_nnc_vram_budget = 0;
static int s_ccv_nnc_vram_inited = 0;
static int s_ccv_nnc_vram_diag = 0;

static void _ccv_nnc_vram_ensure_init(void)
{
	if (s_ccv_nnc_vram_inited)
		return;
	s_ccv_nnc_vram_inited = 1;
	size_t free_bytes = 0, total_bytes = 0;
	if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
		return;
	s_ccv_nnc_vram_total = total_bytes;
	const char* const env = getenv("CCV_VRAM_BUDGET_MB");
	const long long mb = env ? atoll(env) : 0;
	size_t budget = mb > 0 ? (size_t)mb * 1024 * 1024 : 0;
	if (!budget)
		budget = total_bytes > (size_t)512 * 1024 * 1024 ? total_bytes - (size_t)512 * 1024 * 1024 : total_bytes;
	if (budget > total_bytes)
		budget = total_bytes;
	s_ccv_nnc_vram_budget = budget;
	s_ccv_nnc_vram_diag = getenv("CCV_VRAM_DIAG") ? 1 : 0;
	fprintf(stderr, "[VRAM] total=%dMB budget=%dMB\n", (int)(total_bytes >> 20), (int)(budget >> 20));
}

size_t ccv_nnc_vram_used_bytes(void)
{
	_ccv_nnc_vram_ensure_init();
	size_t free_bytes = 0, total_bytes = 0;
	if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
		return 0;
	return total_bytes - free_bytes;
}

size_t ccv_nnc_vram_budget_bytes(void)
{
	_ccv_nnc_vram_ensure_init();
	return s_ccv_nnc_vram_budget;
}

int ccv_nnc_vram_over_budget(const size_t extra_bytes)
{
	_ccv_nnc_vram_ensure_init();
	if (!s_ccv_nnc_vram_total)
		return 0;
	size_t free_bytes = 0, total_bytes = 0;
	if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
		return 0;
	const size_t headroom = (size_t)512 * 1024 * 1024;
	if (extra_bytes + headroom > free_bytes)
		return 1;
	return (total_bytes - free_bytes) + extra_bytes > s_ccv_nnc_vram_budget;
}

void ccv_nnc_vram_report(const char* const site, const size_t need_bytes)
{
	_ccv_nnc_vram_ensure_init();
	size_t free_bytes = 0, total_bytes = 0;
	if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
		return;
	const int over = ccv_nnc_vram_over_budget(need_bytes);
	if (!over && !s_ccv_nnc_vram_diag)
		return;
	fprintf(stderr, "[VRAM] %s need=%dMB used=%dMB free=%dMB budget=%dMB %s\n",
		site, (int)(need_bytes >> 20), (int)((total_bytes - free_bytes) >> 20),
		(int)(free_bytes >> 20), (int)(s_ccv_nnc_vram_budget >> 20), over ? "OVER" : "ok");
}

// Hard stop instead of paging.  On WSL2/WDDM an over-committed allocation does not
// fail with cudaErrorMemoryAllocation: the driver silently evicts resident tensors
// into host memory, throughput collapses to ~30 MB/s and Windows itself becomes
// unresponsive (the whole box has to be rebooted).  So the guard refuses up front.
static int s_ccv_nnc_vram_hard = -1;
static size_t s_ccv_nnc_vram_cap = 0;

static void _ccv_nnc_vram_hard_init(void)
{
	if (s_ccv_nnc_vram_hard >= 0)
		return;
	const char* const env = getenv("CCV_VRAM_HARD");
	s_ccv_nnc_vram_hard = env ? (atoi(env) != 0) : 1;
	_ccv_nnc_vram_ensure_init();
	if (!s_ccv_nnc_vram_total)
	{
		s_ccv_nnc_vram_hard = 0;
		return;
	}
	const char* const mb = getenv("CCV_VRAM_HARD_MB");
	const long long cap_mb = mb ? atoll(mb) : 0;
	if (cap_mb > 0)
		s_ccv_nnc_vram_cap = (size_t)cap_mb * 1024 * 1024;
	else
	{ // Leave 768 MB for the driver / WDDM bookkeeping / the desktop compositor.
		const size_t reserve = (size_t)768 * 1024 * 1024;
		s_ccv_nnc_vram_cap = s_ccv_nnc_vram_total > reserve ? s_ccv_nnc_vram_total - reserve : s_ccv_nnc_vram_total;
	}
	if (s_ccv_nnc_vram_cap > s_ccv_nnc_vram_total)
		s_ccv_nnc_vram_cap = s_ccv_nnc_vram_total;
	fprintf(stderr, "[VRAM] hard guard=%s cap=%dMB (total=%dMB)\n", s_ccv_nnc_vram_hard ? "on" : "off",
		(int)(s_ccv_nnc_vram_cap >> 20), (int)(s_ccv_nnc_vram_total >> 20));
}

static void* s_ccv_nnc_vram_reserve = 0;
static size_t s_ccv_nnc_vram_reserve_size = 0;
static int s_ccv_nnc_vram_reserve_state = 0; // 0 unknown, 1 held, 2 released
// Registered by whichever cache can hand GPU memory back on demand.
static size_t (*s_ccv_nnc_vram_evict_hook)(size_t need_bytes) = 0;

void ccv_nnc_vram_set_evict_hook(size_t (*fn)(size_t need_bytes))
{
	s_ccv_nnc_vram_evict_hook = fn;
	if (fn)
		_ccv_nnc_vram_hard_init();
}

size_t ccv_nnc_vram_reclaimable_bytes(void)
{
	return s_ccv_nnc_vram_evict_hook ? s_ccv_nnc_vram_evict_hook(0) : 0;
}

// The guard used to abort whenever a tiny allocation could not be served with a 512 MB
// cushion still free.  That turned a 4 MB cuBLAS workspace growth into a SIGABRT in the
// middle of the graph (the process then looks hung to the client).  Materialize that
// cushion instead: keep an emergency block, hand it back to the driver the first time a
// small allocation would otherwise fail, and never abort for small requests again.
static void _ccv_nnc_vram_reserve_init(void)
{
	if (s_ccv_nnc_vram_reserve_state != 0)
		return;
	s_ccv_nnc_vram_reserve_state = 1;
	const char* const env = getenv("CCV_VRAM_RESERVE_MB");
	long long mb = env ? atoll(env) : 0;
	if (mb <= 0)
		mb = 768;
	s_ccv_nnc_vram_reserve_size = (size_t)mb * 1024 * 1024;
	if (cudaMalloc(&s_ccv_nnc_vram_reserve, s_ccv_nnc_vram_reserve_size) != cudaSuccess)
	{
		s_ccv_nnc_vram_reserve = 0;
		s_ccv_nnc_vram_reserve_size = 0;
		s_ccv_nnc_vram_reserve_state = 2;
		return;
	}
	fprintf(stderr, "[VRAM] emergency reserve held=%ldMB\n", (long)(s_ccv_nnc_vram_reserve_size >> 20));
}

static int _ccv_nnc_vram_release_reserve(void)
{
	if (s_ccv_nnc_vram_reserve_state == 2)
		return 0;
	if (s_ccv_nnc_vram_reserve_state == 0)
		_ccv_nnc_vram_reserve_init();
	if (!s_ccv_nnc_vram_reserve)
		return 0;
	cudaFree(s_ccv_nnc_vram_reserve);
	s_ccv_nnc_vram_reserve = 0;
	s_ccv_nnc_vram_reserve_state = 2;
	fprintf(stderr, "[VRAM] emergency reserve released=%ldMB\n", (long)(s_ccv_nnc_vram_reserve_size >> 20));
	fflush(stderr);
	return 1;
}

static void _ccv_nnc_vram_guard_impl(const char* const site, const size_t need_bytes, const size_t reclaim_bytes)
{
	if (need_bytes == 0)
		return;
	_ccv_nnc_vram_hard_init();
	if (!s_ccv_nnc_vram_hard)
		return;
	_ccv_nnc_vram_reserve_init();
	size_t free_bytes = 0, total_bytes = 0;
	if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess)
		return;
	// WDDM paging starts as soon as an allocation can no longer be served from what is
	// actually free, so the free list is the only hard boundary.  The cap is a *budget*,
	// not a physical fact: with a resident 8.6 GiB text encoder the card keeps ~1 GiB free,
	// and the old test aborted a <1 MiB allocation because the accounting said
	// 10219 > 10200 while 1044 MiB were genuinely free.  Crossing the budget is reported
	// below and allowed; only crossing physical free is fatal.
	const size_t headroom = (size_t)512 * 1024 * 1024;
	const size_t used = total_bytes - free_bytes;
	// reclaim_bytes is the resident block this call is about to release (the per-stream
	// workspace pool being replaced).  Charging the outgoing block and the incoming
	// request at the same time made the first *warm* request look like it needed a whole
	// extra pool, so the process aborted on its second generation.
	const size_t used_after = used > reclaim_bytes ? used - reclaim_bytes : 0;
	const size_t free_after = free_bytes + reclaim_bytes;
	if (need_bytes + headroom <= free_after)
	{
		if (reclaim_bytes > 0)
			fprintf(stderr, "[VRAM] grow site=%s net=%ldMB reclaim=%ldMB used=%ldMB->%ldMB free=%ldMB->%ldMB cap=%ldMB\n",
				(site ? site : "?"), (long)(need_bytes >> 20), (long)(reclaim_bytes >> 20),
				(long)(used >> 20), (long)((used_after + need_bytes) >> 20),
				(long)(free_bytes >> 20), (long)((free_after - need_bytes) >> 20),
				(long)(s_ccv_nnc_vram_cap >> 20));
		return;
	}
	// A few-MB request (cuBLAS workspace, a scale vector, a 1-row tensor) must never
	// trip the guard: the 512 MB cushion exists to keep big activations away from WDDM
	// paging, not to reject a 4 MB allocation when the card still has 500 MB free.
	// Measured on the 11 GB card: used=10752MB free=511MB, need < 1MB -> abort, which
	// killed the whole graph and looked like a hang to the client.
	if (need_bytes <= (size_t)64 * 1024 * 1024 && need_bytes + (size_t)32 * 1024 * 1024 <= free_after)
	{
		fprintf(stderr, "[VRAM] tight site=%s net=%ldKB free=%ldMB under %ldMB cushion, served\n",
			(site ? site : "?"), (long)(need_bytes >> 10), (long)(free_after >> 20), (long)(headroom >> 20));
		fflush(stderr);
		return;
	}
	// Reclaimable caches (the decoded INT8 weight pool) are pure speed: dropping them
	// costs a re-decode on the next step, while refusing the allocation kills the
	// request we are in the middle of.  Ask for exactly the hole we are missing.
	if (s_ccv_nnc_vram_evict_hook)
	{
		const size_t want = need_bytes + headroom;
		const size_t hole = want > free_after ? want - free_after : 0;
		if (hole > 0)
		{
			const size_t got = s_ccv_nnc_vram_evict_hook(hole);
			if (got > 0)
			{
				size_t free2 = 0, total2 = 0;
				if (cudaMemGetInfo(&free2, &total2) == cudaSuccess)
				{
					if (need_bytes + headroom <= free2 + reclaim_bytes ||
						(need_bytes <= (size_t)64 * 1024 * 1024 && need_bytes + (size_t)32 * 1024 * 1024 <= free2 + reclaim_bytes))
					{
						fprintf(stderr, "[VRAM] reclaimed site=%s net=%ldMB evicted=%ldMB free=%ldMB cap=%ldMB\n",
							(site ? site : "?"), (long)(need_bytes >> 20), (long)(got >> 20),
							(long)(free2 >> 20), (long)(s_ccv_nnc_vram_cap >> 20));
						fflush(stderr);
						return;
					}
				}
			}
		}
	}
	// Small requests (cuBLAS workspaces, tiny activations) only need a few MB: give back the
	// emergency block and let them through instead of killing the graph.
	if (need_bytes <= (size_t)256 * 1024 * 1024 && _ccv_nnc_vram_release_reserve())
	{
		if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && need_bytes + (size_t)64 * 1024 * 1024 <= free_bytes)
		{
			fprintf(stderr, "[VRAM] grow site=%s net=%ldMB served by reserve free=%ldMB\n",
				(site ? site : "?"), (long)(need_bytes >> 20), (long)(free_bytes >> 20));
			fflush(stderr);
			return;
		}
	}
	fprintf(stderr, "[VRAM-STOP] site=%s net=%ldMB reclaim=%ldMB used=%ldMB->%ldMB free=%ldMB cap=%ldMB -- refusing to over-commit (WDDM paging would freeze the host)\n",
		(site ? site : "?"), (long)(need_bytes >> 20), (long)(reclaim_bytes >> 20),
		(long)(used >> 20), (long)((used_after + need_bytes) >> 20), (long)(free_bytes >> 20),
		(long)(s_ccv_nnc_vram_cap >> 20));
	fflush(stderr);
	// Nothing is over-committed yet, so draining is cheap normally and keeps the WSL
	// driver from being torn down with queued work still in flight.
	cudaDeviceSynchronize();
	abort();
}

// Public entry point keeps the original two-argument contract; the workspace pool
// growth path below routes through the reclaim-aware variant instead.
void ccv_nnc_vram_guard(const char* const site, const size_t need_bytes)
{
	_ccv_nnc_vram_guard_impl(site, need_bytes, 0);
}

void* ccv_nnc_stream_compat_get_workspace(const ccv_nnc_stream_context_t* const stream_context, const size_t workspace_size, const int mem)
{
	if (workspace_size <= 0)
		return 0;
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	if (mem == CCV_TENSOR_CPU_MEMORY)
	{
		if (stream_compat->cpu.workspace_size >= workspace_size)
			return stream_compat->cpu.workspace;
		stream_compat->cpu.workspace_size = workspace_size;
		if (stream_compat->cpu.workspace)
			ccfree(stream_compat->cpu.workspace);
		stream_compat->cpu.workspace = 0;
		const int success = ccmemalign(&stream_compat->cpu.workspace, 64, workspace_size);
		return success != 0 ? 0 : stream_compat->cpu.workspace;
	} else if (mem == CCV_TENSOR_GPU_MEMORY) {
		ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
		if (device_local->workspace_size >= workspace_size)
			return device_local->workspace;
		// Growing the persistent per-stream pool is the moment where residency
		// crosses the budget on this box, so account it here.
		const size_t prev_workspace = device_local->workspace_size;
		_ccv_nnc_vram_guard_impl("workspace", workspace_size - prev_workspace, prev_workspace);
		ccv_nnc_vram_report("workspace", workspace_size);
		int device_id;
		CUDA_ENFORCE(cudaGetDevice(&device_id));
		device_id = cudevicereversemap(device_id);
		device_local->workspace_size = workspace_size;
		if (device_local->workspace)
			CUDA_ENFORCE(cudaFree(device_local->workspace));
		device_local->workspace = 0;
		device_local->workspace = cumalloc(device_id, workspace_size);
		if (!device_local->workspace)
		{
			// Otherwise the first kernel touching this workspace writes through NULL, which
			// shows up as a driver-level fault rather than a diagnosable allocation failure.
			fprintf(stderr, "[VRAM-FAIL] workspace %ldMB alloc returned NULL (reclaimed %ldMB)\n",
				(long)(workspace_size >> 20), (long)(prev_workspace >> 20));
			fflush(stderr);
			device_local->workspace_size = 0;
			return 0;
		}
		if (!device_local->mp_hook)
			device_local->mp_hook = curegmp(device_id, _ccv_nnc_device_local_drain, device_local) + 1;
		return device_local->workspace;
	}
	return 0;
}

void ccv_nnc_stream_compat_drain(ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	if (stream_compat->cpu.workspace)
	{
		ccfree(stream_compat->cpu.workspace);
		stream_compat->cpu.workspace = 0;
		stream_compat->cpu.workspace_size = 0;
	}
	const int device = CCV_STREAM_GET_DEVICE_ID(stream_compat->super.type);
	if (device == CCV_STREAM_GET_DEVICE_ID(CCV_COMPUTE_DEVICE_ANY))
	{
		int i;
		for (i = 0; i < stream_compat->_heap_gpu_size; i++)
			if (stream_compat->_heap_gpus[i].workspace)
			{
				CUDA_ENFORCE(cudaSetDevice(i));
				CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].workspace));
				stream_compat->_heap_gpus[i].workspace = 0;
				stream_compat->_heap_gpus[i].workspace_size = 0;
			}
	} else if (stream_compat->_inline_gpu.workspace) {
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
		CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.workspace));
		stream_compat->_inline_gpu.workspace = 0;
		stream_compat->_inline_gpu.workspace_size = 0;
	}
}

void ccv_nnc_stream_compat_commit(ccv_nnc_stream_context_t* const stream_context)
{
	// CUDA backend ops submit work eagerly to the underlying cudaStream_t.
}

void ccv_nnc_synchronize_stream_context(const ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	CUDA_ENFORCE(cudaStreamSynchronize(device_local->stream));
}

typedef struct {
	ccv_nnc_async_callback_t async;
	ccv_nnc_async_callback_f fn;
} ccv_nnc_compat_callback_t;

#if CUDA_VERSION >= 10000
static void _co_stream_compat_callback(void* userdata)
#else
static void _co_stream_compat_callback(cudaStream_t stream, cudaError_t status, void* userdata)
#endif
{
	ccv_nnc_compat_callback_t* const callback = (ccv_nnc_compat_callback_t*)userdata;
	callback->fn(&callback->async);
}

void ccv_nnc_stream_compat_add_callback(ccv_nnc_stream_context_t* const stream, const ccv_nnc_callback_f callback, const ccv_nnc_async_callback_f async_callback, void* const callback_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream;
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	// If the stream is completed, no need to wait.
	if (cudaStreamQuery(device_local->stream) == cudaSuccess)
	{
		callback(callback_context);
		return;
	}
	ccv_nnc_compat_callback_t* const ctx = (ccv_nnc_compat_callback_t*)ccmalloc(sizeof(ccv_nnc_compat_callback_t));
	ctx->fn = async_callback;
	ctx->async.fn = callback;
	ctx->async.callback_context = callback_context;
#if CUDA_VERSION >= 10000
	cudaLaunchHostFunc(device_local->stream, _co_stream_compat_callback, ctx);
#else
	cudaStreamAddCallback(device_local->stream, _co_stream_compat_callback, ctx, 0);
#endif
}

#if CUDA_VERSION >= 10000
static void _co_stream_compat_resume(void* userdata)
#else
static void _co_stream_compat_resume(cudaStream_t stream, cudaError_t status, void* userdata)
#endif
{
	co_routine_t* const task = (co_routine_t*)userdata;
	co_scheduler_t* const scheduler = task->scheduler;
	pthread_mutex_lock(&scheduler->mutex);
	_co_prepend_task(scheduler, task);
	--scheduler->stream_await_count;
	pthread_cond_signal(&scheduler->wait);
	pthread_mutex_unlock(&scheduler->mutex);
}

int co_stream_compat_await(co_routine_t* const self, ccv_nnc_stream_context_t* const stream)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream;
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	// If the stream is completed, no need to wait.
	if (cudaStreamQuery(device_local->stream) == cudaSuccess)
		return 1;
	co_scheduler_t* const scheduler = self->scheduler;
	pthread_mutex_lock(&scheduler->mutex);
	++scheduler->stream_await_count;
#if CUDA_VERSION >= 10000
	cudaLaunchHostFunc(device_local->stream, _co_stream_compat_resume, self);
#else
	cudaStreamAddCallback(device_local->stream, _co_stream_compat_resume, self, 0);
#endif
	pthread_mutex_unlock(&scheduler->mutex);
	return 0;
}

void ccv_nnc_deinit_stream_context(ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (stream_compat->cpu.workspace)
		ccfree(stream_compat->cpu.workspace);
	const int device = CCV_STREAM_GET_DEVICE_ID(stream_compat->super.type);
	if (device == CCV_STREAM_GET_DEVICE_ID(CCV_COMPUTE_DEVICE_ANY))
	{
		int i;
		for (i = 0; i < stream_compat->_heap_gpu_size; i++)
			if (stream_compat->_heap_gpus[i].workspace)
			{
				CUDA_ENFORCE(cudaSetDevice(i));
				if (stream_compat->_heap_gpus[i].workspace)
					CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].workspace));
				CUDA_ENFORCE(cudaStreamDestroy(stream_compat->_heap_gpus[i].stream));
				assert(!stream_compat->_heap_gpus[i].cublas);
				if (stream_compat->_heap_gpus[i].ones_16.data)
					CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].ones_16.data));
				if (stream_compat->_heap_gpus[i].ones_bf16.data)
					CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].ones_bf16.data));
				if (stream_compat->_heap_gpus[i].ones_32.data)
					CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].ones_32.data));
				if (stream_compat->_heap_gpus[i].ones_64.data)
					CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].ones_64.data));
#ifdef HAVE_CUDNN
				if (stream_compat->_heap_gpus[i].cudnn)
					cudnn_save(stream_compat->super.type, stream_compat->_heap_gpus[i].cudnn);
				if (stream_compat->_heap_gpus[i].rngs)
					CUDA_ENFORCE(cudaFree(stream_compat->_heap_gpus[i].rngs));
#endif
				if (stream_compat->_heap_gpus[i].mp_hook)
					cuunregmp(stream_compat->_heap_gpus[i].mp_hook - 1);
			}
	} else {
		CUDA_ENFORCE(cudaSetDevice(cudevicemap(device)));
		if (stream_compat->_inline_gpu.workspace)
		{
			CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.workspace));
		}
		CUDA_ENFORCE(cudaStreamDestroy(stream_compat->_inline_gpu.stream));
		assert(!stream_compat->_inline_gpu.cublas);
		if (stream_compat->_inline_gpu.ones_16.data)
			CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.ones_16.data));
		if (stream_compat->_inline_gpu.ones_bf16.data)
			CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.ones_bf16.data));
		if (stream_compat->_inline_gpu.ones_32.data)
			CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.ones_32.data));
		if (stream_compat->_inline_gpu.ones_64.data)
			CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.ones_64.data));
#ifdef HAVE_CUDNN
		if (stream_compat->_inline_gpu.cudnn)
			cudnn_save(stream_compat->super.type, stream_compat->_inline_gpu.cudnn);
		if (stream_compat->_inline_gpu.rngs)
			CUDA_ENFORCE(cudaFree(stream_compat->_inline_gpu.rngs));
#endif
		if (stream_compat->_inline_gpu.mp_hook)
			cuunregmp(stream_compat->_inline_gpu.mp_hook - 1);
	}
#ifdef HAVE_NCCL
	if (stream_compat->super._inline_container[0])
	{
		ccv_nnc_stream_resource_container_compat_t* const resource_container_compat = (ccv_nnc_stream_resource_container_compat_t*)stream_compat->super._inline_container[0];
		if (resource_container_compat->comms)
		{
			int i;
			for (i = 0; i < resource_container_compat->comm_count; i++)
				NCCL_ENFORCE(ncclCommDestroy(resource_container_compat->comms[i]));
			ccfree(resource_container_compat->comms);
		}
		ccfree(resource_container_compat);
	}
#endif
}

int ccv_nnc_stream_context_get_device(const ccv_nnc_stream_context_t* const stream_context)
{
	if (!stream_context)
	{
		int device = 0;
		CUDA_ENFORCE(cudaGetDevice(&device));
		device = cudevicereversemap(device);
		return device;
	}
	const ccv_nnc_stream_context_compat_t* stream_compat = (const ccv_nnc_stream_context_compat_t*)stream_context;
	return CCV_STREAM_GET_DEVICE_ID(stream_compat->super.type);
}

cudaStream_t ccv_nnc_stream_context_get_stream(const ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	return device_local->stream;
}

cublasHandle_t ccv_nnc_stream_context_get_cublas(const ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	ccv_nnc_stream_context_compat_t* const default_stream_compat = _ccv_nnc_default_stream_compat();
	if (!stream_compat)
		stream_compat = default_stream_compat;
	// In this way, if stream_compat is available, we switched the device to that device.
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	// And then fetch default device local for device specific cublas context.
	ccv_nnc_stream_context_device_local_t* const default_device_local = _ccv_nnc_stream_compat_device_local(default_stream_compat);
	if (!default_device_local->cublas)
		default_device_local->cublas = cublas_get(default_stream_compat->super.type);
	CUBLAS_ENFORCE(cublasSetStream(default_device_local->cublas, device_local->stream));
	return default_device_local->cublas;
}

void ccv_nnc_tensor_prefetch_async(ccv_nnc_tensor_t* const tensor, const ccv_nnc_stream_context_t* const stream_context)
{
	// No prefetch if it is not "mapped" memory (allocated by cudaMallocManaged).
	if (CCV_IS_TENSOR_VIEW(tensor) || !(tensor->type & CCV_MAPPED_MEM))
		return;
	cudaStream_t stream = ccv_nnc_stream_context_get_stream(stream_context);
#if CUDA_VERSION >= 13000
	cudaMemLocation location = { .type = cudaMemLocationTypeDevice,
	                             .id = cudevicemap(CCV_TENSOR_GET_DEVICE_ID(tensor->info.type)) };
	cudaMemPrefetchAsync(tensor->data.u8, ccv_nnc_tensor_data_size(tensor->info), location, 0, stream);
#else
	cudaMemPrefetchAsync(tensor->data.u8, ccv_nnc_tensor_data_size(tensor->info), cudevicemap(CCV_TENSOR_GET_DEVICE_ID(tensor->info.type)), stream);
#endif
}

void ccv_nnc_stream_context_set_cublas_workspace(cublasHandle_t cublas, const ccv_nnc_stream_context_t* const stream_context, size_t workspace_size)
{
#if CUDA_VERSION >= 11000
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	void* const workspace = ccv_nnc_stream_compat_get_workspace(stream_context, workspace_size, CCV_TENSOR_GPU_MEMORY);
	cublasSetWorkspace(cublas, workspace, workspace_size);
#endif
}

size_t ccv_nnc_cublas_workspace_size_in_bytes(const ccv_nnc_tensor_t* const* const inputs, const int input_size, const ccv_nnc_tensor_t* const* const outputs, const int output_size)
{
#if CUDA_VERSION >= 11000
	int i;
	size_t max_tensor_count = 0;
	for (i = 0; i < input_size; i++)
		if (inputs[i])
			max_tensor_count = ccv_max(max_tensor_count, ccv_nnc_tensor_count(inputs[i]->info));
	for (i = 0; i < output_size; i++)
		if (outputs[i])
			max_tensor_count = ccv_max(max_tensor_count, ccv_nnc_tensor_count(outputs[i]->info));
	return ccv_min(ccv_max(((sizeof(float) * max_tensor_count + 255) / 256) * 256, 16 * 1024), CUBLAS_DEFAULT_WORKSPACE_SIZE_IN_BYTES);
#else
	return 0;
#endif
}

// A simple kernel to set all values to 1.
template<typename NUM>
__global__ static void _ones(NUM* x, int n)
{
	const int thidx = blockIdx.x * blockDim.x + threadIdx.x;
	if (thidx < n)
		x[thidx] = 1.;
}

template<typename ONES>
static void* _ccv_nnc_stream_context_get_ones(ONES &device_ones, const int n, cudaStream_t &stream)
{
	if (!device_ones.data || n > device_ones.n)
	{
		if (device_ones.data)
			cudaFree(device_ones.data);
		device_ones.n = n;
		cudaMalloc(&device_ones.data, sizeof(device_ones.data[0]) * n);
		if (!device_ones.data)
		{
			cutrigmp(); // Trigger memory pressure. And then do it again.
			CUDA_ENFORCE(cudaMalloc(&device_ones.data, sizeof(device_ones.data[0]) * n));
		}
		const int block_x = (n + 255) >> 8;
		_ones<<<block_x, 256, 0, stream>>>(device_ones.data, n);
	}
	return device_ones.data;
}

void* ccv_nnc_stream_context_get_ones(const ccv_nnc_stream_context_t* const stream_context, const int n, int datatype)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	if (CCV_GET_DATA_TYPE(datatype) == CCV_QX)
		datatype = (datatype & 0xff) << 12;
	switch (datatype)
	{
		case CCV_16F:
			return _ccv_nnc_stream_context_get_ones(device_local->ones_16, n, device_local->stream);
		case CCV_16BF:
			return _ccv_nnc_stream_context_get_ones(device_local->ones_bf16, n, device_local->stream);
		case CCV_64F:
			return _ccv_nnc_stream_context_get_ones(device_local->ones_64, n, device_local->stream);
		case CCV_32F:
		default:
			return _ccv_nnc_stream_context_get_ones(device_local->ones_32, n, device_local->stream);
	}
}

cudaDataType_t ccv_nnc_cuda_datatype(int datatype)
{
	if (CCV_GET_DATA_TYPE(datatype) == CCV_QX)
		datatype = (datatype & 0xff) << 12;
	switch (datatype)
	{
		case CCV_8U:
			return CUDA_R_8I;
		case CCV_32S:
			return CUDA_R_32F;
		case CCV_16F:
			return CUDA_R_16F;
		case CCV_16BF:
			return CUDA_R_16BF;
		case CCV_32F:
			return CUDA_R_32F;
		case CCV_64F:
			return CUDA_R_64F;
	}
	return CUDA_R_32F;
}

cublasComputeType_t ccv_nnc_cuda_compute_datatype(int datatype, const int reduced_precision)
{
	if (CCV_GET_DATA_TYPE(datatype) == CCV_QX)
		datatype = (datatype & 0xff) << 12;
	switch (datatype)
	{
		case CCV_8U:
		case CCV_32S:
			return CUBLAS_COMPUTE_32F;
		case CCV_16F:
			return reduced_precision ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
		case CCV_16BF:
			return CUBLAS_COMPUTE_32F;
		case CCV_32F:
			return CUBLAS_COMPUTE_32F;
		case CCV_64F:
			return CUBLAS_COMPUTE_64F;
	}
	return CUBLAS_COMPUTE_32F;
}

#ifdef HAVE_CUDNN

cudnnDataType_t ccv_nnc_cudnn_datatype(int datatype)
{
	if (CCV_GET_DATA_TYPE(datatype) == CCV_QX)
		datatype = (datatype & 0xff) << 12;
	switch (datatype)
	{
		case CCV_8U:
			return CUDNN_DATA_INT8;
		case CCV_32S:
			return CUDNN_DATA_INT32;
		case CCV_16F:
			return CUDNN_DATA_HALF;
		case CCV_16BF:
			return CUDNN_DATA_BFLOAT16;
		case CCV_32F:
			return CUDNN_DATA_FLOAT;
		case CCV_64F:
			return CUDNN_DATA_DOUBLE;
	}
	return CUDNN_DATA_FLOAT;
}

cudnnHandle_t ccv_nnc_stream_context_get_cudnn(const ccv_nnc_stream_context_t* const stream_context)
{
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	if (!device_local->cudnn)
	{
		device_local->cudnn = cudnn_get(stream_compat->super.type);
		CUDNN_ENFORCE(cudnnSetStream(device_local->cudnn, device_local->stream));
		if (!device_local->mp_hook)
		{
			int device_id;
			CUDA_ENFORCE(cudaGetDevice(&device_id));
			device_id = cudevicereversemap(device_id);
			device_local->mp_hook = curegmp(device_id, _ccv_nnc_device_local_drain, device_local) + 1;
		}
	}
	return device_local->cudnn;
}

cudnnActivationDescriptor_t ccv_nnc_stream_context_get_activation_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnActivationDescriptor_t desc;
	cudnnCreateActivationDescriptor(&desc);
	return desc;
}

cudnnConvolutionDescriptor_t ccv_nnc_stream_context_get_convolution_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnConvolutionDescriptor_t desc;
	cudnnCreateConvolutionDescriptor(&desc);
	return desc;
}

cudnnDropoutDescriptor_t ccv_nnc_stream_context_get_dropout_descriptor(const ccv_nnc_stream_context_t* const stream_context, const float p)
{
	cudnnDropoutDescriptor_t desc;
	cudnnCreateDropoutDescriptor(&desc);
	cudnnHandle_t cudnn = ccv_nnc_stream_context_get_cudnn(stream_context);
	ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream_context;
	if (!stream_compat)
		stream_compat = _ccv_nnc_default_stream_compat();
	ccv_nnc_stream_context_device_local_t* const device_local = _ccv_nnc_stream_compat_device_local(stream_compat);
	size_t state_size;
	cudnnDropoutGetStatesSize(cudnn, &state_size);
	const uint64_t seed = ccv_nnc_stream_context_genrand_uint32((ccv_nnc_stream_context_t*)stream_compat);
	if (device_local->rngs)
	{
#if CUDNN_VERSION >= 7100
		cudnnRestoreDropoutDescriptor(desc, cudnn, p, device_local->rngs, state_size, seed);
#else
		cudnnSetDropoutDescriptor(desc, cudnn, p, device_local->rngs, state_size, seed);
#endif
	} else {
		CUDA_ENFORCE(cudaMalloc(&device_local->rngs, state_size));
		cudnnSetDropoutDescriptor(desc, cudnn, p, device_local->rngs, state_size, seed);
	}
	return desc;
}

cudnnFilterDescriptor_t ccv_nnc_stream_context_get_filter_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnFilterDescriptor_t desc;
	cudnnCreateFilterDescriptor(&desc);
	return desc;
}

cudnnOpTensorDescriptor_t ccv_nnc_stream_context_get_op_tensor_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnOpTensorDescriptor_t desc;
	cudnnCreateOpTensorDescriptor(&desc);
	return desc;
}

cudnnPoolingDescriptor_t ccv_nnc_stream_context_get_pooling_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnPoolingDescriptor_t desc;
	cudnnCreatePoolingDescriptor(&desc);
	return desc;
}

cudnnReduceTensorDescriptor_t ccv_nnc_stream_context_get_reduce_tensor_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnReduceTensorDescriptor_t desc;
	cudnnCreateReduceTensorDescriptor(&desc);
	return desc;
}

cudnnRNNDescriptor_t ccv_nnc_stream_context_get_rnn_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnRNNDescriptor_t desc;
	cudnnCreateRNNDescriptor(&desc);
	return desc;
}

cudnnRNNDataDescriptor_t ccv_nnc_stream_context_get_rnn_data_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnRNNDataDescriptor_t desc;
	cudnnCreateRNNDataDescriptor(&desc);
	return desc;
}

cudnnTensorDescriptor_t ccv_nnc_stream_context_get_tensor_descriptor(const ccv_nnc_stream_context_t* const stream_context)
{
	cudnnTensorDescriptor_t desc;
	cudnnCreateTensorDescriptor(&desc);
	return desc;
}

void ccv_nnc_stream_context_return_activation_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnActivationDescriptor_t activation_desc)
{
	cudnnDestroyActivationDescriptor(activation_desc);
}

void ccv_nnc_stream_context_return_convolution_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnConvolutionDescriptor_t convolution_desc)
{
	cudnnDestroyConvolutionDescriptor(convolution_desc);
}

void ccv_nnc_stream_context_return_dropout_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnDropoutDescriptor_t dropout_desc)
{
	cudnnDestroyDropoutDescriptor(dropout_desc);
}

void ccv_nnc_stream_context_return_filter_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnFilterDescriptor_t filter_desc)
{
	cudnnDestroyFilterDescriptor(filter_desc);
}

void ccv_nnc_stream_context_return_op_tensor_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnOpTensorDescriptor_t op_tensor_desc)
{
	cudnnDestroyOpTensorDescriptor(op_tensor_desc);
}

void ccv_nnc_stream_context_return_pooling_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnPoolingDescriptor_t pooling_desc)
{
	cudnnDestroyPoolingDescriptor(pooling_desc);
}

void  ccv_nnc_stream_context_return_rnn_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnRNNDescriptor_t rnn_desc)
{
	cudnnDestroyRNNDescriptor(rnn_desc);
}

void  ccv_nnc_stream_context_return_rnn_data_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnRNNDataDescriptor_t rnn_data_desc)
{
	cudnnDestroyRNNDataDescriptor(rnn_data_desc);
}

void ccv_nnc_stream_context_return_reduce_tensor_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnReduceTensorDescriptor_t reduce_tensor_desc)
{
	cudnnDestroyReduceTensorDescriptor(reduce_tensor_desc);
}

void ccv_nnc_stream_context_return_tensor_descriptor(const ccv_nnc_stream_context_t* const stream_context, cudnnTensorDescriptor_t tensor_desc)
{
	cudnnDestroyTensorDescriptor(tensor_desc);
}

ccv_nnc_cudnn_tensor_view_descriptor_t ccv_nnc_cudnn_get_tensor_view_descriptor_for_op(const ccv_nnc_stream_context_t* const stream_context, const ccv_nnc_tensor_view_t* const tensor)
{
	if (!tensor)
		return (ccv_nnc_cudnn_tensor_view_descriptor_t){
			0, 0, 0
		};
	ccv_nnc_cudnn_tensor_view_descriptor_t tensor_desc = {
		stream_context,
		ccv_nnc_stream_context_get_tensor_descriptor(stream_context),
		tensor->data,
	};
	int dim[CCV_NNC_MAX_DIM_ALLOC] = {};
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	const int axis_count = ccv_nnc_tensor_nd(tensor->info.dim);
	int i;
	for (i = axis_count; i < CCV_NNC_MAX_DIM + 2; i++)
		dim[i] = stride[i] = 1;
	for (i = axis_count - 1; i >= 0; i--)
		dim[i] = tensor->info.dim[i];
	if (!CCV_IS_TENSOR_VIEW(tensor))
	{
		stride[axis_count - 1] = 1;
		for (i = axis_count - 2; i >= 0; i--)
			stride[i] = stride[i + 1] * dim[i + 1];
	} else
		for (i = axis_count - 1; i >= 0; i--)
			stride[i] = tensor->stride[i];
	if (axis_count <= 4)
	{
		CUDNN_ENFORCE(cudnnSetTensor4dDescriptorEx(tensor_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), dim[0], dim[1], dim[2], dim[3], stride[0], stride[1], stride[2], stride[3]));
	} else {
		CUDNN_ENFORCE(cudnnSetTensorNdDescriptor(tensor_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), axis_count, dim, stride));
	}
	return tensor_desc;
}

ccv_nnc_cudnn_tensor_view_descriptor_t ccv_nnc_cudnn_get_tensor_view_descriptor(const ccv_nnc_stream_context_t* const stream_context, const ccv_nnc_tensor_view_t* const tensor)
{
	if (!tensor)
		return (ccv_nnc_cudnn_tensor_view_descriptor_t){
			0, 0, 0
		};
	ccv_nnc_cudnn_tensor_view_descriptor_t tensor_desc = {
		stream_context,
		ccv_nnc_stream_context_get_tensor_descriptor(stream_context),
		tensor->data,
	};
	// Fill up dimensions with 1s.
	int dim[CCV_NNC_MAX_DIM_ALLOC] = {};
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	const int axis_count = ccv_nnc_tensor_nd(tensor->info.dim);
	int i;
	if (!CCV_IS_TENSOR_VIEW(tensor))
	{
		const int* const inc = tensor->info.dim;
		if (tensor->info.format == CCV_TENSOR_FORMAT_NCHW)
		{
			switch (axis_count)
			{
				case 1:
					dim[0] = dim[2] = dim[3] = 1;
					dim[1] = tensor->info.dim[0];
					stride[0] = inc[0];
					stride[1] = 1;
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case 2:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[1];
					dim[2] = dim[3] = 1;
					stride[0] = inc[1];
					stride[1] = 1;
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case CCV_NNC_MAX_DIM + 1:
					dim[0] = 1;
					dim[1] = tensor->info.dim[0];
					stride[CCV_NNC_MAX_DIM + 1] = 1;
					for (i = CCV_NNC_MAX_DIM - 1; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i + 1];
						stride[i + 1] = stride[i + 2] * inc[i + 1];
					}
					stride[0] = stride[1] * inc[0];
					break;
				case CCV_NNC_MAX_DIM + 2:
					stride[CCV_NNC_MAX_DIM + 1] = 1;
					dim[CCV_NNC_MAX_DIM + 1] = tensor->info.dim[CCV_NNC_MAX_DIM + 1];
					for (i = CCV_NNC_MAX_DIM; i >= 0; i--)
					{
						dim[i] = tensor->info.dim[i];
						stride[i] = stride[i + 1] * inc[i + 1];
					}
					break;
				default:
					memcpy(dim, tensor->info.dim, sizeof(dim));
					stride[axis_count - 1] = 1;
					for (i = axis_count - 2; i >= 0; i--)
						stride[i] = stride[i + 1] * inc[i + 1];

			}
		} else if (tensor->info.format == CCV_TENSOR_FORMAT_NHWC) {
			switch (axis_count)
			{
				case 1:
					dim[0] = dim[2] = dim[3] = 1;
					dim[1] = tensor->info.dim[0];
					stride[0] = inc[0];
					stride[1] = 1;
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1; // Even though technically this should be inc[1] (because hw is after c), however, make it 1 doesn't have any differences and more versatile.
					break;
				case 2:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[1];
					dim[2] = dim[3] = 1;
					stride[0] = inc[1];
					stride[1] = 1;
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1; // Even though technically this should be inc[1] (because hw is after c), however, make it 1 doesn't have any differences and more versatile.
					break;
				case CCV_NNC_MAX_DIM + 1:
					dim[0] = 1;
					dim[1] = tensor->info.dim[CCV_NNC_MAX_DIM];
					stride[1] = 1;
					for (i = CCV_NNC_MAX_DIM - 1; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i];
						stride[i + 2] = (i == CCV_NNC_MAX_DIM - 1) ? inc[i + 1] : stride[i + 3] * inc[i + 1];
					}
					stride[0] = stride[2] * inc[0];
					break;
				case CCV_NNC_MAX_DIM + 2:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[CCV_NNC_MAX_DIM + 1];
					stride[1] = 1;
					for (i = CCV_NNC_MAX_DIM - 1; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i + 1];
						stride[i + 2] = (i == CCV_NNC_MAX_DIM - 1) ? inc[i + 2] : stride[i + 3] * inc[i + 2];
					}
					stride[0] = stride[2] * inc[1];
					break;
				default:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[axis_count - 1];
					stride[1] = 1;
					for (i = axis_count - 3; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i + 1];
						stride[i + 2] = (i == axis_count - 3) ? inc[i + 2] : stride[i + 3] * inc[i + 2];
					}
					stride[0] = stride[2] * inc[1];
			}
		} else if (tensor->info.format == CCV_TENSOR_FORMAT_CHWN) {
			switch (axis_count)
			{
				case 1:
					dim[0] = dim[2] = dim[3] = 1;
					dim[1] = tensor->info.dim[0];
					stride[0] = inc[0];
					stride[1] = 1;
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case 2:
					dim[0] = tensor->info.dim[1];
					dim[1] = tensor->info.dim[0];
					dim[2] = dim[3] = 1;
					stride[0] = 1;
					stride[1] = inc[1];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = inc[1];
					break;
				case CCV_NNC_MAX_DIM + 1:
					dim[0] = 1;
					dim[1] = tensor->info.dim[0];
					stride[CCV_NNC_MAX_DIM + 1] = 1;
					for (i = CCV_NNC_MAX_DIM - 1; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i + 1];
						stride[i + 1] = stride[i + 2] * inc[i + 1];
					}
					stride[0] = stride[1] * inc[0];
					break;
				case CCV_NNC_MAX_DIM + 2:
					dim[0] = tensor->info.dim[CCV_NNC_MAX_DIM + 1];
					stride[0] = 1;
					dim[CCV_NNC_MAX_DIM + 1] = tensor->info.dim[CCV_NNC_MAX_DIM];
					stride[CCV_NNC_MAX_DIM + 1] = inc[CCV_NNC_MAX_DIM + 1];
					for (i = CCV_NNC_MAX_DIM; i > 0; i--)
					{
						dim[i] = tensor->info.dim[i - 1];
						stride[i] = stride[i + 1] * inc[i]; // inc[i] is actually the one before.
					}
					break;
				default:
					assert(0);
			}
		}
	} else {
		const int* const tensor_stride = tensor->stride;
		if (tensor->info.format == CCV_TENSOR_FORMAT_NCHW)
		{
			switch (axis_count)
			{
				case 1:
					dim[0] = dim[2] = dim[3] = 1;
					dim[1] = tensor->info.dim[0];
					stride[0] = tensor_stride[0] * tensor->info.dim[0];
					stride[1] = tensor_stride[0];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case 2:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[1];
					dim[2] = dim[3] = 1;
					stride[0] = tensor_stride[0];
					stride[1] = tensor_stride[1];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case CCV_NNC_MAX_DIM + 1:
					dim[0] = 1;
					for (i = CCV_NNC_MAX_DIM; i >= 0; i--)
					{
						dim[i + 1] = tensor->info.dim[i];
						stride[i + 1] = tensor_stride[i];
					}
					stride[0] = tensor_stride[0] * tensor->info.dim[0];
					break;
				case CCV_NNC_MAX_DIM + 2:
					for (i = CCV_NNC_MAX_DIM + 1; i >= 0; i--)
					{
						dim[i] = tensor->info.dim[i];
						stride[i] = tensor_stride[i];
					}
					break;
				default:
					memcpy(dim, tensor->info.dim, sizeof(dim));
					memcpy(stride, tensor_stride, sizeof(stride));
			}
		} else if (tensor->info.format == CCV_TENSOR_FORMAT_NHWC) {
			switch (axis_count)
			{
				case 1:
					dim[0] = dim[2] = dim[3] = 1;
					dim[1] = tensor->info.dim[0];
					stride[0] = tensor_stride[0] * tensor->info.dim[0];
					stride[1] = tensor_stride[0];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1; // Even though technically this should be inc[1] (because hw is after c), however, make it 1 doesn't have any differences and more versatile.
					break;
				case 2:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[1];
					dim[2] = dim[3] = 1;
					stride[0] = tensor_stride[0];
					stride[1] = tensor_stride[1];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1; // Even though technically this should be inc[1] (because hw is after c), however, make it 1 doesn't have any differences and more versatile.
					break;
				case CCV_NNC_MAX_DIM + 1:
					dim[0] = 1;
					dim[1] = tensor->info.dim[CCV_NNC_MAX_DIM];
					stride[1] = tensor_stride[CCV_NNC_MAX_DIM];
					for (i = CCV_NNC_MAX_DIM - 1; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i];
						stride[i + 2] = tensor_stride[i];
					}
					stride[0] = tensor_stride[0] * tensor->info.dim[0];
					break;
				case CCV_NNC_MAX_DIM + 2:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[CCV_NNC_MAX_DIM + 1];
					stride[1] = tensor_stride[CCV_NNC_MAX_DIM + 1];
					for (i = CCV_NNC_MAX_DIM - 1; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i + 1];
						stride[i + 2] = tensor_stride[i + 1];
					}
					stride[0] = tensor_stride[0];
					break;
				default:
					dim[0] = tensor->info.dim[0];
					dim[1] = tensor->info.dim[axis_count - 1];
					stride[1] = tensor_stride[axis_count - 1];
					for (i = axis_count - 3; i >= 0; i--)
					{
						dim[i + 2] = tensor->info.dim[i + 1];
						stride[i + 2] = tensor_stride[i + 1];
					}
					stride[0] = tensor_stride[0];
			}
		} else if (tensor->info.format == CCV_TENSOR_FORMAT_CHWN) {
			switch (axis_count)
			{
				case 1:
					dim[0] = dim[2] = dim[3] = 1;
					dim[1] = tensor->info.dim[0];
					stride[0] = tensor_stride[0] * tensor->info.dim[0];
					stride[1] = tensor_stride[0];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case 2:
					dim[0] = tensor->info.dim[1];
					dim[1] = tensor->info.dim[0];
					dim[2] = dim[3] = 1;
					stride[0] = tensor_stride[1];
					stride[1] = tensor_stride[0];
					for (i = 2; i < CCV_NNC_MAX_DIM + 2; i++)
						stride[i] = 1;
					break;
				case CCV_NNC_MAX_DIM + 1:
					dim[0] = 1;
					for (i = CCV_NNC_MAX_DIM; i >= 0; i--)
					{
						dim[i + 1] = tensor->info.dim[i];
						stride[i + 1] = tensor_stride[i];
					}
					stride[0] = tensor_stride[0] * tensor->info.dim[0];
					break;
				case CCV_NNC_MAX_DIM + 2:
					dim[0] = tensor->info.dim[CCV_NNC_MAX_DIM + 1];
					stride[0] = tensor_stride[CCV_NNC_MAX_DIM + 1];
					for (i = CCV_NNC_MAX_DIM; i >= 0; i--)
					{
						dim[i + 1] = tensor->info.dim[i];
						stride[i + 1] = tensor_stride[i];
					}
					break;
				default:
					assert(0);
			}
		}
	}
	if (CCV_NNC_MAX_DIM == 2 && axis_count <= CCV_NNC_MAX_DIM + 2)
	{
		CUDNN_ENFORCE(cudnnSetTensor4dDescriptorEx(tensor_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), dim[0], dim[1], dim[2], dim[3], stride[0], stride[1], stride[2], stride[3]));
	} else {
		CUDNN_ENFORCE(cudnnSetTensorNdDescriptor(tensor_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), ccv_max(CCV_NNC_MAX_DIM + 2, axis_count), dim, stride));
	}
	return tensor_desc;
}

void ccv_nnc_cudnn_deinit_tensor_view_descriptor(const ccv_nnc_cudnn_tensor_view_descriptor_t tensor_desc)
{
	if (!tensor_desc.descriptor)
		return;
	ccv_nnc_stream_context_return_tensor_descriptor(tensor_desc.stream_context, tensor_desc.descriptor);
}

ccv_nnc_cudnn_filter_descriptor_t ccv_nnc_cudnn_get_filter_descriptor(const ccv_nnc_stream_context_t* const stream_context, const ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_cudnn_filter_descriptor_t filter_desc = {
		stream_context,
		ccv_nnc_stream_context_get_filter_descriptor(stream_context),
		tensor->data,
	};
	assert(CCV_IS_TENSOR_CONTIGUOUS(tensor));
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	assert(nd == CCV_NNC_MAX_DIM + 2 || nd == CCV_NNC_MAX_DIM + 3);
	int dim[CCV_NNC_MAX_DIM_ALLOC] = {};
	int i;
	if (tensor->info.format == CCV_TENSOR_FORMAT_NCHW)
	{
		for (i = 0; i < nd; i++)
			dim[i] = tensor->info.dim[i];
		if (nd == 4)
		{
			CUDNN_ENFORCE(cudnnSetFilter4dDescriptor(filter_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), CUDNN_TENSOR_NCHW, dim[0], dim[1], dim[2], dim[3]));
		} else {
			CUDNN_ENFORCE(cudnnSetFilterNdDescriptor(filter_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), CUDNN_TENSOR_NCHW, nd, dim));
		}
	} else if (tensor->info.format == CCV_TENSOR_FORMAT_NHWC) {
		dim[0] = tensor->info.dim[0];
		dim[1] = tensor->info.dim[nd - 1];
		for (i = 2; i < nd; i++)
			dim[i] = tensor->info.dim[i - 1];
		if (nd == 4)
		{
			CUDNN_ENFORCE(cudnnSetFilter4dDescriptor(filter_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), CUDNN_TENSOR_NHWC, dim[0], dim[1], dim[2], dim[3]));
		} else {
			CUDNN_ENFORCE(cudnnSetFilterNdDescriptor(filter_desc.descriptor, ccv_nnc_cudnn_datatype(tensor->info.datatype), CUDNN_TENSOR_NHWC, nd, dim));
		}
	}
	return filter_desc;
}

void ccv_nnc_cudnn_deinit_filter_descriptor(const ccv_nnc_cudnn_filter_descriptor_t filter_desc)
{
	ccv_nnc_stream_context_return_filter_descriptor(filter_desc.stream_context, filter_desc.descriptor);
}

ccv_nnc_cudnn_convolution_descriptor_t ccv_nnc_cudnn_get_convolution_descriptor(const ccv_nnc_stream_context_t* const stream_context, const ccv_nnc_cmd_param_t cmd, const ccv_nnc_hint_t hint, const int datatype)
{
	ccv_nnc_cudnn_convolution_descriptor_t convolution_desc = {
		stream_context,
		ccv_nnc_stream_context_get_convolution_descriptor(stream_context),
	};
	int i;
	const int size_nd = ccv_nnc_tensor_nd(cmd.size.dim) - 1;
	assert(size_nd == 2 || size_nd == 3);
	int p[size_nd];
	for (i = 0; i < size_nd; i++)
		p[i] = ccv_max(hint.border.begin[i], hint.border.end[i]);
	int v[size_nd];
	for (i = 0; i < size_nd; i++)
		v[i] = hint.stride.dim[i];
	int u[size_nd];
	for (i = 0; i < size_nd; i++)
		u[i] = ccv_max(cmd.convolution.dilation[i], 1);
	if (size_nd == 2)
	{
		CUDNN_ENFORCE(cudnnSetConvolution2dDescriptor(convolution_desc.descriptor, p[0], p[1], v[0], v[1], u[0], u[1], CUDNN_CROSS_CORRELATION, ccv_nnc_cudnn_datatype(datatype)));
	} else {
		// For 3D convolution, only supported compute type is float.
		CUDNN_ENFORCE(cudnnSetConvolutionNdDescriptor(convolution_desc.descriptor, size_nd, p, v, u, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT));
	}
	CUDNN_ENFORCE(cudnnSetConvolutionMathType(convolution_desc.descriptor, CUDNN_TENSOR_OP_MATH));
	return convolution_desc;
}

void ccv_nnc_cudnn_deinit_convolution_descriptor(const ccv_nnc_cudnn_convolution_descriptor_t convolution_desc)
{
	ccv_nnc_stream_context_return_convolution_descriptor(convolution_desc.stream_context, convolution_desc.descriptor);
}
#endif

#ifdef HAVE_NCCL
static void _ccv_nnc_nccl_redo_comms(ncclComm_t* const comms, const int comm_count, const int device_count)
{
	int i;
	for (i = 0; i < comm_count; i++)
		NCCL_ENFORCE(ncclCommDestroy(comms[i]));
	int devs[device_count];
	for (i = 0; i < device_count; i++)
		devs[i] = i;
	NCCL_ENFORCE(ncclCommInitAll(comms, device_count, devs));
}

ncclComm_t ccv_nnc_nccl_get_comm(ccv_nnc_stream_context_t* const stream, const int device_count, const int device_id)
{
	assert(device_count > 0);
	if (stream)
	{
		ccv_nnc_stream_context_compat_t* stream_compat = (ccv_nnc_stream_context_compat_t*)stream;
		if (!stream_compat->super.resource_container)
			stream_compat->super.resource_container = stream_compat->super._inline_container;
		if (!stream_compat->super.resource_container[0])
			stream_compat->super.resource_container[0] = (ccv_nnc_stream_resource_container_t*)cccalloc(1, sizeof(ccv_nnc_stream_resource_container_compat_t));
		ccv_nnc_stream_resource_container_compat_t* const resource_container_compat = (ccv_nnc_stream_resource_container_compat_t*)stream_compat->super.resource_container[0];
		if (resource_container_compat->comms && resource_container_compat->comm_count == device_count)
			return resource_container_compat->comms[cudevicemap(device_id)];
		if (resource_container_compat->comms)
			resource_container_compat->comms = (ncclComm_t*)ccrealloc(resource_container_compat->comms, sizeof(ncclComm_t) * device_count);
		else
			resource_container_compat->comms = (ncclComm_t*)ccmalloc(sizeof(ncclComm_t) * device_count);
		_ccv_nnc_nccl_redo_comms(resource_container_compat->comms, resource_container_compat->comm_count, device_count);
		resource_container_compat->comm_count = device_count;
		return resource_container_compat->comms[cudevicemap(device_id)];
	} else {
		static ncclComm_t comms[CCV_TENSOR_GET_DEVICE_ID(CCV_COMPUTE_DEVICE_ANY)];
		static int comm_count = 0;
		if (comm_count != device_count)
		{
			_ccv_nnc_nccl_redo_comms(comms, comm_count, device_count);
			comm_count = device_count;
		}
		return comms[cudevicemap(device_id)];
	}
}

ncclDataType_t ccv_nnc_nccl_datatype(const int datatype)
{
	switch (datatype)
	{
		case CCV_8U:
			return ncclUint8;
		case CCV_32S:
			return ncclInt;
		case CCV_16F:
			return ncclHalf;
		case CCV_32F:
			return ncclFloat;
		case CCV_64F:
			return ncclDouble;
	}
	return ncclFloat;
}
#endif
