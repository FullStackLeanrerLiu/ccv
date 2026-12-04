#include <execinfo.h>
#include "ccv_nnc.h"
#include "ccv_nnc_easy.h"
#include "ccv_nnc_internal.h"
#include "ccv_internal.h"
#include "_ccv_cnnp_model.h"
#include "3rdparty/sqlite3/sqlite3.h"
#ifdef HAVE_CUDA
#include "gpu/ccv_nnc_compat.h"
#include <cuda_runtime.h>
#endif

#ifdef NDEBUG
#define SQLITE_ENFORCE(stmt) (void)(stmt)
#else
#define SQLITE_ENFORCE assert
#endif

static inline int _model_tensor_write(const ccv_cnnp_model_t* const self, const ccv_nnc_tensor_t* const tensor, const char* const sql, void* const handle, const char* const name, const ccv_nnc_tensor_io_option_t* const options)
{
	if (self->rw.writer)
		return self->rw.writer(tensor, sql, handle, name, options);
	if (sql)
	{
		sqlite3* conn = (sqlite3*)handle;
		SQLITE_ENFORCE(SQLITE_OK == sqlite3_exec(conn, sql, 0, 0, 0));
		return CCV_IO_FINAL;
	} else
		return ccv_nnc_tensor_write(tensor, handle, name, options);
}

int ccv_cnnp_model_write(const ccv_cnnp_model_t* const model, void* const handle, const char* const name, const ccv_nnc_tensor_io_option_t* const options)
{
	ccv_cnnp_compiled_data_t* const compiled_data = model->compiled_data;
	assert(compiled_data); // The model has to be compiled.
	_model_tensor_write(model, 0, "BEGIN", handle, 0, options);
	int i, j;
	const int parallel_count = ccv_max(model->parallel_count, 1);
	const int parameter_size = compiled_data->parameters->rnum;
	const int internal_size = compiled_data->internals->rnum;
	char internal_name[2048 + 16];
	int result = CCV_IO_FINAL;
	for (i = 0; i < parameter_size; i++)
	{
		const char* const id = *(char**)ccv_array_get(compiled_data->ids.parameters, i);
		if (name)
			snprintf(internal_name, 2048 + 16, "__%s__[%s]", name, id);
		else
			snprintf(internal_name, 2048 + 16, "%s", id);
		if (CCV_IO_FINAL != _model_tensor_write(model, CCV_NNC_TENSOR(compiled_data->tensors.parameters[i]), 0, handle, internal_name, options))
			result = CCV_IO_ERROR;
	}
	for (i = 0; i < parallel_count; i++)
		for (j = 0; j < internal_size; j++)
		{
			const char* const id = *(char**)ccv_array_get(compiled_data->ids.internals, j);
			if (name)
				snprintf(internal_name, 2048 + 16, "__%s__[%s(%d)]", name, id, i);
			else
				snprintf(internal_name, 2048 + 16, "%s(%d)", id, i);
			if (CCV_IO_FINAL != _model_tensor_write(model, compiled_data->tensors.internals[i * internal_size + j], 0, handle, internal_name, options))
				result = CCV_IO_ERROR;
		}
	_model_tensor_write(model, 0, "COMMIT", handle, 0, options);
	return result;
}

// Read accounting.  An entirely missed checkpoint is not a warning: the graph keeps
// its fp16 parameter placeholders, so a 12B encoder silently allocates ~17 GB of
// uninitialised weights, which on WSL2 pushes residency past the card and freezes
// the host.  Zero hits therefore aborts by default (CCV_READ_STRICT=0 to opt out).
static int s_ccv_nnc_read_ok = 0, s_ccv_nnc_read_miss = 0;

// Unified-memory parameters: the weights stay paged in host RAM and the driver pulls
// only the pages a command touches into VRAM, so a checkpoint larger than the card can
// still be resident. This is the "host weight buffer + VRAM window" path.
static ccv_nnc_tensor_t* _ccv_cnnp_managed_tensor(const ccv_nnc_tensor_param_t info)
{
	if (CCV_TENSOR_GET_MEMORY(info.type) != CCV_TENSOR_GPU_MEMORY)
		return 0;
	const size_t size = ccv_nnc_tensor_data_size(info);
	if (size < ((size_t)1 << 20))
		return 0;
	void* const ptr = cumallocmanaged(CCV_TENSOR_GET_DEVICE_ID(info.type), size);
	if (!ptr)
		return 0;
	ccv_nnc_tensor_t* const tensor = (ccv_nnc_tensor_t*)ccmalloc(sizeof(ccv_nnc_tensor_t));
	tensor->dataof = 0;
	tensor->alias_ref = 0;
	tensor->sig = 0;
	tensor->refcount = 1;
	tensor->info = info;
	tensor->type = CCV_MATRIX_DENSE | CCV_GET_DATA_TYPE(info.datatype) | CCV_MAPPED_MEM;
	tensor->data.u8 = (uint8_t*)ptr;
	const char* const um_mode = getenv("CCV_PARAM_UM");
	if (um_mode && (atoi(um_mode) == 2 || strcmp(um_mode, "host") == 0))
		cumemadvisecpuowned(CCV_TENSOR_GET_DEVICE_ID(info.type), ptr, size);
	return tensor;
}

// INT8 weight residency: instead of materialising the checkpoint's palette as
// FP16 (13.2 GB for q8p, more than the 11 GB card), decode it once on the host
// and re-quantise it into row-wise INT8 (1 byte/element + one scale per row,
// ~7 GB), so the whole DiT fits in VRAM. The INT8 GEMM binds this payload in place.
static ccv_nnc_tensor_t* _ccv_cnnp_int8_weight(void* const handle, const char* const name, const ccv_nnc_tensor_io_option_t* const options, const ccv_nnc_tensor_param_t info)
{
	if (CCV_TENSOR_GET_MEMORY(info.type) != CCV_TENSOR_GPU_MEMORY)
		return 0;
	if (CCV_GET_DATA_TYPE(info.datatype) != CCV_16F)
		return 0;
	if (ccv_nnc_tensor_nd(info.dim) != 2)
		return 0;
	const ssize_t count = ccv_nnc_tensor_count(info);
	if (count < ((ssize_t)1 << 22))
		return 0;
	const int row_length = info.dim[1];
	if (row_length <= 0 || count % row_length != 0)
		return 0;
	ccv_nnc_tensor_param_t cpu_params = info;
	cpu_params.type = (info.type & 0xfff00000) | CCV_TENSOR_CPU_MEMORY;
	ccv_nnc_tensor_t* cpu = 0;
	if (ccv_nnc_tensor_read(handle, name, options, 0, &cpu_params, &cpu) != CCV_IO_FINAL || !cpu)
	{
		if (cpu)
			ccv_nnc_tensor_free(cpu);
		return 0;
	}
	if (getenv("CCV_PARAM_INT8_LOG"))
		fprintf(stderr, "[INT8-TRY] %s dim=[%d,%d] count=%zd row=%d\n", name, info.dim[0], info.dim[1], count, row_length);
	if (getenv("CCV_PARAM_INT8_LOG"))
		fprintf(stderr, "[INT8-READ] %s cpu_type=%x dt=%x\n", name, cpu->type, cpu->info.datatype);
	// The checkpoint itself may already decode this tensor to a row-wise 8-bit
	// payload (the small q8p/QX tensors do). Then there is nothing to re-quantise:
	// copy the encoded bytes verbatim into a device tensor of the same params, which
	// is exactly the layout the INT8 GEMM consumes.
	if (CCV_GET_DATA_TYPE(cpu->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t g_params = cpu->info;
		g_params.type = (info.type & 0xfff00000) | CCV_TENSOR_GPU_MEMORY;
		const size_t g_size = ccv_nnc_tensor_data_size_without_padding(g_params);
		ccv_nnc_tensor_t* q = ccv_nnc_tensor_new(0, g_params, 0);
		if (q && g_size > 0)
		{
			cudaSetDevice(CCV_TENSOR_GET_DEVICE_ID(g_params.type));
			if (cudaMemcpy(q->data.u8, cpu->data.u8, g_size, cudaMemcpyHostToDevice) == cudaSuccess)
			{
				ccv_nnc_tensor_free(cpu);
				if (getenv("CCV_PARAM_INT8_LOG"))
					fprintf(stderr, "[INT8-COPY] %s dt=%x size=%zu\n", name, g_params.datatype, g_size);
				return q;
			}
			cudaGetLastError();
		}
		if (q)
			ccv_nnc_tensor_free(q);
		ccv_nnc_tensor_free(cpu);
		return 0;
	}
	ccv_nnc_tensor_param_t q_params = ccv_nnc_tensor_8i_rowwise(info);
	const size_t q_size = ccv_nnc_tensor_data_size_without_padding(q_params);
	uint8_t* const staging = (uint8_t*)malloc(q_size);
	if (!staging)
	{
		ccv_nnc_tensor_free(cpu);
		return 0;
	}
	if (getenv("CCV_PARAM_INT8_LOG"))
		fprintf(stderr, "[INT8-QL] %s q=%zu staging=%p\n", name, q_size, (void*)staging);
	const size_t written = ccv_nnc_quantize_8i_rowwise((const void*)cpu->data.u8, cpu_params.datatype, CCV_TENSOR_CPU_MEMORY, (size_t)count, (size_t)row_length, 0, 0, staging, q_size);
	ccv_nnc_tensor_free(cpu);
	if (getenv("CCV_PARAM_INT8_LOG"))
		fprintf(stderr, "[INT8-QD] %s written=%zu\n", name, written);
	if (written == 0)
	{
		free(staging);
		return 0;
	}
	ccv_nnc_tensor_t* const q = ccv_nnc_tensor_new(0, q_params, 0);
	if (!q)
	{
		free(staging);
		return 0;
	}
	cudaSetDevice(CCV_TENSOR_GET_DEVICE_ID(q_params.type));
	if (cudaMemcpy(q->data.u8, staging, q_size, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cudaGetLastError();
		free(staging);
		ccv_nnc_tensor_free(q);
		return 0;
	}
	free(staging);
	if (getenv("CCV_PARAM_INT8_LOG"))
		fprintf(stderr, "[INT8-LOAD] %s rows=%zu qsize=%zu written=%zu\n", name, (size_t)(count / row_length), q_size, written);
	return q;
}

static inline int _model_tensor_read(const ccv_cnnp_model_t* const self, void* const handle, const char* const name, const ccv_nnc_tensor_io_option_t* const options, const ccv_nnc_tensor_param_t info, ccv_nnc_tensor_t** const tensor_out)
{
#ifdef HAVE_CUDA
	if (!*tensor_out && getenv("CCV_PARAM_INT8") && atoi(getenv("CCV_PARAM_INT8")) != 0 &&
		name && strstr(name, "dit"))
	{
		ccv_nnc_tensor_t* const q = _ccv_cnnp_int8_weight(handle, name, options, info);
		if (q)
		{
			*tensor_out = q;
			return CCV_IO_FINAL;
		}
	}
	if (!*tensor_out && getenv("CCV_PARAM_UM") && atoi(getenv("CCV_PARAM_UM")) != 0 &&
		name && strstr(name, "dit"))
	{
		ccv_nnc_tensor_t* const managed = _ccv_cnnp_managed_tensor(info);
		if (managed)
			*tensor_out = managed; // Read straight into the managed buffer.
	}
#endif
	if (self->rw.reader)
		return self->rw.reader(handle, name, options, info, tensor_out);
	return ccv_nnc_tensor_read(handle, name, options, 0, &info, tensor_out);
}

int ccv_cnnp_model_read(void* const handle, const char* const name, const ccv_nnc_tensor_io_option_t* const options, const ccv_cnnp_model_t* const model_out)
{
	sqlite3* conn = (sqlite3*)handle;
	assert(conn);
	if (getenv("CCV_READ_TRACE"))
		fprintf(stderr, "[READ-FILE] name=%s file=%s\n", name ? name : "(null)", sqlite3_db_filename(conn, "main"));
	ccv_cnnp_compiled_data_t* const compiled_data = model_out->compiled_data;
	assert(compiled_data); // The model has to be compiled.
	const int tensors_init = !!compiled_data->tensors_init.v;
	if (!tensors_init)
		ccv_cnnp_model_tensors_init_0(model_out, compiled_data);
	int i, j;
	const int parallel_count = ccv_max(model_out->parallel_count, 1);
	const int parameter_size = compiled_data->parameters->rnum;
	const int internal_size = compiled_data->internals->rnum;
	char internal_name[2048 + 16];
	uint32_t* const init_v = CCV_NNC_INIT_V(compiled_data->tensors_init.v);
	for (i = 0; i < parameter_size; i++)
	{
		const char* const id = *(char**)ccv_array_get(compiled_data->ids.parameters, i);
		if (name)
			snprintf(internal_name, 2048 + 16, "__%s__[%s]", name, id);
		else
			snprintf(internal_name, 2048 + 16, "%s", id);
		const ccv_nnc_tensor_symbol_t parameter = *(ccv_nnc_tensor_symbol_t*)ccv_array_get(compiled_data->parameters, i);
		const int d = parameter.d;
		ccv_nnc_tensor_param_t info = ccv_nnc_tensor_symbol_params(parameter.graph, parameter);
		if (CCV_TENSOR_GET_DEVICE(info.type) == CCV_COMPUTE_DEVICE_ANY)
			CCV_TENSOR_SET_DEVICE_ID(info.type, 0);
		const int device_id = CCV_TENSOR_GET_DEVICE_ID(info.type);
		if (compiled_data->tensors.parameters[i]) // Cannot be a shared parameter to read.
			{ assert(!((uintptr_t)compiled_data->tensors.parameters[i] & (uintptr_t)1)); }
		const int read_result = _model_tensor_read(model_out, conn, internal_name, options, info, compiled_data->tensors.parameters + i);
		{
			const int trace = getenv("CCV_READ_TRACE") ? 1 : 0;
			if (read_result == CCV_IO_FINAL)
				++s_ccv_nnc_read_ok;
			else
				++s_ccv_nnc_read_miss;
			if (trace && (read_result != CCV_IO_FINAL || i < 3))
				fprintf(stderr, "[READ] %s %s ok=%d fail=%d\n", read_result == CCV_IO_FINAL ? "ok" : "MISS", internal_name, s_ccv_nnc_read_ok, s_ccv_nnc_read_miss);
			else if (trace && ((s_ccv_nnc_read_ok + s_ccv_nnc_read_miss) % 64) == 0)
				fprintf(stderr, "[READ] progress ok=%d fail=%d last=%s\n", s_ccv_nnc_read_ok, s_ccv_nnc_read_miss, internal_name);
		}
		if (read_result == CCV_IO_FINAL)
		{
			init_v[d >> 5] |= (1u << (d & 0x1f));
			// Create this tensor for other data parallel allocations.
			info = compiled_data->tensors.parameters[i]->info; // In case we loaded a different info.
			for (j = 1; j < parallel_count; j++)
				if (!compiled_data->tensors.parameters[i + j * parameter_size])
				{
					if (j != device_id)
						CCV_TENSOR_SET_DEVICE_ID(info.type, j);
					else
						CCV_TENSOR_SET_DEVICE_ID(info.type, 0);
					compiled_data->tensors.parameters[i + j * parameter_size] = ccv_nnc_tensor_new(0, info, 0);
				}
				// No need to copy over, this is done in ccv_cnnp_model.c's copy_tensors method.
		}
	}
	for (i = 0; i < parallel_count; i++)
		for (j = 0; j < internal_size; j++)
		{
			const char* const id = *(char**)ccv_array_get(compiled_data->ids.internals, j);
			if (name)
				snprintf(internal_name, 2048 + 16, "__%s__[%s(%d)]", name, id, i);
			else
				snprintf(internal_name, 2048 + 16, "%s(%d)", id, i);
			const ccv_nnc_tensor_symbol_t retained = *(ccv_nnc_tensor_symbol_t*)ccv_array_get(compiled_data->internals, j);
			const int d = retained.d;
			ccv_nnc_tensor_param_t info = ccv_nnc_tensor_symbol_params(retained.graph, retained);
			if (CCV_TENSOR_GET_DEVICE(info.type) == CCV_COMPUTE_DEVICE_ANY)
				CCV_TENSOR_SET_DEVICE_ID(info.type, 0);
			if (i > 0)
			{
				const int device_id = CCV_TENSOR_GET_DEVICE_ID(info.type);
				if (i != device_id)
					CCV_TENSOR_SET_DEVICE_ID(info.type, i);
				else
					CCV_TENSOR_SET_DEVICE_ID(info.type, 0);
			}
			if (_model_tensor_read(model_out, conn, internal_name, options, info, compiled_data->tensors.internals + i * internal_size + j) == CCV_IO_FINAL)
				init_v[d >> 5] |= (1u << (d & 0x1f));
		}
	// Mark it as to have some other tensors to allocate.
	if (ccv_cnnp_model_tensors_any_to_alloc(model_out, compiled_data))
		compiled_data->tensors_init.v = (uint32_t*)((uintptr_t)compiled_data->tensors_init.v | (uintptr_t)1);
	else // Remove the flag.
		compiled_data->tensors_init.v = CCV_NNC_INIT_V(compiled_data->tensors_init.v);
	{
		const char* const strict = getenv("CCV_READ_STRICT");
		const int strict_on = strict ? (atoi(strict) != 0) : 1;
		if (name && strcmp(name, "dit") == 0)
		{
			void* bt[12];
			const int frames = backtrace(bt, 12);
			fprintf(stderr, "[DIT-CALLER] frames=%d\n", frames);
			backtrace_symbols_fd(bt, frames, 2);
		}
		fprintf(stderr, "[READ] done %s: ok=%d miss=%d of %d parameters\n", name ? name : "(null)",
			s_ccv_nnc_read_ok, s_ccv_nnc_read_miss, parameter_size);
		if (strict_on && s_ccv_nnc_read_ok == 0 && parameter_size > 0)
		{
			fprintf(stderr, "[READ-STOP] nothing matched in the checkpoint for \"%s\": refusing to keep %d fp16 placeholder tensors (this is what over-commits VRAM on 11 GB)\n",
				name ? name : "(null)", parameter_size);
			fflush(stderr);
			abort();
		}
	}
	return CCV_IO_FINAL;
}

void ccv_cnnp_model_write_to_file(ccv_cnnp_model_t* const model, const char* const fn, const ccv_nnc_tensor_io_option_t* const options)
{
	ccv_cnnp_compiled_data_t* const compiled_data = model->compiled_data;
	assert(compiled_data); // The model has to be compiled.
	sqlite3* conn = 0;
	if (SQLITE_OK != sqlite3_open(fn, &conn))
		return;
	ccv_cnnp_model_write(model, conn, 0, options);
	sqlite3_close(conn);
}

void ccv_cnnp_model_read_from_file(const char* const fn, const ccv_nnc_tensor_io_option_t* const options, const ccv_cnnp_model_t* const model)
{
	ccv_cnnp_compiled_data_t* const compiled_data = model->compiled_data;
	assert(compiled_data); // The model has to be compiled.
	sqlite3* conn = 0;
	if (SQLITE_OK != sqlite3_open(fn, &conn))
		return;
	ccv_cnnp_model_read(conn, 0, options, model);
	sqlite3_close(conn);
}

void ccv_cnnp_model_set_io(ccv_cnnp_model_t* const model, ccv_cnnp_model_io_reader_f reader, ccv_cnnp_model_io_writer_f writer)
{
	model->rw.reader = reader;
	model->rw.writer = writer;
}
