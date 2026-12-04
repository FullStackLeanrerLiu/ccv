extern "C" {
#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
}
#include <nnc/gpu/ccv_nnc_compat.h>

#ifdef HAVE_CUDNN

enum {
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_IMPLICIT_GEMM, // CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, // CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_GEMM, // CUDNN_CONVOLUTION_FWD_ALGO_GEMM
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_DIRECT, // CUDNN_CONVOLUTION_FWD_ALGO_DIRECT
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_FFT, // CUDNN_CONVOLUTION_FWD_ALGO_FFT
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_FFT_TILING, // CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_WINOGRAD, // CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_WINOGRAD_NONFUSED, // CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED
	CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_COUNT
};


// ---- conv profiling (CCV_CONV_PROF=1) ----
// The VAE decoder is a long stack of 3x3 convs and we have no per-layer timing,
// so every guess about where decode time goes (algorithm, dtype, workspace
// traffic) is unverifiable.  One line per conv, tagged with the time since the
// first conv, is enough to bucket calls against the [perf] stage log.
static int _ccv_nnc_conv_prof_enabled(void)
{
	static int cached = -1;
	if (cached < 0)
	{
		const char* const v = getenv("CCV_CONV_PROF");
		cached = v ? (atoi(v) != 0) : 0;
	}
	return cached;
}

static double _ccv_nnc_conv_prof_now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int _ccv_nnc_conv_prof(const int* const key, const double us, const int algo)
{
	if (!_ccv_nnc_conv_prof_enabled())
		return 0;
	static double t0 = 0;
	const double now = _ccv_nnc_conv_prof_now();
	if (t0 == 0)
		t0 = now;
	fprintf(stderr, "[CONV-PROF] t=%.3f out=%dx%dx%d inC=%d k=%dx%d wOut=%dxIn%d odt=%x fmt=%d algo=%d us=%.1f\n",
		now - t0, key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7],
		key[8], key[9], algo, us);
	return 0;
}

static int _ccv_nnc_conv_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2);
	assert(output_size == 1);
	cudnnHandle_t cudnn = ccv_nnc_stream_context_get_cudnn(stream_context);
	const ccv_nnc_cudnn_tensor_view_descriptor_t a = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[0]);
	const ccv_nnc_cudnn_filter_descriptor_t w = ccv_nnc_cudnn_get_filter_descriptor(stream_context, (const ccv_nnc_tensor_t*)inputs[1]);
	const ccv_nnc_cudnn_tensor_view_descriptor_t b = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)outputs[0]);
	const ccv_nnc_cudnn_convolution_descriptor_t conv = ccv_nnc_cudnn_get_convolution_descriptor(stream_context, cmd.info, hint, inputs[1]->info.datatype);
	cudnnSetConvolutionGroupCount(conv.descriptor, cmd.info.convolution.groups);
	const int size_nd = ccv_nnc_tensor_nd(cmd.info.size.dim) - 1;

	cudnnConvolutionFwdAlgo_t algo;
	// Choose an algorithm
	// For 3D convolution, the legacy cudnnConvolutionFwdAlgo_t enum does not capture
	// the full engine configuration that cuDNN's heuristic path selects, and forcing
	// the enum can be substantially slower on modern NVIDIA GPUs.
	switch (size_nd == 3 ? -1 : cmd.algorithm)
	{
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_IMPLICIT_GEMM:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_IMPLICIT_PRECOMP_GEMM:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_GEMM:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_GEMM;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_DIRECT:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_DIRECT;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_FFT:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_FFT;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_FFT_TILING:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_WINOGRAD:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD;
			break;
		case CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_WINOGRAD_NONFUSED:
			algo = CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
			break;
		default: // -1: Using preferences to find a suitable algorithm
#if CUDNN_VERSION >= 7000
			// requestedAlgoCount=1 asks cuDNN for its single "best" guess, and on
			// Turing/NHWC it lands on IMPLICIT_GEMM for the 3x3 stride-1 fp16 convs
			// that dominate a VAE decoder -- measured 0.4-1.4 TFLOPS, i.e. far below
			// what the tensor cores can do.  auto8 asks for the full ranked list and
			// takes the fastest candidate that fits a workspace budget, so we keep
			// the winograd/precomp kernels without blowing the VRAM guard.
			static int auto8 = -1;
			static size_t ws_budget = 0;
			if (auto8 < 0)
			{
				const char* const v = getenv("CCV_CONV_ALGO");
				auto8 = (v && strcmp(v, "auto8") == 0);
				const char* const b = getenv("CCV_CONV_WS_MB");
				ws_budget = (size_t)(b ? atoi(b) : 768) * 1048576;
			}
			int algo_count = 0;
			cudnnConvolutionFwdAlgoPerf_t perf[8];
			CUDNN_ENFORCE(cudnnGetConvolutionForwardAlgorithm_v7(cudnn, a.descriptor, w.descriptor, conv.descriptor, b.descriptor, auto8 ? 8 : 1, &algo_count, &perf[0]));
			assert(algo_count > 0);
			algo = perf[0].algo;
			if (auto8)
			{
				int i;
				for (i = 0; i < algo_count; i++)
					if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].memory <= ws_budget)
					{
						algo = perf[i].algo;
						break;
					}
				static int s_auto_log = 0;
				if (s_auto_log < 6)
				{
					fprintf(stderr, "[CONV-AUTO] cand=%d pick=%d ws=%zu time=%.3f budget=%zu n=%dx%dx%d c=%d\n",
						algo_count, (int)algo, perf[i < algo_count ? i : 0].memory, perf[i < algo_count ? i : 0].time,
						ws_budget, outputs[0]->info.dim[2], outputs[0]->info.dim[3], outputs[0]->info.dim[1], inputs[0]->info.dim[1]);
					++s_auto_log;
				}
			}
#else
			CUDNN_ENFORCE(cudnnGetConvolutionForwardAlgorithm(cudnn, a.descriptor, w.descriptor, conv.descriptor, b.descriptor, CUDNN_CONVOLUTION_FWD_PREFER_FASTEST, 0, &algo));
#endif
	}
	// SM75 tuning knob: cuDNN s v7 heuristic (requestedAlgoCount=1) returns
	// IMPLICIT_GEMM for the 3x3 stride-1 fp16 NHWC convs that dominate the qwen
	// VAE decoder, and that kernel runs at ~0.8 TFLOPS on Turing (1.5% of the
	// fp16 tensor core peak).  CCV_CONV_ALGO overrides the choice for that exact
	// shape class so we can A/B the alternatives without touching the rest.
	{
		const char* const conv_algo_env = getenv("CCV_CONV_ALGO");
		static int s_diag = 0;
		if (getenv("CCV_CONV_DIAG") && s_diag < 4)
		{
			fprintf(stderr, "[CONV-DIAG] nd=%d size=%dx%d dil=%dx%d grp=%d stride=%dx%d wdt=%x cmd_algo=%d\n",
				size_nd, cmd.info.size.dim[0], cmd.info.size.dim[1],
				cmd.info.convolution.dilation[0], cmd.info.convolution.dilation[1],
				cmd.info.convolution.groups, hint.stride.dim[0], hint.stride.dim[1],
				inputs[1]->info.datatype, cmd.algorithm);
			++s_diag;
		}
		// Default: IMPLICIT_PRECOMP_GEMM for every 3x3 stride-1 fp16 conv.  The
		// cuDNN heuristic picks IMPLICIT_GEMM here, which measured 2252ms per VAE
		// decode at 512x768; precomp does the same work in 176ms (12.8x) with a
		// ~5MB workspace, where winograd needs 140MB and only reaches 670ms.
		if (size_nd == 2 &&
			cmd.info.size.dim[0] == 3 && cmd.info.size.dim[1] == 3 &&
			cmd.info.convolution.dilation[0] <= 1 && cmd.info.convolution.dilation[1] <= 1 &&
			cmd.info.convolution.groups <= 1 &&
			hint.stride.dim[0] <= 1 && hint.stride.dim[1] <= 1 &&
			CCV_GET_DATA_TYPE(inputs[1]->info.datatype) == CCV_16F)
		{
			int want = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
			size_t want_ws = 0;
			if (conv_algo_env && strcmp(conv_algo_env, "none") == 0)
				want = -1;
			else if (conv_algo_env && strcmp(conv_algo_env, "winograd") == 0)
				want = CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED;
			else if (conv_algo_env && strcmp(conv_algo_env, "precomp") == 0)
				want = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
			else if (conv_algo_env && strcmp(conv_algo_env, "implicit") == 0)
				want = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
			else if (conv_algo_env && strcmp(conv_algo_env, "fft") == 0)
				want = CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING;
			else if (conv_algo_env && strcmp(conv_algo_env, "auto8") == 0)
			{
				const char* const wsb = getenv("CCV_CONV_WS_MB");
				const size_t ws_budget = (size_t)(wsb ? atoi(wsb) : 768) * 1048576;
				int algo_count = 0;
				cudnnConvolutionFwdAlgoPerf_t perf[8];
				CUDNN_ENFORCE(cudnnGetConvolutionForwardAlgorithm_v7(cudnn, a.descriptor, w.descriptor, conv.descriptor, b.descriptor, 8, &algo_count, &perf[0]));
				int i;
				for (i = 0; i < algo_count; i++)
					if (perf[i].status == CUDNN_STATUS_SUCCESS && perf[i].memory <= ws_budget)
					{
						want = perf[i].algo;
						want_ws = perf[i].memory;
						break;
					}
				if (i == algo_count)
					want = perf[0].algo, want_ws = perf[0].memory;
				static int s_cand_log = 0;
				if (s_cand_log < 3)
				{
					int j;
					for (j = 0; j < algo_count; j++)
						fprintf(stderr, "[CONV-CAND] algo=%d ws=%zu t=%.3f status=%d\n",
							(int)perf[j].algo, perf[j].memory, perf[j].time, (int)perf[j].status);
					++s_cand_log;
				}
			}
			if (want >= 0)
			{
				algo = (cudnnConvolutionFwdAlgo_t)want;
				static int s_pin_log = 0;
				if (s_pin_log < 4)
				{
					fprintf(stderr, "[CONV-ALGO] %s algo=%d ws=%zu cmd_algo=%d inC=%d outC=%d h=%d w=%d\n",
						conv_algo_env ? conv_algo_env : "default", (int)algo, want_ws, cmd.algorithm,
						inputs[0]->info.dim[1], outputs[0]->info.dim[1],
						outputs[0]->info.dim[2], outputs[0]->info.dim[3]);
					++s_pin_log;
				}
			}
		}
	}
	ccv_nnc_tensor_prefetch_async(inputs[0], stream_context);
	ccv_nnc_tensor_prefetch_async(inputs[1], stream_context);
	if (input_size > 2 && inputs[2])
		ccv_nnc_tensor_prefetch_async(inputs[2], stream_context);

	size_t workspace_size = 0;
	CUDNN_ENFORCE(cudnnGetConvolutionForwardWorkspaceSize(cudnn, a.descriptor, w.descriptor, conv.descriptor, b.descriptor, algo, &workspace_size));
	void* workspace = 0;
	void* weight_data = w.data.u8;
	if (CCV_GET_DATA_TYPE(inputs[1]->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t weight_params = inputs[1]->info;
		const size_t data_size = ccv_nnc_compat_qx_dense_data_size(weight_params);
		workspace_size = ((ssize_t)workspace_size + 1023) & -1024; // Somehow the workspace size is not padded. We need to pad it for weight_data to be aligned.
		workspace = ccv_nnc_stream_context_get_workspace(stream_context, workspace_size + data_size, CCV_TENSOR_GPU_MEMORY);
		weight_data = (uint8_t*)workspace + workspace_size;
		ccv_nnc_compat_decode_qx(w.data.u8, weight_params, weight_data, stream_context);
		if (workspace_size == 0)
			workspace = 0;
	} else {
		// TODO: If error, return OOM
		if (workspace_size)
			workspace = ccv_nnc_stream_context_get_workspace(stream_context, workspace_size, CCV_TENSOR_GPU_MEMORY);
	}
	static const float one = 1, zero = 0;
	const int prof = _ccv_nnc_conv_prof_enabled();
	cudaEvent_t prof_ev0 = 0, prof_ev1 = 0;
	if (prof)
	{
		cudaEventCreate(&prof_ev0);
		cudaEventCreate(&prof_ev1);
		cudaEventRecord(prof_ev0, 0);
	}
	CUDNN_ENFORCE(cudnnConvolutionForward(cudnn, &one, a.descriptor, a.data.u8, w.descriptor, weight_data, conv.descriptor, algo, workspace, workspace_size, &zero, b.descriptor, b.data.u8));
	if (prof)
	{
		cudaEventRecord(prof_ev1, 0);
		cudaEventSynchronize(prof_ev1);
		float ms = 0;
		cudaEventElapsedTime(&ms, prof_ev0, prof_ev1);
		int key[10];
		key[0] = outputs[0]->info.dim[1];
		key[1] = outputs[0]->info.dim[2];
		key[2] = outputs[0]->info.dim[3];
		key[3] = inputs[0]->info.dim[1];
		key[4] = cmd.info.size.dim[0];
		key[5] = cmd.info.size.dim[1];
		key[6] = inputs[1]->info.dim[0];
		key[7] = inputs[1]->info.dim[1];
		key[8] = outputs[0]->info.datatype;
		key[9] = (int)inputs[0]->info.format;
		_ccv_nnc_conv_prof(key, (double)ms * 1000.0, (int)algo);
		cudaEventDestroy(prof_ev0);
		cudaEventDestroy(prof_ev1);
	}
	if (input_size > 2 && inputs[2])
	{
		const int w_nd = ccv_nnc_tensor_nd(inputs[1]->info.dim);
		ccv_nnc_cudnn_tensor_view_descriptor_t bias;
		if (w_nd <= 4)
			bias = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[2]);
		else if (w_nd == 5) {
			ccv_nnc_tensor_view_t biast = ccv_nnc_get_tensor_view(inputs[2]);
			const int b_nd = ccv_nnc_tensor_nd(outputs[0]->info.dim);
			if (outputs[0]->info.format == CCV_TENSOR_FORMAT_NHWC)
			{
				biast.info.format = CCV_TENSOR_FORMAT_NHWC;
				biast.info.dim[0] = biast.info.dim[1] = biast.info.dim[2] = biast.info.dim[3] = 1;
				biast.info.dim[b_nd == 4 ? 3 : 4] = inputs[1]->info.dim[0];
			} else if (outputs[0]->info.format == CCV_TENSOR_FORMAT_NCHW) {
				biast.info.format = CCV_TENSOR_FORMAT_NCHW;
				biast.info.dim[0] = biast.info.dim[1] = biast.info.dim[2] = biast.info.dim[3] = biast.info.dim[4] = 1;
				biast.info.dim[b_nd == 4 ? 0 : 1] = inputs[1]->info.dim[0];
			}
			bias = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, &biast);
		} else {
			assert(0 && "w should be either 4-dimension or 5-dimension");
		}
		CUDNN_ENFORCE(cudnnAddTensor(cudnn, &one, bias.descriptor, bias.data.u8, &one, b.descriptor, b.data.u8));
		ccv_nnc_cudnn_deinit_tensor_view_descriptor(bias);
	}
	ccv_nnc_cudnn_deinit_tensor_view_descriptor(a);
	ccv_nnc_cudnn_deinit_filter_descriptor(w);
	ccv_nnc_cudnn_deinit_tensor_view_descriptor(b);
	ccv_nnc_cudnn_deinit_convolution_descriptor(conv);
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_conv_forw_autotune(const ccv_nnc_cmd_t cmd, size_t max_workspace_size, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2);
	assert(output_size == 1);
	const int size_nd = ccv_nnc_tensor_nd(cmd.info.size.dim) - 1;
	if (size_nd == 3)
		// For 3D convolution, cuDNN's heuristic path can select a faster engine configuration
		// than what is preserved by the legacy forward-algorithm enum alone.
		return -1;
	cudnnHandle_t cudnn = ccv_nnc_stream_context_get_cudnn(stream_context);
	void* workmem = ccv_nnc_stream_context_get_workspace(stream_context, max_workspace_size, CCV_TENSOR_GPU_MEMORY);
	if (max_workspace_size && !workmem)
		return -1;
	const ccv_nnc_cudnn_tensor_view_descriptor_t a = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[0]);
	const ccv_nnc_cudnn_filter_descriptor_t w = ccv_nnc_cudnn_get_filter_descriptor(stream_context, (const ccv_nnc_tensor_t*)inputs[1]);
	const ccv_nnc_cudnn_tensor_view_descriptor_t b = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)outputs[0]);
	const ccv_nnc_cudnn_convolution_descriptor_t conv = ccv_nnc_cudnn_get_convolution_descriptor(stream_context, cmd.info, hint, inputs[1]->info.datatype);
	cudnnSetConvolutionGroupCount(conv.descriptor, cmd.info.convolution.groups);
	int count = 0;
	cudnnConvolutionFwdAlgoPerf_t perfs[CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_COUNT];
	void* weight_data = w.data.u8;
	if (CCV_GET_DATA_TYPE(inputs[1]->info.datatype) == CCV_QX)
	{
		ccv_nnc_tensor_param_t weight_params = inputs[1]->info;
		const size_t data_size = ccv_nnc_compat_qx_dense_data_size(weight_params);
		max_workspace_size = ((ssize_t)max_workspace_size + 1023) & -1024; // Somehow the workspace size is not padded. We need to pad it for weight_data to be aligned.
		workmem = ccv_nnc_stream_context_get_workspace(stream_context, max_workspace_size + data_size, CCV_TENSOR_GPU_MEMORY);
		weight_data = (uint8_t*)workmem + max_workspace_size;
		ccv_nnc_compat_decode_qx(inputs[1]->data.u8, weight_params, weight_data, stream_context);
		if (max_workspace_size == 0)
			workmem = 0;
	}
	CUDNN_ENFORCE(cudnnFindConvolutionForwardAlgorithmEx(cudnn, a.descriptor, a.data.u8, w.descriptor, weight_data, conv.descriptor, b.descriptor, b.data.u8, CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_COUNT, &count, perfs, workmem, max_workspace_size));
	int i;
	cudnnConvolutionFwdAlgo_t algorithm;
	for(i = 0; i < count; i++)
		if ((size_t)perfs[i].memory <= max_workspace_size && perfs[i].status == CUDNN_STATUS_SUCCESS)
		{
			algorithm = perfs[i].algo;
			break;
		}
	ccv_nnc_cudnn_deinit_tensor_view_descriptor(a);
	ccv_nnc_cudnn_deinit_filter_descriptor(w);
	ccv_nnc_cudnn_deinit_tensor_view_descriptor(b);
	ccv_nnc_cudnn_deinit_convolution_descriptor(conv);
	switch (algorithm)
	{
		case CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_IMPLICIT_GEMM;
		case CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
		case CUDNN_CONVOLUTION_FWD_ALGO_GEMM:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_GEMM;
		case CUDNN_CONVOLUTION_FWD_ALGO_DIRECT:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_DIRECT;
		case CUDNN_CONVOLUTION_FWD_ALGO_FFT:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_FFT;
		case CUDNN_CONVOLUTION_FWD_ALGO_FFT_TILING:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_FFT_TILING;
		case CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_WINOGRAD;
		case CUDNN_CONVOLUTION_FWD_ALGO_WINOGRAD_NONFUSED:
			return CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_WINOGRAD_NONFUSED;
		case CUDNN_CONVOLUTION_FWD_ALGO_COUNT:
			break;
	}
	return -1; // Return the most efficient algorithm, return -1 if cannot find one.
}

enum {
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_0, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_1, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_FFT, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_3, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_FFT_TILING, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_WINOGRAD, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_WINOGRAD_NONFUSED, // CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED
	CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT
};

enum {
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_0, // CUDNN_CONVOLUTION_BWD_DATA_ALGO_0
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_1, // CUDNN_CONVOLUTION_BWD_DATA_ALGO_1
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_FFT, // CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_FFT_TILING, // CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_WINOGRAD, // CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_WINOGRAD_NONFUSED, // CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED
	CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_COUNT
};

static int _ccv_nnc_conv_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	// inputs: gradient, forw prop input, [w]
	// outputs: [output gradient], weight updates, bias updates
	assert((input_size >= 2 && output_size >= 1));
	cudnnHandle_t cudnn = ccv_nnc_stream_context_get_cudnn(stream_context);
	const ccv_nnc_cudnn_tensor_view_descriptor_t g = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[0]);
	const int is_w_nhwc = (output_size > 1 && outputs[1]) ? outputs[1]->info.format == CCV_TENSOR_FORMAT_NHWC : inputs[2]->info.format == CCV_TENSOR_FORMAT_NHWC;
	const int w_datatype = (output_size > 1 && outputs[1]) ? outputs[1]->info.datatype : inputs[2]->info.datatype;
	const ccv_nnc_cudnn_convolution_descriptor_t conv = ccv_nnc_cudnn_get_convolution_descriptor(stream_context, cmd.info, hint, (is_w_nhwc && w_datatype == CCV_16F) ? CCV_32F : w_datatype);
	cudnnSetConvolutionGroupCount(conv.descriptor, cmd.info.convolution.groups);

	static const float one = 1, zero = 0;
	if (output_size > 1 && outputs[1])
	{
		const ccv_nnc_cudnn_tensor_view_descriptor_t a = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[1]);
		const ccv_nnc_cudnn_filter_descriptor_t dw = ccv_nnc_cudnn_get_filter_descriptor(stream_context, (const ccv_nnc_tensor_t*)outputs[1]);
		cudnnConvolutionBwdFilterAlgo_t filter_algo;
		// Choose an algorithm
		switch (cmd.algorithm % CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT)
		{
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_0:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_1:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_FFT:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_3:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_FFT_TILING:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_WINOGRAD:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_WINOGRAD_NONFUSED:
				filter_algo = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
				break;
			default: // -1: Using preferences to find a suitable algorithm
#if CUDNN_VERSION >= 7000
				int filter_algo_count;
				cudnnConvolutionBwdFilterAlgoPerf_t filter_perf;
				CUDNN_ENFORCE(cudnnGetConvolutionBackwardFilterAlgorithm_v7(cudnn, a.descriptor, g.descriptor, conv.descriptor, dw.descriptor, 1, &filter_algo_count, &filter_perf));
				assert(filter_algo_count > 0);
				filter_algo = filter_perf.algo;
#else
				CUDNN_ENFORCE(cudnnGetConvolutionBackwardFilterAlgorithm(cudnn, a.descriptor, g.descriptor, conv.descriptor, dw.descriptor, CUDNN_CONVOLUTION_BWD_FILTER_PREFER_FASTEST, 0, &filter_algo));
#endif
		}

		size_t workspace_size = 0;
		CUDNN_ENFORCE(cudnnGetConvolutionBackwardFilterWorkspaceSize(cudnn, a.descriptor, g.descriptor, conv.descriptor, dw.descriptor, filter_algo, &workspace_size));
		void* workspace = 0;
		// TODO: If error, return OOM
		if (workspace_size)
			workspace = ccv_nnc_stream_context_get_workspace(stream_context, workspace_size, CCV_TENSOR_GPU_MEMORY);
		if ((flags & CCV_NNC_ACCUMULATE_OUTPUT)) // accumulating results to bias and dw
		{
			CUDNN_ENFORCE(cudnnConvolutionBackwardFilter(cudnn, &one, a.descriptor, a.data.u8, g.descriptor, g.data.u8, conv.descriptor, filter_algo, workspace, workspace_size, &one, dw.descriptor, dw.data.u8));
			if (output_size > 2 && outputs[2])
			{
				const ccv_nnc_cudnn_tensor_view_descriptor_t bias = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)outputs[2]);
				CUDNN_ENFORCE(cudnnConvolutionBackwardBias(cudnn, &one, g.descriptor, g.data.u8, &one, bias.descriptor, bias.data.u8));
				ccv_nnc_cudnn_deinit_tensor_view_descriptor(bias);
			}
		} else {
			CUDNN_ENFORCE(cudnnConvolutionBackwardFilter(cudnn, &one, a.descriptor, a.data.u8, g.descriptor, g.data.u8, conv.descriptor, filter_algo, workspace, workspace_size, &zero, dw.descriptor, dw.data.u8));
			if (output_size > 2 && outputs[2])
			{
				const ccv_nnc_cudnn_tensor_view_descriptor_t bias = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)outputs[2]);
				CUDNN_ENFORCE(cudnnConvolutionBackwardBias(cudnn, &one, g.descriptor, g.data.u8, &zero, bias.descriptor, bias.data.u8));
				ccv_nnc_cudnn_deinit_tensor_view_descriptor(bias);
			}
		}
		ccv_nnc_cudnn_deinit_tensor_view_descriptor(a);
		ccv_nnc_cudnn_deinit_filter_descriptor(dw);
	}
	// If h is available, therefore, we need to propagate the gradients back
	if (outputs[0])
	{
		assert(input_size >= 3);
		const ccv_nnc_cudnn_filter_descriptor_t w = ccv_nnc_cudnn_get_filter_descriptor(stream_context, (const ccv_nnc_tensor_t*)inputs[2]);
		const ccv_nnc_cudnn_tensor_view_descriptor_t h = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)outputs[0]);
		cudnnConvolutionBwdDataAlgo_t data_algo;
		const int data_algorithm = cmd.algorithm < 0 ? -1 : cmd.algorithm / CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT;
		switch (data_algorithm)
		{
			case CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_0:
				data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_0;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_1:
				data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_FFT:
				data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_FFT_TILING:
				data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_WINOGRAD:
				data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD;
				break;
			case CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_WINOGRAD_NONFUSED:
				data_algo = CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED;
				break;
			default: // -1: Using preferences to find a suitable algorithm
#if CUDNN_VERSION >= 7000
				int data_algo_count;
				cudnnConvolutionBwdDataAlgoPerf_t data_perf;
				CUDNN_ENFORCE(cudnnGetConvolutionBackwardDataAlgorithm_v7(cudnn, w.descriptor, g.descriptor, conv.descriptor, h.descriptor, 1, &data_algo_count, &data_perf));
				assert(data_algo_count > 0);
				data_algo = data_perf.algo;
#else
				CUDNN_ENFORCE(cudnnGetConvolutionBackwardDataAlgorithm(cudnn, w.descriptor, g.descriptor, conv.descriptor, h.descriptor, CUDNN_CONVOLUTION_BWD_DATA_PREFER_FASTEST, 0, &data_algo));
#endif
		}
		size_t workspace_size = 0;
		CUDNN_ENFORCE(cudnnGetConvolutionBackwardDataWorkspaceSize(cudnn, w.descriptor, g.descriptor, conv.descriptor, h.descriptor, data_algo, &workspace_size));
		void* workspace = 0;
		void* weight_data = w.data.u8;
		if (CCV_GET_DATA_TYPE(inputs[2]->info.datatype) == CCV_QX)
		{
			ccv_nnc_tensor_param_t weight_params = inputs[2]->info;
			const size_t data_size = ccv_nnc_compat_qx_dense_data_size(weight_params);
			workspace_size = ((ssize_t)workspace_size + 1023) & -1024; // Somehow the workspace size is not padded. We need to pad it for weight_data to be aligned.
			workspace = ccv_nnc_stream_context_get_workspace(stream_context, workspace_size + data_size, CCV_TENSOR_GPU_MEMORY);
			weight_data = (uint8_t*)workspace + workspace_size;
			ccv_nnc_compat_decode_qx(w.data.u8, weight_params, weight_data, stream_context);
			if (workspace_size == 0)
				workspace = 0;
		} else {
			// TODO: If error, return OOM
			if (workspace_size)
				workspace = ccv_nnc_stream_context_get_workspace(stream_context, workspace_size, CCV_TENSOR_GPU_MEMORY);
		}
		CUDNN_ENFORCE(cudnnConvolutionBackwardData(cudnn, &one, w.descriptor, weight_data, g.descriptor, g.data.u8, conv.descriptor, data_algo, workspace, workspace_size, &zero, h.descriptor, h.data.u8));
		ccv_nnc_cudnn_deinit_filter_descriptor(w);
		ccv_nnc_cudnn_deinit_tensor_view_descriptor(h);
	}
	ccv_nnc_cudnn_deinit_tensor_view_descriptor(g);
	ccv_nnc_cudnn_deinit_convolution_descriptor(conv);
	return CCV_NNC_EXEC_SUCCESS;
}

static int _ccv_nnc_conv_back_autotune(const ccv_nnc_cmd_t cmd, size_t max_workspace_size, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	// inputs: gradient, forw prop input, w
	// outputs:  output gradient, weight updates, bias updates [unused]
	assert(input_size >= 2 && output_size >= 1);
	cudnnHandle_t cudnn = ccv_nnc_stream_context_get_cudnn(stream_context);
	void* workmem = ccv_nnc_stream_context_get_workspace(stream_context, max_workspace_size, CCV_TENSOR_GPU_MEMORY);
	if (max_workspace_size && !workmem)
		return -1;
	const ccv_nnc_cudnn_tensor_view_descriptor_t g = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[0]);
	int i;
	int count = 0;
	const int is_w_nhwc = (output_size > 1 && outputs[1]) ? outputs[1]->info.format == CCV_TENSOR_FORMAT_NHWC : inputs[2]->info.format == CCV_TENSOR_FORMAT_NHWC;
	const int w_datatype = (output_size > 1 && outputs[1]) ? outputs[1]->info.datatype : inputs[2]->info.datatype;
	const ccv_nnc_cudnn_convolution_descriptor_t conv = ccv_nnc_cudnn_get_convolution_descriptor(stream_context, cmd.info, hint, (is_w_nhwc && w_datatype == CCV_16F) ? CCV_32F : w_datatype);
	cudnnSetConvolutionGroupCount(conv.descriptor, cmd.info.convolution.groups);
	cudnnConvolutionBwdFilterAlgo_t filter_algorithm = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT;
	if (output_size > 1 && outputs[1])
	{
		const ccv_nnc_cudnn_tensor_view_descriptor_t a = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)inputs[1]);
		const ccv_nnc_cudnn_filter_descriptor_t dw = ccv_nnc_cudnn_get_filter_descriptor(stream_context, (const ccv_nnc_tensor_t*)outputs[1]);
		cudnnConvolutionBwdFilterAlgoPerf_t filter_perfs[CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT];
		CUDNN_ENFORCE(cudnnFindConvolutionBackwardFilterAlgorithmEx(cudnn, a.descriptor, a.data.u8, g.descriptor, g.data.u8, conv.descriptor, dw.descriptor, dw.data.u8, CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT, &count, filter_perfs, workmem, max_workspace_size));
		for(i = 0; i < count; i++)
			if ((size_t)filter_perfs[i].memory <= max_workspace_size && filter_perfs[i].status == CUDNN_STATUS_SUCCESS)
			{
				filter_algorithm = filter_perfs[i].algo;
				break;
			}
		ccv_nnc_cudnn_deinit_tensor_view_descriptor(a);
		ccv_nnc_cudnn_deinit_filter_descriptor(dw);
	}
	cudnnConvolutionBwdDataAlgo_t data_algorithm = CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT;
	if (outputs[0])
	{
		const ccv_nnc_cudnn_filter_descriptor_t w = ccv_nnc_cudnn_get_filter_descriptor(stream_context, (const ccv_nnc_tensor_t*)inputs[2]);
		const ccv_nnc_cudnn_tensor_view_descriptor_t h = ccv_nnc_cudnn_get_tensor_view_descriptor(stream_context, (const ccv_nnc_tensor_view_t*)outputs[0]);
		cudnnConvolutionBwdDataAlgoPerf_t data_perfs[CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_COUNT];
		void* weight_data = w.data.u8;
		if (CCV_GET_DATA_TYPE(inputs[2]->info.datatype) == CCV_QX)
		{
			ccv_nnc_tensor_param_t weight_params = inputs[2]->info;
			const size_t data_size = ccv_nnc_compat_qx_dense_data_size(weight_params);
			max_workspace_size = ((ssize_t)max_workspace_size + 1023) & -1024; // Somehow the workspace size is not padded. We need to pad it for weight_data to be aligned.
			workmem = ccv_nnc_stream_context_get_workspace(stream_context, max_workspace_size + data_size, CCV_TENSOR_GPU_MEMORY);
			weight_data = (uint8_t*)workmem + max_workspace_size;
			ccv_nnc_compat_decode_qx(inputs[2]->data.u8, weight_params, weight_data, stream_context);
			if (max_workspace_size == 0)
				workmem = 0;
		}
		CUDNN_ENFORCE(cudnnFindConvolutionBackwardDataAlgorithmEx(cudnn, w.descriptor, weight_data, g.descriptor, g.data.u8, conv.descriptor, h.descriptor, h.data.u8, CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_COUNT, &count, data_perfs, workmem, max_workspace_size));
		for(i = 0; i < count; i++)
			if ((size_t)data_perfs[i].memory <= max_workspace_size && data_perfs[i].status == CUDNN_STATUS_SUCCESS)
			{
				data_algorithm = data_perfs[i].algo;
				break;
			}
		ccv_nnc_cudnn_deinit_filter_descriptor(w);
		ccv_nnc_cudnn_deinit_tensor_view_descriptor(h);
	}
	ccv_nnc_cudnn_deinit_tensor_view_descriptor(g);
	ccv_nnc_cudnn_deinit_convolution_descriptor(conv);
	int filter = -1, data = -1;
	switch (filter_algorithm)
	{
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_0:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_0;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_1;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_FFT;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_3:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_3;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_FFT_TILING:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_FFT_TILING;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_WINOGRAD;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_WINOGRAD_NONFUSED:
			filter = CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_WINOGRAD_NONFUSED;
			break;
		case CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT:
			break;
	}
	switch (data_algorithm)
	{
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_0:
			data = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_0;
			break;
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_1:
			data = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_1;
			break;
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT:
			data = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_FFT;
			break;
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_FFT_TILING:
			data = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_FFT_TILING;
			break;
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD:
			data = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_WINOGRAD;
			break;
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_WINOGRAD_NONFUSED:
			data = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_WINOGRAD_NONFUSED;
			break;
		case CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT:
			break;
	}
	return data * CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT + filter;
}
#endif

REGISTER_COMMAND_BACKEND(CCV_NNC_CONVOLUTION_FORWARD, CCV_NNC_BACKEND_GPU_CUDNN)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_CUDNN
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = CCV_NNC_CMD_CUDNN_CONV_FWD_ALGO_COUNT;
	registry->exec = _ccv_nnc_conv_forw;
	registry->autotune = _ccv_nnc_conv_forw_autotune;
#endif
}

REGISTER_COMMAND_BACKEND(CCV_NNC_CONVOLUTION_BACKWARD, CCV_NNC_BACKEND_GPU_CUDNN)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_CUDNN
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = CCV_NNC_CMD_CUDNN_CONV_BWD_DATA_ALGO_COUNT * CCV_NNC_CMD_CUDNN_CONV_BWD_FILTER_ALGO_COUNT;
	registry->exec = _ccv_nnc_conv_back;
	registry->autotune = _ccv_nnc_conv_back_autotune;
#endif
}
