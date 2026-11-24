#!/usr/bin/env bash
# DrawThings gRPC server docker image build (ccv SM75 fork)
# Uses the build machine's local proxy (127.0.0.1:7897) to reach github/docker.io
set -euo pipefail
export PATH="$HOME/bin:$HOME/swift/usr/bin:$PATH"
# CUDA detection in build_bazel_rules_cuda needs `python` (not python3) OR PYTHON_BIN_PATH.
# Build machine has only python3, so point it explicitly. TF_CUDA_PATHS covers /usr/local/cuda-13.1.
# enable_cuda() gates on TF_NEED_CUDA=1; without it detect emits a GPU-disabled crosstool.
export TF_NEED_CUDA=1
export PYTHON_BIN_PATH="${PYTHON_BIN_PATH:-/usr/bin/python3}"
export TF_CUDA_PATHS="/usr/local/cuda-13.1,/usr/local/cuda,usr/"
export CUDA_TOOLKIT_PATH="${CUDA_TOOLKIT_PATH:-/usr/local/cuda-13.1}"
export GCC_HOST_COMPILER_PATH="${GCC_HOST_COMPILER_PATH:-/usr/bin/gcc}"
export http_proxy="http://127.0.0.1:7897"
export https_proxy="http://127.0.0.1:7897"
export HTTP_PROXY="http://127.0.0.1:7897"
export HTTPS_PROXY="http://127.0.0.1:7897"
export no_proxy="localhost,127.0.0.1"
export NO_PROXY="localhost,127.0.0.1"
cd "$HOME/draw-things-community-2080ti"
echo "bazel=$(command -v bazel)"
echo "swiftc=$(command -v swiftc)"
echo "target=//Apps/Linux:gRPCServerCLI_tar  config=cuda(enable_sm75)  https_proxy=$https_proxy"
date '+start=%Y-%m-%d %H:%M:%S'
bazel shutdown || true
exec bazel build --config=cuda //Apps/Linux:gRPCServerCLI_tar