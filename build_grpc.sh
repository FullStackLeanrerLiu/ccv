#!/usr/bin/env bash
# Build env for draw-things-community-2080ti gRPC docker image (cuda_clang path)
set -euo pipefail
export PATH="$HOME/bin:$HOME/swift/usr/bin:$PATH"
export TF_NEED_CUDA=1
export PYTHON_BIN_PATH=/usr/bin/python3
export TF_CUDA_PATHS=/usr/local/cuda-13.1,/usr/local/cuda,/usr
export CUDA_TOOLKIT_PATH=/usr/local/cuda-13.1
# cuda_clang: use clang as both host & CUDA compiler (official Linux path)
export CLANG_CUDA_COMPILER_PATH="${CLANG_CUDA_COMPILER_PATH:-/usr/bin/clang}"
export GCC_HOST_COMPILER_PATH=/usr/bin/gcc
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897
export HTTPS_PROXY=http://127.0.0.1:7897
exec bazel build --config=cuda_clang --define=enable_sm75=true //Apps/Linux:gRPCServerCLI_tar