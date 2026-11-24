#!/usr/bin/env bash
# Runs INSIDE the dt-grpc-build-22.04 container (as root).
# Builds //Apps:gRPCServerCLI from /src (the draw-things repo) then exports the
# binary to /host-out and chowns it to uid 1000 so the host user can use it.
set -uo pipefail
cd /src
git config --global --add safe.directory '*'

export PATH="/opt/swift/usr/bin:/usr/local/bin:/bin:/usr/bin:/sbin:/usr/sbin:${PATH}"
export BAZELISK_HOME=/home/tom/.cache/bazelisk
# The dt-grpc-build image bakes in a broken PYTHONWARNINGS (colon-joined filters)
# that Python rejects and that fails rules_cuda's cuda_configure re-run. Override it.
export PYTHONWARNINGS=ignore
export OUTPUT_BASE="${OUTPUT_BASE:-/persist/bazel}"

# ccv_setting(have_cblas=True) makes ccv compile/link against CBLAS (cblas.h,
# -lcblas -latlas), matching the previously-shipped binary. The base image lacks
# the BLAS dev headers, so provide them here (root has apt).
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null 2>&1 || { echo "ATLAS_APT_UPDATE_FAILED"; exit 1; }
apt-get install -y -qq libatlas-base-dev libpng-dev libjpeg-dev >/dev/null 2>&1 || { echo "DEPS_INSTALL_FAILED"; exit 1; }
mkdir -p "${OUTPUT_BASE}"

CLANG_BIN=/usr/local/swift/usr/bin/clang
[ -x "$CLANG_BIN" ] || CLANG_BIN=$(command -v clang)

echo "=== toolchain ==="
echo "clang=$CLANG_BIN ($($CLANG_BIN --version 2>&1 | head -1))"
echo "nvcc=$(nvcc --version 2>&1 | tail -1)"
echo "swiftc=$(swiftc --version 2>&1 | head -1)"
echo "out_base=$OUTPUT_BASE"

# Update the local gitmirror ref for ccv (object already present) so the
# git_repository checkouts are unambiguous.
git -C /home/tom/gitmirror/ccv.git update-ref refs/heads/sm75-support c17e51018ec893173620c7888229b6eee225f18e 2>/dev/null || true

echo "=== bazel build ==="
bazel --batch --output_user_root="${OUTPUT_BASE}" \
  build //Apps:gRPCServerCLI \
  --keep_going --spawn_strategy=local --compilation_mode=opt \
  --action_env=HOST_C_COMPILER="$CLANG_BIN" \
  --action_env=HOST_CXX_COMPILER="$CLANG_BIN++" \
  --action_env=GCC_HOST_COMPILER_PATH="$CLANG_BIN" \
  --linkopt=-fuse-ld=bfd \
  --host_linkopt=-fuse-ld=bfd
RC=$?
echo "bazel exit=$RC"
if [ $RC -ne 0 ]; then
  echo "BUILD_FAILED"
  exit $RC
fi

echo "=== locate binary ==="
BIN=$(find "${OUTPUT_BASE}" -path "*bin/Apps/gRPCServerCLI" -type f 2>/dev/null | head -1)
echo "binary=$BIN"
if [ -z "$BIN" ]; then
  echo "BINARY_NOT_FOUND"
  exit 1
fi

mkdir -p /host-out
cp "$BIN" /host-out/gRPCServerCLI
chown 1000:1000 /host-out/gRPCServerCLI || true
chmod 0755 /host-out/gRPCServerCLI
ls -l /host-out/gRPCServerCLI
echo "EXPORT_OK"