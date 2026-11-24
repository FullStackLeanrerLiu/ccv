#!/usr/bin/env bash
# Final gRPC build inside official-matching Ubuntu 22.04 container.
# host C compiler = clang (same as official .bazelrc.local: GCC_HOST=clang).
# SwiftNIO's `_Atomic _Bool` + __atomic_fetch_add only compiles under clang.
# use_openmp=False in WORKSPACE.linux disables ccv's omp _Pragma macro (clang
# incompatible), so ccv C builds with clang without needing libomp.
set -euo pipefail
cd /src
git config --global --add safe.directory '*'

export PATH="/opt/swift/usr/bin:/usr/local/bin:/bin:/usr/bin:/sbin:/usr/sbin:${PATH}"
export BAZELISK_HOME=/home/tom/.cache/bazelisk
export OUTPUT_BASE="${OUTPUT_BASE:-/tmp/bazel-home}"
mkdir -p "${OUTPUT_BASE}"

# container clang (swift-bundled); fall back to system clang if absent
CLANG_BIN=/usr/local/swift/usr/bin/clang
[ -x "$CLANG_BIN" ] || CLANG_BIN=$(command -v clang)

echo "=== toolchain ==="
echo "host_clang=$CLANG_BIN ($($CLANG_BIN --version | head -1))"
echo "python=$(python3 --version 2>&1)"
echo "swift=$(swiftc --version 2>&1 | head -1)"
echo "nvcc=$(nvcc --version 2>&1 | tail -1)"
date '+start=%Y-%m-%d %H:%M:%S'

# --action_env overrides .bazelrc.local's host-compiler path to clang.
# --linkopt=-fuse-ld=bfd: Ubuntu's default ld.gold rejects the official
# .bazelrc.local `-z nostart-stop-gc`; bfd linker accepts it.
exec bazel --batch --output_user_root="${OUTPUT_BASE}" \
  build --repository_cache=/rs_cache //Apps:gRPCServerCLI \
  --keep_going --spawn_strategy=local --compilation_mode=opt \
  --action_env=HOST_C_COMPILER="$CLANG_BIN" \
  --action_env=HOST_CXX_COMPILER="$CLANG_BIN++" \
  --action_env=GCC_HOST_COMPILER_PATH="$CLANG_BIN" \
  --linkopt=-fuse-ld=bfd \
  --host_linkopt=-fuse-ld=bfd