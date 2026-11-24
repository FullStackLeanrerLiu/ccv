#!/usr/bin/env bash
# Official Linux gRPC build (with sm75 define via .bazelrc.local). Detached runner.
set -u
cd /home/tom/draw-things-community-2080ti
export PATH="/home/tom/bin:/home/tom/swift/usr/bin:$PATH"
export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897
LOG=/tmp/grpc_build_full.log
rm -f "$LOG"
echo "start=$(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"
bazel build //Apps:gRPCServerCLI \
  --keep_going --spawn_strategy=local --compilation_mode=opt \
  >> "$LOG" 2>&1
echo "EXIT=$?" >> "$LOG"