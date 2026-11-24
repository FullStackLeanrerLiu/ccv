#!/usr/bin/env bash
# Host (WSL) launcher: runs the containerized bazel build + binary export.
set -uo pipefail
mkdir -p /home/tom/sm75-out
LOG=/home/tom/sm75_build.log
rm -f "$LOG"

export http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897

echo "start=$(date '+%Y-%m-%d %H:%M:%S')" >> "$LOG"

docker run --rm --name gbuild-sm75 --network host \
  -e OUTPUT_BASE=/persist/bazel \
  -e http_proxy=http://127.0.0.1:7897 -e https_proxy=http://127.0.0.1:7897 \
  -e HTTP_PROXY=http://127.0.0.1:7897 -e HTTPS_PROXY=http://127.0.0.1:7897 \
  -v /home/tom/draw-things-community-2080ti:/src \
  -v /home/tom/gitmirror:/home/tom/gitmirror \
  -v /home/tom/.cache/bazel-container:/persist \
  -v /home/tom/sm75-out:/host-out \
  -w /src \
  dt-grpc-build-22.04:latest \
  bash /src/build_and_export.sh >> "$LOG" 2>&1

echo "exit=$?" >> "$LOG"
echo "DONE" >> "$LOG"