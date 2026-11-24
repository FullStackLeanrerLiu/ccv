#!/usr/bin/env bash
# Long-running container build wrapper (runs detached on build box, logs to file).
set -u
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
LOG=/tmp/grpc_container.log
rm -f "$LOG"
docker run --rm \
  --network host \
  -e OUTPUT_BASE=/tmp/bazel-home \
  -e http_proxy=http://127.0.0.1:7897 -e https_proxy=http://127.0.0.1:7897 \
  -e HTTP_PROXY=http://127.0.0.1:7897 -e HTTPS_PROXY=http://127.0.0.1:7897 \
  -v /home/tom/draw-things-community-2080ti:/src \
  -v /home/tom/gitmirror:/home/tom/gitmirror \
  -w /src \
  dt-grpc-build-22.04 \
  bash /src/build_grpc_container.sh > "$LOG" 2>&1
echo "CONTAINER_EXIT=$?" >> "$LOG"