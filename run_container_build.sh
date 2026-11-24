#!/usr/bin/env bash
# Run gRPC build in dt-grpc-build-22.04 container with persistent output root.
set -euo pipefail
IMG=dt-grpc-build-22.04
HOST_CACHE=/home/tom/.cache/bazel-container
mkdir -p "${HOST_CACHE}"
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
docker run --rm --name gbuild-c --network host \
  -e OUTPUT_BASE=/persist/bazel \
  -e http_proxy=http://127.0.0.1:7897 -e https_proxy=http://127.0.0.1:7897 \
  -e HTTP_PROXY=http://127.0.0.1:7897 -e HTTPS_PROXY=http://127.0.0.1:7897 \
  -v /home/tom/draw-things-community-2080ti:/src \
  -v /home/tom/gitmirror:/home/tom/gitmirror \
  -v "${HOST_CACHE}:/persist" \
  -w /src \
  "${IMG}" \
  bash /src/build_grpc_container.sh