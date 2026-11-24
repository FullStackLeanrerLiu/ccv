#!/usr/bin/env bash
# Resumable download of Swift toolchain tarball (retry loop, -C -)
set -u
export https_proxy="http://127.0.0.1:7897"
export http_proxy="http://127.0.0.1:7897"
URL="https://download.swift.org/swift-6.0.3-release/ubuntu2404/swift-6.0.3-RELEASE/swift-6.0.3-RELEASE-ubuntu24.04.tar.gz"
TARBALL="/tmp/swift-6.0.3.tar.gz"
DONE_MARKER="$TARBALL.done"
rm -f "$DONE_MARKER"
for i in $(seq 1 50); do
  if curl -fL -C - --proxy http://127.0.0.1:7897 -o "$TARBALL" "$URL"; then
    echo "DOWNLOAD_COMPLETE attempt=$i"; touch "$DONE_MARKER"
    ls -l "$TARBALL"; exit 0
  fi
  echo "attempt=$i failed, retrying in 3s (size=$(stat -c%s "$TARBALL" 2>/dev/null || echo 0))"
  sleep 3
done
echo "ALL_ATTEMPTS_FAILED"; exit 1