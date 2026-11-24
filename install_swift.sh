#!/usr/bin/env bash
# Resumable download + extract of Swift toolchain, run under tmux.
# Fixes timeouts from the build machine's 7897 proxy (curl -C - resume).
set -u
export https_proxy="http://127.0.0.1:7897"
export http_proxy="http://127.0.0.1:7897"
SWIFT_ROOT="$HOME/swift"
TARBALL="/tmp/swift-6.0.3.tar.gz"
URL="https://download.swift.org/swift-6.0.3-release/ubuntu2404/swift-6.0.3-RELEASE/swift-6.0.3-RELEASE-ubuntu24.04.tar.gz"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

# 1. resumable download loop (against flaky proxy). Resume directly on TARBALL.
if [ ! -s "$TARBALL" ] || ! gzip -t "$TARBALL" 2>/dev/null; then
  log "starting download (resume if partial exists)"
  for i in $(seq 1 60); do
    log "attempt=$i size=$(stat -c%s "$TARBALL" 2>/dev/null || echo 0)"
    if curl -fL -C - --proxy http://127.0.0.1:7897 --retry 3 -o "$TARBALL" "$URL" && gzip -t "$TARBALL" 2>/dev/null; then
      log "download verified: $(stat -c%s "$TARBALL") bytes"
      break
    fi
    log "attempt=$i not-verified (size=$(stat -c%s "$TARBALL" 2>/dev/null || echo 0)), retry in 2s"
    sleep 2
  done
fi
if ! gzip -t "$TARBALL" 2>/dev/null; then
  log "FATAL: download never completed"; exit 1
fi

# 2. extract
if [ ! -x "$SWIFT_ROOT/usr/bin/swiftc" ]; then
  log "extracting to $SWIFT_ROOT ..."
  mkdir -p "$SWIFT_ROOT"
  tar -xzf "$TARBALL" -C "$SWIFT_ROOT" --strip-components=1
fi
log "swift ready:"
"$SWIFT_ROOT/usr/bin/swiftc" --version | head -2
log "ALL_DONE"