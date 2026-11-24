#!/usr/bin/env bash
# Build ONE SM75 gRPC-server test image carrying the fresh binary, then print a
# ready-to-run `docker run` command for each ccv A/B switch combo.
#
# The ccv switches are ALL runtime getenv knobs (CCV_GEMM_INT8 / CCV_QK_ROUTE /
# CCV_QK_MODE / CCV_SEGA_MODE), so they are passed per-container via `-e`, not
# baked per-image. WEIGHTS_CACHE defaults to 9 (GiB); override with -e.
set -uo pipefail

BASE_IMAGE="${BASE_IMAGE:-draw-things-grpc-server-cli:sm75-v3}"
CLI_BINARY="${CLI_BINARY:-/home/tom/sm75-out/gRPCServerCLI}"
WC_GB="${WC_GB:-9}"
IMG="draw-things-grpc-server-cli:sm75-t"
CTX="/tmp/grpc-test-ctx"

# switch name -> `-e` args to pass to docker run
declare -a SWITCHES=(
  # baseline: default FP16 fused SDPA + FP16 GEMM (safe reference)
  "base|"
  # INT8 W8A8 GEMM only
  "gi8|-e CCV_GEMM_INT8=1"
  # sequence-length router only (INT8-QK on large attention extents)
  "route|-e CCV_QK_ROUTE=1"
  # INT8 GEMM + sequence router together
  "gi8-route|-e CCV_GEMM_INT8=1 -e CCV_QK_ROUTE=1"
  # fp16-SageAttention tile variant
  "sega|-e CCV_SEGA_MODE=fp16"
)

[ -x "$CLI_BINARY" ] || { echo "missing CLI binary: $CLI_BINARY" >&2; exit 1; }

# ---- build single image (baked default weights-cache; runtime switches via -e) ----
rm -rf "$CTX"; mkdir -p "$CTX"
cp -f "$CLI_BINARY" "$CTX/gRPCServerCLI"
cat > "$CTX/Dockerfile" <<DOCKER
FROM $BASE_IMAGE
COPY gRPCServerCLI /usr/local/bin/gRPCServerCLI
RUN chmod 0755 /usr/local/bin/gRPCServerCLI
ENV WEIGHTS_CACHE=${WC_GB}
DOCKER

echo "=== build $IMG ==="
cat "$CTX/Dockerfile"
docker build --rm -t "$IMG" -f "$CTX/Dockerfile" "$CTX" || { echo "build failed: $IMG" >&2; exit 1; }

# ---- print a run command for each switch combo ----
echo ""
echo "=== one image built: $IMG (WEIGHTS_CACHE=${WC_GB} baked) ==="
echo "=== ready-to-run per-switch containers (adjust PORT / -p as needed) ==="
for entry in "${SWITCHES[@]}"; do
  name="${entry%%|*}"
  eargs="${entry#*|}"
  echo ""
  echo "--- ${name} ---"
  echo "docker run --rm -d --gpus '\"device=0\"' --name sm75t-${name} \\"
  echo "  ${eargs} -e PORT=7859 -p 7859:7859 ${IMG}"
done