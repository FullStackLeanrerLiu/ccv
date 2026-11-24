#!/usr/bin/env bash
# Probe find_cuda_config inside the dt-grpc-build-22.04 container with a
# -W-flagged python wrapper that keeps stderr clean (bazel treats stderr as err).
set -o pipefail
# python 3.10 wrapper: suppress Syntax/Deprecation for legacy rules_cuda scripts
cat > /usr/local/bin/pywrap <<'EOF'
#!/usr/bin/env bash
exec /usr/bin/python3 -W ignore::SyntaxWarning -W ignore::DeprecationWarning "$@"
EOF
chmod +x /usr/local/bin/pywrap

# locate find_cuda_config from the fetched rules_cuda
FC=$(find /tmp/bazel-home -path "*build_bazel_rules_cuda/gpus/find_cuda_config.py" 2>/dev/null | head -1)
echo "FC=$FC"
if [ -z "$FC" ]; then
  # fetch may not have populated yet; try the workspace indirect
  FC=$(find / -path "*build_bazel_rules_cuda/gpus/find_cuda_config.py*" 2>/dev/null | grep -v "find_cuda_config.py.gz" | head -1)
  echo "FC2=$FC"
fi

export TF_CUDA_PATHS=/usr/local/cuda,/usr
echo "=== probe cuda cudnn ==="
PYTHON_BIN_PATH=/usr/local/bin/pywrap python3 "$FC" cuda cudnn 2>/tmp/pe.err
echo "rc=$?"
echo "=== stderr ==="
cat /tmp/pe.err | head -20