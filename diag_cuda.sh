#!/usr/bin/env bash
# Investigate why local_config_cuda detect fails under bazel
set +e
pkill -f "A-server.jar" 2>/dev/null
sleep 2
cd /home/tom/draw-things-community-2080ti || exit 1
echo "=== create wrapper with logging ==="
cat > /tmp/pywrap <<'WEOF'
#!/usr/bin/env bash
echo "WRAPPER_CALLED args=[$@]" >> /tmp/pywrap.log
exec /usr/bin/python3 -W ignore::SyntaxWarning "$@"
WEOF
chmod +x /tmp/pywrap
rm -f /tmp/pywrap.log

echo "=== environment check ==="
echo "PATH=$HOME/bin:$HOME/swift/usr/bin:$PATH"
echo "which python3: $(which python3)"
echo "python3 version: $(python3 --version)"

echo "=== clean cuda repo ==="
rm -rf /home/tom/.cache/bazel/_bazel_tom/be03196aa31bdc06cc184125fe7eb042/external/local_config_cuda

echo "=== run bazel build (cwd project) ==="
export PATH="$HOME/bin:$HOME/swift/usr/bin:$PATH"
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897
export HTTPS_PROXY=http://127.0.0.1:7897
bazel build --config=cuda \
  --repo_env=TF_NEED_CUDA=1 \
  --repo_env=PYTHON_BIN_PATH=/tmp/pywrap \
  --repo_env=TF_CUDA_PATHS=/usr/local/cuda-13.1,/usr/local/cuda,/usr \
  --repo_env=CUDA_TOOLKIT_PATH=/usr/local/cuda-13.1 \
  --repo_env=GCC_HOST_COMPILER_PATH=/usr/bin/gcc \
  //Apps/Linux:gRPCServerCLI_tar > /tmp/grpc_build.log 2>&1
RC=$?
echo "bazel_rc=$RC"
echo "=== was wrapper called? ==="
if [ -f /tmp/pywrap.log ]; then
  echo "PYWRAP_LOG:"; cat /tmp/pywrap.log
else
  echo "wrapper was NOT called"
fi
echo "=== full log tail ==="
tail -30 /tmp/grpc_build.log