#!/usr/bin/env bash
# Run on the host after checking device ownership. Only the host loopback port is published.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
model=${MODEL_PATH:-/home/models/Qwen3.8-27B-W8A8}
port=${PORT:-18639}
name=${NAME:-netinfer-q38}
image=quay.io/ascend/vllm-ascend@sha256:d1e08b0bf3d85124c20a253adfa9d8ff10754367c432fd1e8cfb27bd8a8e070e
cache=${CACHE_DIR:-"$root/.cache"}
[[ -f "$model/quant_model_description.json" ]] || { echo "Missing model at $model" >&2; exit 1; }
mkdir -p "$cache"/{triton,logs,xdg}
inventory=$(npu-smi info)
for rank in 0 1 2 3; do
    grep -Eq "\| +$rank +910B4 +\| +OK " <<<"$inventory" &&
        grep -Fq "No running processes found in NPU $rank " <<<"$inventory" ||
        { echo "NPU $rank busy, unhealthy or not a 910B4" >&2; exit 1; }
done
exec docker run --rm --privileged --name "$name" --shm-size=16g --ulimit memlock=-1:-1 \
    --tmpfs /niwork:rw,size=1g,mode=0700 -e ASCEND_WORK_PATH=/niwork \
    --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v /etc/hccn.conf:/etc/hccn.conf:ro -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
    -v "$root/netinfer:/app/netinfer:ro" -v "$model:/model:ro" -w /app \
    -v "$cache/triton:/root/.triton" -v "$cache/logs:/root/ascend/log" -v "$cache/xdg:/root/.cache" \
    -p "127.0.0.1:$port:8000" -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 -e HCCL_OP_EXPANSION_MODE=AIV \
    -e HCCL_DETERMINISTIC=true -e HCCL_BUFFSIZE=64 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    -e OMP_NUM_THREADS=1 -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
    "$image" python3 -u -m netinfer /model --host 0.0.0.0 "$@"
