#!/bin/bash
# Launch Qwen3.8-27B-W8A8 + DSpark K=7 (TP=4) with vLLM-Ascend PyPTO V14-2K-Turbo.
#
# Defaults:
#   - VLLM_ASCEND_ENABLE_PYPTO_V14=1 (automatically selects vllm_ascend.pypto.worker.PyptoV14Worker)
#   - PYPTO_V14_KERNEL_MODE=2k       (2 mega-kernels/bucket + fused Triton boundary ops + direct KV write)
#   - PYPTO_V14_BATCH_SIZES=8        (T=64 bucket covering B=1..8 with 100% prep_graph; ~6.2-6.8 GiB free HBM)
#   - PYPTO_V14_MIXED=0              (native compiled prefill/mixed + PyPTO NPUGraph pure spec-decode verify)
#
# Usage:
#   bash examples/pypto_v14/serve_qwen3_next_dspark_k7.sh [RUN_DIR] [PORT] [MAX_NUM_BATCHED_TOKENS]
#
# Optional overrides:
#   MODEL_PATH=/path/to/Qwen3.8-27B-W8A8
#   DRAFT_MODEL_PATH=/path/to/Qwen3.8-27B-DSpark
#   ASCEND_VISIBLE_DEVICES=0,1,4,5
#   PYPTO_V14_KERNEL_MODE=1k PYPTO_V14_BATCH_SIZES=1,8

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

ATTEMPT="${1:-/tmp/pypto_v14_serve}"
PORT="${2:-49518}"
MAX_BATCHED="${3:-16384}"
MODEL_PATH="${MODEL_PATH:-/home/models/Qwen3.8-27B-W8A8}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-/home/models/Qwen3.8-27B-DSpark}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3.8-27b}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-11811160064}"

mkdir -p "$ATTEMPT"

unset LD_PRELOAD LD_LIBRARY_PATH ASCEND_CUSTOM_OPP_PATH PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

VENDOR="$REPO_ROOT/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
if [[ ! -d "$VENDOR" ]]; then
  VENDOR="/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
fi
export ASCEND_CUSTOM_OPP_PATH="$VENDOR"
export LD_LIBRARY_PATH="$VENDOR/op_api/lib:/usr/local/python3.12.16/lib/python3.12/site-packages/torch/lib:/usr/local/python3.12.16/lib/python3.12/site-packages/torch_npu/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:-0,1,4,5}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$ASCEND_VISIBLE_DEVICES}"
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-1}"
export VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1
export HCCL_DETERMINISTIC=strict
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$ATTEMPT/hf-cache"
export VLLM_CACHE_ROOT="$ATTEMPT/vllm-cache"

# Opt-in PyPTO V14 worker via vllm_ascend.envs + platform.py (no --worker-cls needed)
export VLLM_ASCEND_ENABLE_PYPTO_V14=1
export PYPTO_V14_KERNEL_MODE="${PYPTO_V14_KERNEL_MODE:-2k}"
export PYPTO_V14_BATCH_SIZES="${PYPTO_V14_BATCH_SIZES:-8}"
export PYPTO_V14_MIXED="${PYPTO_V14_MIXED:-0}"
export PYPTO_V14_MIXED_MAX_T="${PYPTO_V14_MIXED_MAX_T:-128}"
export PYPTO_V14_MAX_SEQ="${PYPTO_V14_MAX_SEQ:-33792}"
export PYPTO_V14_SCHED_MODE="${PYPTO_V14_SCHED_MODE:-1}"
export PYPTO_V14_STITCH_MAX="${PYPTO_V14_STITCH_MAX:-6}"
export PYPTO_V14_FAST_GDN="${PYPTO_V14_FAST_GDN:-1}"
export PYPTO_V14_PREP_GRAPH="${PYPTO_V14_PREP_GRAPH:-1}"
export PYPTO_V14_RECORD_EVENTS="${PYPTO_V14_RECORD_EVENTS:-0}"
export PYPTO_V14_VERIFY_STEPS="${PYPTO_V14_VERIFY_STEPS:-0}"
export PYPTO_V14_STAT_DIR="${PYPTO_V14_STAT_DIR:-$ATTEMPT/pypto-stats}"

exec vllm serve "$MODEL_PATH" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size 4 \
  --data-parallel-size 1 \
  --dtype bfloat16 \
  --quantization ascend \
  --mamba-ssm-cache-dtype float32 \
  --seed 1024 \
  --language-model-only \
  --trust-remote-code \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --max-num-batched-tokens "$MAX_BATCHED" \
  --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
  --block-size 128 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --async-scheduling \
  --reasoning-parser qwen3 \
  --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}' \
  --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":7,\"model\":\"$DRAFT_MODEL_PATH\"}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[64],"pass_config":{"fuse_norm_quant":false,"fuse_act_quant":true}}'
