#!/usr/bin/env bash
set -euo pipefail

# Serve Qwen3.8-27B-W8A8 TP=4 + DSpark K=5 (Q=6) on 4x Ascend 910B4 (32GB)
# with PyPTO v7 Full-Model Runtime (PrefillMegaEngine + V14-2K MegaMTP StaticS=6 + DSpark P2P).
# Supports both --no-enable-prefix-caching (default) and --enable-prefix-caching (align mode).

MODEL_DIR="${MODEL_DIR:-/home/models/Qwen3.8-27B-W8A8}"
DRAFT_DIR="${DRAFT_DIR:-/home/models/Qwen3.8-27B-DSpark}"
PORT="${PORT:-18651}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-17609365913}" # 16.40 GiB
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-0}"

if [[ -z "${GDN_PYPTO_RUNTIME_DIR:-}" ]]; then
  echo "ERROR: Please set GDN_PYPTO_RUNTIME_DIR to your built xllm_ops/gdn_pypto_runtime directory." >&2
  exit 1
fi

# Prepend patched PyPTO 0.3.1 runtime package if provided (required to avoid +16~26 ms/step V14 overhead)
if [[ -n "${PYPTO_PKG_DIR:-}" ]]; then
  export PYTHONPATH="${PYPTO_PKG_DIR}:${PYTHONPATH:-}"
fi

export VLLM_ASCEND_ENABLE_PYPTO=1
export GDN_PYPTO_BACKEND="${GDN_PYPTO_BACKEND:-pypto_mech1}"
export GDN_PYPTO_ENABLE_V14_DECODE="${GDN_PYPTO_ENABLE_V14_DECODE:-1}"
export GDN_PYPTO_V14_KERNEL_MODE="${GDN_PYPTO_V14_KERNEL_MODE:-2k}"
export GDN_PYPTO_V14_BUCKETS="${GDN_PYPTO_V14_BUCKETS:-1,4,8}"
export GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB="${GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB:-96}"
export GDN_PYPTO_OPT_MAMBA_ALIGN_POST="${GDN_PYPTO_OPT_MAMBA_ALIGN_POST:-1}"
export GDN_PYPTO_MAMBA_TEMPORAL_TILES="${GDN_PYPTO_MAMBA_TEMPORAL_TILES:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

# All 10 patched PyPTO runtime optimization flags (also auto-defaulted in Python before import pypto)
export PYPTO_SHARED_RING_BUFFER="${PYPTO_SHARED_RING_BUFFER:-1}"
export PYPTO_TRIM_EMBEDDED_CF_CACHE="${PYPTO_TRIM_EMBEDDED_CF_CACHE:-1}"
export PYPTO_FREE_ON_DESTROY="${PYPTO_FREE_ON_DESTROY:-1}"
export PYPTO_SHMEM_HOST_ARENA="${PYPTO_SHMEM_HOST_ARENA:-1}"
export PYPTO_FAST_CTRL_ENTRY="${PYPTO_FAST_CTRL_ENTRY:-1}"
export PYPTO_EARLY_STOP_BEFORE_RESTORE="${PYPTO_EARLY_STOP_BEFORE_RESTORE:-1}"
export PYPTO_FAST_SCHE_ALLOC="${PYPTO_FAST_SCHE_ALLOC:-1}"
export PYPTO_SKIP_RESERVED_CPU_CALL="${PYPTO_SKIP_RESERVED_CPU_CALL:-1}"
export PYPTO_SKIP_RING_EVENTS="${PYPTO_SKIP_RING_EVENTS:-1}"
export PYPTO_LAUNCH_EARLY_MODE="${PYPTO_LAUNCH_EARLY_MODE:-1}"

PREFIX_CACHE_FLAG="--no-enable-prefix-caching"
if [[ "${ENABLE_PREFIX_CACHING}" == "1" || "${ENABLE_PREFIX_CACHING}" == "true" ]]; then
  PREFIX_CACHE_FLAG="--enable-prefix-caching"
fi

exec vllm serve "${MODEL_DIR}" \
  --served-model-name qwen38-27b \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --dtype bfloat16 \
  --quantization ascend \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --max-num-batched-tokens 8448 \
  --max-num-seqs 32 \
  --block-size 128 \
  --kv-cache-memory-bytes "${KV_CACHE_BYTES}" \
  --mamba-ssm-cache-dtype float32 \
  --language-model-only \
  "${PREFIX_CACHE_FLAG}" \
  --enable-chunked-prefill \
  --async-scheduling \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"${DRAFT_DIR}\",\"num_speculative_tokens\":5}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,24,48,96,192],"pass_config":{"fuse_norm_quant":false,"fuse_act_quant":true}}' \
  --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}' \
  --seed 1024
