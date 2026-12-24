#!/usr/bin/env bash
set -euo pipefail

# Serve Qwen3.8-27B-W8A8 TP=4 + DSpark K=5 (Q=6) on 4x Ascend 910B4 (32GB)
# with PyPTO v7 Full-Model Runtime (PrefillMegaEngine + V14-2K MegaMTP StaticS=6 + DSpark P2P).

MODEL_DIR="${MODEL_DIR:-/home/models/Qwen3.8-27B-W8A8}"
DRAFT_DIR="${DRAFT_DIR:-/home/models/Qwen3.8-27B-DSpark}"
PORT="${PORT:-18651}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-17609365913}" # 16.40 GiB

if [[ -z "${GDN_PYPTO_RUNTIME_DIR:-}" ]]; then
  echo "ERROR: Please set GDN_PYPTO_RUNTIME_DIR to your built xllm_ops/gdn_pypto_runtime directory." >&2
  exit 1
fi

export VLLM_ASCEND_ENABLE_PYPTO=1
export GDN_PYPTO_BACKEND="${GDN_PYPTO_BACKEND:-pypto_mech1}"
export GDN_PYPTO_ENABLE_V14_DECODE="${GDN_PYPTO_ENABLE_V14_DECODE:-1}"
export GDN_PYPTO_V14_KERNEL_MODE="${GDN_PYPTO_V14_KERNEL_MODE:-2k}"
export GDN_PYPTO_V14_BUCKETS="${GDN_PYPTO_V14_BUCKETS:-1,4,8}"
export GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB="${GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB:-96}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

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
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --async-scheduling \
  --speculative-config "{\"method\":\"dspark\",\"model\":\"${DRAFT_DIR}\",\"num_speculative_tokens\":5}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,24,48,96,192],"pass_config":{"fuse_norm_quant":false,"fuse_act_quant":true}}' \
  --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}' \
  --seed 1024
