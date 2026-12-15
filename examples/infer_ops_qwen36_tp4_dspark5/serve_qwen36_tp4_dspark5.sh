#!/usr/bin/env bash
# Launch vLLM-Ascend 0.30.0 TP4 on Qwen3.6-27B-W8A8 + DSpark=5 with infer-ops.
#
# Prerequisites:
#   pip install <infer-ops wheel built from https://github.com/NAIE-lab/infer-ops>
#
# Usage:
#   bash examples/infer_ops_qwen36_tp4_dspark5/serve_qwen36_tp4_dspark5.sh \
#       <CARDS> <PORT> <MODEL_DIR> <DRAFT_DIR> [FUSE_NON_GDN=1]
#
# Example:
#   bash examples/infer_ops_qwen36_tp4_dspark5/serve_qwen36_tp4_dspark5.sh \
#       0,1,4,5 18080 /models/Qwen3.6-27B-W8A8 /models/Qwen3.6-27B-DSpark 1

set -eo pipefail

CARDS=${1:?e.g. 0,1,4,5}
PORT=${2:?e.g. 18080}
MODEL_DIR=${3:?path to Qwen3.6-27B-W8A8}
DRAFT_DIR=${4:?path to Qwen3.6-27B-DSpark (with lm_head.weight)}
FUSE_NON_GDN=${5:-1}

export ASCEND_VISIBLE_DEVICES="${CARDS}"
export ASCEND_RT_VISIBLE_DEVICES="${CARDS}"

# Enable vLLM-Ascend infer-ops worker + MegaGDN + MegaGdnFullDecode + non-GDN fused ops
export VLLM_ASCEND_ENABLE_INFER_OPS=1
export VLLM_ASCEND_GDN_BACKEND=mega
export INFER_OPS_ENABLE_GDN_SHIM=1
export INFER_OPS_FUSE_GDN_INPROJ=1
export INFER_OPS_FUSE_NON_GDN="${FUSE_NON_GDN}"
export INFER_OPS_FUSE_AR_NORM_QUANT=1
export INFER_OPS_FUSE_SPLIT_QKV_ROPE=1
export INFER_OPS_FUSE_DSPARK_AR=1
export INFER_OPS_FUSE_DSPARK_OPS=1
export INFER_OPS_DSPARK_ACLGRAPH=1
export INFER_OPS_DSPARK_ACLGRAPH_BUCKETS="1,2,4,8"
export INFER_OPS_ENABLE_P2P_ALLGATHER=0

# Recommended Ascend 910B4 / vLLM-Ascend 0.30.0 runtime settings
export HCCL_BUFFSIZE=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export TASK_QUEUE_ENABLE=1
export VLLM_ENGINE_READY_TIMEOUT_S=6000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HCCL_DETERMINISTIC=true
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_NO_USAGE_STATS=1
export VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

exec vllm serve "${MODEL_DIR}" \
    --served-model-name qwen36 \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --tensor-parallel-size 4 \
    --data-parallel-size 1 \
    --dtype bfloat16 \
    --quantization ascend \
    --mamba-ssm-cache-dtype bfloat16 \
    --max-model-len 131072 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 8320 \
    --gpu-memory-utilization 0.8 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --async-scheduling \
    --language-model-only \
    --enable-prompt-tokens-details \
    --trust-remote-code \
    --seed 1024 \
    --worker-cls vllm_ascend.worker.infer_ops_qwen_worker.QwenFusedAscendWorker \
    --speculative-config "{\"method\": \"dspark\", \"model\": \"${DRAFT_DIR}\", \"num_speculative_tokens\": 5, \"enforce_eager\": false}" \
    --additional-config '{"enable_cpu_binding": true, "scheduler_config": {"enable_balance_scheduling": false}}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12, 24, 48]}'
