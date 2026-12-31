# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""vLLM-Ascend v0.30.0 full-model integration worker for PyPTO Mechanism 1 Runtime.

Supports clean 3-way A/B/C comparison inside stock `vllm-ascend:v0.30.0-openeuler`
via environment variable `GDN_PYPTO_BACKEND`:
  - `official`       : Unmodified stock vllm-ascend 0.30.0 backend
  - `aclnn_megagdn`  : Baseline ACLNN custom_ops_lib (MegaGdn{PrefillOp,Decode,MtpDecode})
  - `pypto_mech1`    : Unified PyPTO Mechanism 1 full-model runtime:
                       1) GDN MegaGdn{Prefill,Decode,MtpDecode} (P0+P1+P2)
                       2) NZ Decode Quantized (W8A8_DYNAMIC / W8A8) & BF16 MatMul
                       3) Direct-IPC HCCS P2P AllReduce + Residual Add + (1+Gamma) RMSNorm
                       4) GDN QKVZBA Split & Full-Attention SplitQKV + QK-RMSNorm + MRoPE + SigmoidGate

Individual non-GDN M1 operator families can also be toggled for ablation via:
  - `GDN_PYPTO_ENABLE_MATMUL=1|0`   (default 1)
  - `GDN_PYPTO_ENABLE_P2P_NORM=1|0` (default 1)
  - `GDN_PYPTO_ENABLE_QKVZBA=1|0`   (default 1)
  - `GDN_PYPTO_ENABLE_MROPE=1|0`    (default 1)
"""

from __future__ import annotations

import inspect
import math
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from einops import rearrange
from vllm.distributed import (
    get_pcp_group,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    record_attention_compute_start,
)
from vllm_ascend.ops import gdn as vllm_gdn
from vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape import (
    fused_qkvzba_split_reshape_cat,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ
from vllm_ascend.worker.worker import NPUWorker

logger = init_logger(__name__)

_HEAD_DIM = 128
_MAX_DECODE_BATCH = 32
_MAX_MTP_BATCH = 16
_MAX_MTP_BATCH_DIRECT = 64
_MAX_MTP_SEQ = 17
_ACLNN_MAX_CACHE_SLOTS = 1024
_P2P_MAX_TOKENS = 16384
_P2P_MODE0_MAX_TOKENS_TP4 = int(os.getenv("GDN_PYPTO_P2P_MODE0_MAX_T_TP4", "256"))
_P2P_MODE3_MIN_T = int(os.getenv("GDN_PYPTO_P2P_MODE3_MIN_T", "128"))
_P2P_MODE3_MAX_T = int(os.getenv("GDN_PYPTO_P2P_MODE3_MAX_T", "256"))
_QUANT_MM_DYN_MAX_M = int(os.getenv("GDN_PYPTO_QMM_DYN_MAX_M", "64"))
_QUANT_MM_DYN_MAX_KN = int(os.getenv("GDN_PYPTO_QMM_DYN_MAX_KN", "45000000"))
_QUANT_MM_STATIC_MAX_M = int(os.getenv("GDN_PYPTO_QMM_STATIC_MAX_M", "64"))
_BF16_MM_MAX_M = int(os.getenv("GDN_PYPTO_BF16_MM_MAX_M", "16"))
_P2P_TP_SIZE = 1
_P2P_FUSED_TARGET_PAIRS = 0
_P2P_FUSED_DRAFT_PAIRS = 0
_FUSED_SWIGLU_MLPS = 0
_FUSED_SIGMOID_ATTNS = 0
_SHARED_GDN_INPROJS = 0
_FUSED_P2P_DYNQ_NORMS = 0
_GDN_SSM_DTYPE = ""


def _p2p_mode0_max_tokens() -> int:
    return _P2P_MODE0_MAX_TOKENS_TP4 if _P2P_TP_SIZE >= 4 else _P2P_MAX_TOKENS

_VLLM_PYPTO_OPTIN = os.getenv("VLLM_ASCEND_ENABLE_PYPTO", "0").strip().lower() not in (
    "",
    "0",
    "false",
    "no",
    "off",
)
_BACKEND = os.getenv(
    "GDN_PYPTO_BACKEND", "pypto_mech1" if _VLLM_PYPTO_OPTIN else "official"
).strip().lower()
if _BACKEND not in ("official", "aclnn_megagdn", "pypto_mech1"):
    raise ValueError(f"Unsupported GDN_PYPTO_BACKEND={_BACKEND!r}")


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name, "1" if default else "0").strip().lower()
    return raw not in ("0", "false", "no", "off")


_IS_MECH1 = _BACKEND == "pypto_mech1"
_ENABLE_MATMUL = _IS_MECH1 and _env_flag("GDN_PYPTO_ENABLE_MATMUL", True)
_ENABLE_P2P_NORM = _IS_MECH1 and _env_flag("GDN_PYPTO_ENABLE_P2P_NORM", True)
_ENABLE_QKVZBA = _IS_MECH1 and _env_flag("GDN_PYPTO_ENABLE_QKVZBA", True)
_ENABLE_MROPE = _IS_MECH1 and _env_flag("GDN_PYPTO_ENABLE_MROPE", True)
_ENABLE_PREFILL_MEGA = _IS_MECH1 and _ENABLE_P2P_NORM and _env_flag("GDN_PYPTO_ENABLE_PREFILL_MEGA", True)
_ENABLE_FUSE_SWIGLU_DYNQ = _IS_MECH1 and _env_flag("GDN_PYPTO_FUSE_SWIGLU_DYNQ", True)
_FUSE_SWIGLU_DYNQ_MIN_T = max(1, int(os.getenv("GDN_PYPTO_FUSE_SWIGLU_DYNQ_MIN_T", "1")))
_ENABLE_FUSE_SIGMOID_DYNQ = _IS_MECH1 and _ENABLE_MROPE and _env_flag("GDN_PYPTO_FUSE_SIGMOID_DYNQ", True)
_ENABLE_SHARE_GDN_INPROJ_QUANT = _IS_MECH1 and _env_flag("GDN_PYPTO_SHARE_GDN_INPROJ_QUANT", True)
_ENABLE_FUSE_P2P_DYNQ = _IS_MECH1 and _ENABLE_P2P_NORM and _env_flag("GDN_PYPTO_FUSE_P2P_DYNQ", False)
_ENABLE_DSPARK_MEGA = _IS_MECH1 and _env_flag("GDN_PYPTO_DSPARK_MEGA", False)
_ENABLE_OPT_MAMBA_ALIGN_POST = _IS_MECH1 and _env_flag("GDN_PYPTO_OPT_MAMBA_ALIGN_POST", True)
_MAMBA_TEMPORAL_TILES = max(1, int(os.getenv("GDN_PYPTO_MAMBA_TEMPORAL_TILES", "1")))
_ENABLE_V14_DECODE = _IS_MECH1 and _env_flag("GDN_PYPTO_ENABLE_V14_DECODE", _VLLM_PYPTO_OPTIN)
def _parse_v14_batch_sizes() -> tuple[int, ...] | str:
    raw = (
        os.getenv("GDN_PYPTO_V14_BUCKETS", "").strip()
        or os.getenv("GDN_PYPTO_V14_BATCH_SIZES", "").strip()
        or os.getenv("PYPTO_V14_BATCH_SIZES", "").strip()
        or "1,4,8"
    )
    if raw.lower() == "auto":
        return "auto"
    parsed = tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip() and int(x.strip()) > 0}))
    return parsed if parsed else (1, 4, 8)


_V14_BATCH_SIZES: tuple[int, ...] | str = _parse_v14_batch_sizes()
_V14_KERNEL_MODE = os.getenv("GDN_PYPTO_V14_KERNEL_MODE", os.getenv("PYPTO_V14_KERNEL_MODE", "2k")).strip().lower()
_V14_VERIFY_STEPS = int(os.getenv("GDN_PYPTO_V14_VERIFY_STEPS", os.getenv("PYPTO_V14_VERIFY_STEPS", "0")))
_V14_MAX_SEQ = int(os.getenv("GDN_PYPTO_V14_MAX_SEQ", os.getenv("PYPTO_V14_MAX_SEQ", "33792")))
_V14_SCHED_MODE = int(os.getenv("GDN_PYPTO_V14_SCHED_MODE", os.getenv("PYPTO_V14_SCHED_MODE", "1")))
_V14_STITCH_MAX = int(os.getenv("GDN_PYPTO_V14_STITCH_MAX", os.getenv("PYPTO_V14_STITCH_MAX", "6")))
_V14_FAST_GDN = _env_flag("GDN_PYPTO_V14_FAST_GDN", _env_flag("PYPTO_V14_FAST_GDN", True))
_V14_PREP_GRAPH = _env_flag("GDN_PYPTO_V14_PREP_GRAPH", _env_flag("PYPTO_V14_PREP_GRAPH", True))
_V14_RECORD_EVENTS = _env_flag("GDN_PYPTO_V14_RECORD_EVENTS", _env_flag("PYPTO_V14_RECORD_EVENTS", False))
_V14_ENABLE_MIXED = _env_flag("GDN_PYPTO_V14_MIXED", _env_flag("PYPTO_V14_MIXED", False))
_V14_MIXED_MAX_T = int(os.getenv("GDN_PYPTO_V14_MIXED_MAX_T", os.getenv("PYPTO_V14_MIXED_MAX_T", "128")))

if _ENABLE_V14_DECODE:
    # Auto-default all 10 patched PyPTO runtime optimization env vars BEFORE any `import pypto`
    for _pypto_k in (
        "PYPTO_SHARED_RING_BUFFER",
        "PYPTO_TRIM_EMBEDDED_CF_CACHE",
        "PYPTO_FREE_ON_DESTROY",
        "PYPTO_SHMEM_HOST_ARENA",
        "PYPTO_FAST_CTRL_ENTRY",
        "PYPTO_EARLY_STOP_BEFORE_RESTORE",
        "PYPTO_FAST_SCHE_ALLOC",
        "PYPTO_SKIP_RESERVED_CPU_CALL",
        "PYPTO_SKIP_RING_EVENTS",
        "PYPTO_LAUNCH_EARLY_MODE",
    ):
        os.environ.setdefault(_pypto_k, "1")
    try:
        from vllm_ascend.pypto.pypto_v14_decode import PyptoTP4V14Extension as _V14DecodeMixin
    except ImportError:
        _RT_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _RT_ROOT_DIR not in sys.path:
            sys.path.insert(0, _RT_ROOT_DIR)
        from pypto_v14_decode import PyptoTP4V14Extension as _V14DecodeMixin
else:

    class _V14DecodeMixin:  # type: ignore[no-redef]
        pass

_STATS: dict[str, int] = {
    "prefill_megagdn": 0,
    "decode_megagdn": 0,
    "mtp_megagdn": 0,
    "mixed_megagdn": 0,
    "mixed_megagdn_zerocopy": 0,
    "fallback_native": 0,
    "profile_skip": 0,
    "quant_matmul_m1": 0,
    "bf16_matmul_m1": 0,
    "p2p_allreduce_rmsnorm_m1": 0,
    "p2p_rms_allreduce_rmsnorm_m1": 0,
    "p2p_sp_norm_quant_m1": 0,
    "p2p_ar_norm_quant_m1": 0,
    "p2p_ar_norm_quant_aclgraph_m1": 0,
    "local_rmsnorm_m1": 0,
    "swiglu_dynquant_m1": 0,
    "dynquant_m1": 0,
    "qkvzba_m1": 0,
    "mrope_m1": 0,
    "fia_gate_m1": 0,
    "fia_gate_dynquant_m1": 0,
    "prefill_mega_calls": 0,
    "prefill_mega_mixed_calls": 0,
    "mamba_align_post_skipped": 0,
    "mamba_align_post_ran": 0,
}
_CUMULATIVE_STATS: dict[str, int] = {k: 0 for k in _STATS}

_EXT = None
_ACLNN = None
_PREPARED_LINEAR_INPUT_CLS: Any = None
_PATCHED_MLP_CLASSES: dict[type, Any] = {}
_ORIG_FORWARD_CORE = None
_ORIG_W8A8_DYN_APPLY = None
_ORIG_W8A8_STATIC_APPLY = None
_ORIG_UNQUANT_APPLY = None
_ORIG_GEMMA_RMSNORM_FORWARD = None
_ORIG_RMSNORM_FORWARD = None
_ORIG_QWEN3_NEXT_ATTN_FORWARD = None
_ORIG_QWEN3_5_CAUSAL_FORWARD = None
_ORIG_QWEN3_5_COND_FORWARD = None
_ORIG_GDN_META_BUILD = None
_ORIG_POSTPROCESS_MAMBA_ALIGN_GPU = None
_PREFILL_MEGA_ENGINE = None
_PATCH_INSTALLED = False

_MASK_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_MROPE_PATTERN_CACHE: dict[tuple[torch.device, tuple[int, ...], bool], torch.Tensor] = {}
_SHARED_SCRATCH: dict[tuple[Any, ...], Any] = {}

_STATE_IO_BLOCK = 4096


@triton.jit
def _gather_rows_kernel(
    src_ptr,
    idx_ptr,
    dst_ptr,
    stride_src_row: tl.int64,
    stride_idx,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    blk = tl.program_id(0)
    b = tl.program_id(1)
    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < row_size
    slot = tl.load(idx_ptr + b * stride_idx).to(tl.int64)
    valid = (slot >= 0) & mask
    safe_slot = tl.where(slot >= 0, slot, 0)
    vals = tl.load(src_ptr + safe_slot * stride_src_row + offs, mask=valid, other=0.0)
    tl.store(dst_ptr + b * row_size + offs, vals, mask=mask)


@triton.jit
def _scatter_rows_kernel(
    dst_ptr,
    idx_ptr,
    src_ptr,
    stride_dst_row: tl.int64,
    stride_idx,
    stride_src_row: tl.int64,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    blk = tl.program_id(0)
    b = tl.program_id(1)
    offs = blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < row_size
    slot = tl.load(idx_ptr + b * stride_idx).to(tl.int64)
    valid = (slot >= 0) & mask
    safe_slot = tl.where(slot >= 0, slot, 0)
    vals = tl.load(src_ptr + b * stride_src_row + offs, mask=valid)
    tl.store(dst_ptr + safe_slot * stride_dst_row + offs, vals, mask=valid)


def _gather_rows_into(state: torch.Tensor, indices: torch.Tensor, out: torch.Tensor) -> None:
    """Stride-aware gather: never materializes a contiguous copy of padded hybrid KV caches."""
    n = indices.numel()
    if n == 0:
        return
    row_size = math.prod(state.shape[1:])
    grid = (triton.cdiv(row_size, _STATE_IO_BLOCK), n)
    _gather_rows_kernel[grid](
        state,
        indices,
        out,
        state.stride(0),
        indices.stride(0),
        row_size=row_size,
        BLOCK_SIZE=_STATE_IO_BLOCK,
        num_warps=8,
    )


def _scatter_rows_from(state: torch.Tensor, indices: torch.Tensor, src: torch.Tensor) -> None:
    """Stride-aware scatter: never materializes a contiguous copy of padded hybrid KV caches."""
    n = indices.numel()
    if n == 0:
        return
    row_size = math.prod(state.shape[1:])
    grid = (triton.cdiv(row_size, _STATE_IO_BLOCK), n)
    _scatter_rows_kernel[grid](
        state,
        indices,
        src,
        state.stride(0),
        indices.stride(0),
        src.stride(0),
        row_size=row_size,
        BLOCK_SIZE=_STATE_IO_BLOCK,
        num_warps=8,
    )


def _get_masks(
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device, dtype)
    cached = _MASK_CACHE.get(key)
    if cached is None:
        mask_lower = torch.tril(
            torch.ones((_HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=device),
            diagonal=-1,
        )
        mask_full = torch.tril(
            torch.ones((_HEAD_DIM, _HEAD_DIM), dtype=torch.float32, device=device),
        )
        minus_identity = torch.zeros((_HEAD_DIM, _HEAD_DIM), dtype=dtype, device=device)
        minus_identity.fill_diagonal_(-1)
        cached = (mask_lower, mask_full, minus_identity)
        _MASK_CACHE[key] = cached
    return cached


def _get_mrope_gather_pattern(
    device: torch.device,
    mrope_section: list[int] | tuple[int, ...],
    is_interleaved: bool,
    rope_dim: int = 64,
) -> torch.Tensor:
    sec_tuple = tuple(int(s) for s in mrope_section)
    key = (device, sec_tuple, bool(is_interleaved))
    pat = _MROPE_PATTERN_CACHE.get(key)
    if pat is not None:
        return pat
    half = rope_dim // 2
    sec_t = sec_tuple[0] if len(sec_tuple) > 0 else half
    sec_h = sec_tuple[1] if len(sec_tuple) > 1 else 0
    sec_w = sec_tuple[2] if len(sec_tuple) > 2 else 0
    offs = [0] * rope_dim
    for i in range(half):
        if is_interleaved:
            if (i % 3) == 1 and i <= 3 * sec_h:
                plane = 1
            elif (i % 3) == 2 and i <= 3 * sec_w:
                plane = 2
            else:
                plane = 0
        else:
            if i < sec_t:
                plane = 0
            elif i < sec_t + sec_h:
                plane = 1
            else:
                plane = 2
        # Byte offsets into 3*64 bf16 buffer (kernel auto-doubles when cos_sin_cache is fp32)
        offs[i] = 2 * (plane * rope_dim + i)
        offs[half + i] = 2 * (plane * rope_dim + half + i)
    pat = torch.tensor(offs, dtype=torch.int32, device=device)
    _MROPE_PATTERN_CACHE[key] = pat
    return pat


# ==============================================================================
# Non-GDN Mechanism 1 Custom Ops (ACLGraph & torch.compile PrivateUse1-safe!)
# ==============================================================================


def _pypto_quant_matmul_dynamic_op(
    quantized_x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_fp32: torch.Tensor,
    pertoken_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m = int(quantized_x.shape[0])
    k = int(quantized_x.shape[1])
    n = int(weight.shape[1])
    if (
        _ENABLE_MATMUL
        and _EXT is not None
        and 1 <= m <= _QUANT_MM_DYN_MAX_M
        and (k * n) <= _QUANT_MM_DYN_MAX_KN
        and _EXT.can_quant_matmul_m1(m, k, n)
        and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ
    ):
        qx = quantized_x if quantized_x.is_contiguous() else quantized_x.contiguous()
        pts = pertoken_scale if pertoken_scale.is_contiguous() else pertoken_scale.contiguous()
        ws = weight_scale_fp32 if weight_scale_fp32.is_contiguous() else weight_scale_fp32.contiguous()
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
        out = torch.empty((m, n), dtype=torch.bfloat16, device=quantized_x.device)
        _EXT.run_quant_matmul_m1(qx, weight, ws, pts, b_c, out, True)
        _STATS["quant_matmul_m1"] += 1
        return out
    return torch_npu.npu_quant_matmul(
        quantized_x,
        weight,
        weight_scale,
        pertoken_scale=pertoken_scale,
        bias=bias,
        output_dtype=torch.bfloat16,
    )


def _pypto_quant_matmul_dynamic_fake(
    quantized_x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_fp32: torch.Tensor,
    pertoken_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return quantized_x.new_empty((quantized_x.shape[0], weight.shape[1]), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="pypto_quant_matmul_dynamic",
    op_func=_pypto_quant_matmul_dynamic_op,
    mutates_args=[],
    fake_impl=_pypto_quant_matmul_dynamic_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_quant_matmul_static_op(
    quantized_x: torch.Tensor,
    weight: torch.Tensor,
    deq_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    m = int(quantized_x.shape[0])
    k = int(quantized_x.shape[1])
    n = int(weight.shape[1])
    if (
        _ENABLE_MATMUL
        and _EXT is not None
        and 1 <= m <= _QUANT_MM_STATIC_MAX_M
        and deq_scale.dtype == torch.float32
        and (bias is None or bias.dtype == torch.int32)
        and _EXT.can_quant_matmul_m1(m, k, n)
        and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ
    ):
        qx = quantized_x if quantized_x.is_contiguous() else quantized_x.contiguous()
        ds = deq_scale if deq_scale.is_contiguous() else deq_scale.contiguous()
        b_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
        out = torch.empty((m, n), dtype=torch.bfloat16, device=quantized_x.device)
        _EXT.run_quant_matmul_m1(qx, weight, ds, None, b_c, out, False)
        _STATS["quant_matmul_m1"] += 1
        return out
    return torch_npu.npu_quant_matmul(
        quantized_x,
        weight,
        deq_scale,
        bias=bias,
        output_dtype=torch.bfloat16,
    )


def _pypto_quant_matmul_static_fake(
    quantized_x: torch.Tensor,
    weight: torch.Tensor,
    deq_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return quantized_x.new_empty((quantized_x.shape[0], weight.shape[1]), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="pypto_quant_matmul_static",
    op_func=_pypto_quant_matmul_static_op,
    mutates_args=[],
    fake_impl=_pypto_quant_matmul_static_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_bf16_matmul_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and weight.ndim == 2:
        k = int(x.shape[-1])
        m = int(x.numel() // k) if k > 0 else 0
        n = int(weight.shape[0])
        if (
            _ENABLE_MATMUL
            and _EXT is not None
            and 1 <= m <= _BF16_MM_MAX_M
            and k == int(weight.shape[1])
            and _EXT.can_bf16_matmul_m1(m, k, n, True)
            and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ
        ):
            x_2d = x.reshape(m, k)
            if not x_2d.is_contiguous():
                x_2d = x_2d.contiguous()
            y_2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _EXT.run_bf16_matmul_m1(x_2d, weight, y_2d, True)
            if bias is not None:
                y_2d.add_(bias)
            _STATS["bf16_matmul_m1"] += 1
            return y_2d.view(*x.shape[:-1], n)
    return torch.nn.functional.linear(x, weight, bias)


def _pypto_bf16_matmul_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="pypto_bf16_matmul",
    op_func=_pypto_bf16_matmul_op,
    mutates_args=[],
    fake_impl=_pypto_bf16_matmul_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_gemma_add_rmsnorm_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fuse_p2p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = int(weight.numel())
    t = int(x.numel() // h) if h > 0 else 0
    if (
        _EXT is not None
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and h > 0
        and (h % 64) == 0
        and h <= 8192
    ):
        if fuse_p2p:
            if 1 <= t <= _p2p_mode0_max_tokens() and _EXT.is_p2p_ready():
                x_c = x if x.is_contiguous() else x.contiguous()
                r_c = residual if residual.is_contiguous() else residual.contiguous()
                w_c = weight if weight.is_contiguous() else weight.contiguous()
                y_out = torch.empty_like(x_c)
                res_out = torch.empty_like(r_c)
                _EXT.run_p2p_allreduce_rmsnorm_m1(x_c, r_c, w_c, y_out, res_out, float(eps), True)
                _STATS["p2p_allreduce_rmsnorm_m1"] += 1
                return y_out, res_out
            # Large-T fallback (e.g., T > 512 at TP>=4): complete deferred TP AllReduce via HCCL, then local M1 Add+RMSNorm!
            x = tensor_model_parallel_all_reduce(x)

        if t >= 1:
            x_c = x if x.is_contiguous() else x.contiguous()
            r_c = residual if residual.is_contiguous() else residual.contiguous()
            w_c = weight if weight.is_contiguous() else weight.contiguous()
            y_out = torch.empty_like(x_c)
            res_out = torch.empty_like(r_c)
            _EXT.run_gamma_add_rmsnorm_m1(x_c, r_c, w_c, y_out, res_out, float(eps), True)
            _STATS["local_rmsnorm_m1"] += 1
            return y_out, res_out

    if fuse_p2p:
        x = tensor_model_parallel_all_reduce(x)
    y_out, _, res_out = torch_npu.npu_add_rms_norm(x, residual, 1.0 + weight, float(eps))
    return y_out, res_out


def _pypto_gemma_add_rmsnorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fuse_p2p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


direct_register_custom_op(
    op_name="pypto_gemma_add_rmsnorm",
    op_func=_pypto_gemma_add_rmsnorm_op,
    mutates_args=[],
    fake_impl=_pypto_gemma_add_rmsnorm_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_rms_add_rmsnorm_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fuse_p2p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = int(weight.numel())
    t = int(x.numel() // h) if h > 0 else 0
    if (
        _EXT is not None
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and h > 0
        and (h % 64) == 0
        and h <= 8192
    ):
        if fuse_p2p:
            if 1 <= t <= _p2p_mode0_max_tokens() and _EXT.is_p2p_ready():
                x_c = x if x.is_contiguous() else x.contiguous()
                r_c = residual if residual.is_contiguous() else residual.contiguous()
                w_c = weight if weight.is_contiguous() else weight.contiguous()
                y_out = torch.empty_like(x_c)
                res_out = torch.empty_like(r_c)
                _EXT.run_p2p_allreduce_rmsnorm_m1(x_c, r_c, w_c, y_out, res_out, float(eps), False)
                _STATS["p2p_rms_allreduce_rmsnorm_m1"] += 1
                return y_out, res_out
            x = tensor_model_parallel_all_reduce(x)

        if t >= 1:
            x_c = x if x.is_contiguous() else x.contiguous()
            r_c = residual if residual.is_contiguous() else residual.contiguous()
            w_c = weight if weight.is_contiguous() else weight.contiguous()
            y_out = torch.empty_like(x_c)
            res_out = torch.empty_like(r_c)
            _EXT.run_gamma_add_rmsnorm_m1(x_c, r_c, w_c, y_out, res_out, float(eps), False)
            _STATS["local_rmsnorm_m1"] += 1
            return y_out, res_out

    if fuse_p2p:
        x = tensor_model_parallel_all_reduce(x)
    y_out, _, res_out = torch_npu.npu_add_rms_norm(x, residual, weight, float(eps))
    return y_out, res_out


def _pypto_rms_add_rmsnorm_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fuse_p2p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(residual)


direct_register_custom_op(
    op_name="pypto_rms_add_rmsnorm",
    op_func=_pypto_rms_add_rmsnorm_op,
    mutates_args=[],
    fake_impl=_pypto_rms_add_rmsnorm_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_gemma_rmsnorm_only_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    h = int(weight.numel())
    t = int(x.numel() // h) if h > 0 else 0
    if (
        _EXT is not None
        and t >= 1
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and h > 0
        and (h % 64) == 0
        and h <= 8192
    ):
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        y_out = torch.empty_like(x_c)
        _EXT.run_rmsnorm_m1(x_c, w_c, y_out, float(eps), True)
        _STATS["local_rmsnorm_m1"] += 1
        return y_out
    y_out, _ = torch_npu.npu_rms_norm(x, 1.0 + weight, float(eps))
    return y_out


def _pypto_gemma_rmsnorm_only_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="pypto_gemma_rmsnorm_only",
    op_func=_pypto_gemma_rmsnorm_only_op,
    mutates_args=[],
    fake_impl=_pypto_gemma_rmsnorm_only_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_split_qkvzba_gqa_op(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
    gqa_interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = int(mixed_qkvz.shape[0])
    qkv_cols = 2 * num_heads_qk * head_qk + num_heads_v * head_v
    in_qkvz_cols = qkv_cols + num_heads_v * head_v
    nk_kernel = int(num_heads_qk) if gqa_interleaved else 1
    nv_kernel = int(num_heads_v)
    kd_kernel = int(head_qk) if gqa_interleaved else int(num_heads_qk * head_qk)
    vd_kernel = int(head_v)
    if (
        _EXT is not None
        and mixed_qkvz.dtype == torch.bfloat16
        and mixed_ba.dtype == torch.bfloat16
        and int(mixed_qkvz.shape[-1]) == in_qkvz_cols
        and int(mixed_ba.shape[-1]) == 2 * nv_kernel
        and (kd_kernel % 16) == 0
        and (vd_kernel % 16) == 0
        and nk_kernel > 0
        and (nv_kernel % nk_kernel) == 0
        and (6 * in_qkvz_cols + 512 * nv_kernel) <= 180 * 1024
    ):
        qkvz_c = mixed_qkvz if mixed_qkvz.is_contiguous() else mixed_qkvz.contiguous()
        ba_c = mixed_ba if mixed_ba.is_contiguous() else mixed_ba.contiguous()
        qkv_out = torch.empty((t, qkv_cols), dtype=torch.bfloat16, device=mixed_qkvz.device)
        z_out = torch.empty((t, nv_kernel, vd_kernel), dtype=torch.bfloat16, device=mixed_qkvz.device)
        b_out = torch.empty((t, nv_kernel), dtype=torch.bfloat16, device=mixed_qkvz.device)
        a_out = torch.empty((t, nv_kernel), dtype=torch.bfloat16, device=mixed_qkvz.device)
        _EXT.run_split_qkvzba_gqa_m1(
            qkvz_c,
            ba_c,
            qkv_out,
            z_out,
            b_out,
            a_out,
            nk_kernel,
            nv_kernel,
            kd_kernel,
            vd_kernel,
        )
        _STATS["qkvzba_m1"] += 1
        return qkv_out, z_out, b_out, a_out
    if gqa_interleaved:
        return fused_qkvzba_split_reshape_cat(
            mixed_qkvz,
            mixed_ba,
            num_heads_qk,
            num_heads_v,
            head_qk,
            head_v,
        )
    qkv_v, z_flat = mixed_qkvz.split([qkv_cols, nv_kernel * vd_kernel], dim=-1)
    b_v, a_v = mixed_ba.chunk(2, dim=-1)
    return (
        qkv_v.contiguous(),
        z_flat.reshape(t, nv_kernel, vd_kernel).contiguous(),
        b_v.contiguous(),
        a_v.contiguous(),
    )


def _pypto_split_qkvzba_gqa_fake(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
    gqa_interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = mixed_qkvz.shape[0]
    qkv_cols = 2 * num_heads_qk * head_qk + num_heads_v * head_v
    return (
        mixed_qkvz.new_empty((t, qkv_cols)),
        mixed_qkvz.new_empty((t, num_heads_v, head_v)),
        mixed_qkvz.new_empty((t, num_heads_v)),
        mixed_qkvz.new_empty((t, num_heads_v)),
    )


direct_register_custom_op(
    op_name="pypto_split_qkvzba_gqa",
    op_func=_pypto_split_qkvzba_gqa_op,
    mutates_args=[],
    fake_impl=_pypto_split_qkvzba_gqa_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_split_ba_flat_op(
    ba: torch.Tensor,
    nv_local: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = int(ba.shape[0])
    if (
        _EXT is not None
        and ba.dtype == torch.bfloat16
        and nv_local > 0
        and int(ba.shape[-1]) == 2 * nv_local
    ):
        ba_c = ba if ba.is_contiguous() else ba.contiguous()
        b_out = torch.empty((t, nv_local), dtype=torch.bfloat16, device=ba.device)
        a_out = torch.empty((t, nv_local), dtype=torch.bfloat16, device=ba.device)
        _EXT.run_split_ba_m1(ba_c, b_out, a_out)
        _STATS["qkvzba_m1"] += 1
        return b_out, a_out
    b_v, a_v = ba.chunk(2, dim=-1)
    return b_v.contiguous(), a_v.contiguous()


def _pypto_split_ba_flat_fake(
    ba: torch.Tensor,
    nv_local: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = ba.shape[0]
    return ba.new_empty((t, nv_local)), ba.new_empty((t, nv_local))


direct_register_custom_op(
    op_name="pypto_split_ba_flat",
    op_func=_pypto_split_ba_flat_op,
    mutates_args=[],
    fake_impl=_pypto_split_ba_flat_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_split_qkv_rmsnorm_mrope_op(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    gather_pattern: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    rope_dim: int,
    eps: float,
    has_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = int(qkv.shape[0])
    q_el = int(num_q_heads * head_size)
    kv_el = int(num_kv_heads * head_size)
    qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
    qw_c = q_weight if q_weight.is_contiguous() else q_weight.contiguous()
    kw_c = k_weight if k_weight.is_contiguous() else k_weight.contiguous()
    cs_c = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()

    pos = positions
    if pos.dtype != torch.int64:
        pos = pos.to(torch.int64)
    if pos.ndim == 2 and pos.stride(0) == 0:
        pos = pos[0]
    if pos.ndim == 1:
        if not pos.is_contiguous():
            pos = pos.contiguous()
    elif pos.ndim == 2:
        if pos.stride(1) != 1:
            pos = pos.contiguous()

    q_out = torch.empty((t, q_el), dtype=torch.bfloat16, device=qkv.device)
    k_out = torch.empty((t, kv_el), dtype=torch.bfloat16, device=qkv.device)
    v_out = torch.empty((t, kv_el), dtype=torch.bfloat16, device=qkv.device)
    gate_out = torch.empty((t, q_el), dtype=torch.bfloat16, device=qkv.device) if has_gate else torch.empty((0,), dtype=torch.bfloat16, device=qkv.device)

    _EXT.run_split_qkv_rmsnorm_mrope_m1(
        qkv_c,
        qw_c,
        kw_c,
        cs_c,
        pos,
        gather_pattern,
        q_out,
        k_out,
        v_out,
        gate_out if has_gate else None,
        int(num_q_heads),
        int(num_kv_heads),
        int(head_size),
        int(rope_dim),
        float(eps),
        True,   # q_gate_interleaved=True (vllm-ascend per-head [Q_h, Gate_h] layout)
        True,   # direct_cos_cache=True
        True,   # add_unit_qk_weight=True (1.0 + q_norm.weight / k_norm.weight)
    )
    _STATS["mrope_m1"] += 1
    return q_out, k_out, v_out, gate_out


def _pypto_split_qkv_rmsnorm_mrope_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    gather_pattern: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    rope_dim: int,
    eps: float,
    has_gate: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t = qkv.shape[0]
    q_el = num_q_heads * head_size
    kv_el = num_kv_heads * head_size
    gate_out = qkv.new_empty((t, q_el)) if has_gate else qkv.new_empty((0,))
    return (
        qkv.new_empty((t, q_el)),
        qkv.new_empty((t, kv_el)),
        qkv.new_empty((t, kv_el)),
        gate_out,
    )


direct_register_custom_op(
    op_name="pypto_split_qkv_rmsnorm_mrope",
    op_func=_pypto_split_qkv_rmsnorm_mrope_op,
    mutates_args=[],
    fake_impl=_pypto_split_qkv_rmsnorm_mrope_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_sigmoid_mul_gate_op(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    if (
        _EXT is not None
        and attn_output.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and attn_output.numel() == gate.numel()
    ):
        x_c = attn_output if attn_output.is_contiguous() else attn_output.contiguous()
        g_c = gate if gate.is_contiguous() else gate.contiguous()
        y_out = torch.empty_like(x_c)
        _EXT.run_sigmoid_mul_gate_m1(x_c, g_c, y_out)
        _STATS["fia_gate_m1"] += 1
        return y_out.view(attn_output.shape)
    return attn_output * torch.sigmoid(gate)


def _pypto_sigmoid_mul_gate_fake(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(attn_output)


direct_register_custom_op(
    op_name="pypto_sigmoid_mul_gate",
    op_func=_pypto_sigmoid_mul_gate_op,
    mutates_args=[],
    fake_impl=_pypto_sigmoid_mul_gate_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_swiglu_dynquant_op(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = int(gate_up.shape[0])
    cols = int(gate_up.shape[1])
    inter = cols // 2
    if (
        _EXT is not None
        and t >= _FUSE_SWIGLU_DYNQ_MIN_T
        and gate_up.dtype == torch.bfloat16
        and inter > 0
        and (inter & 63) == 0
        and inter <= 8704
    ):
        gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
        swi_i8 = torch.empty((t, inter), dtype=torch.int8, device=gate_up.device)
        swi_sc = torch.empty((t,), dtype=torch.float32, device=gate_up.device)
        _EXT.run_swiglu_dynquant_m1(gu_c, swi_i8, swi_sc, 0)
        _STATS["swiglu_dynquant_m1"] += 1
        return swi_i8, swi_sc
    sw = torch_npu.npu_swiglu(gate_up, dim=-1)
    swi_i8, swi_sc = torch_npu.npu_dynamic_quant(sw, dst_type=torch.int8)
    return swi_i8, swi_sc.reshape(t)


def _pypto_swiglu_dynquant_fake(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        gate_up.new_empty((gate_up.shape[0], gate_up.shape[1] // 2), dtype=torch.int8),
        gate_up.new_empty((gate_up.shape[0],), dtype=torch.float32),
    )


direct_register_custom_op(
    op_name="pypto_swiglu_dynquant",
    op_func=_pypto_swiglu_dynquant_op,
    mutates_args=[],
    fake_impl=_pypto_swiglu_dynquant_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_sigmoid_mul_gate_dynquant_op(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = int(attn_output.shape[0])
    d = int(attn_output.shape[1])
    if (
        _EXT is not None
        and t >= 1
        and d > 0
        and (d & 63) == 0
        and attn_output.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and int(gate.shape[0]) == t
        and int(gate.shape[1]) == d
    ):
        x_c = attn_output if attn_output.is_contiguous() else attn_output.contiguous()
        g_c = gate if gate.is_contiguous() else gate.contiguous()
        if hasattr(_EXT, "run_sigmoid_mul_gate_dynquant_m1"):
            y_i8 = torch.empty((t, d), dtype=torch.int8, device=attn_output.device)
            y_sc = torch.empty((t,), dtype=torch.float32, device=attn_output.device)
            _EXT.run_sigmoid_mul_gate_dynquant_m1(x_c, g_c, y_i8, y_sc, 0)
            _STATS["fia_gate_dynquant_m1"] += 1
            return y_i8, y_sc
        y_bf = torch.empty_like(x_c)
        _EXT.run_sigmoid_mul_gate_m1(x_c, g_c, y_bf)
        _STATS["fia_gate_m1"] += 1
        y_i8, y_sc = torch_npu.npu_dynamic_quant(y_bf, dst_type=torch.int8)
        return y_i8, y_sc.reshape(t)
    gated = attn_output * torch.sigmoid(gate)
    y_i8, y_sc = torch_npu.npu_dynamic_quant(gated, dst_type=torch.int8)
    return y_i8, y_sc.reshape(t)


def _pypto_sigmoid_mul_gate_dynquant_fake(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        attn_output.new_empty(attn_output.shape, dtype=torch.int8),
        attn_output.new_empty((attn_output.shape[0],), dtype=torch.float32),
    )


direct_register_custom_op(
    op_name="pypto_sigmoid_mul_gate_dynquant",
    op_func=_pypto_sigmoid_mul_gate_dynquant_op,
    mutates_args=[],
    fake_impl=_pypto_sigmoid_mul_gate_dynquant_fake,
    dispatch_key="PrivateUse1",
)


def _pypto_gemma_add_rmsnorm_dynquant_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fuse_p2p: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = int(weight.numel())
    t = int(x.numel() // h) if h > 0 else 0
    if (
        _EXT is not None
        and t >= 1
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and h > 0
        and (h % 64) == 0
        and h <= 8192
    ):
        x_c = x if x.is_contiguous() else x.contiguous()
        r_c = residual if residual.is_contiguous() else residual.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        if fuse_p2p:
            if _P2P_MODE3_MIN_T <= t <= _P2P_MODE3_MAX_T and _EXT.is_p2p_ready():
                y_i8 = torch.empty(x_c.shape, dtype=torch.int8, device=x_c.device)
                y_sc = torch.empty((t,), dtype=torch.float32, device=x_c.device)
                res_out = torch.empty_like(r_c)
                _EXT.run_p2p_ar_norm_dynquant_m1(
                    x_c, r_c, w_c, y_i8, y_sc, res_out, float(eps), True, 0
                )
                _STATS["p2p_ar_norm_quant_aclgraph_m1"] += 1
                return y_i8, y_sc.view(*x_c.shape[:-1]), res_out
            if 1 <= t <= _p2p_mode0_max_tokens() and _EXT.is_p2p_ready():
                y_bf = torch.empty_like(x_c)
                res_out = torch.empty_like(r_c)
                _EXT.run_p2p_allreduce_rmsnorm_m1(
                    x_c, r_c, w_c, y_bf, res_out, float(eps), True
                )
                _STATS["p2p_allreduce_rmsnorm_m1"] += 1
                y_i8, y_sc = torch_npu.npu_dynamic_quant(y_bf, dst_type=torch.int8)
                return y_i8, y_sc.view(*x_c.shape[:-1]), res_out
            x_c = tensor_model_parallel_all_reduce(x_c)

        y_bf = torch.empty_like(x_c)
        res_out = torch.empty_like(r_c)
        _EXT.run_gamma_add_rmsnorm_m1(x_c, r_c, w_c, y_bf, res_out, float(eps), True)
        _STATS["local_rmsnorm_m1"] += 1
        y_i8, y_sc = torch_npu.npu_dynamic_quant(y_bf, dst_type=torch.int8)
        return y_i8, y_sc.view(*x_c.shape[:-1]), res_out

    if fuse_p2p:
        x = tensor_model_parallel_all_reduce(x)
    y_bf, _, res_out = torch_npu.npu_add_rms_norm(x, residual, 1.0 + weight, float(eps))
    y_i8, y_sc = torch_npu.npu_dynamic_quant(y_bf, dst_type=torch.int8)
    return y_i8, y_sc.view(*x.shape[:-1]), res_out


def _pypto_gemma_add_rmsnorm_dynquant_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    fuse_p2p: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        x.new_empty(x.shape, dtype=torch.int8),
        x.new_empty(x.shape[:-1], dtype=torch.float32),
        torch.empty_like(residual),
    )


direct_register_custom_op(
    op_name="pypto_gemma_add_rmsnorm_dynquant",
    op_func=_pypto_gemma_add_rmsnorm_dynquant_op,
    mutates_args=[],
    fake_impl=_pypto_gemma_add_rmsnorm_dynquant_fake,
    dispatch_key="PrivateUse1",
)


def _is_w8a8_dyn_linear(proj: Any, *, require_row_parallel: bool = False) -> bool:
    if proj is None:
        return False
    if getattr(proj, "bias", None) is not None:
        return False
    if getattr(proj, "custom_op", None) is not None:
        return False
    if getattr(proj, "out_dtype", None) is not None:
        return False
    if require_row_parallel:
        if not getattr(proj, "input_is_parallel", False):
            return False
    else:
        if getattr(proj, "gather_output", False):
            return False
    qm = getattr(proj, "quant_method", None)
    if qm is None:
        return False
    inner = getattr(qm, "quant_method", None)
    if inner is not None:
        qm = inner
    return (
        type(qm).__name__ == "AscendW8A8DynamicLinearMethod"
        and getattr(qm, "act_quant_type", None) == torch.int8
        and hasattr(proj, "weight")
        and hasattr(proj, "weight_scale")
        and hasattr(proj, "weight_scale_fp32")
        and proj.weight.dtype == torch.int8
    )


def _qmm_from_prequant(
    proj: Any,
    qx_2d: torch.Tensor,
    pts_1d: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.vllm.pypto_quant_matmul_dynamic(
        qx_2d,
        proj.weight,
        proj.weight_scale,
        proj.weight_scale_fp32,
        pts_1d,
        None,
    )


# ==============================================================================
# GDN Attention Core & Layer Routing (P0 + P1 + P2)
# ==============================================================================


def _layer_supports_megagdn(layer: Any) -> bool:
    cached = getattr(layer, "_pypto_megagdn_eligible", None)
    if cached is not None:
        return cached
    local_v_heads = layer.num_v_heads // layer.tp_size
    local_k_heads = layer.num_k_heads // layer.tp_size
    norm = layer.norm
    ok = (
        layer.conv1d.bias is None
        and layer.head_k_dim == _HEAD_DIM
        and layer.head_v_dim == _HEAD_DIM
        and layer.conv_kernel_size == 4
        and getattr(norm, "eps", 1e-6) == 1e-6
        and getattr(norm, "norm_before_gate", True)
        and getattr(norm, "group_size", None) in (None, _HEAD_DIM)
        and getattr(norm, "activation", "silu") in ("silu", "swish")
        and getattr(layer, "activation", "silu") in ("silu", "swish")
        and 1 <= local_k_heads <= 16
        and (local_k_heads & (local_k_heads - 1)) == 0
        and local_v_heads % local_k_heads == 0
        and 1 <= (local_v_heads // local_k_heads) <= 4
    )
    layer._pypto_megagdn_eligible = ok
    return ok


def _get_shared_conv_out_buf(device: torch.device, conv_dim: int) -> torch.Tensor:
    key = ("conv_out", device, conv_dim)
    buf = _SHARED_SCRATCH.get(key)
    need_rows = max(_MAX_DECODE_BATCH * 8, _MAX_MTP_BATCH_DIRECT * _MAX_MTP_SEQ)
    if buf is None or buf.shape[0] < need_rows:
        buf = torch.empty((need_rows, conv_dim), dtype=torch.bfloat16, device=device)
        _SHARED_SCRATCH[key] = buf
    return buf


def _can_mech1_direct_state_io(conv_view: torch.Tensor, ssm_state: torch.Tensor) -> bool:
    """True when Mechanism 1 can address conv_view & ssm_state directly in-place via 64-bit slot strides."""
    if _BACKEND != "pypto_mech1":
        return False
    if conv_view.ndim != 3 or ssm_state.ndim != 4:
        return False
    conv_inner_ok = (
        conv_view.stride(2) == 1
        and conv_view.stride(1) == conv_view.shape[2]
        and conv_view.stride(0) >= conv_view.shape[1] * conv_view.shape[2]
        and (conv_view.stride(0) * conv_view.element_size()) % 32 == 0
    )
    ssm_inner_ok = (
        ssm_state.stride(3) == 1
        and ssm_state.stride(2) == ssm_state.shape[3]
        and ssm_state.stride(1) == ssm_state.shape[2] * ssm_state.shape[3]
        and ssm_state.stride(0) >= ssm_state.shape[1] * ssm_state.shape[2] * ssm_state.shape[3]
        and (ssm_state.stride(0) * ssm_state.element_size()) % 32 == 0
    )
    return conv_inner_ok and ssm_inner_ok


def _get_shared_state_scratch(
    device: torch.device,
    conv_inner: tuple[int, ...],
    conv_dtype: torch.dtype,
    ssm_inner: tuple[int, ...],
    ssm_dtype: torch.dtype,
    need_conv_rows: int,
    need_ssm_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = ("state", device, conv_inner, conv_dtype, ssm_inner, ssm_dtype)
    entry = _SHARED_SCRATCH.get(key)
    default_ssm_cap = (_MAX_MTP_BATCH * 4) if conv_inner[0] > 3 else _MAX_DECODE_BATCH
    cap_conv = max(need_conv_rows, _MAX_DECODE_BATCH)
    cap_ssm = max(need_ssm_rows, default_ssm_cap)
    if entry is None or entry[0].shape[0] < need_conv_rows or entry[1].shape[0] < need_ssm_rows:
        conv_buf = torch.empty((cap_conv, *conv_inner), dtype=conv_dtype, device=device)
        ssm_buf = torch.empty((cap_ssm, *ssm_inner), dtype=ssm_dtype, device=device)
        arange_buf = torch.arange(max(cap_conv, cap_ssm), dtype=torch.int32, device=device)
        entry = (conv_buf, ssm_buf, arange_buf)
        _SHARED_SCRATCH[key] = entry
    return entry


def _ensure_layer_cache(layer: Any, device: torch.device) -> dict[str, Any]:
    cache = getattr(layer, "_pypto_cache", None)
    if cache is not None:
        return cache
    base_conv = vllm_gdn._get_base_conv1d(layer)
    src_w = base_conv.weight.detach()
    conv_w = (
        src_w.view(src_w.size(0), src_w.size(2))
        .transpose(0, 1)
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )
    a_log_f32 = layer.A_log.detach().to(device=device, dtype=torch.float32).contiguous()
    dt_bias_f32 = layer.dt_bias.detach().to(device=device, dtype=torch.float32).contiguous()
    norm_w_bf16 = layer.norm.weight.detach().to(device=device, dtype=torch.bfloat16).contiguous()
    conv_dim = conv_w.shape[1]
    cache = {
        "conv_w": conv_w,
        "a_log": a_log_f32,
        "dt_bias": dt_bias_f32,
        "norm_w": norm_w_bf16,
        "conv_out_buf": _get_shared_conv_out_buf(device, conv_dim),
    }
    layer._pypto_cache = cache
    return cache


def _run_prefill(
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    attn_metadata: GDNAttentionMetadata,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_view: torch.Tensor,
) -> None:
    cache = _ensure_layer_cache(layer, mixed_qkv.device)
    prefill_state_indices = attn_metadata.prefill_state_indices
    prefill_has_initial_state = attn_metadata.prefill_has_initial_state
    prefill_query_start_loc = attn_metadata.prefill_query_start_loc
    prefill_metadata = attn_metadata.non_spec_prefill_metadata
    assert prefill_state_indices is not None
    assert prefill_has_initial_state is not None
    assert prefill_query_start_loc is not None

    state_indices = prefill_state_indices.to(torch.int64).contiguous()
    num_seqs = state_indices.numel()
    conv_scratch = torch.empty((num_seqs, *conv_state.shape[1:]), dtype=conv_state.dtype, device=conv_state.device)
    _gather_rows_into(conv_state, state_indices, conv_scratch)
    ssm_vk_scratch = torch.empty((num_seqs, *ssm_state.shape[1:]), dtype=ssm_state.dtype, device=ssm_state.device)
    _gather_rows_into(ssm_state, state_indices, ssm_vk_scratch)
    ssm_scratch = ssm_vk_scratch.transpose(-1, -2).contiguous()
    scratch_write_indices = torch.arange(num_seqs, dtype=torch.int32, device=state_indices.device)
    scratch_read_indices = torch.where(
        prefill_has_initial_state.to(torch.bool),
        scratch_write_indices,
        torch.full_like(scratch_write_indices, -1),
    ).contiguous()

    checkpoint_stride = conv_scratch.shape[1] - 2
    assert checkpoint_stride >= 1
    if checkpoint_stride > 1:
        ssm_work = torch.empty(
            (num_seqs * checkpoint_stride, *ssm_scratch.shape[1:]),
            dtype=ssm_scratch.dtype,
            device=ssm_scratch.device,
        )
        ssm_work[::checkpoint_stride].copy_(ssm_scratch)
        ssm_write_indices = (scratch_write_indices * checkpoint_stride).contiguous()
        ssm_read_indices = torch.where(
            scratch_read_indices < 0,
            scratch_read_indices,
            scratch_read_indices * checkpoint_stride,
        ).contiguous()
    else:
        ssm_work = ssm_scratch
        ssm_read_indices = scratch_read_indices
        ssm_write_indices = scratch_write_indices

    mask_lower, mask_full, minus_identity = _get_masks(mixed_qkv.device, mixed_qkv.dtype)
    cu_seqlens = prefill_query_start_loc.to(torch.int32).contiguous()
    chunk_meta = getattr(prefill_metadata, "chunk", None)
    cu_seqlens_host = getattr(chunk_meta, "cu_seqlens_host", None) if chunk_meta is not None else None
    if cu_seqlens_host is None:
        cu_seqlens_host = tuple(cu_seqlens.cpu().tolist())
    local_v_heads = layer.num_v_heads // layer.tp_size
    num_matrices = (
        sum((end - start + 127) // 128 for start, end in zip(cu_seqlens_host, cu_seqlens_host[1:]))
        * local_v_heads
    )

    qkv_c = mixed_qkv.contiguous()
    b_c = b.contiguous()
    a_c = a.contiguous()
    z_c = z.contiguous()

    if _BACKEND == "pypto_mech1":
        _EXT.run_prefill_m1(
            qkv_c,
            b_c,
            a_c,
            z_c,
            cache["conv_w"],
            conv_scratch,
            cache["a_log"],
            cache["dt_bias"],
            scratch_read_indices,
            scratch_write_indices,
            ssm_read_indices,
            ssm_write_indices,
            ssm_work,
            mask_lower,
            mask_full,
            minus_identity,
            cu_seqlens,
            cache["norm_w"],
            out_view,
            int(num_matrices),
        )
    else:
        norm_out = _ACLNN.mega_gdn_prefill_op(
            qkv_c,
            b_c,
            a_c,
            z_c,
            cache["conv_w"],
            conv_scratch,
            cache["a_log"],
            cache["dt_bias"],
            scratch_read_indices,
            scratch_write_indices,
            ssm_read_indices,
            ssm_write_indices,
            ssm_work,
            mask_lower,
            mask_full,
            minus_identity,
            cu_seqlens,
            cache["norm_w"],
            int(num_matrices),
        )
        out_view.copy_(norm_out)

    _scatter_rows_from(conv_state, state_indices, conv_scratch)
    final_ssm = ssm_work[::checkpoint_stride] if checkpoint_stride > 1 else ssm_work
    _scatter_rows_from(ssm_state, state_indices, final_ssm.transpose(-1, -2).contiguous())


def _run_decode_chunk(
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    raw_idx: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_view: torch.Tensor,
) -> None:
    cache = _ensure_layer_cache(layer, mixed_qkv.device)
    B = int(mixed_qkv.shape[0])
    conv_hist_view = conv_state if conv_state.shape[1] == 3 else conv_state[:, :3, :]

    qkv_c = mixed_qkv if mixed_qkv.is_contiguous() else mixed_qkv.contiguous()
    z_c = z if z.is_contiguous() else z.contiguous()
    b_c = b if b.is_contiguous() else b.contiguous()
    a_c = a if a.is_contiguous() else a.contiguous()

    if _can_mech1_direct_state_io(conv_hist_view, ssm_state):
        idx_i32 = raw_idx if (raw_idx.dtype == torch.int32 and raw_idx.stride(0) >= 1) else raw_idx.to(torch.int32).contiguous()
        conv_out_view = cache["conv_out_buf"][:B]
        _EXT.run_decode_m1(
            qkv_c,
            z_c,
            b_c,
            a_c,
            cache["conv_w"],
            conv_hist_view,
            cache["a_log"],
            cache["dt_bias"],
            ssm_state,
            idx_i32,
            idx_i32,
            cache["norm_w"],
            conv_out_view,
            out_view,
            False,
        )
        return

    idx_i32 = raw_idx.to(torch.int32).contiguous() if (raw_idx.dtype != torch.int32 or not raw_idx.is_contiguous()) else raw_idx
    use_scratch = (
        not conv_hist_view.is_contiguous()
        or not ssm_state.is_contiguous()
        or (_BACKEND == "aclnn_megagdn" and conv_hist_view.shape[0] > _ACLNN_MAX_CACHE_SLOTS)
    )
    if use_scratch:
        conv_pool, ssm_pool, arange_pool = _get_shared_state_scratch(
            conv_hist_view.device,
            tuple(conv_hist_view.shape[1:]),
            conv_hist_view.dtype,
            tuple(ssm_state.shape[1:]),
            ssm_state.dtype,
            B,
            B,
        )
        conv_work = conv_pool[:B]
        ssm_work = ssm_pool[:B]
        op_idx = arange_pool[:B]
        _gather_rows_into(conv_hist_view, idx_i32, conv_work)
        _gather_rows_into(ssm_state, idx_i32, ssm_work)
    else:
        conv_work, ssm_work = conv_hist_view, ssm_state
        op_idx = idx_i32.clamp(min=0)

    if _BACKEND == "pypto_mech1":
        conv_out_view = cache["conv_out_buf"][:B]
        _EXT.run_decode_m1(
            qkv_c,
            z_c,
            b_c,
            a_c,
            cache["conv_w"],
            conv_work,
            cache["a_log"],
            cache["dt_bias"],
            ssm_work,
            op_idx,
            op_idx,
            cache["norm_w"],
            conv_out_view,
            out_view,
            False,
        )
    else:
        _, _, _, norm_out = _ACLNN.mega_gdn_decode(
            qkv_c,
            z_c,
            b_c,
            a_c,
            cache["conv_w"],
            conv_work,
            cache["a_log"],
            cache["dt_bias"],
            ssm_work,
            op_idx,
            op_idx,
            cache["norm_w"],
            False,
        )
        out_view.copy_(norm_out)

    if use_scratch:
        _scatter_rows_from(conv_hist_view, idx_i32, conv_work)
        _scatter_rows_from(ssm_state, idx_i32, ssm_work)


def _run_decode(
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    state_indices: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_view: torch.Tensor,
) -> None:
    total_b = int(mixed_qkv.shape[0])
    if total_b <= _MAX_DECODE_BATCH:
        _run_decode_chunk(
            layer,
            mixed_qkv,
            b,
            a,
            z,
            state_indices[:total_b],
            conv_state,
            ssm_state,
            out_view,
        )
        return
    for start in range(0, total_b, _MAX_DECODE_BATCH):
        end = min(start + _MAX_DECODE_BATCH, total_b)
        _run_decode_chunk(
            layer,
            mixed_qkv[start:end],
            b[start:end],
            a[start:end],
            z[start:end],
            state_indices[start:end],
            conv_state,
            ssm_state,
            out_view[start:end],
        )


def _run_mtp_decode_chunk(
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    spec_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_view: torch.Tensor,
) -> None:
    cache = _ensure_layer_cache(layer, mixed_qkv.device)
    B, S = int(spec_indices.shape[0]), int(spec_indices.shape[1])

    qkv_3d = (mixed_qkv if mixed_qkv.is_contiguous() else mixed_qkv.contiguous()).view(B, S, -1)
    z_4d = (z if z.is_contiguous() else z.contiguous()).view(B, S, z.shape[1], z.shape[2])
    b_3d = (b if b.is_contiguous() else b.contiguous()).view(B, S, -1)
    a_3d = (a if a.is_contiguous() else a.contiguous()).view(B, S, -1)
    out_4d = out_view.view(B, S, z.shape[1], z.shape[2])

    if _can_mech1_direct_state_io(conv_state, ssm_state):
        spec_i32 = (
            spec_indices
            if (spec_indices.dtype == torch.int32 and spec_indices.stride(1) == 1 and spec_indices.stride(0) >= S)
            else spec_indices.to(torch.int32).contiguous()
        )
        acc_slice = num_accepted_tokens[:B]
        acc_i32 = (
            acc_slice
            if (acc_slice.dtype == torch.int32 and acc_slice.is_contiguous())
            else acc_slice.to(torch.int32).contiguous()
        )
        conv_out_3d = cache["conv_out_buf"][: B * S].view(B, S, -1)
        _EXT.run_mtp_decode_m1(
            qkv_3d,
            z_4d,
            b_3d,
            a_3d,
            cache["conv_w"],
            conv_state,
            cache["a_log"],
            cache["dt_bias"],
            ssm_state,
            spec_i32,
            spec_i32,
            acc_i32,
            cache["norm_w"],
            conv_out_3d,
            out_4d,
            False,
            True,
        )
        return

    base_slots = spec_indices[:, 0].to(torch.long)
    flat_slots = spec_indices.reshape(-1).to(torch.long)
    conv_pool, ssm_pool, arange_pool = _get_shared_state_scratch(
        conv_state.device,
        tuple(conv_state.shape[1:]),
        conv_state.dtype,
        tuple(ssm_state.shape[1:]),
        ssm_state.dtype,
        B,
        B * S,
    )
    conv_work = conv_pool[:B]
    ssm_work = ssm_pool[: B * S]
    op_idx = arange_pool[:B]

    _gather_rows_into(conv_state, base_slots, conv_work)
    _gather_rows_into(ssm_state, flat_slots, ssm_work)
    accepted = num_accepted_tokens[:B].clamp(1, S).to(torch.int32).contiguous()

    if _BACKEND == "pypto_mech1":
        conv_out_3d = cache["conv_out_buf"][: B * S].view(B, S, -1)
        _EXT.run_mtp_decode_m1(
            qkv_3d,
            z_4d,
            b_3d,
            a_3d,
            cache["conv_w"],
            conv_work,
            cache["a_log"],
            cache["dt_bias"],
            ssm_work,
            op_idx,
            op_idx,
            accepted,
            cache["norm_w"],
            conv_out_3d,
            out_4d,
            False,
            False,
        )
    else:
        _, _, _, norm_out = _ACLNN.mega_gdn_mtp_decode(
            qkv_3d,
            z_4d,
            b_3d,
            a_3d,
            cache["conv_w"],
            conv_work,
            cache["a_log"],
            cache["dt_bias"],
            ssm_work,
            op_idx,
            op_idx,
            accepted,
            cache["norm_w"],
            False,
        )
        out_4d.copy_(norm_out)

    _scatter_rows_from(conv_state, base_slots, conv_work)
    _scatter_rows_from(ssm_state, flat_slots, ssm_work)


def _run_mtp_decode(
    layer: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    spec_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    out_view: torch.Tensor,
) -> None:
    total_b, S = int(spec_indices.shape[0]), int(spec_indices.shape[1])
    max_batch = (
        _MAX_MTP_BATCH_DIRECT
        if _can_mech1_direct_state_io(conv_state, ssm_state)
        else _MAX_MTP_BATCH
    )
    if total_b <= max_batch:
        _run_mtp_decode_chunk(
            layer,
            mixed_qkv,
            b,
            a,
            z,
            spec_indices,
            num_accepted_tokens,
            conv_state,
            ssm_state,
            out_view,
        )
        return
    for start in range(0, total_b, max_batch):
        end = min(start + max_batch, total_b)
        t0, t1 = start * S, end * S
        _run_mtp_decode_chunk(
            layer,
            mixed_qkv[t0:t1],
            b[t0:t1],
            a[t0:t1],
            z[t0:t1],
            spec_indices[start:end],
            num_accepted_tokens[start:end],
            conv_state,
            ssm_state,
            out_view[t0:t1],
        )


def _patched_forward(
    self: Any,
    hidden_states: Any,
    output: torch.Tensor = None,
):
    is_prequant = (
        _PREPARED_LINEAR_INPUT_CLS is not None
        and isinstance(hidden_states, _PREPARED_LINEAR_INPUT_CLS)
    )
    if is_prequant:
        qx_2d = hidden_states.quantized.reshape(-1, hidden_states.quantized.shape[-1])
        pts_1d = hidden_states.scale.reshape(-1)
        num_tokens = qx_2d.size(0)
        out_dtype = hidden_states.output_dtype
        out_device = qx_2d.device
        use_shared_prequant = True
    else:
        num_tokens = hidden_states.size(0)
        out_dtype = hidden_states.dtype
        out_device = hidden_states.device
        qx_2d = None
        pts_1d = None
        use_shared_prequant = (
            getattr(self, "_pypto_share_inproj_quant", False)
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
        )
        if use_shared_prequant:
            # Quantize [T, H] ONCE and share (qx_2d, pts_1d) across in_proj_qkvz + in_proj_ba
            # (or in_proj_qkv + in_proj_ba + in_proj_z), eliminating 48-96 redundant quant launches/step!
            qx_2d, pts_raw = torch_npu.npu_dynamic_quant(hidden_states, dst_type=torch.int8)
            pts_1d = pts_raw.reshape(-1)

    if hasattr(self, "in_proj_qkv"):
        if use_shared_prequant and qx_2d is not None and pts_1d is not None:
            mixed_qkv = _qmm_from_prequant(self.in_proj_qkv, qx_2d, pts_1d)
            ba = _qmm_from_prequant(self.in_proj_ba, qx_2d, pts_1d)
            z = _qmm_from_prequant(self.in_proj_z, qx_2d, pts_1d)
        else:
            mixed_qkv, _ = self.in_proj_qkv(hidden_states)
            ba, _ = self.in_proj_ba(hidden_states)
            z, _ = self.in_proj_z(hidden_states)
        z = z.reshape(z.size(0), -1, self.head_v_dim)
        if _ENABLE_QKVZBA and not getattr(self, "disable_tp_for_ba_proj", False):
            b, a = torch.ops.vllm.pypto_split_ba_flat(ba, self.num_v_heads // self.tp_size)
        else:
            b, a = self._split_ba_for_tp(ba)
            b = b.contiguous()
            a = a.contiguous()
    else:
        if not self.gqa_interleaved_layout:
            if use_shared_prequant and qx_2d is not None and pts_1d is not None:
                mixed_qkvz = _qmm_from_prequant(self.in_proj_qkvz, qx_2d, pts_1d)
                ba = _qmm_from_prequant(self.in_proj_ba, qx_2d, pts_1d)
            else:
                mixed_qkvz, _ = self.in_proj_qkvz(hidden_states)
                ba, _ = self.in_proj_ba(hidden_states)
            num_tokens = mixed_qkvz.size(0)
            if _ENABLE_QKVZBA and not getattr(self, "disable_tp_for_ba_proj", False):
                nk_local = triton.cdiv(self.num_k_heads, self.tp_size)
                nv_local = triton.cdiv(self.num_v_heads, self.tp_size)
                mixed_qkv, z, b, a = torch.ops.vllm.pypto_split_qkvzba_gqa(
                    mixed_qkvz,
                    ba,
                    nk_local,
                    nv_local,
                    self.head_k_dim,
                    self.head_v_dim,
                    False,
                )
            else:
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                z = z.reshape(z.size(0), -1, self.head_v_dim)
                b, a = self._split_ba_for_tp(ba)
                b = b.contiguous()
                a = a.contiguous()
        else:
            if use_shared_prequant and qx_2d is not None and pts_1d is not None:
                projected_states_qkvz = _qmm_from_prequant(self.in_proj_qkvz, qx_2d, pts_1d)
                projected_states_ba = _qmm_from_prequant(self.in_proj_ba, qx_2d, pts_1d)
            else:
                projected_states_qkvz, _ = self.in_proj_qkvz(hidden_states)
                projected_states_ba, _ = self.in_proj_ba(hidden_states)
            num_tokens = projected_states_qkvz.size(0)
            nk_local = triton.cdiv(self.num_k_heads, self.tp_size)
            nv_local = triton.cdiv(self.num_v_heads, self.tp_size)
            if _ENABLE_QKVZBA:
                mixed_qkv, z, b, a = torch.ops.vllm.pypto_split_qkvzba_gqa(
                    projected_states_qkvz,
                    projected_states_ba,
                    nk_local,
                    nv_local,
                    self.head_k_dim,
                    self.head_v_dim,
                    True,
                )
            else:
                mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat(
                    projected_states_qkvz,
                    projected_states_ba,
                    nk_local,
                    nv_local,
                    self.head_k_dim,
                    self.head_v_dim,
                )

    # Save 48+ Zero kernels/step under Mechanism 1 (core_attn_out[:num_actual_tokens] is overwritten completely;
    # padded ACLGraph tail tokens are unused by downstream tokens).
    alloc_fn = torch.empty if _ENABLE_QKVZBA else torch.zeros
    core_attn_out = alloc_fn(
        (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
        dtype=out_dtype,
        device=out_device,
    )
    torch.ops.vllm.pypto_qwen_gdn_attention_core(
        mixed_qkv,
        b,
        a,
        z,
        core_attn_out,
        self.prefix,
    )
    core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
    out, _ = self.out_proj(core_attn_out)
    if output is not None:
        output[:num_tokens] = out
    return out


def _patched_forward_core(
    self: Any,
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
) -> None:
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    if attn_metadata is None:
        _STATS["profile_skip"] += 1
        return

    assert isinstance(attn_metadata, dict)
    layer_meta = attn_metadata[self.prefix]
    assert isinstance(layer_meta, GDNAttentionMetadata)

    num_actual_tokens = layer_meta.num_actual_tokens
    conv_state = self.kv_cache[0]
    ssm_state = self.kv_cache[1]
    spec_masks = layer_meta.spec_sequence_masks

    eligible = (
        _layer_supports_megagdn(self)
        and get_pcp_group().world_size == 1
        and mixed_qkv.dtype == torch.bfloat16
        and conv_state.dtype == torch.bfloat16
        and ssm_state.dtype in (torch.float32, torch.bfloat16, torch.float16)
    )

    if num_actual_tokens <= 0:
        return

    # ---- Route 1: Pure Prefill -> MegaGdnPrefillOp ----
    if (
        eligible
        and spec_masks is None
        and layer_meta.num_prefills > 0
        and layer_meta.num_decodes == 0
    ):
        wait_for_kv_layer_from_connector(self.prefix)
        record_attention_compute_start()
        _run_prefill(
            self,
            mixed_qkv[:num_actual_tokens],
            b[:num_actual_tokens],
            a[:num_actual_tokens],
            z[:num_actual_tokens],
            layer_meta,
            conv_state,
            ssm_state,
            core_attn_out[:num_actual_tokens],
        )
        _STATS["prefill_megagdn"] += 1
        maybe_save_kv_layer_to_connector("", [])
        return

    # ---- Route 2: Pure Non-Spec Decode -> MegaGdnDecode ----
    if (
        eligible
        and spec_masks is None
        and layer_meta.num_spec_decodes == 0
        and layer_meta.num_prefills == 0
        and layer_meta.num_decodes > 0
        and layer_meta.num_decode_tokens == num_actual_tokens
        and conv_state.shape[1] >= 3
        and layer_meta.non_spec_state_indices_tensor is not None
        and layer_meta.non_spec_state_indices_tensor.numel() >= num_actual_tokens
    ):
        wait_for_kv_layer_from_connector(self.prefix)
        record_attention_compute_start()
        _run_decode(
            self,
            mixed_qkv[:num_actual_tokens],
            b[:num_actual_tokens],
            a[:num_actual_tokens],
            z[:num_actual_tokens],
            layer_meta.non_spec_state_indices_tensor[:num_actual_tokens],
            conv_state,
            ssm_state,
            core_attn_out[:num_actual_tokens],
        )
        _STATS["decode_megagdn"] += 1
        maybe_save_kv_layer_to_connector("", [])
        return

    # ---- Route 3: Pure Speculative MTP Decode -> MegaGdnMtpDecode ----
    spec_indices = layer_meta.spec_state_indices_tensor
    spec_meta = getattr(layer_meta, "spec_decode_metadata", None)
    if (
        eligible
        and spec_masks is not None
        and layer_meta.num_prefills == 0
        and layer_meta.num_decodes == 0
        and layer_meta.num_spec_decodes >= 1
        and spec_indices is not None
        and spec_indices.ndim == 2
        and spec_meta is not None
        and spec_indices.shape[0] >= 1
        and 2 <= spec_indices.shape[1] <= _MAX_MTP_SEQ
        and num_actual_tokens == int(spec_indices.shape[0] * spec_indices.shape[1])
        and conv_state.shape[1] == int(spec_indices.shape[1]) + 2
        and spec_meta.spec_causal_conv1d.num_accepted_tokens.numel() >= spec_indices.shape[0]
    ):
        wait_for_kv_layer_from_connector(self.prefix)
        record_attention_compute_start()
        _run_mtp_decode(
            self,
            mixed_qkv[:num_actual_tokens],
            b[:num_actual_tokens],
            a[:num_actual_tokens],
            z[:num_actual_tokens],
            spec_indices,
            spec_meta.spec_causal_conv1d.num_accepted_tokens,
            conv_state,
            ssm_state,
            core_attn_out[:num_actual_tokens],
        )
        _STATS["mtp_megagdn"] += 1
        maybe_save_kv_layer_to_connector("", [])
        return

    # ---- Route 4a (P0): Non-Spec Mixed Batch (Decode + Chunked-Prefill) ----
    if (
        eligible
        and spec_masks is None
        and layer_meta.num_prefills > 0
        and layer_meta.num_decodes > 0
    ):
        d_toks = int(layer_meta.num_decode_tokens)
        p_toks = int(num_actual_tokens) - d_toks
        if (
            d_toks > 0
            and p_toks > 0
            and d_toks == int(layer_meta.num_decodes)
            and conv_state.shape[1] >= 3
            and layer_meta.non_spec_state_indices_tensor is not None
            and layer_meta.non_spec_state_indices_tensor.numel() >= d_toks
            and layer_meta.prefill_query_start_loc is not None
            and layer_meta.prefill_state_indices is not None
            and layer_meta.prefill_has_initial_state is not None
        ):
            wait_for_kv_layer_from_connector(self.prefix)
            record_attention_compute_start()
            _run_decode(
                self,
                mixed_qkv[:d_toks],
                b[:d_toks],
                a[:d_toks],
                z[:d_toks],
                layer_meta.non_spec_state_indices_tensor[:d_toks],
                conv_state,
                ssm_state,
                core_attn_out[:d_toks],
            )
            _run_prefill(
                self,
                mixed_qkv[d_toks:num_actual_tokens],
                b[d_toks:num_actual_tokens],
                a[d_toks:num_actual_tokens],
                z[d_toks:num_actual_tokens],
                layer_meta,
                conv_state,
                ssm_state,
                core_attn_out[d_toks:num_actual_tokens],
            )
            _STATS["mixed_megagdn"] += 1
            maybe_save_kv_layer_to_connector("", [])
            return

    # ---- Route 4b (P0): Speculative Mixed Batch (MTP + Non-Spec Decode / Chunked-Prefill) ----
    if (
        eligible
        and spec_masks is not None
        and (layer_meta.num_prefills > 0 or layer_meta.num_decodes > 0)
    ):
        spec_tok_idx = getattr(layer_meta, "spec_token_indx", None)
        ns_tok_idx = getattr(layer_meta, "non_spec_token_indx", None)
        has_spec = layer_meta.num_spec_decodes > 0
        spec_ok = (not has_spec) or (
            spec_indices is not None
            and spec_indices.ndim == 2
            and spec_meta is not None
            and spec_tok_idx is not None
            and spec_indices.shape[0] >= 1
            and 2 <= spec_indices.shape[1] <= _MAX_MTP_SEQ
            and conv_state.shape[1] == int(spec_indices.shape[1]) + 2
            and int(spec_tok_idx.numel()) == int(spec_indices.shape[0] * spec_indices.shape[1])
            and spec_meta.spec_causal_conv1d.num_accepted_tokens.numel() >= spec_indices.shape[0]
        )
        n_ns = int(ns_tok_idx.numel()) if ns_tok_idx is not None else 0
        d_toks = int(layer_meta.num_decode_tokens) if layer_meta.num_decodes > 0 else 0
        p_toks = n_ns - d_toks
        dec_ok = (layer_meta.num_decodes == 0) or (
            d_toks > 0
            and d_toks == int(layer_meta.num_decodes)
            and conv_state.shape[1] >= 3
            and layer_meta.non_spec_state_indices_tensor is not None
            and layer_meta.non_spec_state_indices_tensor.numel() >= d_toks
        )
        pre_ok = (layer_meta.num_prefills == 0) or (
            p_toks > 0
            and layer_meta.prefill_query_start_loc is not None
            and layer_meta.prefill_state_indices is not None
            and layer_meta.prefill_has_initial_state is not None
        )
        ns_ok = (
            ns_tok_idx is not None
            and n_ns > 0
            and dec_ok
            and pre_ok
            and (p_toks == 0 if layer_meta.num_prefills == 0 else p_toks > 0)
        )
        if spec_ok and ns_ok:
            wait_for_kv_layer_from_connector(self.prefix)
            record_attention_compute_start()
            sp_slice = getattr(layer_meta, "_pypto_sp_slice", None)
            ns_slice = getattr(layer_meta, "_pypto_ns_slice", None)
            if has_spec:
                n_sp = int(spec_tok_idx.numel())
                if (
                    sp_slice is not None
                    and sp_slice[1] - sp_slice[0] == n_sp
                    and 0 <= sp_slice[0]
                    and sp_slice[1] <= num_actual_tokens
                ):
                    sp_s, sp_e = sp_slice
                    _run_mtp_decode(
                        self,
                        mixed_qkv[sp_s:sp_e],
                        b[sp_s:sp_e],
                        a[sp_s:sp_e],
                        z[sp_s:sp_e],
                        spec_indices,
                        spec_meta.spec_causal_conv1d.num_accepted_tokens,
                        conv_state,
                        ssm_state,
                        core_attn_out[sp_s:sp_e],
                    )
                else:
                    sp_idx = spec_tok_idx if spec_tok_idx.dtype == torch.int64 else spec_tok_idx.to(torch.int64)
                    qkv_sp = mixed_qkv.index_select(0, sp_idx)
                    b_sp = b.index_select(0, sp_idx)
                    a_sp = a.index_select(0, sp_idx)
                    z_sp = z.index_select(0, sp_idx)
                    out_sp = torch.empty_like(z_sp)
                    _run_mtp_decode(
                        self,
                        qkv_sp,
                        b_sp,
                        a_sp,
                        z_sp,
                        spec_indices,
                        spec_meta.spec_causal_conv1d.num_accepted_tokens,
                        conv_state,
                        ssm_state,
                        out_sp,
                    )
                    core_attn_out.index_copy_(0, sp_idx, out_sp)

            if (
                ns_slice is not None
                and ns_slice[1] - ns_slice[0] == n_ns
                and 0 <= ns_slice[0]
                and ns_slice[1] <= num_actual_tokens
            ):
                ns_s, ns_e = ns_slice
                qkv_ns = mixed_qkv[ns_s:ns_e]
                b_ns = b[ns_s:ns_e]
                a_ns = a[ns_s:ns_e]
                z_ns = z[ns_s:ns_e]
                out_ns = core_attn_out[ns_s:ns_e]
                if d_toks > 0:
                    _run_decode(
                        self,
                        qkv_ns[:d_toks],
                        b_ns[:d_toks],
                        a_ns[:d_toks],
                        z_ns[:d_toks],
                        layer_meta.non_spec_state_indices_tensor[:d_toks],
                        conv_state,
                        ssm_state,
                        out_ns[:d_toks],
                    )
                if p_toks > 0:
                    _run_prefill(
                        self,
                        qkv_ns[d_toks:],
                        b_ns[d_toks:],
                        a_ns[d_toks:],
                        z_ns[d_toks:],
                        layer_meta,
                        conv_state,
                        ssm_state,
                        out_ns[d_toks:],
                    )
                _STATS["mixed_megagdn_zerocopy"] += 1
                if _STATS["mixed_megagdn_zerocopy"] == 1:
                    print(
                        f"[PyPTO Route4b] first mixed_megagdn_zerocopy hit active "
                        f"(sp_slice={sp_slice}, ns_slice={ns_slice}, T_act={num_actual_tokens})",
                        flush=True,
                    )
            else:
                ns_idx = ns_tok_idx if ns_tok_idx.dtype == torch.int64 else ns_tok_idx.to(torch.int64)
                qkv_ns = mixed_qkv.index_select(0, ns_idx)
                b_ns = b.index_select(0, ns_idx)
                a_ns = a.index_select(0, ns_idx)
                z_ns = z.index_select(0, ns_idx)
                out_ns = torch.empty_like(z_ns)
                if d_toks > 0:
                    _run_decode(
                        self,
                        qkv_ns[:d_toks],
                        b_ns[:d_toks],
                        a_ns[:d_toks],
                        z_ns[:d_toks],
                        layer_meta.non_spec_state_indices_tensor[:d_toks],
                        conv_state,
                        ssm_state,
                        out_ns[:d_toks],
                    )
                if p_toks > 0:
                    _run_prefill(
                        self,
                        qkv_ns[d_toks:],
                        b_ns[d_toks:],
                        a_ns[d_toks:],
                        z_ns[d_toks:],
                        layer_meta,
                        conv_state,
                        ssm_state,
                        out_ns[d_toks:],
                    )
                core_attn_out.index_copy_(0, ns_idx, out_ns)
            _STATS["mixed_megagdn"] += 1
            maybe_save_kv_layer_to_connector("", [])
            return

    # ---- Route 5: Stock vllm-ascend 0.30.0 Fallback + post-core RMSNormGated ----
    if _ENABLE_QKVZBA:
        core_attn_out.zero_()
    _ORIG_FORWARD_CORE(self, mixed_qkv, b, a, core_attn_out)
    _STATS["fallback_native"] += 1
    out_slice = core_attn_out[:num_actual_tokens]
    z_slice = z[:num_actual_tokens]
    normed = self.norm(
        out_slice.reshape(-1, self.head_v_dim),
        z_slice.reshape(-1, self.head_v_dim),
    ).reshape(out_slice.shape)
    out_slice.copy_(normed)


def _pypto_gdn_core_op(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    forward_context = get_forward_context()
    layer = forward_context.no_compile_layers[layer_name]
    _patched_forward_core(layer, mixed_qkv, b, a, z, core_attn_out)


def _pypto_gdn_core_fake(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    z: torch.Tensor,
    core_attn_out: torch.Tensor,
    layer_name: str,
) -> None:
    return


direct_register_custom_op(
    op_name="pypto_qwen_gdn_attention_core",
    op_func=_pypto_gdn_core_op,
    mutates_args=["core_attn_out"],
    fake_impl=_pypto_gdn_core_fake,
)


# ==============================================================================
# Patched Non-GDN Module Methods for vllm-ascend 0.30.0
# ==============================================================================


def _patched_w8a8_dynamic_apply(
    self: Any,
    layer: torch.nn.Module,
    x: Any,
    bias: torch.Tensor | None = None,
    tp_rank: int | None = 0,
) -> torch.Tensor:
    from vllm_ascend.quantization.methods.base import PreparedLinearInput

    if self.act_quant_type != torch.int8:
        return _ORIG_W8A8_DYN_APPLY(self, layer, x, bias=bias, tp_rank=tp_rank)

    if isinstance(x, PreparedLinearInput):
        quantized_x = x.quantized
        pertoken_scale = x.scale
        output_dtype = x.output_dtype
    else:
        quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)
        output_dtype = x.dtype

    if output_dtype != torch.bfloat16:
        return _ORIG_W8A8_DYN_APPLY(self, layer, x, bias=bias, tp_rank=tp_rank)

    need_unsqz = False
    if pertoken_scale.dim() == 2:
        need_unsqz = True
        quantized_x = quantized_x.squeeze(dim=1)
        pertoken_scale = pertoken_scale.squeeze(dim=1)

    orig_shape = quantized_x.shape
    qx_2d = quantized_x.reshape(-1, orig_shape[-1]) if quantized_x.ndim > 2 else quantized_x
    pts_1d = pertoken_scale.reshape(-1) if pertoken_scale.ndim > 1 else pertoken_scale
    ws_fp32 = getattr(layer, "weight_scale_fp32", None)
    if ws_fp32 is None:
        return _ORIG_W8A8_DYN_APPLY(self, layer, x, bias=bias, tp_rank=tp_rank)

    out = torch.ops.vllm.pypto_quant_matmul_dynamic(
        qx_2d,
        layer.weight,
        layer.weight_scale,
        ws_fp32,
        pts_1d,
        bias,
    )
    if quantized_x.ndim > 2:
        out = out.view(*orig_shape[:-1], layer.weight.shape[1])
    if need_unsqz:
        out = out.unsqueeze(dim=1)
    return out


def _patched_w8a8_static_apply(
    self: Any,
    layer: torch.nn.Module,
    x: Any,
    bias: torch.Tensor | None = None,
    tp_rank: int | None = 0,
) -> torch.Tensor:
    from vllm_ascend.quantization.methods.base import PreparedLinearInput
    from vllm_ascend.utils import COMPRESSED_TENSORS_METHOD

    if getattr(layer, "params_dtype", None) != torch.bfloat16 or layer.deq_scale.dtype != torch.float32:
        return _ORIG_W8A8_STATIC_APPLY(self, layer, x, bias=bias, tp_rank=tp_rank)

    if isinstance(x, PreparedLinearInput):
        qx = x.quantized
    elif x.dtype != torch.int8:
        qx = torch.ops.vllm.quantize(
            x,
            layer.aclnn_input_scale,
            layer.aclnn_input_scale_reciprocal,
            layer.aclnn_input_offset,
        )
    else:
        qx = x

    quant_bias = layer.quant_bias if tp_rank == 0 else None
    if self.quant_method == COMPRESSED_TENSORS_METHOD:
        quant_bias = bias

    orig_shape = qx.shape
    qx_2d = qx.reshape(-1, orig_shape[-1]) if qx.ndim > 2 else qx
    out = torch.ops.vllm.pypto_quant_matmul_static(
        qx_2d,
        layer.weight,
        layer.deq_scale,
        quant_bias,
    )
    if qx.ndim > 2:
        out = out.view(*orig_shape[:-1], layer.weight.shape[1])
    return out


def _patched_unquant_apply(
    self: Any,
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.vllm.pypto_bf16_matmul(x, layer.weight, bias)


def _patched_gemma_rmsnorm_forward_oot(
    self: Any,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> Any:
    fuse_p2p = bool(getattr(self, "_pypto_fuse_p2p", False))
    if residual is not None:
        if getattr(self, "_pypto_fuse_p2p_dynq", False) and _PREPARED_LINEAR_INPUT_CLS is not None:
            y_i8, y_sc, res_out = torch.ops.vllm.pypto_gemma_add_rmsnorm_dynquant(
                x,
                residual,
                self.weight,
                float(self.variance_epsilon),
                fuse_p2p,
            )
            return _PREPARED_LINEAR_INPUT_CLS(y_i8, y_sc, x.dtype), res_out
        return torch.ops.vllm.pypto_gemma_add_rmsnorm(
            x,
            residual,
            self.weight,
            float(self.variance_epsilon),
            fuse_p2p,
        )
    if fuse_p2p:
        x = tensor_model_parallel_all_reduce(x)
    return torch.ops.vllm.pypto_gemma_rmsnorm_only(
        x,
        self.weight,
        float(self.variance_epsilon),
    )


def _patched_rms_norm_forward_oot(
    self: Any,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if not getattr(self, "_pypto_fuse_p2p", False):
        return _ORIG_RMSNORM_FORWARD(self, x, residual)
    if residual is not None:
        return torch.ops.vllm.pypto_rms_add_rmsnorm(
            x,
            residual,
            self.weight,
            float(self.variance_epsilon),
            True,
        )
    x = tensor_model_parallel_all_reduce(x)
    return _ORIG_RMSNORM_FORWARD(self, x, None)


def _patched_qwen3_next_attention_forward(
    self: Any,
    positions: torch.Tensor,
    hidden_states: Any,
    output: torch.Tensor = None,
) -> torch.Tensor:
    is_prequant = (
        _PREPARED_LINEAR_INPUT_CLS is not None
        and isinstance(hidden_states, _PREPARED_LINEAR_INPUT_CLS)
    )
    act_dtype = hidden_states.output_dtype if is_prequant else hidden_states.dtype
    use_mrope = "qwen3_5" in self.config.model_type and hasattr(self.rotary_emb, "mrope_section")
    can_m1_mrope = (
        use_mrope
        and act_dtype == torch.bfloat16
        and self.head_dim == 256
        and int(self.rotary_emb.rotary_dim) == 64
        and 1 <= int(self.num_heads) <= 32
        and 1 <= int(self.num_kv_heads) <= 16
        and getattr(self.q_norm, "bias", None) is None
        and getattr(self.k_norm, "bias", None) is None
    )
    cs_cache = getattr(self, "_pypto_cos_sin_cache", None)
    pat = getattr(self, "_pypto_mrope_pattern", None)
    if not can_m1_mrope or _EXT is None or cs_cache is None or pat is None:
        return _ORIG_QWEN3_NEXT_ATTN_FORWARD(self, positions, hidden_states, output=output)

    if is_prequant and getattr(self, "_pypto_qkv_w8a8_dyn", False):
        qx_2d = hidden_states.quantized.reshape(-1, hidden_states.quantized.shape[-1])
        pts_1d = hidden_states.scale.reshape(-1)
        qkv = _qmm_from_prequant(self.qkv_proj, qx_2d, pts_1d)
    else:
        qkv, _ = self.qkv_proj(hidden_states)

    q, k, v, gate = torch.ops.vllm.pypto_split_qkv_rmsnorm_mrope(
        qkv,
        self.q_norm.weight,
        self.k_norm.weight,
        cs_cache,
        positions,
        pat,
        int(self.num_heads),
        int(self.num_kv_heads),
        int(self.head_dim),
        int(self.rotary_emb.rotary_dim),
        float(self.config.rms_norm_eps),
        bool(self.attn_output_gate),
    )

    attn_output = self.attn(q, k, v)
    if self.attn_output_gate:
        if (
            getattr(self, "_pypto_fuse_sigmoid_dynq", False)
            and attn_output.dtype == torch.bfloat16
            and attn_output.ndim == 2
            and gate.ndim == 2
        ):
            ao_i8, ao_sc = torch.ops.vllm.pypto_sigmoid_mul_gate_dynquant(attn_output, gate)
            op = self.o_proj
            out = _qmm_from_prequant(op, ao_i8, ao_sc)
            if op.reduce_results and op.tp_size > 1:
                out = tensor_model_parallel_all_reduce(out)
            if output is not None:
                output[:] = out
            return out
        attn_output = torch.ops.vllm.pypto_sigmoid_mul_gate(attn_output, gate)

    out, _ = self.o_proj(attn_output)
    if output is not None:
        output[:] = out
    return out


def _make_patched_mlp_forward(orig_fwd: Any) -> Any:
    def _patched_dense_mlp_forward(self: Any, x: Any) -> torch.Tensor:
        if not getattr(self, "_pypto_fuse_swiglu_dynq", False):
            return orig_fwd(self, x)
        is_prequant = (
            _PREPARED_LINEAR_INPUT_CLS is not None
            and isinstance(x, _PREPARED_LINEAR_INPUT_CLS)
        )
        act_dtype = x.output_dtype if is_prequant else x.dtype
        if act_dtype != torch.bfloat16:
            return orig_fwd(self, x)

        if is_prequant and getattr(self, "_pypto_gu_w8a8_dyn", False):
            orig_in_shape = x.quantized.shape
            qx_2d = x.quantized.reshape(-1, orig_in_shape[-1]) if x.quantized.ndim > 2 else x.quantized
            pts_1d = x.scale.reshape(-1) if x.scale.ndim > 1 else x.scale
            gate_up = _qmm_from_prequant(self.gate_up_proj, qx_2d, pts_1d)
            if x.quantized.ndim > 2:
                gate_up = gate_up.view(*orig_in_shape[:-1], self.gate_up_proj.weight.shape[1])
        else:
            gate_up, _ = self.gate_up_proj(x)

        orig_shape = gate_up.shape
        gu_2d = gate_up.reshape(-1, orig_shape[-1]) if gate_up.ndim > 2 else gate_up
        swi_i8, swi_sc = torch.ops.vllm.pypto_swiglu_dynquant(gu_2d)
        dn = self.down_proj
        out = _qmm_from_prequant(dn, swi_i8, swi_sc)
        if gate_up.ndim > 2:
            out = out.view(*orig_shape[:-1], dn.weight.shape[1])
        if dn.reduce_results and dn.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out

    return _patched_dense_mlp_forward


def _patched_qwen3_5_causal_forward(
    self: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: Any = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs: object,
):
    engine = getattr(self.model, "_pypto_prefill_mega_engine", None)
    if engine is not None and engine.can_run(input_ids, positions, intermediate_tensors, inputs_embeds):
        return engine.forward(input_ids, positions, inputs_embeds)
    return _ORIG_QWEN3_5_CAUSAL_FORWARD(
        self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
    )


def _patched_qwen3_5_cond_forward(
    self: Any,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    intermediate_tensors: Any = None,
    inputs_embeds: torch.Tensor | None = None,
    **kwargs: object,
):
    if (
        intermediate_tensors is None
        and kwargs.get("pixel_values") is None
        and kwargs.get("pixel_values_videos") is None
    ):
        inner = getattr(getattr(self, "language_model", None), "model", None)
        engine = getattr(inner, "_pypto_prefill_mega_engine", None) if inner is not None else None
        if engine is not None and engine.can_run(input_ids, positions, intermediate_tensors, inputs_embeds):
            return engine.forward(input_ids, positions, inputs_embeds)
    return _ORIG_QWEN3_5_COND_FORWARD(
        self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
    )


def _patched_gdn_meta_build(
    self: Any,
    common_prefix_len: int,
    common_attn_metadata: Any,
    num_accepted_tokens: torch.Tensor | None = None,
    num_decode_draft_tokens_cpu: torch.Tensor | None = None,
    fast_build: bool = False,
    num_actual_reqs: int | None = None,
) -> Any:
    res = _ORIG_GDN_META_BUILD(
        self,
        common_prefix_len,
        common_attn_metadata,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
        fast_build=fast_build,
        num_actual_reqs=num_actual_reqs,
    )
    # Zero-GPU-sync CPU contiguous-slice detection for Route 4b (mixed spec + prefill/decode).
    # Eliminates up to 8.45 GB HBM index_select/index_copy_ per mixed 8K step across 48 GDN layers.
    if (
        res is not None
        and res.spec_sequence_masks is not None
        and (res.num_prefills > 0 or res.num_decodes > 0)
        and res.num_spec_decodes > 0
        and num_decode_draft_tokens_cpu is not None
    ):
        try:
            qsl_cpu = common_attn_metadata.query_start_loc_cpu
            n_r = (
                int(num_actual_reqs)
                if num_actual_reqs is not None
                else int(common_attn_metadata.num_reqs)
            )
            if qsl_cpu is not None and 1 <= n_r <= int(qsl_cpu.numel()) - 1:
                sp_mask_buf = getattr(self, "spec_sequence_masks_cpu", None)
                if sp_mask_buf is not None and int(sp_mask_buf.numel()) >= n_r:
                    sp_mask = sp_mask_buf[:n_r]
                else:
                    sp_mask = num_decode_draft_tokens_cpu[:n_r] >= 0
                q_lens = qsl_cpu[1 : n_r + 1] - qsl_cpu[:n_r]
                n_sp_exp = int(res.num_spec_decode_tokens)
                n_ns_exp = int(res.num_prefill_tokens) + int(res.num_decode_tokens)
                n_act_exp = int(res.num_actual_tokens)
                if (
                    int(qsl_cpu[0].item()) == 0
                    and int(q_lens[sp_mask].sum().item()) == n_sp_exp
                    and int(q_lens[~sp_mask].sum().item()) == n_ns_exp
                    and (n_sp_exp + n_ns_exp) == n_act_exp
                    and int(qsl_cpu[n_r].item()) == n_act_exp
                ):
                    sp_pos = torch.nonzero(sp_mask & (q_lens > 0), as_tuple=False).reshape(-1)
                    if sp_pos.numel() > 0:
                        sp_s = int(qsl_cpu[int(sp_pos[0].item())].item())
                        sp_e = int(qsl_cpu[int(sp_pos[-1].item()) + 1].item())
                        if (sp_e - sp_s) == n_sp_exp:
                            res._pypto_sp_slice = (sp_s, sp_e)
                    ns_pos = torch.nonzero((~sp_mask) & (q_lens > 0), as_tuple=False).reshape(-1)
                    if ns_pos.numel() > 0:
                        ns_s = int(qsl_cpu[int(ns_pos[0].item())].item())
                        ns_e = int(qsl_cpu[int(ns_pos[-1].item()) + 1].item())
                        if (ns_e - ns_s) == n_ns_exp:
                            res._pypto_ns_slice = (ns_s, ns_e)
        except Exception:
            pass
    return res


def _patched_postprocess_mamba_align_gpu(
    *,
    bufs: Any,
    num_reqs: int,
    num_accepted_tokens_gpu: torch.Tensor,
    num_accepted_tokens_cpu_tensor: torch.Tensor,
    input_batch: Any,
    kv_cache_config: Any,
    forward_context: dict[str, Any],
    mamba_state_copy_funcs: Any,
) -> None:
    """Bit-exact fast-skip for `mamba_cache_mode == "align"` postprocess on Ascend 910B4."""
    ctx = getattr(bufs, "postprocess_align", None)
    if (
        num_reqs > 0
        and ctx is not None
        and getattr(ctx, "is_initialized", False)
        and ctx.num_computed_tokens_buf is not None
        and ctx.num_scheduled_tokens_buf is not None
        and ctx.num_draft_tokens_buf is not None
    ):
        bs = int(ctx.block_size)
        if bs > 0:
            n_comp = ctx.num_computed_tokens_buf.np[:num_reqs]
            n_sched = ctx.num_scheduled_tokens_buf.np[:num_reqs]
            n_draft = ctx.num_draft_tokens_buf.np[:num_reqs]
            tot = n_comp.astype(np.int64) + n_sched.astype(np.int64)
            run_toks = tot - n_draft.astype(np.int64)
            max_aligned = (tot // bs) * bs
            if bool((n_draft >= 0).all()) and not bool((max_aligned >= run_toks).any()):
                num_accepted_tokens_cpu_tensor[:num_reqs].copy_(
                    num_accepted_tokens_gpu[:num_reqs], non_blocking=True
                )
                _STATS["mamba_align_post_skipped"] += 1
                if _STATS["mamba_align_post_skipped"] == 1:
                    is_r0 = (not dist.is_initialized()) or (dist.get_rank() == 0)
                    if is_r0:
                        print(
                            f"[PyPTO MambaAlignPost] first fast-skip hit active "
                            f"(num_reqs={num_reqs}, block_size={bs}, temporal_tiles={_MAMBA_TEMPORAL_TILES})",
                            flush=True,
                        )
                return
    _STATS["mamba_align_post_ran"] += 1
    return _ORIG_POSTPROCESS_MAMBA_ALIGN_GPU(
        bufs=bufs,
        num_reqs=num_reqs,
        num_accepted_tokens_gpu=num_accepted_tokens_gpu,
        num_accepted_tokens_cpu_tensor=num_accepted_tokens_cpu_tensor,
        input_batch=input_batch,
        kv_cache_config=kv_cache_config,
        forward_context=forward_context,
        mamba_state_copy_funcs=mamba_state_copy_funcs,
    )


def _install_gdn_patch() -> None:
    global _PATCH_INSTALLED, _ORIG_FORWARD_CORE, _PREPARED_LINEAR_INPUT_CLS
    global _ORIG_W8A8_DYN_APPLY, _ORIG_W8A8_STATIC_APPLY, _ORIG_UNQUANT_APPLY
    global _ORIG_GEMMA_RMSNORM_FORWARD, _ORIG_RMSNORM_FORWARD, _ORIG_QWEN3_NEXT_ATTN_FORWARD
    global _ORIG_QWEN3_5_CAUSAL_FORWARD, _ORIG_QWEN3_5_COND_FORWARD, _ORIG_GDN_META_BUILD
    global _ORIG_POSTPROCESS_MAMBA_ALIGN_GPU
    if _PATCH_INSTALLED or _BACKEND == "official":
        return

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm_ascend.ops.gdn_attn_builder import AscendGDNAttentionMetadataBuilder
    from vllm_ascend.quantization.methods.base import PreparedLinearInput

    _PREPARED_LINEAR_INPUT_CLS = PreparedLinearInput

    _ORIG_FORWARD_CORE = vllm_gdn.AscendGatedDeltaNetAttention._forward_core
    vllm_gdn.AscendGatedDeltaNetAttention.forward = _patched_forward
    QwenGatedDeltaNetAttention.forward = _patched_forward

    _ORIG_GDN_META_BUILD = AscendGDNAttentionMetadataBuilder.build
    AscendGDNAttentionMetadataBuilder.build = _patched_gdn_meta_build

    if _ENABLE_OPT_MAMBA_ALIGN_POST:
        try:
            from vllm.v1.worker import mamba_utils as _vllm_mamba_utils

            if hasattr(_vllm_mamba_utils, "_TEMPORAL_TILES"):
                _vllm_mamba_utils._TEMPORAL_TILES = _MAMBA_TEMPORAL_TILES
            if hasattr(_vllm_mamba_utils, "postprocess_mamba_align_gpu"):
                _ORIG_POSTPROCESS_MAMBA_ALIGN_GPU = _vllm_mamba_utils.postprocess_mamba_align_gpu
                _vllm_mamba_utils.postprocess_mamba_align_gpu = _patched_postprocess_mamba_align_gpu
        except Exception as exc:
            logger.warning("Skipping Mamba align postprocess optimization patch: %s", exc)

    if _ENABLE_MATMUL:
        from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
            AscendW8A8DynamicLinearMethod,
        )
        from vllm_ascend.quantization.methods.w8a8.w8a8_static import (
            AscendW8A8LinearMethod,
        )

        _ORIG_W8A8_DYN_APPLY = AscendW8A8DynamicLinearMethod.apply
        AscendW8A8DynamicLinearMethod.apply = _patched_w8a8_dynamic_apply
        _ORIG_W8A8_STATIC_APPLY = AscendW8A8LinearMethod.apply
        AscendW8A8LinearMethod.apply = _patched_w8a8_static_apply
        _ORIG_UNQUANT_APPLY = AscendUnquantizedLinearMethod.apply
        AscendUnquantizedLinearMethod.apply = _patched_unquant_apply

    if _ENABLE_P2P_NORM:
        from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, AscendRMSNorm

        _ORIG_GEMMA_RMSNORM_FORWARD = AscendGemmaRMSNorm.forward_oot
        AscendGemmaRMSNorm.forward_oot = _patched_gemma_rmsnorm_forward_oot
        _ORIG_RMSNORM_FORWARD = AscendRMSNorm.forward_oot
        AscendRMSNorm.forward_oot = _patched_rms_norm_forward_oot

    if _ENABLE_MROPE:
        from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
        from vllm_ascend.patch.worker.patch_qwen3_5 import AscendQwen3NextAttention

        _ORIG_QWEN3_NEXT_ATTN_FORWARD = AscendQwen3NextAttention.forward
        AscendQwen3NextAttention.forward = _patched_qwen3_next_attention_forward
        Qwen3NextAttention.forward = _patched_qwen3_next_attention_forward

    if _ENABLE_PREFILL_MEGA:
        from vllm.model_executor.models.qwen3_5 import (
            Qwen3_5ForCausalLMBase,
            Qwen3_5ForConditionalGeneration,
        )

        _ORIG_QWEN3_5_CAUSAL_FORWARD = Qwen3_5ForCausalLMBase.forward
        Qwen3_5ForCausalLMBase.forward = _patched_qwen3_5_causal_forward
        _ORIG_QWEN3_5_COND_FORWARD = Qwen3_5ForConditionalGeneration.forward
        Qwen3_5ForConditionalGeneration.forward = _patched_qwen3_5_cond_forward

    _PATCH_INSTALLED = True
    logger.info(
        "Installed vllm-ascend 0.30.0 full-model PyPTO patches: backend=%s "
        "matmul=%s(qmm_max_m=%d,kn=%d) p2p_norm=%s qkvzba=%s mrope=%s "
        "prefill_mega=%s swiglu_dynq=%s sigmoid_dynq=%s share_gdn_q=%s p2p_dynq=%s",
        _BACKEND,
        _ENABLE_MATMUL,
        _QUANT_MM_DYN_MAX_M,
        _QUANT_MM_DYN_MAX_KN,
        _ENABLE_P2P_NORM,
        _ENABLE_QKVZBA,
        _ENABLE_MROPE,
        _ENABLE_PREFILL_MEGA,
        _ENABLE_FUSE_SWIGLU_DYNQ,
        _ENABLE_FUSE_SIGMOID_DYNQ,
        _ENABLE_SHARE_GDN_INPROJ_QUANT,
        _ENABLE_FUSE_P2P_DYNQ,
    )


def _wire_target_aclgraph_fusions(root_mod: Any) -> tuple[int, int, int, int]:
    """Wire Target ACLGraph [128]/[256] zero-graph-break fusions on eligible W8A8_DYNAMIC target layers."""
    global _FUSED_SWIGLU_MLPS, _FUSED_SIGMOID_ATTNS, _SHARED_GDN_INPROJS, _FUSED_P2P_DYNQ_NORMS
    if root_mod is None or _BACKEND != "pypto_mech1" or _EXT is None:
        return 0, 0, 0, 0

    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
    from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm

    candidates = [
        getattr(root_mod, "model", None),
        getattr(getattr(root_mod, "language_model", None), "model", None),
        root_mod,
    ]
    seen: set[int] = set()
    n_swiglu = 0
    n_sigmoid = 0
    n_share_gdn = 0
    n_p2p_dynq = 0

    for inner in candidates:
        if inner is None or id(inner) in seen:
            continue
        seen.add(id(inner))
        layers = getattr(inner, "layers", None)
        if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
            continue
        if getattr(inner, "use_sequence_parallel", False):
            continue

        for idx, layer in enumerate(layers):
            if getattr(layer, "use_attn_reduce_scatter_for_moe", False) or getattr(layer, "layer_scale", False):
                continue

            # 1) Dense W8A8 MLP: fuse SiluAndMul + npu_dynamic_quant -> run_swiglu_dynquant_m1
            mlp = getattr(layer, "mlp", None)
            mlp_fused = False
            mlp_gu_w8a8 = False
            if (
                _ENABLE_FUSE_SWIGLU_DYNQ
                and mlp is not None
                and not isinstance(mlp, Qwen3NextSparseMoeBlock)
                and getattr(mlp, "expert_gate", None) is None
                and type(getattr(mlp, "act_fn", None)).__name__ in ("SiluAndMul", "AscendSiluAndMul")
            ):
                gu_proj = getattr(mlp, "gate_up_proj", None)
                dn_proj = getattr(mlp, "down_proj", None)
                if _is_w8a8_dyn_linear(dn_proj, require_row_parallel=True):
                    inter_tp = int(dn_proj.weight.shape[0])
                    if (
                        inter_tp > 0
                        and (inter_tp & 63) == 0
                        and inter_tp <= 8704
                        and gu_proj is not None
                        and hasattr(gu_proj, "weight")
                        and int(gu_proj.weight.shape[1]) == 2 * inter_tp
                    ):
                        mlp_cls = type(mlp)
                        if mlp_cls not in _PATCHED_MLP_CLASSES:
                            orig_fwd = mlp_cls.forward
                            _PATCHED_MLP_CLASSES[mlp_cls] = orig_fwd
                            mlp_cls.forward = _make_patched_mlp_forward(orig_fwd)
                        mlp._pypto_fuse_swiglu_dynq = True
                        mlp_gu_w8a8 = _is_w8a8_dyn_linear(gu_proj, require_row_parallel=False)
                        mlp._pypto_gu_w8a8_dyn = mlp_gu_w8a8
                        mlp_fused = True
                        n_swiglu += 1

            # 2) Full-Attention: fuse SigmoidMulGate + npu_dynamic_quant -> Mode 7
            ltype = str(getattr(layer, "layer_type", ""))
            attn_prequant_ready = False
            if ltype == "full_attention":
                sa = getattr(layer, "self_attn", None)
                if sa is not None and getattr(sa, "_pypto_cos_sin_cache", None) is not None:
                    qkv_w8a8 = _is_w8a8_dyn_linear(getattr(sa, "qkv_proj", None), require_row_parallel=False)
                    sa._pypto_qkv_w8a8_dyn = qkv_w8a8
                    can_m1_mrope_static = (
                        "qwen3_5" in str(getattr(getattr(sa, "config", None), "model_type", ""))
                        and hasattr(getattr(sa, "rotary_emb", None), "mrope_section")
                        and int(getattr(sa, "head_dim", 0)) == 256
                        and int(getattr(getattr(sa, "rotary_emb", None), "rotary_dim", 0)) == 64
                        and 1 <= int(getattr(sa, "num_heads", 0)) <= 32
                        and 1 <= int(getattr(sa, "num_kv_heads", 0)) <= 16
                        and getattr(getattr(sa, "q_norm", None), "bias", None) is None
                        and getattr(getattr(sa, "k_norm", None), "bias", None) is None
                    )
                    attn_prequant_ready = qkv_w8a8 and can_m1_mrope_static
                    if (
                        _ENABLE_FUSE_SIGMOID_DYNQ
                        and bool(getattr(sa, "attn_output_gate", False))
                        and _is_w8a8_dyn_linear(getattr(sa, "o_proj", None), require_row_parallel=True)
                        and ((int(sa.num_heads) * int(sa.head_dim)) & 63) == 0
                    ):
                        sa._pypto_fuse_sigmoid_dynq = True
                        n_sigmoid += 1
            elif ltype == "linear_attention":
                # 3) GDN: deduplicate npu_dynamic_quant shared by in_proj_qkvz + in_proj_ba
                la = getattr(layer, "linear_attn", None)
                if _ENABLE_SHARE_GDN_INPROJ_QUANT and la is not None:
                    if hasattr(la, "in_proj_qkv"):
                        all_w8a8 = (
                            _is_w8a8_dyn_linear(la.in_proj_qkv, require_row_parallel=False)
                            and _is_w8a8_dyn_linear(la.in_proj_ba, require_row_parallel=False)
                            and _is_w8a8_dyn_linear(la.in_proj_z, require_row_parallel=False)
                        )
                    else:
                        all_w8a8 = (
                            _is_w8a8_dyn_linear(getattr(la, "in_proj_qkvz", None), require_row_parallel=False)
                            and _is_w8a8_dyn_linear(getattr(la, "in_proj_ba", None), require_row_parallel=False)
                        )
                    if all_w8a8:
                        la._pypto_share_inproj_quant = True
                        attn_prequant_ready = True
                        n_share_gdn += 1

            # 4) Opt-in Mode 3 P2P AR+Add+RMSNorm+DynQuant for Target ACLGraph [128]/[256]
            if _ENABLE_FUSE_P2P_DYNQ:
                post_norm = getattr(layer, "post_attention_layernorm", None)
                if (
                    mlp_fused
                    and mlp_gu_w8a8
                    and isinstance(post_norm, AscendGemmaRMSNorm)
                    and getattr(post_norm, "_pypto_fuse_p2p", False)
                ):
                    post_norm._pypto_fuse_p2p_dynq = True
                    n_p2p_dynq += 1
                in_norm = getattr(layer, "input_layernorm", None)
                if (
                    idx > 0
                    and attn_prequant_ready
                    and isinstance(in_norm, AscendGemmaRMSNorm)
                    and getattr(in_norm, "_pypto_fuse_p2p", False)
                ):
                    in_norm._pypto_fuse_p2p_dynq = True
                    n_p2p_dynq += 1

    _FUSED_SWIGLU_MLPS = n_swiglu
    _FUSED_SIGMOID_ATTNS = n_sigmoid
    _SHARED_GDN_INPROJS = n_share_gdn
    _FUSED_P2P_DYNQ_NORMS = n_p2p_dynq
    if n_swiglu or n_sigmoid or n_share_gdn or n_p2p_dynq:
        logger.info(
            "Wired Target ACLGraph fusions: swiglu_dynq_mlps=%d sigmoid_dynq_attns=%d "
            "shared_gdn_inproj=%d p2p_mode3_dynq_norms=%d",
            n_swiglu,
            n_sigmoid,
            n_share_gdn,
            n_p2p_dynq,
        )
    return n_swiglu, n_sigmoid, n_share_gdn, n_p2p_dynq


def _can_defer_row_parallel_allreduce(
    proj: Any,
    norm: Any,
    tp_size: int,
    allow_standard_rms: bool = False,
) -> bool:
    from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, AscendRMSNorm

    if proj is None or norm is None:
        return False
    if isinstance(norm, AscendGemmaRMSNorm):
        norm_ok = True
    elif allow_standard_rms and isinstance(norm, AscendRMSNorm):
        b = getattr(norm, "bias", None)
        norm_ok = (b is None) or (not getattr(norm, "bias_loaded", False))
    else:
        norm_ok = False
    if not norm_ok:
        return False
    h = int(norm.weight.numel())
    return (
        getattr(proj, "custom_op", None) is None
        and getattr(proj, "reduce_results", False) is True
        and int(getattr(proj, "tp_size", 1)) == tp_size
        and getattr(proj, "bias", None) is None
        and norm.weight.dtype == torch.bfloat16
        and h > 0
        and (h % 64) == 0
        and h <= 8192
    )


def _wire_decoder_stack_p2p(
    layers: Any,
    final_norm: Any,
    aux_layer_indices: set[int],
    is_last_pp: bool,
    tp_size: int,
    allow_standard_rms: bool = False,
) -> int:
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock

    fused_pairs = 0
    layer_list = [l for l in layers if hasattr(l, "post_attention_layernorm")]
    n_layers = len(layer_list)
    for idx, layer in enumerate(layer_list):
        if getattr(layer, "use_attn_reduce_scatter_for_moe", False) or getattr(layer, "layer_scale", False):
            continue

        # Pair 1: (linear_attn.out_proj | self_attn.o_proj) -> layer.post_attention_layernorm
        attn_proj = None
        if getattr(layer, "layer_type", "") == "linear_attention" and hasattr(layer, "linear_attn"):
            attn_proj = getattr(layer.linear_attn, "out_proj", None)
        elif hasattr(layer, "self_attn"):
            attn_proj = getattr(layer.self_attn, "o_proj", None)
        post_norm = getattr(layer, "post_attention_layernorm", None)
        if _can_defer_row_parallel_allreduce(
            attn_proj, post_norm, tp_size, allow_standard_rms=allow_standard_rms
        ):
            attn_proj.reduce_results = False
            post_norm._pypto_fuse_p2p = True
            fused_pairs += 1

        # Pair 2: mlp.down_proj -> next_layer.input_layernorm (or final_norm on last layer)
        mlp = getattr(layer, "mlp", None)
        if mlp is None or isinstance(mlp, Qwen3NextSparseMoeBlock):
            continue
        down_proj = getattr(mlp, "down_proj", None)
        if (idx + 1) in aux_layer_indices:
            continue
        if idx + 1 < n_layers:
            next_layer = layer_list[idx + 1]
            if getattr(next_layer, "use_attn_reduce_scatter_for_moe", False):
                continue
            consumer_norm = getattr(next_layer, "input_layernorm", None)
        elif is_last_pp and final_norm is not None:
            consumer_norm = final_norm
        else:
            consumer_norm = None

        if _can_defer_row_parallel_allreduce(
            down_proj, consumer_norm, tp_size, allow_standard_rms=allow_standard_rms
        ):
            down_proj.reduce_results = False
            consumer_norm._pypto_fuse_p2p = True
            fused_pairs += 1

    return fused_pairs


def _setup_p2p_ipc_and_norm_fusion(worker: GdnPyPtoWorker) -> None:
    global _P2P_TP_SIZE, _P2P_FUSED_TARGET_PAIRS, _P2P_FUSED_DRAFT_PAIRS
    if not _ENABLE_P2P_NORM or _EXT is None:
        return
    tp_group = get_tp_group()
    tp_size = int(tp_group.world_size)
    tp_rank = int(tp_group.rank_in_group)
    if tp_size < 2 or tp_size > 8:
        logger.info("PyPTO P2P AllReduce+RMSNorm skipped (tp_size=%d); local M1 RMSNorm active", tp_size)
        return

    try:
        local_info = dict(_EXT.init_p2p_ipc(tp_size))
        gathered: list[Any] = [None] * tp_size
        dist.all_gather_object(gathered, local_info, group=tp_group.cpu_group)
        need_pid_whitelist = any(not bool(item["pid_validation_disabled"]) for item in gathered)
        if need_pid_whitelist:
            peer_pids = [int(gathered[r]["pid"]) for r in range(tp_size) if r != tp_rank]
            _EXT.set_p2p_import_pids(peer_pids)
            dist.barrier(group=tp_group.cpu_group)
        all_keys = [str(item["key"]) for item in gathered]
        all_devs = [int(item["device_id"]) for item in gathered]
        _EXT.bind_p2p_ipc(tp_rank, tp_size, all_keys, all_devs)
        dist.barrier(group=tp_group.cpu_group)
    except Exception as exc:
        logger.warning(
            "PyPTO P2P IPC handshake failed (%s); falling back to HCCL + local M1 RMSNorm",
            exc,
        )
        return

    if not _EXT.is_p2p_ready():
        return

    _P2P_TP_SIZE = tp_size
    is_last_pp = bool(get_pp_group().is_last_rank)
    target_fused = 0
    draft_fused = 0

    def _wire_root(root_mod: Any, is_drafter: bool = False) -> int:
        if root_mod is None:
            return 0
        candidates = [
            getattr(root_mod, "model", None),
            getattr(getattr(root_mod, "language_model", None), "model", None),
            root_mod,
        ]
        seen: set[int] = set()
        wired = 0
        for inner in candidates:
            if inner is None or id(inner) in seen:
                continue
            seen.add(id(inner))
            layers = getattr(inner, "layers", None)
            final_norm = getattr(inner, "norm", None)
            if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
                continue
            is_dflash_stack = any(type(l).__name__ == "DFlashQwen3DecoderLayer" for l in layers)
            if is_drafter and (not is_dflash_stack) and len(layers) != 1:
                continue
            aux_set = set() if is_drafter else set(
                int(x) for x in (getattr(inner, "aux_hidden_state_layers", ()) or ())
            )
            stack_is_last_pp = True if is_dflash_stack else is_last_pp
            wired += _wire_decoder_stack_p2p(
                layers,
                final_norm,
                aux_set,
                stack_is_last_pp,
                tp_size,
                allow_standard_rms=is_dflash_stack,
            )
        return wired

    target_fused = _wire_root(worker.model_runner.get_model(), is_drafter=False)

    # Also wire speculative drafter layers (single-layer MTP or 5-layer DFlash/DSpark!)
    drafter = getattr(worker.model_runner, "drafter", None)
    drafter_model = getattr(drafter, "model", None) if drafter is not None else None
    if drafter_model is not None:
        draft_fused = _wire_root(drafter_model, is_drafter=True)

    _P2P_FUSED_TARGET_PAIRS = target_fused
    _P2P_FUSED_DRAFT_PAIRS = draft_fused
    print(
        f"[PyPTO] Bound Direct-IPC HCCS P2P on tp_rank={tp_rank}/{tp_size}: "
        f"target_pairs={target_fused} draft_pairs={draft_fused} mode0_max_T={_p2p_mode0_max_tokens()}",
        flush=True,
    )
    logger.info(
        "Bound Direct-IPC HCCS P2P AllReduce+RMSNorm on tp_rank=%d/%d: fused %d target + %d draft pairs "
        "(mode0_max_T=%d)",
        tp_rank,
        tp_size,
        target_fused,
        draft_fused,
        _p2p_mode0_max_tokens(),
    )


def _reserve_adaptive_workspace(
    vllm_config: Any,
    local_v_heads: int,
    conv_dim: int,
    conv_state_len: int,
) -> None:
    """P2: Size GdnSharedWorkspacePool from model & scheduler config instead of hardcoded 224 MiB."""
    if _BACKEND != "pypto_mech1" or _EXT is None:
        return
    ws_env = os.getenv("GDN_PYPTO_WS_MIB", "auto").strip().lower()
    if ws_env not in ("", "auto"):
        ws_mib = int(ws_env)
        if ws_mib > 0:
            _EXT.reserve_workspace(ws_mib * 1024 * 1024)
        return
    sched_cfg = getattr(vllm_config, "scheduler_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    max_batched_tokens = int(getattr(sched_cfg, "max_num_batched_tokens", 8192) or 8192)
    max_model_len = int(getattr(model_cfg, "max_model_len", max_batched_tokens) or max_batched_tokens)
    eff_max_tokens = max(min(max_batched_tokens, max_model_len), 128)
    max_seqs = int(getattr(sched_cfg, "max_num_seqs", 32) or 32)
    est_bytes = max(
        int(
            _EXT.estimate_prefill_workspace(
                eff_max_tokens,
                max_seqs,
                int(local_v_heads),
                int(conv_dim),
                int(conv_state_len),
            )
        ),
        2 * 1024 * 1024,  # >= 2 MiB floor for W8A8 QuantMatmul ping-pong workspace
    )
    _EXT.reserve_workspace(est_bytes)
    logger.info(
        "Adaptive GdnSharedWorkspacePool reserved %.2f MiB "
        "(max_tokens=%d, max_seqs=%d, local_v_heads=%d, conv_dim=%d, conv_state_len=%d)",
        est_bytes / (1024.0 * 1024.0),
        eff_max_tokens,
        max_seqs,
        local_v_heads,
        conv_dim,
        conv_state_len,
    )


def _init_backend_runtime(device_id: int) -> None:
    global _EXT, _ACLNN
    torch.npu.set_device(device_id)
    if _BACKEND == "pypto_mech1":
        if _EXT is not None:
            return
        rt_dir = os.getenv("GDN_PYPTO_RUNTIME_DIR", "").strip()
        if not rt_dir:
            bin_env = os.getenv("GDN_PYPTO_BIN_DIR", "").strip()
            rt_dir = (
                os.path.dirname(bin_env)
                if bin_env
                else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
        if rt_dir and rt_dir not in sys.path:
            sys.path.insert(0, rt_dir)
        try:
            import _gdn_pypto_ext as ext
        except ImportError as exc:
            raise ImportError(
                "Cannot import _gdn_pypto_ext. Build xllm_ops/gdn_pypto_runtime "
                "(from sinle4cat/xllm_ops branch 'pypto') via build_gdn_pypto_runtime.sh "
                "and set GDN_PYPTO_RUNTIME_DIR to that directory."
            ) from exc

        ext_dir = os.path.dirname(os.path.abspath(getattr(ext, "__file__", ""))) if getattr(ext, "__file__", None) else rt_dir
        bin_dir = os.getenv("GDN_PYPTO_BIN_DIR", os.path.join(ext_dir, "build"))
        ext.init(bin_dir, False, int(device_id))
        ws_env = os.getenv("GDN_PYPTO_WS_MIB", "auto").strip().lower()
        if ws_env not in ("", "auto"):
            ws_mib = int(ws_env)
            if ws_mib > 0:
                ext.reserve_workspace(ws_mib * 1024 * 1024)
        _EXT = ext
        logger.info(
            "Initialized PyPTO Mech 1 full-model runtime on device=%d bin_dir=%s ws_mode=%s",
            device_id,
            bin_dir,
            ws_env or "auto",
        )
    elif _BACKEND == "aclnn_megagdn":
        if _ACLNN is not None:
            return
        vendor_dir = os.getenv("GDN_ACLNN_VENDOR_DIR", "").strip()
        if vendor_dir:
            cur = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
            parts = [p for p in cur.split(":") if p and p != vendor_dir]
            os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join([vendor_dir, *parts])
        aclnn_dir = os.getenv("GDN_ACLNN_PYTHON_DIR", "")
        if aclnn_dir and aclnn_dir not in sys.path:
            sys.path.insert(0, aclnn_dir)
        import custom_ops_lib as aclnn_ops

        _ACLNN = aclnn_ops
        logger.info("Initialized Baseline ACLNN MegaGDN on device=%d vendor=%s", device_id, vendor_dir)


def _prepare_non_gdn_module_caches(root_mod: Any, device: torch.device) -> tuple[int, int]:
    """Pre-populate static buffers and FRACTAL_NZ BF16 weights before torch.compile traces forward()."""
    if root_mod is None:
        return 0, 0
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    embed_ptrs: set[int] = set()
    for mod in root_mod.modules():
        if isinstance(mod, (torch.nn.Embedding, VocabParallelEmbedding)):
            ew = getattr(mod, "weight", None)
            if isinstance(ew, torch.Tensor):
                embed_ptrs.add(int(ew.data_ptr()))

    mrope_prepared = 0
    nz_converted = 0
    for mod in root_mod.modules():
        if hasattr(mod, "weight_scale") and not hasattr(mod, "weight_scale_fp32"):
            ws = getattr(mod, "weight_scale", None)
            if isinstance(ws, torch.Tensor):
                mod.weight_scale_fp32 = ws.detach().flatten().to(device=device, dtype=torch.float32).contiguous()

        if _ENABLE_MATMUL and _EXT is not None and isinstance(getattr(mod, "quant_method", None), AscendUnquantizedLinearMethod):
            prefix = str(getattr(mod, "prefix", ""))
            w = getattr(mod, "weight", None)
            if (
                isinstance(w, torch.nn.Parameter)
                and w.ndim == 2
                and w.dtype == torch.bfloat16
                and "conv1d" not in prefix
                and "visual" not in prefix
                and "markov" not in prefix
                and "lm_head" not in prefix
                and "confidence" not in prefix
                and not getattr(mod, "_retain_weight_for_gather", False)
                and not getattr(mod, "skip_weight_nz_conversion", False)
                and not getattr(mod, "precast_fp32_weight", False)
                and int(w.data_ptr()) not in embed_ptrs
            ):
                n_dim, k_dim = int(w.shape[0]), int(w.shape[1])
                if (
                    _EXT.can_bf16_matmul_m1(1, k_dim, n_dim, True)
                    and torch_npu.get_npu_format(w.data) != ACL_FORMAT_FRACTAL_NZ
                ):
                    w.data = torch_npu.npu_format_cast(w.data.contiguous(), ACL_FORMAT_FRACTAL_NZ)
                    nz_converted += 1

        rot = getattr(mod, "rotary_emb", None)
        if rot is not None and hasattr(rot, "mrope_section") and hasattr(rot, "cos_sin_cache"):
            raw_cs = rot.cos_sin_cache.detach()
            if raw_cs.device != device:
                raw_cs = raw_cs.to(device)
            if raw_cs.dtype not in (torch.float32, torch.bfloat16):
                raw_cs = raw_cs.to(torch.bfloat16)
            mod._pypto_cos_sin_cache = raw_cs.contiguous()
            mod._pypto_mrope_pattern = _get_mrope_gather_pattern(
                device,
                rot.mrope_section,
                bool(getattr(rot, "mrope_interleaved", True)),
                int(getattr(rot, "rotary_dim", 64)),
            )
            mrope_prepared += 1
    return mrope_prepared, nz_converted


class GdnPyPtoWorker(NPUWorker, _V14DecodeMixin):
    """NPUWorker subclass wiring full-model PyPTO Mechanism 1 / V14 SHMEM Decode / ACLNN into vllm-ascend 0.30.0."""

    def init_device(self) -> None:
        super().init_device()
        if _env_flag("GDN_PYPTO_DISABLE_HF32", False):
            torch.npu.matmul.allow_hf32 = False
            torch.npu.conv.allow_hf32 = False

    def load_model(self) -> None:
        dev_id = int(torch.npu.current_device())
        if _BACKEND != "official":
            _init_backend_runtime(dev_id)
            _install_gdn_patch()
            cc = getattr(self.vllm_config, "compilation_config", None)
            if cc is not None and cc.splitting_ops:
                if "vllm::pypto_qwen_gdn_attention_core" not in cc.splitting_ops:
                    cc.splitting_ops.append("vllm::pypto_qwen_gdn_attention_core")
        super().load_model()
        if _BACKEND != "official":
            dev = torch.device(f"npu:{dev_id}")
            num_gdn = 0
            first_v_heads = 0
            first_conv_dim = 0
            roots = [self.model_runner.get_model()]
            drafter = getattr(self.model_runner, "drafter", None)
            if drafter is not None and getattr(drafter, "model", None) is not None:
                roots.append(drafter.model)
            mrope_cnt = 0
            nz_cnt = 0
            for root_m in roots:
                mr_c, nz_c = _prepare_non_gdn_module_caches(root_m, dev)
                mrope_cnt += mr_c
                nz_cnt += nz_c
                for mod in root_m.modules():
                    if (
                        hasattr(mod, "head_k_dim")
                        and hasattr(mod, "conv1d")
                        and hasattr(mod, "A_log")
                        and hasattr(mod, "dt_bias")
                        and hasattr(mod, "norm")
                    ):
                        _layer_supports_megagdn(mod)
                        cache = _ensure_layer_cache(mod, dev)
                        if first_v_heads == 0:
                            first_v_heads = int(mod.num_v_heads // mod.tp_size)
                            first_conv_dim = int(cache["conv_w"].shape[1])
                        num_gdn += 1
            if _BACKEND == "pypto_mech1":
                if first_v_heads > 0:
                    spec_cfg = getattr(self.vllm_config, "speculative_config", None)
                    num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0) if spec_cfg is not None else 0
                    est_conv_len = (1 + num_spec + 2) if num_spec > 0 else 3
                    _reserve_adaptive_workspace(self.vllm_config, first_v_heads, first_conv_dim, est_conv_len)
                _setup_p2p_ipc_and_norm_fusion(self)
                _wire_target_aclgraph_fusions(self.model_runner.get_model())
                if _ENABLE_PREFILL_MEGA and _EXT is not None and _EXT.is_p2p_ready():
                    global _PREFILL_MEGA_ENGINE
                    try:
                        from vllm_ascend.pypto.pypto_prefill_mega import try_build_prefill_mega_engine
                    except ImportError:
                        from pypto_prefill_mega import try_build_prefill_mega_engine

                    _PREFILL_MEGA_ENGINE = try_build_prefill_mega_engine(
                        self.model_runner.get_model(), _EXT, _STATS
                    )
                    if (
                        _PREFILL_MEGA_ENGINE is not None
                        and drafter is not None
                        and getattr(drafter, "model", None) is not None
                        and hasattr(_PREFILL_MEGA_ENGINE, "bind_dspark_sp_fc")
                    ):
                        _PREFILL_MEGA_ENGINE.bind_dspark_sp_fc(drafter.model)
            logger.info(
                "GdnPyPtoWorker rank=%d pre-cached %d GDN layers + %d MRoPE layers + %d FRACTAL_NZ BF16 linears (backend=%s)",
                dist.get_rank() if dist.is_initialized() else 0,
                num_gdn,
                mrope_cnt,
                nz_cnt,
                _BACKEND,
            )

    def initialize_from_config(self, kv_cache_config: Any) -> None:
        super().initialize_from_config(kv_cache_config)
        if _BACKEND == "official":
            return
        for mod in self.model_runner.get_model().modules():
            if hasattr(mod, "head_k_dim") and hasattr(mod, "conv1d") and hasattr(mod, "kv_cache"):
                kv = mod.kv_cache
                if kv is not None and len(kv) >= 2 and isinstance(kv[0], torch.Tensor):
                    conv_st, ssm_st = kv[0], kv[1]
                    dev = conv_st.device
                    global _GDN_SSM_DTYPE
                    _GDN_SSM_DTYPE = str(ssm_st.dtype)
                    if _BACKEND == "pypto_mech1":
                        local_v_heads = int(mod.num_v_heads // mod.tp_size)
                        _reserve_adaptive_workspace(
                            self.vllm_config,
                            local_v_heads,
                            int(conv_st.shape[2]),
                            int(conv_st.shape[1]),
                        )
                        tmp_c = torch.empty((1, *conv_st.shape[1:]), dtype=conv_st.dtype, device=dev)
                        tmp_s = torch.empty((1, *ssm_st.shape[1:]), dtype=ssm_st.dtype, device=dev)
                        dummy_i64 = torch.full((1,), -1, dtype=torch.int64, device=dev)
                        _gather_rows_into(conv_st, dummy_i64, tmp_c)
                        _scatter_rows_from(conv_st, dummy_i64, tmp_c)
                        _gather_rows_into(ssm_st, dummy_i64, tmp_s)
                        _scatter_rows_from(ssm_st, dummy_i64, tmp_s)
                        torch.npu.synchronize()
                        del tmp_c, tmp_s, dummy_i64
                        logger.info(
                            "PyPTO Mech 1 direct strided state IO active (zero state scratch): "
                            "conv=%s(stride0=%d) ssm=%s(stride0=%d)",
                            tuple(conv_st.shape),
                            conv_st.stride(0),
                            tuple(ssm_st.shape),
                            ssm_st.stride(0),
                        )
                    else:
                        conv_pool, ssm_pool, _ = _get_shared_state_scratch(
                            dev,
                            tuple(conv_st.shape[1:]),
                            conv_st.dtype,
                            tuple(ssm_st.shape[1:]),
                            ssm_st.dtype,
                            _MAX_DECODE_BATCH,
                            (_MAX_MTP_BATCH * 4) if conv_st.shape[1] > 3 else _MAX_DECODE_BATCH,
                        )
                        dummy_i32 = torch.full((1,), -1, dtype=torch.int32, device=dev)
                        dummy_i64 = torch.full((1,), -1, dtype=torch.int64, device=dev)
                        c_buf = conv_pool[:1]
                        s_buf = ssm_pool[:1]
                        for idx_t in (dummy_i32, dummy_i64):
                            _gather_rows_into(conv_st, idx_t, c_buf)
                            _scatter_rows_from(conv_st, idx_t, c_buf)
                            _gather_rows_into(ssm_st, idx_t, s_buf)
                            _scatter_rows_from(ssm_st, idx_t, s_buf)
                        torch.npu.synchronize()
                        logger.info(
                            "Warmed Triton stride-aware state IO + shared scratch: "
                            "conv=%s(stride0=%d, pool=%s) ssm=%s(stride0=%d, pool=%s)",
                            tuple(conv_st.shape),
                            conv_st.stride(0),
                            tuple(conv_pool.shape),
                            tuple(ssm_st.shape),
                            ssm_st.stride(0),
                            tuple(ssm_pool.shape),
                        )
                    break

    def compile_or_warm_up_model(self) -> Any:
        res = super().compile_or_warm_up_model()
        v14_installed_here = False
        if _ENABLE_V14_DECODE:
            tp_size = int(get_tp_group().world_size)
            if tp_size != 4:
                logger.warning(
                    "GDN_PYPTO_ENABLE_V14_DECODE=1 requires TP=4 (got TP=%d); skipping V14 decode",
                    tp_size,
                )
            else:
                model = self.model_runner.get_model()
                parent_mod = model.language_model if hasattr(model, "language_model") else model
                backbone = getattr(parent_mod, "model", None)
                layers = getattr(backbone, "layers", None) if backbone is not None else None
                if (
                    layers is None
                    or len(layers) != 64
                    or not hasattr(layers[0], "linear_attn")
                    or layers[0].linear_attn.in_proj_qkvz.weight.dtype != torch.int8
                ):
                    logger.warning(
                        "GDN_PYPTO_ENABLE_V14_DECODE=1 only supports 64-layer Qwen3.8-27B W8A8; skipping V14 decode"
                    )
                else:
                    v14_kwargs: dict[str, Any] = dict(
                        batch_sizes=_V14_BATCH_SIZES,
                        q_len=0,
                        max_seq=_V14_MAX_SEQ,
                        sched_mode=_V14_SCHED_MODE,
                        stitch_max=_V14_STITCH_MAX,
                        use_npugraph=True,
                        verify_steps=_V14_VERIFY_STEPS,
                        record_events=_V14_RECORD_EVENTS,
                        unwrap_target_aclgraph=True,
                        fast_gdn_metadata=_V14_FAST_GDN,
                        use_prep_graph=_V14_PREP_GRAPH,
                        enable_mixed=_V14_ENABLE_MIXED,
                        mixed_max_tokens=_V14_MIXED_MAX_T,
                        verify_mixed_steps=0,
                        kernel_mode=_V14_KERNEL_MODE,
                        prefill_sp_default="0" if _ENABLE_PREFILL_MEGA else "1",
                    )
                    try:
                        v14_params = inspect.signature(self.install_pypto_v14).parameters
                        if "enable_dspark_mega" in v14_params:
                            v14_kwargs["enable_dspark_mega"] = _ENABLE_DSPARK_MEGA
                    except (TypeError, ValueError):
                        pass
                    info = self.install_pypto_v14(**v14_kwargs)
                    self._v14_decode_installed = True
                    v14_installed_here = True
                    if isinstance(info, dict) and info.get("dspark_mega"):
                        self._dspark_mega_info = info["dspark_mega"]
                    logger.info("Installed PyPTO V14 SHMEM Decode on rank=%d: %s", info["rank"], info)

        if _ENABLE_DSPARK_MEGA and not getattr(self, "_dspark_mega_info", None):
            try:
                rt_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                if rt_root not in sys.path:
                    sys.path.insert(0, rt_root)
                if v14_installed_here and hasattr(self, "install_pypto_dspark_mega"):
                    ds_info = self.install_pypto_dspark_mega(m1_ext=_EXT, force=True)
                else:
                    try:
                        from vllm_ascend.pypto.pypto_v14_decode.pypto_v14_dspark_draft_mega import (
                            try_install_dspark_mega,
                        )
                    except ImportError:
                        from pypto_v14_decode.pypto_v14_dspark_draft_mega import try_install_dspark_mega

                    ds_info = try_install_dspark_mega(self.model_runner, m1_ext=_EXT)
                if ds_info is not None:
                    self._dspark_mega_info = ds_info
                    logger.info("Installed PyPTO DSpark-7 SHMEM Mega-Kernel: %s", ds_info)
            except Exception as exc:
                logger.warning("GDN_PYPTO_DSPARK_MEGA=1 skipped due to error: %s", exc)
        return res

    def ab_snapshot(self, reset: bool = False) -> dict[str, Any]:
        torch.npu.synchronize()
        free_b, total_b = torch.npu.mem_get_info()
        v14_installed = bool(getattr(self, "_v14_decode_installed", False))
        routes_snap = dict(_STATS)
        v14_snap: dict[str, Any] | None = None
        if v14_installed:
            v14_hits = int(getattr(self, "_pypto_decode_hits", 0))
            v14_pg = int(getattr(self, "_pypto_prep_graph_hits", 0))
            v14_fb = int(getattr(self, "_pypto_fallback_hits", 0))
            v14_aclg = int(getattr(self, "_pypto_aclgraph_fallback_hits", 0))
            v14_fast_gdn = int(getattr(self, "_pypto_fast_gdn_meta_hits", 0))
            v14_fast_spec = int(getattr(self, "_pypto_fast_spec_meta_hits", 0))
            v14_acc_sum = int(getattr(self, "_pypto_acc_toks_sum", 0))
            v14_acc_steps = int(getattr(self, "_pypto_acc_steps", 0))
            routes_snap["v14_decode_hits"] = v14_hits
            routes_snap["v14_prep_graph_hits"] = v14_pg
            routes_snap["v14_fallback_hits"] = v14_fb
            routes_snap["v14_aclgraph_hits"] = v14_aclg
            v14_snap = {
                "decode_hits": v14_hits,
                "prep_graph_hits": v14_pg,
                "fallback_hits": v14_fb,
                "aclgraph_fallback_hits": v14_aclg,
                "fast_gdn_meta_hits": v14_fast_gdn,
                "fast_spec_meta_hits": v14_fast_spec,
                "avg_accepted_toks": round(v14_acc_sum / max(1, v14_acc_steps), 3) if v14_acc_steps > 0 else 0.0,
                "verify_logs": list(getattr(self, "_pypto_verify_logs", [])),
                "install_info": getattr(self, "_pypto_install_info", None),
            }
        max_alloc = int(torch.npu.max_memory_allocated())
        rec: dict[str, Any] = {
            "rank": dist.get_rank() if dist.is_initialized() else 0,
            "backend": _BACKEND,
            "features": {
                "matmul": _ENABLE_MATMUL,
                "p2p_norm": _ENABLE_P2P_NORM and (_EXT.is_p2p_ready() if _EXT is not None else False),
                "qkvzba": _ENABLE_QKVZBA,
                "mrope": _ENABLE_MROPE,
                "prefill_mega": _ENABLE_PREFILL_MEGA and (_PREFILL_MEGA_ENGINE is not None),
                "prefill_sp_fc": bool(
                    _PREFILL_MEGA_ENGINE is not None
                    and getattr(_PREFILL_MEGA_ENGINE, "_sp_fc_module", None) is not None
                ),
                "v14_decode": v14_installed,
                "dspark_mega": bool(getattr(self, "_dspark_mega_info", None)),
                "dspark_draft_graph": bool(getattr(self, "_pypto_dspark_draft_graph_state", None)),
                "fast_greedy_logits": bool(getattr(self, "_pypto_fast_greedy_logits_state", None)),
                "fuse_swiglu_dynq": _FUSED_SWIGLU_MLPS > 0,
                "fuse_sigmoid_dynq": _FUSED_SIGMOID_ATTNS > 0,
                "share_gdn_inproj_quant": _SHARED_GDN_INPROJS > 0,
                "fuse_p2p_dynq": _FUSED_P2P_DYNQ_NORMS > 0,
            },
            "routes": routes_snap,
            "cumulative_routes": {k: _CUMULATIVE_STATS[k] + _STATS[k] for k in _STATS},
            "memory_allocated": int(torch.npu.memory_allocated()),
            "memory_reserved": int(torch.npu.memory_reserved()),
            "max_memory_allocated": max_alloc,
            "max_memory_allocated_mib": round(max_alloc / (1024.0 * 1024.0), 2),
            "max_memory_reserved": int(torch.npu.max_memory_reserved()),
            "device_used_bytes": int(total_b - free_b),
            "device_total_bytes": int(total_b),
        }
        if v14_snap is not None:
            rec["v14_decode"] = v14_snap
        if getattr(self, "_dspark_mega_info", None) is not None:
            rec["dspark_mega"] = getattr(self, "_dspark_mega_info", None)
        if getattr(self, "_pypto_dspark_draft_graph_state", None) is not None:
            rec["dspark_draft_graph"] = dict(getattr(self, "_pypto_dspark_draft_graph_state"))
        if getattr(self, "_pypto_fast_greedy_logits_state", None) is not None:
            rec["fast_greedy_logits"] = {
                k: v for k, v in getattr(self, "_pypto_fast_greedy_logits_state").items() if not k.startswith("_")
            }
        if _BACKEND == "pypto_mech1" and _EXT is not None:
            rec["workspace_pool"] = dict(_EXT.workspace_stats())
            rec["p2p_sticky_error"] = int(_EXT.check_p2p_errors())
            rec["p2p_fused_target_pairs"] = int(_P2P_FUSED_TARGET_PAIRS)
            rec["p2p_fused_draft_pairs"] = int(_P2P_FUSED_DRAFT_PAIRS)
            rec["p2p_mode0_max_tokens"] = int(_p2p_mode0_max_tokens())
            rec["target_aclgraph_fusions"] = {
                "swiglu_dynq_mlps": int(_FUSED_SWIGLU_MLPS),
                "sigmoid_dynq_attns": int(_FUSED_SIGMOID_ATTNS),
                "shared_gdn_inprojs": int(_SHARED_GDN_INPROJS),
                "p2p_mode3_dynq_norms": int(_FUSED_P2P_DYNQ_NORMS),
                "qmm_dyn_max_m": int(_QUANT_MM_DYN_MAX_M),
                "qmm_dyn_max_kn": int(_QUANT_MM_DYN_MAX_KN),
                "bf16_mm_max_m": int(_BF16_MM_MAX_M),
                "gdn_ssm_dtype": _GDN_SSM_DTYPE,
            }
        if reset:
            torch.npu.reset_peak_memory_stats()
            for k in _STATS:
                _CUMULATIVE_STATS[k] += _STATS[k]
                _STATS[k] = 0
            if v14_installed:
                self.pop_pypto_stats()
        return rec
