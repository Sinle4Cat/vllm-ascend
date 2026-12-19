#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""vLLM-Ascend 0.30.0 worker integrating infer-ops GDN and non-GDN fused kernels.

Supports:
- Qwen3.6-27B-W8A8 TP4 + DSpark=5 (mixed W8A8/BF16 linear_attn: dual-output
  y_int8 + y_scale + y_bf16 fused P2P AR+RMSNorm+Quant feeds W8A8 in_proj_qkv/z
  and unquantized BF16 in_proj_ba in a single kernel launch, plus MegaGdnFullDecode
  zero-copy FRACTAL_NZ fusion and DSpark Phase-2 UpdatableGraph ACLGraph)
- Qwen3.8-27B-W8A8 TP4 + DSpark=5/7 (fully quantized W8A8 linear_attn)

Requires the ``infer-ops`` wheel from https://github.com/NAIE-lab/infer-ops.
"""

from __future__ import annotations

import atexit
from collections import Counter
import copy
import logging
import os
import sys
import types
from typing import Any

import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.worker.worker import NPUWorker

logger = logging.getLogger(__name__)

_INFER_OPS_MODULES: dict[str, Any] | None = None


def _require_infer_ops() -> dict[str, Any]:
    """Lazily import infer_ops modules so vllm_ascend works even when infer_ops is absent."""
    global _INFER_OPS_MODULES
    if _INFER_OPS_MODULES is not None:
        return _INFER_OPS_MODULES
    try:
        from infer_ops._bootstrap import (  # type: ignore[import-not-found]
            bootstrap_opp_env,
            get_opapi_lib_path,
            get_opp_vendor_dir,
        )
        from infer_ops.ops import comm_norm as comm_norm_ops  # type: ignore[import-not-found]
        from infer_ops.ops import dspark as dspark_ops  # type: ignore[import-not-found]
        from infer_ops.ops import gdn as gdn_ops  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "infer_ops is required for QwenFusedAscendWorker. "
            "Install the infer-ops wheel from https://github.com/NAIE-lab/infer-ops."
        ) from exc

    try:
        from infer_ops.ops import fusion as fusion_ops  # type: ignore[import-not-found]
    except ImportError:
        fusion_ops = None
    try:
        from infer_ops.ops import quant as quant_ops  # type: ignore[import-not-found]
    except ImportError:
        quant_ops = None

    _INFER_OPS_MODULES = {
        "bootstrap_opp_env": bootstrap_opp_env,
        "get_opapi_lib_path": get_opapi_lib_path,
        "get_opp_vendor_dir": get_opp_vendor_dir,
        "comm_norm": comm_norm_ops,
        "dspark": dspark_ops,
        "fusion": fusion_ops,
        "gdn": gdn_ops,
        "quant": quant_ops,
    }
    return _INFER_OPS_MODULES


_ATTENTION_OP_CACHE: tuple[bool, Any] | None = None


def _get_split_qkv_rmsnorm_rope():
    """Lazily resolve ``infer_ops.ops.attention.split_qkv_rmsnorm_rope`` on demand."""
    global _ATTENTION_OP_CACHE
    if _ATTENTION_OP_CACHE is not None:
        return _ATTENTION_OP_CACHE[1]
    mods = _INFER_OPS_MODULES
    if isinstance(mods, dict) and "attention" in mods:
        fn = getattr(mods["attention"], "split_qkv_rmsnorm_rope", None)
        return fn if callable(fn) else None
    try:
        from infer_ops.ops import attention as attention_ops  # type: ignore[import-not-found]
    except ImportError:
        _ATTENTION_OP_CACHE = (True, None)
        return None
    fn = getattr(attention_ops, "split_qkv_rmsnorm_rope", None)
    resolved = fn if callable(fn) else None
    _ATTENTION_OP_CACHE = (True, resolved)
    return resolved


def install_xllm_ops_shim(force: bool = True) -> types.ModuleType:
    """Register ``infer_ops.ops.gdn`` as ``xllm_ops`` in ``sys.modules``."""
    if not force and "xllm_ops" in sys.modules:
        return sys.modules["xllm_ops"]
    gdn_ops = _require_infer_ops()["gdn"]
    mod = types.ModuleType("xllm_ops")
    mod.__doc__ = "Compatibility alias forwarding vllm-ascend MegaGDN calls to infer_ops.ops.gdn."
    mod.__package__ = "xllm_ops"
    mod._is_infer_ops_shim = True
    for attr in (
        "CALLS",
        "FULL_DECODE_ZEROES_PADDING",
        "MODE",
        "get_neg_one_i32",
        "get_stats",
        "initialize",
        "is_available",
        "mega_gdn_paged_decode",
        "mega_gdn_paged_prefill",
        "prepare_device",
        "provider_info",
        "reset_stats",
    ):
        if hasattr(gdn_ops, attr):
            setattr(mod, attr, getattr(gdn_ops, attr))
    sys.modules["xllm_ops"] = mod
    va_gdn = sys.modules.get("vllm_ascend.ops.gdn")
    if va_gdn is not None:
        getter = getattr(va_gdn, "_get_xllm_mega_gdn_ops", None)
        if getter is not None and hasattr(getter, "cache_clear"):
            getter.cache_clear()
    return mod


def _has_active_lora(mod) -> bool:
    if mod is None:
        return False
    return (
        hasattr(mod, "punica_wrapper")
        or hasattr(mod, "lora_a_stacked")
        or hasattr(mod, "lora_b_stacked")
        or hasattr(mod, "base_layer")
        or "lora" in type(mod).__name__.lower()
    )


def _is_w8a8_dynamic_linear(mod) -> bool:
    if mod is None or _has_active_lora(mod):
        return False
    qm = getattr(mod, "quant_method", None)
    if qm is None:
        return False
    inner = getattr(qm, "quant_method", qm)
    try:
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
            AscendW8A8DynamicLinearMethod,
        )
    except ImportError:
        return False
    if not isinstance(inner, AscendW8A8DynamicLinearMethod):
        return False
    # Reject subclasses that override apply() (e.g., FP8 dynamic) or use non-int8 activations.
    if type(inner).apply is not AscendW8A8DynamicLinearMethod.apply:
        return False
    return getattr(inner, "act_quant_type", None) == torch.int8


def _is_unquantized_bf16_linear(mod) -> bool:
    """Verify a linear projection is genuinely unquantized BF16 without LoRA or custom transforms."""
    if mod is None or _has_active_lora(mod):
        return False
    custom_op = getattr(mod, "custom_op", None)
    if custom_op is not None and type(custom_op).__name__ != "CustomReplicatedOp":
        return False
    w_param = getattr(mod, "weight", None)
    if w_param is None or w_param.data.ndim != 2 or w_param.data.dtype != torch.bfloat16:
        return False
    for quant_attr in (
        "weight_scale",
        "weight_offset",
        "input_scale",
        "input_offset",
        "deq_scale",
        "quant_bias",
    ):
        if getattr(mod, quant_attr, None) is not None:
            return False
    qm = getattr(mod, "quant_method", None)
    if qm is None:
        return True
    inner = getattr(qm, "quant_method", qm)
    return "unquantized" in type(inner).__name__.lower()


def _unpack_w8a8_weight_kn(w_packed: torch.Tensor) -> torch.Tensor:
    """Invert ``pack_w8a8_weight``: [N//128, K//32, 128, 32] -> dense [K, N] INT8."""
    n_blk, k_blk, m_sz, k_sz = w_packed.shape
    w_nk = w_packed.transpose(1, 2).reshape(n_blk * m_sz, k_blk * k_sz)
    return w_nk.transpose(0, 1).contiguous()


def _get_p2p_ar_config(fused_mod) -> tuple[int, int]:
    """Return ``(max_p2p_tokens, ar_ring_bytes_per_peer)`` matching the loaded kernel."""
    cfg_fn = getattr(fused_mod, "get_p2p_ar_config", None)
    if callable(cfg_fn):
        cfg = cfg_fn()
        kernel_max_t = int(cfg.get("max_tokens", 160))
        ring_bytes = int(cfg.get("ring_bytes_per_peer", 3956736))
    else:
        kernel_max_t = int(getattr(fused_mod, "P2P_AR_MAX_TOKENS", 160))
        ring_bytes = int(getattr(fused_mod, "P2P_AR_RING_BYTES_PER_PEER", 3956736))

    env_max_t = os.environ.get("INFER_OPS_MAX_P2P_TOKENS")
    if env_max_t is not None and env_max_t.strip():
        max_t = min(max(1, int(env_max_t.strip())), kernel_max_t)
    else:
        max_t = kernel_max_t
    return max_t, ring_bytes


def _compute_shmem_heap_bytes(tp_size: int, ar_ring_bytes_per_peer: int, enable_ag: bool) -> int:
    """Compute a tight 32 MiB-aligned symmetric heap covering AR, Markov, and optional AG rings."""
    peers = max(1, tp_size - 1)
    if ar_ring_bytes_per_peer <= 3956736:
        return (96 if enable_ag else 32) * 1024 * 1024
    ag_bytes = 16785408 if enable_ag else 0
    needed = peers * (ar_ring_bytes_per_peer + 4096 + ag_bytes) + 16 * 1024 * 1024
    gran = 32 * 1024 * 1024
    return ((needed + gran - 1) // gran) * gran


def _get_dspark_max_batch(dspark_mod) -> int:
    """Return max batch supported by a single ``dspark_markov_decode`` launch."""
    fn = getattr(dspark_mod, "get_max_markov_batch", None)
    if callable(fn):
        kernel_max_b = int(fn())
    else:
        kernel_max_b = int(getattr(dspark_mod, "MAX_MARKOV_BATCH", 32))
    hard_cap = max(1, min(64, kernel_max_b))
    env_max_b = os.environ.get("INFER_OPS_DSPARK_MAX_BATCH")
    if env_max_b is not None and env_max_b.strip():
        return max(1, min(hard_cap, int(env_max_b.strip())))
    return hard_cap


def _has_fused_ext_attr(fused_mod, attr: str, provider_key: str | None = None) -> bool:
    ext = getattr(fused_mod, "_EXT", None)
    if ext is None or not hasattr(ext, attr):
        return False
    if provider_key is not None:
        pinfo_fn = getattr(fused_mod, "provider_info", None)
        if callable(pinfo_fn):
            pinfo = pinfo_fn()
            if isinstance(pinfo, dict) and provider_key in pinfo:
                return bool(pinfo[provider_key])
    return True


class _InferOpsFusedRuntime:
    """Per-rank singleton managing ACLSHMEM symmetric rings, custom ops, and route counters."""

    def __init__(self) -> None:
        self.initialized = False
        self.shmem_ready = False
        self.tp_rank = 0
        self.tp_size = 1
        self.ar_ipc: torch.Tensor | None = None
        self.ar_gen: torch.Tensor | None = None
        self.ag_ipc: torch.Tensor | None = None
        self.ag_gen: torch.Tensor | None = None
        self.markov_ipc: torch.Tensor | None = None
        self.markov_gen: torch.Tensor | None = None
        self.enable_ag = False
        self.max_p2p_tokens = 160
        self.ar_ring_bytes_per_peer = 3956736
        self.ag_ring_bytes_per_peer = 16785408
        self.max_p2p_ag_elems = 4194304
        self.has_split_qkv_rmsnorm_rope = False
        self.has_swiglu_dynamic_quant = False
        self.has_gated_attn_dynamic_quant = False
        self.has_w8a8_quant_matmul = False
        self.has_dspark_ctx_kv_scatter = False
        self.gdn_empty_out = False
        self.hits: Counter[str] = Counter()
        self.capture_hits: Counter[str] = Counter()
        self.ops_registered = False
        self._mods: dict[str, Any] | None = None

    def init(self, opapi_lib: str | None = None, enable_ag: bool = False) -> None:
        if self.initialized:
            return
        from vllm.distributed import get_tp_group

        mods = _require_infer_ops()
        self._mods = mods
        fused = mods["comm_norm"]
        fusion = mods.get("fusion")
        quant = mods.get("quant")

        tp = get_tp_group()
        self.tp_rank = tp.rank_in_group
        self.tp_size = tp.world_size
        self.enable_ag = enable_ag and (self.tp_size > 1)

        fused.initialize_fused(opapi_lib)
        self.max_p2p_tokens, self.ar_ring_bytes_per_peer = _get_p2p_ar_config(fused)
        self.ag_ring_bytes_per_peer = int(getattr(fused, "P2P_AG_RING_BYTES_PER_PEER", 16785408))
        self.max_p2p_ag_elems = 67108864 if hasattr(fused, "P2P_AG_RING_BYTES_PER_PEER") else 4194304
        self.has_split_qkv_rmsnorm_rope = _get_split_qkv_rmsnorm_rope() is not None
        self.has_swiglu_dynamic_quant = (
            fusion is not None
            and hasattr(fusion, "swiglu_dynamic_quant")
            and _has_fused_ext_attr(fused, "swiglu_dynamic_quant", "swiglu_dynamic_quant")
        )
        self.has_gated_attn_dynamic_quant = (
            fusion is not None
            and hasattr(fusion, "gated_attn_dynamic_quant")
            and _has_fused_ext_attr(fused, "gated_attn_dynamic_quant", "gated_attn_dynamic_quant")
        )
        self.has_w8a8_quant_matmul = (
            quant is not None
            and hasattr(quant, "w8a8_quant_matmul")
            and hasattr(quant, "pack_w8a8_weight")
            and _has_fused_ext_attr(fused, "w8a8_quant_matmul", "w8a8_quant_matmul")
        )
        dspark_mod = mods["dspark"]
        self.has_dspark_ctx_kv_scatter = (
            hasattr(dspark_mod, "dspark_context_kv_norm_rope_scatter")
            and hasattr(dspark_mod, "pack_kv_cache_ptrs")
            and _has_fused_ext_attr(
                fused,
                "dspark_context_kv_norm_rope_scatter",
                "dspark_context_kv_norm_rope_scatter",
            )
        )
        provider_zeroes_padding = bool(getattr(mods["gdn"], "FULL_DECODE_ZEROES_PADDING", False))
        env_gdn_empty = os.environ.get("INFER_OPS_GDN_EMPTY_OUT")
        if env_gdn_empty is not None and env_gdn_empty.strip():
            # Environment toggle may disable empty-out optimization, never override provider safety.
            self.gdn_empty_out = provider_zeroes_padding and (env_gdn_empty.strip() == "1")
        else:
            self.gdn_empty_out = provider_zeroes_padding

        if self.tp_size > 1 and fused.has_shmem():
            dev_idx = int(torch.npu.current_device())
            device = torch.device(f"npu:{dev_idx}")
            fused.ensure_acl_device(dev_idx)

            uid_box = [fused.get_shmem_unique_id() if self.tp_rank == 0 else b""]
            src_rank = (
                int(dist.get_global_rank(tp.cpu_group, 0))
                if (tp.cpu_group is not None and hasattr(dist, "get_global_rank"))
                else 0
            )
            dist.broadcast_object_list(uid_box, src=src_rank, group=tp.cpu_group)

            heap_bytes = _compute_shmem_heap_bytes(
                self.tp_size, self.ar_ring_bytes_per_peer, self.enable_ag
            )
            fused.init_shmem(self.tp_rank, self.tp_size, heap_bytes, uid_box[0])
            atexit.register(fused.finalize_shmem)

            # Shared ring for P2P AR+RMSNorm and P2P AR+RMSNorm+Quant
            self.ar_ipc = fused.alloc_shmem_uint8(
                (self.tp_size - 1) * self.ar_ring_bytes_per_peer, dev_idx
            )
            self.ar_gen = torch.zeros((48 * 8,), dtype=torch.int64, device=device)
            # Dedicated tiny ring for DSpark TP-sharded Markov top-1 P2P exchange: (tp_size-1) * 4096 B
            self.markov_ipc = fused.alloc_shmem_uint8((self.tp_size - 1) * 4096, dev_idx)
            self.markov_gen = torch.zeros((8,), dtype=torch.int64, device=device)

            if self.enable_ag:
                self.ag_ipc = fused.alloc_shmem_uint8(
                    (self.tp_size - 1) * self.ag_ring_bytes_per_peer, dev_idx
                )
                self.ag_gen = torch.zeros((128 * 8,), dtype=torch.int64, device=device)

            fused.shmem_barrier_all()
            self.shmem_ready = True

        self.initialized = True
        self._register_ops()

    def _record(self, key: str) -> None:
        self.hits[key] += 1
        if torch.npu.is_current_stream_capturing():
            self.capture_hits[key] += 1

    def _register_ops(self) -> None:
        if self.ops_registered:
            return
        from vllm.distributed import tensor_model_parallel_all_gather, tensor_model_parallel_all_reduce
        from vllm.utils.torch_utils import direct_register_custom_op

        assert self._mods is not None
        rt = self
        fused = self._mods["comm_norm"]
        dspark = self._mods["dspark"]
        fusion = self._mods.get("fusion")
        gdn = self._mods["gdn"]
        quant = self._mods.get("quant")

        # Op 1: P2P AllReduce + Add + RMSNorm (BF16 output; gamma_offset=1.0 target / 0.0 DSpark)
        def p2p_ar_rmsnorm_impl(
            x: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            eps: float,
            gamma_offset: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            num_tokens = x.numel() // x.shape[-1]
            if rt.shmem_ready and 1 <= num_tokens <= rt.max_p2p_tokens and x.shape[-1] == 5120:
                rt._record("p2p_ar_rmsnorm_dspark" if gamma_offset == 0.0 else "p2p_ar_rmsnorm")
                return fused.p2p_ar_rmsnorm(x, residual, gamma, rt.ar_ipc, rt.ar_gen, eps, gamma_offset)
            rt._record("fallback_ar_rmsnorm_dspark" if gamma_offset == 0.0 else "fallback_ar_rmsnorm")
            x_ar = tensor_model_parallel_all_reduce(x) if rt.tp_size > 1 else x
            weight = (gamma + gamma_offset) if gamma_offset != 0.0 else gamma
            y, _, r_out = torch_npu.npu_add_rms_norm(x_ar, residual, weight, eps)
            return y, r_out

        def p2p_ar_rmsnorm_fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            eps: float,
            gamma_offset: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(x)

        direct_register_custom_op(
            op_name="infer_ops_p2p_ar_rmsnorm",
            op_func=p2p_ar_rmsnorm_impl,
            fake_impl=p2p_ar_rmsnorm_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 2a: P2P AllReduce + Add + GemmaRMSNorm + DynamicQuant (Key 1/3: INT8 + FP32 scale + residual)
        def p2p_ar_rmsnorm_quant_impl(
            x: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            eps: float,
            gamma_offset: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            num_tokens = x.numel() // x.shape[-1]
            if rt.shmem_ready and 1 <= num_tokens <= rt.max_p2p_tokens and x.shape[-1] == 5120:
                rt._record("p2p_ar_rmsnorm_quant")
                return fused.p2p_ar_rmsnorm_quant(x, residual, gamma, rt.ar_ipc, rt.ar_gen, eps, gamma_offset)
            x_ar = tensor_model_parallel_all_reduce(x) if rt.tp_size > 1 else x
            if x.shape[-1] == 5120 and num_tokens >= 1:
                rt._record("prefill_gamma_rmsnorm_quant")
                return fused.gamma_add_rmsnorm_quant(x_ar, residual, gamma, eps, gamma_offset)
            rt._record("fallback_ar_rmsnorm_quant")
            weight = (gamma + gamma_offset) if gamma_offset != 0.0 else gamma
            y, _, r_out = torch_npu.npu_add_rms_norm(x_ar, residual, weight, eps)
            yi8, ysc = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
            return yi8, ysc, r_out

        def p2p_ar_rmsnorm_quant_fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            eps: float,
            gamma_offset: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            num_tokens = x.numel() // x.shape[-1]
            return (
                torch.empty(x.shape, dtype=torch.int8, device=x.device),
                torch.empty((num_tokens,), dtype=torch.float32, device=x.device),
                torch.empty_like(x),
            )

        direct_register_custom_op(
            op_name="infer_ops_p2p_ar_rmsnorm_quant",
            op_func=p2p_ar_rmsnorm_quant_impl,
            fake_impl=p2p_ar_rmsnorm_quant_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 2b: Dual-output P2P AllReduce + Add + GemmaRMSNorm + DynamicQuant (Key 2: INT8 + scale + residual + BF16)
        def p2p_ar_rmsnorm_quant_dual_impl(
            x: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            eps: float,
            gamma_offset: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            num_tokens = x.numel() // x.shape[-1]
            if rt.shmem_ready and 1 <= num_tokens <= rt.max_p2p_tokens and x.shape[-1] == 5120:
                rt._record("p2p_ar_rmsnorm_quant_dual")
                return fused.p2p_ar_rmsnorm_quant_dual(
                    x, residual, gamma, rt.ar_ipc, rt.ar_gen, eps, gamma_offset
                )
            x_ar = tensor_model_parallel_all_reduce(x) if rt.tp_size > 1 else x
            if x.shape[-1] == 5120 and num_tokens >= 1:
                rt._record("prefill_gamma_rmsnorm_quant_dual")
                return fused.gamma_add_rmsnorm_quant_dual(x_ar, residual, gamma, eps, gamma_offset)
            rt._record("fallback_ar_rmsnorm_quant_dual")
            weight = (gamma + gamma_offset) if gamma_offset != 0.0 else gamma
            y, _, r_out = torch_npu.npu_add_rms_norm(x_ar, residual, weight, eps)
            yi8, ysc = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
            return yi8, ysc, r_out, y

        def p2p_ar_rmsnorm_quant_dual_fake(
            x: torch.Tensor,
            residual: torch.Tensor,
            gamma: torch.Tensor,
            eps: float,
            gamma_offset: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            num_tokens = x.numel() // x.shape[-1]
            return (
                torch.empty(x.shape, dtype=torch.int8, device=x.device),
                torch.empty((num_tokens,), dtype=torch.float32, device=x.device),
                torch.empty_like(x),
                torch.empty_like(x),
            )

        direct_register_custom_op(
            op_name="infer_ops_p2p_ar_rmsnorm_quant_dual",
            op_func=p2p_ar_rmsnorm_quant_dual_impl,
            fake_impl=p2p_ar_rmsnorm_quant_dual_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 3: Split QKV + Interleaved Gate + GemmaRMSNorm + Partial RoPE
        def split_qkv_rope_impl(
            qkvg: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            eps: float,
            num_q_heads: int,
            num_kv_heads: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            fn = _get_split_qkv_rmsnorm_rope()
            if fn is None:
                raise RuntimeError("infer_ops.ops.attention.split_qkv_rmsnorm_rope is unavailable")
            rt._record("split_qkv_rmsnorm_rope")
            return fn(
                qkvg, q_weight, k_weight, cos_sin_cache, positions, eps, num_q_heads, num_kv_heads
            )

        def split_qkv_rope_fake(
            qkvg: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            eps: float,
            num_q_heads: int,
            num_kv_heads: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            num_tokens = qkvg.shape[0]
            return (
                torch.empty((num_tokens, num_q_heads * 256), dtype=qkvg.dtype, device=qkvg.device),
                torch.empty((num_tokens, num_kv_heads * 256), dtype=qkvg.dtype, device=qkvg.device),
                torch.empty((num_tokens, num_kv_heads * 256), dtype=qkvg.dtype, device=qkvg.device),
                torch.empty((num_tokens, num_q_heads * 256), dtype=qkvg.dtype, device=qkvg.device),
            )

        direct_register_custom_op(
            op_name="infer_ops_split_qkv_rmsnorm_rope",
            op_func=split_qkv_rope_impl,
            fake_impl=split_qkv_rope_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 4: Optional P2P AllGather Dim1 (disabled by default on TP4 DSpark)
        def p2p_ag_dim1_impl(x: torch.Tensor, world_size: int) -> torch.Tensor:
            num_tokens, cols = x.shape[0], x.shape[1]
            if (
                rt.enable_ag
                and rt.ag_ipc is not None
                and 1 <= num_tokens
                and num_tokens * cols <= rt.max_p2p_ag_elems
                and (cols % 16) == 0
            ):
                rt._record("p2p_allgather_dim1")
                return fused.p2p_allgather_dim1(x, rt.ag_ipc, rt.ag_gen, world_size)
            rt._record("fallback_allgather_dim1")
            return tensor_model_parallel_all_gather(x, dim=-1)

        def p2p_ag_dim1_fake(x: torch.Tensor, world_size: int) -> torch.Tensor:
            return torch.empty((x.shape[0], x.shape[1] * world_size), dtype=x.dtype, device=x.device)

        direct_register_custom_op(
            op_name="infer_ops_p2p_allgather_dim1",
            op_func=p2p_ag_dim1_impl,
            fake_impl=p2p_ag_dim1_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 5: DSpark Split QKV + QK-RMSNorm + Full-128 NeoX RoPE
        def dspark_split_qkv_rope_impl(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            eps: float,
            num_q_heads: int,
            num_kv_heads: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rt._record("dspark_split_qkv_rmsnorm_rope")
            return dspark.dspark_split_qkv_rmsnorm_rope(
                qkv, q_weight, k_weight, cos_sin_cache, positions, eps, num_q_heads, num_kv_heads
            )

        def dspark_split_qkv_rope_fake(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            cos_sin_cache: torch.Tensor,
            positions: torch.Tensor,
            eps: float,
            num_q_heads: int,
            num_kv_heads: int,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            num_tokens = qkv.shape[0]
            return (
                torch.empty((num_tokens, num_q_heads * 128), dtype=qkv.dtype, device=qkv.device),
                torch.empty((num_tokens, num_kv_heads * 128), dtype=qkv.dtype, device=qkv.device),
                torch.empty((num_tokens, num_kv_heads * 128), dtype=qkv.dtype, device=qkv.device),
            )

        direct_register_custom_op(
            op_name="infer_ops_dspark_split_qkv_rmsnorm_rope",
            op_func=dspark_split_qkv_rope_impl,
            fake_impl=dspark_split_qkv_rope_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 6: Fused GDN in_proj (W8A8 qkv + W8A8 z + BF16 ba) + MegaGdnMtpDecode (CV-MIX)
        gdn_deps: tuple[Any, ...] | None = None

        def mega_gdn_full_decode_impl(
            x_int8: torch.Tensor,
            x_scale: torch.Tensor,
            x_bf16: torch.Tensor,
            core_attn_out: torch.Tensor,
            layer_name: str,
        ) -> None:
            nonlocal gdn_deps
            if gdn_deps is None:
                from vllm.forward_context import get_forward_context
                from vllm_ascend.attention.utils import (
                    maybe_save_kv_layer_to_connector,
                    wait_for_kv_layer_from_connector,
                )
                from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
                    record_attention_compute_start,
                )
                from vllm_ascend.ops import gdn as vllm_gdn_mod
                from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

                gdn_deps = (
                    get_forward_context,
                    maybe_save_kv_layer_to_connector,
                    wait_for_kv_layer_from_connector,
                    record_attention_compute_start,
                    vllm_gdn_mod,
                    PreparedLinearInput,
                )
            (
                get_forward_context,
                maybe_save_kv_layer_to_connector,
                wait_for_kv_layer_from_connector,
                record_attention_compute_start,
                vllm_gdn_mod,
                PreparedLinearInput,
            ) = gdn_deps
            fwd_ctx = get_forward_context()
            layer = fwd_ctx.no_compile_layers[layer_name]
            attn_metadata = fwd_ctx.attn_metadata
            if attn_metadata is None:
                # V1 profile run: pre-allocate persistent GDN workspaces before KV sizing
                conv_dim = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
                gdn.prepare_device(
                    core_attn_out.device,
                    conv_dim=conv_dim,
                    nv=core_attn_out.shape[1],
                )
                core_attn_out.zero_()
                return

            wait_for_kv_layer_from_connector(layer_name)
            record_attention_compute_start()

            metadata = attn_metadata[layer_name] if isinstance(attn_metadata, dict) else attn_metadata
            if metadata is None:
                core_attn_out.zero_()
                maybe_save_kv_layer_to_connector("", [])
                return

            mega = getattr(metadata, "mega_gdn_metadata", None)
            rows = int(getattr(metadata, "num_actual_tokens", 0))
            if rows <= 0:
                core_attn_out.zero_()
                maybe_save_kv_layer_to_connector("", [])
                return

            num_prefills = int(getattr(metadata, "num_prefills", 0))
            num_decodes = int(getattr(metadata, "num_decodes", 0))
            has_spec = mega is not None and getattr(mega, "spec_pages", None) is not None
            is_pure_spec = has_spec and num_prefills == 0 and num_decodes == 0
            is_pure_decode = (
                (not has_spec)
                and num_decodes > 0
                and num_prefills == 0
                and mega is not None
                and getattr(mega, "decode_pages", None) is not None
            )
            kv_cache = getattr(layer, "kv_cache", None)

            if (is_pure_spec or is_pure_decode) and rows <= 1024 and kv_cache is not None and len(kv_cache) >= 2:
                pages = mega.spec_pages if is_pure_spec else mega.decode_pages
                starts = mega.spec_query_start_loc if is_pure_spec else mega.decode_query_start_loc
                accepted = mega.spec_num_accepted_tokens if is_pure_spec else None
                if pages.shape[0] <= 64 and pages.shape[1] <= 17:
                    conv_state, ssm_state = kv_cache[0], kv_cache[1]
                    global_null = conv_state.stride(0) != conv_state.size(1) * conv_state.size(2)
                    base_conv = getattr(layer.conv1d, "base_layer", layer.conv1d)
                    params = getattr(base_conv, "_parameters", None)
                    conv_w = params.get("ascend_conv1d_weight") if isinstance(params, dict) else None
                    if conv_w is None:
                        conv_w = vllm_gdn_mod._get_packed_conv_weights(layer)
                    dt_bias_f32, norm_w, a_log_f32 = vllm_gdn_mod._prepare_mega_gdn_params(layer)
                    x_sc_1d = x_scale if x_scale.ndim == 1 else x_scale.reshape(-1)
                    if (
                        rows > core_attn_out.size(0)
                        or rows > x_int8.size(0)
                        or rows > x_sc_1d.numel()
                        or rows > x_bf16.size(0)
                    ):
                        raise ValueError(
                            f"MegaGdnFullDecode rows={rows} exceeds input/output leading dim "
                            f"(out={core_attn_out.size(0)}, x_i8={x_int8.size(0)}, "
                            f"x_sc={x_sc_1d.numel()}, x_bf16={x_bf16.size(0)})"
                        )
                    if (
                        rows == core_attn_out.size(0)
                        and x_int8.size(0) == rows
                        and x_sc_1d.numel() == rows
                        and x_bf16.size(0) == rows
                    ):
                        x_i8_in, x_sc_in, x_bf_in, out_in = x_int8, x_sc_1d, x_bf16, core_attn_out
                    else:
                        x_i8_in = x_int8[:rows]
                        x_sc_in = x_sc_1d[:rows]
                        x_bf_in = x_bf16[:rows]
                        out_in = core_attn_out[:rows]
                    gdn.mega_gdn_full_decode(
                        x_i8_in,
                        x_sc_in,
                        x_bf_in,
                        layer._infer_ops_w_qkv_nz,
                        layer._infer_ops_sc_qkv_f32,
                        layer._infer_ops_w_z_nz,
                        layer._infer_ops_sc_z_f32,
                        layer._infer_ops_w_ba_nd,
                        conv_w,
                        conv_state,
                        a_log_f32,
                        dt_bias_f32,
                        ssm_state,
                        pages,
                        starts,
                        accepted,
                        norm_w,
                        global_null,
                        out=out_in,
                        ba_mode=0,
                    )
                    if rows < core_attn_out.size(0):
                        core_attn_out[rows:].zero_()
                    rt._record("mega_gdn_full_decode_spec" if is_pure_spec else "mega_gdn_full_decode_q1")
                    maybe_save_kv_layer_to_connector("", [])
                    return

            # Fallback for Prefill / Mixed Batch / oversize B>64: exact in_proj + _forward_core_mega_gdn
            rt._record("mega_gdn_full_decode_fallback")
            x_prep = PreparedLinearInput(x_int8, x_scale, x_bf16.dtype)
            if hasattr(layer, "in_proj_qkv"):
                mixed_qkv, _ = layer.in_proj_qkv(x_prep)
                z, _ = layer.in_proj_z(x_prep)
            else:
                mixed_qkvz, _ = layer.in_proj_qkvz(x_prep)
                qkv_size = (layer.key_dim * 2 + layer.value_dim) // layer.tp_size
                z_size = layer.value_dim // layer.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
            ba, _ = layer.in_proj_ba(x_bf16)
            z_3d = z.reshape(z.size(0), z.shape[-1] // layer.head_v_dim, layer.head_v_dim)
            b, a = layer._split_ba_for_tp(ba)
            b = b.contiguous()
            a = a.contiguous()
            if mega is not None:
                core_attn_out.copy_(z_3d)
                vllm_gdn_mod._forward_core_mega_gdn(layer, mixed_qkv, b, a, core_attn_out, metadata, mega)
            else:
                core_attn_out.zero_()
                layer._forward_core(mixed_qkv, b, a, core_attn_out)
                normed = layer.norm(
                    core_attn_out.reshape(-1, layer.head_v_dim),
                    z_3d.reshape(-1, layer.head_v_dim),
                )
                core_attn_out.copy_(normed.reshape_as(core_attn_out))

        def mega_gdn_full_decode_fake(
            x_int8: torch.Tensor,
            x_scale: torch.Tensor,
            x_bf16: torch.Tensor,
            core_attn_out: torch.Tensor,
            layer_name: str,
        ) -> None:
            return None

        direct_register_custom_op(
            op_name="infer_ops_mega_gdn_full_decode",
            op_func=mega_gdn_full_decode_impl,
            fake_impl=mega_gdn_full_decode_fake,
            mutates_args=["core_attn_out"],
            dispatch_key="PrivateUse1",
        )

        # Op 7: Seam A - Fused SwiGLU + Per-Token DynamicQuant (MLP gate_up -> down_proj)
        def swiglu_dynamic_quant_impl(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            last_dim = gate_up.shape[-1]
            if (
                rt.has_swiglu_dynamic_quant
                and fusion is not None
                and gate_up.dtype == torch.bfloat16
                and gate_up.ndim >= 2
                and gate_up.numel() > 0
                and last_dim >= 128
                and (last_dim % 128) == 0
            ):
                rt._record("swiglu_dynamic_quant")
                if not gate_up.is_contiguous():
                    gate_up = gate_up.contiguous()
                return fusion.swiglu_dynamic_quant(gate_up)
            rt._record("fallback_swiglu_dynamic_quant")
            act = torch_npu.npu_swiglu(gate_up, dim=-1)
            q_out, sc_out = torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
            return q_out, sc_out.reshape(-1)

        def swiglu_dynamic_quant_fake(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out_shape = tuple(gate_up.shape[:-1]) + (gate_up.shape[-1] // 2,)
            num_tokens = gate_up.numel() // gate_up.shape[-1]
            return (
                torch.empty(out_shape, dtype=torch.int8, device=gate_up.device),
                torch.empty((num_tokens,), dtype=torch.float32, device=gate_up.device),
            )

        direct_register_custom_op(
            op_name="infer_ops_swiglu_dynamic_quant",
            op_func=swiglu_dynamic_quant_impl,
            fake_impl=swiglu_dynamic_quant_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 8: Seam B - Fused Gated Attention (attn_out * sigmoid(gate)) + Per-Token DynamicQuant
        def gated_attn_dynamic_quant_impl(
            attn_out: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            last_dim = attn_out.shape[-1]
            if attn_out.numel() != gate.numel() or gate.shape[-1] != last_dim:
                raise ValueError(
                    f"gated_attn_dynamic_quant shape mismatch: attn_out={tuple(attn_out.shape)}, "
                    f"gate={tuple(gate.shape)}"
                )
            if (
                rt.has_gated_attn_dynamic_quant
                and fusion is not None
                and attn_out.dtype == torch.bfloat16
                and gate.dtype == torch.bfloat16
                and attn_out.ndim >= 2
                and attn_out.numel() > 0
                and last_dim >= 64
                and (last_dim % 64) == 0
            ):
                rt._record("gated_attn_dynamic_quant")
                if not attn_out.is_contiguous():
                    attn_out = attn_out.contiguous()
                if not gate.is_contiguous():
                    gate = gate.contiguous()
                return fusion.gated_attn_dynamic_quant(attn_out, gate)
            rt._record("fallback_gated_attn_dynamic_quant")
            gate_aligned = gate if gate.shape == attn_out.shape else gate.reshape(attn_out.shape)
            gated = attn_out * torch.sigmoid(gate_aligned)
            q_out, sc_out = torch_npu.npu_dynamic_quant(gated, dst_type=torch.int8)
            return q_out, sc_out.reshape(-1)

        def gated_attn_dynamic_quant_fake(
            attn_out: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            num_tokens = attn_out.numel() // attn_out.shape[-1]
            return (
                torch.empty_like(attn_out, dtype=torch.int8),
                torch.empty((num_tokens,), dtype=torch.float32, device=attn_out.device),
            )

        direct_register_custom_op(
            op_name="infer_ops_gated_attn_dynamic_quant",
            op_func=gated_attn_dynamic_quant_impl,
            fake_impl=gated_attn_dynamic_quant_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 9a: Seam E - Packed W8A8 QuantMatmul (all-M in-place mode, zero extra HBM)
        def w8a8_quant_matmul_impl(
            x_i8: torch.Tensor,
            packed_weight: torch.Tensor,
            weight_scale_bf16: torch.Tensor,
            pertoken_scale: torch.Tensor,
        ) -> torch.Tensor:
            if x_i8.shape[0] == 0:
                return torch.empty((0, weight_scale_bf16.shape[0]), dtype=torch.bfloat16, device=x_i8.device)
            rt._record("w8a8_quant_matmul")
            if not x_i8.is_contiguous():
                x_i8 = x_i8.contiguous()
            if not pertoken_scale.is_contiguous():
                pertoken_scale = pertoken_scale.contiguous()
            return quant.w8a8_quant_matmul(x_i8, packed_weight, weight_scale_bf16, pertoken_scale)

        def w8a8_quant_matmul_fake(
            x_i8: torch.Tensor,
            packed_weight: torch.Tensor,
            weight_scale_bf16: torch.Tensor,
            pertoken_scale: torch.Tensor,
        ) -> torch.Tensor:
            return torch.empty((x_i8.shape[0], weight_scale_bf16.shape[0]), dtype=torch.bfloat16, device=x_i8.device)

        direct_register_custom_op(
            op_name="infer_ops_w8a8_quant_matmul",
            op_func=w8a8_quant_matmul_impl,
            fake_impl=w8a8_quant_matmul_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        # Op 9b: Seam E - Packed W8A8 QuantMatmul (hybrid M <= max_m decode / NZ prefill fallback)
        def w8a8_quant_matmul_hybrid_impl(
            x_i8: torch.Tensor,
            packed_weight: torch.Tensor,
            weight_scale_bf16: torch.Tensor,
            pertoken_scale: torch.Tensor,
            w_nz: torch.Tensor,
            w_scale_orig: torch.Tensor,
            max_m: int,
        ) -> torch.Tensor:
            m = int(x_i8.shape[0])
            if m == 0:
                return torch.empty((0, weight_scale_bf16.shape[0]), dtype=torch.bfloat16, device=x_i8.device)
            if 1 <= m <= max_m:
                rt._record("w8a8_quant_matmul")
                if not x_i8.is_contiguous():
                    x_i8 = x_i8.contiguous()
                if not pertoken_scale.is_contiguous():
                    pertoken_scale = pertoken_scale.contiguous()
                return quant.w8a8_quant_matmul(x_i8, packed_weight, weight_scale_bf16, pertoken_scale)
            rt._record("fallback_w8a8_quant_matmul")
            return torch_npu.npu_quant_matmul(
                x_i8,
                w_nz,
                w_scale_orig,
                pertoken_scale=pertoken_scale,
                bias=None,
                output_dtype=torch.bfloat16,
            )

        def w8a8_quant_matmul_hybrid_fake(
            x_i8: torch.Tensor,
            packed_weight: torch.Tensor,
            weight_scale_bf16: torch.Tensor,
            pertoken_scale: torch.Tensor,
            w_nz: torch.Tensor,
            w_scale_orig: torch.Tensor,
            max_m: int,
        ) -> torch.Tensor:
            return torch.empty((x_i8.shape[0], weight_scale_bf16.shape[0]), dtype=torch.bfloat16, device=x_i8.device)

        direct_register_custom_op(
            op_name="infer_ops_w8a8_quant_matmul_hybrid",
            op_func=w8a8_quant_matmul_hybrid_impl,
            fake_impl=w8a8_quant_matmul_hybrid_fake,
            mutates_args=[],
            dispatch_key="PrivateUse1",
        )

        self.ops_registered = True

    def snapshot(self) -> dict[str, Any]:
        mods = self._mods or _require_infer_ops()
        gdn = mods["gdn"]
        fused = mods["comm_norm"]
        ar_err = int(self.ar_gen.view(-1, 8)[:, 1].abs().max().item()) if self.ar_gen is not None else -1
        ag_err = int(self.ag_gen.view(-1, 8)[:, 1].abs().max().item()) if self.ag_gen is not None else 0
        mk_err = int(self.markov_gen[1].abs().item()) if self.markov_gen is not None else 0
        return {
            "tp_rank": self.tp_rank,
            "tp_size": self.tp_size,
            "shmem_ready": self.shmem_ready,
            "enable_ag": self.enable_ag,
            "max_p2p_tokens": self.max_p2p_tokens,
            "ar_ring_bytes_per_peer": self.ar_ring_bytes_per_peer,
            "capabilities": {
                "split_qkv_rmsnorm_rope": self.has_split_qkv_rmsnorm_rope,
                "swiglu_dynamic_quant": self.has_swiglu_dynamic_quant,
                "gated_attn_dynamic_quant": self.has_gated_attn_dynamic_quant,
                "w8a8_quant_matmul": self.has_w8a8_quant_matmul,
                "dspark_ctx_kv_scatter": self.has_dspark_ctx_kv_scatter,
                "gdn_empty_out": self.gdn_empty_out,
            },
            "opp_vendor_dir": str(mods["get_opp_vendor_dir"]()),
            "providers": {
                "gdn": gdn.provider_info(),
                "fused": fused.provider_info() if self.initialized else {},
            },
            "gdn_calls": gdn.get_stats(),
            "hits": dict(self.hits),
            "capture_hits": dict(self.capture_hits),
            "sticky_err": {"ar": ar_err, "ag": ag_err, "markov": mk_err},
        }


_RT = _InferOpsFusedRuntime()
_CLASS_HOOKS_INSTALLED = False


def _install_class_forward_hooks() -> None:
    """Install class-level forward hooks BEFORE model instantiation so
    ``@support_torch_compile`` binds directly to our fused forward methods.
    """
    global _CLASS_HOOKS_INSTALLED
    if _CLASS_HOOKS_INSTALLED:
        return

    from einops import rearrange
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention, DFlashQwen3Model
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm.sequence import IntermediateTensors
    from vllm_ascend.ops import gdn as vllm_gdn_mod
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    # 1. Full-Attention: replace Triton split_qkv_rmsnorm_mrope + optional Seam B gated_attn_dynamic_quant
    orig_attn_forward = Qwen3NextAttention.forward

    def fused_attn_forward(self, positions: torch.Tensor, hidden_states, output: torch.Tensor = None):
        if not getattr(self, "_infer_ops_fused_rope", False):
            if output is not None:
                return orig_attn_forward(self, positions, hidden_states, output)
            return orig_attn_forward(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = torch.ops.vllm.infer_ops_split_qkv_rmsnorm_rope(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.rotary_emb.cos_sin_cache,
            positions,
            float(getattr(self.q_norm, "variance_epsilon", self.config.rms_norm_eps)),
            int(self.num_heads),
            int(self.num_kv_heads),
        )
        attn_output = self.attn(q, k, v)
        if getattr(self, "attn_output_gate", True):
            if getattr(self, "_infer_ops_fused_gated_attn_quant", False):
                q_attn, sc_attn = torch.ops.vllm.infer_ops_gated_attn_dynamic_quant(attn_output, gate)
                out, _ = self.o_proj(PreparedLinearInput(q_attn, sc_attn, attn_output.dtype))
            else:
                attn_output = attn_output * torch.sigmoid(gate)
                out, _ = self.o_proj(attn_output)
        else:
            out, _ = self.o_proj(attn_output)
        if output is not None:
            output[:] = out
        return out

    Qwen3NextAttention.forward = fused_attn_forward

    # 1b. Target MLP (Seam A): fuse SwiGLU + DynamicQuant before W8A8 down_proj
    orig_mlp_forward = Qwen2MoeMLP.forward

    def fused_mlp_forward(self, x):
        if not getattr(self, "_infer_ops_fused_swiglu_quant", False):
            return orig_mlp_forward(self, x)
        gate_up, _ = self.gate_up_proj(x)
        q_act, sc_act = torch.ops.vllm.infer_ops_swiglu_dynamic_quant(gate_up)
        out, _ = self.down_proj(PreparedLinearInput(q_act, sc_act, gate_up.dtype))
        return out

    Qwen2MoeMLP.forward = fused_mlp_forward

    # 1c. Target W8A8 Dynamic Linear (Seam E): route opted-in projections to packed xllm_w8a8_quant_matmul
    orig_w8a8_apply = AscendW8A8DynamicLinearMethod.apply

    def fused_w8a8_apply(self, layer, x, bias=None, tp_rank=0):
        w_packed = getattr(layer, "_infer_ops_w8a8_packed_weight", None)
        if w_packed is None:
            return orig_w8a8_apply(self, layer, x, bias=bias, tp_rank=tp_rank)
        is_inplace = bool(getattr(layer, "_infer_ops_w8a8_inplace", False)) or layer.weight.data.numel() == 0

        # Fast-path non-in-place fallback for plain tensors without redundant dynamic quantization
        if (
            not is_inplace
            and not isinstance(x, PreparedLinearInput)
            and (bias is not None or self.act_quant_type != torch.int8 or x.dtype != torch.bfloat16)
        ):
            return orig_w8a8_apply(self, layer, x, bias=bias, tp_rank=tp_rank)

        if isinstance(x, PreparedLinearInput):
            quantized_x = x.quantized
            assert x.scale is not None
            pertoken_scale = x.scale
            output_dtype = x.output_dtype
        else:
            quantized_x, pertoken_scale = torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)
            output_dtype = x.dtype

        if quantized_x.ndim < 2:
            raise ValueError(f"Expected >=2D quantized activation, got shape={tuple(quantized_x.shape)}")
        orig_leading = tuple(quantized_x.shape[:-1])
        k_dim = int(quantized_x.shape[-1])
        num_tokens = 1
        for d in orig_leading:
            num_tokens *= int(d)
        if pertoken_scale.numel() != num_tokens:
            raise ValueError(
                f"pertoken_scale numel={pertoken_scale.numel()} != activation tokens={num_tokens} "
                f"(x.shape={tuple(quantized_x.shape)}, scale.shape={tuple(pertoken_scale.shape)})"
            )
        q_2d = quantized_x.reshape(num_tokens, k_dim)
        sc_1d = pertoken_scale.reshape(num_tokens)

        if bias is not None or self.act_quant_type != torch.int8 or output_dtype != torch.bfloat16:
            if not is_inplace:
                x_fb = (
                    PreparedLinearInput(q_2d, sc_1d, output_dtype)
                    if isinstance(x, PreparedLinearInput)
                    else x.reshape(num_tokens, k_dim)
                )
                output = orig_w8a8_apply(self, layer, x_fb, bias=bias, tp_rank=tp_rank)
            elif num_tokens == 0:
                output = torch.empty(
                    (0, layer._infer_ops_w8a8_scale_bf16.shape[0]),
                    dtype=output_dtype,
                    device=q_2d.device,
                )
            else:
                # Never delegate to orig_w8a8_apply with an emptied weight; reconstruct dense [K, N].
                w_kn = _unpack_w8a8_weight_kn(w_packed)
                w_scale = layer.weight_scale.data if hasattr(layer, "weight_scale") else layer._infer_ops_w8a8_scale_bf16
                output = torch_npu.npu_quant_matmul(
                    q_2d,
                    w_kn,
                    w_scale,
                    pertoken_scale=sc_1d,
                    bias=bias if self.act_quant_type == torch.int8 else None,
                    output_dtype=output_dtype,
                )
            if len(orig_leading) != 1:
                output = output.reshape(*orig_leading, output.shape[-1])
            return output

        max_m = int(getattr(layer, "_infer_ops_w8a8_max_m", 0))
        if max_m <= 0:
            output = torch.ops.vllm.infer_ops_w8a8_quant_matmul(
                q_2d,
                w_packed,
                layer._infer_ops_w8a8_scale_bf16,
                sc_1d,
            )
        else:
            output = torch.ops.vllm.infer_ops_w8a8_quant_matmul_hybrid(
                q_2d,
                w_packed,
                layer._infer_ops_w8a8_scale_bf16,
                sc_1d,
                layer.weight,
                layer.weight_scale,
                max_m,
            )
        if len(orig_leading) != 1:
            output = output.reshape(*orig_leading, output.shape[-1])
        return output

    AscendW8A8DynamicLinearMethod.apply = fused_w8a8_apply

    # 2. GDN Attention: route PreparedLinearInput to W8A8 projections and exact BF16 to unquantized projections
    orig_gdn_forward = AscendGatedDeltaNetAttention.forward

    def fused_gdn_forward(
        self,
        hidden_states,
        output: torch.Tensor = None,
        *,
        bf16_hidden_states: torch.Tensor | None = None,
    ):
        if not isinstance(hidden_states, PreparedLinearInput):
            return orig_gdn_forward(self, hidden_states, output)

        num_tokens = hidden_states.quantized.size(0)
        if getattr(self, "_infer_ops_full_decode_ready", False) and bf16_hidden_states is not None:
            nv_local = self.num_v_heads // self.tp_size
            # Use torch.empty (eliminating 48x ZerosLike/step) only when MegaGdnFullDecode
            # guarantees zeroing skipped null-block padded rows during ACLGraph replay.
            alloc_fn = torch.empty if _RT.gdn_empty_out else torch.zeros
            core_attn_out = alloc_fn(
                (num_tokens, nv_local, self.head_v_dim),
                dtype=hidden_states.output_dtype,
                device=hidden_states.quantized.device,
            )
            torch.ops.vllm.infer_ops_mega_gdn_full_decode(
                hidden_states.quantized,
                hidden_states.scale,
                bf16_hidden_states,
                core_attn_out,
                self.prefix,
            )
            core_attn_out = core_attn_out.flatten(1)
            out, _ = self.out_proj(core_attn_out)
            if output is not None:
                output[:num_tokens] = out
            return out

        qkv_in = hidden_states if getattr(self, "_infer_ops_qkv_quant", False) else bf16_hidden_states
        z_in = hidden_states if getattr(self, "_infer_ops_z_quant", False) else bf16_hidden_states
        ba_in = hidden_states if getattr(self, "_infer_ops_ba_quant", False) else bf16_hidden_states

        if hasattr(self, "in_proj_qkv"):
            mixed_qkv, _ = self.in_proj_qkv(qkv_in)
            ba, _ = self.in_proj_ba(ba_in)
            z, _ = self.in_proj_z(z_in)
            z = z.reshape(z.size(0), z.shape[-1] // self.head_v_dim, self.head_v_dim)
            b, a = self._split_ba_for_tp(ba)
            b = b.contiguous()
            a = a.contiguous()
        else:
            if not self.gqa_interleaved_layout:
                mixed_qkvz, _ = self.in_proj_qkvz(qkv_in)
                num_tokens = mixed_qkvz.size(0)
                qkv_size = (self.key_dim * 2 + self.value_dim) // self.tp_size
                z_size = self.value_dim // self.tp_size
                mixed_qkv, z = mixed_qkvz.split([qkv_size, z_size], dim=-1)
                z = z.reshape(z.size(0), z.shape[-1] // self.head_v_dim, self.head_v_dim)
                ba, _ = self.in_proj_ba(ba_in)
                b, a = self._split_ba_for_tp(ba)
                b = b.contiguous()
                a = a.contiguous()
            else:
                projected_states_qkvz, _ = self.in_proj_qkvz(qkv_in)
                projected_states_ba, _ = self.in_proj_ba(ba_in)
                num_tokens = projected_states_qkvz.size(0)
                mixed_qkv, z, b, a = vllm_gdn_mod.fused_qkvzba_split_reshape_cat(
                    projected_states_qkvz,
                    projected_states_ba,
                    vllm_gdn_mod.triton.cdiv(self.num_k_heads, self.tp_size),
                    vllm_gdn_mod.triton.cdiv(self.num_v_heads, self.tp_size),
                    self.head_k_dim,
                    self.head_v_dim,
                )

        use_mega_gdn = vllm_gdn_mod._layer_supports_mega_gdn(self)
        if use_mega_gdn:
            core_attn_out = z.contiguous()
        else:
            core_attn_out = torch.zeros(
                (num_tokens, self.num_v_heads // self.tp_size, self.head_v_dim),
                dtype=hidden_states.output_dtype,
                device=hidden_states.quantized.device,
            )

        torch.ops.vllm.qwen_gdn_attention_core(
            mixed_qkv,
            b,
            a,
            core_attn_out,
            self.prefix,
            False,
        )

        if not use_mega_gdn:
            z_shape_og = z.shape
            core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
            z = z.reshape(-1, z.shape[-1])
            core_attn_out = self.norm(core_attn_out, z)
            core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.flatten(1)
        out, _ = self.out_proj(core_attn_out)
        if output is not None:
            output[:num_tokens] = out
        return out

    AscendGatedDeltaNetAttention.forward = fused_gdn_forward
    QwenGatedDeltaNetAttention.forward = fused_gdn_forward

    # 3. Target Qwen3_5Model: fuse all 128 TP4 AllReduce + GemmaRMSNorm (+ 127 DynamicQuant)
    orig_qwen_forward = Qwen3_5Model.forward

    def fused_qwen_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ):
        if not getattr(self, "_infer_ops_fused_ar_norm_quant", False):
            return orig_qwen_forward(self, input_ids, positions, intermediate_tensors, inputs_embeds)

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)

        aux_layers = getattr(self, "aux_hidden_state_layers", ())
        aux_hidden_states: list[torch.Tensor] = []
        if 0 in aux_layers:
            aux_hidden_states.append(hidden_states)

        num_layers = self.end_layer - self.start_layer
        layer0 = self.layers[self.start_layer]
        residual = hidden_states
        h0 = layer0.input_layernorm(hidden_states)
        if getattr(layer0, "_infer_ops_needs_quant", True):
            q_cur, sc_cur = torch_npu.npu_dynamic_quant(h0, dst_type=torch.int8)
        else:
            q_cur, sc_cur = None, None
        bf16_cur: torch.Tensor | None = h0
        act_dtype = residual.dtype

        for offset in range(num_layers):
            layer_idx = self.start_layer + offset
            layer = self.layers[layer_idx]

            if layer.layer_type == "linear_attention":
                if getattr(layer, "_infer_ops_needs_quant", True):
                    x_in = PreparedLinearInput(q_cur, sc_cur, act_dtype)
                    if getattr(layer, "_infer_ops_needs_bf16", False):
                        partial_h = layer.linear_attn(hidden_states=x_in, bf16_hidden_states=bf16_cur)
                    else:
                        partial_h = layer.linear_attn(hidden_states=x_in)
                else:
                    partial_h = layer.linear_attn(hidden_states=bf16_cur)
            else:
                if getattr(layer, "_infer_ops_attn_qkv_quant", True):
                    partial_h = layer.self_attn(
                        hidden_states=PreparedLinearInput(q_cur, sc_cur, act_dtype),
                        positions=positions,
                    )
                else:
                    partial_h = layer.self_attn(hidden_states=bf16_cur, positions=positions)

            # Site A: Attention/GDN out_proj (unreduced) -> P2P AR + Add + GemmaRMSNorm (+ Quant) -> MLP
            if getattr(layer, "_infer_ops_mlp_quant", True):
                q_mlp, sc_mlp, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm_quant(
                    partial_h,
                    residual,
                    layer.post_attention_layernorm.weight,
                    float(layer.post_attention_layernorm.variance_epsilon),
                    1.0,
                )
                partial_h = layer.mlp(PreparedLinearInput(q_mlp, sc_mlp, act_dtype))
            else:
                h_mlp, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm(
                    partial_h,
                    residual,
                    layer.post_attention_layernorm.weight,
                    float(layer.post_attention_layernorm.variance_epsilon),
                    1.0,
                )
                partial_h = layer.mlp(h_mlp)

            # Site B: MLP down_proj (unreduced) -> Next layer input_layernorm (or final model.norm)
            if offset + 1 < num_layers:
                next_layer = self.layers[layer_idx + 1]
                next_needs_quant = getattr(next_layer, "_infer_ops_needs_quant", True)
                next_needs_bf16 = getattr(next_layer, "_infer_ops_needs_bf16", False)
                if next_needs_quant and next_needs_bf16:
                    q_cur, sc_cur, residual, bf16_cur = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm_quant_dual(
                        partial_h,
                        residual,
                        next_layer.input_layernorm.weight,
                        float(next_layer.input_layernorm.variance_epsilon),
                        1.0,
                    )
                elif next_needs_quant:
                    q_cur, sc_cur, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm_quant(
                        partial_h,
                        residual,
                        next_layer.input_layernorm.weight,
                        float(next_layer.input_layernorm.variance_epsilon),
                        1.0,
                    )
                    bf16_cur = None
                else:
                    bf16_cur, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm(
                        partial_h,
                        residual,
                        next_layer.input_layernorm.weight,
                        float(next_layer.input_layernorm.variance_epsilon),
                        1.0,
                    )
                    q_cur, sc_cur = None, None
                if (layer_idx + 1) in aux_layers:
                    aux_hidden_states.append(residual)
            else:
                hidden_states, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm(
                    partial_h,
                    residual,
                    self.norm.weight,
                    float(self.norm.variance_epsilon),
                    1.0,
                )
                if (layer_idx + 1) in aux_layers:
                    aux_hidden_states.append(residual)

        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states

    Qwen3_5Model.forward = fused_qwen_forward

    # 4. DSpark Drafter (DFlashQwen3Model): fuse all 10 TP4 AllReduce + RMSNorm (gamma_offset=0.0)
    orig_dspark_forward = DFlashQwen3Model.forward

    def fused_dspark_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not getattr(self, "_infer_ops_fused_dspark_ar", False):
            return orig_dspark_forward(self, input_ids, positions, input_embeds)

        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)

        num_layers = len(self.layers)
        residual = input_embeds
        hidden_states = self.layers[0].input_layernorm(input_embeds)

        for idx in range(num_layers):
            layer = self.layers[idx]
            partial_h = layer.self_attn(positions=positions, hidden_states=hidden_states)
            hidden_states, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm(
                partial_h,
                residual,
                layer.post_attention_layernorm.weight,
                float(layer.post_attention_layernorm.variance_epsilon),
                0.0,
            )
            partial_h = layer.mlp(hidden_states)
            if idx + 1 < num_layers:
                next_layer = self.layers[idx + 1]
                hidden_states, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm(
                    partial_h,
                    residual,
                    next_layer.input_layernorm.weight,
                    float(next_layer.input_layernorm.variance_epsilon),
                    0.0,
                )
            else:
                hidden_states, residual = torch.ops.vllm.infer_ops_p2p_ar_rmsnorm(
                    partial_h,
                    residual,
                    self.norm.weight,
                    float(self.norm.variance_epsilon),
                    0.0,
                )
        return hidden_states

    DFlashQwen3Model.forward = fused_dspark_forward

    # 5. DSpark Attention: replace split + q_norm + k_norm + rotary_emb with Ascend C op
    orig_dspark_attn_forward = DFlashQwen3Attention.forward

    def fused_dspark_attn_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if not getattr(self, "_infer_ops_dspark_rope", False):
            return orig_dspark_attn_forward(self, positions, hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = torch.ops.vllm.infer_ops_dspark_split_qkv_rmsnorm_rope(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self._infer_ops_rope_cs_bf16,
            positions,
            float(getattr(self.q_norm, "variance_epsilon", 1e-6)),
            int(self.num_heads),
            int(self.num_kv_heads),
        )
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output

    DFlashQwen3Attention.forward = fused_dspark_attn_forward
    _CLASS_HOOKS_INSTALLED = True


def _maybe_enable_w8a8_proj(quant_ops, proj, max_m: int) -> bool:
    """Pack a single W8A8_DYNAMIC linear weight for ``xllm_w8a8_quant_matmul``."""
    if quant_ops is None or proj is None or not _is_w8a8_dynamic_linear(proj):
        return False
    if getattr(proj, "custom_op", None) is not None:
        return False
    if getattr(proj, "bias", None) is not None:
        return False
    w_param = getattr(proj, "weight", None)
    ws_param = getattr(proj, "weight_scale", None)
    if w_param is None or ws_param is None:
        return False
    w_raw = w_param.data
    if w_raw.ndim != 2 or w_raw.dtype != torch.int8 or ws_param.data.dtype != torch.bfloat16:
        return False
    k_dim, n_dim = int(w_raw.shape[0]), int(w_raw.shape[1])
    try:
        quant_ops._check_projection(n_dim, k_dim)
    except ValueError:
        return False
    ws_bf16 = ws_param.data.flatten().to(torch.bfloat16).contiguous()
    if ws_bf16.shape != (n_dim,):
        return False
    w_nd_kn = (
        torch_npu.npu_format_cast(w_raw, 2)
        if int(torch_npu.get_npu_format(w_raw)) not in (0, 2)
        else w_raw
    )
    w_nd_nk = w_nd_kn.transpose(0, 1).contiguous()
    w_packed = quant_ops.pack_w8a8_weight(w_nd_nk)
    del w_nd_nk, w_nd_kn
    proj._infer_ops_w8a8_packed_weight = w_packed
    proj._infer_ops_w8a8_scale_bf16 = ws_bf16
    proj._infer_ops_w8a8_max_m = int(max_m)
    proj._infer_ops_w8a8_inplace = max_m <= 0
    if max_m <= 0:
        # In-place zero-extra-HBM replacement when all M route to xllm_w8a8_quant_matmul
        proj.weight.data = torch.empty(0, dtype=torch.int8, device=w_raw.device)
    return True


def _enable_target_hooks(
    qwen_model,
    enable_ar: bool,
    enable_rope: bool,
    enable_gdn_inproj: bool = True,
    enable_swiglu_quant: bool = True,
    enable_gated_attn_quant: bool = True,
    enable_w8a8_matmul: bool = False,
    w8a8_max_m: int = 0,
    w8a8_projs: tuple[str, ...] = ("gate_up_proj", "down_proj", "qkv_proj", "o_proj"),
) -> dict[str, Any]:
    from itertools import islice
    from vllm.distributed import get_pp_group
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    from vllm_ascend.ops import gdn as vllm_gdn_mod

    mods = _require_infer_ops()
    gdn_ops = mods["gdn"]
    quant_ops = mods.get("quant")

    info: dict[str, Any] = {
        "ar_norm_quant": None,
        "split_qkv_rope_layers": 0,
        "gdn_full_decode_layers": 0,
        "swiglu_dynamic_quant_layers": 0,
        "gated_attn_dynamic_quant_layers": 0,
        "w8a8_quant_matmul_layers": 0,
        "w8a8_quant_matmul_max_m": int(w8a8_max_m),
    }
    layers = list(islice(qwen_model.layers, qwen_model.start_layer, qwen_model.end_layer))

    has_rope_op = _RT.has_split_qkv_rmsnorm_rope or (
        not _RT.initialized
        and (
            callable(getattr(mods.get("attention"), "split_qkv_rmsnorm_rope", None))
            if "attention" in mods
            else _get_split_qkv_rmsnorm_rope() is not None
        )
    )
    if enable_rope and has_rope_op:
        rope_layers = 0
        gated_attn_quant_layers = 0
        shared_cs_bf16: dict[tuple, torch.Tensor] = {}
        for layer in layers:
            if getattr(layer, "layer_type", None) == "full_attention":
                attn = layer.self_attn
                dev = attn.q_norm.weight.device
                if hasattr(attn, "rotary_emb") and hasattr(attn.rotary_emb, "cos_sin_cache"):
                    cs = attn.rotary_emb.cos_sin_cache
                    if cs.device != dev or cs.dtype != torch.bfloat16 or not cs.is_contiguous():
                        key = (tuple(cs.shape), cs.dtype, cs.data_ptr())
                        if key not in shared_cs_bf16:
                            shared_cs_bf16[key] = cs.to(device=dev, dtype=torch.bfloat16).contiguous()
                        attn.rotary_emb.cos_sin_cache = shared_cs_bf16[key]
                attn._infer_ops_fused_rope = True
                rope_layers += 1
                if (
                    enable_gated_attn_quant
                    and _RT.has_gated_attn_dynamic_quant
                    and getattr(attn, "attn_output_gate", True)
                    and _is_w8a8_dynamic_linear(getattr(attn, "o_proj", None))
                    and getattr(attn.o_proj, "input_is_parallel", True)
                    and getattr(attn.o_proj, "custom_op", None) is None
                ):
                    attn._infer_ops_fused_gated_attn_quant = True
                    gated_attn_quant_layers += 1
        info["split_qkv_rope_layers"] = rope_layers
        info["gated_attn_dynamic_quant_layers"] = gated_attn_quant_layers

    if enable_swiglu_quant and _RT.has_swiglu_dynamic_quant:
        swiglu_layers = 0
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if (
                isinstance(mlp, Qwen2MoeMLP)
                and getattr(mlp, "expert_gate", None) is None
                and _is_w8a8_dynamic_linear(getattr(mlp, "down_proj", None))
                and getattr(mlp.down_proj, "input_is_parallel", True)
                and getattr(mlp.down_proj, "custom_op", None) is None
            ):
                mlp._infer_ops_fused_swiglu_quant = True
                swiglu_layers += 1
        info["swiglu_dynamic_quant_layers"] = swiglu_layers

    if enable_w8a8_matmul and _RT.has_w8a8_quant_matmul:
        allowed = set(w8a8_projs)
        w8a8_count = 0
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                for pname in ("gate_up_proj", "down_proj"):
                    if pname in allowed and _maybe_enable_w8a8_proj(quant_ops, getattr(mlp, pname, None), w8a8_max_m):
                        w8a8_count += 1
            if getattr(layer, "layer_type", None) == "full_attention":
                attn = layer.self_attn
                for pname in ("qkv_proj", "o_proj"):
                    if pname in allowed and _maybe_enable_w8a8_proj(quant_ops, getattr(attn, pname, None), w8a8_max_m):
                        w8a8_count += 1
            elif getattr(layer, "layer_type", None) == "linear_attention" and "out_proj" in allowed:
                la = layer.linear_attn
                if _maybe_enable_w8a8_proj(quant_ops, getattr(la, "out_proj", None), w8a8_max_m):
                    w8a8_count += 1
        if w8a8_count > 0 and w8a8_max_m <= 0:
            torch.npu.empty_cache()
        info["w8a8_quant_matmul_layers"] = w8a8_count

    if enable_ar:
        assert get_pp_group().world_size == 1, "PP=1 required for fused AR+Norm"
        assert not getattr(qwen_model, "use_sequence_parallel", False), "SP must be disabled"
        # Preflight all layers before mutating any projection's reduce_results flag.
        for layer in layers:
            assert not getattr(layer, "layer_scale", False), "layer_scale unsupported in fused path"
            assert layer.mlp.down_proj.bias is None
            if layer.layer_type == "linear_attention":
                assert layer.linear_attn.out_proj.bias is None
            elif layer.layer_type == "full_attention":
                assert layer.self_attn.o_proj.bias is None
            else:
                raise ValueError(f"Unexpected layer_type={layer.layer_type}")

        gdn_count = 0
        gdn_dual_count = 0
        full_count = 0
        ar_quant_sites = 0
        ar_bf16_sites = 1  # final model.norm site is always BF16
        for idx_l, layer in enumerate(layers):
            layer.mlp.down_proj.reduce_results = False
            if getattr(layer.mlp.down_proj, "custom_op", None) is not None:
                layer.mlp.down_proj.custom_op.update_attrs()
            mlp_quant = _is_w8a8_dynamic_linear(getattr(layer.mlp, "gate_up_proj", None))
            layer._infer_ops_mlp_quant = mlp_quant
            if mlp_quant:
                ar_quant_sites += 1
            else:
                ar_bf16_sites += 1

            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                la.out_proj.reduce_results = False
                if getattr(la.out_proj, "custom_op", None) is not None:
                    la.out_proj.custom_op.update_attrs()

                qkv_proj = getattr(la, "in_proj_qkv", None) or getattr(la, "in_proj_qkvz", None)
                z_proj = getattr(la, "in_proj_z", None)
                ba_proj = getattr(la, "in_proj_ba", None)
                qkv_quant = _is_w8a8_dynamic_linear(qkv_proj) if qkv_proj is not None else False
                z_quant = _is_w8a8_dynamic_linear(z_proj) if z_proj is not None else qkv_quant
                ba_quant = _is_w8a8_dynamic_linear(ba_proj) if ba_proj is not None else False

                la._infer_ops_qkv_quant = qkv_quant
                la._infer_ops_z_quant = z_quant
                la._infer_ops_ba_quant = ba_quant
                needs_quant = bool(qkv_quant or z_quant or ba_quant)
                needs_bf16 = not (qkv_quant and z_quant and ba_quant)
                layer._infer_ops_needs_quant = needs_quant
                layer._infer_ops_needs_bf16 = needs_bf16
                if needs_quant and needs_bf16:
                    gdn_dual_count += 1
                if idx_l > 0:
                    if needs_quant:
                        ar_quant_sites += 1
                    else:
                        ar_bf16_sites += 1

                # Enable MegaGdnFullDecode (zero-copy FRACTAL_NZ qkv/z or merged qkvz + verified BF16 ba)
                la._infer_ops_full_decode_ready = False
                has_sep_qkv_z = hasattr(la, "in_proj_qkv") and hasattr(la, "in_proj_z")
                has_merged_qkvz = hasattr(la, "in_proj_qkvz") and (not getattr(la, "gqa_interleaved_layout", False))
                ba_is_unquant_bf16 = _is_unquantized_bf16_linear(ba_proj)
                if (
                    enable_gdn_inproj
                    and gdn_ops.has_full_decode()
                    and (has_sep_qkv_z or has_merged_qkvz)
                    and hasattr(la, "in_proj_ba")
                    and qkv_quant
                    and z_quant
                    and ba_is_unquant_bf16
                    and (
                        (
                            has_sep_qkv_z
                            and la.in_proj_qkv.bias is None
                            and la.in_proj_z.bias is None
                            and getattr(la.in_proj_qkv, "custom_op", None) is None
                            and getattr(la.in_proj_z, "custom_op", None) is None
                        )
                        or (
                            has_merged_qkvz
                            and la.in_proj_qkvz.bias is None
                            and getattr(la.in_proj_qkvz, "custom_op", None) is None
                        )
                    )
                    and la.in_proj_ba.bias is None
                    and vllm_gdn_mod._layer_supports_mega_gdn(la)
                ):
                    nk_local = int(la.num_k_heads) // int(la.tp_size)
                    nv_local = int(la.num_v_heads) // int(la.tp_size)
                    conv_dim = (2 * nk_local + nv_local) * 128
                    v_dim = nv_local * 128
                    w_ba_raw = la.in_proj_ba.weight.data

                    w_qkv_nz = None
                    w_z_nz = None
                    sc_qkv = None
                    sc_z = None
                    hidden_size = 0

                    if has_sep_qkv_z:
                        w_qkv = la.in_proj_qkv.weight.data
                        w_z = la.in_proj_z.weight.data
                        hidden_size = int(w_qkv.shape[0])
                        if (
                            w_qkv.dtype == torch.int8
                            and w_z.dtype == torch.int8
                            and int(torch_npu.get_npu_format(w_qkv)) == 29
                            and int(torch_npu.get_npu_format(w_z)) == 29
                            and tuple(w_qkv.shape) == (hidden_size, conv_dim)
                            and tuple(w_z.shape) == (hidden_size, v_dim)
                            and (hidden_size % 64) == 0
                        ):
                            w_qkv_nz = w_qkv
                            w_z_nz = w_z
                            raw_sq = getattr(la.in_proj_qkv, "weight_scale_fp32", None)
                            sc_qkv = (
                                (la.in_proj_qkv.weight_scale.data if raw_sq is None else raw_sq)
                                .to(torch.float32)
                                .flatten()
                                .contiguous()
                            )
                            raw_sz = getattr(la.in_proj_z, "weight_scale_fp32", None)
                            sc_z = (
                                (la.in_proj_z.weight_scale.data if raw_sz is None else raw_sz)
                                .to(torch.float32)
                                .flatten()
                                .contiguous()
                            )
                    else:
                        w_qkvz = la.in_proj_qkvz.weight.data
                        hidden_size = int(w_qkvz.shape[0])
                        if (
                            w_qkvz.dtype == torch.int8
                            and int(torch_npu.get_npu_format(w_qkvz)) == 29
                            and tuple(w_qkvz.shape) == (hidden_size, conv_dim + v_dim)
                            and (hidden_size % 64) == 0
                        ):
                            # Zero-copy FRACTAL_NZ slice: bytes [0..conv_dim*K) = w_qkv, [conv_dim*K..) = w_z
                            w_qkv_nz = w_qkvz
                            w_z_nz = w_qkvz
                            raw_sqz = getattr(la.in_proj_qkvz, "weight_scale_fp32", None)
                            sc_qkvz = (
                                (la.in_proj_qkvz.weight_scale.data if raw_sqz is None else raw_sqz)
                                .to(torch.float32)
                                .flatten()
                                .contiguous()
                            )
                            sc_qkv = sc_qkvz[:conv_dim].contiguous()
                            sc_z = sc_qkvz[conv_dim : conv_dim + v_dim].contiguous()

                    if w_qkv_nz is not None and w_z_nz is not None:
                        w_ba_nd = (
                            torch_npu.npu_format_cast(w_ba_raw, 2)
                            if int(torch_npu.get_npu_format(w_ba_raw)) != 2
                            else w_ba_raw
                        )
                        if w_ba_nd.shape[0] == hidden_size and w_ba_nd.shape[1] in (
                            2 * nv_local,
                            2 * int(la.num_v_heads),
                        ):
                            w_ba_nd = w_ba_nd.transpose(0, 1).contiguous()
                        w_ba_local = None
                        if (
                            getattr(la, "disable_tp_for_ba_proj", False)
                            and int(la.tp_size) > 1
                            and w_ba_nd.shape[0] == 2 * int(la.num_v_heads)
                            and w_ba_nd.shape[1] == hidden_size
                        ):
                            w_b_full, w_a_full = w_ba_nd.chunk(2, dim=0)
                            start = int(la.tp_rank) * nv_local
                            w_ba_local = (
                                torch.cat(
                                    [w_b_full[start : start + nv_local], w_a_full[start : start + nv_local]],
                                    dim=0,
                                )
                                .to(torch.bfloat16)
                                .contiguous()
                            )
                        elif w_ba_nd.shape[0] == 2 * nv_local and w_ba_nd.shape[1] == hidden_size:
                            w_ba_local = w_ba_nd.to(torch.bfloat16).contiguous()

                        if w_ba_local is not None:
                            la._infer_ops_w_qkv_nz = w_qkv_nz
                            la._infer_ops_w_z_nz = w_z_nz
                            la._infer_ops_w_ba_nd = w_ba_local
                            la._infer_ops_sc_qkv_f32 = sc_qkv
                            la._infer_ops_sc_z_f32 = sc_z
                            la._infer_ops_full_decode_ready = True
                            gdn_ops.prepare_device(w_qkv_nz.device, conv_dim=conv_dim, nv=nv_local)
                            info["gdn_full_decode_layers"] += 1
                gdn_count += 1
            else:
                layer.self_attn.o_proj.reduce_results = False
                if getattr(layer.self_attn.o_proj, "custom_op", None) is not None:
                    layer.self_attn.o_proj.custom_op.update_attrs()
                attn_qkv_quant = _is_w8a8_dynamic_linear(getattr(layer.self_attn, "qkv_proj", None))
                layer._infer_ops_attn_qkv_quant = attn_qkv_quant
                layer._infer_ops_needs_quant = attn_qkv_quant
                layer._infer_ops_needs_bf16 = not attn_qkv_quant
                if idx_l > 0:
                    if attn_qkv_quant:
                        ar_quant_sites += 1
                    else:
                        ar_bf16_sites += 1
                full_count += 1

        qwen_model._infer_ops_fused_ar_norm_quant = True
        info["ar_norm_quant"] = {
            "gdn_layers": gdn_count,
            "gdn_dual_bf16_layers": gdn_dual_count,
            "full_attn_layers": full_count,
            "ar_norm_quant_sites": ar_quant_sites,
            "ar_norm_bf16_sites": ar_bf16_sites,
        }
    return info


def _dspark_cache_tensor_identity(t: torch.Tensor) -> tuple:
    fmt = int(torch_npu.get_npu_format(t)) if t.device.type == "npu" else -1
    return (int(t.data_ptr()), tuple(t.shape), tuple(t.stride()), t.dtype, str(t.device), fmt)


def _get_dspark_kv_cache_sig(drafter) -> tuple | None:
    dspark_inner = getattr(getattr(drafter, "model", None), "model", None)
    attn_layers = getattr(dspark_inner, "_attn_layers", None)
    if not attn_layers:
        return None
    num_kv_heads = int(getattr(dspark_inner, "_num_kv_heads", 0))
    sig = []
    for attn in attn_layers:
        kv_cache = getattr(attn, "kv_cache", None)
        if kv_cache is None or len(kv_cache) < 2:
            return None
        impl = getattr(attn, "impl", None)
        use_bnsd = bool(getattr(impl, "use_bnsd_kv_cache", False))
        sig.append(
            (
                use_bnsd,
                num_kv_heads,
                _dspark_cache_tensor_identity(kv_cache[0]),
                _dspark_cache_tensor_identity(kv_cache[1]),
            )
        )
    return tuple(sig)


class _DsparkDraftGraphEntry:
    """Static buffers + captured UpdatableGraph for one DSpark Phase-2 bucket."""

    __slots__ = (
        "b_pad",
        "k_steps",
        "q_per_req",
        "q_pad",
        "s_pad",
        "graph",
        "input_ids",
        "positions",
        "sample_idx",
        "seed_ids",
        "out_buf",
        "slot_groups",
        "bt_groups",
        "per_layer_meta",
        "layer_names",
        "kv_cache_sig",
    )

    def __init__(
        self,
        b_pad: int,
        k_steps: int,
        q_per_req: int,
        graph,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        sample_idx: torch.Tensor,
        seed_ids: torch.Tensor,
        out_buf: torch.Tensor,
        slot_groups: list[tuple[str, torch.Tensor]],
        bt_groups: list[tuple[str, torch.Tensor]],
        per_layer_meta: dict,
        layer_names: tuple[str, ...],
        kv_cache_sig: tuple | None = None,
    ) -> None:
        self.b_pad = b_pad
        self.k_steps = k_steps
        self.q_per_req = q_per_req
        self.q_pad = b_pad * q_per_req
        self.s_pad = b_pad * k_steps
        self.graph = graph
        self.input_ids = input_ids
        self.positions = positions
        self.sample_idx = sample_idx
        self.seed_ids = seed_ids
        self.out_buf = out_buf
        self.slot_groups = slot_groups
        self.bt_groups = bt_groups
        self.per_layer_meta = per_layer_meta
        self.layer_names = layer_names
        self.kv_cache_sig = kv_cache_sig


class _DsparkDraftGraphRunner:
    """Non-invasive Phase-2 ACLGraph (UpdatableGraph) runner for DSpark drafter.

    Phase 1 (``build_model_inputs_first_pass`` -> ``precompute_and_store_context_kv``)
    remains eager to support arbitrary variable ``num_context`` tokens.
    Phase 2 (5-layer ``DFlashQwen3Model`` + ``sample_hidden_states`` + local-shard
    ``LMHead`` + ``XllmDsparkMarkovDecode`` Key 2 P2P) has fixed query shape
    ``Q_pad = B_pad * Q_per_req`` and is captured per padded bucket ``B_pad`` using
    vLLM-Ascend's native ``UpdatableGraph`` + ``FIAParamProvider``.
    """

    def __init__(
        self,
        buckets: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        max_batch: int = 64,
    ) -> None:
        self.max_batch = max(1, int(max_batch))
        self.buckets = tuple(sorted(set(b for b in buckets if 1 <= b <= self.max_batch)))
        self.max_bucket = self.buckets[-1] if self.buckets else 0
        self.entries: dict[tuple[int, int, int], _DsparkDraftGraphEntry] = {}
        self.graph_pool = None
        self.update_stream: torch.npu.Stream | None = None
        self.disabled = False

    def invalidate(self) -> None:
        """Drop all captured graphs (e.g., when backing KV caches are reallocated)."""
        self.entries.clear()

    def _select_bucket(self, num_blk: int) -> int | None:
        for b in self.buckets:
            if num_blk <= b:
                return b
        return None

    def _ensure_streams(self) -> None:
        if self.graph_pool is None:
            self.graph_pool = torch.npu.graph_pool_handle()
        if self.update_stream is None:
            self.update_stream = torch.npu.Stream()

    def _extract_valid_live_meta(
        self,
        drafter,
        num_blk: int,
        num_input_tokens: int,
        q_per_req: int,
    ) -> tuple[object, dict, tuple[str, ...]] | None:
        from vllm.forward_context import get_forward_context
        from vllm_ascend.attention.attention_v1 import AscendAttentionState

        fwd_ctx = get_forward_context()
        live_meta = getattr(fwd_ctx, "attn_metadata", None)
        if not isinstance(live_meta, dict) or not live_meta:
            return None
        layer_names = tuple(getattr(drafter, "attn_layer_names", ()))
        if not layer_names:
            return None
        expected_cum_q = [q_per_req * (i + 1) for i in range(num_blk)]
        for ln in layer_names:
            m = live_meta.get(ln)
            if m is None:
                return None
            actual_q = getattr(m, "actual_seq_lengths_q", None)
            if (
                getattr(m, "block_tables", None) is None
                or getattr(m, "slot_mapping", None) is None
                or getattr(m, "seq_lens_list", None) is None
                or actual_q is None
                or getattr(m, "attn_state", None) == AscendAttentionState.PrefillNoCache
                or len(m.seq_lens_list) < num_blk
                or len(actual_q) != num_blk
                or [int(x) for x in actual_q] != expected_cum_q
                or m.slot_mapping.shape[0] < num_input_tokens
                or m.block_tables.shape[0] < num_blk
            ):
                return None
        return fwd_ctx, live_meta, layer_names

    def run_or_capture(
        self,
        drafter,
        model_input_ids: torch.Tensor,
        model_positions: torch.Tensor,
        token_indices_to_sample: torch.Tensor,
        seed_ids: torch.Tensor,
        num_blk: int,
        k_steps: int,
        q_per_req: int,
        phase2_fn,
    ) -> torch.Tensor | None:
        if self.disabled or self.max_bucket == 0:
            return None
        b_pad = self._select_bucket(num_blk)
        if b_pad is None:
            _RT._record("dspark_aclgraph_fallback_batch")
            return None
        num_input_tokens = int(model_input_ids.shape[0])
        num_sample = int(token_indices_to_sample.shape[0])
        if num_input_tokens != num_blk * q_per_req or num_sample != num_blk * k_steps:
            _RT._record("dspark_aclgraph_fallback_shape")
            return None

        extracted = self._extract_valid_live_meta(drafter, num_blk, num_input_tokens, q_per_req)
        if extracted is None:
            _RT._record("dspark_aclgraph_fallback_meta")
            return None
        fwd_ctx, live_meta, layer_names = extracted

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph

        live_kv_sig = _get_dspark_kv_cache_sig(drafter)
        if live_kv_sig is None:
            _RT._record("dspark_aclgraph_fallback_kv_sig")
            return None
        key = (b_pad, k_steps, q_per_req)
        entry = self.entries.get(key)
        if entry is not None and (
            entry.kv_cache_sig is None
            or entry.kv_cache_sig != live_kv_sig
            or entry.layer_names != layer_names
        ):
            self.invalidate()
            entry = None

        if entry is not None:
            # Verify per-layer block_table width and metadata dtypes fit static buffers before replay
            for ln, static_slot in entry.slot_groups:
                if live_meta[ln].slot_mapping.dtype != static_slot.dtype:
                    _RT._record("dspark_aclgraph_fallback_meta_dtype")
                    return None
            for ln, static_bt in entry.bt_groups:
                live_bt = live_meta[ln].block_tables
                if live_bt.shape[1] > static_bt.shape[1] or live_bt.dtype != static_bt.dtype:
                    _RT._record("dspark_aclgraph_fallback_bt_width")
                    return None

            q_pad = entry.q_pad
            s_pad = entry.s_pad
            entry.input_ids[:num_input_tokens].copy_(model_input_ids)
            if num_input_tokens < q_pad:
                entry.input_ids[num_input_tokens:].fill_(0)
            entry.positions[..., :num_input_tokens].copy_(model_positions)
            if num_input_tokens < q_pad:
                entry.positions[..., num_input_tokens:].fill_(0)
            entry.sample_idx[:num_sample].copy_(token_indices_to_sample)
            if num_sample < s_pad:
                entry.sample_idx[num_sample:].fill_(0)
            entry.seed_ids[:num_blk].copy_(seed_ids)
            if num_blk < b_pad:
                entry.seed_ids[num_blk:].fill_(0)

            for ln, static_slot in entry.slot_groups:
                live_slot = live_meta[ln].slot_mapping
                static_slot[:num_input_tokens].copy_(live_slot[:num_input_tokens])
                if num_input_tokens < q_pad:
                    static_slot[num_input_tokens:].fill_(-1)
            for ln, static_bt in entry.bt_groups:
                live_bt = live_meta[ln].block_tables
                width = live_bt.shape[1]
                static_bt[:num_blk, :width].copy_(live_bt[:num_blk, :width])
                if width < static_bt.shape[1]:
                    static_bt[:num_blk, width:].fill_(0)
                if num_blk < b_pad:
                    static_bt[num_blk:, :].fill_(0)

            pad_tail = [1] * (b_pad - num_blk)
            for ln in entry.layer_names:
                live_sl = live_meta[ln].seq_lens_list[:num_blk]
                entry.per_layer_meta[ln].seq_lens_list = list(live_sl) + pad_tail

            # Synchronize current_stream before replay+update (matches vllm-ascend acl_graph.py)
            torch.npu.current_stream().synchronize()
            resolved_tasks = entry.graph.resolve_tasks(ContextSource(entry.per_layer_meta))
            entry.graph.replay()
            entry.graph.update(self.update_stream, resolved_tasks)
            _RT._record("dspark_aclgraph_replay")
            return entry.out_buf[:num_blk].clone()

        # First hit for this bucket: run live Phase 2 eagerly to produce exact live output
        # AND warm up all ACLNN/CANN/P2P caches, then capture UpdatableGraph in TP lockstep.
        eager_out = phase2_fn(model_input_ids, model_positions, token_indices_to_sample, seed_ids, num_blk)
        torch.npu.current_stream().synchronize()

        try:
            self._ensure_streams()
            dev = model_input_ids.device
            q_pad = b_pad * q_per_req
            s_pad = b_pad * k_steps

            static_input_ids = torch.zeros((q_pad,), dtype=model_input_ids.dtype, device=dev)
            static_positions = torch.zeros(model_positions.shape[:-1] + (q_pad,), dtype=model_positions.dtype, device=dev)
            static_sample_idx = torch.zeros((s_pad,), dtype=token_indices_to_sample.dtype, device=dev)
            static_seed_ids = torch.zeros((b_pad,), dtype=seed_ids.dtype, device=dev)
            static_out_buf = torch.empty((b_pad, k_steps), dtype=torch.int64, device=dev)

            # Allocate independent static slot_mapping and block_tables per draft layer so
            # replay remains exact even if per-layer metadata aliasing changes after capture.
            per_grp_bt = getattr(drafter, "_per_group_block_tables", {}) or {}
            max_pg_bt_cols = max((int(t.shape[1]) for t in per_grp_bt.values()), default=0)

            slot_groups: list[tuple[str, torch.Tensor]] = []
            bt_groups: list[tuple[str, torch.Tensor]] = []
            static_per_layer_meta: dict = {}

            cum_q = [q_per_req * (i + 1) for i in range(b_pad)]
            dummy_seq_lens = torch.ones((b_pad,), dtype=torch.int32, device=dev)
            dummy_qsl = torch.arange(0, (b_pad + 1) * q_per_req, q_per_req, dtype=torch.int32, device=dev)

            for ln in layer_names:
                lm = live_meta[ln]
                s_buf = torch.full((q_pad,), -1, dtype=lm.slot_mapping.dtype, device=dev)
                slot_groups.append((ln, s_buf))
                bt_cols = max(int(lm.block_tables.shape[1]), max_pg_bt_cols)
                b_buf = torch.zeros((b_pad, bt_cols), dtype=lm.block_tables.dtype, device=dev)
                bt_groups.append((ln, b_buf))

                sm = copy.copy(lm)
                sm.slot_mapping = s_buf
                sm.block_tables = b_buf
                sm.num_actual_tokens = q_pad
                sm.actual_seq_lengths_q = cum_q
                sm.seq_lens_list = [1] * b_pad
                if getattr(sm, "seq_lens", None) is not None:
                    sm.seq_lens = dummy_seq_lens.to(dtype=sm.seq_lens.dtype)
                if getattr(sm, "query_start_loc", None) is not None:
                    sm.query_start_loc = dummy_qsl.to(dtype=sm.query_start_loc.dtype)
                static_per_layer_meta[ln] = sm

            graph = UpdatableGraph()
            prev_meta = fwd_ctx.attn_metadata
            prev_capturing = _EXTRA_CTX.capturing
            prev_is_draft = _EXTRA_CTX.is_draft_model
            try:
                fwd_ctx.attn_metadata = static_per_layer_meta
                _EXTRA_CTX.capturing = True
                _EXTRA_CTX.is_draft_model = True
                with torch.npu.graph(graph, pool=self.graph_pool):
                    cap_out = phase2_fn(
                        static_input_ids,
                        static_positions,
                        static_sample_idx,
                        static_seed_ids,
                        b_pad,
                    )
                    static_out_buf.copy_(cap_out)
            finally:
                fwd_ctx.attn_metadata = prev_meta
                _EXTRA_CTX.capturing = prev_capturing
                _EXTRA_CTX.is_draft_model = prev_is_draft

            if len(graph.tasks) != len(layer_names):
                logger.warning(
                    "infer_ops DSpark ACLGraph expected %d FIA update tasks, got %d; disabling draft graph.",
                    len(layer_names),
                    len(graph.tasks),
                )
                self.disabled = True
                _RT._record("dspark_aclgraph_capture_unexpected_tasks")
                return eager_out

            self.entries[key] = _DsparkDraftGraphEntry(
                b_pad=b_pad,
                k_steps=k_steps,
                q_per_req=q_per_req,
                graph=graph,
                input_ids=static_input_ids,
                positions=static_positions,
                sample_idx=static_sample_idx,
                seed_ids=static_seed_ids,
                out_buf=static_out_buf,
                slot_groups=slot_groups,
                bt_groups=bt_groups,
                per_layer_meta=static_per_layer_meta,
                layer_names=layer_names,
                kv_cache_sig=live_kv_sig,
            )
            _RT._record("dspark_aclgraph_capture")
        except Exception as exc:
            logger.warning("infer_ops DSpark ACLGraph capture failed (%s); falling back to eager.", exc)
            self.disabled = True
            _RT._record("dspark_aclgraph_capture_error")

        return eager_out


def _prepare_dspark_scatter_cfg(dspark_inner, dspark_mod):
    """Validate and cache static ``(kv_cache_ptrs, max_slots, bnsd_block_size)`` for Seam D1."""
    attn_layers = getattr(dspark_inner, "_attn_layers", None)
    num_layers = int(getattr(dspark_inner, "_num_attn_layers", 0))
    num_kv_heads = int(getattr(dspark_inner, "_num_kv_heads", 0))
    if not attn_layers or len(attn_layers) != num_layers or not (1 <= num_layers <= 16):
        return None
    k_caches: list[torch.Tensor] = []
    v_caches: list[torch.Tensor] = []
    use_bnsd_ref: bool | None = None
    shape_ref = None
    for attn in attn_layers:
        impl = getattr(attn, "impl", None)
        kv_cache = getattr(attn, "kv_cache", None)
        if impl is None or kv_cache is None or len(kv_cache) < 2:
            return None
        if getattr(impl, "kv_sharing_target_layer_name", None) is not None:
            return None
        if "ENCODER_ONLY" in str(getattr(impl, "attn_type", "")):
            return None
        k_c, v_c = kv_cache[0], kv_cache[1]
        if (
            k_c.dtype != torch.bfloat16
            or v_c.dtype != torch.bfloat16
            or k_c.ndim != 4
            or v_c.shape != k_c.shape
            or not k_c.is_contiguous()
            or not v_c.is_contiguous()
        ):
            return None
        if k_c.device.type == "npu":
            if int(torch_npu.get_npu_format(k_c)) not in (0, 2) or int(torch_npu.get_npu_format(v_c)) not in (0, 2):
                return None
        use_bnsd = bool(getattr(impl, "use_bnsd_kv_cache", False))
        if use_bnsd_ref is None:
            use_bnsd_ref = use_bnsd
            shape_ref = tuple(k_c.shape)
        elif use_bnsd != use_bnsd_ref or tuple(k_c.shape) != shape_ref:
            return None
        if getattr(impl, "key_cache", None) is not k_c or getattr(impl, "value_cache", None) is not v_c:
            impl.key_cache, impl.value_cache = k_c, v_c
        k_caches.append(k_c)
        v_caches.append(v_c)

    assert shape_ref is not None and use_bnsd_ref is not None
    if use_bnsd_ref:
        if shape_ref[1] != num_kv_heads or shape_ref[3] != 128:
            return None
        bnsd_block_size = int(shape_ref[2])
        max_slots = int(shape_ref[0] * bnsd_block_size)
    else:
        if shape_ref[2] != num_kv_heads or shape_ref[3] != 128:
            return None
        bnsd_block_size = 0
        max_slots = int(shape_ref[0] * shape_ref[1])

    key = (
        bool(use_bnsd_ref),
        num_kv_heads,
        tuple(_dspark_cache_tensor_identity(t) for t in k_caches),
        tuple(_dspark_cache_tensor_identity(t) for t in v_caches),
    )
    cached = getattr(dspark_inner, "_infer_ops_dspark_scatter_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if cached is not None:
        runner = getattr(dspark_inner, "_infer_ops_dspark_graph_runner", None)
        if runner is not None and hasattr(runner, "invalidate"):
            runner.invalidate()
    kv_ptrs = dspark_mod.pack_kv_cache_ptrs(k_caches, v_caches, device=k_caches[0].device)
    cfg = (kv_ptrs, max_slots, bnsd_block_size)
    dspark_inner._infer_ops_dspark_scatter_cache = (key, cfg)
    return cfg


def _normalize_dspark_slot_mapping(context_slot_mapping, num_layers: int, num_tokens: int) -> torch.Tensor | None:
    """Normalize shared ``[T]`` or per-layer ``[L, T]`` slot mappings for fused KV scatter."""
    if context_slot_mapping is None:
        return None
    if isinstance(context_slot_mapping, (list, tuple)):
        if len(context_slot_mapping) != num_layers or any(sm is None for sm in context_slot_mapping):
            return None
        first = context_slot_mapping[0]
        if first.ndim != 1 or first.shape[0] < num_tokens or first.dtype not in (torch.int32, torch.int64):
            return None
        if all(
            sm.device == first.device
            and sm.data_ptr() == first.data_ptr()
            and sm.shape == first.shape
            and sm.stride() == first.stride()
            and sm.dtype == first.dtype
            for sm in context_slot_mapping[1:]
        ):
            sm_out = first[:num_tokens]
        else:
            if any(
                sm.ndim != 1
                or sm.shape[0] < num_tokens
                or sm.dtype != first.dtype
                or sm.device != first.device
                for sm in context_slot_mapping
            ):
                return None
            sm_out = torch.stack([sm[:num_tokens] for sm in context_slot_mapping], dim=0)
        return sm_out.contiguous() if not sm_out.is_contiguous() else sm_out
    if not isinstance(context_slot_mapping, torch.Tensor):
        return None
    if context_slot_mapping.dtype not in (torch.int32, torch.int64):
        return None
    if context_slot_mapping.ndim == 1 and context_slot_mapping.shape[0] >= num_tokens:
        sm_out = context_slot_mapping[:num_tokens]
        return sm_out.contiguous() if not sm_out.is_contiguous() else sm_out
    if (
        context_slot_mapping.ndim == 2
        and context_slot_mapping.shape[0] == num_layers
        and context_slot_mapping.shape[1] >= num_tokens
    ):
        sm_out = context_slot_mapping[:, :num_tokens]
        return sm_out.contiguous() if not sm_out.is_contiguous() else sm_out
    return None


def _enable_dspark_hooks(
    drafter,
    enable_ar: bool = True,
    enable_dspark_ops: bool = True,
    enable_dspark_aclgraph: bool = True,
    enable_dspark_kv_scatter: bool = True,
) -> dict[str, Any] | None:
    import torch.nn.functional as F

    dspark_ops = _require_infer_ops()["dspark"]

    drafter_model = getattr(drafter, "model", None)
    dspark_inner = getattr(drafter_model, "model", None)
    if dspark_inner is None or not hasattr(dspark_inner, "layers"):
        return None
    layers = list(dspark_inner.layers)
    if not layers or getattr(dspark_inner.config, "hidden_size", 0) != 5120:
        return None

    res: dict[str, Any] = {
        "dspark_layers": len(layers),
        "dspark_ar_norm_sites": 0,
        "dspark_ctx_kv": False,
        "dspark_ctx_kv_scatter": False,
        "dspark_split_qkv_rope_layers": 0,
        "dspark_markov_decode": False,
        "dspark_aclgraph": False,
    }

    if enable_ar:
        can_ar = True
        for layer in layers:
            o_proj = layer.self_attn.o_proj
            d_proj = layer.mlp.down_proj
            if (
                getattr(o_proj, "tp_size", 1) != _RT.tp_size
                or getattr(d_proj, "tp_size", 1) != _RT.tp_size
                or not getattr(o_proj, "reduce_results", False)
                or not getattr(d_proj, "reduce_results", False)
                or o_proj.bias is not None
                or d_proj.bias is not None
            ):
                can_ar = False
                break
        if can_ar:
            for layer in layers:
                layer.self_attn.o_proj.reduce_results = False
                if getattr(layer.self_attn.o_proj, "custom_op", None) is not None:
                    layer.self_attn.o_proj.custom_op.update_attrs()
                layer.mlp.down_proj.reduce_results = False
                if getattr(layer.mlp.down_proj, "custom_op", None) is not None:
                    layer.mlp.down_proj.custom_op.update_attrs()
            dspark_inner._infer_ops_fused_dspark_ar = True
            res["dspark_ar_norm_sites"] = 2 * len(layers)

    if not enable_dspark_ops:
        return res

    # 1. Build/share BF16 cos_sin_cache & stacked k_norm_weights for Context KV & Query SplitQKVRoPE
    if not hasattr(dspark_inner, "_num_attn_layers") and hasattr(dspark_inner, "_build_fused_kv_buffers"):
        dspark_inner._build_fused_kv_buffers()

    attn0 = layers[0].self_attn
    dev = attn0.k_norm.weight.device
    head_dim = int(getattr(attn0, "head_dim", 0))
    rope_mod = getattr(attn0, "rotary_emb", None)
    if (
        head_dim == 128
        and rope_mod is not None
        and getattr(rope_mod, "is_neox_style", False)
        and int(getattr(rope_mod, "rotary_dim", 0)) == 128
        and hasattr(rope_mod, "cos_sin_cache")
    ):
        cs_bf16 = rope_mod.cos_sin_cache.to(device=dev, dtype=torch.bfloat16).contiguous()
        k_norm_stacked = torch.stack([layer.self_attn.k_norm.weight for layer in layers], dim=0).contiguous()
        dspark_inner._infer_ops_rope_cs_bf16 = cs_bf16
        dspark_inner._infer_ops_k_norm_weights = k_norm_stacked

        # 1a. Fused Context KV Norm + RoPE (+ Seam D1 direct 5-layer paged KV scatter when available)
        use_fused_kv_scatter = bool(enable_dspark_kv_scatter and _RT.has_dspark_ctx_kv_scatter)

        def fused_precompute_and_store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            context_slot_mapping=None,
        ) -> None:
            if not hasattr(self, "_num_attn_layers"):
                self._build_fused_kv_buffers()
            normed_context_states = self.hidden_norm(context_states)
            all_kv_flat = F.linear(normed_context_states, self._fused_kv_weight, self._fused_kv_bias)
            if (
                use_fused_kv_scatter
                and context_slot_mapping is not None
                and all_kv_flat.ndim == 2
                and all_kv_flat.dtype == torch.bfloat16
                and context_positions.ndim == 1
                and context_positions.shape[0] == all_kv_flat.shape[0]
                and context_positions.dtype in (torch.int32, torch.int64)
            ):
                scatter_cfg = _prepare_dspark_scatter_cfg(self, dspark_ops)
                sm_norm = (
                    _normalize_dspark_slot_mapping(
                        context_slot_mapping,
                        int(self._num_attn_layers),
                        int(all_kv_flat.shape[0]),
                    )
                    if scatter_cfg is not None
                    else None
                )
                if scatter_cfg is not None and sm_norm is not None:
                    kv_ptrs, max_slots, bnsd_block_size = scatter_cfg
                    _RT._record("dspark_context_kv_norm_rope_scatter")
                    dspark_ops.dspark_context_kv_norm_rope_scatter(
                        all_kv_flat if all_kv_flat.is_contiguous() else all_kv_flat.contiguous(),
                        self._infer_ops_k_norm_weights,
                        self._infer_ops_rope_cs_bf16,
                        context_positions if context_positions.is_contiguous() else context_positions.contiguous(),
                        sm_norm,
                        kv_ptrs,
                        eps=float(self._rms_norm_eps),
                        num_layers=int(self._num_attn_layers),
                        num_kv_heads=int(self._num_kv_heads),
                        max_slots=max_slots,
                        bnsd_block_size=bnsd_block_size,
                    )
                    return

            _RT._record("dspark_context_kv_norm_rope")
            all_k_final, all_v = dspark_ops.dspark_context_kv_norm_rope(
                all_kv_flat,
                self._infer_ops_k_norm_weights,
                self._infer_ops_rope_cs_bf16,
                context_positions,
                float(self._rms_norm_eps),
                int(self._num_attn_layers),
                int(self._num_kv_heads),
            )
            if context_slot_mapping is None:
                return
            num_tok = int(all_kv_flat.shape[0])
            num_l = int(self._num_attn_layers)
            per_layer_seq = isinstance(context_slot_mapping, (list, tuple))
            per_layer_2d = isinstance(context_slot_mapping, torch.Tensor) and context_slot_mapping.ndim == 2
            # Validate all per-layer mappings upfront before mutating any layer KV cache.
            layer_sms: list[torch.Tensor | None] = []
            if per_layer_seq:
                if len(context_slot_mapping) != num_l:
                    raise ValueError(
                        f"Expected {num_l} per-layer slot mappings, got {len(context_slot_mapping)}"
                    )
                for i, sm in enumerate(context_slot_mapping):
                    if sm is None:
                        layer_sms.append(None)
                        continue
                    if not isinstance(sm, torch.Tensor) or sm.ndim != 1 or sm.shape[0] < num_tok:
                        raise ValueError(
                            f"Invalid slot_mapping for layer {i}: expected 1D length >= {num_tok}, "
                            f"got {tuple(sm.shape) if isinstance(sm, torch.Tensor) else type(sm)}"
                        )
                    layer_sms.append(sm[:num_tok] if sm.shape[0] > num_tok else sm)
            elif per_layer_2d:
                if context_slot_mapping.shape[0] != num_l or context_slot_mapping.shape[1] < num_tok:
                    raise ValueError(
                        f"Expected 2D context_slot_mapping of shape ({num_l}, >={num_tok}), "
                        f"got {tuple(context_slot_mapping.shape)}"
                    )
                for i in range(num_l):
                    layer_sms.append(context_slot_mapping[i, :num_tok])
            else:
                if (
                    not isinstance(context_slot_mapping, torch.Tensor)
                    or context_slot_mapping.ndim != 1
                    or context_slot_mapping.shape[0] < num_tok
                ):
                    raise ValueError(
                        f"Expected 1D context_slot_mapping of length >= {num_tok}, "
                        f"got {tuple(context_slot_mapping.shape) if isinstance(context_slot_mapping, torch.Tensor) else type(context_slot_mapping)}"
                    )
                sm_shared = (
                    context_slot_mapping[:num_tok]
                    if context_slot_mapping.shape[0] > num_tok
                    else context_slot_mapping
                )
                layer_sms = [sm_shared] * num_l

            for i, sm in enumerate(layer_sms):
                if sm is None:
                    continue
                attn = self._attn_layers[i]
                attn.impl.do_kv_cache_update(attn, all_k_final[i], all_v[i], attn.kv_cache, sm)

        dspark_inner.precompute_and_store_context_kv = types.MethodType(
            fused_precompute_and_store_context_kv, dspark_inner
        )
        res["dspark_ctx_kv"] = True
        res["dspark_ctx_kv_scatter"] = use_fused_kv_scatter

        # 1b. Fused DSpark Attention SplitQKV + QK-RMSNorm + Full-128 NeoX RoPE (all 5 layers)
        for layer in layers:
            layer.self_attn._infer_ops_rope_cs_bf16 = cs_bf16
            layer.self_attn._infer_ops_dspark_rope = True
        res["dspark_split_qkv_rope_layers"] = len(layers)

    # 2. Fused Multi-Step Autoregressive Markov Head Decode (skips LMHead HCCL AllGather on TP4)
    markov_head = getattr(dspark_inner, "markov_head", None)
    lm_head = getattr(drafter_model, "lm_head", None)
    lp = getattr(drafter_model, "logits_processor", None)
    if (
        markov_head is not None
        and lm_head is not None
        and lp is not None
        and hasattr(markov_head, "markov_w1")
        and hasattr(markov_head, "markov_w2")
        and hasattr(drafter, "_run_merged_draft")
    ):
        w1 = markov_head.markov_w1.weight
        w2_full = markov_head.markov_w2.weight
        rank_dim = int(w1.shape[1])
        shard = getattr(lm_head, "shard_indices", None)
        if shard is not None:
            vocab_start = int(shard.org_vocab_start_index)
            vocab_local = int(shard.num_org_elements)
        else:
            vocab_start = 0
            vocab_local = int(w2_full.shape[0])
        if (
            w1.dtype == torch.bfloat16
            and w2_full.dtype == torch.bfloat16
            and rank_dim <= 256
            and (rank_dim % 64) == 0
            and getattr(lp, "soft_cap", None) is None
        ):
            w2_shard = w2_full[vocab_start : vocab_start + vocab_local].contiguous()
            d2t_param = getattr(drafter_model, "draft_id_to_target_id", None)
            d2t_i64 = d2t_param.to(torch.int64).contiguous() if d2t_param is not None else None
            lm_tp_size = int(getattr(lm_head, "tp_size", _RT.tp_size))
            full_vocab = int(w2_full.shape[0])
            vocab_is_sharded = (lm_tp_size > 1) or (vocab_local < full_vocab) or (vocab_start != 0)
            use_p2p = vocab_is_sharded and (_RT.tp_size > 1) and _RT.shmem_ready and (_RT.markov_ipc is not None)
            lm_scale = float(getattr(lp, "scale", 1.0))

            if vocab_is_sharded and not use_p2p:
                logger.warning(
                    "infer_ops DSpark Markov decode skipped: vocabulary is TP-sharded "
                    "(tp_size=%d, vocab_local=%d/%d) but ACLSHMEM P2P is unavailable.",
                    _RT.tp_size,
                    vocab_local,
                    full_vocab,
                )
                res["dspark_markov_decode"] = False
                res["dspark_markov_mode"] = "skipped_sharded_no_shmem"
                return res

            from vllm_ascend.spec_decode.llm_base_proposer import _split_draft_outputs
            from vllm_ascend.utils import lmhead_tp_enable

            markov_max_batch = _get_dspark_max_batch(dspark_ops)
            raw_buckets = os.environ.get("INFER_OPS_DSPARK_ACLGRAPH_BUCKETS", "1,2,4,8,16,32,64")
            parsed_buckets = tuple(int(x.strip()) for x in raw_buckets.split(",") if x.strip())
            graph_runner = (
                _DsparkDraftGraphRunner(parsed_buckets, max_batch=markov_max_batch)
                if enable_dspark_aclgraph
                else None
            )
            dspark_inner._infer_ops_dspark_graph_runner = graph_runner

            orig_run_merged_draft = drafter._run_merged_draft

            def fused_run_merged_draft(
                self,
                num_input_tokens,
                batch_size,
                token_indices_to_sample,
                target_positions,
                inputs_embeds,
                multi_steps_attn_metadata,
                num_tokens,
                is_prefill=None,
                sampling_metadata=None,
            ) -> torch.Tensor:
                dspark_has_vocab_mapping = d2t_i64 is not None
                use_prob = getattr(self, "_enable_probabilistic_draft_probs", False) and not dspark_has_vocab_mapping
                if (
                    self.method != "dspark"
                    or (vocab_is_sharded and not use_p2p)
                    or use_prob
                    or lmhead_tp_enable()
                    or getattr(self, "use_dflash2_selector", False)
                    or getattr(self, "_share_mtp_indices", False)
                    or self.num_speculative_tokens < 1
                    or self.num_speculative_tokens > 16
                ):
                    return orig_run_merged_draft(
                        num_input_tokens,
                        batch_size,
                        token_indices_to_sample,
                        target_positions,
                        inputs_embeds,
                        multi_steps_attn_metadata,
                        num_tokens,
                        is_prefill=is_prefill,
                        sampling_metadata=sampling_metadata,
                    )
                self._last_draft_probs = None
                model_input_ids = self.input_ids[:num_input_tokens]
                model_positions = self._get_positions(num_input_tokens)
                # Phase 1: variable-length context KV projection + fused Norm/RoPE + cache write (eager)
                self.build_model_inputs_first_pass(num_input_tokens, self._context_slot_mapping_buffers)

                k_steps = self.num_speculative_tokens
                q_per_req = getattr(self, "num_query_per_req", k_steps)
                num_blk = token_indices_to_sample.shape[0] // k_steps
                seed_ids = self._dspark_seed_buffer[:num_blk]

                def _run_phase2_fused(
                    in_ids: torch.Tensor,
                    pos: torch.Tensor,
                    sample_idx: torch.Tensor,
                    s_ids: torch.Tensor,
                    cur_blk: int,
                ) -> torch.Tensor:
                    ret_hidden = self.model(
                        input_ids=in_ids,
                        positions=pos,
                        inputs_embeds=None,
                    )
                    last_hidden_states, _ = _split_draft_outputs(ret_hidden)
                    sample_hidden_states = last_hidden_states[sample_idx]
                    local_logits = lp._get_logits(sample_hidden_states, lm_head, None, skip_gather=True)
                    if local_logits.shape[-1] > vocab_local:
                        local_logits = local_logits[..., :vocab_local].contiguous()
                    elif not local_logits.is_contiguous():
                        local_logits = local_logits.contiguous()
                    if lm_scale != 1.0:
                        local_logits = local_logits * lm_scale
                    local_logits_3d = local_logits.view(cur_blk, k_steps, vocab_local)
                    _RT._record("dspark_markov_decode_p2p" if use_p2p else "dspark_markov_decode_local")
                    return dspark_ops.dspark_markov_decode(
                        local_logits_3d,
                        s_ids,
                        w1,
                        w2_shard,
                        d2t=d2t_i64,
                        local_ipc=_RT.markov_ipc if use_p2p else None,
                        local_gen=_RT.markov_gen if use_p2p else None,
                        scale=lm_scale,
                        vocab_offset=vocab_start,
                        use_p2p=use_p2p,
                    )

                # Phase 2 fast path: UpdatableGraph ACLGraph replay for fixed-shape buckets
                if graph_runner is not None and inputs_embeds is None and self.dynamic_spec is None:
                    graph_out = graph_runner.run_or_capture(
                        drafter=self,
                        model_input_ids=model_input_ids,
                        model_positions=model_positions,
                        token_indices_to_sample=token_indices_to_sample,
                        seed_ids=seed_ids,
                        num_blk=num_blk,
                        k_steps=k_steps,
                        q_per_req=q_per_req,
                        phase2_fn=_run_phase2_fused,
                    )
                    if graph_out is not None:
                        return graph_out

                # Eager fallback path (num_blk > max_bucket, inputs_embeds != None, or dynamic_spec != None)
                ret_hidden = self.model(
                    input_ids=model_input_ids,
                    positions=model_positions,
                    inputs_embeds=inputs_embeds,
                )
                last_hidden_states, _ = _split_draft_outputs(ret_hidden)
                sample_hidden_states = last_hidden_states[token_indices_to_sample]

                # Local-shard LMHead matmul ONLY — completely skips the 5.12 MB HCCL AllGather
                local_logits = lp._get_logits(sample_hidden_states, lm_head, None, skip_gather=True)
                if local_logits.shape[-1] > vocab_local:
                    local_logits = local_logits[..., :vocab_local].contiguous()
                elif not local_logits.is_contiguous():
                    local_logits = local_logits.contiguous()
                if lm_scale != 1.0:
                    local_logits = local_logits * lm_scale
                local_logits_3d = local_logits.view(num_blk, k_steps, vocab_local)

                _RT._record("dspark_markov_decode_p2p" if use_p2p else "dspark_markov_decode_local")
                if num_blk <= markov_max_batch:
                    out_tokens = dspark_ops.dspark_markov_decode(
                        local_logits_3d,
                        seed_ids,
                        w1,
                        w2_shard,
                        d2t=d2t_i64,
                        local_ipc=_RT.markov_ipc if use_p2p else None,
                        local_gen=_RT.markov_gen if use_p2p else None,
                        scale=lm_scale,
                        vocab_offset=vocab_start,
                        use_p2p=use_p2p,
                    )
                else:
                    chunks = []
                    for s0 in range(0, num_blk, markov_max_batch):
                        s1 = min(s0 + markov_max_batch, num_blk)
                        chunks.append(
                            dspark_ops.dspark_markov_decode(
                                local_logits_3d[s0:s1].contiguous(),
                                seed_ids[s0:s1].contiguous(),
                                w1,
                                w2_shard,
                                d2t=d2t_i64,
                                local_ipc=_RT.markov_ipc if use_p2p else None,
                                local_gen=_RT.markov_gen if use_p2p else None,
                                scale=lm_scale,
                                vocab_offset=vocab_start,
                                use_p2p=use_p2p,
                            )
                        )
                    out_tokens = torch.cat(chunks, dim=0)

                if self.dynamic_spec is not None:
                    draft_token_ids = self._dspark_draft_buffer[:num_blk]
                    draft_token_ids[:, 0].copy_(seed_ids)
                    draft_token_ids[:, 1:].copy_(out_tokens)
                    self.dynamic_spec.update(
                        model=self.model,
                        last_hidden_states=last_hidden_states,
                        draft_token_ids=draft_token_ids,
                        num_reqs=num_blk,
                    )
                    return draft_token_ids[:, 1:]
                return out_tokens

            bound_run_merged_draft = types.MethodType(fused_run_merged_draft, drafter)
            drafter._run_merged_draft = bound_run_merged_draft
            cur_runnable = getattr(drafter, "_runnable", None)
            if cur_runnable is None or cur_runnable == orig_run_merged_draft:
                drafter._runnable = bound_run_merged_draft
            elif hasattr(cur_runnable, "runnable") and cur_runnable.runnable == orig_run_merged_draft:
                cur_runnable.runnable = bound_run_merged_draft
            res["dspark_markov_decode"] = True
            res["dspark_markov_mode"] = "p2p_sharded" if use_p2p else "local"
            res["dspark_markov_vocab_local"] = vocab_local
            res["dspark_markov_max_batch"] = markov_max_batch
            res["dspark_aclgraph"] = graph_runner is not None
            res["dspark_aclgraph_buckets"] = list(graph_runner.buckets) if graph_runner is not None else []

    return res


class QwenFusedAscendWorker(NPUWorker):
    """vLLM-Ascend 0.30.0 worker combining infer-ops MegaGDN + non-GDN fused ops.

    Enable either via:
      --worker-cls vllm_ascend.worker.infer_ops_qwen_worker.QwenFusedAscendWorker
    or automatically via:
      VLLM_ASCEND_ENABLE_INFER_OPS=1 (or INFER_OPS_ENABLE=1)

    Environment toggles:
      INFER_OPS_ENABLE_GDN_SHIM=1        (default 1: bind xllm_ops -> infer_ops.ops.gdn)
      INFER_OPS_FUSE_GDN_INPROJ=1        (default 1: fuse W8A8 in_proj_qkv/z + BF16 in_proj_ba into MegaGdnFullDecode)
      INFER_OPS_FUSE_NON_GDN=1           (default 1: enable non-GDN fused AR/Norm/Quant/RoPE)
      INFER_OPS_FUSE_AR_NORM_QUANT=1     (default 1: enable P2P AR+RMSNorm+Quant)
      INFER_OPS_MAX_P2P_TOKENS           (optional cap <= kernel P2P_AR_MAX_TOKENS)
      INFER_OPS_FUSE_SPLIT_QKV_ROPE=1    (default 1: enable SplitQKV+RMSNorm+RoPE)
      INFER_OPS_FUSE_SWIGLU_QUANT=1      (default 1: fuse MLP SwiGLU + DynamicQuant when available)
      INFER_OPS_FUSE_GATED_ATTN_QUANT=1  (default 1: fuse Full-Attn sigmoid(gate)*out + DynamicQuant when available)
      INFER_OPS_FUSE_W8A8_MATMUL=1       (default 1: packed xllm_w8a8_quant_matmul on target W8A8 projections)
      INFER_OPS_W8A8_MAX_M=0             (default 0: all M in-place; >0 keeps NZ fallback for M > max_m)
      INFER_OPS_W8A8_PROJS               (default "gate_up_proj,down_proj,qkv_proj,o_proj")
      INFER_OPS_FUSE_DSPARK_AR=1         (default 1: enable DSpark 10x P2P AR+RMSNorm)
      INFER_OPS_FUSE_DSPARK_OPS=1        (default 1: enable DSpark Ascend C fused ops)
      INFER_OPS_FUSE_DSPARK_KV_SCATTER=1 (default 1: fuse 5-layer context KV scatter into dspark_context_kv_norm_rope_scatter)
      INFER_OPS_DSPARK_ACLGRAPH=1        (default 1: enable DSpark Phase-2 UpdatableGraph ACLGraph)
      INFER_OPS_DSPARK_ACLGRAPH_BUCKETS  (default "1,2,4,8,16,32,64": padded batch buckets for DSpark graph)
      INFER_OPS_DSPARK_MAX_BATCH         (optional cap <= 64 for dspark_markov_decode)
      INFER_OPS_ENABLE_P2P_ALLGATHER=0   (default 0: optional P2P AllGather dim1)
    """

    def load_model(self):
        mods = _require_infer_ops()
        mods["bootstrap_opp_env"]()
        gdn_ops = mods["gdn"]

        enable_gdn_shim = os.environ.get("INFER_OPS_ENABLE_GDN_SHIM", "1") == "1"
        if enable_gdn_shim:
            install_xllm_ops_shim(force=True)
            gdn_ops.initialize()

        fuse_non_gdn = os.environ.get("INFER_OPS_FUSE_NON_GDN", "1") == "1"
        if fuse_non_gdn:
            _install_class_forward_hooks()

        result = super().load_model()

        if not fuse_non_gdn:
            self.infer_ops_hooks = {"fuse_non_gdn": False, "gdn_shim": enable_gdn_shim}
            return result

        opapi_lib = str(mods["get_opapi_lib_path"]())
        enable_ar = os.environ.get("INFER_OPS_FUSE_AR_NORM_QUANT", "1") == "1"
        enable_rope = os.environ.get("INFER_OPS_FUSE_SPLIT_QKV_ROPE", "1") == "1"
        enable_gdn_inproj = os.environ.get("INFER_OPS_FUSE_GDN_INPROJ", "1") == "1"
        enable_swiglu_quant = os.environ.get("INFER_OPS_FUSE_SWIGLU_QUANT", "1") == "1"
        enable_gated_attn_quant = os.environ.get("INFER_OPS_FUSE_GATED_ATTN_QUANT", "1") == "1"
        enable_w8a8_matmul = os.environ.get("INFER_OPS_FUSE_W8A8_MATMUL", "1") == "1"
        w8a8_max_m = int(os.environ.get("INFER_OPS_W8A8_MAX_M", "0"))
        raw_w8a8_projs = os.environ.get("INFER_OPS_W8A8_PROJS", "gate_up_proj,down_proj,qkv_proj,o_proj")
        w8a8_projs = tuple(p.strip() for p in raw_w8a8_projs.split(",") if p.strip())
        enable_dspark_ar = os.environ.get("INFER_OPS_FUSE_DSPARK_AR", "1") == "1"
        enable_dspark_ops = os.environ.get("INFER_OPS_FUSE_DSPARK_OPS", "1") == "1"
        raw_dspark_scatter = os.environ.get(
            "INFER_OPS_FUSE_DSPARK_CTX_SCATTER",
            os.environ.get("INFER_OPS_FUSE_DSPARK_KV_SCATTER", "1"),
        )
        enable_dspark_kv_scatter = raw_dspark_scatter == "1"
        enable_dspark_aclgraph = os.environ.get("INFER_OPS_DSPARK_ACLGRAPH", "1") == "1"
        enable_ag = os.environ.get("INFER_OPS_ENABLE_P2P_ALLGATHER", "0") == "1"

        _RT.init(opapi_lib, enable_ag=enable_ag)

        model = self.model_runner.get_model()
        lm = (
            model.get_language_model()
            if hasattr(model, "get_language_model")
            else getattr(model, "language_model", model)
        )
        qwen_model = lm.model
        hooks = _enable_target_hooks(
            qwen_model,
            enable_ar=enable_ar,
            enable_rope=enable_rope,
            enable_gdn_inproj=enable_gdn_inproj,
            enable_swiglu_quant=enable_swiglu_quant,
            enable_gated_attn_quant=enable_gated_attn_quant,
            enable_w8a8_matmul=enable_w8a8_matmul,
            w8a8_max_m=w8a8_max_m,
            w8a8_projs=w8a8_projs,
        )
        hooks["fuse_non_gdn"] = True
        hooks["gdn_shim"] = enable_gdn_shim

        hooks["dspark_ar_norm"] = None
        if (enable_dspark_ar or enable_dspark_ops) and getattr(self.model_runner, "drafter", None) is not None:
            hooks["dspark_ar_norm"] = _enable_dspark_hooks(
                self.model_runner.drafter,
                enable_ar=enable_dspark_ar,
                enable_dspark_ops=enable_dspark_ops,
                enable_dspark_aclgraph=enable_dspark_aclgraph,
                enable_dspark_kv_scatter=enable_dspark_kv_scatter,
            )

        hooks["p2p_allgather"] = False
        if enable_ag and hasattr(lm, "logits_processor"):
            lp = lm.logits_processor
            tp_size = _RT.tp_size

            def fused_gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
                if logits.ndim == 2 and logits.dtype == torch.bfloat16:
                    return torch.ops.vllm.infer_ops_p2p_allgather_dim1(logits, tp_size)
                from vllm.distributed import tensor_model_parallel_all_gather

                return tensor_model_parallel_all_gather(logits, dim=-1)

            lp._gather_logits = types.MethodType(fused_gather_logits, lp)
            hooks["p2p_allgather"] = True

        self.infer_ops_hooks = hooks
        return result

    def inspect_infer_ops(self) -> dict[str, Any]:
        """RPC inspection endpoint for verifying operator routing, ACLGraph hits, and provider .so paths."""
        gdn_ops = _require_infer_ops()["gdn"]
        return {
            "rank": getattr(self, "rank", -1),
            "hooks": getattr(self, "infer_ops_hooks", None),
            "runtime": _RT.snapshot(),
            "gdn_provider": gdn_ops.provider_info(),
            "gdn_calls": gdn_ops.get_stats(),
        }
