# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Adaptive 2-Regime PyPTO Prefill Mega-Kernel Engine for vLLM-Ascend 0.30.0.

Executes full-model Prefill passes (all 32/64 layers of Qwen3.5 / Qwen3.8) with:
  1. W8A8_DYNAMIC models (e.g., Qwen3.8-27B-W8A8, TP=2..8):
     - Persistent Sequence-Parallel sharded residual [T_sp/P, H] updated IN-PLACE
       across ALL layers (only 1 AllGather at final model.norm across 64 layers!).
     - Fused Direct-IPC HCCS Mode 4 SP: RS(BF16, T/P) + 1/P Add + (1+Gamma)RMSNorm
       + DynQuant + AG(INT8 + FP32 scale) (-25% wire, -50% Vec/HBM, 0-ULP cross-rank!).
     - Exact non-multiple tail handling (T % (8*P) rows via Mode 3 Full-AR+Norm+DynQ,
       0 padding rows, works for EVERY integer T >= 64!).
     - Single-pass UB Fused SwiGLU + Per-Token Dynamic INT8 Quant (Mode 5, eliminates
       [T, I_tp] BF16 GM round-trip).
     - Cross-layer 2-Stream Token-Pipelined Overlap (Main Cube Stream || Direct-IPC
       P2P Stream with p2p_cores=20 leaving 20 AIC + 20 AIV free for concurrent Cube!)
       with explicit event-ordered lifetime tracking (ZERO `record_stream` allocator
       bloat!) and aliased scratch slab (-456 MiB HBM at L=8192!):
         * T < 1024       : K=1, p2p_cores=0  (zero event/chunk dispatch overhead!)
         * 1024 <= T < 4096: K=2, p2p_cores=20 (optimal overlap vs dispatch!)
         * T >= 4096      : K=4, p2p_cores=20 (full 4-stage Cube || P2P hiding!)
  2. BF16 unquantized models (e.g., Qwen3.5-4B, TP=2..8):
     - 4-deep pipelined streaming Direct-IPC HCCS Mode 0 (AR + Add + (1+Gamma)RMSNorm)
       with 2-Stream Cross-Layer Overlap (K=2, p2p_cores=20 for T >= 1024; K=1 for T < 1024).
  3. Seamless coexistence with MegaGdnPrefillOp (48 GDN layers), SplitQKV+RMSNorm+MRoPE
     + FIA + SigmoidGate (16 Full-Attn layers), and untouched Decode ACLGraphs!
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

logger = init_logger(__name__)

_PREFILL_MEGA_MIN_TOKENS = int(os.getenv("GDN_PYPTO_PREFILL_MEGA_MIN_TOKENS", "64"))
_PREFILL_MEGA_MIXED_MIN_TOKENS = int(os.getenv("GDN_PYPTO_PREFILL_MEGA_MIXED_MIN_TOKENS", "64"))
_PREFILL_MEGA_ENABLE_MIXED = os.getenv("GDN_PYPTO_PREFILL_MEGA_ENABLE_MIXED", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_PREFILL_P2P_CORES = int(os.getenv("GDN_PYPTO_PREFILL_P2P_CORES", "20"))
_P2P_MODE0_MAX_TOKENS_TP4 = int(os.getenv("GDN_PYPTO_P2P_MODE0_MAX_T_TP4", "256"))
_PREFILL_AUX_AG_MAX_MIB = int(os.getenv("GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB", "96"))
_PREFILL_FUSE_SIGMOID_DYNQ = os.getenv("GDN_PYPTO_PREFILL_FUSE_SIGMOID_DYNQ", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_PREFILL_BATCH_BA = os.getenv("GDN_PYPTO_PREFILL_BATCH_BA", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_PREFILL_PAD_SP = os.getenv("GDN_PYPTO_PREFILL_PAD_SP", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_PREFILL_SHARDED_L63 = os.getenv("GDN_PYPTO_PREFILL_SHARDED_L63", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_PREFILL_SP_FC = os.getenv("GDN_PYPTO_PREFILL_SP_FC", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_SCRATCH_CACHE_MAX_T = 2048  # Ephemeral slab above 2048 so Decode never loses HBM


@dataclass
class _LayerPlan:
    idx: int
    layer: Any
    layer_type: str  # "linear_attention" | "full_attention"
    in_norm_w: torch.Tensor
    in_norm_eps: float
    post_norm_w: torch.Tensor
    post_norm_eps: float
    attn_mod: Any
    gdn_split_qkvz_mode: str  # "qkvz_ba" | "qkv_z_ba" | ""
    gdn_gqa_interleaved: bool
    gdn_nk_local: int
    gdn_nv_local: int
    gdn_kd: int
    gdn_vd: int
    gdn_qkv_cols: int
    fa_nq: int
    fa_nkv: int
    fa_hd: int
    fa_rope_dim: int
    fa_has_gate: bool
    fa_eps: float
    fa_q_norm_w: torch.Tensor | None
    fa_k_norm_w: torch.Tensor | None
    fa_cs_cache: torch.Tensor | None
    fa_mrope_pat: torch.Tensor | None
    out_proj: Any
    gate_up_proj: Any
    down_proj: Any
    intermediate_tp: int


def _classify_linear(proj: Any) -> str:
    """Return 'w8a8_dyn', 'bf16', or 'unsupported'."""
    if proj is None:
        return "unsupported"
    if getattr(proj, "bias", None) is not None:
        return "unsupported"
    if getattr(proj, "custom_op", None) is not None:
        return "unsupported"
    qm = getattr(proj, "quant_method", None)
    if qm is None:
        return "unsupported"
    # Unwrap vllm-ascend AscendLinearMethod wrapper -> inner AscendLinearScheme
    inner = getattr(qm, "quant_method", None)
    if inner is not None:
        qm = inner
    qname = type(qm).__name__
    if qname == "AscendW8A8DynamicLinearMethod":
        if (
            getattr(qm, "act_quant_type", None) == torch.int8
            and hasattr(proj, "weight")
            and hasattr(proj, "weight_scale")
            and proj.weight.dtype == torch.int8
        ):
            return "w8a8_dyn"
        return "unsupported"
    if qname == "AscendUnquantizedLinearMethod":
        if hasattr(proj, "weight") and proj.weight.dtype == torch.bfloat16:
            return "bf16"
        return "unsupported"
    return "unsupported"


def _inspect_model_for_prefill_mega(model: Any) -> tuple[str, list[_LayerPlan], int, float] | None:
    """Validate all decoder layers and return (mode, plans, hidden_size, final_eps) or None."""
    from vllm.model_executor.models.qwen3_next import Qwen3NextSparseMoeBlock
    from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm

    def _reject(reason: str) -> None:
        logger.info("PyPtoPrefillMegaEngine skipped on %s: %s", type(model).__name__, reason)
        return None

    layers = getattr(model, "layers", None)
    final_norm = getattr(model, "norm", None)
    if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
        return _reject("no layers ModuleList")
    if not isinstance(final_norm, AscendGemmaRMSNorm):
        return _reject(f"final_norm={type(final_norm).__name__}")
    if getattr(model, "use_sequence_parallel", False):
        return _reject("use_sequence_parallel=True")

    hidden_size = int(final_norm.weight.numel())
    if hidden_size == 0 or (hidden_size % 64) != 0 or hidden_size > 8192:
        return _reject(f"unsupported hidden_size={hidden_size}")
    if final_norm.weight.dtype != torch.bfloat16:
        return _reject(f"final_norm dtype={final_norm.weight.dtype}")

    detected_mode: str | None = None
    plans: list[_LayerPlan] = []

    for idx, layer in enumerate(layers):
        if not hasattr(layer, "post_attention_layernorm"):
            return _reject(f"layer {idx} missing post_attention_layernorm")
        if getattr(layer, "use_attn_reduce_scatter_for_moe", False) or getattr(layer, "layer_scale", False):
            return _reject(f"layer {idx} rs_for_moe or layer_scale")
        in_norm = getattr(layer, "input_layernorm", None)
        post_norm = getattr(layer, "post_attention_layernorm", None)
        if not isinstance(in_norm, AscendGemmaRMSNorm) or not isinstance(post_norm, AscendGemmaRMSNorm):
            return _reject(f"layer {idx} non-AscendGemmaRMSNorm")
        if in_norm.weight.dtype != torch.bfloat16 or post_norm.weight.dtype != torch.bfloat16:
            return _reject(f"layer {idx} norm dtype != bf16")

        mlp = getattr(layer, "mlp", None)
        if mlp is None or isinstance(mlp, Qwen3NextSparseMoeBlock):
            return _reject(f"layer {idx} mlp={type(mlp).__name__}")
        if getattr(mlp, "expert_gate", None) is not None:
            return _reject(f"layer {idx} expert_gate present")
        gu_proj = getattr(mlp, "gate_up_proj", None)
        dn_proj = getattr(mlp, "down_proj", None)
        gu_kind = _classify_linear(gu_proj)
        dn_kind = _classify_linear(dn_proj)
        if gu_kind == "unsupported" or gu_kind != dn_kind:
            return _reject(f"layer {idx} mlp quant mismatch gu={gu_kind} dn={dn_kind}")
        if detected_mode is None:
            detected_mode = gu_kind
        elif detected_mode != gu_kind:
            return _reject(f"layer {idx} mode mismatch {detected_mode} vs {gu_kind}")

        if detected_mode == "w8a8_dyn":
            inter_2x = int(gu_proj.weight.shape[1])
        else:
            inter_2x = int(gu_proj.weight.shape[0])
        if (inter_2x % 128) != 0:
            return _reject(f"layer {idx} inter_2x={inter_2x} not % 128")
        inter_tp = inter_2x // 2

        ltype = str(getattr(layer, "layer_type", ""))
        if ltype == "linear_attention":
            attn = getattr(layer, "linear_attn", None)
            if attn is None or getattr(attn, "disable_tp_for_ba_proj", False):
                return _reject(f"layer {idx} linear_attn unsupported or disable_tp_for_ba_proj")
            out_proj = getattr(attn, "out_proj", None)
            if _classify_linear(out_proj) != detected_mode:
                return _reject(f"layer {idx} linear_attn.out_proj kind={_classify_linear(out_proj)}")
            if hasattr(attn, "in_proj_qkv"):
                if (
                    _classify_linear(attn.in_proj_qkv) != detected_mode
                    or _classify_linear(attn.in_proj_ba) != detected_mode
                    or _classify_linear(attn.in_proj_z) != detected_mode
                ):
                    return _reject(f"layer {idx} in_proj_qkv/ba/z kind mismatch")
                split_mode = "qkv_z_ba"
            else:
                if (
                    _classify_linear(getattr(attn, "in_proj_qkvz", None)) != detected_mode
                    or _classify_linear(getattr(attn, "in_proj_ba", None)) != detected_mode
                ):
                    return _reject(f"layer {idx} in_proj_qkvz/ba kind mismatch")
                split_mode = "qkvz_ba"

            tp_size = int(attn.tp_size)
            nk_local = int(attn.num_k_heads) // tp_size
            nv_local = int(attn.num_v_heads) // tp_size
            kd = int(attn.head_k_dim)
            vd = int(attn.head_v_dim)
            qkv_cols = 2 * nk_local * kd + nv_local * vd
            in_qkvz_cols = qkv_cols + nv_local * vd
            if split_mode == "qkvz_ba" and (6 * in_qkvz_cols + 512 * nv_local) > 180 * 1024:
                return _reject(f"layer {idx} qkvzba UB overflow")
            if (nv_local * vd) % 64 != 0:
                return _reject(f"layer {idx} nv_local*vd not % 64")
            gqa_interleaved = bool(getattr(attn, "gqa_interleaved_layout", False))
            plans.append(
                _LayerPlan(
                    idx=idx,
                    layer=layer,
                    layer_type=ltype,
                    in_norm_w=in_norm.weight,
                    in_norm_eps=float(in_norm.variance_epsilon),
                    post_norm_w=post_norm.weight,
                    post_norm_eps=float(post_norm.variance_epsilon),
                    attn_mod=attn,
                    gdn_split_qkvz_mode=split_mode,
                    gdn_gqa_interleaved=gqa_interleaved,
                    gdn_nk_local=nk_local,
                    gdn_nv_local=nv_local,
                    gdn_kd=kd,
                    gdn_vd=vd,
                    gdn_qkv_cols=qkv_cols,
                    fa_nq=0,
                    fa_nkv=0,
                    fa_hd=0,
                    fa_rope_dim=0,
                    fa_has_gate=False,
                    fa_eps=1e-6,
                    fa_q_norm_w=None,
                    fa_k_norm_w=None,
                    fa_cs_cache=None,
                    fa_mrope_pat=None,
                    out_proj=out_proj,
                    gate_up_proj=gu_proj,
                    down_proj=dn_proj,
                    intermediate_tp=inter_tp,
                )
            )
        elif ltype == "full_attention":
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                return _reject(f"layer {idx} missing self_attn")
            qkv_proj = getattr(attn, "qkv_proj", None)
            o_proj = getattr(attn, "o_proj", None)
            if _classify_linear(qkv_proj) != detected_mode or _classify_linear(o_proj) != detected_mode:
                return _reject(f"layer {idx} self_attn qkv/o kind mismatch")
            cs_cache = getattr(attn, "_pypto_cos_sin_cache", None)
            pat = getattr(attn, "_pypto_mrope_pattern", None)
            if cs_cache is None or pat is None:
                return _reject(f"layer {idx} missing mrope cache")
            if int(attn.head_dim) != 256 or int(attn.rotary_emb.rotary_dim) != 64:
                return _reject(f"layer {idx} head_dim/rope_dim unsupported")
            if getattr(attn.q_norm, "bias", None) is not None or getattr(attn.k_norm, "bias", None) is not None:
                return _reject(f"layer {idx} qk_norm bias present")
            plans.append(
                _LayerPlan(
                    idx=idx,
                    layer=layer,
                    layer_type=ltype,
                    in_norm_w=in_norm.weight,
                    in_norm_eps=float(in_norm.variance_epsilon),
                    post_norm_w=post_norm.weight,
                    post_norm_eps=float(post_norm.variance_epsilon),
                    attn_mod=attn,
                    gdn_split_qkvz_mode="",
                    gdn_gqa_interleaved=False,
                    gdn_nk_local=0,
                    gdn_nv_local=0,
                    gdn_kd=0,
                    gdn_vd=0,
                    gdn_qkv_cols=0,
                    fa_nq=int(attn.num_heads),
                    fa_nkv=int(attn.num_kv_heads),
                    fa_hd=int(attn.head_dim),
                    fa_rope_dim=int(attn.rotary_emb.rotary_dim),
                    fa_has_gate=bool(attn.attn_output_gate),
                    fa_eps=float(attn.config.rms_norm_eps),
                    fa_q_norm_w=attn.q_norm.weight,
                    fa_k_norm_w=attn.k_norm.weight,
                    fa_cs_cache=cs_cache,
                    fa_mrope_pat=pat,
                    out_proj=o_proj,
                    gate_up_proj=gu_proj,
                    down_proj=dn_proj,
                    intermediate_tp=inter_tp,
                )
            )
        else:
            return _reject(f"layer {idx} unknown layer_type={ltype}")

    if detected_mode is None or not plans:
        return _reject("no plans")
    return detected_mode, plans, hidden_size, float(final_norm.variance_epsilon)


def _align256(n: int) -> int:
    return (n + 255) & ~255


class PyPtoPrefillMegaEngine:
    """Full-model 2-Stream Token-Pipelined PyPTO Prefill Mega-Kernel Engine."""

    def __init__(
        self,
        model: Any,
        ext: Any,
        mode: str,
        plans: list[_LayerPlan],
        hidden_size: int,
        final_eps: float,
        stats_dict: dict[str, int],
    ) -> None:
        self.model = model
        self.ext = ext
        self.mode = mode  # "w8a8_dyn" | "bf16"
        self.plans = plans
        self.num_layers = len(plans)
        self.hidden_size = hidden_size
        self.final_norm_w = model.norm.weight
        self.final_eps = final_eps
        self.stats = stats_dict

        self.tp_group = get_tp_group()
        self.tp_size = int(self.tp_group.world_size)
        self.tp_rank = int(self.tp_group.rank_in_group)
        self.device = self.final_norm_w.device

        self.first_gdn_prefix: str | None = None
        for p in plans:
            if p.layer_type == "linear_attention":
                self.first_gdn_prefix = str(p.attn_mod.prefix)
                break

        self.p2p_stream = torch.npu.Stream(device=self.device)
        self._max_k = 4
        self._ev_wo = [[torch.npu.Event() for _ in range(self._max_k)] for _ in range(2)]
        self._ev_sp1 = [[torch.npu.Event() for _ in range(self._max_k)] for _ in range(2)]
        self._ev_dn = [[torch.npu.Event() for _ in range(self._max_k)] for _ in range(2)]
        self._ev_sp2 = [[torch.npu.Event() for _ in range(self._max_k)] for _ in range(2)]

        self.max_inter_tp = max(p.intermediate_tp for p in plans)
        self.max_ao_cols = 0
        self.max_gdn_bf16_per_tok = 0
        self.max_fa_bf16_per_tok = 0
        for p in plans:
            if p.layer_type == "linear_attention":
                v_el = p.gdn_nv_local * p.gdn_vd
                self.max_gdn_bf16_per_tok = max(
                    self.max_gdn_bf16_per_tok,
                    p.gdn_qkv_cols + 2 * v_el + 2 * p.gdn_nv_local + 256,
                )
                self.max_ao_cols = max(self.max_ao_cols, v_el)
            else:
                q_el = p.fa_nq * p.fa_hd
                kv_el = p.fa_nkv * p.fa_hd
                # q, k, v + optional gate & gated
                tot_fa = (3 * q_el if p.fa_has_gate else q_el) + 2 * kv_el + 256
                self.max_fa_bf16_per_tok = max(self.max_fa_bf16_per_tok, tot_fa)
                self.max_ao_cols = max(self.max_ao_cols, q_el)

        # Shared attention/final-norm slab bf16 elements per token (all mutually exclusive!)
        self.attn_slab_bf16_per_tok = max(
            self.max_gdn_bf16_per_tok,
            self.max_fa_bf16_per_tok,
            2 * hidden_size + 256,  # dn_last + res_full at final layer
        )

        # Small cached scratch only for t <= _SCRATCH_CACHE_MAX_T (<= 90 MiB);
        # larger prefills allocate an ephemeral aliased slab freed immediately on exit.
        self._cached_cap_t = 0
        self._cached_scratch: dict[str, torch.Tensor] = {}
        self._use_fused_sigmoid_gate_dynq = (
            _PREFILL_FUSE_SIGMOID_DYNQ and hasattr(ext, "run_sigmoid_mul_gate_dynquant_m1")
        )
        # Zero-byte sentinel tensor (data_ptr == 0) lets Mode 2 skip Part B cleanly
        # so non-interleaved qkvz_ba can batch in_proj_ba + run_split_ba_m1 once per layer.
        self._empty_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
        self._can_skip_gqa_ba = int(self._empty_bf16.data_ptr()) == 0
        # Optional sharded DSpark `fc` projection bound via `bind_dspark_sp_fc(drafter_model)`.
        self._sp_fc_module: Any = None
        self._sp_fc_num_aux: int = 0

    def bind_dspark_sp_fc(self, drafter_model: Any) -> bool:
        """Bind DSpark/DFlash ReplicatedLinear `fc` for sharded [T/P, 5*H] -> [T/P, H] projection.

        Non-invasively wraps `drafter_model.combine_hidden_states` so already-projected
        `[..., H]` tensors from Prefill Mega pass through zero-copy while Decode `[..., 5*H]`
        tensors continue calling the original `fc`.
        """
        if not _PREFILL_SP_FC or self.mode != "w8a8_dyn" or drafter_model is None:
            return False
        inner = getattr(drafter_model, "model", None)
        fc = getattr(inner, "fc", None) if inner is not None else None
        if inner is None or fc is None:
            return False
        if not bool(getattr(inner, "use_aux_hidden_state", False)):
            return False
        from vllm.model_executor.layers.linear import ReplicatedLinear

        if not isinstance(fc, ReplicatedLinear):
            return False
        if getattr(fc, "bias", None) is not None:
            return False
        aux_layers = tuple(
            int(x) for x in (getattr(self.model, "aux_hidden_state_layers", ()) or ())
        )
        if not aux_layers or (0 in aux_layers) or (self.num_layers in aux_layers):
            return False
        num_aux = len(aux_layers)
        if int(getattr(fc, "output_size", 0)) != self.hidden_size:
            return False
        if int(getattr(fc, "input_size", 0)) != num_aux * self.hidden_size:
            return False
        if not hasattr(drafter_model, "combine_hidden_states"):
            return False

        orig_combine = getattr(
            drafter_model, "_pypto_sp_fc_orig_combine", drafter_model.combine_hidden_states
        )
        drafter_model._pypto_sp_fc_orig_combine = orig_combine
        expected_out_h = self.hidden_size

        def _wrapped_combine_hidden_states(hidden_states: torch.Tensor) -> torch.Tensor:
            if hidden_states.shape[-1] == expected_out_h:
                return hidden_states
            return orig_combine(hidden_states)

        drafter_model.combine_hidden_states = _wrapped_combine_hidden_states
        self._sp_fc_module = fc
        self._sp_fc_num_aux = num_aux
        self._logged_sp_fc_hit = False
        if self.tp_rank == 0:
            print(
                f"[PyPTO PrefillMega] Bound sharded DSpark SP-fc "
                f"(cls={type(fc).__name__}, num_aux={num_aux}, "
                f"{num_aux * self.hidden_size}->{self.hidden_size}, TP={self.tp_size})",
                flush=True,
            )
        logger.info(
            "Bound sharded DSpark SP-fc to PyPtoPrefillMegaEngine (num_aux=%d, %d -> %d, TP=%d)",
            num_aux,
            num_aux * self.hidden_size,
            self.hidden_size,
            self.tp_size,
        )
        return True

    def _alloc_scratch_dict(self, cap: int, max_chunk_t: int) -> dict[str, torch.Tensor]:
        dev = self.device
        H = self.hidden_size
        s: dict[str, torch.Tensor] = {}
        if self.mode == "w8a8_dyn":
            s["x_i8_0"] = torch.empty((cap, H), dtype=torch.int8, device=dev)
            s["x_sc_0"] = torch.empty((cap,), dtype=torch.float32, device=dev)
            s["x_i8_1"] = torch.empty((cap, H), dtype=torch.int8, device=dev)
            s["x_sc_1"] = torch.empty((cap,), dtype=torch.float32, device=dev)
            s["x1_i8"] = torch.empty((cap, H), dtype=torch.int8, device=dev)
            s["x1_sc"] = torch.empty((cap,), dtype=torch.float32, device=dev)
            # Single chunk-sized INT8 buffer reused by ao_i8 and swi_i8 (17 MiB @ L=8192 vs 92 MiB!)
            chunk_i8_elems = max(max_chunk_t * self.max_inter_tp, max_chunk_t * self.max_ao_cols)
            s["chunk_i8"] = torch.empty((chunk_i8_elems,), dtype=torch.int8, device=dev)
            s["chunk_sc"] = torch.empty((max_chunk_t,), dtype=torch.float32, device=dev)
            # Single IN-PLACE sharded residual buffer (40 MiB @ L=8192 vs 80 MiB!)
            sh_cap = (cap + self.tp_size - 1) // self.tp_size + 16
            s["res_sh"] = torch.empty((sh_cap, H), dtype=torch.bfloat16, device=dev)
            s["res_tail"] = torch.empty((8 * self.tp_size, H), dtype=torch.bfloat16, device=dev)
        else:
            s["x_bf_0"] = torch.empty((cap, H), dtype=torch.bfloat16, device=dev)
            s["x_bf_1"] = torch.empty((cap, H), dtype=torch.bfloat16, device=dev)
            s["x1_bf"] = torch.empty((cap, H), dtype=torch.bfloat16, device=dev)
            # Single IN-PLACE residual buffer for BF16 too!
            s["res_bf"] = torch.empty((cap, H), dtype=torch.bfloat16, device=dev)

        # Single aliased BF16 slab shared by GDN, Full-Attn, and Final-Layer {dn_last, res_full}!
        s["attn_slab"] = torch.empty((cap * self.attn_slab_bf16_per_tok,), dtype=torch.bfloat16, device=dev)
        return s

    def _acquire_scratch(self, t: int, max_chunk_t: int) -> tuple[dict[str, torch.Tensor], bool]:
        if t <= _SCRATCH_CACHE_MAX_T:
            if t <= self._cached_cap_t and (
                self.mode != "w8a8_dyn"
                or self._cached_scratch["chunk_sc"].numel() >= max_chunk_t
            ):
                return self._cached_scratch, False
            cap = max(t, 512)
            chunk_cap = max(max_chunk_t, min(cap, 1024))
            self._cached_scratch = self._alloc_scratch_dict(cap, chunk_cap)
            self._cached_cap_t = cap
            return self._cached_scratch, False
        # Large prefill (t > 2048): allocate exact-sized ephemeral slab & free on exit!
        return self._alloc_scratch_dict(t, max_chunk_t), True

    def can_run(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None,
    ) -> bool:
        if intermediate_tensors is not None:
            return False
        if not self.ext.is_p2p_ready():
            return False
        if torch.npu.is_current_stream_capturing() or torch.compiler.is_compiling():
            return False
        if not (get_pp_group().is_first_rank and get_pp_group().is_last_rank):
            return False
        if get_pcp_group().world_size != 1:
            return False

        fc = get_forward_context()
        attn_meta = fc.attn_metadata
        if not isinstance(attn_meta, dict) or not attn_meta:
            return False

        if self.first_gdn_prefix is not None:
            gdn_meta = attn_meta.get(self.first_gdn_prefix)
            if not isinstance(gdn_meta, GDNAttentionMetadata):
                return False
            if gdn_meta.num_prefills <= 0:
                return False
            is_mixed = (
                gdn_meta.num_decodes != 0
                or getattr(gdn_meta, "num_spec_decodes", 0) != 0
                or gdn_meta.spec_sequence_masks is not None
            )
            if is_mixed and not _PREFILL_MEGA_ENABLE_MIXED:
                return False
            min_tokens = _PREFILL_MEGA_MIXED_MIN_TOKENS if is_mixed else _PREFILL_MEGA_MIN_TOKENS
            num_actual = int(gdn_meta.num_actual_tokens)
        else:
            return False

        t = int(inputs_embeds.shape[0]) if inputs_embeds is not None else int(input_ids.shape[0])
        if t < min_tokens or t != num_actual:
            return False
        # BF16 mode uses Mode-0 full broadcast (6 B/elem at TP>=4); stay on HCCL above threshold.
        if self.mode != "w8a8_dyn" and self.tp_size >= 4 and t > _P2P_MODE0_MAX_TOKENS_TP4:
            return False
        if int(positions.shape[-1]) != t:
            return False
        self._last_can_run_mixed = is_mixed
        return True

    @staticmethod
    def _qmm(proj: Any, x_i8: torch.Tensor, x_sc: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_quant_matmul(
            x_i8,
            proj.weight,
            proj.weight_scale,
            pertoken_scale=x_sc,
            output_dtype=torch.bfloat16,
        )

    @staticmethod
    def _bf16_mm(proj: Any, x_bf: torch.Tensor) -> torch.Tensor:
        return F.linear(x_bf, proj.weight)

    def _plan_w8a8_chunks(self, t: int) -> tuple[int, int, list[tuple[int, int, int, int, int]]]:
        align = 8 * self.tp_size
        pipe_env = int(os.environ.get("GDN_PYPTO_PREFILL_PIPE_CHUNKS", "0") or "0")
        if pipe_env >= 1 and t >= 1024:
            k_pipe = pipe_env
            p2p_cores = _PREFILL_P2P_CORES if k_pipe > 1 else 0
        elif t >= 4096:
            # Paired 910B4 64L silicon verification (same NPUs 4-7): K=3 beats K=4 by -16..19ms on 8K mixed prefill
            # (580.6 vs 599.5ms) and -6.6ms on pure 8K prefill (562.1 vs 568.7ms), with -61ms less CPU dispatch!
            k_pipe = 3
            p2p_cores = _PREFILL_P2P_CORES
        elif t >= 1024:
            k_pipe = 2
            p2p_cores = _PREFILL_P2P_CORES
        else:
            k_pipe = 1
            p2p_cores = 0

        t_sp = (t // align) * align
        if t_sp < k_pipe * align:
            k_pipe = 1
            p2p_cores = 0

        base_sp = ((t_sp // k_pipe) // align) * align
        chunks: list[tuple[int, int, int, int, int]] = []
        pos = 0
        rs_pos = 0
        for c in range(k_pipe):
            if c < k_pipe - 1:
                sp_len = base_sp
                e = pos + sp_len
            else:
                sp_len = t_sp - pos
                e = t
            sh_len = sp_len // self.tp_size
            chunks.append((pos, e, sp_len, rs_pos, rs_pos + sh_len))
            pos = e
            rs_pos += sh_len
        return k_pipe, p2p_cores, chunks

    def _plan_bf16_chunks(self, t: int) -> tuple[int, int, list[tuple[int, int]]]:
        if t >= 1024:
            k_pipe = 2
            p2p_cores = _PREFILL_P2P_CORES
        else:
            k_pipe = 1
            p2p_cores = 0
        base = t // k_pipe
        chunks: list[tuple[int, int]] = []
        pos = 0
        for c in range(k_pipe):
            e = (pos + base) if (c < k_pipe - 1) else t
            chunks.append((pos, e))
            pos = e
        return k_pipe, p2p_cores, chunks

    @staticmethod
    def _prepare_positions(positions: torch.Tensor) -> torch.Tensor:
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
        return pos

    @staticmethod
    def _slice_gdn_views(
        slab: torch.Tensor, t: int, qkv_cols: int, nv: int, vd: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        off = 0
        n_qkv = t * qkv_cols
        gdn_qkv = slab[off : off + n_qkv].view(t, qkv_cols)
        off = _align256(off + n_qkv)
        n_v = t * nv * vd
        gdn_z = slab[off : off + n_v].view(t, nv, vd)
        off = _align256(off + n_v)
        n_ba = t * nv
        gdn_b = slab[off : off + n_ba].view(t, nv)
        off = _align256(off + n_ba)
        gdn_a = slab[off : off + n_ba].view(t, nv)
        off = _align256(off + n_ba)
        gdn_out = slab[off : off + n_v].view(t, nv, vd)
        return gdn_qkv, gdn_z, gdn_b, gdn_a, gdn_out

    @staticmethod
    def _slice_fa_views(
        slab: torch.Tensor, t: int, q_el: int, kv_el: int, has_gate: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        off = 0
        n_q = t * q_el
        fa_q = slab[off : off + n_q].view(t, q_el)
        off = _align256(off + n_q)
        n_kv = t * kv_el
        fa_k = slab[off : off + n_kv].view(t, kv_el)
        off = _align256(off + n_kv)
        fa_v = slab[off : off + n_kv].view(t, kv_el)
        off = _align256(off + n_kv)
        if has_gate:
            fa_gate = slab[off : off + n_q].view(t, q_el)
            off = _align256(off + n_q)
            fa_gated = slab[off : off + n_q].view(t, q_el)
        else:
            fa_gate = None
            fa_gated = None
        return fa_q, fa_k, fa_v, fa_gate, fa_gated

    def _launch_p2p_sp_or_tail(
        self,
        part_c: torch.Tensor,
        sp_len: int,
        res_sh: torch.Tensor,
        res_tail: torch.Tensor | None,
        gamma_w: torch.Tensor,
        y_i8_c: torch.Tensor,
        sc_c: torch.Tensor,
        eps: float,
        p2p_cores: int,
    ) -> None:
        # In-place residual update (res_out == res_in) halves residual HBM & works across all layers!
        if sp_len > 0:
            self.ext.run_p2p_sp_norm_dynquant_m1(
                part_c[:sp_len],
                res_sh,
                gamma_w,
                y_i8_c[:sp_len],
                sc_c[:sp_len],
                res_sh,
                eps,
                True,
                p2p_cores,
            )
            self.stats["p2p_sp_norm_quant_m1"] += 1
        tail_len = int(part_c.shape[0]) - sp_len
        if tail_len > 0:
            assert res_tail is not None
            self.ext.run_p2p_ar_norm_dynquant_m1(
                part_c[sp_len:],
                res_tail[:tail_len],
                gamma_w,
                y_i8_c[sp_len:],
                sc_c[sp_len:],
                res_tail[:tail_len],
                eps,
                True,
                p2p_cores,
            )
            self.stats["p2p_ar_norm_quant_m1"] += 1

    def _forward_w8a8(
        self,
        embed_out: torch.Tensor,
        pos_norm: torch.Tensor,
    ) -> torch.Tensor:
        t_act = int(embed_out.shape[0])
        H = self.hidden_size
        align = 8 * self.tp_size
        # Opt 1A: Virtually pad non-aligned large prefills/mixed batches (t_act >= 256)
        # by 1..(8*TP-1) rows so n_tail == 0, eliminating all 127 Mode-3 tail kernels and
        # unlocking Sharded L63 + SP-fc on 100% of mixed prefills!
        if _PREFILL_PAD_SP and t_act >= 256 and (t_act % align) != 0:
            t = ((t_act + align - 1) // align) * align
            self.stats["prefill_pad_sp_calls"] = self.stats.get("prefill_pad_sp_calls", 0) + 1
        else:
            t = t_act
        has_pad = t > t_act
        k_pipe, p2p_cores, chunks = self._plan_w8a8_chunks(t)
        use_2stream = k_pipe > 1
        max_chunk_t = max(e - s for s, e, _, _, _ in chunks)
        scr, is_ephemeral = self._acquire_scratch(t, max_chunk_t)

        t_sp = chunks[-1][0] + chunks[-1][2]
        t_sp_sh = t_sp // self.tp_size
        n_tail = t - t_sp
        main_stream = torch.npu.current_stream()
        p2p_stream = self.p2p_stream

        attn_slab = scr["attn_slab"]
        if has_pad:
            off_e = _align256(t * H)
            embed_pad = attn_slab[off_e : off_e + t * H].view(t, H)
            embed_pad[:t_act].copy_(embed_out)
            embed_pad[t_act:].zero_()
            if pos_norm.ndim == 1:
                pos_pad = torch.zeros((t,), dtype=pos_norm.dtype, device=pos_norm.device)
                pos_pad[:t_act].copy_(pos_norm)
            else:
                pos_pad = torch.zeros(
                    (pos_norm.shape[0], t), dtype=pos_norm.dtype, device=pos_norm.device
                )
                pos_pad[:, :t_act].copy_(pos_norm)
        else:
            embed_pad = embed_out
            pos_pad = pos_norm

        res_sh = scr["res_sh"][:t_sp_sh]
        for s, _e, sp_len, rs, re in chunks:
            if sp_len > 0:
                sh_len = re - rs
                src_s = s + self.tp_rank * sh_len
                res_sh[rs:re].copy_(embed_pad[src_s : src_s + sh_len])
        res_tail = scr["res_tail"][:n_tail] if n_tail > 0 else None
        if n_tail > 0:
            assert res_tail is not None
            res_tail.copy_(embed_pad[t_sp:t])

        x_i8_ring = (scr["x_i8_0"][:t], scr["x_i8_1"][:t])
        x_sc_ring = (scr["x_sc_0"][:t], scr["x_sc_1"][:t])
        x1_i8 = scr["x1_i8"][:t]
        x1_sc = scr["x1_sc"][:t]
        chunk_i8 = scr["chunk_i8"]
        chunk_sc = scr["chunk_sc"]

        p0 = self.plans[0]
        h0_bf = attn_slab[: t * H].view(t, H)
        self.ext.run_rmsnorm_m1(embed_pad, p0.in_norm_w, h0_bf, p0.in_norm_eps, True)
        self.stats["local_rmsnorm_m1"] += 1
        self.ext.run_dynquant_m1(h0_bf, x_i8_ring[0], x_sc_ring[0], 0)
        self.stats["dynquant_m1"] += 1

        prev_ev_sp2: list[torch.npu.Event] | None = None
        # Explicit lifetime holders (ZERO record_stream() -> zero NPUCachingAllocator thrashing!)
        live_dn_prev: list[torch.Tensor | None] = [None] * k_pipe
        dn_last_chunks: list[torch.Tensor] = []

        aux_layers = tuple(
            int(x) for x in (getattr(self.model, "aux_hidden_state_layers", ()) or ())
        )
        aux_set = set(aux_layers)
        aux_hidden_states: list[torch.Tensor] = []
        if 0 in aux_set:
            aux_hidden_states.append(embed_out.clone())

        mid_aux_layers = sorted(lid for lid in aux_set if 1 <= lid < self.num_layers)
        num_mid_aux = len(mid_aux_layers)
        mid_aux_to_slot = {lid: i for i, lid in enumerate(mid_aux_layers)}
        use_sharded_l63 = bool(_PREFILL_SHARDED_L63 and n_tail == 0 and t_sp_sh > 0)
        use_sp_fc = bool(
            _PREFILL_SP_FC
            and use_sharded_l63
            and self._sp_fc_module is not None
            and (0 not in aux_set)
            and (self.num_layers not in aux_set)
            and num_mid_aux == self._sp_fc_num_aux
        )
        single_full_bytes = self.tp_size * t_sp_sh * H * 2
        if _PREFILL_AUX_AG_MAX_MIB > 0 and single_full_bytes > 0:
            max_slots_per_ag = max(
                1, (_PREFILL_AUX_AG_MAX_MIB * 1024 * 1024) // single_full_bytes
            )
        else:
            max_slots_per_ag = num_mid_aux + 1
        use_batched_aux_sh = (num_mid_aux > 0 and t_sp_sh > 0 and max_slots_per_ag > 1)
        aux_sh_slots = num_mid_aux if use_sharded_l63 else (num_mid_aux + 1)
        aux_sh_buf: torch.Tensor | None = (
            torch.empty((aux_sh_slots, t_sp_sh, H), dtype=torch.bfloat16, device=self.device)
            if use_batched_aux_sh
            else None
        )
        aux_sh_list: list[torch.Tensor | None] | None = (
            [None] * num_mid_aux
            if (num_mid_aux > 0 and t_sp_sh > 0 and not use_batched_aux_sh)
            else None
        )
        aux_tail_buf: torch.Tensor | None = (
            torch.empty((num_mid_aux, n_tail, H), dtype=torch.bfloat16, device=self.device)
            if (num_mid_aux > 0 and n_tail > 0)
            else None
        )
        sp_chunks_equal = (
            t_sp_sh > 0
            and len(chunks) > 0
            and all(sp_len_c == chunks[0][2] and sp_len_c > 0 for _, _, sp_len_c, _, _ in chunks)
        )

        def _unpack_sp_gathered(gathered_slice: torch.Tensor, dst_full: torch.Tensor) -> None:
            if sp_chunks_equal:
                sh_len_0 = chunks[0][4] - chunks[0][3]
                dst_full[:t_sp].view(k_pipe, self.tp_size, sh_len_0, H).copy_(
                    gathered_slice.view(self.tp_size, k_pipe, sh_len_0, H).transpose(0, 1)
                )
            else:
                for s_c, _e_c, sp_len_c, rs_c, re_c in chunks:
                    if sp_len_c > 0:
                        sh_len_c = re_c - rs_c
                        for r_idx in range(self.tp_size):
                            dst_s = s_c + r_idx * sh_len_c
                            dst_full[dst_s : dst_s + sh_len_c].copy_(
                                gathered_slice[r_idx, rs_c:re_c]
                            )

        def _gather_sp_residual_sharded(src_sh: torch.Tensor, dst_full: torch.Tensor) -> None:
            if t_sp_sh > 0:
                gathered_res = torch.empty(
                    (self.tp_size, t_sp_sh, H), dtype=torch.bfloat16, device=self.device
                )
                dist.all_gather_into_tensor(
                    gathered_res, src_sh, group=self.tp_group.device_group
                )
                _unpack_sp_gathered(gathered_res, dst_full)
                del gathered_res

        for layer_idx, lp in enumerate(self.plans):
            rb = layer_idx & 1
            x_cur_i8 = x_i8_ring[rb]
            x_cur_sc = x_sc_ring[rb]
            x_nxt_i8 = x_i8_ring[1 - rb]
            x_nxt_sc = x_sc_ring[1 - rb]
            ev_wo = self._ev_wo[rb]
            ev_sp1 = self._ev_sp1[rb]
            ev_dn = self._ev_dn[rb]
            ev_sp2 = self._ev_sp2[rb]

            # 1. Attention QKV + Frontend (overlapped with Layer L-1 P2P_SP2 when K > 1!)
            if lp.layer_type == "linear_attention":
                gdn_qkv, gdn_z, gdn_b, gdn_a, gdn_out = self._slice_gdn_views(
                    attn_slab, t, lp.gdn_qkv_cols, lp.gdn_nv_local, lp.gdn_vd
                )
                attn = lp.attn_mod
                nk_k = lp.gdn_nk_local if lp.gdn_gqa_interleaved else 1
                kd_k = lp.gdn_kd if lp.gdn_gqa_interleaved else (lp.gdn_nk_local * lp.gdn_kd)
                batch_ba = (
                    _PREFILL_BATCH_BA
                    and k_pipe > 1
                    and (
                        lp.gdn_split_qkvz_mode == "qkv_z_ba"
                        or ((not lp.gdn_gqa_interleaved) and self._can_skip_gqa_ba)
                    )
                )

                for c, (s, e, _sp_len, _rs, _re) in enumerate(chunks):
                    if prev_ev_sp2 is not None:
                        main_stream.wait_event(prev_ev_sp2[c])
                        live_dn_prev[c] = None  # p2p_stream done reading Layer L-1 dn_c -> instant main_stream reuse!
                    xc_i8 = x_cur_i8[s:e]
                    xc_sc = x_cur_sc[s:e]
                    if lp.gdn_split_qkvz_mode == "qkvz_ba":
                        qkvz_c = self._qmm(attn.in_proj_qkvz, xc_i8, xc_sc)
                        if batch_ba:
                            self.ext.run_split_qkvzba_gqa_m1(
                                qkvz_c,
                                self._empty_bf16,
                                gdn_qkv[s:e],
                                gdn_z[s:e],
                                self._empty_bf16,
                                self._empty_bf16,
                                nk_k,
                                lp.gdn_nv_local,
                                kd_k,
                                lp.gdn_vd,
                            )
                            del qkvz_c
                        else:
                            ba_c = self._qmm(attn.in_proj_ba, xc_i8, xc_sc)
                            self.ext.run_split_qkvzba_gqa_m1(
                                qkvz_c,
                                ba_c,
                                gdn_qkv[s:e],
                                gdn_z[s:e],
                                gdn_b[s:e],
                                gdn_a[s:e],
                                nk_k,
                                lp.gdn_nv_local,
                                kd_k,
                                lp.gdn_vd,
                            )
                            del qkvz_c, ba_c
                        self.stats["qkvzba_m1"] += 1
                    else:
                        qkv_c = self._qmm(attn.in_proj_qkv, xc_i8, xc_sc)
                        z_c = self._qmm(attn.in_proj_z, xc_i8, xc_sc)
                        gdn_qkv[s:e].copy_(qkv_c)
                        gdn_z[s:e].copy_(z_c.view(e - s, lp.gdn_nv_local, lp.gdn_vd))
                        if batch_ba:
                            del qkv_c, z_c
                        else:
                            ba_c = self._qmm(attn.in_proj_ba, xc_i8, xc_sc)
                            self.ext.run_split_ba_m1(ba_c, gdn_b[s:e], gdn_a[s:e])
                            del qkv_c, ba_c, z_c
                            self.stats["qkvzba_m1"] += 1

                if batch_ba:
                    # All chunks of prev_ev_sp2 have completed -> full x_cur_i8 is ready for 1 batched BA GEMM!
                    ba_all = self._qmm(attn.in_proj_ba, x_cur_i8, x_cur_sc)
                    self.ext.run_split_ba_m1(ba_all, gdn_b, gdn_a)
                    del ba_all
                    self.stats["qkvzba_m1"] += 1

                torch.ops.vllm.pypto_qwen_gdn_attention_core(
                    gdn_qkv[:t_act], gdn_b[:t_act], gdn_a[:t_act], gdn_z[:t_act], gdn_out[:t_act], attn.prefix
                )
                ao_cols = lp.gdn_nv_local * lp.gdn_vd
                attn_out = gdn_out.view(t, ao_cols)
                fa_gate = None
                fa_gated = None
            else:
                q_el = lp.fa_nq * lp.fa_hd
                kv_el = lp.fa_nkv * lp.fa_hd
                fa_q, fa_k, fa_v, fa_gate, fa_gated = self._slice_fa_views(
                    attn_slab, t, q_el, kv_el, lp.fa_has_gate
                )
                attn = lp.attn_mod

                for c, (s, e, _sp_len, _rs, _re) in enumerate(chunks):
                    if prev_ev_sp2 is not None:
                        main_stream.wait_event(prev_ev_sp2[c])
                        live_dn_prev[c] = None
                    qkv_c = self._qmm(attn.qkv_proj, x_cur_i8[s:e], x_cur_sc[s:e])
                    pos_c = pos_pad[s:e] if pos_pad.ndim == 1 else pos_pad[:, s:e]
                    self.ext.run_split_qkv_rmsnorm_mrope_m1(
                        qkv_c,
                        lp.fa_q_norm_w,
                        lp.fa_k_norm_w,
                        lp.fa_cs_cache,
                        pos_c,
                        lp.fa_mrope_pat,
                        fa_q[s:e],
                        fa_k[s:e],
                        fa_v[s:e],
                        fa_gate[s:e] if fa_gate is not None else None,
                        lp.fa_nq,
                        lp.fa_nkv,
                        lp.fa_hd,
                        lp.fa_rope_dim,
                        lp.fa_eps,
                        True,
                        True,
                        True,
                    )
                    del qkv_c
                    self.stats["mrope_m1"] += 1

                attn_out = attn.attn(fa_q[:t_act], fa_k[:t_act], fa_v[:t_act])
                ao_cols = q_el
                if attn_out.ndim != 2 or attn_out.shape[1] != ao_cols or not attn_out.is_contiguous():
                    attn_out = attn_out.reshape(t_act, ao_cols).contiguous()

            # 2. Output Projection W_o + P2P_SP1
            live_o: list[torch.Tensor | None] = [None] * k_pipe
            for c, (s, e, sp_len, rs, re) in enumerate(chunks):
                clen = e - s
                e_act = e if (not has_pad or e <= t_act) else t_act
                act_len = e_act - s if e_act > s else 0
                ao_i8_c = chunk_i8[: clen * ao_cols].view(clen, ao_cols)
                ao_sc_c = chunk_sc[:clen]
                if act_len > 0:
                    if fa_gate is not None:
                        if self._use_fused_sigmoid_gate_dynq and (ao_cols & 63) == 0:
                            self.ext.run_sigmoid_mul_gate_dynquant_m1(
                                attn_out[s:e_act], fa_gate[s:e_act], ao_i8_c[:act_len], ao_sc_c[:act_len], 0
                            )
                            self.stats["fia_gate_dynquant_m1"] = (
                                self.stats.get("fia_gate_dynquant_m1", 0) + 1
                            )
                        else:
                            assert fa_gated is not None
                            self.ext.run_sigmoid_mul_gate_m1(
                                attn_out[s:e_act], fa_gate[s:e_act], fa_gated[s:e_act]
                            )
                            self.stats["fia_gate_m1"] += 1
                            self.ext.run_dynquant_m1(
                                fa_gated[s:e_act], ao_i8_c[:act_len], ao_sc_c[:act_len], 0
                            )
                            self.stats["dynquant_m1"] += 1
                    else:
                        self.ext.run_dynquant_m1(
                            attn_out[s:e_act], ao_i8_c[:act_len], ao_sc_c[:act_len], 0
                        )
                        self.stats["dynquant_m1"] += 1
                if act_len < clen:
                    ao_i8_c[act_len:].zero_()
                    ao_sc_c[act_len:].fill_(1.0)
                o_c = self._qmm(lp.out_proj, ao_i8_c, ao_sc_c)
                if use_2stream:
                    live_o[c] = o_c
                    ev_wo[c].record(main_stream)
                    with torch.npu.stream(p2p_stream):
                        p2p_stream.wait_event(ev_wo[c])
                        self._launch_p2p_sp_or_tail(
                            o_c,
                            sp_len,
                            res_sh[rs:re],
                            res_tail,
                            lp.post_norm_w,
                            x1_i8[s:e],
                            x1_sc[s:e],
                            lp.post_norm_eps,
                            p2p_cores,
                        )
                        ev_sp1[c].record(p2p_stream)
                else:
                    self._launch_p2p_sp_or_tail(
                        o_c,
                        sp_len,
                        res_sh[rs:re],
                        res_tail,
                        lp.post_norm_w,
                        x1_i8[s:e],
                        x1_sc[s:e],
                        lp.post_norm_eps,
                        0,
                    )
                    del o_c

            # Release full-attn output tensor before MLP gu_c allocations!
            if lp.layer_type == "full_attention":
                del attn_out

            # 3. MLP (W_gu + SwiGLU+DynQ + W_dn) + P2P_SP2
            is_last = layer_idx == self.num_layers - 1
            aux_slot = mid_aux_to_slot.get(layer_idx + 1, -1) if (not is_last) else -1
            aux_sh_dst: torch.Tensor | None = None
            if aux_slot >= 0 and aux_sh_list is not None:
                # Allocate on main_stream before ev_dn[c] so CachingAllocator keeps block on main_stream
                aux_sh_dst = torch.empty((t_sp_sh, H), dtype=torch.bfloat16, device=self.device)
                aux_sh_list[aux_slot] = aux_sh_dst
            next_norm_w = self.plans[layer_idx + 1].in_norm_w if not is_last else self.final_norm_w
            next_norm_eps = self.plans[layer_idx + 1].in_norm_eps if not is_last else self.final_eps
            live_dn_cur: list[torch.Tensor | None] = [None] * k_pipe
            if is_last:
                dn_last_chunks = []

            for c, (s, e, sp_len, rs, re) in enumerate(chunks):
                clen = e - s
                if use_2stream:
                    main_stream.wait_event(ev_sp1[c])
                    live_o[c] = None  # p2p_stream finished reading o_c -> free immediately before gu_c!
                gu_c = self._qmm(lp.gate_up_proj, x1_i8[s:e], x1_sc[s:e])
                swi_i8_c = chunk_i8[: clen * lp.intermediate_tp].view(clen, lp.intermediate_tp)
                swi_sc_c = chunk_sc[:clen]
                self.ext.run_swiglu_dynquant_m1(gu_c, swi_i8_c, swi_sc_c, 0)
                del gu_c
                self.stats["swiglu_dynquant_m1"] += 1
                dn_c = self._qmm(lp.down_proj, swi_i8_c, swi_sc_c)
                if not is_last:
                    if use_2stream:
                        live_dn_cur[c] = dn_c
                        ev_dn[c].record(main_stream)
                        with torch.npu.stream(p2p_stream):
                            p2p_stream.wait_event(ev_dn[c])
                            self._launch_p2p_sp_or_tail(
                                dn_c,
                                sp_len,
                                res_sh[rs:re],
                                res_tail,
                                next_norm_w,
                                x_nxt_i8[s:e],
                                x_nxt_sc[s:e],
                                next_norm_eps,
                                p2p_cores,
                            )
                            if aux_slot >= 0:
                                # Clone updated sharded residual chunk IN-ORDER on p2p_stream
                                # before Layer L+1 P2P_SP1 overwrites res_sh[rs:re] (0 main_stream drain!).
                                if sp_len > 0:
                                    if aux_sh_buf is not None:
                                        aux_sh_buf[aux_slot, rs:re].copy_(res_sh[rs:re])
                                    else:
                                        assert aux_sh_dst is not None
                                        aux_sh_dst[rs:re].copy_(res_sh[rs:re])
                                if (e - s) > sp_len:
                                    assert aux_tail_buf is not None and res_tail is not None
                                    aux_tail_buf[aux_slot].copy_(res_tail)
                            ev_sp2[c].record(p2p_stream)
                    else:
                        self._launch_p2p_sp_or_tail(
                            dn_c,
                            sp_len,
                            res_sh[rs:re],
                            res_tail,
                            next_norm_w,
                            x_nxt_i8[s:e],
                            x_nxt_sc[s:e],
                            next_norm_eps,
                            0,
                        )
                        del dn_c
                        if aux_slot >= 0:
                            if sp_len > 0:
                                if aux_sh_buf is not None:
                                    aux_sh_buf[aux_slot, rs:re].copy_(res_sh[rs:re])
                                else:
                                    assert aux_sh_dst is not None
                                    aux_sh_dst[rs:re].copy_(res_sh[rs:re])
                            if (e - s) > sp_len:
                                assert aux_tail_buf is not None and res_tail is not None
                                aux_tail_buf[aux_slot].copy_(res_tail)
                else:
                    dn_last_chunks.append(dn_c)

            prev_ev_sp2 = ev_sp2 if (use_2stream and not is_last) else None
            live_dn_prev = live_dn_cur

        # Opt 1B: Sharded Layer 63 Final Norm + Sharded DSpark SP-fc (n_tail == 0)!
        # Cuts L63 comm (-33% RS+AG vs AR+AG), eliminates 5x80MB aux AllGathers + 400MB cat
        # + full [T, 25600] fc GEMM, saving 15-32ms and ~600 MiB peak HBM at 8K!
        if use_sharded_l63:
            if is_ephemeral:
                live_dn_prev.clear()
                x_cur_i8 = x_cur_sc = x_nxt_i8 = x_nxt_sc = None  # type: ignore[assignment]
                ao_i8_c = ao_sc_c = swi_i8_c = swi_sc_c = None  # type: ignore[assignment]
                xc_i8 = xc_sc = None  # type: ignore[assignment]
                x_i8_ring = x_sc_ring = ()  # type: ignore[assignment]
                x1_i8 = x1_sc = chunk_i8 = chunk_sc = None  # type: ignore[assignment]
                for k_dead in (
                    "x_i8_0", "x_sc_0", "x_i8_1", "x_sc_1",
                    "x1_i8", "x1_sc", "chunk_i8", "chunk_sc",
                ):
                    scr.pop(k_dead, None)

            n_th = t_sp * H
            dn_rs_in = attn_slab[:n_th].view(self.tp_size, t_sp_sh, H)
            for c, (_s, _e, _sp_len, rs, re) in enumerate(chunks):
                sh_len = re - rs
                dn_c_view = dn_last_chunks[c].view(self.tp_size, sh_len, H)
                for r_idx in range(self.tp_size):
                    dn_rs_in[r_idx, rs:re].copy_(dn_c_view[r_idx])
            dn_last_chunks.clear()

            off2 = _align256(n_th)
            dn_sh = attn_slab[off2 : off2 + t_sp_sh * H].view(t_sp_sh, H)
            off3 = _align256(off2 + t_sp_sh * H)
            hidden_sh = attn_slab[off3 : off3 + t_sp_sh * H].view(t_sp_sh, H)
            dist.reduce_scatter_tensor(dn_sh, dn_rs_in, group=self.tp_group.device_group)
            self.ext.run_gamma_add_rmsnorm_m1(
                dn_sh, res_sh, self.final_norm_w, hidden_sh, res_sh, self.final_eps, True
            )
            self.stats["local_rmsnorm_m1"] += 1
            self.stats["prefill_sharded_l63_calls"] = (
                self.stats.get("prefill_sharded_l63_calls", 0) + 1
            )

            # Reuse dn_rs_in's slot in attn_slab as single [tp_size, t_sp_sh, H] gather buffer (0 extra HBM!).
            gathered_one = attn_slab[:n_th].view(self.tp_size, t_sp_sh, H)
            dist.all_gather_into_tensor(
                gathered_one, hidden_sh, group=self.tp_group.device_group
            )
            hidden_out = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
            _unpack_sp_gathered(gathered_one, hidden_out)

            if self.num_layers in aux_set:
                res_last_full = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                dist.all_gather_into_tensor(
                    gathered_one, res_sh, group=self.tp_group.device_group
                )
                _unpack_sp_gathered(gathered_one, res_last_full)
            else:
                res_last_full = None

            if is_ephemeral:
                scr.pop("res_sh", None)
                res_sh = None  # type: ignore[assignment]

            if num_mid_aux > 0:
                if use_sp_fc:
                    cat_sh = torch.empty(
                        (t_sp_sh, num_mid_aux * H), dtype=torch.bfloat16, device=self.device
                    )
                    if aux_sh_buf is not None:
                        for slot_m in range(num_mid_aux):
                            cat_sh[:, slot_m * H : (slot_m + 1) * H].copy_(aux_sh_buf[slot_m])
                        aux_sh_buf = None
                    else:
                        assert aux_sh_list is not None
                        for slot_m in range(num_mid_aux):
                            src_sh = aux_sh_list[slot_m]
                            assert src_sh is not None
                            cat_sh[:, slot_m * H : (slot_m + 1) * H].copy_(src_sh)
                            del src_sh
                            aux_sh_list[slot_m] = None
                        aux_sh_list = None
                    fc_sh = self._sp_fc_module(cat_sh)
                    if isinstance(fc_sh, tuple):
                        fc_sh = fc_sh[0]
                    del cat_sh
                    dist.all_gather_into_tensor(
                        gathered_one, fc_sh, group=self.tp_group.device_group
                    )
                    del fc_sh
                    fc_full = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                    _unpack_sp_gathered(gathered_one, fc_full)
                    aux_hidden_states.append(fc_full[:t_act])
                    self.stats["prefill_sp_fc_calls"] = (
                        self.stats.get("prefill_sp_fc_calls", 0) + 1
                    )
                    if self.tp_rank == 0 and not getattr(self, "_logged_sp_fc_hit", False):
                        self._logged_sp_fc_hit = True
                        print(
                            f"[PyPTO PrefillMega] first SP-fc + ShardedL63 hit active "
                            f"(t_act={t_act}, t_pad={t}, t_sp_sh={t_sp_sh}, has_pad={has_pad})",
                            flush=True,
                        )
                else:
                    if aux_sh_buf is not None:
                        for slot_m in range(num_mid_aux):
                            dist.all_gather_into_tensor(
                                gathered_one, aux_sh_buf[slot_m], group=self.tp_group.device_group
                            )
                            aux_t = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                            _unpack_sp_gathered(gathered_one, aux_t)
                            aux_hidden_states.append(aux_t[:t_act])
                        aux_sh_buf = None
                    elif aux_sh_list is not None:
                        for slot_m in range(num_mid_aux):
                            src_sh = aux_sh_list[slot_m]
                            assert src_sh is not None
                            dist.all_gather_into_tensor(
                                gathered_one, src_sh, group=self.tp_group.device_group
                            )
                            del src_sh
                            aux_sh_list[slot_m] = None
                            aux_t = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                            _unpack_sp_gathered(gathered_one, aux_t)
                            aux_hidden_states.append(aux_t[:t_act])
                        aux_sh_list = None

            if res_last_full is not None:
                aux_hidden_states.append(res_last_full[:t_act])
            if is_ephemeral:
                scr.clear()
            hidden_out = hidden_out[:t_act]
            if aux_hidden_states:
                return hidden_out, aux_hidden_states
            return hidden_out

        # Final Layer Norm (legacy path when n_tail > 0 or _PREFILL_SHARDED_L63=0)
        n_th = t * H
        dn_last = attn_slab[:n_th].view(t, H)
        off2 = _align256(n_th)
        res_full = attn_slab[off2 : off2 + n_th].view(t, H)
        for c, (s, e, _sp_len, _rs, _re) in enumerate(chunks):
            dn_last[s:e].copy_(dn_last_chunks[c])
        dn_last_chunks.clear()

        if aux_sh_buf is not None:
            aux_sh_buf[num_mid_aux].copy_(res_sh)
        if n_tail > 0:
            assert res_tail is not None
            res_full[t_sp:t].copy_(res_tail)

        # Release dead ephemeral scratch tensors (~153 MiB @ T=8448) before AllGather!
        if is_ephemeral:
            live_dn_prev.clear()
            x_cur_i8 = x_cur_sc = x_nxt_i8 = x_nxt_sc = None  # type: ignore[assignment]
            ao_i8_c = ao_sc_c = swi_i8_c = swi_sc_c = None  # type: ignore[assignment]
            xc_i8 = xc_sc = None  # type: ignore[assignment]
            x_i8_ring = x_sc_ring = ()  # type: ignore[assignment]
            x1_i8 = x1_sc = chunk_i8 = chunk_sc = None  # type: ignore[assignment]
            for k_dead in (
                "x_i8_0", "x_sc_0", "x_i8_1", "x_sc_1",
                "x1_i8", "x1_sc", "chunk_i8", "chunk_sc",
            ):
                scr.pop(k_dead, None)
            if aux_sh_buf is not None:
                scr.pop("res_sh", None)
                res_sh = None  # type: ignore[assignment]
            if n_tail > 0:
                scr.pop("res_tail", None)
                res_tail = None

        if num_mid_aux == 0:
            if t_sp_sh > 0:
                assert res_sh is not None
                _gather_sp_residual_sharded(res_sh, res_full)
        else:
            mid_aux_outs: list[torch.Tensor | None] = [None] * num_mid_aux
            if aux_sh_buf is not None:
                total_slots = num_mid_aux + 1
                for slot_s in range(0, total_slots, max_slots_per_ag):
                    slot_e = min(slot_s + max_slots_per_ag, total_slots)
                    batch_m = slot_e - slot_s
                    send_batch = aux_sh_buf[slot_s:slot_e]
                    gathered_batch = torch.empty(
                        (self.tp_size, batch_m, t_sp_sh, H),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    dist.all_gather_into_tensor(
                        gathered_batch, send_batch, group=self.tp_group.device_group
                    )
                    del send_batch
                    if slot_e == total_slots:
                        # Free sharded staging buffer BEFORE allocating output aux tensors!
                        aux_sh_buf = None
                    for local_m in range(batch_m):
                        slot_m = slot_s + local_m
                        if slot_m == num_mid_aux:
                            _unpack_sp_gathered(gathered_batch[:, local_m], res_full)
                        else:
                            aux_t = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                            _unpack_sp_gathered(gathered_batch[:, local_m], aux_t)
                            if n_tail > 0:
                                assert aux_tail_buf is not None
                                aux_t[t_sp:t].copy_(aux_tail_buf[slot_m])
                            mid_aux_outs[slot_m] = aux_t[:t_act]
                    del gathered_batch
                aux_tail_buf = None
            elif aux_sh_list is not None:
                # Zero-HBM-spike streaming gather for large T: reuse ONE [tp_size, t_sp_sh, H]
                # buffer, gather final res_sh into res_full first (and drop res_sh if ephemeral),
                # then free each aux_sh_list[m] immediately before allocating its full [T, H] aux_t.
                gathered_one = torch.empty(
                    (self.tp_size, t_sp_sh, H), dtype=torch.bfloat16, device=self.device
                )
                assert res_sh is not None
                dist.all_gather_into_tensor(
                    gathered_one, res_sh, group=self.tp_group.device_group
                )
                _unpack_sp_gathered(gathered_one, res_full)
                if is_ephemeral:
                    scr.pop("res_sh", None)
                    res_sh = None  # type: ignore[assignment]
                for slot_m in range(num_mid_aux):
                    src_sh = aux_sh_list[slot_m]
                    assert src_sh is not None
                    dist.all_gather_into_tensor(
                        gathered_one, src_sh, group=self.tp_group.device_group
                    )
                    del src_sh
                    aux_sh_list[slot_m] = None
                    aux_t = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                    _unpack_sp_gathered(gathered_one, aux_t)
                    if n_tail > 0:
                        assert aux_tail_buf is not None
                        aux_t[t_sp:t].copy_(aux_tail_buf[slot_m])
                    mid_aux_outs[slot_m] = aux_t[:t_act]
                del gathered_one
                aux_sh_list = None
                aux_tail_buf = None
            else:
                # Edge case t_sp_sh == 0 (all tokens in tail): pure tail copy, 0 AllGather!
                assert aux_tail_buf is not None
                for slot_m in range(num_mid_aux):
                    aux_t = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
                    aux_t[t_sp:t].copy_(aux_tail_buf[slot_m])
                    mid_aux_outs[slot_m] = aux_t[:t_act]
                aux_tail_buf = None

            for aux_t in mid_aux_outs:
                assert aux_t is not None
                aux_hidden_states.append(aux_t)

        hidden_out = torch.empty((t, H), dtype=torch.bfloat16, device=self.device)
        # In-place residual update writes (res_full + AR(dn_last)) into res_full!
        if self.tp_size >= 4 and t > _P2P_MODE0_MAX_TOKENS_TP4:
            dist.all_reduce(dn_last, group=self.tp_group.device_group)
            self.ext.run_gamma_add_rmsnorm_m1(
                dn_last, res_full, self.final_norm_w, hidden_out, res_full, self.final_eps, True
            )
            self.stats["local_rmsnorm_m1"] += 1
        else:
            self.ext.run_p2p_allreduce_rmsnorm_m1(
                dn_last, res_full, self.final_norm_w, hidden_out, res_full, self.final_eps, True, 0
            )
            self.stats["p2p_allreduce_rmsnorm_m1"] += 1
        if self.num_layers in aux_set:
            aux_hidden_states.append(res_full[:t_act].clone())
        if is_ephemeral:
            scr.clear()
        hidden_out = hidden_out[:t_act]
        if aux_hidden_states:
            return hidden_out, aux_hidden_states
        return hidden_out

    def _forward_bf16(
        self,
        embed_out: torch.Tensor,
        pos_norm: torch.Tensor,
    ) -> torch.Tensor:
        t = int(embed_out.shape[0])
        k_pipe, p2p_cores, chunks = self._plan_bf16_chunks(t)
        use_2stream = k_pipe > 1
        max_chunk_t = max(e - s for s, e in chunks)
        scr, is_ephemeral = self._acquire_scratch(t, max_chunk_t)

        main_stream = torch.npu.current_stream()
        p2p_stream = self.p2p_stream

        x_bf_ring = (scr["x_bf_0"][:t], scr["x_bf_1"][:t])
        x1_bf = scr["x1_bf"][:t]
        res_bf = scr["res_bf"][:t]
        res_bf.copy_(embed_out)
        attn_slab = scr["attn_slab"]

        p0 = self.plans[0]
        self.ext.run_rmsnorm_m1(embed_out, p0.in_norm_w, x_bf_ring[0], p0.in_norm_eps, True)
        self.stats["local_rmsnorm_m1"] += 1

        prev_ev_p2: list[torch.npu.Event] | None = None
        live_dn_prev: list[torch.Tensor | None] = [None] * k_pipe
        aux_layers = tuple(
            int(x) for x in (getattr(self.model, "aux_hidden_state_layers", ()) or ())
        )
        aux_set = set(aux_layers)
        aux_hidden_states: list[torch.Tensor] = []
        if 0 in aux_set:
            aux_hidden_states.append(embed_out.clone())

        for layer_idx, lp in enumerate(self.plans):
            rb = layer_idx & 1
            x_cur = x_bf_ring[rb]
            x_nxt = x_bf_ring[1 - rb]
            ev_wo = self._ev_wo[rb]
            ev_p1 = self._ev_sp1[rb]
            ev_dn = self._ev_dn[rb]
            ev_p2 = self._ev_sp2[rb]

            if lp.layer_type == "linear_attention":
                gdn_qkv, gdn_z, gdn_b, gdn_a, gdn_out = self._slice_gdn_views(
                    attn_slab, t, lp.gdn_qkv_cols, lp.gdn_nv_local, lp.gdn_vd
                )
                attn = lp.attn_mod
                nk_k = lp.gdn_nk_local if lp.gdn_gqa_interleaved else 1
                kd_k = lp.gdn_kd if lp.gdn_gqa_interleaved else (lp.gdn_nk_local * lp.gdn_kd)
                batch_ba = (
                    _PREFILL_BATCH_BA
                    and k_pipe > 1
                    and (
                        lp.gdn_split_qkvz_mode == "qkv_z_ba"
                        or ((not lp.gdn_gqa_interleaved) and self._can_skip_gqa_ba)
                    )
                )

                for c, (s, e) in enumerate(chunks):
                    if prev_ev_p2 is not None:
                        main_stream.wait_event(prev_ev_p2[c])
                        live_dn_prev[c] = None
                    xc = x_cur[s:e]
                    if lp.gdn_split_qkvz_mode == "qkvz_ba":
                        qkvz_c = self._bf16_mm(attn.in_proj_qkvz, xc)
                        if batch_ba:
                            self.ext.run_split_qkvzba_gqa_m1(
                                qkvz_c,
                                self._empty_bf16,
                                gdn_qkv[s:e],
                                gdn_z[s:e],
                                self._empty_bf16,
                                self._empty_bf16,
                                nk_k,
                                lp.gdn_nv_local,
                                kd_k,
                                lp.gdn_vd,
                            )
                            del qkvz_c
                        else:
                            ba_c = self._bf16_mm(attn.in_proj_ba, xc)
                            self.ext.run_split_qkvzba_gqa_m1(
                                qkvz_c,
                                ba_c,
                                gdn_qkv[s:e],
                                gdn_z[s:e],
                                gdn_b[s:e],
                                gdn_a[s:e],
                                nk_k,
                                lp.gdn_nv_local,
                                kd_k,
                                lp.gdn_vd,
                            )
                            del qkvz_c, ba_c
                        self.stats["qkvzba_m1"] += 1
                    else:
                        qkv_c = self._bf16_mm(attn.in_proj_qkv, xc)
                        z_c = self._bf16_mm(attn.in_proj_z, xc)
                        gdn_qkv[s:e].copy_(qkv_c)
                        gdn_z[s:e].copy_(z_c.view(e - s, lp.gdn_nv_local, lp.gdn_vd))
                        if batch_ba:
                            del qkv_c, z_c
                        else:
                            ba_c = self._bf16_mm(attn.in_proj_ba, xc)
                            self.ext.run_split_ba_m1(ba_c, gdn_b[s:e], gdn_a[s:e])
                            del qkv_c, ba_c, z_c
                            self.stats["qkvzba_m1"] += 1

                if batch_ba:
                    ba_all = self._bf16_mm(attn.in_proj_ba, x_cur)
                    self.ext.run_split_ba_m1(ba_all, gdn_b, gdn_a)
                    del ba_all
                    self.stats["qkvzba_m1"] += 1

                torch.ops.vllm.pypto_qwen_gdn_attention_core(
                    gdn_qkv, gdn_b, gdn_a, gdn_z, gdn_out, attn.prefix
                )
                ao_cols = lp.gdn_nv_local * lp.gdn_vd
                attn_out = gdn_out.view(t, ao_cols)
                fa_gate = None
                fa_gated = None
            else:
                q_el = lp.fa_nq * lp.fa_hd
                kv_el = lp.fa_nkv * lp.fa_hd
                fa_q, fa_k, fa_v, fa_gate, fa_gated = self._slice_fa_views(
                    attn_slab, t, q_el, kv_el, lp.fa_has_gate
                )
                attn = lp.attn_mod

                for c, (s, e) in enumerate(chunks):
                    if prev_ev_p2 is not None:
                        main_stream.wait_event(prev_ev_p2[c])
                        live_dn_prev[c] = None
                    qkv_c = self._bf16_mm(attn.qkv_proj, x_cur[s:e])
                    pos_c = pos_norm[s:e] if pos_norm.ndim == 1 else pos_norm[:, s:e]
                    self.ext.run_split_qkv_rmsnorm_mrope_m1(
                        qkv_c,
                        lp.fa_q_norm_w,
                        lp.fa_k_norm_w,
                        lp.fa_cs_cache,
                        pos_c,
                        lp.fa_mrope_pat,
                        fa_q[s:e],
                        fa_k[s:e],
                        fa_v[s:e],
                        fa_gate[s:e] if fa_gate is not None else None,
                        lp.fa_nq,
                        lp.fa_nkv,
                        lp.fa_hd,
                        lp.fa_rope_dim,
                        lp.fa_eps,
                        True,
                        True,
                        True,
                    )
                    del qkv_c
                    self.stats["mrope_m1"] += 1

                attn_out = attn.attn(fa_q, fa_k, fa_v)
                ao_cols = q_el
                if attn_out.ndim != 2 or attn_out.shape[1] != ao_cols or not attn_out.is_contiguous():
                    attn_out = attn_out.reshape(t, ao_cols).contiguous()

            live_o: list[torch.Tensor | None] = [None] * k_pipe
            for c, (s, e) in enumerate(chunks):
                if fa_gate is not None and fa_gated is not None:
                    self.ext.run_sigmoid_mul_gate_m1(attn_out[s:e], fa_gate[s:e], fa_gated[s:e])
                    self.stats["fia_gate_m1"] += 1
                    ao_src = fa_gated[s:e]
                else:
                    ao_src = attn_out[s:e]
                o_c = self._bf16_mm(lp.out_proj, ao_src)
                if use_2stream:
                    live_o[c] = o_c
                    ev_wo[c].record(main_stream)
                    with torch.npu.stream(p2p_stream):
                        p2p_stream.wait_event(ev_wo[c])
                        self.ext.run_p2p_allreduce_rmsnorm_m1(
                            o_c,
                            res_bf[s:e],
                            lp.post_norm_w,
                            x1_bf[s:e],
                            res_bf[s:e],
                            lp.post_norm_eps,
                            True,
                            p2p_cores,
                        )
                        self.stats["p2p_allreduce_rmsnorm_m1"] += 1
                        ev_p1[c].record(p2p_stream)
                else:
                    self.ext.run_p2p_allreduce_rmsnorm_m1(
                        o_c,
                        res_bf[s:e],
                        lp.post_norm_w,
                        x1_bf[s:e],
                        res_bf[s:e],
                        lp.post_norm_eps,
                        True,
                        0,
                    )
                    del o_c
                    self.stats["p2p_allreduce_rmsnorm_m1"] += 1

            if lp.layer_type == "full_attention":
                del attn_out

            is_last = layer_idx == self.num_layers - 1
            aux_bf_t: torch.Tensor | None = (
                torch.empty((t, self.hidden_size), dtype=torch.bfloat16, device=self.device)
                if ((layer_idx + 1) in aux_set)
                else None
            )
            next_norm_w = self.plans[layer_idx + 1].in_norm_w if not is_last else self.final_norm_w
            next_norm_eps = self.plans[layer_idx + 1].in_norm_eps if not is_last else self.final_eps
            live_dn_cur: list[torch.Tensor | None] = [None] * k_pipe

            for c, (s, e) in enumerate(chunks):
                if use_2stream:
                    main_stream.wait_event(ev_p1[c])
                    live_o[c] = None
                gu_c = self._bf16_mm(lp.gate_up_proj, x1_bf[s:e])
                sw_c = torch_npu.npu_swiglu(gu_c, dim=-1)
                del gu_c
                dn_c = self._bf16_mm(lp.down_proj, sw_c)
                del sw_c
                if use_2stream:
                    live_dn_cur[c] = dn_c
                    ev_dn[c].record(main_stream)
                    with torch.npu.stream(p2p_stream):
                        p2p_stream.wait_event(ev_dn[c])
                        self.ext.run_p2p_allreduce_rmsnorm_m1(
                            dn_c,
                            res_bf[s:e],
                            next_norm_w,
                            x_nxt[s:e],
                            res_bf[s:e],
                            next_norm_eps,
                            True,
                            p2p_cores,
                        )
                        self.stats["p2p_allreduce_rmsnorm_m1"] += 1
                        if aux_bf_t is not None:
                            aux_bf_t[s:e].copy_(res_bf[s:e])
                        ev_p2[c].record(p2p_stream)
                else:
                    self.ext.run_p2p_allreduce_rmsnorm_m1(
                        dn_c,
                        res_bf[s:e],
                        next_norm_w,
                        x_nxt[s:e],
                        res_bf[s:e],
                        next_norm_eps,
                        True,
                        0,
                    )
                    del dn_c
                    self.stats["p2p_allreduce_rmsnorm_m1"] += 1
                    if aux_bf_t is not None:
                        aux_bf_t[s:e].copy_(res_bf[s:e])

            if aux_bf_t is not None:
                aux_hidden_states.append(aux_bf_t)
            prev_ev_p2 = ev_p2 if use_2stream else None
            live_dn_prev = live_dn_cur

        if prev_ev_p2 is not None:
            for c in range(k_pipe):
                main_stream.wait_event(prev_ev_p2[c])
                live_dn_prev[c] = None
        final_rb = self.num_layers & 1
        out = x_bf_ring[final_rb].clone()
        if is_ephemeral:
            scr.clear()
        if aux_hidden_states:
            return out, aux_hidden_states
        return out

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            embed_out = inputs_embeds
        else:
            embed_out = self.model.embed_input_ids(input_ids)
        if not embed_out.is_contiguous():
            embed_out = embed_out.contiguous()
        pos_norm = self._prepare_positions(positions)

        self.stats["prefill_mega_calls"] += 1
        if getattr(self, "_last_can_run_mixed", False) and "prefill_mega_mixed_calls" in self.stats:
            self.stats["prefill_mega_mixed_calls"] += 1
        if self.mode == "w8a8_dyn":
            return self._forward_w8a8(embed_out, pos_norm)
        return self._forward_bf16(embed_out, pos_norm)


def try_build_prefill_mega_engine(
    root_mod: Any,
    ext: Any,
    stats_dict: dict[str, int],
) -> PyPtoPrefillMegaEngine | None:
    """Inspect a loaded vLLM Qwen3.5 / Qwen3.8 model and attach PyPtoPrefillMegaEngine."""
    if root_mod is None or ext is None or not ext.is_p2p_ready():
        return None
    tp_size = int(get_tp_group().world_size)
    if tp_size < 2 or tp_size > 8:
        return None

    candidates = [
        getattr(getattr(root_mod, "language_model", None), "model", None),
        getattr(root_mod, "model", None),
        root_mod,
    ]
    seen: set[int] = set()
    for inner in candidates:
        if inner is None or id(inner) in seen:
            continue
        seen.add(id(inner))
        parsed = _inspect_model_for_prefill_mega(inner)
        if parsed is None:
            continue
        mode, plans, hidden_size, final_eps = parsed
        engine = PyPtoPrefillMegaEngine(
            inner, ext, mode, plans, hidden_size, final_eps, stats_dict
        )
        inner._pypto_prefill_mega_engine = engine
        logger.info(
            "Attached PyPtoPrefillMegaEngine (mode=%s, layers=%d, H=%d, TP=%d, min_T=%d, p2p_cores=%d)",
            mode,
            len(plans),
            hidden_size,
            tp_size,
            _PREFILL_MEGA_MIN_TOKENS,
            _PREFILL_P2P_CORES,
        )
        return engine
    return None
