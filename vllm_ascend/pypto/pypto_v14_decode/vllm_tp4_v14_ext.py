"""V14 Ultra-Mega SHMEM + Zero-Copy FRACTAL_NZ Non-Invasive vLLM-Ascend v0.30.0 WorkerExtension for DSpark K=7 (TP=4).

Strictly optimizes ONLY the target verify path (DSpark 5-layer draft model remains 100% untouched native vLLM-Ascend):
  1. Zero-Copy Untouched `FRACTAL_NZ` (`TILEOP_NZ`) weights across all 64 layers:
     - ZERO weight format mutation (`_inplace_nd_share` removed) -> vLLM Prefill stays 100% native `FRACTAL_NZ`,
       eliminating V12's +4.3% to +7.6% Prefill TTFT regression completely!
  2. In-Kernel Direct-HCCS SHMEM Mega-Kernels (`K_GDN2GDN_MEGA`, `K_GDN2FA_MEGA`, `K_FA2GDN_MEGA`):
     - 3 compiled mega-kernels per bucket x 4 buckets (`B = 1, 2, 4, 8`) = 12 total kernels (same HBM count as V12!).
     - Single shared device workspace tensor across all 12 kernels (`stitch_max=6`, `device_sched_mode=1`).
     - Deterministic zero-barrier ping-pong TP4 SHMEM AllReduce (`bfly` for T<=16, `dual_bfly` for T>=32, skew==0.0).
     - Eliminates 111 PyPTO launches, 126 HCCL_strict calls, 60 native FA o_proj launches, and 252 GM AR round-trips!
  3. Dedicated `B = 1 (T = 8)` bucket + 100% `prep_graph` coverage for ALL `B_act = 1..8`:
     - Eliminates 2x wasted compute on `20K+300 C1` & `LongBench C4` and hits `prep_graph` on every active batch size.
  4. Zero-Copy `LBNHC` FA KV cache + Zero-Copy `aux_hidden_states` capture for DSpark K=7 `(2, 17, 32, 47, 62)`.
"""

import gc
import logging
import math
import os
import sys
import time
import torch
import torch.distributed as dist
import torch_npu

logging.getLogger("torch_npu.npugraph").setLevel(logging.WARNING)
logging.getLogger("torch_npu").setLevel(logging.WARNING)

from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update, recurrent_gated_delta_rule
from vllm.distributed import get_pcp_group
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata, GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm_ascend.attention.utils import (
    AscendCommonAttentionMetadata,
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.compilation.updatable_graph import UpdatableGraph, register_task, ContextSource
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import record_attention_compute_start
from vllm_ascend.ops.gdn import (
    AscendGatedDeltaNetAttention,
    _flatten_recurrent_state_indices,
    _get_fla_gdn_prefill_op,
    _normalize_causal_cache_indices,
    _rearrange_decode_qkv,
    _split_head_first_conv_output,
)
from vllm_ascend.ops.gdn_attn_builder import GDNSpecCausalConv1dMetadata, GDNSpecDecodeMetadata
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule
from vllm_ascend.ops.triton.fla.utils import clear_ssm_states
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states, scatter_ssm_states_


def _run_gdn_core_mixed(
    la,
    g_kv,
    conv_weights_T: torch.Tensor,
    conv_bias,
    attn_metadata: GDNAttentionMetadata,
    mixed_qkv: torch.Tensor,
    g_12: torch.Tensor,
    beta_12: torch.Tensor,
    n_k_tp: int,
    n_v_tp: int,
    d_gdn: int,
    max_spec_q: int,
) -> torch.Tensor:
    """Exact mixed prefill + decode + spec-decode GDN core matching vllm_ascend/ops/gdn.py,
    reusing PyPTO-precomputed (g_12, beta_12) without redundant fused_gdn_gating.
    Returns [T_act, n_v_tp, d_gdn] BF16."""
    wait_for_kv_layer_from_connector(la.prefix)
    record_attention_compute_start()

    num_actual_tokens = int(attn_metadata.num_actual_tokens)
    mixed_qkv = mixed_qkv[:num_actual_tokens]
    g = g_12[:num_actual_tokens].unsqueeze(0)
    beta = beta_12[:num_actual_tokens].unsqueeze(0)

    spec_sequence_masks = attn_metadata.spec_sequence_masks
    spec_token_indx = attn_metadata.spec_token_indx
    non_spec_token_indx = attn_metadata.non_spec_token_indx
    spec_state_indices_tensor = attn_metadata.spec_state_indices_tensor
    non_spec_state_indices_tensor = attn_metadata.non_spec_state_indices_tensor
    conv_state = g_kv[0]
    ssm_state = g_kv[1]
    kw = n_k_tp * d_gdn
    vw = n_v_tp * d_gdn
    conv_head_num = (2 * n_k_tp + n_v_tp) if (d_gdn % 16 == 0) else 0
    act = "silu" if getattr(la, "activation", True) else None

    if spec_sequence_masks is not None:
        if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            mixed_qkv_spec = mixed_qkv
            mixed_qkv_non_spec = None
        else:
            mixed_qkv_spec = mixed_qkv.index_select(0, spec_token_indx)
            mixed_qkv_non_spec = mixed_qkv.index_select(0, non_spec_token_indx)
    else:
        mixed_qkv_spec = None
        mixed_qkv_non_spec = mixed_qkv

    # 1.1: Spec-decode conv1d_update
    spec_causal_conv1d_meta = None
    if spec_sequence_masks is not None:
        spec_causal_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
        output_spec = torch.empty_like(mixed_qkv_spec)
        mixed_qkv_spec = causal_conv1d_update(
            mixed_qkv_spec,
            conv_state,
            conv_weights_T,
            bias=conv_bias,
            activation=act,
            conv_state_indices=_normalize_causal_cache_indices(spec_causal_conv1d_meta.cache_indices),
            num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens,
            query_start_loc=spec_causal_conv1d_meta.query_start_loc,
            max_query_len=max_spec_q,
            null_block_id=0,
            out=output_spec,
        )

    split_conv = (
        spec_sequence_masks is None
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes > 0
    )
    decode_conv_qkv = None

    # 1.2: Prefill / non-spec decode conv1d
    if attn_metadata.num_prefills > 0:
        if mixed_qkv_non_spec is not None:
            non_spec_causal_conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
            query_start_loc_opt = non_spec_causal_conv1d_meta.query_start_loc
            cache_indices_opt = non_spec_causal_conv1d_meta.cache_indices
            initial_state_mode_opt = non_spec_causal_conv1d_meta.initial_state_mode
            if split_conv:
                num_decodes = attn_metadata.num_decodes
                num_decode_tokens = attn_metadata.num_decode_tokens
                decode_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
                decode_input = mixed_qkv_non_spec[:num_decode_tokens]
                decode_output = causal_conv1d_update(
                    decode_input,
                    conv_state,
                    conv_weights_T,
                    bias=conv_bias,
                    activation=act,
                    conv_state_indices=_normalize_causal_cache_indices(decode_meta.cache_indices[:num_decodes]),
                    query_start_loc=decode_meta.query_start_loc[: num_decodes + 1],
                    max_query_len=1,
                    null_block_id=0,
                    out=torch.empty_like(decode_input),
                )
                decode_conv_qkv = _rearrange_decode_qkv(decode_output, kw, vw, d_gdn, d_gdn)
                mixed_qkv_non_spec = mixed_qkv_non_spec[num_decode_tokens:]
                query_start_loc_opt = attn_metadata.prefill_query_start_loc
                cache_indices_opt = cache_indices_opt[num_decodes:]
                if initial_state_mode_opt is not None:
                    initial_state_mode_opt = initial_state_mode_opt[num_decodes:]
            mixed_qkv_non_spec = causal_conv1d_fn(
                mixed_qkv_non_spec,
                conv_weights_T,
                conv_bias,
                conv_states=conv_state,
                query_start_loc=query_start_loc_opt,
                cache_indices=_normalize_causal_cache_indices(cache_indices_opt),
                has_initial_state=initial_state_mode_opt,
                activation=act,
                pad_slot_id=PAD_SLOT_ID,
                null_block_id=0,
                head_num=conv_head_num,
            )
    elif attn_metadata.num_decodes > 0:
        non_spec_causal_conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
        output_non_spec = torch.empty_like(mixed_qkv_non_spec)
        mixed_qkv_non_spec = causal_conv1d_update(
            mixed_qkv_non_spec,
            conv_state,
            conv_weights_T,
            bias=conv_bias,
            activation=act,
            conv_state_indices=_normalize_causal_cache_indices(non_spec_causal_conv1d_meta.cache_indices),
            query_start_loc=non_spec_causal_conv1d_meta.query_start_loc,
            max_query_len=1,
            null_block_id=0,
            out=output_non_spec,
        )
    else:
        mixed_qkv_non_spec = None

    if mixed_qkv_spec is not None:
        query_spec, key_spec, value_spec = _rearrange_decode_qkv(mixed_qkv_spec, kw, vw, d_gdn, d_gdn)
    else:
        query_spec = key_spec = value_spec = None

    # Fast Bit-Exact Direct-BNSD Prefill Path:
    # causal_conv1d_fn(..., head_num=conv_head_num) ALREADY outputs contiguous [2*n_k_tp + n_v_tp, T, D] (BNSD)!
    # Directly run 1 fused l2norm_fwd on qk=conv_out[:2*n_k_tp] and pass zero-copy BNSD views to fla_gdn_prefill_op,
    # eliminating 6 redundant BNSD->BSND->BNSD transposes+copies and 1 redundant l2norm_fwd per layer!
    if (
        spec_sequence_masks is None
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes == 0
        and conv_head_num > 0
        and mixed_qkv_non_spec is not None
        and get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL)
    ):
        fla_gdn_prefill_op = _get_fla_gdn_prefill_op()
        if fla_gdn_prefill_op is not None:
            qk_bnsd = l2norm_fwd(mixed_qkv_non_spec[: 2 * n_k_tp])
            q_bnsd = qk_bnsd[:n_k_tp].unsqueeze(0)
            k_bnsd = qk_bnsd[n_k_tp:].unsqueeze(0)
            v_bnsd = mixed_qkv_non_spec[2 * n_k_tp :].unsqueeze(0)
            prebuilt_meta = attn_metadata.non_spec_prefill_metadata.chunk
            initial_state = gather_ssm_states(
                ssm_state,
                attn_metadata.prefill_state_indices,
                attn_metadata.prefill_has_initial_state,
            ).contiguous()
            cu_seqlens = prebuilt_meta.cu_seqlens_host
            chunk_indices = prebuilt_meta.chunk_indices_chunk64_host
            keep_meta = prebuilt_meta.keep_meta
            if keep_meta is not None:
                cu_seqlens = prebuilt_meta.cu_seqlens_kern
                initial_state_kern = initial_state[keep_meta].transpose(-1, -2).contiguous()
            else:
                initial_state_kern = initial_state.transpose(-1, -2).contiguous()
            core_attn_out_non_spec, final_state, *_ = fla_gdn_prefill_op(
                q_bnsd,
                k_bnsd,
                v_bnsd,
                g.to(torch.float32).contiguous(),
                beta.to(v_bnsd.dtype).contiguous(),
                initial_state=initial_state_kern,
                output_final_state=True,
                chunk_size=64,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                scale=d_gdn ** -0.5,
                layout="BNSD",
                use_exp2=False,
                use_qk_l2norm_in_kernel=False,
                allow_neg_eigval=False,
                disable_recompute=True,
                state_v_first=False,
            )
            if keep_meta is not None:
                full_final_state = initial_state.transpose(-1, -2).contiguous()
                full_final_state[keep_meta] = final_state
                final_state = full_final_state
            scatter_ssm_states_(
                ssm_state,
                attn_metadata.prefill_state_indices,
                final_state.transpose(-1, -2).contiguous().to(ssm_state.dtype).contiguous(),
            )
            maybe_save_kv_layer_to_connector("", [])
            return core_attn_out_non_spec.squeeze(0).contiguous()

    if attn_metadata.num_prefills > 0 and mixed_qkv_non_spec is not None and conv_head_num:
        query_non_spec, key_non_spec, value_non_spec = _split_head_first_conv_output(
            mixed_qkv_non_spec, n_k_tp, n_v_tp
        )
    elif attn_metadata.num_prefills == 0 and mixed_qkv_non_spec is not None:
        query_non_spec, key_non_spec, value_non_spec = _rearrange_decode_qkv(
            mixed_qkv_non_spec, kw, vw, d_gdn, d_gdn
        )
    elif mixed_qkv_non_spec is not None:
        query_non_spec, key_non_spec, value_non_spec = la.rearrange_mixed_qkv(mixed_qkv_non_spec)
    else:
        query_non_spec = key_non_spec = value_non_spec = None

    # 2. Split precomputed g & beta
    if spec_sequence_masks is not None:
        if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
            g_spec, beta_spec = g, beta
            g_non_spec = beta_non_spec = None
        else:
            g_spec = g.index_select(1, spec_token_indx)
            beta_spec = beta.index_select(1, spec_token_indx)
            g_non_spec = g.index_select(1, non_spec_token_indx)
            beta_non_spec = beta.index_select(1, non_spec_token_indx)
    else:
        g_spec = beta_spec = None
        g_non_spec, beta_non_spec = g, beta

    split_non_spec = (
        spec_sequence_masks is None
        and attn_metadata.num_prefills > 0
        and attn_metadata.num_decodes > 0
    )
    num_decode_tokens = attn_metadata.num_decode_tokens
    scale = d_gdn ** -0.5

    # 2.1: Spec-decode recurrent GDN
    if spec_sequence_masks is not None:
        actual_seq_lengths = attn_metadata.spec_decode_metadata.actual_seq_lengths
        query_spec = l2norm_fwd(query_spec)
        key_spec = l2norm_fwd(key_spec)
        core_attn_out_spec = recurrent_gated_delta_rule(
            query_spec.squeeze(0),
            key_spec.squeeze(0),
            value_spec.squeeze(0),
            ssm_state,
            g=g_spec.squeeze(0),
            beta=beta_spec.squeeze(0),
            scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=_flatten_recurrent_state_indices(
                spec_state_indices_tensor,
                query_spec.shape[1],
                spec_causal_conv1d_meta.query_start_loc,
            ),
            num_accepted_tokens=spec_causal_conv1d_meta.num_accepted_tokens.to(torch.int32),
        ).unsqueeze(0)
    else:
        core_attn_out_spec = None

    # 2.2: Non-spec decode part in mixed non-spec batches
    if split_non_spec:
        if split_conv:
            query_decode, key_decode, value_decode = decode_conv_qkv
        else:
            query_decode = query_non_spec[:, :num_decode_tokens]
            key_decode = key_non_spec[:, :num_decode_tokens]
            value_decode = value_non_spec[:, :num_decode_tokens]
        actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
        query_decode = l2norm_fwd(query_decode.contiguous())
        key_decode = l2norm_fwd(key_decode.contiguous())
        core_attn_out_decode = recurrent_gated_delta_rule(
            query_decode.squeeze(0),
            key_decode.squeeze(0),
            value_decode.squeeze(0),
            ssm_state,
            g=g_non_spec[:, :num_decode_tokens].squeeze(0),
            beta=beta_non_spec[:, :num_decode_tokens].squeeze(0),
            scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=_flatten_recurrent_state_indices(
                non_spec_state_indices_tensor,
                num_decode_tokens,
            ),
        ).unsqueeze(0)
    else:
        core_attn_out_decode = None

    # 2.3: Prefill / pure non-spec decode GDN
    if attn_metadata.num_prefills > 0:
        prefill_query_start_loc = attn_metadata.prefill_query_start_loc
        prefill_state_indices = attn_metadata.prefill_state_indices
        prefill_has_initial_state = attn_metadata.prefill_has_initial_state
        if split_non_spec:
            if not split_conv:
                query_non_spec = query_non_spec[:, num_decode_tokens:]
                key_non_spec = key_non_spec[:, num_decode_tokens:]
                value_non_spec = value_non_spec[:, num_decode_tokens:]
            g_non_spec = g_non_spec[:, num_decode_tokens:]
            beta_non_spec = beta_non_spec[:, num_decode_tokens:]

        use_fla_gdn_prefill = get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL)
        fla_gdn_prefill_op = _get_fla_gdn_prefill_op() if use_fla_gdn_prefill else None
        use_fused_chunk = (
            fla_gdn_prefill_op is None
            and AscendGatedDeltaNetAttention._probe_fused_chunk()
        )
        if fla_gdn_prefill_op is not None:
            initial_state = gather_ssm_states(ssm_state, prefill_state_indices, prefill_has_initial_state)
            core_attn_out_non_spec, last_recurrent_state = DeviceOperator.fla_gdn_prefill(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                scale=scale,
                prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                fused_fwd=fla_gdn_prefill_op,
            )
            scatter_ssm_states_(
                ssm_state,
                prefill_state_indices,
                last_recurrent_state.to(ssm_state.dtype).contiguous(),
            )
        elif use_fused_chunk:
            initial_state = gather_ssm_states(
                ssm_state, prefill_state_indices, prefill_has_initial_state, output_dtype=torch.bfloat16
            )
            core_attn_out_non_spec, last_recurrent_state = AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                cu_seqlens=prefill_query_start_loc,
                scale=scale,
            )
            scatter_ssm_states_(ssm_state, prefill_state_indices, last_recurrent_state)
        else:
            initial_state = ssm_state[prefill_state_indices].transpose(-1, -2).contiguous()
            clear_ssm_states(initial_state, prefill_has_initial_state)
            core_attn_out_non_spec, last_recurrent_state = chunk_gated_delta_rule(
                q=query_non_spec,
                k=key_non_spec,
                v=value_non_spec,
                g=g_non_spec,
                beta=beta_non_spec,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=prefill_query_start_loc,
                prebuilt_meta=attn_metadata.non_spec_prefill_metadata.chunk,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            ssm_state[prefill_state_indices] = (
                last_recurrent_state.transpose(-1, -2).contiguous().to(ssm_state.dtype)
            )
        if split_non_spec:
            core_attn_out_non_spec = torch.cat([core_attn_out_decode, core_attn_out_non_spec], dim=1)
    elif attn_metadata.num_decodes > 0:
        actual_seq_lengths = attn_metadata.non_spec_decode_metadata.actual_seq_lengths
        query_non_spec = l2norm_fwd(query_non_spec)
        key_non_spec = l2norm_fwd(key_non_spec)
        core_attn_out_non_spec = recurrent_gated_delta_rule(
            query_non_spec.squeeze(0),
            key_non_spec.squeeze(0),
            value_non_spec.squeeze(0),
            ssm_state,
            g=g_non_spec.squeeze(0),
            beta=beta_non_spec.squeeze(0),
            scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=_flatten_recurrent_state_indices(
                non_spec_state_indices_tensor,
                num_decode_tokens,
            ),
        ).unsqueeze(0)
    else:
        core_attn_out_non_spec = None

    # 3. Merge spec & non-spec outputs
    if spec_sequence_masks is not None and core_attn_out_non_spec is not None:
        merged_out = torch.empty(
            (1, num_actual_tokens, n_v_tp, d_gdn),
            dtype=core_attn_out_non_spec.dtype,
            device=core_attn_out_non_spec.device,
        )
        merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
        merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
        out = merged_out.squeeze(0)
    elif spec_sequence_masks is not None:
        out = core_attn_out_spec.squeeze(0)
    else:
        out = core_attn_out_non_spec.squeeze(0)
    maybe_save_kv_layer_to_connector("", [])
    return out.contiguous()


def _to_nd(t: torch.Tensor) -> torch.Tensor:
    x = t.detach()
    try:
        if torch_npu.get_npu_format(x) != 2:
            x = torch_npu.npu_format_cast(x, 2)
    except Exception:
        pass
    return x.contiguous()


def _ensure_nz_readonly(t: torch.Tensor, expected_shape: tuple[int, int]) -> torch.Tensor:
    """Return a FRACTAL_NZ (format=29) tensor without mutating the original vLLM parameter."""
    x = t.detach()
    assert tuple(x.shape) == expected_shape, f"Expected weight shape {expected_shape}, got {tuple(x.shape)}"
    if torch_npu.get_npu_format(x) == 29:
        return x
    return torch_npu.npu_format_cast(x.contiguous(), 29)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


# All 10 patched PyPTO runtime optimization flags (mem-reuse + TPOT/AICPU scheduling).
# Must be defaulted BEFORE `import pypto` so `libtile_fwk` reads them on first init/launch.
_DEFAULT_PYPTO_RT_ENV: tuple[tuple[str, str], ...] = (
    # Memory reuse & HBM trimming (-1.5 to -2.5 GiB HBM per card)
    ("PYPTO_SHARED_RING_BUFFER", "1"),
    ("PYPTO_TRIM_EMBEDDED_CF_CACHE", "1"),
    ("PYPTO_FREE_ON_DESTROY", "1"),
    # TPOT & AICPU scheduling (-16 to -26 ms/step on V14-2K across 63 mega-launches)
    ("PYPTO_SHMEM_HOST_ARENA", "1"),
    ("PYPTO_FAST_CTRL_ENTRY", "1"),
    ("PYPTO_EARLY_STOP_BEFORE_RESTORE", "1"),
    ("PYPTO_FAST_SCHE_ALLOC", "1"),
    ("PYPTO_SKIP_RESERVED_CPU_CALL", "1"),
    ("PYPTO_SKIP_RING_EVENTS", "1"),
    ("PYPTO_LAUNCH_EARLY_MODE", "1"),
)


def apply_default_pypto_runtime_env() -> dict[str, str]:
    """Auto-default all 10 patched PyPTO runtime optimization env vars via setdefault.

    Preserves any explicit caller override (e.g. `PYPTO_LAUNCH_EARLY_MODE=0`),
    while preventing silent +16~26 ms/step TPOT & +2 GiB HBM regressions when omitted.
    """
    active: dict[str, str] = {}
    for k, v in _DEFAULT_PYPTO_RT_ENV:
        active[k] = os.environ.setdefault(k, v)
    return active


def _detect_patched_pypto_runtime(pypto_mod) -> tuple[bool, str, str]:
    """Return (has_tpot_memreuse_patch, pypto_file, pypto_version) by inspecting loaded pypto libs."""
    pypto_file = str(getattr(pypto_mod, "__file__", "unknown"))
    pypto_ver = str(getattr(pypto_mod, "__version__", "unknown"))
    has_patch = False
    try:
        lib_dir = os.path.join(os.path.dirname(os.path.abspath(pypto_file)), "lib")
        if os.path.isdir(lib_dir):
            for root, _dirs, files in os.walk(lib_dir):
                for fn in files:
                    if ".so" not in fn:
                        continue
                    fp = os.path.join(root, fn)
                    try:
                        with open(fp, "rb") as f:
                            blob = f.read()
                        if b"PYPTO_LAUNCH_EARLY_MODE" in blob and b"PYPTO_SHARED_RING_BUFFER" in blob:
                            has_patch = True
                            break
                    except OSError:
                        continue
                if has_patch:
                    break
    except Exception:
        pass
    return has_patch, pypto_file, pypto_ver


def _probe_m1_ext():
    """Return the already-initialized Mechanism 1 `_gdn_pypto_ext` module if available, else None.

    Never auto-initializes or mutates global state (safe in official/non-M1 runs).
    """
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name == "gdn_pypto_v030_worker" or mod_name.endswith(".gdn_pypto_v030_worker"):
            backend = getattr(mod, "_BACKEND", None)
            ext = getattr(mod, "_EXT", None)
            if backend == "pypto_mech1" and ext is not None:
                return ext
    ext = sys.modules.get("_gdn_pypto_ext")
    if ext is not None and hasattr(ext, "run_mtp_decode_m1"):
        try:
            ffts_ok = hasattr(ext, "get_ffts_addr") and int(ext.get_ffts_addr()) != 0
            p2p_ok = hasattr(ext, "is_p2p_ready") and bool(ext.is_p2p_ready())
            if ffts_ok or p2p_ok:
                return ext
        except Exception:
            return None
    return None


def _can_mech1_direct_state_io(conv_state: torch.Tensor, ssm_state: torch.Tensor) -> bool:
    """True when Ascend C Mechanism 1 `MegaGdnMtpDecode` can address conv_state & ssm_state in-place."""
    if conv_state is None or ssm_state is None:
        return False
    if conv_state.ndim != 3 or ssm_state.ndim != 4:
        return False
    if conv_state.dtype != torch.bfloat16:
        return False
    if ssm_state.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return False
    conv_inner_ok = (
        conv_state.stride(2) == 1
        and conv_state.stride(1) == conv_state.shape[2]
        and conv_state.stride(0) >= conv_state.shape[1] * conv_state.shape[2]
        and (conv_state.stride(0) * conv_state.element_size()) % 32 == 0
    )
    ssm_inner_ok = (
        ssm_state.stride(3) == 1
        and ssm_state.stride(2) == ssm_state.shape[3]
        and ssm_state.stride(1) == ssm_state.shape[2] * ssm_state.shape[3]
        and ssm_state.stride(0) >= ssm_state.shape[1] * ssm_state.shape[2] * ssm_state.shape[3]
        and (ssm_state.stride(0) * ssm_state.element_size()) % 32 == 0
    )
    return bool(conv_inner_ok and ssm_inner_ok)


def _resolve_v14_buckets(
    batch_sizes_arg,
    Q: int,
    dev: torch.device,
    tp_dev_grp,
    kernel_mode: str,
    sched_max_seqs: int,
) -> tuple[tuple[int, ...], str]:
    """Resolve V14 decode batch buckets with env override + TP4-synced HBM-safe `auto` mode.

    Env precedence:
      `GDN_PYPTO_V14_BUCKETS` > `GDN_PYPTO_V14_BATCH_SIZES` (when arg is None) > `PYPTO_V14_BATCH_SIZES` > arg.
    Accepts comma-separated ints (e.g. "1,4,8,16", "1,4,8,16,32") or "auto".
    """
    raw_spec = None
    src = "arg"
    env_buckets = os.environ.get("GDN_PYPTO_V14_BUCKETS", "").strip()
    if env_buckets:
        raw_spec = env_buckets
        src = "env:GDN_PYPTO_V14_BUCKETS"
    elif isinstance(batch_sizes_arg, str) and batch_sizes_arg.strip():
        raw_spec = batch_sizes_arg.strip()
        src = "arg:str"
    elif batch_sizes_arg is None:
        for env_k in ("GDN_PYPTO_V14_BATCH_SIZES", "PYPTO_V14_BATCH_SIZES"):
            val = os.environ.get(env_k, "").strip()
            if val:
                raw_spec = val
                src = f"env:{env_k}"
                break

    if raw_spec is not None and raw_spec.lower() == "auto":
        min_free_mb = float(os.environ.get("GDN_PYPTO_V14_MIN_FREE_HBM_MB", "900"))
        local_free_mb = float(torch.npu.mem_get_info()[0]) / (1024.0 ** 2)
        t_free = torch.tensor([local_free_mb], dtype=torch.float32, device=dev)
        dist.all_reduce(t_free, op=dist.ReduceOp.MIN, group=tp_dev_grp)
        synced_free_mb = float(t_free.item())
        # Conservative total HBM estimates (shared PyPTO ws + activations + FIA ws + prep_graphs):
        #   [1,4,8]        (max T=64,  ws~104MB): ~420 MB
        #   [1,4,8,16]     (max T=128, ws~200MB): ~680 MB (adds ~260 MB)
        #   [1,4,8,16,32]  (max T=256, ws~400MB): ~1150 MB (or ~1050 MB in 2k1k/1k)
        need_b32_mb = 1050.0 if kernel_mode in ("1k", "2k1k") else 1150.0
        need_b16_mb = 680.0
        if sched_max_seqs >= 32 and Q <= 8 and synced_free_mb >= (min_free_mb + need_b32_mb):
            chosen = (1, 4, 8, 16, 32)
        elif sched_max_seqs >= 16 and Q <= 8 and synced_free_mb >= (min_free_mb + need_b16_mb):
            chosen = (1, 4, 8, 16)
        else:
            chosen = tuple(b for b in (1, 4, 8) if b <= max(1, sched_max_seqs)) or (1,)
        return chosen, f"{src}(free={synced_free_mb:.0f}MB,min_headroom={min_free_mb:.0f}MB)"

    if raw_spec is not None:
        parsed = tuple(sorted({int(tok.strip()) for tok in raw_spec.split(",") if tok.strip() and int(tok.strip()) > 0}))
        if parsed:
            return parsed, src

    if batch_sizes_arg is None:
        return (1, 4, 8), "default"
    parsed = tuple(sorted({int(b) for b in batch_sizes_arg if int(b) > 0}))
    return (parsed if parsed else (1, 4, 8)), src


class _TndFIAProvider:
    def resolve(self, ctx):
        return {
            "actual_seq_lengths": ctx[0],
            "actual_seq_lengths_kv": ctx[1],
        }


class _PyptoBackboneProxy(torch.nn.Module):
    """Routes pure speculative decode verify steps (Q=8 DSpark or Q=4 MTP) to PyPTO V14; prefill/mixed keep native."""

    def __init__(self, inner: torch.nn.Module, hook_fn):
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_hook_fn", hook_fn)

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        return object.__getattribute__(self, "_hook_fn")(
            object.__getattribute__(self, "_inner"),
            input_ids,
            positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )


def _make_v14_target_router(acl_wrapper, ext):
    """Hybrid router preserving captured Target ACLGraphs when `max_B < max_num_seqs`.

    - Pure spec-decode with `1 <= B_act <= ext._pypto_max_B` -> `runnable`
      (enters `_PyptoBackboneProxy` -> PyPTO V14 SHMEM Decode).
    - Larger/other FULL-mode decode steps that have a captured target ACLGraph
      (e.g., `B = 9..32` -> `[128]` / `[256]`) -> replays the captured target
      ACLGraph (`_acl_wrapper`), eliminating eager fallback completely.
    - Prefill / mixed (`cudagraph_runtime_mode != FULL`) -> `runnable`.
    """
    from vllm.forward_context import get_forward_context
    from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

    class _V14OrTargetAclGraphRouter(ACLGraphWrapper):
        def __init__(self, wrapper, owner):
            # Intentionally skip ACLGraphWrapper.__init__ so we reuse `wrapper`'s
            # captured concrete_aclgraph_entries and WeakSet registration.
            self._acl_wrapper = wrapper
            self.runnable = wrapper.runnable
            self._ext = owner

        def unwrap(self):
            return self.runnable

        def __getattr__(self, key: str):
            return getattr(self._acl_wrapper, key)

        def __call__(self, *args, **kwargs):
            wrapper = self._acl_wrapper
            fc = get_forward_context()
            if fc.cudagraph_runtime_mode == wrapper.runtime_mode:
                entry = wrapper.concrete_aclgraph_entries.get(fc.batch_descriptor)
                if entry is not None and entry.aclgraph is not None:
                    am = fc.attn_metadata
                    use_v14 = False
                    if isinstance(am, dict):
                        m_fa = am.get(self._ext._pypto_fa_names[0])
                        m_gdn0 = am.get(self._ext._pypto_gdn_group_rep_names[0])
                        if m_fa is not None and m_gdn0 is not None:
                            if getattr(m_gdn0, "_v14_fast", False):
                                use_v14 = True
                            else:
                                b_act = int(m_gdn0.num_spec_decodes)
                                t_act = self._ext._pypto_Q * b_act
                                spec_meta0 = getattr(m_gdn0, "spec_decode_metadata", None)
                                if (
                                    m_fa.num_prefills == 0
                                    and m_gdn0.num_prefills == 0
                                    and m_gdn0.num_decodes == 0
                                    and 1 <= b_act <= self._ext._pypto_max_B
                                    and int(m_gdn0.num_spec_decode_tokens) == t_act
                                    and int(m_fa.num_decodes) >= b_act
                                    and int(m_fa.num_decode_tokens) >= t_act
                                    and spec_meta0 is not None
                                    and m_gdn0.spec_state_indices_tensor is not None
                                    and int(m_gdn0.spec_state_indices_tensor.shape[1]) >= self._ext._pypto_Q
                                ):
                                    seq_lens_cur = [int(x) for x in m_fa.seq_lens_list[:b_act]]
                                    if (
                                        seq_lens_cur
                                        and max(seq_lens_cur) <= self._ext._pypto_max_seq
                                        and min(seq_lens_cur) >= self._ext._pypto_Q
                                    ):
                                        use_v14 = True
                    if not use_v14:
                        self._ext._pypto_prev_req_ids = None
                        self._ext._pypto_prev_seqs = None
                        self._ext._pypto_aclgraph_fallback_hits += 1
                        return wrapper(*args, **kwargs)
            return self.runnable(*args, **kwargs)

    return _V14OrTargetAclGraphRouter(acl_wrapper, ext)


class PyptoTP4V14Extension:
    """Attached via `worker_extension_cls` or inherited directly by `PyptoK7Worker`."""

    def install_pypto_v14(
        self,
        batch_sizes=(8,),
        q_len: int = 0,
        max_seq: int = 33792,
        sched_mode: int = 1,
        stitch_max: int = 6,
        use_npugraph: bool = True,
        verify_steps: int = 0,
        record_events: bool = True,
        unwrap_target_aclgraph: bool = True,
        fast_gdn_metadata: bool = True,
        use_prep_graph: bool = True,
        enable_mixed: bool = False,
        mixed_max_tokens: int = 128,
        verify_mixed_steps: int = 0,
        kernel_mode: str = "2k",
        prefill_sp_default: str = "1",
        enable_dspark_mega: bool | None = None,
    ):
        t_install0 = time.perf_counter()
        kernel_mode = str(kernel_mode).strip().lower()
        assert kernel_mode in ("3k", "2k", "1k", "hybrid", "2k1k"), (
            f"Unsupported kernel_mode={kernel_mode!r}; expected '3k', '2k', '1k', 'hybrid', or '2k1k'"
        )
        from vllm.distributed.parallel_state import get_tp_group

        tp_grp = get_tp_group()
        tp_dev_grp = tp_grp.device_group
        rank = tp_grp.rank_in_group
        world_size = tp_grp.world_size
        assert world_size == 4, f"PyptoTP4V14Extension requires TP=4, got TP={world_size}"

        mr = getattr(self, "model_runner", None)
        spec_cfg = getattr(mr, "speculative_config", None) if mr is not None else None
        if q_len is None or int(q_len) <= 0:
            Q = int(spec_cfg.num_speculative_tokens) + 1 if spec_cfg is not None else 8
        else:
            Q = int(q_len)
        spec_method = str(getattr(spec_cfg, "method", "unknown")) if spec_cfg is not None else "none"

        model = self.get_model()
        parent_mod = model.language_model if hasattr(model, "language_model") else model
        backbone = parent_mod.model
        if isinstance(backbone, _PyptoBackboneProxy):
            backbone = object.__getattribute__(backbone, "_inner")
        assert len(backbone.layers) == 64
        dev = backbone.norm.weight.device
        dev_idx = int(dev.index) if dev.index is not None else int(torch.npu.current_device())

        # Ensure HCCL communicator is initialized before synced bucket sizing & SHMEM comm name lookup
        _warm_ar = torch.ones(4, dtype=torch.bfloat16, device=dev)
        dist.all_reduce(_warm_ar, group=tp_dev_grp)
        torch.npu.synchronize()
        hccl_name = tp_dev_grp._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        del _warm_ar

        sched_max_seqs_raw = (
            int(getattr(getattr(mr, "scheduler_config", None), "max_num_seqs", 32) or 32)
            if mr is not None
            else 32
        )
        batch_sizes, buckets_source = _resolve_v14_buckets(
            batch_sizes, Q, dev, tp_dev_grp, kernel_mode, sched_max_seqs_raw,
        )
        max_B = batch_sizes[-1]

        def _bucket_kmode(t_toks: int) -> str:
            if kernel_mode == "hybrid":
                return "1k" if t_toks >= 128 else "3k"
            if kernel_mode == "2k1k":
                return "1k" if t_toks >= 256 else "2k"
            return kernel_mode

        need_3k_weights = any(_bucket_kmode(b * Q) == "3k" for b in batch_sizes)
        need_ab_weights = any(_bucket_kmode(b * Q) in ("3k", "2k") for b in batch_sizes)
        need_1k_weights = any(_bucket_kmode(b * Q) == "1k" for b in batch_sizes)

        # TP4 Qwen3.8-27B-W8A8 per-rank shapes
        n_k_gdn_tp = 4
        n_v_gdn_tp = 12
        d_gdn = 128
        kw = n_k_gdn_tp * d_gdn                 # 512
        vw = n_v_gdn_tp * d_gdn                 # 1536
        cw = 2 * kw + vw                        # 2560
        qkvz_w = cw + vw                        # 4096
        scale_gdn = d_gdn ** -0.5
        ab_vec_stride = 16
        ab_b_off = 16
        ab_pad = 32
        gu_w = 8704
        n_q_fa_tp = 6
        n_kv_fa_tp = 1
        d_fa = 256
        q_w_fa = n_q_fa_tp * d_fa               # 1536
        kv_half_fa = n_kv_fa_tp * d_fa          # 256
        kqvg_w_fa = (n_kv_fa_tp + n_q_fa_tp) * d_fa + kv_half_fa + q_w_fa  # 3584
        scale_fa = 1.0 / math.sqrt(d_fa)

        # Unwrap Target ACLGraphWrapper ONLY when V14 covers all `max_num_seqs`;
        # otherwise preserve the captured target ACLGraphWrapper for hybrid routing
        # (`B <= max_B` -> PyPTO V14 SHMEM Decode, `B > max_B` -> captured Target ACLGraph,
        # avoiding eager fallback!). Always keeps DSpark/MTP Drafter 100% untouched unless opted-in!
        unwrapped_target = False
        keep_target_aclgraph_wrapper = None
        sched_max_seqs = (
            int(getattr(getattr(mr, "scheduler_config", None), "max_num_seqs", max_B) or max_B)
            if mr is not None
            else max_B
        )
        if unwrap_target_aclgraph and mr is not None and hasattr(mr, "model") and hasattr(mr.model, "runnable"):
            if sched_max_seqs > max_B and hasattr(mr.model, "concrete_aclgraph_entries"):
                keep_target_aclgraph_wrapper = getattr(mr.model, "_acl_wrapper", mr.model)
            else:
                mr.model = mr.model.runnable
                gc.collect()
                torch.npu.empty_cache()
                unwrapped_target = True

        # Auto-default all 10 patched PyPTO runtime optimization env vars BEFORE importing pypto!
        pypto_rt_flags = apply_default_pypto_runtime_env()

        # Set per-rank PyPTO device ID and output dir BEFORE importing pypto (zero compile collisions!)
        os.environ["TILE_FWK_DEVICE_ID"] = str(dev_idx)
        pypto_out_dir = f"/tmp/pypto_v14_tp4_r{rank}_{os.getpid()}"
        os.makedirs(pypto_out_dir, exist_ok=True)
        os.environ["TILE_FWK_OUTPUT_DIR"] = pypto_out_dir
        torch.npu.config.allow_internal_format = True

        import pypto as _pypto_mod

        pypto_rt_patched, pypto_file, pypto_version = _detect_patched_pypto_runtime(_pypto_mod)
        if rank == 0:
            flags_summary = " ".join(f"{k}={v}" for k, v in pypto_rt_flags.items())
            print(
                f"[V14 PYPTO_RT] file={pypto_file} version={pypto_version} "
                f"tpot_memreuse_patch={pypto_rt_patched} | {flags_summary}",
                flush=True,
            )
            if not pypto_rt_patched:
                print(
                    "[V14 PYPTO_RT WARNING] Stock unpatched pypto detected (missing PYPTO_LAUNCH_EARLY_MODE / "
                    "PYPTO_SHARED_RING_BUFFER in libtile_fwk)! V14-2K decode will incur +16~26 ms/step TPOT "
                    "and +1.5~2.5 GiB HBM overhead. Prepend your patched `pypto_pkg` (0.3.1) directory to "
                    "PYTHONPATH before launching vLLM.",
                    flush=True,
                )

        from .pypto_v14_tp4_dspark_mega import (
            build_gdn2gdn_mega_v14,
            build_gdn2fa_mega_v14,
            build_fa2gdn_mega_v14,
            build_wo_mlp_gdn_mega_v14,
            build_wo_mlp_gdn_raw_mega_v14,
            build_wo_mlp_rmsq_mega_v14,
            ensure_shared_ws_min_bytes,
            get_shared_ws_bytes,
            lock_shared_ws,
        )
        from .pypto_v14_triton_ops import (
            gdn_norm_gate_triton,
            gdn_gating_ba_triton,
            unpack_ab_pad32_triton,
            gdn_gating_ab_pad32_triton,
            fa_qkv_norm_rope_cache_triton,
            fa_qkv_norm_rope_out_triton,
        )

        # Probe already-initialized Mechanism 1 Ascend C extension for P0-1 (MegaGdnMtpDecode + Layer 63 P2P)
        m1_ext = _probe_m1_ext()
        m1_supports_ab_pad32 = bool(
            m1_ext is not None
            and getattr(m1_ext, "supports_ab_pad32", False)
            and _env_flag("GDN_PYPTO_V14_AB_PAD32_ZEROCOPY", "1")
        )
        want_mega_mtp = _env_flag("GDN_PYPTO_V14_USE_MEGA_MTP", "1")
        want_l63_p2p = _env_flag("GDN_PYPTO_V14_L63_P2P", "1")
        p2p_l63_max_T = int(os.environ.get("GDN_PYPTO_V14_L63_P2P_MAX_T", "256"))
        m1_p2p_ready = False
        if m1_ext is not None and hasattr(m1_ext, "is_p2p_ready") and hasattr(m1_ext, "run_p2p_allreduce_rmsnorm_m1"):
            try:
                m1_p2p_ready = bool(m1_ext.is_p2p_ready())
            except Exception:
                m1_p2p_ready = False
        all_gdn_mtp_eligible = bool(
            want_mega_mtp
            and m1_ext is not None
            and hasattr(m1_ext, "run_mtp_decode_m1")
            and hasattr(m1_ext, "run_split_qkvzba_gqa_m1")
            and 2 <= Q <= 17
        )
        if not want_mega_mtp:
            mtp_ineligible_reason = "disabled_by_env"
        elif m1_ext is None:
            mtp_ineligible_reason = "m1_ext_uninitialized"
        elif not (hasattr(m1_ext, "run_mtp_decode_m1") and hasattr(m1_ext, "run_split_qkvzba_gqa_m1")):
            mtp_ineligible_reason = "m1_ext_missing_mtp_api"
        elif not (2 <= Q <= 17):
            mtp_ineligible_reason = f"unsupported_Q={Q}"
        else:
            mtp_ineligible_reason = ""

        # Read exact aux_hidden_state_layers (e.g. (2, 17, 32, 47, 62) for DSpark K=7)
        aux_layers = tuple(int(x) for x in getattr(backbone, "aux_hidden_state_layers", ()))
        assert all(0 <= x <= 63 for x in aux_layers), f"Unsupported aux_hidden_state_layers={aux_layers}"
        aux_after_layer = {lid - 1: idx for idx, lid in enumerate(aux_layers) if 1 <= lid <= 63}
        need_aux0 = 0 in aux_layers
        aux0_slot = aux_layers.index(0) if need_aux0 else -1

        l0 = backbone.layers[0]
        l3 = backbone.layers[3]
        assert l0.linear_attn.in_proj_qkvz.weight.dtype == torch.int8, (
            f"PyptoTP4V14Extension expects 100%-W8A8 GDN weights, got {l0.linear_attn.in_proj_qkvz.weight.dtype}"
        )

        fa_kv0 = l3.self_attn.attn.kv_cache[0]
        use_bnsd_kv = bool(getattr(getattr(l3.self_attn.attn, "impl", None), "use_bnsd_kv_cache", False))
        total_blocks = int(fa_kv0.shape[0])
        fa_block_size = int(fa_kv0.shape[2] if use_bnsd_kv else fa_kv0.shape[1])
        max_blks_cap = (int(max_seq) + fa_block_size - 1) // fa_block_size + 4
        fa_direct_kv = (
            (not use_bnsd_kv)
            and fa_kv0.ndim == 4
            and tuple(fa_kv0.shape[2:]) == (n_kv_fa_tp, d_fa)
            and int(fa_kv0.stride(3)) == 1
            and tuple(l3.self_attn.attn.kv_cache[1].stride()) == tuple(fa_kv0.stride())
        )

        # 1. Zero-copy UNTOUCHED FRACTAL_NZ weight binding (0 mutations -> 100% native NZ prefill!)
        t_pack0 = time.perf_counter()
        gdn_layers = []
        fa_layers = []
        gdn_modules = []
        fa_modules = []
        gdn_layer_names = []
        fa_layer_names = []
        fa_kv_caches = []
        gdn_kv_caches = []

        with torch.no_grad():
            for bi in range(16):
                for sub in range(3):
                    li = bi * 4 + sub
                    layer = backbone.layers[li]
                    la = layer.linear_attn
                    gdn_modules.append(la)
                    gdn_layer_names.append(la.prefix)
                    gdn_kv_caches.append(la.kv_cache)

                    in_nw = (1.0 + _to_nd(layer.input_layernorm.weight).float()).view(1, 5120).contiguous()
                    post_nw = (1.0 + _to_nd(layer.post_attention_layernorm.weight).float()).view(1, 5120).contiguous()

                    # Zero-copy untouched FRACTAL_NZ weights!
                    w_qkvz = _ensure_nz_readonly(la.in_proj_qkvz.weight, (5120, qkvz_w))
                    w_qkvz_sc = _to_nd(la.in_proj_qkvz.weight_scale).float().view(1, qkvz_w).contiguous()

                    ba_sc = _to_nd(la.in_proj_ba.weight_scale).float().reshape(2 * n_v_gdn_tp)
                    if need_ab_weights:
                        # Tiny packed w_ab [5120, 32] INT8 in FRACTAL_NZ (cols 0..11=a, cols 16..27=b)
                        ba_kn = _to_nd(la.in_proj_ba.weight)
                        assert tuple(ba_kn.shape) == (5120, 2 * n_v_gdn_tp), f"Unexpected ba shape {ba_kn.shape}"
                        w_ab_nd = torch.zeros((5120, ab_pad), dtype=torch.int8, device=dev)
                        w_ab_nd[:, :n_v_gdn_tp].copy_(ba_kn[:, n_v_gdn_tp : 2 * n_v_gdn_tp])
                        w_ab_nd[:, ab_b_off : ab_b_off + n_v_gdn_tp].copy_(ba_kn[:, :n_v_gdn_tp])
                        w_ab = torch_npu.npu_format_cast(w_ab_nd, 29)
                        del w_ab_nd, ba_kn
                        w_ab_sc = torch.zeros((1, ab_pad), dtype=torch.float32, device=dev)
                        w_ab_sc[0, :n_v_gdn_tp].copy_(ba_sc[n_v_gdn_tp : 2 * n_v_gdn_tp])
                        w_ab_sc[0, ab_b_off : ab_b_off + n_v_gdn_tp].copy_(ba_sc[:n_v_gdn_tp])
                    else:
                        # 1K mode: 0-copy untouched `la.in_proj_ba.weight` (saves 7.5 MiB!)
                        w_ab = None
                        w_ab_sc = None

                    w_o = _ensure_nz_readonly(la.out_proj.weight, (vw, 5120))
                    w_o_sc = _to_nd(la.out_proj.weight_scale).float().view(1, 5120).contiguous()

                    conv_w = la.conv1d.ascend_conv1d_weight
                    conv_bias = la.conv1d.bias

                    a_log_12 = _to_nd(la.A_log).float().reshape(n_v_gdn_tp)
                    dt_bias_12 = _to_nd(la.dt_bias).float().reshape(n_v_gdn_tp)
                    a_log = torch.zeros((1, ab_vec_stride), dtype=torch.float32, device=dev)
                    dt_bias = torch.zeros((1, ab_vec_stride), dtype=torch.float32, device=dev)
                    a_log[0, :n_v_gdn_tp].copy_(a_log_12)
                    dt_bias[0, :n_v_gdn_tp].copy_(dt_bias_12)
                    norm_w = _to_nd(la.norm.weight).float().view(1, d_gdn).contiguous()
                    norm_w_12 = norm_w.repeat(1, n_v_gdn_tp).view(1, n_v_gdn_tp, d_gdn).contiguous() if need_3k_weights else None
                    norm_w_1d = norm_w.view(d_gdn).contiguous()

                    w_gu = _ensure_nz_readonly(layer.mlp.gate_up_proj.weight, (5120, gu_w))
                    w_gu_sc = _to_nd(layer.mlp.gate_up_proj.weight_scale).float().view(1, gu_w).contiguous()
                    w_dn = _ensure_nz_readonly(layer.mlp.down_proj.weight, (4352, 5120))
                    w_dn_sc = _to_nd(layer.mlp.down_proj.weight_scale).float().view(1, 5120).contiguous()

                    g_entry = dict(
                        in_nw=in_nw, post_nw=post_nw,
                        w_qkvz=w_qkvz, w_qkvz_sc=w_qkvz_sc,
                        w_ab=w_ab, w_ab_sc=w_ab_sc,
                        w_o=w_o, w_o_sc=w_o_sc,
                        conv_w=conv_w, conv_bias=conv_bias,
                        a_log=a_log, dt_bias=dt_bias, norm_w_12=norm_w_12, norm_w_1d=norm_w_1d,
                        w_gu=w_gu, w_gu_sc=w_gu_sc, w_dn=w_dn, w_dn_sc=w_dn_sc,
                    )
                    # Compact 1D views for ALL 48 GDN layers (enables Bit-Exact SP Prefill, ~1 MB total HBM)
                    g_entry["in_nw_bf16"] = in_nw.to(torch.bfloat16).view(5120).contiguous()
                    g_entry["post_nw_bf16"] = post_nw.to(torch.bfloat16).view(5120).contiguous()
                    g_entry["w_qkvz_sc_1d"] = w_qkvz_sc.view(-1).contiguous()
                    g_entry["w_ba_raw"] = la.in_proj_ba.weight.detach()
                    g_entry["w_ba_raw_sc_1d"] = ba_sc.contiguous()
                    g_entry["w_o_sc_1d"] = w_o_sc.view(-1).contiguous()
                    g_entry["w_gu_sc_1d"] = w_gu_sc.view(-1).contiguous()
                    g_entry["w_dn_sc_1d"] = w_dn_sc.view(-1).contiguous()
                    g_entry["a_log_raw"] = la.A_log.detach()
                    g_entry["dt_bias_raw"] = la.dt_bias.detach()
                    if li == 0 or need_1k_weights:
                        g_entry["exp_a_log_12"] = torch.exp(a_log_12).view(1, n_v_gdn_tp).contiguous()
                        g_entry["dt_bias_12"] = dt_bias_12.view(1, n_v_gdn_tp).contiguous()

                    # P0-1: Bind MegaGdnMtpDecode tensors (reusing la._pypto_cache zero-copy when present!)
                    if all_gdn_mtp_eligible:
                        la_kv = la.kv_cache
                        layer_mtp_ok = (
                            la.conv1d.bias is None
                            and int(getattr(la, "head_k_dim", d_gdn)) == d_gdn
                            and int(getattr(la, "head_v_dim", d_gdn)) == d_gdn
                            and int(getattr(la, "conv_kernel_size", 4)) == 4
                            and float(getattr(la.norm, "eps", 1e-6)) == 1e-6
                            and bool(getattr(la.norm, "norm_before_gate", True))
                            and getattr(la.norm, "group_size", None) in (None, d_gdn)
                            and getattr(la.norm, "activation", "silu") in ("silu", "swish")
                            and getattr(la, "activation", "silu") in ("silu", "swish")
                            and not bool(getattr(la, "gqa_interleaved_layout", False))
                            and isinstance(la_kv, (tuple, list))
                            and len(la_kv) >= 2
                            and _can_mech1_direct_state_io(la_kv[0], la_kv[1])
                            and int(la_kv[0].shape[1]) >= 3
                            and int(la_kv[0].shape[2]) == cw
                            and tuple(la_kv[1].shape[1:]) == (n_v_gdn_tp, d_gdn, d_gdn)
                        )
                        if layer_mtp_ok:
                            p_cache = getattr(la, "_pypto_cache", None)
                            if isinstance(p_cache, dict) and p_cache.get("conv_w") is not None:
                                conv_w_mtp = p_cache["conv_w"]
                                a_log_mtp = p_cache["a_log"]
                                dt_bias_mtp = p_cache["dt_bias"]
                                norm_w_bf16 = p_cache["norm_w"]
                            else:
                                base_conv = getattr(la.conv1d, "conv1d", la.conv1d)
                                src_cw = _to_nd(base_conv.weight)
                                if src_cw.ndim == 3 and int(src_cw.shape[0]) == cw and int(src_cw.shape[2]) == 4:
                                    conv_w_mtp = (
                                        src_cw.view(cw, 4).transpose(0, 1).to(device=dev, dtype=torch.bfloat16).contiguous()
                                    )
                                elif src_cw.ndim == 2 and tuple(src_cw.shape) == (4, cw):
                                    conv_w_mtp = src_cw.to(device=dev, dtype=torch.bfloat16).contiguous()
                                elif src_cw.ndim == 2 and tuple(src_cw.shape) == (cw, 4):
                                    conv_w_mtp = src_cw.transpose(0, 1).to(device=dev, dtype=torch.bfloat16).contiguous()
                                else:
                                    conv_w_mtp = None
                                a_log_mtp = a_log_12.to(device=dev, dtype=torch.float32).contiguous()
                                dt_bias_mtp = dt_bias_12.to(device=dev, dtype=torch.float32).contiguous()
                                norm_w_bf16 = _to_nd(la.norm.weight).to(device=dev, dtype=torch.bfloat16).contiguous()
                            if (
                                conv_w_mtp is not None
                                and tuple(conv_w_mtp.shape) == (4, cw)
                                and conv_w_mtp.dtype == torch.bfloat16
                                and tuple(norm_w_bf16.shape) == (d_gdn,)
                                and norm_w_bf16.dtype == torch.bfloat16
                            ):
                                g_entry["conv_w_mtp"] = conv_w_mtp
                                g_entry["a_log_mtp"] = a_log_mtp
                                g_entry["dt_bias_mtp"] = dt_bias_mtp
                                g_entry["norm_w_bf16"] = norm_w_bf16
                            else:
                                all_gdn_mtp_eligible = False
                                mtp_ineligible_reason = f"layer_{li}_conv_or_norm_shape"
                        else:
                            all_gdn_mtp_eligible = False
                            mtp_ineligible_reason = f"layer_{li}_direct_io_or_config"

                    gdn_layers.append(g_entry)

                li = bi * 4 + 3
                layer = backbone.layers[li]
                sa = layer.self_attn
                fa_modules.append(sa)
                fa_layer_names.append(sa.attn.layer_name)
                fa_kv_caches.append(sa.attn.kv_cache)

                in_nw = (1.0 + _to_nd(layer.input_layernorm.weight).float()).view(1, 5120).contiguous()
                post_nw = (1.0 + _to_nd(layer.post_attention_layernorm.weight).float()).view(1, 5120).contiguous()
                q_nw = (1.0 + _to_nd(sa.q_norm.weight).float()).view(1, 1, 256).contiguous()
                k_nw = (1.0 + _to_nd(sa.k_norm.weight).float()).view(1, 1, 256).contiguous()
                qk_nw = torch.cat([k_nw, q_nw.repeat(1, n_q_fa_tp, 1)], dim=1).contiguous()  # [1, 7, 256]

                # Zero-copy untouched `sa.qkv_proj.weight` (used directly by 2K & 1K -> saves 280 MiB HBM!)
                w_qkv_raw = _ensure_nz_readonly(sa.qkv_proj.weight, (5120, kqvg_w_fa))
                qkv_sc = _to_nd(sa.qkv_proj.weight_scale).float().reshape(kqvg_w_fa)
                if need_3k_weights:
                    # Legacy 3K repacked [K(256), Q(1536), V(256), G(1536)] FRACTAL_NZ
                    qkv_kn = _to_nd(sa.qkv_proj.weight)
                    assert tuple(qkv_kn.shape) == (5120, kqvg_w_fa), f"Unexpected qkv shape {qkv_kn.shape}"
                    qg_w = qkv_kn[:, : 2 * q_w_fa].view(5120, n_q_fa_tp, 2, 256)
                    q_w = qg_w[:, :, 0, :].reshape(5120, q_w_fa)
                    g_w = qg_w[:, :, 1, :].reshape(5120, q_w_fa)
                    k_w = qkv_kn[:, 2 * q_w_fa : 2 * q_w_fa + kv_half_fa]
                    v_w = qkv_kn[:, 2 * q_w_fa + kv_half_fa : kqvg_w_fa]
                    w_kqvg_nd = torch.cat([k_w, q_w, v_w, g_w], dim=1).contiguous()
                    w_kqvg = torch_npu.npu_format_cast(w_kqvg_nd, 29)
                    del qkv_kn, qg_w, q_w, g_w, k_w, v_w, w_kqvg_nd
                else:
                    w_kqvg = None

                qg_s = qkv_sc[: 2 * q_w_fa].view(n_q_fa_tp, 2, 256)
                q_s = qg_s[:, 0, :].reshape(q_w_fa)
                g_s = qg_s[:, 1, :].reshape(q_w_fa)
                k_s = qkv_sc[2 * q_w_fa : 2 * q_w_fa + kv_half_fa]
                v_s = qkv_sc[2 * q_w_fa + kv_half_fa : kqvg_w_fa]
                w_kqvg_sc = torch.cat([k_s, q_s, v_s, g_s], dim=0).view(1, kqvg_w_fa).contiguous()

                # Zero-copy untouched FRACTAL_NZ weights!
                w_o = _ensure_nz_readonly(sa.o_proj.weight, (q_w_fa, 5120))
                w_o_sc = _to_nd(sa.o_proj.weight_scale).float().view(1, 5120).contiguous()
                w_gu = _ensure_nz_readonly(layer.mlp.gate_up_proj.weight, (5120, gu_w))
                w_gu_sc = _to_nd(layer.mlp.gate_up_proj.weight_scale).float().view(1, gu_w).contiguous()
                w_dn = _ensure_nz_readonly(layer.mlp.down_proj.weight, (4352, 5120))
                w_dn_sc = _to_nd(layer.mlp.down_proj.weight_scale).float().view(1, 5120).contiguous()

                f_entry = dict(
                    in_nw=in_nw, post_nw=post_nw,
                    w_kqvg=w_kqvg, w_kqvg_sc=w_kqvg_sc, qk_nw=qk_nw,
                    w_qkv_raw=w_qkv_raw, w_qkv_raw_sc_1d=qkv_sc.contiguous(),
                    q_nw_1d=q_nw.view(d_fa).contiguous(),
                    k_nw_1d=k_nw.view(d_fa).contiguous(),
                    w_o=w_o, w_o_sc=w_o_sc,
                    w_gu=w_gu, w_gu_sc=w_gu_sc,
                    w_dn=w_dn, w_dn_sc=w_dn_sc,
                )
                # Compact 1D views for ALL 16 FA layers (enables Bit-Exact SP Prefill, <0.4 MB total HBM)
                f_entry["in_nw_bf16"] = in_nw.to(torch.bfloat16).view(5120).contiguous()
                f_entry["post_nw_bf16"] = post_nw.to(torch.bfloat16).view(5120).contiguous()
                if bi == 15:
                    # Raw pre-(1+gamma) BF16 weight for Layer 63 Mode-0 P2P (`add_unit_gamma=True`)
                    f_entry["post_nw_raw_bf16"] = (
                        _to_nd(layer.post_attention_layernorm.weight).to(device=dev, dtype=torch.bfloat16).view(5120).contiguous()
                    )
                f_entry["w_o_sc_1d"] = w_o_sc.view(-1).contiguous()
                f_entry["w_gu_sc_1d"] = w_gu_sc.view(-1).contiguous()
                f_entry["w_dn_sc_1d"] = w_dn_sc.view(-1).contiguous()
                fa_layers.append(f_entry)
                if bi % 4 == 3:
                    torch.npu.empty_cache()

            final_nw_bf16 = (1.0 + _to_nd(backbone.norm.weight).float()).to(torch.bfloat16).view(5120).contiguous()
            final_nw_raw_bf16 = _to_nd(backbone.norm.weight).to(device=dev, dtype=torch.bfloat16).view(5120).contiguous()

        # Map 48 GDN layers to their 3 unique vLLM KV cache groups
        gdn_name_to_gid = {}
        gdn_group_rep_names = []
        gdn_group_kv_gids = []
        kv_cfg = getattr(mr, "kv_cache_config", None) if mr is not None else None
        if kv_cfg is not None and getattr(kv_cfg, "kv_cache_groups", None):
            gdn_name_set = set(gdn_layer_names)
            for kv_gid, grp in enumerate(kv_cfg.kv_cache_groups):
                lns = [ln for ln in getattr(grp, "layer_names", []) if ln in gdn_name_set]
                if lns:
                    gid = len(gdn_group_rep_names)
                    gdn_group_rep_names.append(lns[0])
                    gdn_group_kv_gids.append(kv_gid)
                    for ln in lns:
                        gdn_name_to_gid[ln] = gid
        for ln in gdn_layer_names:
            if ln not in gdn_name_to_gid:
                gdn_name_to_gid[ln] = len(gdn_group_rep_names)
                gdn_group_rep_names.append(ln)
                gdn_group_kv_gids.append(-1)
        gdn_layer_gids = [gdn_name_to_gid[ln] for ln in gdn_layer_names]
        n_gdn_groups = len(gdn_group_rep_names)

        # ZERO-COPY LBNHC FA KV views (0.00 GiB extra KV memory!)
        fa_kv_mode = "zero_copy_bnsd" if use_bnsd_kv else "zero_copy_lbnhc"
        fa_k_views = [
            kv[0] if use_bnsd_kv else kv[0].view(total_blocks, fa_block_size, -1)
            for kv in fa_kv_caches
        ]
        fa_v_views = [
            kv[1] if use_bnsd_kv else kv[1].view(total_blocks, fa_block_size, -1)
            for kv in fa_kv_caches
        ]

        gc.collect()
        torch.npu.empty_cache()
        t_pack_s = time.perf_counter() - t_pack0
        if rank == 0:
            print(
                f"[V14 PACK] zero-copy FRACTAL_NZ ready in {t_pack_s:.2f}s | hccl={hccl_name} | "
                f"free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB",
                flush=True,
            )

        # 2. Shared RoPE tables, triu mask, update_stream, and zero-alloc output/aux pad buffers
        cs_full = l3.self_attn.rotary_emb.cos_sin_cache.detach().to(dev)
        rope_len = min(int(cs_full.shape[0]), max(int(max_seq) + 64, 36864))
        cos_tbl = cs_full[:rope_len, :32].float().contiguous()
        sin_tbl = cs_full[:rope_len, 32:64].float().contiguous()
        tri_mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1)
        update_stream = torch.npu.Stream()

        pad_max_T = max(64, max_B * Q)
        out_pad_buf = torch.zeros((pad_max_T, 5120), dtype=torch.bfloat16, device=dev)
        aux_pad_bufs = [torch.zeros((pad_max_T, 5120), dtype=torch.bfloat16, device=dev) for _ in aux_layers]

        mamba_cache_mode = (
            getattr(mr.vllm_config.cache_config, "mamba_cache_mode", "none")
            if (mr is not None and hasattr(mr, "vllm_config") and hasattr(mr.vllm_config, "cache_config"))
            else "none"
        )
        is_align_mode = (mamba_cache_mode == "align")

        can_prep_graph = (
            bool(use_prep_graph)
            and bool(use_npugraph)
            and mr is not None
            and hasattr(mr, "input_ids")
            and hasattr(mr, "num_accepted_tokens")
            and hasattr(mr, "input_batch")
            and hasattr(mr.input_batch, "block_table")
            and all(kv_gid >= 0 for kv_gid in gdn_group_kv_gids)
        )
        mr_ids_gpu = mr.input_ids.gpu if can_prep_graph else None
        mr_pos_row0 = (
            (mr.mrope_positions.gpu[0] if getattr(mr, "uses_mrope", False) else mr.positions)
            if can_prep_graph else None
        )
        mr_slot0_gpu = mr.input_batch.block_table[0].slot_mapping.gpu if can_prep_graph else None
        mr_bt0_gpu = mr.input_batch.block_table[0].get_device_tensor() if can_prep_graph else None
        mr_na_gpu = mr.num_accepted_tokens.gpu if can_prep_graph else None
        _mr_sl_raw = getattr(mr, "seq_lens", None) if mr is not None else None
        mr_seq_lens_gpu = getattr(_mr_sl_raw, "gpu", _mr_sl_raw)
        mr_gdn_bts_gpu = (
            [mr.input_batch.block_table[kv_gid].get_device_tensor() for kv_gid in gdn_group_kv_gids]
            if (mr is not None and hasattr(mr, "input_batch") and hasattr(mr.input_batch, "block_table")
                and all(kv_gid >= 0 for kv_gid in gdn_group_kv_gids))
            else []
        )
        mr_ids_ptr = mr_ids_gpu.data_ptr() if can_prep_graph else 0
        mr_pos_ptr = mr_pos_row0.data_ptr() if can_prep_graph else 0
        mr_slot0_ptr = mr_slot0_gpu.data_ptr() if can_prep_graph else 0
        mr_bt0_ptr = mr_bt0_gpu.data_ptr() if can_prep_graph else 0
        mr_na_ptr = mr_na_gpu.data_ptr() if can_prep_graph else 0
        mr_seq_lens_ptr = mr_seq_lens_gpu.data_ptr() if isinstance(mr_seq_lens_gpu, torch.Tensor) else 0
        mr_gdn_bt_ptrs = tuple(t.data_ptr() for t in mr_gdn_bts_gpu)
        bt0_copy_cols = min(int(mr_bt0_gpu.shape[1]), max_blks_cap) if can_prep_graph else 0

        # Resolve `mamba_cache_mode == "align"` (`--enable-prefix-caching`) per-group MambaSpec parameters
        align_mode_supported = False
        gdn_mamba_block_sizes: tuple[int, ...] = ()
        gdn_bt_cols: tuple[int, ...] = ()
        align_max_seq_supported = 0
        align_offsets_i32 = None
        align_uniform_spec = False
        if (
            is_align_mode
            and kv_cfg is not None
            and getattr(kv_cfg, "kv_cache_groups", None)
            and isinstance(mr_seq_lens_gpu, torch.Tensor)
            and len(mr_gdn_bts_gpu) == n_gdn_groups
            and all(kv_gid >= 0 for kv_gid in gdn_group_kv_gids)
        ):
            try:
                bs_list = []
                sb_list = []
                cols_list = []
                for gid_i, kv_gid in enumerate(gdn_group_kv_gids):
                    kspec = kv_cfg.kv_cache_groups[kv_gid].kv_cache_spec
                    if hasattr(kspec, "first_spec"):
                        kspec = kspec.first_spec
                    bs_g = int(getattr(kspec, "block_size", 0))
                    sb_g = int(getattr(kspec, "num_speculative_blocks", -1))
                    cols_g = int(mr_gdn_bts_gpu[gid_i].shape[1])
                    bs_list.append(bs_g)
                    sb_list.append(sb_g)
                    cols_list.append(cols_g)
                if (
                    all(bs_g > 0 for bs_g in bs_list)
                    and all((1 + sb_g) >= Q for sb_g in sb_list)
                    and all(cols_g >= Q for cols_g in cols_list)
                    and int(mr_seq_lens_gpu.shape[0]) >= max_B
                ):
                    gdn_mamba_block_sizes = tuple(bs_list)
                    gdn_bt_cols = tuple(cols_list)
                    align_max_seq_supported = min(
                        (cols_g - Q + 1) * bs_g for cols_g, bs_g in zip(gdn_bt_cols, gdn_mamba_block_sizes)
                    )
                    align_offsets_i32 = torch.arange(Q, dtype=torch.int32, device=dev)
                    align_uniform_spec = (len(set(gdn_mamba_block_sizes)) == 1 and len(set(gdn_bt_cols)) == 1)
                    align_mode_supported = True
                elif rank == 0:
                    print(
                        f"[V14 ALIGN] align probe rejected: bs={bs_list} sb={sb_list} cols={cols_list} "
                        f"sl_shape={tuple(mr_seq_lens_gpu.shape)} Q={Q} max_B={max_B}",
                        flush=True,
                    )
            except Exception as ex:
                if rank == 0:
                    print(f"[V14 ALIGN] align-mode probe failed (falling back to native build_am): {ex}", flush=True)
        elif is_align_mode and rank == 0:
            print(
                f"[V14 ALIGN] align pre-check failed: kv_cfg={kv_cfg is not None} "
                f"sl_type={type(mr_seq_lens_gpu).__name__} n_bts={len(mr_gdn_bts_gpu)}/{n_gdn_groups} "
                f"gids={gdn_group_kv_gids}",
                flush=True,
            )
        if is_align_mode and not align_mode_supported:
            can_prep_graph = False

        # 3. Compile & capture per-B V14 Ultra-Mega SHMEM bundles (largest B first -> single shared workspace)!
        # Pre-size shared workspace once before compiling any bucket to prevent cross-kernel workspace reallocation
        # (critical for T>=128 / T=256 with PYPTO_SHARED_RING_BUFFER=1).
        max_T_all = max_B * Q
        top_km = _bucket_kmode(max_T_all)
        if max_T_all >= 256:
            auto_ws_mb = 420 if top_km == "3k" else 400
        elif max_T_all >= 192:
            auto_ws_mb = 320 if top_km == "3k" else 304
        elif max_T_all >= 128:
            auto_ws_mb = 216 if top_km == "3k" else 200
        elif max_T_all >= 96:
            auto_ws_mb = 168 if top_km == "3k" else 160
        elif max_T_all >= 64:
            auto_ws_mb = 112 if top_km == "3k" else 104
        else:
            auto_ws_mb = 0
        if auto_ws_mb > 0:
            ensure_shared_ws_min_bytes(auto_ws_mb * 1024 * 1024, dev_idx)

        t_comp0 = time.perf_counter()
        bundles = {}
        prep_graphs_captured = 0
        # Phase A: Compile & 1x eager-verify ALL bucket kernels BEFORE capturing any NPUGraph/UpdatableGraph.
        # This guarantees every kernel is registered in SharedRuntimeRingPool and _SHARED_WS_BUF reaches its
        # final locked size before graph capture activates CtrlFlowCache.
        for b_idx in range(len(batch_sizes) - 1, -1, -1):
            B = batch_sizes[b_idx]
            T = B * Q
            b_kmode = _bucket_kmode(T)
            b_use_mega_mtp = bool(all_gdn_mtp_eligible and b_kmode in ("2k", "1k"))
            b_use_l63_p2p = bool(want_l63_p2p and m1_p2p_ready and T <= p2p_l63_max_T)
            prev_b = batch_sizes[b_idx - 1] if b_idx > 0 else 0
            covered_b_acts = list(range(prev_b + 1, B + 1))

            h0_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)
            h1_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)
            h2_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev) if need_aux0 else None
            h_mid_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)
            ar1_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)
            ar2_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)
            fa_gated_buf = torch.zeros((T, q_w_fa), dtype=torch.bfloat16, device=dev)
            h_fin_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)
            aux_bufs = [
                (h0_buf if (need_aux0 and idx == aux0_slot) else torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev))
                for idx in range(len(aux_layers))
            ]
            conv_out_buf = torch.zeros((T, cw), dtype=torch.bfloat16, device=dev)
            if b_use_mega_mtp:
                # P0-1 MegaGdnMtpDecode single-buffer layout (no ping-pong qkvz, no qk_contig, no y_keep!)
                qkv_buf = torch.zeros((T, cw), dtype=torch.bfloat16, device=dev)
                z_buf = torch.zeros((T, vw), dtype=torch.bfloat16, device=dev)
                b_raw_buf = torch.zeros((T, n_v_gdn_tp), dtype=torch.bfloat16, device=dev)
                a_raw_buf = torch.zeros((T, n_v_gdn_tp), dtype=torch.bfloat16, device=dev)
                ab_pad_buf = torch.zeros((T, ab_pad), dtype=torch.bfloat16, device=dev) if b_kmode == "2k" else None
                qkvz0_buf = qkvz1_buf = qk_contig_buf = g_pad_buf = b_pad_buf = y_dummy = None
            else:
                qkv_buf = z_buf = b_raw_buf = a_raw_buf = ab_pad_buf = None
                qkvz0_buf = torch.zeros((T, qkvz_w), dtype=torch.bfloat16, device=dev)
                qkvz1_buf = torch.zeros((T, qkvz_w), dtype=torch.bfloat16, device=dev)
                qk_contig_buf = torch.zeros((T, 2 * kw), dtype=torch.bfloat16, device=dev)
                g_pad_buf = torch.zeros((T, ab_vec_stride), dtype=torch.float32, device=dev)
                b_pad_buf = torch.zeros((T, ab_vec_stride), dtype=torch.bfloat16, device=dev)
                y_dummy = torch.zeros((T, vw), dtype=torch.bfloat16, device=dev)
            q_fa_buf = torch.zeros((T, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            k_fa_buf = torch.zeros((T, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            v_fa_buf = torch.zeros((T, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            gate_fa_buf = torch.zeros((T, q_w_fa), dtype=torch.bfloat16, device=dev)
            o_fa_buf = torch.zeros((T, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            lse_buf = torch.empty(1, dtype=torch.bfloat16, device=dev)
            out_buf = torch.zeros((T, 5120), dtype=torch.bfloat16, device=dev)

            cos_buf = torch.ones((T, 1, 32), dtype=torch.float32, device=dev)
            sin_buf = torch.zeros((T, 1, 32), dtype=torch.float32, device=dev)
            cos_2d = cos_buf.view(T, 32)
            sin_2d = sin_buf.view(T, 32)
            x_i8_buf = torch.zeros((T, 5120), dtype=torch.int8, device=dev) if b_kmode in ("2k", "1k") else None
            x_sc_buf = torch.zeros((T, 1), dtype=torch.float32, device=dev) if b_kmode in ("2k", "1k") else None
            g12_buf = torch.zeros((T, n_v_gdn_tp), dtype=torch.float32, device=dev) if (b_kmode == "1k" and not b_use_mega_mtp) else None
            b12_buf = torch.zeros((T, n_v_gdn_tp), dtype=torch.bfloat16, device=dev) if (b_kmode == "1k" and not b_use_mega_mtp) else None
            bt_buf = torch.zeros((B, max_blks_cap), dtype=torch.int32, device=dev)
            slot_buf = torch.full((T,), -1, dtype=torch.int32, device=dev)

            csi_bufs = [torch.zeros((B,), dtype=torch.int32, device=dev) for _ in range(n_gdn_groups)]
            if b_use_mega_mtp:
                # For warmup & capture: b=0 exercises active path on null slot 0, b=1..B-1 exercise -1 skip path
                # (avoids concurrent slot-0 write races across padded rows during capture!).
                ssi_bufs = []
                for _ in range(n_gdn_groups):
                    s_buf = torch.full((T,), -1, dtype=torch.int32, device=dev)
                    s_buf[:Q].zero_()
                    ssi_bufs.append(s_buf)
            else:
                ssi_bufs = [torch.zeros((T,), dtype=torch.int32, device=dev) for _ in range(n_gdn_groups)]
            na_buf = torch.ones((B,), dtype=torch.int32, device=dev)
            qsl_buf = torch.arange(0, T + 1, Q, dtype=torch.int32, device=dev)
            asl_buf = torch.cat([
                torch.zeros(1, dtype=torch.int32, device=dev),
                torch.full((B,), Q, dtype=torch.int32, device=dev),
            ])
            aq_list = [Q * (i + 1) for i in range(B)]

            # Pre-built constant qsl/asl tensors for every B_act covered by this bucket
            qsl_consts = {}
            asl_consts = {}
            for ba in covered_b_acts:
                ta_tok = ba * Q
                qsl_consts[ba] = torch.tensor(
                    [Q * i for i in range(ba + 1)] + [ta_tok] * (B - ba), dtype=torch.int32, device=dev
                )
                asl_consts[ba] = torch.tensor(
                    [0] + [Q] * ba + [0] * (B - ba), dtype=torch.int32, device=dev
                )

            ws_seq_kv = [min(int(max_seq), total_blocks * fa_block_size)] * B
            fia_ws = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                query=q_fa_buf,
                key=fa_k_views[0],
                value=fa_v_views[0],
                atten_mask=tri_mask,
                block_table=bt_buf,
                input_layout="TND",
                block_size=fa_block_size,
                actual_seq_lengths=aq_list,
                actual_seq_lengths_kv=ws_seq_kv,
                num_key_value_heads=n_kv_fa_tp,
                num_heads=n_q_fa_tp,
                pre_tokens=2147483647,
                next_tokens=2147483647,
                scale=scale_fa,
                sparse_mode=3,
            )

            G0, G1, G2, G3, F0 = gdn_layers[0], gdn_layers[1], gdn_layers[2], gdn_layers[3], fa_layers[0]
            if b_kmode == "3k":
                # 3 Mega-Kernels per bucket: K_GDN2GDN, K_GDN2FA, K_FA2GDN
                k_g2g = build_gdn2gdn_mega_v14(
                    hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                    stitch_max=stitch_max, sched_mode=sched_mode,
                )
                k_g2f = build_gdn2fa_mega_v14(
                    hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                    stitch_max=stitch_max, sched_mode=sched_mode,
                )
                k_f2g = build_fa2gdn_mega_v14(
                    hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                    stitch_max=stitch_max, sched_mode=sched_mode,
                )
                dist.barrier(group=tp_dev_grp)
                k_g2g(
                    h0_buf, y_dummy, qkvz0_buf, G0["norm_w_12"], G0["w_o"], G0["w_o_sc"],
                    G0["post_nw"], G0["w_gu"], G0["w_gu_sc"], G0["w_dn"], G0["w_dn_sc"],
                    G1["in_nw"], G1["w_qkvz"], G1["w_qkvz_sc"], G1["w_ab"], G1["w_ab_sc"], G1["a_log"], G1["dt_bias"],
                    h1_buf, qkvz1_buf, g_pad_buf, b_pad_buf,
                )
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)
                k_g2f(
                    h0_buf, y_dummy, qkvz0_buf, G2["norm_w_12"], G2["w_o"], G2["w_o_sc"],
                    G2["post_nw"], G2["w_gu"], G2["w_gu_sc"], G2["w_dn"], G2["w_dn_sc"],
                    F0["in_nw"], F0["w_kqvg"], F0["w_kqvg_sc"], F0["qk_nw"], cos_buf, sin_buf,
                    h1_buf, q_fa_buf, k_fa_buf, v_fa_buf, gate_fa_buf,
                )
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)
                k_f2g(
                    h0_buf, o_fa_buf.view(T, q_w_fa), gate_fa_buf, F0["w_o"], F0["w_o_sc"],
                    F0["post_nw"], F0["w_gu"], F0["w_gu_sc"], F0["w_dn"], F0["w_dn_sc"],
                    G3["in_nw"], G3["w_qkvz"], G3["w_qkvz_sc"], G3["w_ab"], G3["w_ab_sc"], G3["a_log"], G3["dt_bias"],
                    h1_buf, qkvz0_buf, g_pad_buf, b_pad_buf,
                )
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)
            elif b_kmode == "2k":
                # 2K-Turbo: K_WO_MLP_GDN(_RAW) (47x) + lean K_WO_MLP_RMSQ (16x) + Triton direct-KV-write FA!
                if b_use_mega_mtp:
                    k_g2g = build_wo_mlp_gdn_raw_mega_v14(
                        hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                        stitch_max=stitch_max, sched_mode=sched_mode,
                    )
                else:
                    k_g2g = build_wo_mlp_gdn_mega_v14(
                        hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                        stitch_max=stitch_max, sched_mode=sched_mode,
                    )
                k_g2f = build_wo_mlp_rmsq_mega_v14(
                    hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                    stitch_max=stitch_max, sched_mode=sched_mode,
                )
                k_f2g = None
                dist.barrier(group=tp_dev_grp)
                if b_use_mega_mtp:
                    k_g2g(
                        h0_buf, fa_gated_buf, G0["w_o"], G0["w_o_sc"],
                        G0["post_nw"], G0["w_gu"], G0["w_gu_sc"], G0["w_dn"], G0["w_dn_sc"],
                        G1["in_nw"], G1["w_qkvz"], G1["w_qkvz_sc"], G1["w_ab"], G1["w_ab_sc"],
                        h1_buf, qkv_buf, z_buf, ab_pad_buf,
                    )
                else:
                    k_g2g(
                        h0_buf, fa_gated_buf, G0["w_o"], G0["w_o_sc"],
                        G0["post_nw"], G0["w_gu"], G0["w_gu_sc"], G0["w_dn"], G0["w_dn_sc"],
                        G1["in_nw"], G1["w_qkvz"], G1["w_qkvz_sc"], G1["w_ab"], G1["w_ab_sc"], G1["a_log"], G1["dt_bias"],
                        h1_buf, qkvz1_buf, g_pad_buf, b_pad_buf,
                    )
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)
                k_g2f(
                    h0_buf, fa_gated_buf, G2["w_o"], G2["w_o_sc"],
                    G2["post_nw"], G2["w_gu"], G2["w_gu_sc"], G2["w_dn"], G2["w_dn_sc"],
                    F0["in_nw"], h1_buf, x_i8_buf, x_sc_buf,
                )
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)
            else:
                # 1K-Turbo: 1 SINGLE Mega-Kernel per bucket (63x K_WO_MLP_RMSQ) + zero-VRAM fused Triton boundary ops!
                k_g2g = build_wo_mlp_rmsq_mega_v14(
                    hccl_name=hccl_name, rank=rank, total_tokens=T, device_index=dev_idx,
                    stitch_max=stitch_max, sched_mode=sched_mode,
                )
                k_g2f = None
                k_f2g = None
                dist.barrier(group=tp_dev_grp)
                k_g2g(
                    h0_buf, fa_gated_buf, G0["w_o"], G0["w_o_sc"],
                    G0["post_nw"], G0["w_gu"], G0["w_gu_sc"], G0["w_dn"], G0["w_dn_sc"],
                    G1["in_nw"], h1_buf, x_i8_buf, x_sc_buf,
                )
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

            bundles[B] = dict(
                B=B,
                T=T,
                kernel_mode=b_kmode,
                use_mega_mtp=b_use_mega_mtp,
                use_l63_p2p=b_use_l63_p2p,
                covered_b_acts=covered_b_acts,
                kernels=(k_g2g, k_g2f, k_f2g),
                h0_buf=h0_buf,
                h1_buf=h1_buf,
                h2_buf=h2_buf,
                h_mid_buf=h_mid_buf,
                ar1_buf=ar1_buf,
                ar2_buf=ar2_buf,
                fa_gated_buf=fa_gated_buf,
                h_fin_buf=h_fin_buf,
                aux_bufs=aux_bufs,
                qkvz0_buf=qkvz0_buf,
                qkvz1_buf=qkvz1_buf,
                qkv_buf=qkv_buf,
                z_buf=z_buf,
                b_raw_buf=b_raw_buf,
                a_raw_buf=a_raw_buf,
                ab_pad_buf=ab_pad_buf,
                y_dummy=y_dummy,
                conv_out_buf=conv_out_buf,
                qk_contig_buf=qk_contig_buf,
                g_pad_buf=g_pad_buf,
                b_pad_buf=b_pad_buf,
                q_fa_buf=q_fa_buf,
                k_fa_buf=k_fa_buf,
                v_fa_buf=v_fa_buf,
                gate_fa_buf=gate_fa_buf,
                o_fa_buf=o_fa_buf,
                lse_buf=lse_buf,
                fia_ws=fia_ws,
                out_buf=out_buf,
                cos_buf=cos_buf,
                sin_buf=sin_buf,
                cos_2d=cos_2d,
                sin_2d=sin_2d,
                x_i8_buf=x_i8_buf,
                x_sc_buf=x_sc_buf,
                g12_buf=g12_buf,
                b12_buf=b12_buf,
                bt_buf=bt_buf,
                slot_buf=slot_buf,
                csi_bufs=csi_bufs,
                ssi_bufs=ssi_bufs,
                na_buf=na_buf,
                qsl_buf=qsl_buf,
                asl_buf=asl_buf,
                qsl_consts=qsl_consts,
                asl_consts=asl_consts,
                aq_list=aq_list,
                last_B_act=B,
                ev_prev=torch.npu.Event(),
                max_blks=max_blks_cap,
                y_keep=[],
                run_with_norm=None,
                g_mtp=None,
                prep_graphs={},
            )
            if rank == 0:
                print(
                    f"[V14 COMPILED B={B} T={T} mode={b_kmode} mega_mtp={int(b_use_mega_mtp)} l63_p2p={int(b_use_l63_p2p)}] "
                    f"shared_ws={get_shared_ws_bytes(dev_idx)/1024**2:.1f}MB | "
                    f"free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB "
                    f"({time.perf_counter() - t_comp0:.1f}s elapsed)",
                    flush=True,
                )

        # Optional P0-4b DSpark-7 5-layer PyPTO SHMEM Mega-Kernel install (opt-in, default OFF).
        # Compiled BEFORE `lock_shared_ws(dev_idx)` so DSpark shares the single `_SHARED_WS_BUF`.
        want_dspark_mega = (
            bool(enable_dspark_mega)
            if enable_dspark_mega is not None
            else _env_flag("GDN_PYPTO_DSPARK_MEGA", "0")
        )
        dspark_mega_info = None
        if want_dspark_mega:
            try:
                dspark_mega_info = self.install_pypto_dspark_mega(
                    hccl_name=hccl_name, m1_ext=m1_ext, force=True,
                )
            except Exception as ex:
                if rank == 0:
                    print(f"[V14 DSPARK-MEGA] install skipped due to error: {ex}", flush=True)
                dspark_mega_info = {"installed": False, "error": str(ex)}

        # Lock shared workspace pointer once ALL bucket kernels (+ optional DSpark mega) are compiled & warmed up!
        lock_shared_ws(dev_idx)
        torch.npu.empty_cache()

        # Share ONE temporary NPUGraph memory pool across all prep_graphs (saves ~50-60 MiB at B=16/32!).
        prep_graph_pool = None
        if can_prep_graph and hasattr(torch.npu, "graph_pool_handle"):
            try:
                prep_graph_pool = torch.npu.graph_pool_handle()
            except Exception:
                prep_graph_pool = None

        # Phase B: Capture UpdatableGraph + 100% prep_graph coverage for every compiled bucket
        for B in sorted(bundles.keys(), reverse=True):
            bun = bundles[B]
            T = bun["T"]
            b_kmode = bun["kernel_mode"]
            b_use_mega_mtp = bun["use_mega_mtp"]
            b_use_l63_p2p = bun["use_l63_p2p"]
            covered_b_acts = bun["covered_b_acts"]
            k_g2g, k_g2f, k_f2g = bun["kernels"]
            h0_buf, h1_buf, h2_buf = bun["h0_buf"], bun["h1_buf"], bun["h2_buf"]
            h_mid_buf, ar1_buf, ar2_buf = bun["h_mid_buf"], bun["ar1_buf"], bun["ar2_buf"]
            fa_gated_buf, h_fin_buf, aux_bufs = bun["fa_gated_buf"], bun["h_fin_buf"], bun["aux_bufs"]
            qkvz0_buf, qkvz1_buf = bun["qkvz0_buf"], bun["qkvz1_buf"]
            qkv_buf, z_buf = bun["qkv_buf"], bun["z_buf"]
            b_raw_buf, a_raw_buf, ab_pad_buf = bun["b_raw_buf"], bun["a_raw_buf"], bun["ab_pad_buf"]
            conv_out_buf, qk_contig_buf = bun["conv_out_buf"], bun["qk_contig_buf"]
            g_pad_buf, b_pad_buf = bun["g_pad_buf"], bun["b_pad_buf"]
            g12_buf, b12_buf = bun["g12_buf"], bun["b12_buf"]
            q_fa_buf, k_fa_buf, v_fa_buf = bun["q_fa_buf"], bun["k_fa_buf"], bun["v_fa_buf"]
            gate_fa_buf, o_fa_buf, lse_buf, out_buf = bun["gate_fa_buf"], bun["o_fa_buf"], bun["lse_buf"], bun["out_buf"]
            cos_buf, sin_buf, cos_2d, sin_2d = bun["cos_buf"], bun["sin_buf"], bun["cos_2d"], bun["sin_2d"]
            x_i8_buf, x_sc_buf = bun["x_i8_buf"], bun["x_sc_buf"]
            bt_buf, slot_buf, fia_ws, aq_list = bun["bt_buf"], bun["slot_buf"], bun["fia_ws"], bun["aq_list"]
            csi_bufs, ssi_bufs, na_buf = bun["csi_bufs"], bun["ssi_bufs"], bun["na_buf"]
            qsl_buf, asl_buf = bun["qsl_buf"], bun["asl_buf"]
            qsl_consts, asl_consts = bun["qsl_consts"], bun["asl_consts"]

            def _make_runner(
                _B, _T, _bkm, _use_mtp, _use_l63_p2p, _kg2g, _kg2f, _kf2g,
                _h0, _h1, _h2, _hmid, _ar1, _ar2, _fag, _hfin, _auxs,
                _qz0, _qz1, _qkv, _z, _braw, _araw, _abpad,
                _cout, _qkc, _gp, _bp, _g12, _b12,
                _qfa, _kfa, _vfa, _gfa, _ofa, _lse, _obuf,
                _cos, _sin, _cos2d, _sin2d, _xi8, _xsc, _bt, _sl, _ws, _aq,
                _csis, _ssis, _na, _qsl, _asl,
            ):
                provs = [_TndFIAProvider() for _ in range(16)]
                y_keep = []
                # Pre-create zero-copy strided [B, Q, 12] views over ab_pad_buf [T, 32]
                # (eliminates 47 unpack_ab_pad32_triton launches = -2.5~2.6 ms/step!)
                if _use_mtp and _bkm == "2k" and m1_supports_ab_pad32 and _abpad is not None:
                    _ab_pad_3d = _abpad.view(_B, Q, ab_pad)
                    _a_pad_view = _ab_pad_3d[:, :, :n_v_gdn_tp]
                    _b_pad_view = _ab_pad_3d[:, :, ab_b_off : ab_b_off + n_v_gdn_tp]
                else:
                    _a_pad_view = None
                    _b_pad_view = None

                def _run_with_norm(capture_fia=True, skv_override=None):
                    skv = [Q] * _B if skv_override is None else skv_override
                    s_pair = (_h1, _h2) if need_aux0 else (_h1, _h0)
                    s_idx = 0
                    qzc, qzn = _qz0, _qz1

                    # Layer 0 entry (native FRACTAL_NZ, 1x -> avoids compiling an extra kernel per bucket!)
                    G0_l = gdn_layers[0]
                    hc = _h0
                    x0_n, _ = torch_npu.npu_rms_norm(_h0, G0_l["in_nw_bf16"], 1e-6)
                    x0_i8, x0_sc = torch_npu.npu_dynamic_quant(x0_n)
                    if _use_mtp:
                        qkvz0 = torch_npu.npu_quant_matmul(
                            x0_i8, G0_l["w_qkvz"], G0_l["w_qkvz_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
                        )
                        ba0 = torch_npu.npu_quant_matmul(
                            x0_i8, G0_l["w_ba_raw"], G0_l["w_ba_raw_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
                        )
                        m1_ext.run_split_qkvzba_gqa_m1(
                            qkvz0, ba0, _qkv, _z.view(_T, n_v_gdn_tp, d_gdn), _braw, _araw,
                            1, n_v_gdn_tp, kw, d_gdn,
                        )
                    elif _bkm == "1k":
                        qzc = torch_npu.npu_quant_matmul(
                            x0_i8, G0_l["w_qkvz"], G0_l["w_qkvz_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
                        )
                        ba0 = torch_npu.npu_quant_matmul(
                            x0_i8, G0_l["w_ba_raw"], G0_l["w_ba_raw_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
                        )
                        gdn_gating_ba_triton(G0_l["a_log_raw"], ba0, G0_l["dt_bias_raw"], _g12, _b12)
                    else:
                        qzc.copy_(torch_npu.npu_quant_matmul(
                            x0_i8, G0_l["w_qkvz"], G0_l["w_qkvz_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
                        ))
                        ba0 = torch_npu.npu_quant_matmul(
                            x0_i8, G0_l["w_ba_raw"], G0_l["w_ba_raw_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
                        )
                        a0 = ba0[:, n_v_gdn_tp:].float() + G0_l["dt_bias_12"]
                        _gp[:, :n_v_gdn_tp].copy_(-G0_l["exp_a_log_12"] * torch.nn.functional.softplus(a0))
                        _bp[:, :n_v_gdn_tp].copy_(torch.sigmoid(ba0[:, :n_v_gdn_tp].float()).to(torch.bfloat16))

                    def _next_h_out(layer_idx_done: int):
                        nonlocal s_idx
                        slot = aux_after_layer.get(layer_idx_done)
                        if slot is not None:
                            return _auxs[slot]
                        dst = s_pair[s_idx]
                        s_idx ^= 1
                        if dst is hc:
                            dst = s_pair[s_idx]
                            s_idx ^= 1
                        return dst

                    def _native_gdn_inproj(Gn):
                        sc1 = _xsc.view(_T)
                        qz_next = torch_npu.npu_quant_matmul(
                            _xi8, Gn["w_qkvz"], Gn["w_qkvz_sc_1d"], pertoken_scale=sc1, output_dtype=torch.bfloat16
                        )
                        ba = torch_npu.npu_quant_matmul(
                            _xi8, Gn["w_ba_raw"], Gn["w_ba_raw_sc_1d"], pertoken_scale=sc1, output_dtype=torch.bfloat16
                        )
                        if _use_mtp:
                            m1_ext.run_split_qkvzba_gqa_m1(
                                qz_next, ba, _qkv, _z.view(_T, n_v_gdn_tp, d_gdn), _braw, _araw,
                                1, n_v_gdn_tp, kw, d_gdn,
                            )
                            return None
                        gdn_gating_ba_triton(Gn["a_log_raw"], ba, Gn["dt_bias_raw"], _g12, _b12)
                        return qz_next

                    def _native_fa_inproj(F, kv_i):
                        sc1 = _xsc.view(_T)
                        qkv = torch_npu.npu_quant_matmul(
                            _xi8, F["w_qkv_raw"], F["w_qkv_raw_sc_1d"], pertoken_scale=sc1, output_dtype=torch.bfloat16
                        )
                        if fa_direct_kv:
                            fa_qkv_norm_rope_cache_triton(
                                qkv, F["q_nw_1d"], F["k_nw_1d"], _cos2d, _sin2d, _sl,
                                _qfa, _gfa, kv_i[0], kv_i[1], fa_block_size,
                            )
                        else:
                            fa_qkv_norm_rope_out_triton(
                                qkv, F["q_nw_1d"], F["k_nw_1d"], _cos2d, _sin2d,
                                _qfa, _kfa, _vfa, _gfa,
                            )

                    g_arg = None if _use_mtp else (_g12 if _bkm == "1k" else _gp[:, :n_v_gdn_tp])
                    b_arg = None if _use_mtp else (_b12 if _bkm == "1k" else _bp[:, :n_v_gdn_tp])

                    for bi in range(16):
                        kv_i = fa_kv_caches[bi]
                        for sub in range(3):
                            gi = bi * 3 + sub
                            li_cur = bi * 4 + sub
                            G = gdn_layers[gi]
                            g_kv = gdn_kv_caches[gi]
                            gid = gdn_layer_gids[gi]
                            hn = _next_h_out(li_cur)
                            if _use_mtp:
                                # P0-1: Single fused Ascend C AIV MegaGdnMtpDecode replaces ALL 5 unfused GDN ops
                                # (causal_conv1d_update + _qkc.copy_ + l2norm_fwd + recurrent_gdn + gdn_norm_gate)!
                                if _bkm == "2k" and gi > 0:
                                    if _a_pad_view is not None:
                                        _b_in_mtp = _b_pad_view
                                        _a_in_mtp = _a_pad_view
                                    else:
                                        unpack_ab_pad32_triton(_abpad, _braw, _araw)
                                        _b_in_mtp = _braw.view(_B, Q, n_v_gdn_tp)
                                        _a_in_mtp = _araw.view(_B, Q, n_v_gdn_tp)
                                else:
                                    _b_in_mtp = _braw.view(_B, Q, n_v_gdn_tp)
                                    _a_in_mtp = _araw.view(_B, Q, n_v_gdn_tp)
                                ssi_2d = _ssis[gid].view(_B, Q)
                                m1_ext.run_mtp_decode_m1(
                                    _qkv.view(_B, Q, cw),
                                    _z.view(_B, Q, n_v_gdn_tp, d_gdn),
                                    _b_in_mtp,
                                    _a_in_mtp,
                                    G["conv_w_mtp"],
                                    g_kv[0],
                                    G["a_log_mtp"],
                                    G["dt_bias_mtp"],
                                    g_kv[1],
                                    ssi_2d,
                                    ssi_2d,
                                    _na,
                                    G["norm_w_bf16"],
                                    _cout.view(_B, Q, cw),
                                    _fag.view(_B, Q, n_v_gdn_tp, d_gdn),
                                    False,
                                    True,
                                )
                                if _bkm == "2k":
                                    if sub < 2:
                                        Gn = gdn_layers[gi + 1]
                                        _kg2g(
                                            hc, _fag, G["w_o"], G["w_o_sc"],
                                            G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                            Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                            hn, _qkv, _z, _abpad,
                                        )
                                        hc = hn
                                    else:
                                        F = fa_layers[bi]
                                        _kg2f(
                                            hc, _fag, G["w_o"], G["w_o_sc"],
                                            G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                            F["in_nw"], hn, _xi8, _xsc,
                                        )
                                        hc = hn
                                        _native_fa_inproj(F, kv_i)
                                else:
                                    if sub < 2:
                                        Gn = gdn_layers[gi + 1]
                                        _kg2g(
                                            hc, _fag, G["w_o"], G["w_o_sc"],
                                            G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                            Gn["in_nw"], hn, _xi8, _xsc,
                                        )
                                        hc = hn
                                        _native_gdn_inproj(Gn)
                                    else:
                                        F = fa_layers[bi]
                                        _kg2g(
                                            hc, _fag, G["w_o"], G["w_o_sc"],
                                            G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                            F["in_nw"], hn, _xi8, _xsc,
                                        )
                                        hc = hn
                                        _native_fa_inproj(F, kv_i)
                                continue

                            causal_conv1d_update(
                                qzc[:, :cw], g_kv[0], G["conv_w"],
                                bias=G["conv_bias"], activation="silu",
                                conv_state_indices=_csis[gid],
                                num_accepted_tokens=_na,
                                query_start_loc=_qsl,
                                max_query_len=Q,
                                null_block_id=0,
                                out=_cout,
                            )
                            _qkc.copy_(_cout[:, : 2 * kw])
                            qk = l2norm_fwd(_qkc.view(1, _T, 2 * n_k_gdn_tp, d_gdn)).squeeze(0)
                            y_gdn = recurrent_gated_delta_rule(
                                qk[:, :n_k_gdn_tp, :],
                                qk[:, n_k_gdn_tp:, :],
                                _cout[:, 2 * kw :].view(_T, n_v_gdn_tp, d_gdn),
                                g_kv[1],
                                g=g_arg,
                                beta=b_arg,
                                scale=scale_gdn,
                                actual_seq_lengths=_asl,
                                ssm_state_indices=_ssis[gid],
                                num_accepted_tokens=_na,
                            )
                            if capture_fia:
                                y_keep.append(y_gdn)
                            if _bkm == "3k":
                                if sub < 2:
                                    Gn = gdn_layers[gi + 1]
                                    _kg2g(
                                        hc, y_gdn.view(_T, vw), qzc, G["norm_w_12"], G["w_o"], G["w_o_sc"],
                                        G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                        Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                        Gn["a_log"], Gn["dt_bias"],
                                        hn, qzn, _gp, _bp,
                                    )
                                    hc = hn
                                    qzc, qzn = qzn, qzc
                                else:
                                    F = fa_layers[bi]
                                    _kg2f(
                                        hc, y_gdn.view(_T, vw), qzc, G["norm_w_12"], G["w_o"], G["w_o_sc"],
                                        G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                        F["in_nw"], F["w_kqvg"], F["w_kqvg_sc"], F["qk_nw"], _cos, _sin,
                                        hn, _qfa, _kfa, _vfa, _gfa,
                                    )
                                    hc = hn
                            elif _bkm == "2k":
                                gdn_norm_gate_triton(y_gdn, qzc, G["norm_w_1d"], _fag)
                                if sub < 2:
                                    Gn = gdn_layers[gi + 1]
                                    _kg2g(
                                        hc, _fag, G["w_o"], G["w_o_sc"],
                                        G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                        Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                        Gn["a_log"], Gn["dt_bias"],
                                        hn, qzn, _gp, _bp,
                                    )
                                    hc = hn
                                    qzc, qzn = qzn, qzc
                                else:
                                    F = fa_layers[bi]
                                    _kg2f(
                                        hc, _fag, G["w_o"], G["w_o_sc"],
                                        G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                        F["in_nw"], hn, _xi8, _xsc,
                                    )
                                    hc = hn
                                    _native_fa_inproj(F, kv_i)
                            else:
                                # 1K-Turbo: 1 single kernel + zero-VRAM fused Triton boundary ops + direct KV cache write!
                                gdn_norm_gate_triton(y_gdn, qzc, G["norm_w_1d"], _fag)
                                if sub < 2:
                                    Gn = gdn_layers[gi + 1]
                                    _kg2g(
                                        hc, _fag, G["w_o"], G["w_o_sc"],
                                        G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                        Gn["in_nw"], hn, _xi8, _xsc,
                                    )
                                    hc = hn
                                    qzc = _native_gdn_inproj(Gn)
                                else:
                                    F = fa_layers[bi]
                                    _kg2g(
                                        hc, _fag, G["w_o"], G["w_o_sc"],
                                        G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                        F["in_nw"], hn, _xi8, _xsc,
                                    )
                                    hc = hn
                                    _native_fa_inproj(F, kv_i)

                        if _bkm == "3k" or not fa_direct_kv:
                            DeviceOperator.reshape_and_cache(
                                key=_kfa,
                                value=_vfa,
                                key_cache=kv_i[0],
                                value_cache=kv_i[1],
                                slot_mapping=_sl,
                                use_bnsd=use_bnsd_kv,
                            )
                        fia_kwargs = {
                            "query": _qfa,
                            "key": fa_k_views[bi],
                            "value": fa_v_views[bi],
                            "atten_mask": tri_mask,
                            "block_table": _bt,
                            "input_layout": "TND",
                            "block_size": fa_block_size,
                            "actual_seq_lengths": _aq,
                            "actual_seq_lengths_kv": skv,
                            "num_key_value_heads": n_kv_fa_tp,
                            "num_heads": n_q_fa_tp,
                            "pre_tokens": 2147483647,
                            "next_tokens": 2147483647,
                            "scale": scale_fa,
                            "sparse_mode": 3,
                            "workspace": _ws,
                            "out": [_ofa, _lse],
                        }
                        if capture_fia:
                            register_task(
                                torch_npu.npu_fused_infer_attention_score.out,
                                fia_kwargs,
                                provs[bi],
                            )
                        else:
                            torch_npu.npu_fused_infer_attention_score.out(**fia_kwargs)

                        F = fa_layers[bi]
                        li_fa = bi * 4 + 3
                        if bi < 15:
                            Gn = gdn_layers[(bi + 1) * 3]
                            hn = _next_h_out(li_fa)
                            if _bkm == "3k":
                                _kf2g(
                                    hc, _ofa.view(_T, q_w_fa), _gfa, F["w_o"], F["w_o_sc"],
                                    F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                    Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                    Gn["a_log"], Gn["dt_bias"],
                                    hn, qzc, _gp, _bp,
                                )
                            elif _bkm == "2k":
                                torch.mul(_ofa.view(_T, q_w_fa), _gfa, out=_fag)
                                if _use_mtp:
                                    _kg2g(
                                        hc, _fag, F["w_o"], F["w_o_sc"],
                                        F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                        Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                        hn, _qkv, _z, _abpad,
                                    )
                                else:
                                    _kg2g(
                                        hc, _fag, F["w_o"], F["w_o_sc"],
                                        F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                        Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                        Gn["a_log"], Gn["dt_bias"],
                                        hn, qzc, _gp, _bp,
                                    )
                            else:
                                torch.mul(_ofa.view(_T, q_w_fa), _gfa, out=_fag)
                                _kg2g(
                                    hc, _fag, F["w_o"], F["w_o_sc"],
                                    F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                    Gn["in_nw"], hn, _xi8, _xsc,
                                )
                                qzc = _native_gdn_inproj(Gn)
                            hc = hn
                        else:
                            # Layer 63 final: 2x Mode-0 Direct-IPC P2P AR+Add+RMSNorm (each a full 4-rank barrier
                            # guaranteeing clean SHMEM wrap between consecutive graph replays!), with HCCL fallback.
                            torch.mul(_ofa.view(_T, q_w_fa), _gfa, out=_fag)
                            fa_i8, fa_sc = torch_npu.npu_dynamic_quant(_fag)
                            _ar1.copy_(torch_npu.npu_quant_matmul(
                                fa_i8, F["w_o"], F["w_o_sc_1d"], pertoken_scale=fa_sc, output_dtype=torch.bfloat16
                            ))
                            if _use_l63_p2p:
                                # Reuse _ar2 as temporary RMSNorm output (read by npu_dynamic_quant before w_dn writes _ar2).
                                m1_ext.run_p2p_allreduce_rmsnorm_m1(
                                    _ar1, hc, F["post_nw_raw_bf16"], _ar2, _hmid, 1e-6, True,
                                )
                                xm_i8, xm_sc = torch_npu.npu_dynamic_quant(_ar2)
                            else:
                                dist.all_reduce(_ar1, group=tp_dev_grp)
                                torch.add(hc, _ar1, out=_hmid)
                                xm_n, _ = torch_npu.npu_rms_norm(_hmid, F["post_nw_bf16"], 1e-6)
                                xm_i8, xm_sc = torch_npu.npu_dynamic_quant(xm_n)
                            gu_bf = torch_npu.npu_quant_matmul(
                                xm_i8, F["w_gu"], F["w_gu_sc_1d"], pertoken_scale=xm_sc, output_dtype=torch.bfloat16
                            )
                            swi_bf = torch_npu.npu_swiglu(gu_bf, dim=-1)
                            swi_i8, swi_sc = torch_npu.npu_dynamic_quant(swi_bf)
                            _ar2.copy_(torch_npu.npu_quant_matmul(
                                swi_i8, F["w_dn"], F["w_dn_sc_1d"], pertoken_scale=swi_sc, output_dtype=torch.bfloat16
                            ))
                            if _use_l63_p2p:
                                m1_ext.run_p2p_allreduce_rmsnorm_m1(
                                    _ar2, _hmid, final_nw_raw_bf16, _obuf, _hfin, 1e-6, True,
                                )
                            else:
                                dist.all_reduce(_ar2, group=tp_dev_grp)
                                torch.add(_hmid, _ar2, out=_hfin)
                                fin_y, _ = torch_npu.npu_rms_norm(_hfin, final_nw_bf16, 1e-6)
                                _obuf.copy_(fin_y)

                return _run_with_norm, y_keep

            run_with_norm, y_keep = _make_runner(
                B, T, b_kmode, b_use_mega_mtp, b_use_l63_p2p, k_g2g, k_g2f, k_f2g,
                h0_buf, h1_buf, h2_buf, h_mid_buf, ar1_buf, ar2_buf, fa_gated_buf, h_fin_buf, aux_bufs,
                qkvz0_buf, qkvz1_buf, qkv_buf, z_buf, b_raw_buf, a_raw_buf, ab_pad_buf,
                conv_out_buf, qk_contig_buf, g_pad_buf, b_pad_buf, g12_buf, b12_buf,
                q_fa_buf, k_fa_buf, v_fa_buf, gate_fa_buf, o_fa_buf, lse_buf, out_buf,
                cos_buf, sin_buf, cos_2d, sin_2d, x_i8_buf, x_sc_buf, bt_buf, slot_buf, fia_ws, aq_list,
                csi_bufs, ssi_bufs, na_buf, qsl_buf, asl_buf,
            )

            g_mtp = None
            prep_graphs = {}
            with torch.inference_mode():
                run_with_norm(capture_fia=False)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

                if use_npugraph:
                    g_mtp = UpdatableGraph()
                    with torch.npu.graph(g_mtp):
                        run_with_norm(capture_fia=True)
                    torch.npu.synchronize()
                    dist.barrier(group=tp_dev_grp)
                    torch.npu.synchronize()

                    # Verify 2 consecutive pipelined replays + dynamic FIA updates with proper ev_prev handoff
                    ev_w = torch.npu.Event()
                    for _ in range(2):
                        ev_w.record()
                        ta = g_mtp.resolve_tasks(ContextSource((aq_list, [Q] * B)))
                        g_mtp.replay()
                        update_stream.wait_event(ev_w)
                        g_mtp.update(update_stream, ta)
                    torch.npu.synchronize()
                    dist.barrier(group=tp_dev_grp)
                    if rank == 0:
                        n_k = {"3k": 3, "2k": 2, "1k": 1}[b_kmode]
                        print(
                            f"[V14-{b_kmode.upper()} B={B} T={T} mega_mtp={int(b_use_mega_mtp)} l63_p2p={int(b_use_l63_p2p)}] "
                            f"{n_k} mega-kernel(s) + UpdatableGraph 2x OK | "
                            f"free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB | "
                            f"shared_ws={get_shared_ws_bytes(dev_idx)/1024**2:.1f}MB",
                            flush=True,
                        )

                # Capture 1-replay prep_graph for EVERY B_act covered by this bucket (full coverage for B_act=1..max_B!)
                if (
                    can_prep_graph
                    and int(mr_ids_gpu.shape[0]) >= T
                    and int(mr_pos_row0.shape[0]) >= T
                    and int(mr_slot0_gpu.shape[0]) >= T
                    and int(mr_na_gpu.shape[0]) >= B
                    and int(mr_bt0_gpu.shape[0]) >= B
                    and ((not is_align_mode) or (mr_seq_lens_gpu is not None and int(mr_seq_lens_gpu.shape[0]) >= B))
                    and all(int(t.shape[0]) >= B and int(t.shape[1]) >= Q for t in mr_gdn_bts_gpu)
                ):
                    sav_ids = mr_ids_gpu[:T].clone()
                    sav_pos = mr_pos_row0[:T].clone()
                    sav_slot = mr_slot0_gpu[:T].clone()
                    sav_na = mr_na_gpu[:B].clone()
                    sav_bt0 = mr_bt0_gpu[:B, :bt0_copy_cols].clone()
                    sav_gbts = [t[:B, :Q].clone() for t in mr_gdn_bts_gpu]
                    sav_sl = mr_seq_lens_gpu[:B].clone() if is_align_mode else None
                    try:
                        mr_ids_gpu[:T].zero_()
                        mr_pos_row0[:T].zero_()
                        mr_slot0_gpu[:T].fill_(-1)
                        mr_na_gpu[:B].fill_(1)
                        mr_bt0_gpu[:B, :bt0_copy_cols].zero_()
                        for t in mr_gdn_bts_gpu:
                            t[:B, :Q].zero_()
                        if is_align_mode:
                            mr_seq_lens_gpu[:B].fill_(Q)
                        torch.npu.synchronize()
                        dist.barrier(group=tp_dev_grp)

                        for ba in covered_b_acts:
                            ta_tok = ba * Q
                            qc = qsl_consts[ba]
                            ac = asl_consts[ba]

                            def _do_prep(_ba=ba, _ta=ta_tok, _qc=qc, _ac=ac, _mtp=b_use_mega_mtp):
                                h0_buf[:_ta].copy_(backbone.embed_input_ids(mr_ids_gpu[:_ta]))
                                p_i64 = mr_pos_row0[:_ta] if mr_pos_row0.dtype == torch.int64 else mr_pos_row0[:_ta].long()
                                torch.index_select(cos_tbl, 0, p_i64, out=cos_2d[:_ta])
                                torch.index_select(sin_tbl, 0, p_i64, out=sin_2d[:_ta])
                                slot_buf[:_ta].copy_(mr_slot0_gpu[:_ta])
                                na_buf[:_ba].copy_(mr_na_gpu[:_ba])
                                if is_align_mode:
                                    sl_ba = mr_seq_lens_gpu[:_ba]
                                    if align_uniform_spec:
                                        s_idx = torch.div(
                                            sl_ba - 1, gdn_mamba_block_sizes[0], rounding_mode="floor"
                                        ).clamp(min=0)
                                        g_idx = (s_idx.unsqueeze(1) + align_offsets_i32).to(torch.int64).clamp(
                                            max=gdn_bt_cols[0] - 1
                                        )
                                        for gid in range(n_gdn_groups):
                                            st_2d = torch.gather(mr_gdn_bts_gpu[gid][:_ba], 1, g_idx)
                                            csi_bufs[gid][:_ba].copy_(st_2d[:, 0])
                                            ssi_bufs[gid][:_ta].copy_(st_2d.reshape(-1))
                                    else:
                                        for gid in range(n_gdn_groups):
                                            s_idx = torch.div(
                                                sl_ba - 1, gdn_mamba_block_sizes[gid], rounding_mode="floor"
                                            ).clamp(min=0)
                                            g_idx = (s_idx.unsqueeze(1) + align_offsets_i32).to(torch.int64).clamp(
                                                max=gdn_bt_cols[gid] - 1
                                            )
                                            st_2d = torch.gather(mr_gdn_bts_gpu[gid][:_ba], 1, g_idx)
                                            csi_bufs[gid][:_ba].copy_(st_2d[:, 0])
                                            ssi_bufs[gid][:_ta].copy_(st_2d.reshape(-1))
                                else:
                                    for gid in range(n_gdn_groups):
                                        st_2d = mr_gdn_bts_gpu[gid][:_ba, :Q]
                                        csi_bufs[gid][:_ba].copy_(st_2d[:, 0])
                                        ssi_bufs[gid][:_ta].copy_(st_2d.reshape(-1))
                                bt_buf[:_ba, :bt0_copy_cols].copy_(mr_bt0_gpu[:_ba, :bt0_copy_cols])
                                if _ba < B:
                                    h0_buf[_ta:].zero_()
                                    slot_buf[_ta:].fill_(-1)
                                    na_buf[_ba:].fill_(1)
                                    for gid in range(n_gdn_groups):
                                        csi_bufs[gid][_ba:].zero_()
                                        if _mtp:
                                            ssi_bufs[gid][_ta:].fill_(-1)
                                        else:
                                            ssi_bufs[gid][_ta:].zero_()
                                    bt_buf[_ba:B, :1].copy_(bt_buf[0:1, :1].expand(B - _ba, 1))
                                qsl_buf.copy_(_qc)
                                asl_buf.copy_(_ac)

                            _do_prep()
                            torch.npu.synchronize()
                            pg = torch.npu.NPUGraph()
                            ctx_pg = (
                                torch.npu.graph(pg, pool=prep_graph_pool)
                                if prep_graph_pool is not None
                                else torch.npu.graph(pg)
                            )
                            with ctx_pg:
                                _do_prep()
                            torch.npu.synchronize()
                            pg.replay()
                            torch.npu.synchronize()
                            prep_graphs[ba] = pg
                            prep_graphs_captured += 1
                        dist.barrier(group=tp_dev_grp)
                    except Exception as ex:
                        if rank == 0:
                            print(f"[V14] prep_graph capture fallback for B={B}: {ex}", flush=True)
                        prep_graphs = {}
                    finally:
                        mr_ids_gpu[:T].copy_(sav_ids)
                        mr_pos_row0[:T].copy_(sav_pos)
                        mr_slot0_gpu[:T].copy_(sav_slot)
                        mr_na_gpu[:B].copy_(sav_na)
                        mr_bt0_gpu[:B, :bt0_copy_cols].copy_(sav_bt0)
                        for t, sv in zip(mr_gdn_bts_gpu, sav_gbts):
                            t[:B, :Q].copy_(sv)
                        if is_align_mode and sav_sl is not None:
                            mr_seq_lens_gpu[:B].copy_(sav_sl)
                        torch.npu.synchronize()
                        dist.barrier(group=tp_dev_grp)

                for g_kv in gdn_kv_caches:
                    g_kv[0][0].zero_()
                    g_kv[1][0].zero_()
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

            bun["y_keep"] = y_keep
            bun["run_with_norm"] = run_with_norm
            bun["g_mtp"] = g_mtp
            bun["prep_graphs"] = prep_graphs
            free_now_gb = torch.npu.mem_get_info()[0] / 1024**3
            if rank == 0:
                print(
                    f"[V14 {spec_method} Q={Q}] B={B} (T={T}, shmem={'dual_bfly' if T>=32 else 'bfly'}, "
                    f"aux={len(aux_layers)}, prep_gs={sorted(prep_graphs.keys())}, "
                    f"shared_ws={get_shared_ws_bytes(dev_idx)/1024**2:.1f}MB, free_hbm={free_now_gb:.2f}GiB) "
                    f"compiled+captured ({time.perf_counter() - t_comp0:.1f}s elapsed)",
                    flush=True,
                )

        t_comp_s = time.perf_counter() - t_comp0

        self._pypto_rank = rank
        self._pypto_dev = dev
        self._pypto_Q = Q
        self._pypto_kernel_mode = kernel_mode
        self._pypto_spec_method = spec_method
        self._pypto_aux_layers = aux_layers
        self._pypto_max_B = max_B
        self._pypto_max_seq = min(rope_len - 1, int(max_seq))
        self._pypto_batch_sizes = batch_sizes
        self._pypto_fa_block_size = fa_block_size
        self._pypto_gdn_layers = gdn_layers
        self._pypto_fa_layers = fa_layers
        self._pypto_final_nw = final_nw_bf16
        self._pypto_fa_kv_caches = fa_kv_caches
        self._pypto_fa_k_views = fa_k_views
        self._pypto_fa_v_views = fa_v_views
        self._pypto_gdn_kv_caches = gdn_kv_caches
        self._pypto_gdn_layer_gids = gdn_layer_gids
        self._pypto_gdn_group_rep_names = gdn_group_rep_names
        self._pypto_n_gdn_groups = n_gdn_groups
        self._pypto_cos_tbl = cos_tbl
        self._pypto_sin_tbl = sin_tbl
        self._pypto_tri_mask = tri_mask
        self._pypto_update_stream = update_stream
        self._pypto_out_pad_buf = out_pad_buf
        self._pypto_aux_pad_bufs = aux_pad_bufs
        self._pypto_bundles = bundles
        self._pypto_use_npugraph = bool(use_npugraph)
        self._pypto_gdn_names = gdn_layer_names
        self._pypto_fa_names = fa_layer_names

        self._pypto_prev_req_ids = None
        self._pypto_prev_seqs = None
        self._pypto_verify_steps = int(verify_steps)
        self._pypto_verify_done = 0
        self._pypto_verify_mixed_steps = int(verify_mixed_steps)
        self._pypto_verify_mixed_done = 0
        self._pypto_enable_mixed = bool(enable_mixed)
        self._pypto_mixed_max_T = int(mixed_max_tokens)
        self._pypto_avail_bucket_Ts = tuple(sorted(b * Q for b in batch_sizes))
        self._pypto_gdn_modules = gdn_modules
        self._pypto_fa_modules = fa_modules
        self._pypto_record_events = bool(record_events)
        self._pypto_decode_events = []
        self._pypto_mixed_events = []
        self._pypto_native_prefill_events = []
        self._pypto_step_ts = []
        self._pypto_itl_ms = []
        self._pypto_verify_logs = []
        self._pypto_mixed_verify_logs = []
        self._pypto_decode_hits = 0
        self._pypto_mixed_hits = 0
        self._pypto_mixed_pd_hits = 0
        self._pypto_native_prefill_hits = 0
        self._pypto_fast_prefill_hits = 0
        self._pypto_fast_prefill_2s4_hits = 0
        self._pypto_fast_prefill_2s2_hits = 0
        self._pypto_fast_prefill_1s_hits = 0
        self._pypto_prefill_verify_steps = int(os.environ.get("PYPTO_V14_PREFILL_VERIFY_STEPS", "0"))
        self._pypto_prefill_verify_done = 0
        self._pypto_prefill_verify_logs = []
        self._pypto_prefill_sp_enable = os.environ.get("PYPTO_V14_PREFILL_SP", str(prefill_sp_default)) == "1"
        self._pypto_prefill_sp_mode = os.environ.get("PYPTO_V14_PREFILL_SP_MODE", "auto").strip().lower()
        self._pypto_prefill_sp_min_T = int(os.environ.get("PYPTO_V14_PREFILL_SP_MIN_T", "512"))
        self._pypto_prefill_sp_2s2_min_T = int(os.environ.get("PYPTO_V14_PREFILL_SP_2S2_MIN_T", "2560"))
        self._pypto_prefill_sp_2s4_min_T = int(os.environ.get("PYPTO_V14_PREFILL_SP_2S4_MIN_T", "5632"))
        self._pypto_prefill_comm_stream = torch.npu.Stream()
        self._pypto_hccl_name = hccl_name
        self._pypto_fallback_hits = 0
        self._pypto_aclgraph_fallback_hits = 0
        self._pypto_fast_gdn_meta_hits = 0
        self._pypto_fast_spec_meta_hits = 0
        self._pypto_prep_graph_hits = 0
        self._pypto_acc_toks_sum = 0
        self._pypto_acc_steps = 0

        ext = self

        # 4A. Static `_calc_spec_decode_metadata` Fast-Path (target-verify side only)
        fast_spec_meta_hooked = False
        if fast_gdn_metadata and mr is not None and hasattr(mr, "_calc_spec_decode_metadata"):
            static_spec_tbl = {}
            for b in range(1, max_B + 1):
                static_spec_tbl[b] = (
                    [Q - 1] * b,
                    torch.arange(Q - 1, b * (Q - 1) + 1, Q - 1, dtype=torch.int32, device=dev),
                    torch.arange(Q, b * Q + 1, Q, dtype=torch.int32, device=dev),
                    torch.tensor([i * Q + j for i in range(b) for j in range(Q - 1)], dtype=torch.int32, device=dev),
                    torch.arange(Q - 1, b * Q, Q, dtype=torch.int32, device=dev),
                    torch.arange(0, b * Q, dtype=torch.int32, device=dev),
                )
            orig_calc_spec = getattr(mr, "_v14_orig_calc_spec", mr._calc_spec_decode_metadata)
            mr._v14_orig_calc_spec = orig_calc_spec

            def _fast_calc_spec_decode_metadata(num_draft_tokens, cu_num_scheduled_tokens):
                b = int(num_draft_tokens.shape[0])
                if (
                    1 <= b <= max_B
                    and int(cu_num_scheduled_tokens[-1]) == b * Q
                    and bool((num_draft_tokens == (Q - 1)).all())
                ):
                    ext._pypto_fast_spec_meta_hits += 1
                    nd_list, cu_d, cu_s, tgt_idx, bon_idx, log_idx = static_spec_tbl[b]
                    draft_ids = mr.input_ids.gpu[: b * Q].view(b, Q)[:, 1:].reshape(-1)
                    return SpecDecodeMetadata(
                        draft_token_ids=draft_ids,
                        num_draft_tokens=nd_list,
                        cu_num_draft_tokens=cu_d,
                        cu_num_sampled_tokens=cu_s,
                        target_logits_indices=tgt_idx,
                        bonus_logits_indices=bon_idx,
                        logits_indices=log_idx,
                    )
                return orig_calc_spec(num_draft_tokens, cu_num_scheduled_tokens)

            mr._calc_spec_decode_metadata = _fast_calc_spec_decode_metadata
            fast_spec_meta_hooked = True

        # 4B. Full `_build_attention_metadata` Fast-Path (keeps kv0 FA+Drafter 100% native; supports none/all/align!)
        fast_build_am_hooked = False
        fast_gdn_builders_hooked = 0
        if (
            fast_gdn_metadata
            and mr is not None
            and hasattr(mr, "attn_groups")
            and (mamba_cache_mode in ("all", "none") or (is_align_mode and align_mode_supported))
        ):
            kv_groups_cfg = mr.kv_cache_config.kv_cache_groups
            fa_builder0 = mr.attn_groups[0][0].get_metadata_builder(0) if len(mr.attn_groups) >= 1 and len(mr.attn_groups[0]) == 1 else None
            fa_lns0 = tuple(mr.attn_groups[0][0].layer_names) if fa_builder0 is not None else ()
            gdn_kv_meta_specs = []
            all_single_attn_grp = True
            for kv_gid in range(1, len(kv_groups_cfg)):
                if len(mr.attn_groups[kv_gid]) != 1:
                    all_single_attn_grp = False
                    break
                b_g = mr.attn_groups[kv_gid][0].get_metadata_builder(0)
                if not isinstance(b_g, GDNAttentionMetadataBuilder):
                    all_single_attn_grp = False
                    break
                gdn_kv_meta_specs.append((kv_gid, tuple(mr.attn_groups[kv_gid][0].layer_names)))

            drafter_in_kv0 = (
                getattr(mr, "drafter", None) is not None
                and hasattr(mr.drafter, "attn_layer_names")
                and len(mr.drafter.attn_layer_names) > 0
                and all(ln in fa_lns0 for ln in mr.drafter.attn_layer_names)
            )
            if (
                all_single_attn_grp
                and fa_builder0 is not None
                and len(gdn_kv_meta_specs) == n_gdn_groups
                and drafter_in_kv0
                and not getattr(mr, "use_dcp", False)
                and not getattr(mr, "is_mm_prefix_lm", False)
                and not getattr(mr, "sparse_kv_offload_enabled", False)
                and not getattr(mr, "use_compress", False)
                and not getattr(mr.cache_config, "kv_sharing_fast_prefill", False)
                and getattr(mr, "device_metadata_executor", None) is None
            ):
                orig_build_am = getattr(mr, "_v14_orig_build_am", mr._build_attention_metadata)
                mr._v14_orig_build_am = orig_build_am
                false_pref_cpu = torch.zeros((max(64, max_B * 4),), dtype=torch.bool, device="cpu")
                use_async_sd = bool(getattr(mr, "use_async_spec_decode", False))

                def _fast_build_attention_metadata(
                    num_tokens: int,
                    num_reqs: int,
                    max_query_len: int,
                    num_tokens_padded=None,
                    num_reqs_padded=None,
                    ubatch_slices=None,
                    logits_indices=None,
                    use_spec_decode: bool = False,
                    for_cudagraph_capture: bool = False,
                    num_scheduled_tokens=None,
                    num_scheduled_tokens_np=None,
                    dcp_dummy_metadata=None,
                    cascade_attn_prefix_lens=None,
                    skip_gdn_state_update: bool = False,
                    cudagraph_runtime_mode=None,
                    batch_descriptor=None,
                    offload_dummy: bool = False,
                ):
                    if (
                        use_spec_decode
                        and not for_cudagraph_capture
                        and ubatch_slices is None
                        and not skip_gdn_state_update
                        and cascade_attn_prefix_lens is None
                        and dcp_dummy_metadata is None
                        and not offload_dummy
                        and ext._pypto_verify_done >= ext._pypto_verify_steps
                        and 1 <= num_reqs <= max_B
                        and num_tokens == num_reqs * Q
                    ):
                        n_comp = mr.input_batch.num_computed_tokens_cpu_tensor[:num_reqs]
                        n_prom = mr.input_batch.num_prompt_tokens_cpu_tensor[:num_reqs]
                        if bool((n_comp >= n_prom).all().item()):
                            draft_cpu = mr.num_decode_draft_tokens.cpu[:num_reqs]
                            if bool((draft_cpu == (Q - 1)).all().item()):
                                qsl_cpu = mr.gdn_query_start_loc.cpu[: num_reqs + 1]
                                if (
                                    int(qsl_cpu[num_reqs].item()) == num_tokens
                                    and bool(((qsl_cpu[1:] - qsl_cpu[:-1]) == Q).all().item())
                                ):
                                    opt_sl_np = mr.optimistic_seq_lens_cpu.numpy()[:num_reqs]
                                    max_sl = int(opt_sl_np.max())
                                    min_sl = int(opt_sl_np.min())
                                    if (
                                        min_sl >= Q
                                        and max_sl <= ext._pypto_max_seq
                                        and ((not is_align_mode) or max_sl <= align_max_seq_supported)
                                    ):
                                        nt_pad = num_tokens_padded or num_tokens
                                        nr_pad = num_reqs_padded or num_reqs
                                        bt0_obj = mr.input_batch.block_table[0]
                                        slot0 = bt0_obj.slot_mapping.gpu[:nt_pad]
                                        blk0 = bt0_obj.get_device_tensor()[:nr_pad]
                                        if num_tokens < nt_pad:
                                            slot0[num_tokens:nt_pad].fill_(-1)
                                        if num_reqs < nr_pad:
                                            blk0[num_reqs:nr_pad].fill_(0)

                                        cm0 = AscendCommonAttentionMetadata(
                                            query_start_loc=mr.query_start_loc.gpu[: nr_pad + 1],
                                            query_start_loc_cpu=mr.query_start_loc.cpu[: nr_pad + 1],
                                            seq_lens=mr.seq_lens[:nr_pad],
                                            _seq_lens_cpu=mr.optimistic_seq_lens_cpu[:nr_pad],
                                            seq_lens_cpu_upper_bound=mr.optimistic_seq_lens_cpu[:nr_pad],
                                            seq_lens_cpu=None if use_async_sd else mr.optimistic_seq_lens_cpu[:nr_pad],
                                            num_computed_tokens_cpu=None if use_async_sd else mr.input_batch.num_computed_tokens_cpu_tensor[:nr_pad],
                                            num_reqs=nr_pad,
                                            num_actual_tokens=num_tokens,
                                            max_query_len=max_query_len,
                                            max_seq_len=max_sl,
                                            block_table_tensor=blk0,
                                            slot_mapping=slot0,
                                            causal=True,
                                            is_prefilling=false_pref_cpu[:nr_pad],
                                            num_input_tokens=nt_pad,
                                            actual_seq_lengths_q=mr.actual_seq_lengths_q,
                                            positions=mr.positions,
                                            positions_cpu=None,
                                            attn_state=mr.attn_state,
                                            decode_token_per_req=mr.decode_token_per_req,
                                            context_parallel_metadata=mr.long_seq_metadata,
                                            req_ids_tensor=None,
                                            token_to_req=None,
                                            req_topk_buffer_slots=None,
                                            req_topk_buffer_active=None,
                                            offload_dummy=False,
                                            copy_sfa_restore_tails=mr._copy_sfa_need_eager_tail_restore,
                                            mm_req_doc_ranges=None,
                                        )
                                        fa_meta = fa_builder0.build(common_prefix_len=0, common_attn_metadata=cm0)
                                        spec_cm = (
                                            cm0.unpadded(num_tokens, num_reqs)
                                            if (num_reqs != nr_pad or num_tokens != nt_pad)
                                            else cm0
                                        )
                                        attn_meta = dict.fromkeys(fa_lns0, fa_meta)
                                        na_sl = mr.num_accepted_tokens.gpu[:num_reqs]
                                        for kv_gid, gdn_lns in gdn_kv_meta_specs:
                                            st_idx = mr.input_batch.block_table[kv_gid].get_device_tensor()[:num_reqs, :Q]
                                            md = GDNAttentionMetadata(
                                                num_prefills=0,
                                                num_prefill_tokens=0,
                                                num_decodes=0,
                                                num_decode_tokens=0,
                                                num_spec_decodes=num_reqs,
                                                num_spec_decode_tokens=num_tokens,
                                                num_actual_tokens=num_tokens,
                                                spec_state_indices_tensor=st_idx,
                                                num_accepted_tokens=na_sl,
                                            )
                                            md.spec_decode_metadata = GDNSpecDecodeMetadata(
                                                spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
                                                    query_start_loc=None,
                                                    cache_indices=st_idx,
                                                    num_accepted_tokens=na_sl,
                                                ),
                                                actual_seq_lengths=None,
                                            )
                                            md._v14_fast = True
                                            md._v14_align_raw_bt = is_align_mode
                                            for ln in gdn_lns:
                                                attn_meta[ln] = md
                                        ext._pypto_fast_gdn_meta_hits += 1
                                        return attn_meta, spec_cm

                    return orig_build_am(
                        num_tokens=num_tokens,
                        num_reqs=num_reqs,
                        max_query_len=max_query_len,
                        num_tokens_padded=num_tokens_padded,
                        num_reqs_padded=num_reqs_padded,
                        ubatch_slices=ubatch_slices,
                        logits_indices=logits_indices,
                        use_spec_decode=use_spec_decode,
                        for_cudagraph_capture=for_cudagraph_capture,
                        num_scheduled_tokens=num_scheduled_tokens,
                        num_scheduled_tokens_np=num_scheduled_tokens_np,
                        dcp_dummy_metadata=dcp_dummy_metadata,
                        cascade_attn_prefix_lens=cascade_attn_prefix_lens,
                        skip_gdn_state_update=skip_gdn_state_update,
                        cudagraph_runtime_mode=cudagraph_runtime_mode,
                        batch_descriptor=batch_descriptor,
                        offload_dummy=offload_dummy,
                    )

                mr._build_attention_metadata = _fast_build_attention_metadata
                fast_build_am_hooked = True
                fast_gdn_builders_hooked = len(gdn_kv_meta_specs)

        if not hasattr(self, "_pypto_orig_backbone"):
            self._pypto_orig_backbone = backbone
        orig_fwd = self._pypto_orig_backbone

        def _pick_bucket(B_act: int):
            for b in ext._pypto_batch_sizes:
                if b >= B_act:
                    return b
            return None

        has_aux = len(aux_layers) > 0

        def _plan_mixed_chunks(T_act: int):
            """Plan uniform-bucket micro-chunks to guarantee identical SHMEM (Set A / Set B)
            buffer offsets across all chunks & layers (eliminates cross-bucket bB_small vs bA_large overlap!)."""
            avail_Ts = ext._pypto_avail_bucket_Ts
            max_cap = avail_Ts[-1]
            if T_act <= max_cap:
                cap = max_cap
                for tc in avail_Ts:
                    if tc >= T_act:
                        cap = tc
                        break
                return [(0, T_act, cap, ext._pypto_bundles[cap // Q])]
            chunks = []
            off = 0
            bun_max = ext._pypto_bundles[max_cap // Q]
            while off < T_act:
                n = min(max_cap, T_act - off)
                chunks.append((off, off + n, max_cap, bun_max))
                off += n
            return chunks

        def _run_mixed_pypto(mod, input_ids, positions, inputs_embeds, am, m_fa, T_act: int):
            """Execute any prefill+decode mixed / non-spec decode / short prefill batch through
            V14 PyPTO SHMEM Mega-Kernels (micro-chunked over existing static buckets, ZERO extra HBM!)
            plus native mixed GDN & FA cores."""
            chunks = _plan_mixed_chunks(T_act)
            pos_raw = positions[0, :T_act] if positions.ndim == 2 else positions.reshape(-1)[:T_act]
            pos_1d = pos_raw if pos_raw.dtype == torch.int64 else pos_raw.long()
            if inputs_embeds is not None:
                hc_full = inputs_embeds[:T_act].contiguous()
            else:
                hc_full = mod.embed_input_ids(input_ids[:T_act]).contiguous()

            kmode = chunks[0][3]["kernel_mode"]
            use_mtp_2k_mixed = bool(kmode == "2k" and chunks[0][3]["use_mega_mtp"])
            cos_full = torch.index_select(ext._pypto_cos_tbl, 0, pos_1d).view(T_act, 1, 32).contiguous()
            sin_full = torch.index_select(ext._pypto_sin_tbl, 0, pos_1d).view(T_act, 1, 32).contiguous()
            cos2d_full = cos_full.view(T_act, 32)
            sin2d_full = sin_full.view(T_act, 32)

            # Layer 0 entry (native FRACTAL_NZ, supports arbitrary T_act)
            G0_l = ext._pypto_gdn_layers[0]
            x0_n, _ = torch_npu.npu_rms_norm(hc_full, G0_l["in_nw_bf16"], 1e-6)
            x0_i8, x0_sc = torch_npu.npu_dynamic_quant(x0_n)
            qzc_full = torch_npu.npu_quant_matmul(
                x0_i8, G0_l["w_qkvz"], G0_l["w_qkvz_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
            ).contiguous()
            ba0 = torch_npu.npu_quant_matmul(
                x0_i8, G0_l["w_ba_raw"], G0_l["w_ba_raw_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
            )
            a0 = ba0[:, n_v_gdn_tp:].float() + G0_l["dt_bias_12"]
            g_full = torch.zeros((T_act, ab_vec_stride), dtype=torch.float32, device=dev)
            b_full = torch.zeros((T_act, ab_vec_stride), dtype=torch.bfloat16, device=dev)
            g_full[:, :n_v_gdn_tp].copy_(-G0_l["exp_a_log_12"] * torch.nn.functional.softplus(a0))
            b_full[:, :n_v_gdn_tp].copy_(torch.sigmoid(ba0[:, :n_v_gdn_tp].float()).to(torch.bfloat16))
            g12_full = torch.empty((T_act, n_v_gdn_tp), dtype=torch.float32, device=dev) if (kmode == "1k" or use_mtp_2k_mixed) else None
            b12_full = torch.empty((T_act, n_v_gdn_tp), dtype=torch.bfloat16, device=dev) if (kmode == "1k" or use_mtp_2k_mixed) else None
            qkv_m_full = torch.empty((T_act, cw), dtype=torch.bfloat16, device=dev) if use_mtp_2k_mixed else None
            z_m_full = torch.empty((T_act, vw), dtype=torch.bfloat16, device=dev) if use_mtp_2k_mixed else None
            ab_pad_m_full = torch.empty((T_act, ab_pad), dtype=torch.bfloat16, device=dev) if use_mtp_2k_mixed else None

            hn_full = torch.empty((T_act, 5120), dtype=torch.bfloat16, device=dev)
            qzn_full = torch.empty((T_act, qkvz_w), dtype=torch.bfloat16, device=dev)
            q_fa_full = torch.empty((T_act, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            k_fa_full = torch.empty((T_act, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            v_fa_full = torch.empty((T_act, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            gate_fa_full = torch.empty((T_act, q_w_fa), dtype=torch.bfloat16, device=dev)
            fag_full = torch.empty((T_act, q_w_fa), dtype=torch.bfloat16, device=dev) if kmode != "3k" else None
            x_i8_full = torch.empty((T_act, 5120), dtype=torch.int8, device=dev) if kmode in ("2k", "1k") else None
            x_sc_full = torch.empty((T_act, 1), dtype=torch.float32, device=dev) if kmode in ("2k", "1k") else None

            aq_fa = getattr(m_fa, "actual_seq_lengths_q", None)
            T_fa = max(T_act, int(aq_fa[-1])) if (aq_fa is not None and len(aq_fa) > 0) else T_act
            if T_fa > T_act:
                q_fa_pad = torch.zeros((T_fa, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                k_fa_pad = torch.zeros((T_fa, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                v_fa_pad = torch.zeros((T_fa, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                o_fa_pad = torch.empty((T_fa, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                o_fa_full = None
            else:
                q_fa_pad = k_fa_pad = v_fa_pad = o_fa_pad = None
                o_fa_full = torch.empty((T_act, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)

            aux_outs = [None] * len(aux_layers) if has_aux else None
            if has_aux and need_aux0:
                aux_outs[aux0_slot] = hc_full.clone()

            def _exec_rmsq_core(L_cur, L_nxt, kern_idx=0):
                for s, e, cap, cbun in chunks:
                    k_core = cbun["kernels"][kern_idx]
                    n = e - s
                    if n == cap:
                        k_core(
                            hc_full[s:e], fag_full[s:e],
                            L_cur["w_o"], L_cur["w_o_sc"],
                            L_cur["post_nw"], L_cur["w_gu"], L_cur["w_gu_sc"], L_cur["w_dn"], L_cur["w_dn_sc"],
                            L_nxt["in_nw"],
                            hn_full[s:e], x_i8_full[s:e], x_sc_full[s:e],
                        )
                    else:
                        hb, fagb = cbun["h0_buf"], cbun["fa_gated_buf"]
                        hnb, xi8b, xscb = cbun["h1_buf"], cbun["x_i8_buf"], cbun["x_sc_buf"]
                        hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                        fagb[:n].copy_(fag_full[s:e]); fagb[n:].zero_()
                        k_core(
                            hb, fagb,
                            L_cur["w_o"], L_cur["w_o_sc"],
                            L_cur["post_nw"], L_cur["w_gu"], L_cur["w_gu_sc"], L_cur["w_dn"], L_cur["w_dn_sc"],
                            L_nxt["in_nw"],
                            hnb, xi8b, xscb,
                        )
                        hn_full[s:e].copy_(hnb[:n])
                        x_i8_full[s:e].copy_(xi8b[:n])
                        x_sc_full[s:e].copy_(xscb[:n])

            def _mixed_native_gdn_inproj(Gn, dst_qkvz):
                sc1 = x_sc_full.view(T_act)
                dst_qkvz.copy_(torch_npu.npu_quant_matmul(
                    x_i8_full, Gn["w_qkvz"], Gn["w_qkvz_sc_1d"], pertoken_scale=sc1, output_dtype=torch.bfloat16
                ))
                ba = torch_npu.npu_quant_matmul(
                    x_i8_full, Gn["w_ba_raw"], Gn["w_ba_raw_sc_1d"], pertoken_scale=sc1, output_dtype=torch.bfloat16
                )
                gdn_gating_ba_triton(Gn["a_log_raw"], ba, Gn["dt_bias_raw"], g12_full, b12_full)
                g_full[:, :n_v_gdn_tp].copy_(g12_full)
                b_full[:, :n_v_gdn_tp].copy_(b12_full)

            def _mixed_native_fa_inproj(F):
                sc1 = x_sc_full.view(T_act)
                qkv = torch_npu.npu_quant_matmul(
                    x_i8_full, F["w_qkv_raw"], F["w_qkv_raw_sc_1d"], pertoken_scale=sc1, output_dtype=torch.bfloat16
                )
                fa_qkv_norm_rope_out_triton(
                    qkv, F["q_nw_1d"], F["k_nw_1d"], cos2d_full, sin2d_full,
                    q_fa_full, k_fa_full, v_fa_full, gate_fa_full,
                )

            def _exec_g2g(G, Gn, y_2d):
                if kmode == "3k":
                    for s, e, cap, cbun in chunks:
                        k_g2g = cbun["kernels"][0]
                        n = e - s
                        if n == cap:
                            k_g2g(
                                hc_full[s:e], y_2d[s:e], qzc_full[s:e],
                                G["norm_w_12"], G["w_o"], G["w_o_sc"],
                                G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hn_full[s:e], qzn_full[s:e], g_full[s:e], b_full[s:e],
                            )
                        else:
                            hb, yb, qzb = cbun["h0_buf"], cbun["y_dummy"], cbun["qkvz0_buf"]
                            hnb, qznb, gb, bb = cbun["h1_buf"], cbun["qkvz1_buf"], cbun["g_pad_buf"], cbun["b_pad_buf"]
                            hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                            yb[:n].copy_(y_2d[s:e]); yb[n:].zero_()
                            qzb[:n].copy_(qzc_full[s:e]); qzb[n:].zero_()
                            k_g2g(
                                hb, yb, qzb,
                                G["norm_w_12"], G["w_o"], G["w_o_sc"],
                                G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hnb, qznb, gb, bb,
                            )
                            hn_full[s:e].copy_(hnb[:n])
                            qzn_full[s:e].copy_(qznb[:n])
                            g_full[s:e].copy_(gb[:n])
                            b_full[s:e].copy_(bb[:n])
                elif kmode == "2k":
                    gdn_norm_gate_triton(y_2d, qzc_full, G["norm_w_1d"], fag_full)
                    for s, e, cap, cbun in chunks:
                        k_g2g = cbun["kernels"][0]
                        n = e - s
                        if cbun["use_mega_mtp"]:
                            if n == cap:
                                k_g2g(
                                    hc_full[s:e], fag_full[s:e],
                                    G["w_o"], G["w_o_sc"],
                                    G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                    Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                    hn_full[s:e], qkv_m_full[s:e], z_m_full[s:e], ab_pad_m_full[s:e],
                                )
                            else:
                                hb, fagb = cbun["h0_buf"], cbun["fa_gated_buf"]
                                hnb, qkvb, zb, abpb = cbun["h1_buf"], cbun["qkv_buf"], cbun["z_buf"], cbun["ab_pad_buf"]
                                hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                                fagb[:n].copy_(fag_full[s:e]); fagb[n:].zero_()
                                k_g2g(
                                    hb, fagb,
                                    G["w_o"], G["w_o_sc"],
                                    G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                    Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                    hnb, qkvb, zb, abpb,
                                )
                                hn_full[s:e].copy_(hnb[:n])
                                qkv_m_full[s:e].copy_(qkvb[:n])
                                z_m_full[s:e].copy_(zb[:n])
                                ab_pad_m_full[s:e].copy_(abpb[:n])
                        elif n == cap:
                            k_g2g(
                                hc_full[s:e], fag_full[s:e],
                                G["w_o"], G["w_o_sc"],
                                G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hn_full[s:e], qzn_full[s:e], g_full[s:e], b_full[s:e],
                            )
                        else:
                            hb, fagb = cbun["h0_buf"], cbun["fa_gated_buf"]
                            hnb, qznb, gb, bb = cbun["h1_buf"], cbun["qkvz1_buf"], cbun["g_pad_buf"], cbun["b_pad_buf"]
                            hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                            fagb[:n].copy_(fag_full[s:e]); fagb[n:].zero_()
                            k_g2g(
                                hb, fagb,
                                G["w_o"], G["w_o_sc"],
                                G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hnb, qznb, gb, bb,
                            )
                            hn_full[s:e].copy_(hnb[:n])
                            qzn_full[s:e].copy_(qznb[:n])
                            g_full[s:e].copy_(gb[:n])
                            b_full[s:e].copy_(bb[:n])
                    if use_mtp_2k_mixed:
                        qzn_full[:, :cw].copy_(qkv_m_full)
                        qzn_full[:, cw:].copy_(z_m_full)
                        gdn_gating_ab_pad32_triton(Gn["a_log_raw"], ab_pad_m_full, Gn["dt_bias_raw"], g12_full, b12_full)
                        g_full[:, :n_v_gdn_tp].copy_(g12_full)
                        b_full[:, :n_v_gdn_tp].copy_(b12_full)
                else:
                    gdn_norm_gate_triton(y_2d, qzc_full, G["norm_w_1d"], fag_full)
                    _exec_rmsq_core(G, Gn, 0)
                    _mixed_native_gdn_inproj(Gn, qzn_full)

            def _exec_g2f(G, F, y_2d):
                if kmode == "3k":
                    for s, e, cap, cbun in chunks:
                        k_g2f = cbun["kernels"][1]
                        n = e - s
                        if n == cap:
                            k_g2f(
                                hc_full[s:e], y_2d[s:e], qzc_full[s:e],
                                G["norm_w_12"], G["w_o"], G["w_o_sc"],
                                G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                F["in_nw"], F["w_kqvg"], F["w_kqvg_sc"], F["qk_nw"],
                                cos_full[s:e], sin_full[s:e],
                                hn_full[s:e], q_fa_full[s:e], k_fa_full[s:e], v_fa_full[s:e], gate_fa_full[s:e],
                            )
                        else:
                            hb, yb, qzb = cbun["h0_buf"], cbun["y_dummy"], cbun["qkvz0_buf"]
                            csb, snb = cbun["cos_buf"], cbun["sin_buf"]
                            hnb, qfb, kfb, vfb, gfb = cbun["h1_buf"], cbun["q_fa_buf"], cbun["k_fa_buf"], cbun["v_fa_buf"], cbun["gate_fa_buf"]
                            hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                            yb[:n].copy_(y_2d[s:e]); yb[n:].zero_()
                            qzb[:n].copy_(qzc_full[s:e]); qzb[n:].zero_()
                            csb[:n].copy_(cos_full[s:e]); csb[n:].fill_(1.0)
                            snb[:n].copy_(sin_full[s:e]); snb[n:].zero_()
                            k_g2f(
                                hb, yb, qzb,
                                G["norm_w_12"], G["w_o"], G["w_o_sc"],
                                G["post_nw"], G["w_gu"], G["w_gu_sc"], G["w_dn"], G["w_dn_sc"],
                                F["in_nw"], F["w_kqvg"], F["w_kqvg_sc"], F["qk_nw"],
                                csb, snb,
                                hnb, qfb, kfb, vfb, gfb,
                            )
                            hn_full[s:e].copy_(hnb[:n])
                            q_fa_full[s:e].copy_(qfb[:n])
                            k_fa_full[s:e].copy_(kfb[:n])
                            v_fa_full[s:e].copy_(vfb[:n])
                            gate_fa_full[s:e].copy_(gfb[:n])
                else:
                    gdn_norm_gate_triton(y_2d, qzc_full, G["norm_w_1d"], fag_full)
                    _exec_rmsq_core(G, F, 1 if kmode == "2k" else 0)
                    _mixed_native_fa_inproj(F)

            def _exec_f2g(F, Gn, o_fa_2d):
                if kmode == "3k":
                    for s, e, cap, cbun in chunks:
                        k_f2g = cbun["kernels"][2]
                        n = e - s
                        if n == cap:
                            k_f2g(
                                hc_full[s:e], o_fa_2d[s:e], gate_fa_full[s:e],
                                F["w_o"], F["w_o_sc"],
                                F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hn_full[s:e], qzc_full[s:e], g_full[s:e], b_full[s:e],
                            )
                        else:
                            hb, ofb, gfb = cbun["h0_buf"], cbun["o_fa_buf"].view(cap, q_w_fa), cbun["gate_fa_buf"]
                            hnb, qznb, gb, bb = cbun["h1_buf"], cbun["qkvz0_buf"], cbun["g_pad_buf"], cbun["b_pad_buf"]
                            hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                            ofb[:n].copy_(o_fa_2d[s:e]); ofb[n:].zero_()
                            gfb[:n].copy_(gate_fa_full[s:e]); gfb[n:].zero_()
                            k_f2g(
                                hb, ofb, gfb,
                                F["w_o"], F["w_o_sc"],
                                F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hnb, qznb, gb, bb,
                            )
                            hn_full[s:e].copy_(hnb[:n])
                            qzc_full[s:e].copy_(qznb[:n])
                            g_full[s:e].copy_(gb[:n])
                            b_full[s:e].copy_(bb[:n])
                elif kmode == "2k":
                    torch.mul(o_fa_2d, gate_fa_full, out=fag_full)
                    for s, e, cap, cbun in chunks:
                        k_g2g = cbun["kernels"][0]
                        n = e - s
                        if cbun["use_mega_mtp"]:
                            if n == cap:
                                k_g2g(
                                    hc_full[s:e], fag_full[s:e],
                                    F["w_o"], F["w_o_sc"],
                                    F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                    Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                    hn_full[s:e], qkv_m_full[s:e], z_m_full[s:e], ab_pad_m_full[s:e],
                                )
                            else:
                                hb, fagb = cbun["h0_buf"], cbun["fa_gated_buf"]
                                hnb, qkvb, zb, abpb = cbun["h1_buf"], cbun["qkv_buf"], cbun["z_buf"], cbun["ab_pad_buf"]
                                hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                                fagb[:n].copy_(fag_full[s:e]); fagb[n:].zero_()
                                k_g2g(
                                    hb, fagb,
                                    F["w_o"], F["w_o_sc"],
                                    F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                    Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                    hnb, qkvb, zb, abpb,
                                )
                                hn_full[s:e].copy_(hnb[:n])
                                qkv_m_full[s:e].copy_(qkvb[:n])
                                z_m_full[s:e].copy_(zb[:n])
                                ab_pad_m_full[s:e].copy_(abpb[:n])
                        elif n == cap:
                            k_g2g(
                                hc_full[s:e], fag_full[s:e],
                                F["w_o"], F["w_o_sc"],
                                F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hn_full[s:e], qzc_full[s:e], g_full[s:e], b_full[s:e],
                            )
                        else:
                            hb, fagb = cbun["h0_buf"], cbun["fa_gated_buf"]
                            hnb, qznb, gb, bb = cbun["h1_buf"], cbun["qkvz0_buf"], cbun["g_pad_buf"], cbun["b_pad_buf"]
                            hb[:n].copy_(hc_full[s:e]); hb[n:].zero_()
                            fagb[:n].copy_(fag_full[s:e]); fagb[n:].zero_()
                            k_g2g(
                                hb, fagb,
                                F["w_o"], F["w_o_sc"],
                                F["post_nw"], F["w_gu"], F["w_gu_sc"], F["w_dn"], F["w_dn_sc"],
                                Gn["in_nw"], Gn["w_qkvz"], Gn["w_qkvz_sc"], Gn["w_ab"], Gn["w_ab_sc"],
                                Gn["a_log"], Gn["dt_bias"],
                                hnb, qznb, gb, bb,
                            )
                            hn_full[s:e].copy_(hnb[:n])
                            qzc_full[s:e].copy_(qznb[:n])
                            g_full[s:e].copy_(gb[:n])
                            b_full[s:e].copy_(bb[:n])
                    if use_mtp_2k_mixed:
                        qzc_full[:, :cw].copy_(qkv_m_full)
                        qzc_full[:, cw:].copy_(z_m_full)
                        gdn_gating_ab_pad32_triton(Gn["a_log_raw"], ab_pad_m_full, Gn["dt_bias_raw"], g12_full, b12_full)
                        g_full[:, :n_v_gdn_tp].copy_(g12_full)
                        b_full[:, :n_v_gdn_tp].copy_(b12_full)
                else:
                    torch.mul(o_fa_2d, gate_fa_full, out=fag_full)
                    _exec_rmsq_core(F, Gn, 0)
                    _mixed_native_gdn_inproj(Gn, qzc_full)

            for bi in range(16):
                for sub in range(3):
                    gi = bi * 3 + sub
                    li_cur = bi * 4 + sub
                    G = ext._pypto_gdn_layers[gi]
                    la = ext._pypto_gdn_modules[gi]
                    m_gdn = am[ext._pypto_gdn_names[gi]]
                    y_gdn = _run_gdn_core_mixed(
                        la, ext._pypto_gdn_kv_caches[gi], G["conv_w"], G["conv_bias"],
                        m_gdn,
                        qzc_full[:, :cw].contiguous(),
                        g_full[:, :n_v_gdn_tp].contiguous(),
                        b_full[:, :n_v_gdn_tp].contiguous(),
                        n_k_gdn_tp, n_v_gdn_tp, d_gdn, Q,
                    )
                    y_2d = y_gdn.view(T_act, vw)
                    if sub < 2:
                        _exec_g2g(G, ext._pypto_gdn_layers[gi + 1], y_2d)
                        qzc_full, qzn_full = qzn_full, qzc_full
                    else:
                        _exec_g2f(G, ext._pypto_fa_layers[bi], y_2d)
                    if has_aux:
                        slot_a = aux_after_layer.get(li_cur)
                        if slot_a is not None:
                            aux_outs[slot_a] = hn_full.clone()
                    hc_full, hn_full = hn_full, hc_full

                # FA layer bi (native impl.forward handles PrefillNoCache / PrefillCacheHit / ChunkedPrefill / DecodeOnly!)
                sa = ext._pypto_fa_modules[bi]
                m_fa_i = am[ext._pypto_fa_names[bi]]
                if T_fa == T_act:
                    sa.attn.impl.forward(
                        sa.attn, q_fa_full, k_fa_full, v_fa_full,
                        ext._pypto_fa_kv_caches[bi], m_fa_i, output=o_fa_full,
                    )
                    o_fa_2d = o_fa_full.view(T_act, q_w_fa)
                else:
                    q_fa_pad[:T_act].copy_(q_fa_full)
                    k_fa_pad[:T_act].copy_(k_fa_full)
                    v_fa_pad[:T_act].copy_(v_fa_full)
                    sa.attn.impl.forward(
                        sa.attn, q_fa_pad, k_fa_pad, v_fa_pad,
                        ext._pypto_fa_kv_caches[bi], m_fa_i, output=o_fa_pad,
                    )
                    o_fa_2d = o_fa_pad[:T_act].contiguous().view(T_act, q_w_fa)

                F = ext._pypto_fa_layers[bi]
                li_fa = bi * 4 + 3
                if bi < 15:
                    _exec_f2g(F, ext._pypto_gdn_layers[(bi + 1) * 3], o_fa_2d)
                    if has_aux:
                        slot_a = aux_after_layer.get(li_fa)
                        if slot_a is not None:
                            aux_outs[slot_a] = hn_full.clone()
                    hc_full, hn_full = hn_full, hc_full
                else:
                    # Layer 63 final (native FRACTAL_NZ + 2x HCCL barrier -> clean SHMEM wrap!)
                    fag = torch.mul(o_fa_2d, gate_fa_full)
                    fa_i8, fa_sc = torch_npu.npu_dynamic_quant(fag)
                    ar1 = torch_npu.npu_quant_matmul(
                        fa_i8, F["w_o"], F["w_o_sc_1d"], pertoken_scale=fa_sc, output_dtype=torch.bfloat16
                    )
                    dist.all_reduce(ar1, group=tp_dev_grp)
                    hmid = hc_full + ar1
                    xm_n, _ = torch_npu.npu_rms_norm(hmid, F["post_nw_bf16"], 1e-6)
                    xm_i8, xm_sc = torch_npu.npu_dynamic_quant(xm_n)
                    gu_bf = torch_npu.npu_quant_matmul(
                        xm_i8, F["w_gu"], F["w_gu_sc_1d"], pertoken_scale=xm_sc, output_dtype=torch.bfloat16
                    )
                    swi_bf = torch_npu.npu_swiglu(gu_bf, dim=-1)
                    swi_i8, swi_sc = torch_npu.npu_dynamic_quant(swi_bf)
                    ar2 = torch_npu.npu_quant_matmul(
                        swi_i8, F["w_dn"], F["w_dn_sc_1d"], pertoken_scale=swi_sc, output_dtype=torch.bfloat16
                    )
                    dist.all_reduce(ar2, group=tp_dev_grp)
                    hfin = hmid + ar2
                    out_act, _ = torch_npu.npu_rms_norm(hfin, ext._pypto_final_nw, 1e-6)

            return out_act, aux_outs

        def _run_prefill_sp_fast(mod, input_ids, positions, inputs_embeds, am, m_fa, T_act: int):
            """Bit-Exact Adaptive 3-Tier Sequence-Parallel Prefill for Qwen3.8-27B-W8A8 TP=4 (`md = 0.0000`):
              - T_act >= 5632 (2s4):        2-Stream SP Micro-Batch Overlap (K=4, align=128) -> -37%~40% TTFT
              - 2560 <= T_act < 5632 (2s2): 2-Stream SP Micro-Batch Overlap (K=2, align=64)  -> -30%+ TTFT
              - 512 <= T_act < 2560 (1s):   1-Stream Bit-Exact SP (align=16)                 -> -18%~20% TTFT
              All 3 tiers guarantee Cube M >= 512 and use exact `npu_quant_matmul + dist.reduce_scatter_tensor +
              npu_add_rms_norm + npu_dynamic_quant + dist.all_gather_into_tensor(INT8+scale)` -> 100% bit-exact
              with native vLLM-Ascend (`cos=1.000000`, `max_diff=0.0000`, `conv_cos=1.0`, `ssm_cos=1.0`).
              Combined with Direct-BNSD `fla_gdn_prefill` (zero-transpose) and split `qkv_buf`/`z_buf`.
            """
            mode_cfg = ext._pypto_prefill_sp_mode
            if mode_cfg == "2s4" or (mode_cfg == "auto" and T_act >= ext._pypto_prefill_sp_2s4_min_T):
                tier = "2s4"
                use_2s = True
                K = 4
                align = 128  # K * 32 -> ZERO padding for 8064 & 8192; tk_s always multiple of 8!
                ext._pypto_fast_prefill_2s4_hits += 1
            elif mode_cfg == "2s2" or (mode_cfg == "auto" and T_act >= ext._pypto_prefill_sp_2s2_min_T):
                tier = "2s2"
                use_2s = True
                K = 2
                align = 64
                ext._pypto_fast_prefill_2s2_hits += 1
            else:
                tier = "1s"
                use_2s = False
                K = 1
                align = 16
                ext._pypto_fast_prefill_1s_hits += 1
            ext._pypto_fast_prefill_hits += 1

            T_pad = ((T_act + align - 1) // align) * align
            T_s = T_pad // world_size
            tk = T_pad // K
            tk_s = tk // world_size
            H = 5120

            pos_raw = positions[0, :T_act] if positions.ndim == 2 else positions.reshape(-1)[:T_act]
            pos_1d = pos_raw if pos_raw.dtype == torch.int64 else pos_raw.long()
            if inputs_embeds is not None:
                hc0_act = inputs_embeds[:T_act].contiguous()
            else:
                hc0_act = mod.embed_input_ids(input_ids[:T_act]).contiguous()

            if T_pad > T_act:
                hc0_pad = torch.zeros((T_pad, H), dtype=torch.bfloat16, device=dev)
                hc0_pad[:T_act].copy_(hc0_act)
            else:
                hc0_pad = hc0_act

            cos2d_full = torch.index_select(ext._pypto_cos_tbl, 0, pos_1d).contiguous()
            sin2d_full = torch.index_select(ext._pypto_sin_tbl, 0, pos_1d).contiguous()

            # Shared attention scratch buffers (split qkv_buf + z_buf avoids 48x [T, 2560] contiguous copies!)
            g12_buf = torch.empty((T_act, n_v_gdn_tp), dtype=torch.float32, device=dev)
            b12_buf = torch.empty((T_act, n_v_gdn_tp), dtype=torch.bfloat16, device=dev)
            y_pad_buf = torch.zeros((T_pad, vw), dtype=torch.bfloat16, device=dev)
            y_act_view = y_pad_buf[:T_act]
            qkv_gdn_buf = torch.empty((T_pad, cw), dtype=torch.bfloat16, device=dev)
            z_gdn_buf = torch.empty((T_pad, vw), dtype=torch.bfloat16, device=dev)
            ba_cur = torch.empty((T_pad, 2 * n_v_gdn_tp), dtype=torch.bfloat16, device=dev)
            qkv_fa_cur = torch.empty((T_pad, kqvg_w_fa), dtype=torch.bfloat16, device=dev)

            aq_fa = getattr(m_fa, "actual_seq_lengths_q", None)
            T_fa = max(T_act, int(aq_fa[-1])) if (aq_fa is not None and len(aq_fa) > 0) else T_act
            q_fa_full = torch.empty((T_act, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            k_fa_full = torch.empty((T_act, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            v_fa_full = torch.empty((T_act, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
            gate_fa_full = torch.empty((T_act, q_w_fa), dtype=torch.bfloat16, device=dev)
            if T_fa > T_act:
                q_fa_pad = torch.zeros((T_fa, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                k_fa_pad = torch.zeros((T_fa, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                v_fa_pad = torch.zeros((T_fa, n_kv_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                o_fa_pad = torch.empty((T_fa, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)
                o_fa_full = None
            else:
                q_fa_pad = k_fa_pad = v_fa_pad = o_fa_pad = None
                o_fa_full = torch.empty((T_act, n_q_fa_tp, d_fa), dtype=torch.bfloat16, device=dev)

            # Layer 0 entry (hc0_act is already replicated across all 4 ranks -> 0 comm!)
            G0 = ext._pypto_gdn_layers[0]
            x0_n, _ = torch_npu.npu_rms_norm(hc0_act, G0["in_nw_bf16"], 1e-6)
            x0_i8, x0_sc = torch_npu.npu_dynamic_quant(x0_n)
            qkvz0 = torch_npu.npu_quant_matmul(
                x0_i8, G0["w_qkvz"], G0["w_qkvz_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
            )
            qkv_gdn_buf[:T_act].copy_(qkvz0[:, :cw])
            z_gdn_buf[:T_act].copy_(qkvz0[:, cw:])
            ba_cur[:T_act].copy_(torch_npu.npu_quant_matmul(
                x0_i8, G0["w_ba_raw"], G0["w_ba_raw_sc_1d"], pertoken_scale=x0_sc, output_dtype=torch.bfloat16
            ))
            gdn_gating_ba_triton(G0["a_log_raw"], ba_cur[:T_act], G0["dt_bias_raw"], g12_buf, b12_buf)
            del x0_n, x0_i8, x0_sc, qkvz0

            # Sequence-sharded residual & aux state buffers
            aux_s_store = [None] * len(aux_layers) if has_aux else None
            if use_2s:
                comp_stream = torch.npu.current_stream()
                comm_stream = ext._pypto_prefill_comm_stream
                r_s_list = [
                    hc0_pad[k * tk + rank * tk_s : k * tk + (rank + 1) * tk_s].contiguous()
                    for k in range(K)
                ]
                if has_aux and need_aux0:
                    aux_s_store[aux0_slot] = [x.clone() for x in r_s_list]
                o_s_bufs = [torch.empty((tk_s, H), dtype=torch.bfloat16, device=dev) for _ in range(K)]
                dn_s_bufs = [torch.empty((tk_s, H), dtype=torch.bfloat16, device=dev) for _ in range(K)]
                h1_i8_bufs = [torch.empty((tk, H), dtype=torch.int8, device=dev) for _ in range(K)]
                h1_sc_bufs = [torch.empty((tk,), dtype=torch.float32, device=dev) for _ in range(K)]
                h2_i8_bufs = [torch.empty((tk, H), dtype=torch.int8, device=dev) for _ in range(K)]
                h2_sc_bufs = [torch.empty((tk,), dtype=torch.float32, device=dev) for _ in range(K)]
                ev_o = [torch.npu.Event() for _ in range(K)]
                ev_ag1 = [torch.npu.Event() for _ in range(K)]
                ev_dn = [torch.npu.Event() for _ in range(K)]
                ev_ag2 = [torch.npu.Event() for _ in range(K)]
                y_slices = [y_pad_buf[k * tk : (k + 1) * tk] for k in range(K)]
                comm_stream.wait_stream(comp_stream)
            else:
                r_s = hc0_pad[rank * T_s : (rank + 1) * T_s].contiguous()
                if has_aux and need_aux0:
                    aux_s_store[aux0_slot] = r_s.clone()
                o_s_buf = torch.empty((T_s, H), dtype=torch.bfloat16, device=dev)
                dn_s_buf = torch.empty((T_s, H), dtype=torch.bfloat16, device=dev)
                ag_i8_buf = torch.empty((T_pad, H), dtype=torch.int8, device=dev)
                ag_sc_buf = torch.empty((T_pad,), dtype=torch.float32, device=dev)

            def _step_transition_2s(L_cur, L_nxt, next_is_gdn: bool, li_cur: int):
                nonlocal r_s_list
                o_keep = [None] * K
                dn_keep = [None] * K
                r1_s_bufs = [None] * K
                r2_s_bufs = [None] * K
                w_o, w_o_sc = L_cur["w_o"], L_cur["w_o_sc_1d"]
                post_nw = L_cur["post_nw_bf16"]
                w_gu, w_gu_sc = L_cur["w_gu"], L_cur["w_gu_sc_1d"]
                w_dn, w_dn_sc = L_cur["w_dn"], L_cur["w_dn_sc_1d"]
                nxt_in_nw = L_nxt["in_nw_bf16"]

                # Stage 1: out_proj/o_proj[k] (comp) || RS + 1/4-shard Norm+Quant + AG(i8+sc) (comm)
                for k in range(K):
                    yq, ysc = torch_npu.npu_dynamic_quant(y_slices[k])
                    o_k = torch_npu.npu_quant_matmul(
                        yq, w_o, w_o_sc, pertoken_scale=ysc, output_dtype=torch.bfloat16
                    )
                    o_k.record_stream(comm_stream)
                    o_keep[k] = o_k
                    ev_o[k].record(comp_stream)
                    with torch.npu.stream(comm_stream):
                        comm_stream.wait_event(ev_o[k])
                        dist.reduce_scatter_tensor(o_s_bufs[k], o_k, group=tp_dev_grp)
                        y1, _, r1_s_bufs[k] = torch_npu.npu_add_rms_norm(
                            o_s_bufs[k], r_s_list[k], post_nw, 1e-6
                        )
                        q1, sc1 = torch_npu.npu_dynamic_quant(y1)
                        dist.all_gather_into_tensor(h1_i8_bufs[k], q1, group=tp_dev_grp)
                        dist.all_gather_into_tensor(h1_sc_bufs[k], sc1, group=tp_dev_grp)
                        ev_ag1[k].record(comm_stream)

                # Stage 2: MLP[k] (comp) || RS + 1/4-shard Norm+Quant + AG(i8+sc) (comm)
                slot_a = aux_after_layer.get(li_cur) if has_aux else None
                aux_k_list = [None] * K if slot_a is not None else None
                for k in range(K):
                    comp_stream.wait_event(ev_ag1[k])
                    o_keep[k] = None
                    gu = torch_npu.npu_quant_matmul(
                        h1_i8_bufs[k], w_gu, w_gu_sc, pertoken_scale=h1_sc_bufs[k], output_dtype=torch.bfloat16
                    )
                    a = torch_npu.npu_swiglu(gu, dim=-1)
                    aq, asc = torch_npu.npu_dynamic_quant(a)
                    dn_k = torch_npu.npu_quant_matmul(
                        aq, w_dn, w_dn_sc, pertoken_scale=asc, output_dtype=torch.bfloat16
                    )
                    dn_k.record_stream(comm_stream)
                    dn_keep[k] = dn_k
                    ev_dn[k].record(comp_stream)
                    with torch.npu.stream(comm_stream):
                        comm_stream.wait_event(ev_dn[k])
                        dist.reduce_scatter_tensor(dn_s_bufs[k], dn_k, group=tp_dev_grp)
                        y2, _, r2_s_bufs[k] = torch_npu.npu_add_rms_norm(
                            dn_s_bufs[k], r1_s_bufs[k], nxt_in_nw, 1e-6
                        )
                        if slot_a is not None:
                            aux_k_list[k] = r2_s_bufs[k].clone()
                        q2, sc2 = torch_npu.npu_dynamic_quant(y2)
                        dist.all_gather_into_tensor(h2_i8_bufs[k], q2, group=tp_dev_grp)
                        dist.all_gather_into_tensor(h2_sc_bufs[k], sc2, group=tp_dev_grp)
                        ev_ag2[k].record(comm_stream)

                r_s_list = r2_s_bufs
                if slot_a is not None:
                    aux_s_store[slot_a] = aux_k_list

                # Stage 3: next layer in_proj[k] (comp) overlapped with Stage 2 comm!
                if next_is_gdn:
                    nw_qkvz, nw_qkvz_sc = L_nxt["w_qkvz"], L_nxt["w_qkvz_sc_1d"]
                    nw_ba, nw_ba_sc = L_nxt["w_ba_raw"], L_nxt["w_ba_raw_sc_1d"]
                    for k in range(K):
                        comp_stream.wait_event(ev_ag2[k])
                        dn_keep[k] = None
                        s0, s1 = k * tk, (k + 1) * tk
                        qkvz_k = torch_npu.npu_quant_matmul(
                            h2_i8_bufs[k], nw_qkvz, nw_qkvz_sc, pertoken_scale=h2_sc_bufs[k], output_dtype=torch.bfloat16
                        )
                        qkv_gdn_buf[s0:s1].copy_(qkvz_k[:, :cw])
                        z_gdn_buf[s0:s1].copy_(qkvz_k[:, cw:])
                        ba_cur[s0:s1].copy_(torch_npu.npu_quant_matmul(
                            h2_i8_bufs[k], nw_ba, nw_ba_sc, pertoken_scale=h2_sc_bufs[k], output_dtype=torch.bfloat16
                        ))
                    gdn_gating_ba_triton(L_nxt["a_log_raw"], ba_cur[:T_act], L_nxt["dt_bias_raw"], g12_buf, b12_buf)
                else:
                    nw_qkv, nw_qkv_sc = L_nxt["w_qkv_raw"], L_nxt["w_qkv_raw_sc_1d"]
                    for k in range(K):
                        comp_stream.wait_event(ev_ag2[k])
                        dn_keep[k] = None
                        s0, s1 = k * tk, (k + 1) * tk
                        qkv_fa_cur[s0:s1].copy_(torch_npu.npu_quant_matmul(
                            h2_i8_bufs[k], nw_qkv, nw_qkv_sc, pertoken_scale=h2_sc_bufs[k], output_dtype=torch.bfloat16
                        ))
                    fa_qkv_norm_rope_out_triton(
                        qkv_fa_cur[:T_act], L_nxt["q_nw_1d"], L_nxt["k_nw_1d"],
                        cos2d_full, sin2d_full, q_fa_full, k_fa_full, v_fa_full, gate_fa_full,
                    )

            def _step_transition_1s(L_cur, L_nxt, next_is_gdn: bool, li_cur: int):
                nonlocal r_s
                yq, ysc = torch_npu.npu_dynamic_quant(y_pad_buf)
                o_full = torch_npu.npu_quant_matmul(
                    yq, L_cur["w_o"], L_cur["w_o_sc_1d"], pertoken_scale=ysc, output_dtype=torch.bfloat16
                )
                dist.reduce_scatter_tensor(o_s_buf, o_full, group=tp_dev_grp)
                y1, _, r1_s = torch_npu.npu_add_rms_norm(o_s_buf, r_s, L_cur["post_nw_bf16"], 1e-6)
                q1, sc1 = torch_npu.npu_dynamic_quant(y1)
                dist.all_gather_into_tensor(ag_i8_buf, q1, group=tp_dev_grp)
                dist.all_gather_into_tensor(ag_sc_buf, sc1, group=tp_dev_grp)
                gu = torch_npu.npu_quant_matmul(
                    ag_i8_buf, L_cur["w_gu"], L_cur["w_gu_sc_1d"], pertoken_scale=ag_sc_buf, output_dtype=torch.bfloat16
                )
                a = torch_npu.npu_swiglu(gu, dim=-1)
                aq, asc = torch_npu.npu_dynamic_quant(a)
                dn_full = torch_npu.npu_quant_matmul(
                    aq, L_cur["w_dn"], L_cur["w_dn_sc_1d"], pertoken_scale=asc, output_dtype=torch.bfloat16
                )
                dist.reduce_scatter_tensor(dn_s_buf, dn_full, group=tp_dev_grp)
                y2, _, r_s = torch_npu.npu_add_rms_norm(dn_s_buf, r1_s, L_nxt["in_nw_bf16"], 1e-6)
                if has_aux:
                    slot_a = aux_after_layer.get(li_cur)
                    if slot_a is not None:
                        aux_s_store[slot_a] = r_s.clone()
                q2, sc2 = torch_npu.npu_dynamic_quant(y2)
                dist.all_gather_into_tensor(ag_i8_buf, q2, group=tp_dev_grp)
                dist.all_gather_into_tensor(ag_sc_buf, sc2, group=tp_dev_grp)
                h2_i8_act = ag_i8_buf[:T_act]
                h2_sc_act = ag_sc_buf[:T_act]
                if next_is_gdn:
                    qkvz_nxt = torch_npu.npu_quant_matmul(
                        h2_i8_act, L_nxt["w_qkvz"], L_nxt["w_qkvz_sc_1d"], pertoken_scale=h2_sc_act, output_dtype=torch.bfloat16
                    )
                    qkv_gdn_buf[:T_act].copy_(qkvz_nxt[:, :cw])
                    z_gdn_buf[:T_act].copy_(qkvz_nxt[:, cw:])
                    ba_cur[:T_act].copy_(torch_npu.npu_quant_matmul(
                        h2_i8_act, L_nxt["w_ba_raw"], L_nxt["w_ba_raw_sc_1d"], pertoken_scale=h2_sc_act, output_dtype=torch.bfloat16
                    ))
                    gdn_gating_ba_triton(L_nxt["a_log_raw"], ba_cur[:T_act], L_nxt["dt_bias_raw"], g12_buf, b12_buf)
                else:
                    qkv_fa_cur[:T_act].copy_(torch_npu.npu_quant_matmul(
                        h2_i8_act, L_nxt["w_qkv_raw"], L_nxt["w_qkv_raw_sc_1d"], pertoken_scale=h2_sc_act, output_dtype=torch.bfloat16
                    ))
                    fa_qkv_norm_rope_out_triton(
                        qkv_fa_cur[:T_act], L_nxt["q_nw_1d"], L_nxt["k_nw_1d"],
                        cos2d_full, sin2d_full, q_fa_full, k_fa_full, v_fa_full, gate_fa_full,
                    )

            step_fn = _step_transition_2s if use_2s else _step_transition_1s

            # Main 16-block (64-layer) loop
            for bi in range(16):
                for sub in range(3):
                    gi = bi * 3 + sub
                    li_cur = bi * 4 + sub
                    G = ext._pypto_gdn_layers[gi]
                    la = ext._pypto_gdn_modules[gi]
                    m_gdn = am[ext._pypto_gdn_names[gi]]
                    y_gdn = _run_gdn_core_mixed(
                        la, ext._pypto_gdn_kv_caches[gi], G["conv_w"], G["conv_bias"],
                        m_gdn,
                        qkv_gdn_buf[:T_act],
                        g12_buf, b12_buf,
                        n_k_gdn_tp, n_v_gdn_tp, d_gdn, Q,
                    )
                    gdn_norm_gate_triton(y_gdn.view(T_act, vw), z_gdn_buf[:T_act], G["norm_w_1d"], y_act_view, z_off=0)
                    if sub < 2:
                        step_fn(G, ext._pypto_gdn_layers[gi + 1], True, li_cur)
                    else:
                        step_fn(G, ext._pypto_fa_layers[bi], False, li_cur)

                # FA layer bi
                sa = ext._pypto_fa_modules[bi]
                m_fa_i = am[ext._pypto_fa_names[bi]]
                if T_fa == T_act:
                    sa.attn.impl.forward(
                        sa.attn, q_fa_full, k_fa_full, v_fa_full,
                        ext._pypto_fa_kv_caches[bi], m_fa_i, output=o_fa_full,
                    )
                    torch.mul(o_fa_full.view(T_act, q_w_fa), gate_fa_full, out=y_act_view)
                else:
                    q_fa_pad[:T_act].copy_(q_fa_full)
                    k_fa_pad[:T_act].copy_(k_fa_full)
                    v_fa_pad[:T_act].copy_(v_fa_full)
                    sa.attn.impl.forward(
                        sa.attn, q_fa_pad, k_fa_pad, v_fa_pad,
                        ext._pypto_fa_kv_caches[bi], m_fa_i, output=o_fa_pad,
                    )
                    torch.mul(o_fa_pad[:T_act].contiguous().view(T_act, q_w_fa), gate_fa_full, out=y_act_view)

                F = ext._pypto_fa_layers[bi]
                li_fa = bi * 4 + 3
                if bi < 15:
                    step_fn(F, ext._pypto_gdn_layers[(bi + 1) * 3], True, li_fa)
                else:
                    # Layer 63 final + batched AllGather of final_h and all 5 aux_hidden_states
                    if use_2s:
                        o_keep = [None] * K
                        dn_keep = [None] * K
                        r1_s_bufs = [None] * K
                        fin_s_bufs = [None] * K
                        for k in range(K):
                            yq, ysc = torch_npu.npu_dynamic_quant(y_slices[k])
                            o_k = torch_npu.npu_quant_matmul(
                                yq, F["w_o"], F["w_o_sc_1d"], pertoken_scale=ysc, output_dtype=torch.bfloat16
                            )
                            o_k.record_stream(comm_stream)
                            o_keep[k] = o_k
                            ev_o[k].record(comp_stream)
                            with torch.npu.stream(comm_stream):
                                comm_stream.wait_event(ev_o[k])
                                dist.reduce_scatter_tensor(o_s_bufs[k], o_k, group=tp_dev_grp)
                                y1, _, r1_s_bufs[k] = torch_npu.npu_add_rms_norm(
                                    o_s_bufs[k], r_s_list[k], F["post_nw_bf16"], 1e-6
                                )
                                q1, sc1 = torch_npu.npu_dynamic_quant(y1)
                                dist.all_gather_into_tensor(h1_i8_bufs[k], q1, group=tp_dev_grp)
                                dist.all_gather_into_tensor(h1_sc_bufs[k], sc1, group=tp_dev_grp)
                                ev_ag1[k].record(comm_stream)
                        for k in range(K):
                            comp_stream.wait_event(ev_ag1[k])
                            o_keep[k] = None
                            gu = torch_npu.npu_quant_matmul(
                                h1_i8_bufs[k], F["w_gu"], F["w_gu_sc_1d"], pertoken_scale=h1_sc_bufs[k], output_dtype=torch.bfloat16
                            )
                            a = torch_npu.npu_swiglu(gu, dim=-1)
                            aq, asc = torch_npu.npu_dynamic_quant(a)
                            dn_k = torch_npu.npu_quant_matmul(
                                aq, F["w_dn"], F["w_dn_sc_1d"], pertoken_scale=asc, output_dtype=torch.bfloat16
                            )
                            dn_k.record_stream(comm_stream)
                            dn_keep[k] = dn_k
                            ev_dn[k].record(comp_stream)
                            with torch.npu.stream(comm_stream):
                                comm_stream.wait_event(ev_dn[k])
                                dist.reduce_scatter_tensor(dn_s_bufs[k], dn_k, group=tp_dev_grp)
                                fin_s_bufs[k], _, _ = torch_npu.npu_add_rms_norm(
                                    dn_s_bufs[k], r1_s_bufs[k], ext._pypto_final_nw, 1e-6
                                )
                        comp_stream.wait_stream(comm_stream)
                        dn_keep = None
                        out_pad_f = torch.empty((T_pad, H), dtype=torch.bfloat16, device=dev)
                        aux_full = [torch.empty((T_pad, H), dtype=torch.bfloat16, device=dev) for _ in aux_layers] if has_aux else None
                        n_cat = 1 + (len(aux_layers) if has_aux else 0)
                        cat_ag = torch.empty((tk, n_cat * H), dtype=torch.bfloat16, device=dev)
                        for k in range(K):
                            parts = [fin_s_bufs[k]]
                            if has_aux:
                                for si in range(len(aux_layers)):
                                    parts.append(aux_s_store[si][k])
                            cat_s = torch.cat(parts, dim=-1).contiguous()
                            dist.all_gather_into_tensor(cat_ag, cat_s, group=tp_dev_grp)
                            s0, s1 = k * tk, (k + 1) * tk
                            out_pad_f[s0:s1].copy_(cat_ag[:, :H])
                            if has_aux:
                                for si in range(len(aux_layers)):
                                    aux_full[si][s0:s1].copy_(cat_ag[:, (si + 1) * H : (si + 2) * H])
                        out_act = out_pad_f[:T_act].contiguous()
                        aux_outs = [a[:T_act].contiguous() for a in aux_full] if has_aux else None
                    else:
                        yq, ysc = torch_npu.npu_dynamic_quant(y_pad_buf)
                        o_full = torch_npu.npu_quant_matmul(
                            yq, F["w_o"], F["w_o_sc_1d"], pertoken_scale=ysc, output_dtype=torch.bfloat16
                        )
                        dist.reduce_scatter_tensor(o_s_buf, o_full, group=tp_dev_grp)
                        y1, _, r1_s = torch_npu.npu_add_rms_norm(o_s_buf, r_s, F["post_nw_bf16"], 1e-6)
                        q1, sc1 = torch_npu.npu_dynamic_quant(y1)
                        dist.all_gather_into_tensor(ag_i8_buf, q1, group=tp_dev_grp)
                        dist.all_gather_into_tensor(ag_sc_buf, sc1, group=tp_dev_grp)
                        gu = torch_npu.npu_quant_matmul(
                            ag_i8_buf, F["w_gu"], F["w_gu_sc_1d"], pertoken_scale=ag_sc_buf, output_dtype=torch.bfloat16
                        )
                        a = torch_npu.npu_swiglu(gu, dim=-1)
                        aq, asc = torch_npu.npu_dynamic_quant(a)
                        dn_full = torch_npu.npu_quant_matmul(
                            aq, F["w_dn"], F["w_dn_sc_1d"], pertoken_scale=asc, output_dtype=torch.bfloat16
                        )
                        dist.reduce_scatter_tensor(dn_s_buf, dn_full, group=tp_dev_grp)
                        fin_s, _, _ = torch_npu.npu_add_rms_norm(dn_s_buf, r1_s, ext._pypto_final_nw, 1e-6)
                        if has_aux:
                            cat_s = torch.cat([fin_s, *aux_s_store], dim=-1).contiguous()
                            cat_ag = torch.empty((T_pad, (1 + len(aux_layers)) * H), dtype=torch.bfloat16, device=dev)
                            dist.all_gather_into_tensor(cat_ag, cat_s, group=tp_dev_grp)
                            out_act = cat_ag[:T_act, :H].contiguous()
                            aux_outs = [
                                cat_ag[:T_act, (si + 1) * H : (si + 2) * H].contiguous()
                                for si in range(len(aux_layers))
                            ]
                        else:
                            out_pad_f = torch.empty((T_pad, H), dtype=torch.bfloat16, device=dev)
                            dist.all_gather_into_tensor(out_pad_f, fin_s, group=tp_dev_grp)
                            out_act = out_pad_f[:T_act].contiguous()
                            aux_outs = None

            return out_act, aux_outs, tier

        def pypto_v14_forward(mod, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            from vllm.forward_context import get_forward_context

            fc = get_forward_context()
            am = fc.attn_metadata
            if not isinstance(am, dict):
                ext._pypto_prev_req_ids = None
                ext._pypto_prev_seqs = None
                return orig_fwd(input_ids, positions, intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds)

            m_fa = am.get(ext._pypto_fa_names[0])
            m_gdn0 = am.get(ext._pypto_gdn_group_rep_names[0])
            if m_fa is None or m_gdn0 is None:
                ext._pypto_prev_req_ids = None
                ext._pypto_prev_seqs = None
                return orig_fwd(input_ids, positions, intermediate_tensors=intermediate_tensors, inputs_embeds=inputs_embeds)

            B_act = int(m_gdn0.num_spec_decodes)
            T_act = Q * B_act
            T_in = int(positions.shape[-1])
            spec_meta0 = getattr(m_gdn0, "spec_decode_metadata", None)
            B_cap = (
                _pick_bucket(B_act)
                if (
                    m_fa.num_prefills == 0
                    and m_gdn0.num_prefills == 0
                    and m_gdn0.num_decodes == 0
                    and B_act >= 1
                    and int(m_gdn0.num_spec_decode_tokens) == T_act
                    and int(m_fa.num_decodes) >= B_act
                    and int(m_fa.num_decode_tokens) >= T_act
                    and T_in >= T_act
                    and spec_meta0 is not None
                    and m_gdn0.spec_state_indices_tensor is not None
                    and int(m_gdn0.spec_state_indices_tensor.shape[1]) >= Q
                )
                else None
            )

            if B_cap is not None:
                seq_lens_cur = [int(x) for x in m_fa.seq_lens_list[:B_act]]
                if max(seq_lens_cur) <= ext._pypto_max_seq and min(seq_lens_cur) >= Q:
                    cur_req_ids = (
                        tuple(mr.input_batch.req_ids[:B_act])
                        if (mr is not None and hasattr(mr, "input_batch") and hasattr(mr.input_batch, "req_ids"))
                        else None
                    )
                    if (
                        ext._pypto_prev_seqs is not None
                        and len(ext._pypto_prev_seqs) == B_act
                        and (cur_req_ids is None or cur_req_ids == ext._pypto_prev_req_ids)
                        and all(1 <= (c - p) <= Q for c, p in zip(seq_lens_cur, ext._pypto_prev_seqs))
                    ):
                        ext._pypto_acc_toks_sum += sum(c - p for c, p in zip(seq_lens_cur, ext._pypto_prev_seqs))
                        ext._pypto_acc_steps += B_act
                    else:
                        ext._pypto_step_ts = []
                    ext._pypto_prev_req_ids = cur_req_ids
                    ext._pypto_prev_seqs = seq_lens_cur

                    bun = ext._pypto_bundles[B_cap]
                    ev_p = bun["ev_prev"]
                    if ext._pypto_use_npugraph:
                        ev_p.record()
                    do_verify = ext._pypto_verify_done < ext._pypto_verify_steps

                    ev_s = ev_e = None
                    if ext._pypto_record_events and not do_verify:
                        now_ts = time.perf_counter()
                        if ext._pypto_step_ts:
                            ext._pypto_itl_ms.append((now_ts - ext._pypto_step_ts[-1]) * 1000.0)
                        ext._pypto_step_ts.append(now_ts)
                        ev_s = torch.npu.Event(enable_timing=True)
                        ev_e = torch.npu.Event(enable_timing=True)
                        ev_s.record()

                    pos_raw = positions[0, :T_act] if positions.ndim == 2 else positions.reshape(-1)[:T_act]
                    used_pg = False
                    pg = bun["prep_graphs"].get(B_act)
                    if (
                        pg is not None
                        and inputs_embeds is None
                        and not do_verify
                        and input_ids.data_ptr() == mr_ids_ptr
                        and pos_raw.data_ptr() == mr_pos_ptr
                        and m_fa.slot_mapping.data_ptr() == mr_slot0_ptr
                        and m_fa.block_tables.data_ptr() == mr_bt0_ptr
                        and spec_meta0.spec_causal_conv1d.num_accepted_tokens.data_ptr() == mr_na_ptr
                        and ((not is_align_mode) or (mr.seq_lens.data_ptr() == mr_seq_lens_ptr))
                    ):
                        gdn_ptrs_ok = True
                        for gid in range(ext._pypto_n_gdn_groups):
                            mg_pg = am[ext._pypto_gdn_group_rep_names[gid]]
                            if is_align_mode:
                                if (
                                    (not getattr(mg_pg, "_v14_align_raw_bt", False))
                                    or mg_pg.spec_state_indices_tensor.data_ptr() != mr_gdn_bt_ptrs[gid]
                                ):
                                    gdn_ptrs_ok = False
                                    break
                            elif mg_pg.spec_state_indices_tensor.data_ptr() != mr_gdn_bt_ptrs[gid]:
                                gdn_ptrs_ok = False
                                break
                        if gdn_ptrs_ok:
                            pg.replay()
                            bun["last_B_act"] = B_act
                            ext._pypto_prep_graph_hits += 1
                            if ext._pypto_prep_graph_hits == 1 and ext._pypto_rank == 0:
                                print(
                                    f"[V14 PREP_GRAPH] first 1-replay prep_graph hit active "
                                    f"(B_act={B_act}, B_cap={B_cap}, mamba_cache_mode={mamba_cache_mode})",
                                    flush=True,
                                )
                            used_pg = True

                    gdn_snaps = None
                    align_idx_exact = None
                    if not used_pg:
                        if inputs_embeds is not None:
                            h0 = inputs_embeds[:T_act]
                        else:
                            h0 = mod.embed_input_ids(input_ids[:T_act])

                        # Resolve per-group [B_act, Q] state indices (supports both pre-gathered & align raw_bt)
                        resolved_st_2ds = []
                        if is_align_mode and align_mode_supported:
                            sl_ba_e = mr.seq_lens[:B_act]
                            g_idx_u = None
                            if align_uniform_spec:
                                s_idx_u = torch.div(
                                    sl_ba_e - 1, gdn_mamba_block_sizes[0], rounding_mode="floor"
                                ).clamp(min=0)
                                g_idx_u = (s_idx_u.unsqueeze(1) + align_offsets_i32).to(torch.int64).clamp(
                                    max=gdn_bt_cols[0] - 1
                                )
                            align_all_match = True
                            for gid in range(ext._pypto_n_gdn_groups):
                                mg = am[ext._pypto_gdn_group_rep_names[gid]]
                                if getattr(mg, "_v14_align_raw_bt", False):
                                    g_idx_g = (
                                        g_idx_u
                                        if g_idx_u is not None
                                        else (
                                            torch.div(
                                                sl_ba_e - 1, gdn_mamba_block_sizes[gid], rounding_mode="floor"
                                            ).clamp(min=0).unsqueeze(1)
                                            + align_offsets_i32
                                        ).to(torch.int64).clamp(max=gdn_bt_cols[gid] - 1)
                                    )
                                    st_2d = torch.gather(mr_gdn_bts_gpu[gid][:B_act], 1, g_idx_g)
                                else:
                                    st_2d = mg.spec_state_indices_tensor[:B_act, :Q]
                                    if do_verify:
                                        g_idx_g = (
                                            g_idx_u
                                            if g_idx_u is not None
                                            else (
                                                torch.div(
                                                    sl_ba_e - 1, gdn_mamba_block_sizes[gid], rounding_mode="floor"
                                                ).clamp(min=0).unsqueeze(1)
                                                + align_offsets_i32
                                            ).to(torch.int64).clamp(max=gdn_bt_cols[gid] - 1)
                                        )
                                        st_2d_ref = torch.gather(mr_gdn_bts_gpu[gid][:B_act], 1, g_idx_g)
                                        if not bool(torch.equal(st_2d_ref, st_2d)):
                                            align_all_match = False
                                resolved_st_2ds.append(st_2d)
                            if do_verify:
                                align_idx_exact = align_all_match
                        else:
                            for gid in range(ext._pypto_n_gdn_groups):
                                mg = am[ext._pypto_gdn_group_rep_names[gid]]
                                resolved_st_2ds.append(mg.spec_state_indices_tensor[:B_act, :Q])

                        if do_verify:
                            gdn_snaps = []
                            grp_slots = [st_2d.reshape(-1).to(torch.int64) for st_2d in resolved_st_2ds]
                            for gi in range(48):
                                si_1d = grp_slots[ext._pypto_gdn_layer_gids[gi]]
                                g_kv = ext._pypto_gdn_kv_caches[gi]
                                gdn_snaps.append((si_1d, g_kv[0][si_1d].cpu(), g_kv[1][si_1d].cpu()))

                        pos_1d = pos_raw if pos_raw.dtype == torch.int64 else pos_raw.long()
                        bun["h0_buf"][:T_act].copy_(h0)
                        torch.index_select(ext._pypto_cos_tbl, 0, pos_1d, out=bun["cos_2d"][:T_act])
                        torch.index_select(ext._pypto_sin_tbl, 0, pos_1d, out=bun["sin_2d"][:T_act])
                        bun["slot_buf"][:T_act].copy_(m_fa.slot_mapping[:T_act])

                        bun["na_buf"][:B_act].copy_(spec_meta0.spec_causal_conv1d.num_accepted_tokens[:B_act])
                        for gid in range(ext._pypto_n_gdn_groups):
                            st_2d = resolved_st_2ds[gid]
                            bun["csi_bufs"][gid][:B_act].copy_(st_2d[:, 0])
                            bun["ssi_bufs"][gid][:T_act].copy_(st_2d.reshape(-1))

                        bt_src = m_fa.block_tables[:B_act]
                        n_cols_need = min(
                            int(bt_src.shape[1]),
                            bun["max_blks"],
                            (max(seq_lens_cur) + ext._pypto_fa_block_size - 1) // ext._pypto_fa_block_size + 1,
                        )
                        bun["bt_buf"][:B_act, :n_cols_need].copy_(bt_src[:, :n_cols_need])

                        if B_act < B_cap:
                            bun["h0_buf"][T_act:].zero_()
                            bun["slot_buf"][T_act:].fill_(-1)
                            bun["na_buf"][B_act:].fill_(1)
                            for gid in range(ext._pypto_n_gdn_groups):
                                bun["csi_bufs"][gid][B_act:].zero_()
                                if bun["use_mega_mtp"]:
                                    bun["ssi_bufs"][gid][T_act:].fill_(-1)
                                else:
                                    bun["ssi_bufs"][gid][T_act:].zero_()
                            bun["bt_buf"][B_act:B_cap, :1].copy_(bun["bt_buf"][0:1, :1].expand(B_cap - B_act, 1))

                        qc = bun["qsl_consts"].get(B_act)
                        if qc is not None:
                            bun["qsl_buf"].copy_(qc)
                            bun["asl_buf"].copy_(bun["asl_consts"][B_act])
                        elif bun["last_B_act"] != B_act:
                            qsl_list = [Q * i for i in range(B_act + 1)] + [T_act] * (B_cap - B_act)
                            asl_list = [0] + [Q] * B_act + [0] * (B_cap - B_act)
                            bun["qsl_buf"].copy_(torch.tensor(qsl_list, dtype=torch.int32, device=dev))
                            bun["asl_buf"].copy_(torch.tensor(asl_list, dtype=torch.int32, device=dev))
                        bun["last_B_act"] = B_act

                    skv_list = seq_lens_cur if B_act == B_cap else (seq_lens_cur + [Q] * (B_cap - B_act))

                    if ext._pypto_use_npugraph:
                        g = bun["g_mtp"]
                        tasks = g.resolve_tasks(ContextSource((bun["aq_list"], skv_list)))
                        g.replay()
                        ext._pypto_update_stream.wait_event(ev_p)
                        g.update(ext._pypto_update_stream, tasks)
                    else:
                        bun["run_with_norm"](capture_fia=False, skv_override=skv_list)

                    if T_in <= bun["T"]:
                        out = bun["out_buf"][:T_in]
                        aux_out = [a[:T_in] for a in bun["aux_bufs"]] if has_aux else None
                    elif T_in <= pad_max_T:
                        ext._pypto_out_pad_buf[:T_act].copy_(bun["out_buf"][:T_act])
                        out = ext._pypto_out_pad_buf[:T_in]
                        if has_aux:
                            aux_out = []
                            for a_src, a_pad in zip(bun["aux_bufs"], ext._pypto_aux_pad_bufs):
                                a_pad[:T_act].copy_(a_src[:T_act])
                                aux_out.append(a_pad[:T_in])
                        else:
                            aux_out = None
                    else:
                        out = torch.zeros((T_in, 5120), dtype=bun["out_buf"].dtype, device=dev)
                        out[:T_act].copy_(bun["out_buf"][:T_act])
                        if has_aux:
                            aux_out = []
                            for a_src in bun["aux_bufs"]:
                                a_tmp = torch.zeros((T_in, 5120), dtype=a_src.dtype, device=dev)
                                a_tmp[:T_act].copy_(a_src[:T_act])
                                aux_out.append(a_tmp)
                        else:
                            aux_out = None

                    if ev_e is not None:
                        ev_e.record()
                        ext._pypto_decode_events.append((ev_s, ev_e))
                        if len(ext._pypto_decode_events) > 4096:
                            ext._pypto_decode_events = ext._pypto_decode_events[-2048:]
                            ext._pypto_itl_ms = ext._pypto_itl_ms[-2048:]

                    ext._pypto_decode_hits += 1

                    if do_verify:
                        pypto_snap = out[:T_act].detach().clone()
                        aux_snaps = [a[:T_act].detach().clone() for a in aux_out] if has_aux else None
                        for gi, (si_1d, cs_old, ssm_old) in enumerate(gdn_snaps):
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            g_kv[0].index_copy_(0, si_1d, cs_old.to(dev))
                            g_kv[1].index_copy_(0, si_1d, ssm_old.to(dev))
                        gdn_snaps = None
                        old_cg = getattr(fc, "cudagraph_runtime_mode", None)
                        try:
                            from vllm.config import CUDAGraphMode
                            if old_cg is not None:
                                fc.cudagraph_runtime_mode = CUDAGraphMode.NONE
                        except Exception:
                            pass
                        try:
                            ref_res = orig_fwd(
                                input_ids, positions,
                                intermediate_tensors=intermediate_tensors,
                                inputs_embeds=inputs_embeds,
                            )
                        finally:
                            if old_cg is not None:
                                fc.cudagraph_runtime_mode = old_cg
                        if isinstance(ref_res, tuple):
                            ref_out, ref_aux = ref_res[0], ref_res[1]
                        else:
                            ref_out, ref_aux = ref_res, None
                        a_f = pypto_snap.float()
                        b_f = ref_out[:T_act].detach().float()
                        row_cos = [
                            float(torch.nn.functional.cosine_similarity(a_f[i : i + 1], b_f[i : i + 1]).item())
                            for i in range(T_act)
                        ]
                        aux_cos_mins = []
                        if has_aux and ref_aux is not None:
                            for pa, ra in zip(aux_snaps, ref_aux):
                                paf, raf = pa.float(), ra[:T_act].detach().float()
                                acs = [
                                    float(torch.nn.functional.cosine_similarity(paf[i : i + 1], raf[i : i + 1]).item())
                                    for i in range(T_act)
                                ]
                                aux_cos_mins.append(round(min(acs), 6))
                        vlog = {
                            "B": B_act,
                            "B_cap": B_cap,
                            "T": T_act,
                            "seqs": seq_lens_cur,
                            "na": [
                                int(x)
                                for x in spec_meta0.spec_causal_conv1d.num_accepted_tokens[:B_act].detach().cpu().tolist()
                            ],
                            "mamba_cache_mode": mamba_cache_mode,
                            "align_idx_exact": align_idx_exact,
                            "cos_min": round(min(row_cos), 6),
                            "cos_mean": round(sum(row_cos) / len(row_cos), 6),
                            "row_cos": [round(x, 6) for x in row_cos[:12]],
                            "aux_cos_mins": aux_cos_mins,
                            "max_diff": round(float((a_f - b_f).abs().max().item()), 4),
                        }
                        ext._pypto_verify_logs.append(vlog)
                        if ext._pypto_rank == 0:
                            print(f"[V14 VERIFY] {vlog}", flush=True)
                        ext._pypto_verify_done += 1
                        if T_in == T_act:
                            return (pypto_snap, aux_snaps) if has_aux else pypto_snap
                        res_v = out.detach().clone()
                        res_v[:T_act].copy_(pypto_snap)
                        if has_aux:
                            aux_v = []
                            for ao, asnap in zip(aux_out, aux_snaps):
                                av = ao.detach().clone()
                                av[:T_act].copy_(asnap)
                                aux_v.append(av)
                            return res_v, aux_v
                        return res_v

                    return (out, aux_out) if has_aux else out

            assert not getattr(m_gdn0, "_v14_fast", False), "V14 fast GDN metadata unexpectedly hit native fallback!"
            ext._pypto_prev_req_ids = None
            ext._pypto_prev_seqs = None

            # Path 2: PyPTO Mixed Prefill+Decode / Non-Spec Decode / Short Prefill (ZERO extra HBM!)
            T_act_m = int(getattr(m_gdn0, "num_actual_tokens", 0))
            seq_lens_m = getattr(m_fa, "seq_lens_list", None)
            if (
                ext._pypto_enable_mixed
                and intermediate_tensors is None
                and 1 <= T_act_m <= ext._pypto_mixed_max_T
                and T_act_m <= T_in
                and int(getattr(m_fa, "num_actual_tokens", -1)) == T_act_m
                and seq_lens_m is not None
                and len(seq_lens_m) > 0
                and max(int(x) for x in seq_lens_m) <= ext._pypto_max_seq
                and getattr(m_fa, "causal", True)
                and getattr(m_fa, "model_runner_type", "") != "pooling"
                and get_pcp_group().world_size == 1
            ):
                do_verify_m = ext._pypto_verify_mixed_done < ext._pypto_verify_mixed_steps
                gdn_snaps_m = None
                if do_verify_m:
                    gdn_snaps_m = []
                    grp_slots_m = []
                    for gid in range(ext._pypto_n_gdn_groups):
                        mg = am[ext._pypto_gdn_group_rep_names[gid]]
                        parts = []
                        for attr_n in ("spec_state_indices_tensor", "non_spec_state_indices_tensor", "prefill_state_indices"):
                            t_si = getattr(mg, attr_n, None)
                            if t_si is not None and t_si.numel() > 0:
                                flat = t_si.reshape(-1).to(torch.int64)
                                flat = flat[flat >= 0]
                                if flat.numel() > 0:
                                    parts.append(flat)
                        grp_slots_m.append(torch.unique(torch.cat(parts)) if parts else None)
                    for gi in range(48):
                        si_u = grp_slots_m[ext._pypto_gdn_layer_gids[gi]]
                        if si_u is not None and si_u.numel() > 0:
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            gdn_snaps_m.append((si_u, g_kv[0][si_u].cpu(), g_kv[1][si_u].cpu()))
                        else:
                            gdn_snaps_m.append((None, None, None))

                ev_ms = ev_me = None
                if ext._pypto_record_events and not do_verify_m:
                    ev_ms = torch.npu.Event(enable_timing=True)
                    ev_me = torch.npu.Event(enable_timing=True)
                    ev_ms.record()

                out_act, aux_act = _run_mixed_pypto(mod, input_ids, positions, inputs_embeds, am, m_fa, T_act_m)

                if ev_me is not None:
                    ev_me.record()
                    ext._pypto_mixed_events.append((ev_ms, ev_me))
                    if len(ext._pypto_mixed_events) > 2048:
                        ext._pypto_mixed_events = ext._pypto_mixed_events[-1024:]

                ext._pypto_mixed_hits += 1
                is_true_pd_mix = (
                    int(m_gdn0.num_prefills) > 0
                    and (int(m_gdn0.num_decodes) > 0 or int(m_gdn0.num_spec_decodes) > 0)
                )
                if is_true_pd_mix:
                    ext._pypto_mixed_pd_hits += 1

                if do_verify_m:
                    pypto_snap = out_act.detach().clone()
                    aux_snaps = [a.detach().clone() for a in aux_act] if has_aux else None
                    gdn_after_pypto = []
                    for gi, (si_u, cs_old, ssm_old) in enumerate(gdn_snaps_m):
                        if si_u is not None:
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            gdn_after_pypto.append((si_u, g_kv[0][si_u].detach().cpu(), g_kv[1][si_u].detach().cpu()))
                            g_kv[0].index_copy_(0, si_u, cs_old.to(dev))
                            g_kv[1].index_copy_(0, si_u, ssm_old.to(dev))
                        else:
                            gdn_after_pypto.append((None, None, None))
                    gdn_snaps_m = None
                    old_cg = getattr(fc, "cudagraph_runtime_mode", None)
                    try:
                        from vllm.config import CUDAGraphMode
                        if old_cg is not None:
                            fc.cudagraph_runtime_mode = CUDAGraphMode.NONE
                    except Exception:
                        pass
                    try:
                        ref_res = orig_fwd(
                            input_ids, positions,
                            intermediate_tensors=intermediate_tensors,
                            inputs_embeds=inputs_embeds,
                        )
                    finally:
                        if old_cg is not None:
                            fc.cudagraph_runtime_mode = old_cg
                    if isinstance(ref_res, tuple):
                        ref_out, ref_aux = ref_res[0], ref_res[1]
                    else:
                        ref_out, ref_aux = ref_res, None
                    a_f = pypto_snap.float()
                    b_f = ref_out[:T_act_m].detach().float()
                    row_cos = [
                        float(torch.nn.functional.cosine_similarity(a_f[i : i + 1], b_f[i : i + 1]).item())
                        for i in range(T_act_m)
                    ]
                    spec_idx_t = getattr(m_gdn0, "spec_token_indx", None)
                    spec_cos_vals = (
                        [row_cos[int(i)] for i in spec_idx_t.detach().cpu().tolist() if 0 <= int(i) < T_act_m]
                        if (spec_idx_t is not None and spec_idx_t.numel() > 0)
                        else []
                    )
                    aq_list_m = getattr(m_fa, "actual_seq_lengths_q", None) or []
                    last_tok_idxs = [int(x) - 1 for x in aq_list_m if 0 < int(x) <= T_act_m]
                    sampled_cos_vals = [row_cos[i] for i in last_tok_idxs] + spec_cos_vals
                    aux_cos_mins = []
                    if has_aux and ref_aux is not None:
                        for pa, ra in zip(aux_snaps, ref_aux):
                            paf, raf = pa.float(), ra[:T_act_m].detach().float()
                            acs = [
                                float(torch.nn.functional.cosine_similarity(paf[i : i + 1], raf[i : i + 1]).item())
                                for i in range(T_act_m)
                            ]
                            aux_cos_mins.append(round(min(acs), 6))
                    conv_cos_min = 1.0
                    ssm_cos_min = 1.0
                    for gi, (si_u, cs_p, ssm_p) in enumerate(gdn_after_pypto):
                        if si_u is not None:
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            cs_r = g_kv[0][si_u].detach().cpu().float().reshape(-1)
                            ssm_r = g_kv[1][si_u].detach().cpu().float().reshape(-1)
                            cs_pf = cs_p.float().reshape(-1)
                            ssm_pf = ssm_p.float().reshape(-1)
                            if cs_r.norm().item() > 1e-6:
                                conv_cos_min = min(conv_cos_min, float(torch.nn.functional.cosine_similarity(cs_pf.unsqueeze(0), cs_r.unsqueeze(0)).item()))
                            if ssm_r.norm().item() > 1e-6:
                                ssm_cos_min = min(ssm_cos_min, float(torch.nn.functional.cosine_similarity(ssm_pf.unsqueeze(0), ssm_r.unsqueeze(0)).item()))
                    mvlog = {
                        "T_act": T_act_m,
                        "T_in": T_in,
                        "n_pref": int(m_gdn0.num_prefills),
                        "n_dec": int(m_gdn0.num_decodes),
                        "n_spec": int(m_gdn0.num_spec_decodes),
                        "is_pd_mix": is_true_pd_mix,
                        "chunks": [c[2] for c in _plan_mixed_chunks(T_act_m)],
                        "cos_min": round(min(row_cos), 6),
                        "cos_mean": round(sum(row_cos) / len(row_cos), 6),
                        "spec_cos_min": round(min(spec_cos_vals), 6) if spec_cos_vals else None,
                        "sampled_cos_min": round(min(sampled_cos_vals), 6) if sampled_cos_vals else None,
                        "aux_cos_mins": aux_cos_mins,
                        "conv_cos_min": round(conv_cos_min, 6),
                        "ssm_cos_min": round(ssm_cos_min, 6),
                        "max_diff": round(float((a_f - b_f).abs().max().item()), 4),
                    }
                    ext._pypto_mixed_verify_logs.append(mvlog)
                    if ext._pypto_rank == 0:
                        print(f"[V14 MIXED VERIFY] {mvlog}", flush=True)
                    ext._pypto_verify_mixed_done += 1

                if T_in == T_act_m:
                    return (out_act, aux_act) if has_aux else out_act
                out_pad = torch.zeros((T_in, 5120), dtype=out_act.dtype, device=dev)
                out_pad[:T_act_m].copy_(out_act)
                if has_aux:
                    aux_pad = []
                    for a_src in aux_act:
                        a_tmp = torch.zeros((T_in, 5120), dtype=a_src.dtype, device=dev)
                        a_tmp[:T_act_m].copy_(a_src)
                        aux_pad.append(a_tmp)
                    return out_pad, aux_pad
                return out_pad

            # Path 3: Bit-Exact Adaptive 3-Tier Sequence-Parallel Prefill (T_act >= 512)
            if (
                ext._pypto_prefill_sp_enable
                and intermediate_tensors is None
                and m_fa.num_prefills > 0
                and T_act_m >= ext._pypto_prefill_sp_min_T
                and T_act_m <= T_in
                and int(getattr(m_fa, "num_actual_tokens", -1)) == T_act_m
                and seq_lens_m is not None
                and len(seq_lens_m) > 0
                and max(int(x) for x in seq_lens_m) <= ext._pypto_max_seq
                and getattr(m_fa, "causal", True)
                and getattr(m_fa, "model_runner_type", "") != "pooling"
                and get_pcp_group().world_size == 1
            ):
                do_verify_p = ext._pypto_prefill_verify_done < ext._pypto_prefill_verify_steps
                gdn_snaps_p = None
                if do_verify_p:
                    gdn_snaps_p = []
                    grp_slots_p = []
                    for gid in range(ext._pypto_n_gdn_groups):
                        mg = am[ext._pypto_gdn_group_rep_names[gid]]
                        parts = []
                        for attr_n in ("spec_state_indices_tensor", "non_spec_state_indices_tensor", "prefill_state_indices"):
                            t_si = getattr(mg, attr_n, None)
                            if t_si is not None and t_si.numel() > 0:
                                flat = t_si.reshape(-1).to(torch.int64)
                                flat = flat[flat >= 0]
                                if flat.numel() > 0:
                                    parts.append(flat)
                        grp_slots_p.append(torch.unique(torch.cat(parts)) if parts else None)
                    for gi in range(48):
                        si_u = grp_slots_p[ext._pypto_gdn_layer_gids[gi]]
                        if si_u is not None and si_u.numel() > 0:
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            gdn_snaps_p.append((si_u, g_kv[0][si_u].detach().cpu(), g_kv[1][si_u].detach().cpu()))
                        else:
                            gdn_snaps_p.append((None, None, None))

                ev_ps = ev_pe = None
                if ext._pypto_record_events and not do_verify_p:
                    ev_ps = torch.npu.Event(enable_timing=True)
                    ev_pe = torch.npu.Event(enable_timing=True)
                    ev_ps.record()

                t_pf0 = time.perf_counter()
                out_act_p, aux_act_p, tier_p = _run_prefill_sp_fast(mod, input_ids, positions, inputs_embeds, am, m_fa, T_act_m)

                if ev_pe is not None:
                    ev_pe.record()
                    ext._pypto_native_prefill_events.append((ev_ps, ev_pe))

                if do_verify_p:
                    torch.npu.synchronize()
                    t_sp_ms = (time.perf_counter() - t_pf0) * 1000.0
                    sp_snap = out_act_p.detach().clone()
                    aux_snaps = [a.detach().clone() for a in aux_act_p] if has_aux else None
                    gdn_after_sp = []
                    for gi, (si_u, cs_old, ssm_old) in enumerate(gdn_snaps_p):
                        if si_u is not None:
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            gdn_after_sp.append((si_u, g_kv[0][si_u].detach().cpu(), g_kv[1][si_u].detach().cpu()))
                            g_kv[0].index_copy_(0, si_u, cs_old.to(dev))
                            g_kv[1].index_copy_(0, si_u, ssm_old.to(dev))
                        else:
                            gdn_after_sp.append((None, None, None))
                    old_cg_p = getattr(fc, "cudagraph_runtime_mode", None)
                    try:
                        from vllm.config import CUDAGraphMode
                        if old_cg_p is not None and old_cg_p != CUDAGraphMode.NONE:
                            fc.cudagraph_runtime_mode = CUDAGraphMode.NONE
                    except Exception:
                        pass
                    torch.npu.synchronize()
                    t_ref0 = time.perf_counter()
                    try:
                        ref_res_p = orig_fwd(
                            input_ids, positions,
                            intermediate_tensors=intermediate_tensors,
                            inputs_embeds=inputs_embeds,
                        )
                    finally:
                        if old_cg_p is not None:
                            fc.cudagraph_runtime_mode = old_cg_p
                    torch.npu.synchronize()
                    t_ref_ms = (time.perf_counter() - t_ref0) * 1000.0
                    if isinstance(ref_res_p, tuple):
                        ref_out_p, ref_aux_p = ref_res_p[0], ref_res_p[1]
                    else:
                        ref_out_p, ref_aux_p = ref_res_p, None
                    af, bf = sp_snap.float(), ref_out_p[:T_act_m].detach().float()
                    cos_all = float(torch.nn.functional.cosine_similarity(af.reshape(1, -1), bf.reshape(1, -1)).item())
                    cos_last = float(torch.nn.functional.cosine_similarity(af[-1:].reshape(1, -1), bf[-1:].reshape(1, -1)).item())
                    aux_cos = []
                    if has_aux and ref_aux_p is not None:
                        for pa, ra in zip(aux_snaps, ref_aux_p):
                            aux_cos.append(round(float(torch.nn.functional.cosine_similarity(
                                pa.float().reshape(1, -1), ra[:T_act_m].detach().float().reshape(1, -1)
                            ).item()), 6))
                    conv_cos = 1.0
                    ssm_cos = 1.0
                    for gi, (si_u, cs_s, ssm_s) in enumerate(gdn_after_sp):
                        if si_u is not None:
                            g_kv = ext._pypto_gdn_kv_caches[gi]
                            cs_r = g_kv[0][si_u].detach().cpu().float().reshape(1, -1)
                            ssm_r = g_kv[1][si_u].detach().cpu().float().reshape(1, -1)
                            if cs_r.norm().item() > 1e-6:
                                conv_cos = min(conv_cos, float(torch.nn.functional.cosine_similarity(cs_s.float().reshape(1, -1), cs_r).item()))
                            if ssm_r.norm().item() > 1e-6:
                                ssm_cos = min(ssm_cos, float(torch.nn.functional.cosine_similarity(ssm_s.float().reshape(1, -1), ssm_r).item()))
                            g_kv[0].index_copy_(0, si_u, cs_s.to(dev))
                            g_kv[1].index_copy_(0, si_u, ssm_s.to(dev))
                    pvlog = {
                        "T_act": T_act_m,
                        "tier": tier_p,
                        "sp_ms": round(t_sp_ms, 2),
                        "ref_ms": round(t_ref_ms, 2),
                        "speedup_pct": round(100.0 * (t_ref_ms - t_sp_ms) / max(1e-3, t_ref_ms), 2),
                        "cos_all": round(cos_all, 6),
                        "cos_last": round(cos_last, 6),
                        "aux_cos": aux_cos,
                        "conv_cos": round(conv_cos, 6),
                        "ssm_cos": round(ssm_cos, 6),
                        "max_diff": round(float((af - bf).abs().max().item()), 4),
                    }
                    ext._pypto_prefill_verify_logs.append(pvlog)
                    if ext._pypto_rank == 0:
                        print(f"[V14 PREFILL SP VERIFY] {pvlog}", flush=True)
                    ext._pypto_prefill_verify_done += 1

                if T_in == T_act_m:
                    return (out_act_p, aux_act_p) if has_aux else out_act_p
                out_pad = torch.zeros((T_in, 5120), dtype=out_act_p.dtype, device=dev)
                out_pad[:T_act_m].copy_(out_act_p)
                if has_aux:
                    aux_pad = []
                    for a_src in aux_act_p:
                        a_tmp = torch.zeros((T_in, 5120), dtype=a_src.dtype, device=dev)
                        a_tmp[:T_act_m].copy_(a_src)
                        aux_pad.append(a_tmp)
                    return out_pad, aux_pad
                return out_pad

            if m_fa.num_prefills == 0:
                ext._pypto_fallback_hits += 1
            else:
                ext._pypto_native_prefill_hits += 1
            old_cg = getattr(fc, "cudagraph_runtime_mode", None)
            try:
                from vllm.config import CUDAGraphMode
                if old_cg is not None and old_cg != CUDAGraphMode.NONE:
                    fc.cudagraph_runtime_mode = CUDAGraphMode.NONE
            except Exception:
                pass
            ev_ns = ev_ne = None
            if ext._pypto_record_events and m_fa.num_prefills > 0:
                ev_ns = torch.npu.Event(enable_timing=True)
                ev_ne = torch.npu.Event(enable_timing=True)
                ev_ns.record()
            try:
                res_nat = orig_fwd(
                    input_ids, positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                )
            finally:
                if ev_ne is not None:
                    ev_ne.record()
                    ext._pypto_native_prefill_events.append((ev_ns, ev_ne))
                    if len(ext._pypto_native_prefill_events) > 2048:
                        ext._pypto_native_prefill_events = ext._pypto_native_prefill_events[-1024:]
                if old_cg is not None:
                    fc.cudagraph_runtime_mode = old_cg
            return res_nat

        parent_mod.model = _PyptoBackboneProxy(backbone, pypto_v14_forward)
        routed_target_aclgraph = False
        if keep_target_aclgraph_wrapper is not None and mr is not None:
            mr.model = _make_v14_target_router(keep_target_aclgraph_wrapper, self)
            routed_target_aclgraph = True

        # Install non-invasive Pure-BF16 DSpark 5-layer + Context-KV + Sharded Markov UpdatableGraph v3
        dspark_draft_graph_info = None
        if not (isinstance(dspark_mega_info, dict) and dspark_mega_info.get("installed", False)):
            try:
                from .pypto_v14_dspark_graph import try_install_dspark_draft_graph

                dspark_draft_graph_info = try_install_dspark_draft_graph(
                    worker=self,
                    batch_sizes=batch_sizes,
                    max_seq=self._pypto_max_seq,
                    update_stream=update_stream,
                    tp_dev_grp=tp_dev_grp,
                    rank=rank,
                    m1_ext=m1_ext,
                )
            except Exception as ex:
                if rank == 0:
                    print(f"[DSPARK_GRAPH] install skipped due to error: {ex}", flush=True)
                dspark_draft_graph_info = {"installed": False, "error": str(ex)}

        # Install non-invasive TP-sharded Fast Greedy LM Head + Direct-IPC P2P Argmax (P0-2)
        fast_greedy_lm_info = None
        try:
            from .pypto_v14_fast_greedy_logits import try_install_fast_greedy_logits

            fast_greedy_lm_info = try_install_fast_greedy_logits(
                worker=self,
                batch_sizes=batch_sizes,
                q_len=Q,
                tp_dev_grp=tp_dev_grp,
                rank=rank,
                m1_ext=m1_ext,
            )
        except Exception as ex:
            if rank == 0:
                print(f"[FAST_GREEDY_LM] install skipped due to error: {ex}", flush=True)
            fast_greedy_lm_info = {"installed": False, "error": str(ex)}

        free_end_gb = torch.npu.mem_get_info()[0] / 1024**3
        info = {
            "rank": rank,
            "world_size": world_size,
            "arch": "v14_ultra_mega_shmem_nz_dspark_zerocopy_lbnhc_mixed",
            "kernel_mode": kernel_mode,
            "hccl_name": hccl_name,
            "spec_method": spec_method,
            "q_len": Q,
            "aux_hidden_state_layers": list(aux_layers),
            "fa_kv_mode": fa_kv_mode,
            "fa_direct_kv": bool(fa_direct_kv),
            "n_gdn_groups": n_gdn_groups,
            "mamba_cache_mode": mamba_cache_mode,
            "align_mode_supported": bool(align_mode_supported),
            "align_max_seq_supported": int(align_max_seq_supported),
            "pypto_file": pypto_file,
            "pypto_version": pypto_version,
            "pypto_rt_patched": bool(pypto_rt_patched),
            "pypto_rt_flags": dict(pypto_rt_flags),
            "sched_mode": sched_mode,
            "stitch_max": stitch_max,
            "shared_ws_mb": round(get_shared_ws_bytes(dev_idx) / 1024**2, 2),
            "fast_spec_meta_hooked": fast_spec_meta_hooked,
            "fast_build_am_hooked": fast_build_am_hooked,
            "fast_gdn_builders_hooked": fast_gdn_builders_hooked,
            "prep_graphs_captured": prep_graphs_captured,
            "unwrapped_target_aclgraph": unwrapped_target,
            "routed_target_aclgraph": routed_target_aclgraph,
            "batch_sizes": list(batch_sizes),
            "buckets_source": buckets_source,
            "mega_mtp_eligible": bool(all_gdn_mtp_eligible),
            "ab_pad32_zerocopy": bool(m1_supports_ab_pad32),
            "mtp_ineligible_reason": mtp_ineligible_reason,
            "use_mega_mtp_buckets": [b for b in batch_sizes if bundles[b]["use_mega_mtp"]],
            "use_l63_p2p_buckets": [b for b in batch_sizes if bundles[b]["use_l63_p2p"]],
            "dspark_mega_installed": bool(isinstance(dspark_mega_info, dict) and dspark_mega_info.get("installed", False)),
            "dspark_mega": dspark_mega_info,
            "dspark_mega_info": dspark_mega_info,
            "dspark_draft_graph_installed": bool(
                isinstance(dspark_draft_graph_info, dict) and dspark_draft_graph_info.get("installed", False)
            ),
            "dspark_draft_graph": dspark_draft_graph_info,
            "fast_greedy_lm_installed": bool(
                isinstance(fast_greedy_lm_info, dict) and fast_greedy_lm_info.get("installed", False)
            ),
            "fast_greedy_lm": fast_greedy_lm_info,
            "enable_mixed": bool(enable_mixed),
            "mixed_max_tokens": int(mixed_max_tokens),
            "max_seq": rope_len - 1,
            "fa_block_size": fa_block_size,
            "total_blocks": total_blocks,
            "free_hbm_gb": round(free_end_gb, 3),
            "t_pack_s": round(t_pack_s, 3),
            "t_comp_s": round(t_comp_s, 3),
            "t_total_s": round(time.perf_counter() - t_install0, 3),
        }
        self._pypto_install_info = info
        if rank == 0:
            print(f"[V14 INSTALLED] {info}", flush=True)
        return info

    def install_pypto_dspark_mega(
        self,
        hccl_name: str | None = None,
        m1_ext=None,
        batch_sizes=None,
        force: bool = False,
    ):
        """Opt-in P0-4b DSpark-7 5-layer PyPTO SHMEM Mega-Kernel installer (gated by GDN_PYPTO_DSPARK_MEGA=1)."""
        from .pypto_v14_dspark_draft_mega import try_install_dspark_mega

        return try_install_dspark_mega(
            self,
            hccl_name=hccl_name if hccl_name is not None else getattr(self, "_pypto_hccl_name", None),
            m1_ext=m1_ext if m1_ext is not None else _probe_m1_ext(),
            batch_sizes=batch_sizes,
            force=force,
        )

    def set_verify_steps(self, n: int):
        self._pypto_verify_steps = int(n)
        self._pypto_verify_done = 0
        return self._pypto_verify_steps

    def set_verify_mixed_steps(self, n: int):
        self._pypto_verify_mixed_steps = int(n)
        self._pypto_verify_mixed_done = 0
        return self._pypto_verify_mixed_steps

    def set_mixed_config(self, enable_mixed: bool = True, mixed_max_tokens: int = 128):
        self._pypto_enable_mixed = bool(enable_mixed)
        self._pypto_mixed_max_T = int(mixed_max_tokens)
        return {"enable_mixed": self._pypto_enable_mixed, "mixed_max_tokens": self._pypto_mixed_max_T}

    def pop_pypto_stats(self):
        torch.npu.synchronize()
        dts_ms = [float(s.elapsed_time(e)) for s, e in getattr(self, "_pypto_decode_events", [])]
        mdts_ms = [float(s.elapsed_time(e)) for s, e in getattr(self, "_pypto_mixed_events", [])]
        npdts_ms = [float(s.elapsed_time(e)) for s, e in getattr(self, "_pypto_native_prefill_events", [])]
        itl_ms = list(getattr(self, "_pypto_itl_ms", []))
        vlogs = list(getattr(self, "_pypto_verify_logs", []))
        mvlogs = list(getattr(self, "_pypto_mixed_verify_logs", []))
        hits = int(getattr(self, "_pypto_decode_hits", 0))
        mhits = int(getattr(self, "_pypto_mixed_hits", 0))
        mpdhits = int(getattr(self, "_pypto_mixed_pd_hits", 0))
        nphits = int(getattr(self, "_pypto_native_prefill_hits", 0))
        fphits = int(getattr(self, "_pypto_fast_prefill_hits", 0))
        fp2s4 = int(getattr(self, "_pypto_fast_prefill_2s4_hits", 0))
        fp2s2 = int(getattr(self, "_pypto_fast_prefill_2s2_hits", 0))
        fp1s = int(getattr(self, "_pypto_fast_prefill_1s_hits", 0))
        pvlogs = list(getattr(self, "_pypto_prefill_verify_logs", []))
        fb = int(getattr(self, "_pypto_fallback_hits", 0))
        aclg_fb = int(getattr(self, "_pypto_aclgraph_fallback_hits", 0))
        fast_gdn = int(getattr(self, "_pypto_fast_gdn_meta_hits", 0))
        fast_spec = int(getattr(self, "_pypto_fast_spec_meta_hits", 0))
        pg_hits = int(getattr(self, "_pypto_prep_graph_hits", 0))
        acc_sum = int(getattr(self, "_pypto_acc_toks_sum", 0))
        acc_steps = int(getattr(self, "_pypto_acc_steps", 0))

        self._pypto_decode_events = []
        self._pypto_mixed_events = []
        self._pypto_native_prefill_events = []
        self._pypto_step_ts = []
        self._pypto_itl_ms = []
        self._pypto_verify_logs = []
        self._pypto_mixed_verify_logs = []
        self._pypto_decode_hits = 0
        self._pypto_mixed_hits = 0
        self._pypto_mixed_pd_hits = 0
        self._pypto_native_prefill_hits = 0
        self._pypto_fast_prefill_hits = 0
        self._pypto_fast_prefill_2s4_hits = 0
        self._pypto_fast_prefill_2s2_hits = 0
        self._pypto_fast_prefill_1s_hits = 0
        self._pypto_prefill_verify_logs = []
        self._pypto_fallback_hits = 0
        self._pypto_aclgraph_fallback_hits = 0
        self._pypto_fast_gdn_meta_hits = 0
        self._pypto_fast_spec_meta_hits = 0
        self._pypto_prep_graph_hits = 0
        self._pypto_acc_toks_sum = 0
        self._pypto_acc_steps = 0
        return {
            "decode_hits": hits,
            "mixed_hits": mhits,
            "mixed_pd_hits": mpdhits,
            "native_prefill_hits": nphits,
            "fast_prefill_hits": fphits,
            "fast_prefill_2s4_hits": fp2s4,
            "fast_prefill_2s2_hits": fp2s2,
            "fast_prefill_1s_hits": fp1s,
            "prefill_verify_logs": pvlogs,
            "fallback_hits": fb,
            "aclgraph_fallback_hits": aclg_fb,
            "fast_gdn_meta_hits": fast_gdn,
            "fast_spec_meta_hits": fast_spec,
            "prep_graph_hits": pg_hits,
            "avg_accepted_toks": round(acc_sum / max(1, acc_steps), 3) if acc_steps > 0 else 0.0,
            "decode_dts_ms": dts_ms,
            "mixed_dts_ms": mdts_ms,
            "native_prefill_dts_ms": npdts_ms,
            "itl_dts_ms": itl_ms,
            "verify_logs": vlogs,
            "mixed_verify_logs": mvlogs,
        }
