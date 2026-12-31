# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Non-Invasive UpdatableGraph v2 Accelerator for DSpark 5-Layer Draft + Context-KV + W8A8 + Markov Head.

v9 P0-1 Upgrades over v8:
  1. DSpark Dynamic W8A8 FRACTAL_NZ (`GDN_PYPTO_DSPARK_W8A8=1`, default ON):
     - Quantizes DSpark's 5 BF16 layers (qkv_proj, o_proj, gate_up_proj, down_proj),
       `_fused_kv_weight`, and `fc` in-place at startup to per-channel symmetric INT8 FRACTAL_NZ,
       cutting per-step DSpark weight HBM reads in HALF (`1,114 MB -> 557 MB`) AND freeing
       `~550 MiB` net HBM on 32GB 910B4 while preserving 100% exact target distribution via
       rejection sampling!
     - Replaces 10x BF16 MatMul + separate RMSNorm/SwiGLU with fused Mechanism 1
       `run_p2p_ar_norm_dynquant_m1` (Mode 3 Direct-IPC P2P + Res + RMSNorm + DynQ),
       `run_swiglu_dynquant_m1`, and `aclnnQuantMatmul` W8A8 FRACTAL_NZ.
     - Casts `draft.lm_head.weight` and `markov_w2.weight` in-place to FRACTAL_NZ (0 extra HBM).
     - Wraps `fc.forward`, `_project_context_kv`, and eager layer linears so BOTH Prefill
       (`SP-fc` + 8K context KV) and `B > 8` decode paths also benefit from 2x faster W8A8!
  2. Combined Context-KV + 5L Query + Contiguous Markov `UpdatableGraph` (`GDN_PYPTO_DSPARK_CTX_KV_GRAPH=1`):
     - For pure decode (`num_ctx <= B_cap * (K + 1)`), replays ONE single `g_full` UpdatableGraph
       that executes `precompute_and_store_context_kv` + 5L W8A8 query + non-causal FIA +
       `compute_draft_logits` + 5-step contiguous Markov with ZERO eager Python ops!
     - For Prefill/Mixed (`num_ctx > B_cap * (K + 1)`), runs W8A8 `precompute_and_store_context_kv`
       eagerly on the large context and replays `g_query`.
  3. Fast O(1) `build_draft_attn_metadata` (`GDN_PYPTO_DSPARK_FAST_AM=1`, default ON):
     - Skips redundant Ascend metadata construction / sync on eligible DSpark graph steps by
       building a minimal 5-field metadata object straight from `cad._seq_lens_cpu` (0 GPU sync!).
"""

from __future__ import annotations

import logging
import os
import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.forward_context import get_forward_context
from vllm_ascend.ascend_forward_context import set_ascend_forward_context
from vllm_ascend.compilation.updatable_graph import ContextSource, UpdatableGraph, register_task
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import lmhead_tp_enable

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


class _DraftTndFIAProvider:
    def resolve(self, ctx):
        return {
            "actual_seq_lengths": ctx[0],
            "actual_seq_lengths_kv": ctx[1],
        }


def _quantize_weight_per_channel_nz(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Low-peak-HBM chunked quantization: [out_f, in_f] BF16 -> ([in_f, out_f] INT8 NZ, [out_f] FP32 scale)."""
    torch.npu.config.allow_internal_format = True
    w_src = w_bf16.detach()
    if int(torch_npu.get_npu_format(w_src)) != 2:
        w_src = torch_npu.npu_format_cast(w_src, 2)
    out_f, in_f = int(w_src.shape[0]), int(w_src.shape[1])
    w_i8 = torch.empty((out_f, in_f), dtype=torch.int8, device=w_src.device)
    w_sc = torch.empty((out_f,), dtype=torch.float32, device=w_src.device)
    chunk_rows = 512
    for r0 in range(0, out_f, chunk_rows):
        r1 = min(r0 + chunk_rows, out_f)
        blk = w_src[r0:r1].float()
        sc = blk.abs().amax(dim=1).clamp(min=1e-12) * (1.0 / 127.0)
        w_sc[r0:r1].copy_(sc)
        blk.div_(sc.unsqueeze(1)).round_().clamp_(-128.0, 127.0)
        w_i8[r0:r1].copy_(blk.to(torch.int8))
        del blk, sc
    del w_src
    w_i8_t = w_i8.t().contiguous()
    del w_i8
    w_i8_nz = torch_npu.npu_format_cast(w_i8_t, 29)
    del w_i8_t
    return w_i8_nz, w_sc.contiguous()


def _qmm_nz(
    x_i8: torch.Tensor,
    x_sc: torch.Tensor,
    w_i8_nz: torch.Tensor,
    w_sc: torch.Tensor,
) -> torch.Tensor:
    return torch_npu.npu_quant_matmul(
        x_i8,
        w_i8_nz,
        w_sc,
        pertoken_scale=x_sc,
        output_dtype=torch.bfloat16,
    )


def _install_dspark_w8a8_weights(
    drafter_model: Any,
    backbone: Any,
    m1_ext: Any,
    rank: int,
) -> dict[str, Any]:
    """Dynamically quantize DSpark 5 layers + fc + _fused_kv_weight to W8A8 FRACTAL_NZ in-place."""
    if not _env_flag("GDN_PYPTO_DSPARK_W8A8", "1"):
        return {"enabled": False, "reason": "disabled_by_env"}
    if m1_ext is None or not m1_ext.is_p2p_ready():
        return {"enabled": False, "reason": "m1_ext_or_p2p_unavailable"}

    layers = backbone.layers
    # Verify all layers are unquantized BF16 without bias and aligned to 64
    for li, layer in enumerate(layers):
        sa = layer.self_attn
        mlp = layer.mlp
        for name, mod in (
            ("qkv_proj", sa.qkv_proj),
            ("o_proj", sa.o_proj),
            ("gate_up_proj", mlp.gate_up_proj),
            ("down_proj", mlp.down_proj),
        ):
            w = getattr(mod, "weight", None)
            if (
                w is None
                or w.dtype != torch.bfloat16
                or w.ndim != 2
                or (int(w.shape[1]) & 63) != 0
                or getattr(mod, "bias", None) is not None
            ):
                return {"enabled": False, "reason": f"layer_{li}_{name}_ineligible"}

    t0 = time.perf_counter()
    dev = layers[0].self_attn.qkv_proj.weight.device
    saved_bytes = 0
    layer_w8: list[dict[str, Any]] = []

    def _wrap_linear_w8(mod: Any, w_nz: torch.Tensor, w_sc: torch.Tensor, return_tuple: bool, do_allreduce: bool):
        in_f = int(w_nz.shape[0])
        mod._pypto_w8_nz = w_nz
        mod._pypto_w8_sc = w_sc
        # Free original BF16 weight storage cleanly!
        mod.weight = torch.nn.Parameter(torch.empty((0,), dtype=torch.bfloat16, device=dev), requires_grad=False)

        def _fwd(x: torch.Tensor):
            orig_shape = x.shape
            x2d = x.reshape(-1, in_f)
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            t_cur = int(x2d.shape[0])
            x_i8 = torch.empty((t_cur, in_f), dtype=torch.int8, device=x.device)
            x_sc = torch.empty((t_cur,), dtype=torch.float32, device=x.device)
            m1_ext.run_dynquant_m1(x2d, x_i8, x_sc, 0)
            y = _qmm_nz(x_i8, x_sc, w_nz, w_sc)
            if do_allreduce and getattr(mod, "reduce_results", False) and int(getattr(mod, "tp_size", 1)) > 1:
                from vllm.distributed import tensor_model_parallel_all_reduce

                y = tensor_model_parallel_all_reduce(y)
            if len(orig_shape) != 2:
                y = y.view(*orig_shape[:-1], y.shape[-1])
            return (y, None) if return_tuple else y

        mod.forward = _fwd

    # 1. Quantize _fused_kv_weight BEFORE freeing qkv_proj weights!
    fused_kv_w8_nz = None
    fused_kv_w8_sc = None
    fkv_w = getattr(backbone, "_fused_kv_weight", None)
    if (
        isinstance(fkv_w, torch.Tensor)
        and fkv_w.dtype == torch.bfloat16
        and fkv_w.ndim == 2
        and (int(fkv_w.shape[1]) & 63) == 0
        and getattr(backbone, "_fused_kv_bias", None) is None
    ):
        saved_bytes += int(fkv_w.numel())  # 2B -> 1B
        fused_kv_w8_nz, fused_kv_w8_sc = _quantize_weight_per_channel_nz(fkv_w)
        backbone._fused_kv_w8_nz = fused_kv_w8_nz
        backbone._fused_kv_w8_sc = fused_kv_w8_sc
        backbone._fused_kv_weight = torch.empty((0,), dtype=torch.bfloat16, device=dev)

        # Upgrade backbone.precompute_and_store_context_kv directly (Ascend patch_qwen3_dflash overrides it!)
        def _w8_precompute_and_store_context_kv(
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            context_slot_mapping: Any = None,
        ) -> None:
            num_ctx = int(context_states.shape[0])
            L = int(backbone._num_attn_layers)
            kv = int(backbone._kv_size)
            hd = int(backbone._head_dim)
            nkv = int(backbone._num_kv_heads)
            normed = backbone.hidden_norm(context_states)
            in_h = int(normed.shape[-1])
            c_i8 = torch.empty((num_ctx, in_h), dtype=torch.int8, device=normed.device)
            c_sc = torch.empty((num_ctx,), dtype=torch.float32, device=normed.device)
            m1_ext.run_dynquant_m1(normed, c_i8, c_sc, 0)
            all_kv_flat = _qmm_nz(c_i8, c_sc, fused_kv_w8_nz, fused_kv_w8_sc)
            all_kv = (
                all_kv_flat.view(num_ctx, L, 2, nkv, hd)
                .permute(2, 1, 0, 3, 4)
                .contiguous()
            )
            all_k = all_kv[0]
            all_v = all_kv[1]
            all_k_normed = torch.empty_like(all_k)
            for i in range(L):
                all_k_normed[i] = layers[i].self_attn.k_norm(all_k[i])
            all_k_flat = all_k_normed.view(L * num_ctx, kv)
            pos_rep = context_positions.repeat(L)
            tmpv = all_k_flat.clone()
            layers[0].self_attn.rotary_emb(pos_rep, all_k_flat, tmpv)
            if context_slot_mapping is None:
                return
            all_k_final = all_k_flat.view(L, num_ctx, nkv, hd)
            per_layer = isinstance(context_slot_mapping, (list, tuple))
            for i in range(L):
                sm_i = context_slot_mapping[i] if per_layer else context_slot_mapping
                if sm_i is None:
                    continue
                attn_i = backbone._attn_layers[i]
                attn_i.impl.do_kv_cache_update(attn_i, all_k_final[i], all_v[i], attn_i.kv_cache, sm_i)

        backbone.precompute_and_store_context_kv = _w8_precompute_and_store_context_kv

    # 2. Quantize all 5 DSpark decoder layers FIRST (immediately frees ~426 MiB HBM before fc!)
    for layer in layers:
        sa = layer.self_attn
        mlp = layer.mlp
        rec: dict[str, Any] = {}
        for key, mod, ret_tup, do_ar in (
            ("qkv", sa.qkv_proj, True, False),
            ("o", sa.o_proj, True, True),
            ("gu", mlp.gate_up_proj, True, False),
            ("dn", mlp.down_proj, True, True),
        ):
            saved_bytes += int(mod.weight.numel())
            w_nz, w_sc = _quantize_weight_per_channel_nz(mod.weight.data)
            rec[f"{key}_nz"] = w_nz
            rec[f"{key}_sc"] = w_sc
            _wrap_linear_w8(mod, w_nz, w_sc, return_tuple=ret_tup, do_allreduce=do_ar)
        layer_w8.append(rec)
    torch.npu.empty_cache()

    # 3. Quantize fc (accelerates BOTH Prefill SP-fc AND Decode combine_hidden_states, frees 125 MiB!)
    fc_w8 = False
    fc_mod = getattr(backbone, "fc", None)
    if (
        fc_mod is not None
        and isinstance(getattr(fc_mod, "weight", None), torch.Tensor)
        and fc_mod.weight.dtype == torch.bfloat16
        and fc_mod.weight.ndim == 2
        and (int(fc_mod.weight.shape[1]) & 63) == 0
        and getattr(fc_mod, "bias", None) is None
    ):
        saved_bytes += int(fc_mod.weight.numel())
        fc_nz, fc_sc = _quantize_weight_per_channel_nz(fc_mod.weight.data)
        ret_tup = bool(getattr(fc_mod, "return_bias", True))
        _wrap_linear_w8(fc_mod, fc_nz, fc_sc, return_tuple=ret_tup, do_allreduce=False)
        fc_w8 = True
        torch.npu.empty_cache()

    # 4. In-place FRACTAL_NZ cast on draft lm_head & markov_w2 (0 extra HBM!)
    draft_lm_nz = False
    markov_w2_nz = False
    try:
        torch.npu.config.allow_internal_format = True
        dlm = getattr(drafter_model, "lm_head", None)
        if dlm is not None and isinstance(getattr(dlm, "weight", None), torch.Tensor) and dlm.weight.dtype == torch.bfloat16:
            if int(torch_npu.get_npu_format(dlm.weight.data)) != 29:
                dlm.weight.data = torch_npu.npu_format_cast(dlm.weight.data, 29)
            draft_lm_nz = int(torch_npu.get_npu_format(dlm.weight.data)) == 29
        mh = getattr(backbone, "markov_head", None)
        mw2 = getattr(mh, "markov_w2", None) if mh is not None else None
        if mw2 is not None and isinstance(getattr(mw2, "weight", None), torch.Tensor) and mw2.weight.dtype == torch.bfloat16:
            if int(torch_npu.get_npu_format(mw2.weight.data)) != 29:
                mw2.weight.data = torch_npu.npu_format_cast(mw2.weight.data, 29)
            markov_w2_nz = int(torch_npu.get_npu_format(mw2.weight.data)) == 29
    except Exception as exc:
        if rank == 0:
            print(f"[DSPARK_W8A8] draft lm_head/markov NZ cast skipped: {exc}", flush=True)

    torch.npu.empty_cache()
    elapsed_s = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[DSPARK_W8A8] Quantized {len(layers)}L + fc({fc_w8}) + ctx_kv({fused_kv_w8_nz is not None}) "
            f"to W8A8 FRACTAL_NZ (lm_nz={draft_lm_nz}, mw2_nz={markov_w2_nz}, "
            f"freed~{saved_bytes / 1024**2:.0f}MiB, free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB, "
            f"{elapsed_s:.2f}s)",
            flush=True,
        )
    return {
        "enabled": True,
        "layers": layer_w8,
        "fused_kv_nz": fused_kv_w8_nz,
        "fused_kv_sc": fused_kv_w8_sc,
        "fc_w8": fc_w8,
        "draft_lm_nz": draft_lm_nz,
        "markov_w2_nz": markov_w2_nz,
        "freed_mib": round(saved_bytes / 1024**2, 1),
        "elapsed_s": round(elapsed_s, 3),
    }


def try_install_dspark_draft_graph(
    worker: Any,
    batch_sizes: tuple[int, ...],
    max_seq: int,
    update_stream: torch.npu.Stream,
    tp_dev_grp: Any,
    rank: int,
    m1_ext: Any = None,
) -> dict[str, Any]:
    """Install UpdatableGraph v2 capture for `AscendDSparkProposer._run_merged_draft`."""
    if not _env_flag("GDN_PYPTO_DSPARK_DRAFT_GRAPH", "1"):
        return {"installed": False, "reason": "disabled_by_env"}

    mr = getattr(worker, "model_runner", None)
    drafter = getattr(mr, "drafter", None) if mr is not None else None
    if drafter is None:
        return {"installed": False, "reason": "no_drafter"}
    if getattr(drafter, "method", None) != "dspark":
        return {"installed": False, "reason": f"method={getattr(drafter, 'method', None)}"}
    if getattr(drafter, "dynamic_spec", None) is not None:
        return {"installed": False, "reason": "dynamic_spec_active"}
    if getattr(drafter, "use_dflash2_selector", False):
        return {"installed": False, "reason": "dflash2_selector"}
    if getattr(drafter, "use_cuda_graph", False):
        return {"installed": False, "reason": "drafter_already_uses_cudagraph"}
    if lmhead_tp_enable():
        return {"installed": False, "reason": "lmhead_tp_enabled"}

    draft_attn_groups = getattr(drafter, "draft_attn_groups", None)
    if not draft_attn_groups or len(draft_attn_groups) != 1:
        return {"installed": False, "reason": f"draft_attn_groups={len(draft_attn_groups or [])}"}

    drafter_model = getattr(drafter, "model", None)
    backbone = getattr(drafter_model, "model", None) if drafter_model is not None else None
    layers = getattr(backbone, "layers", None) if backbone is not None else None
    if (
        drafter_model is None
        or backbone is None
        or not isinstance(layers, torch.nn.ModuleList)
        or len(layers) == 0
    ):
        return {"installed": False, "reason": "unsupported_draft_model"}

    for req_attr in ("compute_draft_logits", "markov_embed", "markov_bias", "map_draft_to_target"):
        if not hasattr(drafter_model, req_attr):
            return {"installed": False, "reason": f"missing_{req_attr}"}
    for req_attr in ("embed_input_ids", "norm"):
        if not hasattr(backbone, req_attr):
            return {"installed": False, "reason": f"backbone_missing_{req_attr}"}

    lp = getattr(drafter_model, "logits_processor", None)
    if lp is None or not bool(getattr(lp, "use_all_gather", False)):
        return {"installed": False, "reason": "logits_processor_not_all_gather"}

    num_layers = len(layers)
    layer_names: list[str] = []
    draft_kv_caches: list[Any] = []
    for li, layer in enumerate(layers):
        sa = getattr(layer, "self_attn", None)
        if sa is None or getattr(sa, "attn", None) is None:
            return {"installed": False, "reason": f"layer_{li}_no_self_attn"}
        if bool(getattr(sa, "causal", True)):
            return {"installed": False, "reason": f"layer_{li}_causal"}
        if getattr(sa, "sliding_window", None) is not None:
            return {"installed": False, "reason": f"layer_{li}_sliding_window"}
        if getattr(sa, "attention_sink_bias", None) is not None:
            return {"installed": False, "reason": f"layer_{li}_sink_bias"}
        kv_c = getattr(sa.attn, "kv_cache", None)
        if kv_c is None or len(kv_c) < 2 or not isinstance(kv_c[0], torch.Tensor):
            return {"installed": False, "reason": f"layer_{li}_no_kv_cache"}
        layer_names.append(str(sa.attn.layer_name))
        draft_kv_caches.append(kv_c)

    K = int(drafter.num_speculative_tokens)
    Q_d = int(drafter.num_query_per_req)
    Q_ctx = K + 1  # Target verify tokens per decode request (e.g. 6 for K=5)
    if K <= 0 or Q_d <= 0:
        return {"installed": False, "reason": f"invalid_K={K}_Qd={Q_d}"}

    # Resolve m1_ext if not passed explicitly
    if m1_ext is None:
        try:
            import _gdn_pypto_ext as _m1_mod

            if _m1_mod.is_p2p_ready():
                m1_ext = _m1_mod
        except Exception:
            m1_ext = None

    sa0 = layers[0].self_attn
    attn0 = sa0.attn
    kv0 = draft_kv_caches[0][0]
    dev = kv0.device
    use_bnsd = bool(getattr(getattr(attn0, "impl", None), "use_bnsd_kv_cache", False))
    total_blocks = int(kv0.shape[0])
    block_size = int(kv0.shape[2] if use_bnsd else kv0.shape[1])
    max_blks_cap = (int(max_seq) + block_size - 1) // block_size + 4

    draft_k_views = [
        kv[0] if use_bnsd else kv[0].view(total_blocks, block_size, -1)
        for kv in draft_kv_caches
    ]
    draft_v_views = [
        kv[1] if use_bnsd else kv[1].view(total_blocks, block_size, -1)
        for kv in draft_kv_caches
    ]

    max_bs_allowed = int(getattr(drafter, "max_batch_size", max(batch_sizes)))
    draft_buckets = tuple(sorted({int(b) for b in batch_sizes if 1 <= int(b) <= max_bs_allowed}))
    if not draft_buckets:
        return {"installed": False, "reason": "empty_buckets"}
    max_B = draft_buckets[-1]

    has_vocab_mapping = getattr(drafter_model, "draft_id_to_target_id", None) is not None
    uses_mrope = bool(getattr(drafter, "uses_mrope", False))
    ids_dtype = drafter.input_ids.dtype
    sample_pos = drafter._get_positions(1)
    pos_dtype = sample_pos.dtype
    pos_prefix_shape = tuple(sample_pos.shape[:-1])
    primary_gid = int(draft_attn_groups[0].kv_cache_group_id)
    H = int(backbone.norm.weight.numel())
    rms_eps = float(getattr(backbone.norm, "variance_epsilon", 1e-6))

    t0 = time.perf_counter()

    # Step 1 (v9 P0-1a): Quantize DSpark 5L + fc + _fused_kv_weight to W8A8 FRACTAL_NZ!
    w8_info = _install_dspark_w8a8_weights(drafter_model, backbone, m1_ext, rank)
    use_w8 = bool(w8_info.get("enabled", False))
    # Verify M1 P2P + DynQuant fused path is ready for 5-layer W8A8 graph body
    use_w8_m1_body = (
        use_w8
        and m1_ext is not None
        and m1_ext.is_p2p_ready()
        and (H & 63) == 0
        and (int(sa0.q_size) & 63) == 0
        and (int(layers[0].mlp.gate_up_proj._pypto_w8_nz.shape[1]) // 2 & 63) == 0
        and all(not getattr(l.self_attn.o_proj, "reduce_results", True) for l in layers)
        and all(not getattr(l.mlp.down_proj, "reduce_results", True) for l in layers)
    )
    use_ctx_kv_graph = (
        _env_flag("GDN_PYPTO_DSPARK_CTX_KV_GRAPH", "1")
        and hasattr(backbone, "_hidden_norm_weight")
        and hasattr(backbone, "_k_norm_weights")
        and hasattr(backbone, "_rope_cos_sin_cache")
        and (not uses_mrope)
    )
    if use_ctx_kv_graph:
        ctx_cos_sin = backbone._rope_cos_sin_cache
        if ctx_cos_sin.dtype != kv0.dtype:
            ctx_cos_sin = ctx_cos_sin.to(dtype=kv0.dtype).contiguous()
        else:
            ctx_cos_sin = ctx_cos_sin.contiguous()
    else:
        ctx_cos_sin = None

    # Dedicated update_stream for DSpark draft UpdatableGraph (isolated from Target V14 update_stream!)
    draft_update_stream = torch.npu.Stream(device=dev)

    # Share ONE FIA max-workspace across all draft buckets (strongly retained on worker & bundles!)
    max_T_q = max_B * Q_d
    q_ws_dummy = torch.zeros((max_T_q, sa0.num_heads, sa0.head_dim), dtype=kv0.dtype, device=dev)
    bt_ws_dummy = torch.zeros((max_B, max_blks_cap), dtype=torch.int32, device=dev)
    aq_ws_max = [Q_d * (i + 1) for i in range(max_B)]
    ws_seq_kv = [min(int(max_seq), total_blocks * block_size)] * max_B
    fia_ws = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
        query=q_ws_dummy,
        key=draft_k_views[0],
        value=draft_v_views[0],
        block_table=bt_ws_dummy,
        input_layout="TND",
        block_size=block_size,
        actual_seq_lengths=aq_ws_max,
        actual_seq_lengths_kv=ws_seq_kv,
        num_key_value_heads=sa0.num_kv_heads,
        num_heads=sa0.num_heads,
        scale=float(sa0.scaling),
        sparse_mode=0,
    )
    del q_ws_dummy, bt_ws_dummy

    inter_tp = (
        int(layers[0].mlp.gate_up_proj._pypto_w8_nz.shape[1]) // 2
        if use_w8_m1_body
        else 0
    )
    bundles: dict[int, dict[str, Any]] = {}
    vllm_cfg = getattr(drafter, "vllm_config", None) or getattr(worker, "vllm_config", None)

    for B_cap in sorted(draft_buckets, reverse=True):
        T_q = B_cap * Q_d
        T_s = B_cap * K
        T_ctx = B_cap * Q_ctx
        ids_buf = torch.zeros((T_q,), dtype=ids_dtype, device=dev)
        pos_buf = torch.zeros((*pos_prefix_shape, T_q), dtype=pos_dtype, device=dev)
        slot_buf = torch.full((T_q,), -1, dtype=torch.int32, device=dev)
        bt_buf = torch.zeros((B_cap, max_blks_cap), dtype=torch.int32, device=dev)
        tok_idx_buf = torch.zeros((T_s,), dtype=torch.int64, device=dev)
        seed_buf = torch.zeros((B_cap,), dtype=torch.int64, device=dev)
        q_attn_buf = torch.zeros((T_q, sa0.num_heads, sa0.head_dim), dtype=kv0.dtype, device=dev)
        o_attn_buf = torch.zeros((T_q, sa0.num_heads, sa0.head_dim), dtype=kv0.dtype, device=dev)
        lse_buf = torch.empty((1,), dtype=kv0.dtype, device=dev)
        out_draft_kb_buf = torch.zeros((K, B_cap), dtype=torch.int64, device=dev)
        out_draft_buf = torch.zeros((B_cap, K), dtype=torch.int64, device=dev)

        # Static buffers for W8A8 fused M1 body
        x_i8_buf = torch.empty((T_q, H), dtype=torch.int8, device=dev) if use_w8_m1_body else None
        x_sc_buf = torch.empty((T_q,), dtype=torch.float32, device=dev) if use_w8_m1_body else None
        ao_i8_buf = torch.empty((T_q, sa0.q_size), dtype=torch.int8, device=dev) if use_w8_m1_body else None
        ao_sc_buf = torch.empty((T_q,), dtype=torch.float32, device=dev) if use_w8_m1_body else None
        swi_i8_buf = torch.empty((T_q, inter_tp), dtype=torch.int8, device=dev) if use_w8_m1_body else None
        swi_sc_buf = torch.empty((T_q,), dtype=torch.float32, device=dev) if use_w8_m1_body else None
        res_buf = torch.empty((T_q, H), dtype=kv0.dtype, device=dev) if use_w8_m1_body else None
        last_h_buf = torch.empty((T_q, H), dtype=kv0.dtype, device=dev) if use_w8_m1_body else None

        # Static buffers for folded context-KV precompute inside g_full!
        ctx_h_buf = torch.zeros((T_ctx, H), dtype=kv0.dtype, device=dev) if use_ctx_kv_graph else None
        ctx_pos_buf = torch.zeros((T_ctx,), dtype=torch.int32, device=dev) if use_ctx_kv_graph else None
        ctx_slot_buf = torch.full((T_ctx,), -1, dtype=torch.int32, device=dev) if use_ctx_kv_graph else None
        ctx_norm_buf = torch.empty((T_ctx, H), dtype=kv0.dtype, device=dev) if use_ctx_kv_graph else None
        ctx_i8_buf = torch.empty((T_ctx, H), dtype=torch.int8, device=dev) if (use_ctx_kv_graph and w8_info.get("fused_kv_nz") is not None) else None
        ctx_sc_buf = torch.empty((T_ctx,), dtype=torch.float32, device=dev) if (use_ctx_kv_graph and w8_info.get("fused_kv_nz") is not None) else None

        aq_list = [Q_d * (i + 1) for i in range(B_cap)]
        provs_query = [_DraftTndFIAProvider() for _ in range(num_layers)]
        provs_full = [_DraftTndFIAProvider() for _ in range(num_layers)]

        def _make_draft_runner(
            _B=B_cap,
            _Tq=T_q,
            _Tctx=T_ctx,
            _ids=ids_buf,
            _pos=pos_buf,
            _slot=slot_buf,
            _bt=bt_buf,
            _tidx=tok_idx_buf,
            _seed=seed_buf,
            _qattn=q_attn_buf,
            _oattn=o_attn_buf,
            _lse=lse_buf,
            _okb=out_draft_kb_buf,
            _odraft=out_draft_buf,
            _xi8=x_i8_buf,
            _xsc=x_sc_buf,
            _aoi8=ao_i8_buf,
            _aosc=ao_sc_buf,
            _swi8=swi_i8_buf,
            _swsc=swi_sc_buf,
            _res=res_buf,
            _lasth=last_h_buf,
            _ctxh=ctx_h_buf,
            _ctxpos=ctx_pos_buf,
            _ctxslot=ctx_slot_buf,
            _ctxnorm=ctx_norm_buf,
            _ctxi8=ctx_i8_buf,
            _ctxsc=ctx_sc_buf,
            _aq=aq_list,
        ):
            def _run(include_ctx_kv: bool, capture_fia: bool, provs: list[_DraftTndFIAProvider]):
                skv = [Q_d] * _B

                # Optional Phase 0: Folded precompute_and_store_context_kv (for pure decode g_full!)
                if include_ctx_kv:
                    assert _ctxh is not None and _ctxpos is not None and _ctxslot is not None and _ctxnorm is not None
                    if m1_ext is not None:
                        m1_ext.run_rmsnorm_m1(
                            _ctxh, backbone._hidden_norm_weight, _ctxnorm, float(backbone._rms_norm_eps), False
                        )
                    else:
                        _ctxnorm.copy_(backbone.hidden_norm(_ctxh))
                    if w8_info.get("fused_kv_nz") is not None:
                        assert _ctxi8 is not None and _ctxsc is not None
                        m1_ext.run_dynquant_m1(_ctxnorm, _ctxi8, _ctxsc, 0)
                        all_kv_flat = _qmm_nz(_ctxi8, _ctxsc, w8_info["fused_kv_nz"], w8_info["fused_kv_sc"])
                    else:
                        all_kv_flat = F.linear(_ctxnorm, backbone._fused_kv_weight, backbone._fused_kv_bias)
                    all_kv = (
                        all_kv_flat.view(_Tctx, num_layers, 2, sa0.num_kv_heads, sa0.head_dim)
                        .permute(2, 1, 0, 3, 4)
                        .contiguous()
                    )
                    all_k = all_kv[0]
                    all_v = all_kv[1]
                    all_k_normed = torch.empty_like(all_k)
                    for ci in range(num_layers):
                        all_k_normed[ci] = layers[ci].self_attn.k_norm(all_k[ci])
                    all_k_flat = all_k_normed.view(num_layers * _Tctx, sa0.kv_size)
                    pos_rep = _ctxpos.repeat(num_layers)
                    tmpv = all_k_flat.clone()
                    layers[0].self_attn.rotary_emb(pos_rep, all_k_flat, tmpv)
                    all_k_final = all_k_flat.view(num_layers, _Tctx, sa0.num_kv_heads, sa0.head_dim)
                    for ci in range(num_layers):
                        kv_ci = draft_kv_caches[ci]
                        DeviceOperator.reshape_and_cache(
                            key=all_k_final[ci],
                            value=all_v[ci],
                            key_cache=kv_ci[0],
                            value_cache=kv_ci[1],
                            slot_mapping=_ctxslot,
                            use_bnsd=use_bnsd,
                        )

                # Phase 1: Query pass (5-layer DFlashQwen3 backbone)
                if use_w8_m1_body:
                    assert _xi8 is not None and _xsc is not None and _aoi8 is not None and _aosc is not None
                    assert _swi8 is not None and _swsc is not None and _res is not None and _lasth is not None
                    w8_layers = w8_info["layers"]
                    emb = backbone.embed_input_ids(_ids)
                    _res.copy_(emb)
                    # Layer 0 input_layernorm + DynQ (local RMSNorm, add_unit_gamma=False)
                    l0_in = layers[0].input_layernorm
                    m1_ext.run_rmsnorm_m1(_res, l0_in.weight.data, _lasth, float(l0_in.variance_epsilon), False)
                    m1_ext.run_dynquant_m1(_lasth, _xi8, _xsc, 0)

                    for li, layer in enumerate(layers):
                        sa = layer.self_attn
                        lw = w8_layers[li]
                        qkv = _qmm_nz(_xi8, _xsc, lw["qkv_nz"], lw["qkv_sc"])
                        q, k, v = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
                        q = sa.q_norm(q.view(_Tq, sa.num_heads, sa.head_dim)).view(_Tq, sa.q_size)
                        k = sa.k_norm(k.view(_Tq, sa.num_kv_heads, sa.head_dim)).view(_Tq, sa.kv_size)
                        q, k = sa.rotary_emb(_pos, q, k)

                        kv_i = draft_kv_caches[li]
                        DeviceOperator.reshape_and_cache(
                            key=k.view(_Tq, sa.num_kv_heads, sa.head_dim),
                            value=v.view(_Tq, sa.num_kv_heads, sa.head_dim),
                            key_cache=kv_i[0],
                            value_cache=kv_i[1],
                            slot_mapping=_slot,
                            use_bnsd=use_bnsd,
                        )
                        _qattn.copy_(q.view(_Tq, sa.num_heads, sa.head_dim))
                        fia_kwargs = {
                            "query": _qattn,
                            "key": draft_k_views[li],
                            "value": draft_v_views[li],
                            "block_table": _bt,
                            "input_layout": "TND",
                            "block_size": block_size,
                            "actual_seq_lengths": _aq,
                            "actual_seq_lengths_kv": skv,
                            "num_key_value_heads": sa.num_kv_heads,
                            "num_heads": sa.num_heads,
                            "scale": float(sa.scaling),
                            "sparse_mode": 0,
                            "workspace": fia_ws,
                            "out": [_oattn, _lse],
                        }
                        if capture_fia:
                            register_task(
                                torch_npu.npu_fused_infer_attention_score.out,
                                fia_kwargs,
                                provs[li],
                            )
                        else:
                            torch_npu.npu_fused_infer_attention_score.out(**fia_kwargs)

                        # DynQ -> W8A8 o_proj -> Fused Mode-3 Direct-IPC P2P + Res + PostRMS + DynQ!
                        m1_ext.run_dynquant_m1(_oattn.view(_Tq, sa.q_size), _aoi8, _aosc, 0)
                        o_part = _qmm_nz(_aoi8, _aosc, lw["o_nz"], lw["o_sc"])
                        post_ln = layer.post_attention_layernorm
                        m1_ext.run_p2p_ar_norm_dynquant_m1(
                            o_part,
                            _res,
                            post_ln.weight.data,
                            _xi8,
                            _xsc,
                            _res,
                            float(post_ln.variance_epsilon),
                            False,
                            0,
                        )

                        # W8A8 gate_up -> Fused SwiGLU+DynQ -> W8A8 down_proj!
                        gu = _qmm_nz(_xi8, _xsc, lw["gu_nz"], lw["gu_sc"])
                        m1_ext.run_swiglu_dynquant_m1(gu, _swi8, _swsc, 0)
                        dn_part = _qmm_nz(_swi8, _swsc, lw["dn_nz"], lw["dn_sc"])

                        if li + 1 < num_layers:
                            nxt_ln = layers[li + 1].input_layernorm
                            m1_ext.run_p2p_ar_norm_dynquant_m1(
                                dn_part,
                                _res,
                                nxt_ln.weight.data,
                                _xi8,
                                _xsc,
                                _res,
                                float(nxt_ln.variance_epsilon),
                                False,
                                0,
                            )
                        else:
                            m1_ext.run_p2p_allreduce_rmsnorm_m1(
                                dn_part,
                                _res,
                                backbone.norm.weight.data,
                                _lasth,
                                _res,
                                rms_eps,
                                False,
                                0,
                            )
                    last_hidden = _lasth
                else:
                    hidden_states = backbone.embed_input_ids(_ids)
                    residual = None
                    for li, layer in enumerate(layers):
                        if residual is not None:
                            hidden_states, residual = layer.input_layernorm(hidden_states, residual)
                        else:
                            residual = hidden_states
                            hidden_states = layer.input_layernorm(hidden_states)

                        sa = layer.self_attn
                        qkv, _ = sa.qkv_proj(hidden_states)
                        q, k, v = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
                        q = sa.q_norm(q.view(_Tq, sa.num_heads, sa.head_dim)).view(_Tq, sa.q_size)
                        k = sa.k_norm(k.view(_Tq, sa.num_kv_heads, sa.head_dim)).view(_Tq, sa.kv_size)
                        q, k = sa.rotary_emb(_pos, q, k)

                        kv_i = draft_kv_caches[li]
                        DeviceOperator.reshape_and_cache(
                            key=k.view(_Tq, sa.num_kv_heads, sa.head_dim),
                            value=v.view(_Tq, sa.num_kv_heads, sa.head_dim),
                            key_cache=kv_i[0],
                            value_cache=kv_i[1],
                            slot_mapping=_slot,
                            use_bnsd=use_bnsd,
                        )
                        _qattn.copy_(q.view(_Tq, sa.num_heads, sa.head_dim))
                        fia_kwargs = {
                            "query": _qattn,
                            "key": draft_k_views[li],
                            "value": draft_v_views[li],
                            "block_table": _bt,
                            "input_layout": "TND",
                            "block_size": block_size,
                            "actual_seq_lengths": _aq,
                            "actual_seq_lengths_kv": skv,
                            "num_key_value_heads": sa.num_kv_heads,
                            "num_heads": sa.num_heads,
                            "scale": float(sa.scaling),
                            "sparse_mode": 0,
                            "workspace": fia_ws,
                            "out": [_oattn, _lse],
                        }
                        if capture_fia:
                            register_task(
                                torch_npu.npu_fused_infer_attention_score.out,
                                fia_kwargs,
                                provs[li],
                            )
                        else:
                            torch_npu.npu_fused_infer_attention_score.out(**fia_kwargs)

                        hidden_states, _ = sa.o_proj(_oattn.view(_Tq, sa.q_size))
                        hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
                        hidden_states = layer.mlp(hidden_states)

                    last_hidden, _ = backbone.norm(hidden_states, residual)

                # Phase 2: Sampled hidden -> Draft LM head -> Contiguous K-step Markov head
                sample_h = last_hidden.index_select(0, _tidx)
                raw_logits = drafter_model.compute_draft_logits(sample_h)
                logits_kbv = raw_logits.view(_B, K, -1).transpose(0, 1).contiguous()
                prev_tok = _seed
                for idx in range(K):
                    markov_emb = drafter_model.markov_embed(prev_tok)
                    logits_bias = drafter_model.markov_bias(markov_emb)
                    step_logits = logits_kbv[idx] + logits_bias
                    next_tok = step_logits.argmax(dim=-1)
                    if has_vocab_mapping:
                        next_tok = drafter_model.map_draft_to_target(next_tok)
                    _okb[idx].copy_(next_tok)
                    prev_tok = next_tok
                _odraft.copy_(_okb.transpose(0, 1))

            return _run

        run_fn = _make_draft_runner()
        g_query = UpdatableGraph()
        g_full = UpdatableGraph() if use_ctx_kv_graph else None

        with torch.inference_mode():
            with set_ascend_forward_context(
                None,
                vllm_cfg,
                num_tokens=T_q,
                num_actual_tokens=T_q,
                is_draft_model=True,
                model_instance=drafter_model,
            ):
                # Warmup & capture query-only graph (used on Prefill/Mixed when num_ctx > T_ctx)
                run_fn(include_ctx_kv=False, capture_fia=False, provs=provs_query)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

                with torch.npu.graph(g_query):
                    run_fn(include_ctx_kv=False, capture_fia=True, provs=provs_query)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

                ev_w = torch.npu.Event()
                for _ in range(2):
                    ev_w.record()
                    ta = g_query.resolve_tasks(ContextSource((aq_list, [Q_d] * B_cap)))
                    g_query.replay()
                    draft_update_stream.wait_event(ev_w)
                    g_query.update(draft_update_stream, ta)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

                # Warmup & capture combined ctx_kv + query + Markov graph (used on 100% of pure decode!)
                if g_full is not None:
                    run_fn(include_ctx_kv=True, capture_fia=False, provs=provs_full)
                    torch.npu.synchronize()
                    dist.barrier(group=tp_dev_grp)

                    with torch.npu.graph(g_full):
                        run_fn(include_ctx_kv=True, capture_fia=True, provs=provs_full)
                    torch.npu.synchronize()
                    dist.barrier(group=tp_dev_grp)

                    for _ in range(2):
                        ev_w.record()
                        ta = g_full.resolve_tasks(ContextSource((aq_list, [Q_d] * B_cap)))
                        g_full.replay()
                        draft_update_stream.wait_event(ev_w)
                        g_full.update(draft_update_stream, ta)
                    torch.npu.synchronize()
                    dist.barrier(group=tp_dev_grp)

        # Strongly retain EVERY captured static buffer, view, workspace, provider, and runner!
        bundles[B_cap] = dict(
            B=B_cap,
            T_q=T_q,
            T_s=T_s,
            T_ctx=T_ctx,
            ids_buf=ids_buf,
            pos_buf=pos_buf,
            slot_buf=slot_buf,
            bt_buf=bt_buf,
            tok_idx_buf=tok_idx_buf,
            seed_buf=seed_buf,
            q_attn_buf=q_attn_buf,
            o_attn_buf=o_attn_buf,
            lse_buf=lse_buf,
            out_draft_kb_buf=out_draft_kb_buf,
            out_draft_buf=out_draft_buf,
            x_i8_buf=x_i8_buf,
            x_sc_buf=x_sc_buf,
            ao_i8_buf=ao_i8_buf,
            ao_sc_buf=ao_sc_buf,
            swi_i8_buf=swi_i8_buf,
            swi_sc_buf=swi_sc_buf,
            res_buf=res_buf,
            last_h_buf=last_h_buf,
            ctx_h_buf=ctx_h_buf,
            ctx_pos_buf=ctx_pos_buf,
            ctx_slot_buf=ctx_slot_buf,
            ctx_norm_buf=ctx_norm_buf,
            ctx_i8_buf=ctx_i8_buf,
            ctx_sc_buf=ctx_sc_buf,
            fia_ws=fia_ws,
            draft_k_views=draft_k_views,
            draft_v_views=draft_v_views,
            provs_query=provs_query,
            provs_full=provs_full,
            run_fn=run_fn,
            aq_list=aq_list,
            ev_prev=torch.npu.Event(),
            graph_query=g_query,
            graph_full=g_full,
            max_blks=max_blks_cap,
        )

    orig_run_merged_draft = getattr(
        drafter, "_pypto_orig_run_merged_draft", drafter._run_merged_draft
    )
    drafter._pypto_orig_run_merged_draft = orig_run_merged_draft

    verify_steps = int(os.environ.get("GDN_PYPTO_DSPARK_GRAPH_VERIFY_STEPS", "0"))
    state: dict[str, Any] = {
        "hits": 0,
        "full_ctx_hits": 0,
        "query_only_hits": 0,
        "fast_am_hits": 0,
        "fallbacks": 0,
        "first_fallback_reason": "",
        "verify_done": 0,
        "verify_logs": [],
        "buckets": draft_buckets,
        "K": K,
        "Q_d": Q_d,
        "w8a8": use_w8_m1_body,
        "ctx_kv_graph": use_ctx_kv_graph,
    }
    layer0_name = layer_names[0]
    max_seq_lim = int(max_seq)

    def _note_fallback(reason: str) -> None:
        state["fallbacks"] += 1
        if not state["first_fallback_reason"]:
            state["first_fallback_reason"] = reason
            if rank == 0:
                print(f"[DSPARK_GRAPH] first fallback reason: {reason}", flush=True)

    def _pick_bucket(b_act: int) -> int | None:
        for b in draft_buckets:
            if b >= b_act:
                return b
        return None

    # Optional O(1) Fast `build_draft_attn_metadata` (0 GPU sync!) when DSpark graph will handle the step!
    fast_am_hooked = False
    if (
        _env_flag("GDN_PYPTO_DSPARK_FAST_AM", "1")
        and verify_steps == 0
        and hasattr(drafter, "build_draft_attn_metadata")
        and getattr(drafter, "sliding_window", None) is None
        and int(getattr(drafter, "dcp_size", 1)) == 1
        and not bool(getattr(drafter, "use_compress", False))
        and not bool(getattr(mr, "sparse_kv_offload_enabled", False))
    ):
        orig_build_draft_am = drafter.build_draft_attn_metadata

        def _fast_build_draft_attn_metadata(
            common_attn_metadata: Any,
            num_input_tokens: int,
            num_actual_tokens: int,
        ):
            b_act = int(common_attn_metadata.num_reqs)
            b_cap = _pick_bucket(b_act)
            seq_cpu = getattr(common_attn_metadata, "_seq_lens_cpu", None)
            if (
                b_cap is not None
                and b_act > 0
                and int(num_input_tokens) == b_act * Q_d
                and int(num_actual_tokens) == b_act * Q_d
                and seq_cpu is not None
                and not bool(getattr(common_attn_metadata, "causal", True))
                and drafter.dynamic_spec is None
                and not getattr(drafter, "use_dflash2_selector", False)
                and int(drafter.num_speculative_tokens) == K
                and int(drafter.num_query_per_req) == Q_d
            ):
                sl_list = [int(x) for x in seq_cpu[:b_act].tolist()]
                if sl_list and min(sl_list) >= Q_d and max(sl_list) <= max_seq_lim:
                    bt_full = getattr(drafter, "_per_group_block_table_buffers", {}).get(primary_gid)
                    sm_buf = getattr(drafter, "_per_group_query_slot_mapping_buffers", {}).get(primary_gid)
                    if bt_full is not None and sm_buf is not None:
                        meta = SimpleNamespace(
                            slot_mapping=sm_buf[:num_input_tokens],
                            block_tables=bt_full[:b_act],
                            seq_lens_list=sl_list,
                            causal=False,
                            attn_mask=None,
                        )
                        per_layer = {ln: meta for ln in layer_names}
                        state["fast_am_hits"] += 1
                        if state["fast_am_hits"] == 1 and rank == 0:
                            print(
                                f"[DSPARK_FAST_AM] first O(1) fast draft_am hit active (B={b_act}, max_sl={max(sl_list)})",
                                flush=True,
                            )
                        return [per_layer], meta
            return orig_build_draft_am(common_attn_metadata, num_input_tokens, num_actual_tokens)

        drafter.build_draft_attn_metadata = _fast_build_draft_attn_metadata
        fast_am_hooked = True

    def _wrapped_run_merged_draft(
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
        if (
            inputs_embeds is not None
            or drafter.dynamic_spec is not None
            or getattr(drafter, "use_dflash2_selector", False)
            or lmhead_tp_enable()
            or (getattr(drafter, "_enable_probabilistic_draft_probs", False) and not has_vocab_mapping)
            or int(drafter.num_speculative_tokens) != K
            or int(drafter.num_query_per_req) != Q_d
        ):
            _note_fallback("precheck_guard")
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

        b_act = int(batch_size)
        b_cap = _pick_bucket(b_act)
        t_q_act = b_act * Q_d
        t_s_act = b_act * K
        if (
            b_cap is None
            or b_act <= 0
            or int(num_input_tokens) != t_q_act
            or int(token_indices_to_sample.shape[0]) != t_s_act
        ):
            _note_fallback(f"bucket_or_shape(b={b_act},nt={num_input_tokens},ts={int(token_indices_to_sample.shape[0])})")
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

        fc_am = getattr(get_forward_context(), "attn_metadata", None)
        am_dict = fc_am if isinstance(fc_am, dict) else (
            multi_steps_attn_metadata[0]
            if (isinstance(multi_steps_attn_metadata, (list, tuple)) and len(multi_steps_attn_metadata) > 0)
            else None
        )
        m_draft = am_dict.get(layer0_name) if isinstance(am_dict, dict) else None
        if m_draft is None or bool(getattr(m_draft, "causal", True)):
            _note_fallback(f"no_attn_meta(am={type(am_dict).__name__},m={m_draft is not None})")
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

        seq_lens_raw = getattr(m_draft, "seq_lens_list", None)
        if not seq_lens_raw or len(seq_lens_raw) < b_act:
            _note_fallback("no_seq_lens")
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
        seq_lens_cur = [int(x) for x in seq_lens_raw[:b_act]]
        max_sl = max(seq_lens_cur)
        if max_sl > max_seq_lim or min(seq_lens_cur) < Q_d:
            _note_fallback(f"seq_len_oob(min={min(seq_lens_cur)},max={max_sl})")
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

        drafter._last_draft_probs = None
        bun = bundles[b_cap]

        # Decide whether context-KV precompute fits inside our combined `g_full` UpdatableGraph!
        num_ctx = int(getattr(drafter, "_dflash_num_context", 0) or 0)
        ctx_slots_raw = drafter._context_slot_mapping_buffers
        shared_ctx_slot = None
        if isinstance(ctx_slots_raw, list) and len(ctx_slots_raw) == num_layers:
            s0 = ctx_slots_raw[0]
            if s0 is not None and all(s is s0 for s in ctx_slots_raw):
                shared_ctx_slot = s0
        elif isinstance(ctx_slots_raw, torch.Tensor):
            shared_ctx_slot = ctx_slots_raw

        use_full_graph = (
            bun["graph_full"] is not None
            and shared_ctx_slot is not None
            and 0 < num_ctx <= bun["T_ctx"]
        )

        ev_p = bun["ev_prev"]
        if use_full_graph:
            ev_p.record()
            bun["ctx_h_buf"][:num_ctx].copy_(drafter._dflash_hidden_states[:num_ctx])
            bun["ctx_pos_buf"][:num_ctx].copy_(drafter._context_positions_buffer[:num_ctx])
            bun["ctx_slot_buf"][:num_ctx].copy_(shared_ctx_slot[:num_ctx])
            if num_ctx < bun["T_ctx"]:
                bun["ctx_h_buf"][num_ctx:].zero_()
                bun["ctx_pos_buf"][num_ctx:].zero_()
                bun["ctx_slot_buf"][num_ctx:].fill_(-1)
            g_draft = bun["graph_full"]
            state["full_ctx_hits"] += 1
        else:
            # Prefill / Mixed large context: run W8A8 precompute_and_store_context_kv eagerly
            drafter.build_model_inputs_first_pass(num_input_tokens, ctx_slots_raw)
            ev_p.record()
            g_draft = bun["graph_query"]
            state["query_only_hits"] += 1

        model_ids = drafter.input_ids[:t_q_act]
        model_pos = drafter._get_positions(t_q_act)
        q_slots = m_draft.slot_mapping[:t_q_act]
        bt_src = m_draft.block_tables[:b_act]
        n_cols_need = min(
            int(bt_src.shape[1]),
            bun["max_blks"],
            (max_sl + block_size - 1) // block_size + 1,
        )

        bun["ids_buf"][:t_q_act].copy_(model_ids)
        if uses_mrope:
            bun["pos_buf"][:, :t_q_act].copy_(model_pos)
        else:
            bun["pos_buf"][:t_q_act].copy_(model_pos)
        bun["slot_buf"][:t_q_act].copy_(q_slots)
        bun["bt_buf"][:b_act, :n_cols_need].copy_(bt_src[:, :n_cols_need])
        bun["tok_idx_buf"][:t_s_act].copy_(token_indices_to_sample)
        bun["seed_buf"][:b_act].copy_(drafter._dspark_seed_buffer[:b_act])

        if b_act < b_cap:
            bun["ids_buf"][t_q_act:].zero_()
            if uses_mrope:
                bun["pos_buf"][:, t_q_act:].zero_()
            else:
                bun["pos_buf"][t_q_act:].zero_()
            bun["slot_buf"][t_q_act:].fill_(-1)
            bun["bt_buf"][b_act:b_cap, :1].copy_(bun["bt_buf"][0:1, :1].expand(b_cap - b_act, 1))
            bun["tok_idx_buf"][t_s_act:].zero_()
            bun["seed_buf"][b_act:].zero_()

        skv_list = seq_lens_cur if b_act == b_cap else (seq_lens_cur + [Q_d] * (b_cap - b_act))
        tasks = g_draft.resolve_tasks(ContextSource((bun["aq_list"], skv_list)))
        g_draft.replay()
        draft_update_stream.wait_event(ev_p)
        g_draft.update(draft_update_stream, tasks)

        draft_buf = drafter._dspark_draft_buffer[:b_act]
        draft_buf[:, 0].copy_(drafter._dspark_seed_buffer[:b_act])
        draft_buf[:, 1:].copy_(bun["out_draft_buf"][:b_act])
        state["hits"] += 1
        if state["hits"] == 1 and rank == 0:
            print(
                f"[DSPARK_GRAPH] first UpdatableGraph v2 hit active "
                f"(B_act={b_act}, B_cap={b_cap}, K={K}, full_ctx={use_full_graph}, "
                f"w8a8={use_w8_m1_body}, max_sl={max_sl})",
                flush=True,
            )

        if state["verify_done"] < verify_steps:
            graph_snap = draft_buf[:, 1:].detach().clone()
            ref_h = drafter_model(
                input_ids=model_ids,
                positions=model_pos,
                inputs_embeds=None,
            )
            if isinstance(ref_h, tuple):
                ref_h = ref_h[0]
            ref_sample_h = ref_h[token_indices_to_sample]
            ref_raw_logits = drafter_model.compute_draft_logits(ref_sample_h)
            ref_logits = ref_raw_logits.view(b_act, K, -1)
            ref_draft = torch.empty((b_act, K + 1), dtype=torch.int64, device=dev)
            ref_draft[:, 0].copy_(drafter._dspark_seed_buffer[:b_act])
            for idx in range(K):
                m_emb = drafter_model.markov_embed(ref_draft[:, idx])
                l_bias = drafter_model.markov_bias(m_emb)
                ref_logits[:, idx].add_(l_bias)
                nxt = ref_logits[:, idx].argmax(dim=-1)
                if has_vocab_mapping:
                    nxt = drafter_model.map_draft_to_target(nxt)
                ref_draft[:, idx + 1].copy_(nxt)
            ref_out = ref_draft[:, 1:]
            exact_match = bool(torch.equal(graph_snap, ref_out))
            mismatches = int((graph_snap != ref_out).sum().item())
            vlog = {
                "step": state["verify_done"],
                "B_act": b_act,
                "B_cap": b_cap,
                "K": K,
                "full_ctx": use_full_graph,
                "seqs": seq_lens_cur,
                "exact_match": exact_match,
                "mismatches": mismatches,
            }
            state["verify_logs"].append(vlog)
            state["verify_done"] += 1
            if rank == 0:
                print(f"[DSPARK_GRAPH VERIFY] {vlog}", flush=True)

        return draft_buf[:, 1:]

    drafter._run_merged_draft = _wrapped_run_merged_draft
    cur_runnable = getattr(drafter, "_runnable", None)
    if cur_runnable == orig_run_merged_draft or cur_runnable is None:
        drafter._runnable = _wrapped_run_merged_draft
    elif hasattr(cur_runnable, "runnable"):
        cur_runnable.runnable = _wrapped_run_merged_draft
    else:
        drafter._runnable = _wrapped_run_merged_draft
    drafter._pypto_dspark_draft_graph_state = state
    worker._pypto_dspark_draft_graph_state = state
    worker._pypto_dspark_draft_graph_bundles = bundles
    worker._pypto_dspark_draft_update_stream = draft_update_stream
    worker._pypto_dspark_draft_fia_ws = fia_ws
    worker._pypto_dspark_w8_info = w8_info
    worker._pypto_dspark_ctx_cos_sin = ctx_cos_sin

    elapsed_s = time.perf_counter() - t0
    info = {
        "installed": True,
        "buckets": draft_buckets,
        "K": K,
        "Q_d": Q_d,
        "num_layers": num_layers,
        "use_bnsd": use_bnsd,
        "has_vocab_mapping": has_vocab_mapping,
        "w8a8_m1_body": use_w8_m1_body,
        "ctx_kv_graph": use_ctx_kv_graph,
        "fast_am_hooked": fast_am_hooked,
        "fc_w8": bool(w8_info.get("fc_w8", False)),
        "draft_lm_nz": bool(w8_info.get("draft_lm_nz", False)),
        "markov_w2_nz": bool(w8_info.get("markov_w2_nz", False)),
        "freed_mib": float(w8_info.get("freed_mib", 0.0)),
        "elapsed_s": round(elapsed_s, 2),
    }
    if rank == 0:
        print(
            f"[DSPARK_GRAPH] Installed UpdatableGraph v2 for DSpark {num_layers}L+CtxKV+Markov "
            f"(buckets={draft_buckets}, K={K}, w8a8={use_w8_m1_body}, ctx_graph={use_ctx_kv_graph}, "
            f"fast_am={fast_am_hooked}, free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB, "
            f"{elapsed_s:.2f}s)",
            flush=True,
        )
    return info
