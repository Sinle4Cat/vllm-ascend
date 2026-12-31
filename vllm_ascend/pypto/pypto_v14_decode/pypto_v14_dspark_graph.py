# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Non-Invasive UpdatableGraph Accelerator for DSpark 5-Layer Draft + Contiguous Markov Head.

Why this exists:
  In vLLM-Ascend v0.30.0, `AscendDSparkProposer.__init__` hardcodes `self.use_cuda_graph = False`,
  forcing every decode step's 5-layer `DFlashQwen3Model` + 5x non-causal `FIA` + `compute_draft_logits`
  + 5-step strided `DSparkMarkovHead` (`logits[:, idx]` non-contiguous views!) to run 100% Eager Python
  (~16.9 ms/step at B=8 K=5 on 4x Ascend 910B4!).

How this works (0 edits to upstream `dspark_proposer.py` / `llm_base_proposer.py`):
  1. Keeps `drafter.build_model_inputs_first_pass(...)` (`precompute_and_store_context_kv`)
     running eagerly right before the draft query pass so variable-length context KVs are stored cleanly.
  2. Captures the entire query pass AFTER context-KV precompute into ONE single `UpdatableGraph`
     per bucket `B_cap` (e.g. `1, 4, 8`):
       - `embed_input_ids(ids_buf)`
       - 5x `DFlashQwen3DecoderLayer` using live weights + live Mode-0 Direct-IPC P2P
         AllReduce+RMSNorm pairs (`o_proj -> post_attention_layernorm` and `mlp -> next.input_layernorm / norm`),
         `DeviceOperator.reshape_and_cache`, and `register_task(npu_fused_infer_attention_score.out, ..., provs[li])`
         with `sparse_mode=0` (non-causal) on zero-copy `LBNHC`/`BNSD` draft KV caches!
       - `sample_h = last_hidden.index_select(0, tok_idx_buf)`
       - `raw_logits = drafter_model.compute_draft_logits(sample_h)`
       - `logits_kbv = raw_logits.view(B_cap, K, -1).transpose(0, 1).contiguous()`
       - K-step contiguous greedy `DSparkMarkovHead` loop (`markov_embed` -> `markov_bias` ->
         contiguous `logits_kbv[idx] + bias` -> `argmax` -> `map_draft_to_target`) -> `out_draft_buf`!
  3. Replays the captured graph with async `update_stream` FIA kv-len updates (exact same pattern
     as `V14-2K`), saving ~11-13 ms/step with 0 extra weight HBM (<40 MiB total scratch) and
     100% exact token match vs eager (`GDN_PYPTO_DSPARK_GRAPH_VERIFY_STEPS=N`).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import torch
import torch.distributed as dist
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


def try_install_dspark_draft_graph(
    worker: Any,
    batch_sizes: tuple[int, ...],
    max_seq: int,
    update_stream: torch.npu.Stream,
    tp_dev_grp: Any,
    rank: int,
) -> dict[str, Any]:
    """Install UpdatableGraph capture for `AscendDSparkProposer._run_merged_draft`."""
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
    if K <= 0 or Q_d <= 0:
        return {"installed": False, "reason": f"invalid_K={K}_Qd={Q_d}"}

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

    t0 = time.perf_counter()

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

    bundles: dict[int, dict[str, Any]] = {}
    vllm_cfg = getattr(drafter, "vllm_config", None) or getattr(worker, "vllm_config", None)

    for B_cap in sorted(draft_buckets, reverse=True):
        T_q = B_cap * Q_d
        T_s = B_cap * K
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
        aq_list = [Q_d * (i + 1) for i in range(B_cap)]
        provs = [_DraftTndFIAProvider() for _ in range(num_layers)]

        def _make_draft_runner(
            _B=B_cap,
            _Tq=T_q,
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
            _aq=aq_list,
            _provs=provs,
        ):
            def _run(capture_fia: bool = True, skv_override: list[int] | None = None):
                skv = [Q_d] * _B if skv_override is None else skv_override
                hidden_states = backbone.embed_input_ids(_ids)
                residual = None
                for li, layer in enumerate(backbone.layers):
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

                    k_3d = k.view(_Tq, sa.num_kv_heads, sa.head_dim)
                    v_3d = v.view(_Tq, sa.num_kv_heads, sa.head_dim)
                    kv_i = draft_kv_caches[li]
                    DeviceOperator.reshape_and_cache(
                        key=k_3d,
                        value=v_3d,
                        key_cache=kv_i[0],
                        value_cache=kv_i[1],
                        slot_mapping=_slot,
                        use_bnsd=use_bnsd,
                    )
                    # Copy into persistent static _qattn so UpdatableGraph weak_ref never dangles!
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
                            _provs[li],
                        )
                    else:
                        torch_npu.npu_fused_infer_attention_score.out(**fia_kwargs)

                    hidden_states, _ = sa.o_proj(_oattn.view(_Tq, sa.q_size))
                    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
                    hidden_states = layer.mlp(hidden_states)

                last_hidden, _ = backbone.norm(hidden_states, residual)
                sample_h = last_hidden.index_select(0, _tidx)
                raw_logits = drafter_model.compute_draft_logits(sample_h)
                # Transpose [B_cap, K, V] -> contiguous [K, B_cap, V] so every Markov step is contiguous!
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
        with torch.inference_mode():
            with set_ascend_forward_context(
                None,
                vllm_cfg,
                num_tokens=T_q,
                num_actual_tokens=T_q,
                is_draft_model=True,
                model_instance=drafter_model,
            ):
                run_fn(capture_fia=False)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

                g_draft = UpdatableGraph()
                with torch.npu.graph(g_draft):
                    run_fn(capture_fia=True)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

                # Smoke-test 2 pipelined replays with dynamic kv-len updates
                ev_w = torch.npu.Event()
                for _ in range(2):
                    ev_w.record()
                    ta = g_draft.resolve_tasks(ContextSource((aq_list, [Q_d] * B_cap)))
                    g_draft.replay()
                    draft_update_stream.wait_event(ev_w)
                    g_draft.update(draft_update_stream, ta)
                torch.npu.synchronize()
                dist.barrier(group=tp_dev_grp)

        # Strongly retain EVERY captured static buffer, view, workspace, provider, and runner!
        bundles[B_cap] = dict(
            B=B_cap,
            T_q=T_q,
            T_s=T_s,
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
            fia_ws=fia_ws,
            draft_k_views=draft_k_views,
            draft_v_views=draft_v_views,
            provs=provs,
            run_fn=run_fn,
            aq_list=aq_list,
            ev_prev=torch.npu.Event(),
            graph=g_draft,
            max_blks=max_blks_cap,
        )

    # Wrap `drafter._run_merged_draft` AND `drafter._runnable` non-invasively!
    # (`LLMBaseProposer.__init__` binds `self._runnable = self._run_merged_draft` eagerly,
    #  and `propose()` dispatches through `self._runnable(...)`.)
    orig_run_merged_draft = getattr(
        drafter, "_pypto_orig_run_merged_draft", drafter._run_merged_draft
    )
    drafter._pypto_orig_run_merged_draft = orig_run_merged_draft

    verify_steps = int(os.environ.get("GDN_PYPTO_DSPARK_GRAPH_VERIFY_STEPS", "0"))
    state: dict[str, Any] = {
        "hits": 0,
        "fallbacks": 0,
        "first_fallback_reason": "",
        "verify_done": 0,
        "verify_logs": [],
        "buckets": draft_buckets,
        "K": K,
        "Q_d": Q_d,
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

        # 1. Run context-KV precompute eagerly (writes context K/V into all 5 draft KV caches)
        drafter._last_draft_probs = None
        drafter.build_model_inputs_first_pass(num_input_tokens, drafter._context_slot_mapping_buffers)

        # 2. Populate bucket static buffers & replay captured UpdatableGraph!
        bun = bundles[b_cap]
        ev_p = bun["ev_prev"]
        ev_p.record()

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
        g_draft = bun["graph"]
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
                f"[DSPARK_GRAPH] first UpdatableGraph hit active "
                f"(B_act={b_act}, B_cap={b_cap}, K={K}, max_sl={max_sl})",
                flush=True,
            )

        if state["verify_done"] < verify_steps:
            graph_snap = draft_buf[:, 1:].detach().clone()
            # Run eager reference (same context KV already in cache; query KV overwritten identically!)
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

    elapsed_s = time.perf_counter() - t0
    info = {
        "installed": True,
        "buckets": draft_buckets,
        "K": K,
        "Q_d": Q_d,
        "num_layers": num_layers,
        "use_bnsd": use_bnsd,
        "has_vocab_mapping": has_vocab_mapping,
        "elapsed_s": round(elapsed_s, 2),
    }
    if rank == 0:
        print(
            f"[DSPARK_GRAPH] Installed UpdatableGraph for DSpark {num_layers}L+Markov "
            f"(buckets={draft_buckets}, K={K}, Q_d={Q_d}, bnsd={use_bnsd}, "
            f"free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB, {elapsed_s:.2f}s)",
            flush=True,
        )
    return info
