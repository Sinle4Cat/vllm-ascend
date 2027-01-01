# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Non-Invasive TP-Sharded Fast Greedy LM Head + Rejection Sampler Accelerator (P0-2).

Why this exists:
  For Qwen3.8-27B (vocab_size=248320, TP=4), stock `compute_logits` + `AscendRejectionSampler`
  on EVERY B=8 K=5 (T=48) decode step:
    1. Computes local [48, 62080] BF16 -> AllGathers FULL [48, 248320] BF16 (23.8 MB HCCL!).
    2. Copies `bonus_logits` [8, 248320] + `raw_target_logits` [40, 248320] -> casts to FP32
       (39.7 MB) -> clones FP32 (39.7 MB) -> argmaxes 11.9M elements (~170 MB HBM traffic!).

How this works (0 edits to upstream `model_runner_v1.py` / `rejection_sampler.py`):
  1. Optionally casts target `lm_head.weight` in-place to FRACTAL_NZ (`GDN_PYPTO_LM_HEAD_NZ=1`,
     0 extra HBM, verified 100% bit-exact & faster on Ascend 910B4).
  2. Pre-captures static `NPUGraph`s for decode buckets `T in {B*Q}` (e.g., 6, 24, 48) that run:
       `loc = F.linear(h_buf, lm_head.weight)` -> mask padding -> `local_max(val, idx)`
       -> AllGather ONLY `[T, 2]` FP32 (384 bytes @ T=48 vs 23.8 MB: 62,000x less comm!)
       -> global argmax `out_top_buf[T]` (int64, 100% bit-exact with global argmax!).
  3. Wraps `mr.execute_model`, `mr.get_model().compute_logits`, `mr.sample_tokens`,
     `mr._sample`, and `mr._get_nans_in_logits`:
     - Only engages when ALL strict greedy-eligibility checks pass (all_greedy, no_penalties,
       no logprobs, no bad_words, no allowed_token_ids_mask, no logitsprocs, no thinking_budget,
       no structured_output/grammar, no prompt_logprobs, no synthetic/block/entropy verify,
       no VLLM_COMPUTE_NANS_IN_LOGITS).
     - Returns a lightweight `_GreedyTopTokens` sentinel carrying `top_tokens[T]` (and keeps
       `sample_hidden_states` so if `grammar_output` ever arrives in `sample_tokens`, full
       logits are materialized seamlessly on the fly!).
     - In `_sample`, directly invokes `rejection_greedy_sample_with_triton` on
       `top_tokens[target_logits_indices]` and `top_tokens[bonus_logits_indices]`.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm import envs
from vllm.distributed import get_pp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.triton_utils import HAS_TRITON
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.reject_sample import (
    cal_grid_and_block_size,
    rejection_greedy_sample_with_triton,
)
from vllm_ascend.utils import lmhead_tp_enable

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


class _GreedyTopTokens:
    """Lightweight sentinel returned by compute_logits on eligible greedy steps."""

    __slots__ = ("top_tokens", "sample_hidden_states")

    def __init__(self, top_tokens: torch.Tensor, sample_hidden_states: torch.Tensor) -> None:
        self.top_tokens = top_tokens
        self.sample_hidden_states = sample_hidden_states


def _find_target_lm_head_and_lp(target_model: Any) -> tuple[Any, Any, Any]:
    """Return (lm_head, logits_processor, embed_tokens) from Qwen3.5/3.8 or plain CausalLM."""
    lm = getattr(target_model, "language_model", None)
    owner = lm if (lm is not None and hasattr(lm, "lm_head")) else target_model
    lm_head = getattr(owner, "lm_head", None)
    lp = getattr(owner, "logits_processor", None)
    backbone = getattr(owner, "model", None)
    embed = getattr(backbone, "embed_tokens", None) if backbone is not None else None
    return lm_head, lp, embed


def try_install_fast_greedy_logits(
    worker: Any,
    batch_sizes: tuple[int, ...],
    q_len: int,
    tp_dev_grp: Any,
    rank: int,
    m1_ext: Any = None,
) -> dict[str, Any]:
    """Install non-invasive TP-sharded fast greedy LM head + rejection sampler bypass."""
    if not _env_flag("GDN_PYPTO_FAST_GREEDY_LOGITS", "1"):
        return {"installed": False, "reason": "disabled_by_env"}

    mr = getattr(worker, "model_runner", None)
    if mr is None:
        return {"installed": False, "reason": "no_model_runner"}
    if get_pp_group().world_size != 1 or bool(getattr(mr, "broadcast_pp_output", False)):
        return {"installed": False, "reason": "pp_enabled"}
    if bool(getattr(mr, "is_pooling_model", False)):
        return {"installed": False, "reason": "pooling_model"}
    if lmhead_tp_enable():
        return {"installed": False, "reason": "lmhead_tp_enabled"}

    target_model = mr.get_model()
    lm_head, lp, embed_tokens = _find_target_lm_head_and_lp(target_model)
    if not isinstance(lm_head, ParallelLMHead) or not isinstance(lp, LogitsProcessor):
        return {"installed": False, "reason": "unsupported_lm_head_or_lp"}
    if int(getattr(lm_head, "tp_size", 1)) <= 1:
        return {"installed": False, "reason": "tp_size_1"}
    if not bool(getattr(lp, "use_all_gather", False)):
        return {"installed": False, "reason": "lp_not_all_gather"}
    if float(getattr(lp, "scale", 1.0)) <= 0.0:
        return {"installed": False, "reason": "non_positive_logit_scale"}
    if getattr(lp, "logits_as_input", False):
        return {"installed": False, "reason": "logits_as_input"}
    if getattr(lp, "head_dtype", None) is not None and lp.head_dtype != lm_head.weight.dtype:
        return {"installed": False, "reason": f"head_dtype={lp.head_dtype}"}
    if not isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)):
        return {"installed": False, "reason": f"quant_method={type(lm_head.quant_method).__name__}"}
    if getattr(lm_head, "bias", None) is not None:
        return {"installed": False, "reason": "lm_head_has_bias"}

    t0 = time.perf_counter()
    dev = lm_head.weight.device
    w_dtype = lm_head.weight.dtype
    H = int(lm_head.weight.shape[1])
    tp_size = int(lm_head.tp_size)
    num_pad = int(lm_head.shard_indices.num_org_vocab_padding)
    vocab_start = int(lm_head.shard_indices.org_vocab_start_index)
    soft_cap = getattr(lp, "soft_cap", None)
    scale = float(getattr(lp, "scale", 1.0))

    # Optional in-place FRACTAL_NZ cast on target lm_head.weight (0 extra HBM!).
    # Guard: NEVER cast if weight storage is shared/tied with embed_tokens (Embedding needs ND!).
    lm_head_nz = False
    is_tied = (
        embed_tokens is not None
        and hasattr(embed_tokens, "weight")
        and embed_tokens.weight.data_ptr() == lm_head.weight.data_ptr()
    )
    if _env_flag("GDN_PYPTO_LM_HEAD_NZ", "1") and (not is_tied) and w_dtype == torch.bfloat16:
        try:
            torch.npu.empty_cache()
            torch.npu.config.allow_internal_format = True
            cur_fmt = int(torch_npu.get_npu_format(lm_head.weight.data))
            if cur_fmt != 29:
                nz_w = torch_npu.npu_format_cast(lm_head.weight.data, 29)
                lm_head.weight.data = nz_w
                torch.npu.empty_cache()
            lm_head_nz = int(torch_npu.get_npu_format(lm_head.weight.data)) == 29
        except Exception as exc:
            if rank == 0:
                print(f"[FAST_GREEDY_LM] NZ cast skipped: {exc}", flush=True)

    # Resolve m1_ext for single-pass Pure-BF16 M1 GEMM + Direct-IPC P2P Argmax Merge (0 HCCL!)
    if m1_ext is None:
        try:
            import _gdn_pypto_ext as _m1_mod

            if _m1_mod.is_p2p_ready():
                m1_ext = _m1_mod
        except Exception:
            m1_ext = None

    use_p2p_argmax = bool(
        _env_flag("GDN_PYPTO_FAST_GREEDY_P2P_ARGMAX", "1")
        and m1_ext is not None
        and m1_ext.is_p2p_ready()
        and hasattr(m1_ext, "run_p2p_argmax_merge_m1")
    )
    V_loc = int(lm_head.weight.shape[0])
    use_m1_bf16_lm = bool(
        _env_flag("GDN_PYPTO_FAST_GREEDY_M1_GEMM", "1")
        and lm_head_nz
        and m1_ext is not None
        and hasattr(m1_ext, "run_bf16_matmul_m1")
        and hasattr(m1_ext, "can_bf16_matmul_m1")
        and m1_ext.can_bf16_matmul_m1(48, H, V_loc, True)
    )

    def _compute_top_tokens_impl(
        h: torch.Tensor,
        out_buf: torch.Tensor | None = None,
        loc_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T_cur = int(h.shape[0])
        if (
            use_m1_bf16_lm
            and T_cur <= 64
            and h.is_contiguous()
            and m1_ext.can_bf16_matmul_m1(T_cur, H, V_loc, True)
        ):
            loc = loc_buf if (loc_buf is not None and loc_buf.shape[0] == T_cur) else torch.empty(
                (T_cur, V_loc), dtype=w_dtype, device=h.device
            )
            m1_ext.run_bf16_matmul_m1(h, lm_head.weight, loc, True, 0)
        else:
            loc = F.linear(h, lm_head.weight)
        if soft_cap is not None:
            loc = torch.tanh(loc / soft_cap) * soft_cap
        if scale != 1.0:
            loc = loc * scale
        if num_pad > 0:
            loc[..., -num_pad:] = -float("inf")
        lval, lidx = loc.max(dim=-1)
        gidx = lidx + vocab_start
        if use_p2p_argmax and T_cur <= 1024:
            res_t = out_buf if (out_buf is not None and out_buf.shape[0] == T_cur) else torch.empty(
                (T_cur,), dtype=torch.int64, device=h.device
            )
            m1_ext.run_p2p_argmax_merge_m1(lval.float(), gidx.to(torch.int32), res_t)
            return res_t
        pair = torch.stack([lval.float(), gidx.float()], dim=-1)
        gath = tensor_model_parallel_all_gather(pair, dim=-1).view(T_cur, tp_size, 2)
        best_r = gath[:, :, 0].argmax(dim=-1, keepdim=True)
        res_t = gath[:, :, 1].gather(dim=-1, index=best_r).squeeze(-1).to(torch.int64)
        if out_buf is not None and out_buf.shape[0] == T_cur:
            out_buf.copy_(res_t)
            return out_buf
        return res_t

    # Capture static NPUGraphs for decode buckets {B*Q} (shared across ALL 1 <= T <= max_cap via zero-extra-HBM padding!)
    cap_ts = sorted({int(b) * int(q_len) for b in batch_sizes if int(b) > 0 and int(q_len) > 0})
    max_cap_t = cap_ts[-1] if cap_ts else 0
    shared_loc_buf = (
        torch.empty((max_cap_t, V_loc), dtype=w_dtype, device=dev)
        if (use_m1_bf16_lm and max_cap_t > 0)
        else None
    )
    graph_bundles: dict[int, dict[str, Any]] = {}
    with torch.inference_mode():
        for T_cap in cap_ts:
            h_buf = torch.zeros((T_cap, H), dtype=w_dtype, device=dev)
            out_buf = torch.zeros((T_cap,), dtype=torch.int64, device=dev)
            loc_slice = shared_loc_buf[:T_cap] if shared_loc_buf is not None else None
            # Warmup eager once before capture
            _compute_top_tokens_impl(h_buf, out_buf=out_buf, loc_buf=loc_slice)
            torch.npu.synchronize()
            dist.barrier(group=tp_dev_grp)

            g_lm = torch.npu.NPUGraph()
            with torch.npu.graph(g_lm):
                _compute_top_tokens_impl(h_buf, out_buf=out_buf, loc_buf=loc_slice)
            torch.npu.synchronize()
            dist.barrier(group=tp_dev_grp)
            graph_bundles[T_cap] = {
                "h_buf": h_buf,
                "out_buf": out_buf,
                "loc_slice": loc_slice,
                "graph": g_lm,
            }

    orig_execute_model = mr.execute_model
    orig_compute_logits = target_model.compute_logits
    orig_sample_tokens = mr.sample_tokens
    orig_sample = mr._sample
    orig_get_nans = getattr(mr, "_get_nans_in_logits", None)

    ascend_rej_cfg = get_ascend_config().rejection_sampler_config
    verify_steps = int(os.environ.get("GDN_PYPTO_FAST_GREEDY_VERIFY_STEPS", "0"))
    state: dict[str, Any] = {
        "installed": True,
        "lm_head_nz": lm_head_nz,
        "p2p_argmax": use_p2p_argmax,
        "m1_bf16_gemm": use_m1_bf16_lm,
        "graph_buckets": tuple(cap_ts),
        "graph_hits": 0,
        "eager_hits": 0,
        "fallback_hits": 0,
        "grammar_reverts": 0,
        "verify_done": 0,
        "verify_logs": [],
        "_in_exec_eligible": False,
    }

    def _is_step_eligible(scheduler_output: Any) -> bool:
        if getattr(envs, "VLLM_COMPUTE_NANS_IN_LOGITS", False):
            return False
        if bool(getattr(scheduler_output, "has_structured_output_requests", False)):
            return False
        if int(getattr(mr, "num_prompt_logprobs", 0) or 0) > 0:
            return False
        if bool(getattr(ascend_rej_cfg, "enable_block_verify", False)):
            return False
        if bool(getattr(ascend_rej_cfg, "enable_entropy_verify", False)):
            return False
        rej = getattr(mr, "rejection_sampler", None)
        if rej is not None and bool(getattr(rej, "synthetic_mode", False)):
            return False
        return True

    def _sampling_metadata_ineligible_reason() -> str:
        sm = getattr(mr.input_batch, "sampling_metadata", None)
        if sm is None:
            return "no_sampling_metadata"
        if not bool(getattr(sm, "all_greedy", False)):
            return "not_all_greedy"
        if not bool(getattr(sm, "no_penalties", False)):
            return "has_penalties"
        if getattr(sm, "max_num_logprobs", None) is not None:
            return "has_logprobs"
        if getattr(sm, "bad_words_token_ids", None):
            return "has_bad_words"
        if getattr(sm, "allowed_token_ids_mask", None) is not None:
            return "has_allowed_token_mask"
        lps = getattr(sm, "logitsprocs", None)
        if lps is not None:
            for proc in getattr(lps, "non_argmax_invariant", ()) or ():
                if hasattr(proc, "min_toks"):
                    if proc.min_toks:
                        return "active_min_toks"
                elif hasattr(proc, "biases"):
                    if proc.biases:
                        return "active_logit_bias"
                else:
                    return f"custom_lp_{type(proc).__name__}"
        holder = getattr(sm, "thinking_budget_state_holder", None)
        if holder is not None and holder.has_tracked_requests():
            return "active_thinking_budget"
        return ""

    def _wrapped_execute_model(scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        state["_in_exec_eligible"] = _is_step_eligible(scheduler_output)
        try:
            return orig_execute_model(scheduler_output, *args, **kwargs)
        finally:
            state["_in_exec_eligible"] = False

    def _wrapped_compute_logits(hidden_states: torch.Tensor) -> Any:
        reason = ""
        if not state["_in_exec_eligible"]:
            reason = "not_in_exec_eligible"
        elif hidden_states is None or hidden_states.ndim != 2 or hidden_states.shape[0] <= 0:
            reason = "bad_hidden_shape"
        else:
            reason = _sampling_metadata_ineligible_reason()

        if not reason:
            T_cur = int(hidden_states.shape[0])
            t_cap = None
            for ct in cap_ts:
                if ct >= T_cur:
                    t_cap = ct
                    break
            bun = graph_bundles.get(t_cap) if t_cap is not None else None
            if bun is not None:
                bun["h_buf"][:T_cur].copy_(hidden_states)
                bun["graph"].replay()
                top_tokens = bun["out_buf"][:T_cur].clone()
                state["graph_hits"] += 1
            else:
                top_tokens = _compute_top_tokens_impl(hidden_states)
                state["eager_hits"] += 1

            total_hits = state["graph_hits"] + state["eager_hits"]
            if total_hits == 1 and rank == 0:
                print(
                    f"[FAST_GREEDY_LM] first hit active (T={T_cur}, T_cap={t_cap}, "
                    f"nz={lm_head_nz}, m1_gemm={use_m1_bf16_lm}, p2p_argmax={use_p2p_argmax})",
                    flush=True,
                )

            if state["verify_done"] < verify_steps:
                ref_logits = orig_compute_logits(hidden_states)
                ref_top = ref_logits.float().argmax(dim=-1)
                exact = bool(torch.equal(top_tokens, ref_top))
                mm = int((top_tokens != ref_top).sum().item())
                vlog = {"step": state["verify_done"], "T": T_cur, "exact": exact, "mismatches": mm}
                state["verify_logs"].append(vlog)
                state["verify_done"] += 1
                if rank == 0:
                    print(f"[FAST_GREEDY_LM VERIFY] {vlog}", flush=True)

            return _GreedyTopTokens(top_tokens, hidden_states)

        state["fallback_hits"] += 1
        if state["fallback_hits"] == 1 and rank == 0:
            print(f"[FAST_GREEDY_LM] first fallback reason: {reason}", flush=True)
        return orig_compute_logits(hidden_states)

    def _wrapped_sample_tokens(grammar_output: Any) -> Any:
        # Safety net: if grammar_output ever arrives on a step that took the fast path,
        # materialize full logits from the saved sample_hidden_states before upstream handling!
        ems = getattr(mr, "execute_model_state", None)
        if grammar_output is not None and ems is not None and isinstance(ems.logits, _GreedyTopTokens):
            full_logits = orig_compute_logits(ems.logits.sample_hidden_states)
            mr.execute_model_state = ems._replace(logits=full_logits)
            state["grammar_reverts"] += 1
        return orig_sample_tokens(grammar_output)

    def _wrapped_sample(logits: Any, spec_decode_metadata: Any) -> SamplerOutput:
        if not isinstance(logits, _GreedyTopTokens):
            return orig_sample(logits, spec_decode_metadata)

        mr.input_batch.update_async_output_token_ids()
        top_tokens = logits.top_tokens
        if spec_decode_metadata is None:
            return SamplerOutput(
                sampled_token_ids=top_tokens.unsqueeze(-1).to(torch.int32),
                logprobs_tensors=None,
            )

        meta = spec_decode_metadata
        bonus_token_ids = top_tokens[meta.bonus_logits_indices].unsqueeze(-1)
        target_argmax = top_tokens[meta.target_logits_indices].view(-1)
        batch_size = len(meta.num_draft_tokens)
        max_spec_len = int(meta.max_spec_len)
        output_token_ids = torch.full(
            (batch_size, max_spec_len + 1),
            PLACEHOLDER_TOKEN_ID,
            dtype=torch.int32,
            device=top_tokens.device,
        )
        if HAS_TRITON:
            grid, block_size = cal_grid_and_block_size(batch_size)
            rejection_greedy_sample_with_triton(
                output_token_ids,
                meta.num_draft_tokens,
                meta.cu_num_draft_tokens,
                meta.draft_token_ids,
                target_argmax,
                bonus_token_ids,
                None,
                max_spec_len,
                grid,
                block_size,
                uniform_probs=None,
                synthetic_conditional_rates=None,
                synthetic_mode=False,
            )
        else:
            from vllm_ascend.sample.rejection_sampler import rejection_greedy_sample_pytorch

            rejection_greedy_sample_pytorch(
                output_token_ids,
                meta.cu_num_draft_tokens,
                meta.draft_token_ids,
                target_argmax,
                bonus_token_ids,
                meta.num_draft_tokens,
                max_spec_len,
                None,
            )
        return SamplerOutput(sampled_token_ids=output_token_ids, logprobs_tensors=None)

    mr.execute_model = _wrapped_execute_model
    target_model.compute_logits = _wrapped_compute_logits
    mr.sample_tokens = _wrapped_sample_tokens
    mr._sample = _wrapped_sample
    if orig_get_nans is not None:
        def _wrapped_get_nans(logits: Any) -> dict[str, int]:
            if isinstance(logits, _GreedyTopTokens):
                return {}
            return orig_get_nans(logits)
        mr._get_nans_in_logits = _wrapped_get_nans

    worker._pypto_fast_greedy_logits_state = state
    worker._pypto_fast_greedy_logits_bundles = graph_bundles
    worker._pypto_fast_greedy_logits_loc_buf = shared_loc_buf

    elapsed_s = time.perf_counter() - t0
    info = {
        "installed": True,
        "lm_head_nz": lm_head_nz,
        "m1_bf16_gemm": use_m1_bf16_lm,
        "p2p_argmax": use_p2p_argmax,
        "graph_buckets": tuple(cap_ts),
        "tp_size": tp_size,
        "elapsed_s": round(elapsed_s, 3),
    }
    if rank == 0:
        print(
            f"[FAST_GREEDY_LM] Installed TP-sharded fast greedy LM head "
            f"(buckets={tuple(cap_ts)}, lm_head_nz={lm_head_nz}, m1_gemm={use_m1_bf16_lm}, "
            f"p2p_argmax={use_p2p_argmax}, free_hbm={torch.npu.mem_get_info()[0]/1024**3:.2f}GiB, {elapsed_s:.2f}s)",
            flush=True,
        )
    return info
