"""Opt-In P0-4b DSpark-7 5-Layer BF16 PyPTO SHMEM Mega-Kernel Prototype (TP=4, Ascend 910B4).

Gated behind `GDN_PYPTO_DSPARK_MEGA=1` (default `"0"` until verified on NPU).

Architecture & Fusion Design:
  - Parameterized over arbitrary BF16 `DFlashQwen3Model` dimensions (supports both the actual
    `Qwen3.8-27B-DSpark` checkpoint `H=5120, I_tp=4352, n_q_tp=6, n_kv_tp=1, head_dim=256, L=5`
    and smaller `H=2560` checkpoints automatically by inspecting the live draft layers!).
  - Zero-copy untouched BF16 `FRACTAL_NZ` (`TILEOP_NZ`) weights `[N, K]` (`b_trans=True`),
    sharing `StockShmemKernel` and `_SHARED_WS_BUF` with V14 Target Decode (0 extra workspace bloat).
  - Exact standard `RMSNorm` (NO `+1.0` Gemma offset) on `input_layernorm`, `post_attention_layernorm`,
    `q_norm`, `k_norm`, and final `model.norm`.
  - Per-layer transition kernel `K_DSPARK_TRANS` (layers `0..L-2`, 4x for L=5):
      `o_proj(BF16 NZ) -> SHMEM_AR1(Set A, 0-ULP Butterfly/Dual-Butterfly) -> Add+PostRMSNorm
       -> gate_up_proj(BF16 NZ) -> FP32 SwiGLU -> down_proj(BF16 NZ)
       -> SHMEM_AR2(Set B) -> Add+NextInRMSNorm(-> h_next_out)
       -> next_qkv_proj(BF16 NZ) -> Split + Per-Head QK-RMSNorm -> (q_next, k_next, v_next)`
    (keeps `rotary_emb` + `self_attn.attn` native so ANY DSpark RoPE style & non-causal/sink-bias
    block-parallel attention semantics stay 100% exact!).
  - Final layer kernel `K_DSPARK_FINAL` (layer `L-1`, 1x):
      `o_proj(BF16 NZ) -> SHMEM_AR1(Set A) -> Add+PostRMSNorm -> gate_up_proj -> SwiGLU -> down_proj`
    followed by Mode-0 `ext.run_p2p_allreduce_rmsnorm_m1(..., add_unit_gamma=False)` (default
    `GDN_PYPTO_DSPARK_MEGA_FINAL_SHMEM=0`), which executes on a disjoint IPC buffer and provides a
    strict full 4-rank happens-before barrier before returning to Target V14 SHMEM (mathematically
    eliminating cross-bucket `T_draft != T_target` SHMEM races!). Opt-in `FINAL_SHMEM=1` fuses the
    final AR2 + FinalRMSNorm into `K_DSPARK_FINAL` as well.
  - Per DSpark K=7 draft pass (L=5 layers, B=1..8):
      Replaces 19 BF16 MatMuls + 10 AllReduce+RMSNorm pairs + 5 SwiGLU + 10 QK-Norms
      with 1 entry QKV + 5 PyPTO SHMEM Mega-Kernels (+ 1 Mode-0 P2P barrier), saving ~45–55
      operator launches per draft forward (and ~140+ launches vs unfused multi-step baseline).
"""

from __future__ import annotations

import logging
import os
import sys
import time
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist
import torch_npu

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("", "0", "false", "no", "off")


def _to_nd_bf16_or_fp32(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    x = t.detach()
    try:
        if torch_npu.get_npu_format(x) != 2:
            x = torch_npu.npu_format_cast(x, 2)
    except Exception:
        pass
    return x.to(dtype=dtype).contiguous()


def _ensure_bf16_nz_readonly(t: torch.Tensor, expected_shape: tuple[int, int]) -> torch.Tensor:
    """Return a BF16 FRACTAL_NZ (format=29) `[N, K]` tensor without mutating the parameter."""
    x = t.detach()
    assert x.dtype == torch.bfloat16, f"Expected BF16 weight, got {x.dtype}"
    assert tuple(x.shape) == expected_shape, f"Expected weight shape {expected_shape}, got {tuple(x.shape)}"
    if torch_npu.get_npu_format(x) == 29:
        return x
    return torch_npu.npu_format_cast(x.contiguous(), 29)


def _probe_m1_ext():
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name == "gdn_pypto_v030_worker" or mod_name.endswith(".gdn_pypto_v030_worker"):
            if getattr(mod, "_BACKEND", None) == "pypto_mech1" and getattr(mod, "_EXT", None) is not None:
                return mod._EXT
    ext = sys.modules.get("_gdn_pypto_ext")
    if ext is not None and hasattr(ext, "is_p2p_ready"):
        try:
            if ext.is_p2p_ready() or (hasattr(ext, "get_ffts_addr") and int(ext.get_ffts_addr()) != 0):
                return ext
        except Exception:
            return None
    return None


def _pick_divisor(dim: int, candidates: tuple[int, ...], fallback: int) -> int:
    for c in candidates:
        if c <= dim and (dim % c) == 0:
            return c
    return fallback


def _dspark_tile_params(T: int, H: int, I_tp: int, q_size: int, kv_size: int) -> dict[str, Any]:
    """Ascend 910B4 (20 AIC / 40 AIV, 192KB UB, 512KB L1) BF16 tile parameters for DSpark buckets."""
    # M tile for BF16 Cube (L0C <= 64*256*4B = 64KB <= 128KB)
    ar_dual_ok = (T % 2 == 0)
    if T >= 64:
        m_t = 64
        ar_mode = "dual_bfly" if ar_dual_ok else "bfly"
    elif T >= 32:
        m_t = 32
        ar_mode = "dual_bfly" if ar_dual_ok else "bfly"
    elif T >= 16:
        m_t = 16
        ar_mode = "bfly"
    else:
        m_t = 8
        ar_mode = "bfly"

    # UB row counts: keep 4 live FP32 buffers * mr * width * 4B <= 160KB < 192KB UB
    max_mr_h = max(1, min(4, 163840 // max(1, 4 * H * 4)))
    mr_h = _pick_divisor(T, tuple(c for c in (4, 2, 1) if c <= max_mr_h), 1)
    # In dual_bfly, SHMEM operates on Th = T // 2 rows; ar_mr must divide Th.
    ar_rows = (T // 2) if ar_mode == "dual_bfly" else T
    ar_mr = _pick_divisor(ar_rows, tuple(c for c in (2, 1) if c <= max_mr_h), 1)

    max_mr_i = max(1, min(4, 163840 // max(1, 4 * I_tp * 4)))
    mr_i = _pick_divisor(T, tuple(c for c in (4, 2, 1) if c <= max_mr_i), 1)

    max_mr_q = max(1, min(8, 163840 // max(1, 4 * q_size * 4)))
    mr_q = _pick_divisor(T, tuple(c for c in (8, 4, 2, 1) if c <= max_mr_q), 1)

    max_mr_kv = max(1, min(8, 163840 // max(1, 4 * kv_size * 4)))
    mr_kv = _pick_divisor(T, tuple(c for c in (8, 4, 2, 1) if c <= max_mr_kv), 1)

    qkv_w = q_size + 2 * kv_size
    gu_w = 2 * I_tp

    # BF16 Cube K/N tiles: k_l0=64 (L0A=64*64*2=8KB, L0B=64*256*2=32KB), k_l1 divides K, n_l0 divides N
    return dict(
        m_t=m_t,
        mr_h=mr_h,
        mr_i=mr_i,
        mr_q=mr_q,
        mr_kv=mr_kv,
        ar_mode=ar_mode,
        ar_mr=ar_mr,
        # o_proj: [T, q_size] x [H, q_size]^T -> [T, H]
        o_kal1=_pick_divisor(q_size, (512, 256, 128, 64), 64),
        o_kbl1=_pick_divisor(q_size, (256, 128, 64), 64),
        o_nl0=_pick_divisor(H, (256, 128, 64), 64),
        # gate_up_proj: [T, H] x [2*I_tp, H]^T -> [T, 2*I_tp]
        gu_kal1=_pick_divisor(H, (512, 256, 128, 64), 64),
        gu_kbl1=_pick_divisor(H, (256, 128, 64), 64),
        gu_nl0=_pick_divisor(gu_w, (256, 128, 64), 64),
        # down_proj: [T, I_tp] x [H, I_tp]^T -> [T, H]
        dn_kal1=_pick_divisor(I_tp, (512, 256, 128, 64), 64),
        dn_kbl1=_pick_divisor(I_tp, (256, 128, 64), 64),
        dn_nl0=_pick_divisor(H, (256, 128, 64), 64),
        # qkv_proj: [T, H] x [qkv_w, H]^T -> [T, qkv_w]
        qkv_kal1=_pick_divisor(H, (512, 256, 128, 64), 64),
        qkv_kbl1=_pick_divisor(H, (256, 128, 64), 64),
        qkv_nl0=_pick_divisor(qkv_w, (256, 128, 64), 64),
    )


def _emit_dspark_wo_ar1_mlp(
    h_in,
    attn_out_in,
    w_o,
    post_nw,
    w_gu,
    w_dn,
    bA,
    rank: int,
    T: int,
    H: int,
    I_tp: int,
    q_size: int,
    tp: dict[str, Any],
    eps: float,
):
    """Common BF16 DSpark body: o_proj(NZ) -> SHMEM_AR1 -> Add+RMSNorm -> GateUp -> SwiGLU -> Down(NZ)."""
    import pypto
    from pypto import DataType
    from .pypto_v14_tp4_dspark_mega import _ar_dispatch, _bf16, _f32

    m_t = tp["m_t"]
    # 1. o_proj: [T, q_size] BF16 x [H, q_size]^T BF16_NZ -> [T, H] BF16
    pypto.set_cube_tile_shapes([m_t, m_t], [64, tp["o_kal1"], tp["o_kbl1"]], [tp["o_nl0"], tp["o_nl0"]])
    o_f32 = pypto.matmul(attn_out_in, w_o, DataType.DT_FP32, b_trans=True)
    pypto.set_vec_tile_shapes(tp["mr_h"], H)
    o_bf = _bf16(o_f32)

    # 2. Deterministic 0-ULP TP4 SHMEM AllReduce #1 (Set A)
    ar1_bf = _ar_dispatch(o_bf, bA, rank, T, H, tp)

    # 3. Residual Add1 + Standard Post-Attention RMSNorm (NO +1.0 offset!)
    pypto.set_vec_tile_shapes(tp["mr_h"], H)
    hm_f = _f32(h_in) + _f32(ar1_bf)
    hm_bf = _bf16(hm_f)
    x_mlp_bf = _bf16(hm_f * pypto.rsqrt(pypto.sum(hm_f * hm_f, -1, True) * (1.0 / float(H)) + eps) * post_nw)

    # 4. gate_up_proj: [T, H] BF16 x [2*I_tp, H]^T BF16_NZ -> [T, 2*I_tp] FP32
    pypto.set_cube_tile_shapes([m_t, m_t], [64, tp["gu_kal1"], tp["gu_kbl1"]], [tp["gu_nl0"], tp["gu_nl0"]])
    gu_f32 = pypto.matmul(x_mlp_bf, w_gu, DataType.DT_FP32, b_trans=True)

    # 5. FP32 SwiGLU -> BF16 [T, I_tp]
    pypto.set_vec_tile_shapes(tp["mr_i"], I_tp)
    g_f = pypto.view(gu_f32, [T, I_tp], [0, 0])
    u_f = pypto.view(gu_f32, [T, I_tp], [0, I_tp])
    swi_bf = _bf16((g_f * pypto.sigmoid(g_f)) * u_f)

    # 6. down_proj: [T, I_tp] BF16 x [H, I_tp]^T BF16_NZ -> [T, H] BF16
    pypto.set_cube_tile_shapes([m_t, m_t], [64, tp["dn_kal1"], tp["dn_kbl1"]], [tp["dn_nl0"], tp["dn_nl0"]])
    dn_f32 = pypto.matmul(swi_bf, w_dn, DataType.DT_FP32, b_trans=True)
    pypto.set_vec_tile_shapes(tp["mr_h"], H)
    dn_bf = _bf16(dn_f32)
    return hm_bf, dn_bf


@lru_cache(maxsize=32)
def build_dspark_trans_mega_v14(
    hccl_name: str,
    rank: int,
    total_tokens: int,
    device_index: int = 0,
    hidden_size: int = 5120,
    inter_size_tp: int = 4352,
    n_q_tp: int = 6,
    n_kv_tp: int = 1,
    head_dim: int = 256,
    stitch_max: int = 6,
    sched_mode: int = 1,
    cube_l1_reuse: int = 1,
    eps: float = 1e-6,
):
    """K_DSPARK_TRANS (4x for 5-layer DSpark):
    o_proj(BF16 NZ) + SHMEM_AR1(SetA) + Add+PostRMSNorm + MLP(BF16 NZ) + SHMEM_AR2(SetB)
    + Add+NextInRMSNorm(->h_next_out) + Next_QKV(BF16 NZ) + Split + Per-Head QK-RMSNorm."""
    import pypto
    from pypto import DataType, TileOpFormat
    from .pypto_v14_tp4_dspark_mega import StockShmemKernel, _alloc_ar_buffers, _ar_dispatch, _bf16, _f32

    T = int(total_tokens)
    H = int(hidden_size)
    I_tp = int(inter_size_tp)
    q_size = int(n_q_tp * head_dim)
    kv_size = int(n_kv_tp * head_dim)
    qkv_w = q_size + 2 * kv_size
    gu_w = 2 * I_tp
    tp = _dspark_tile_params(T, H, I_tp, q_size, kv_size)
    NZ = TileOpFormat.TILEOP_NZ
    dev = torch.device(f"npu:{device_index}")

    tdefs = [
        pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("h_in"),
        pypto.Tensor([T, q_size], DataType.DT_BF16).to_tensor("attn_out_in"),
        pypto.Tensor([H, q_size], DataType.DT_BF16, format=NZ).to_tensor("w_o"),
        pypto.Tensor([1, H], DataType.DT_FP32).to_tensor("post_nw"),
        pypto.Tensor([gu_w, H], DataType.DT_BF16, format=NZ).to_tensor("w_gu"),
        pypto.Tensor([H, I_tp], DataType.DT_BF16, format=NZ).to_tensor("w_dn"),
        pypto.Tensor([1, H], DataType.DT_FP32).to_tensor("next_in_nw"),
        pypto.Tensor([qkv_w, H], DataType.DT_BF16, format=NZ).to_tensor("next_w_qkv"),
        pypto.Tensor([1, 1, head_dim], DataType.DT_FP32).to_tensor("next_q_nw"),
        pypto.Tensor([1, 1, head_dim], DataType.DT_FP32).to_tensor("next_k_nw"),
        pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("h_next_out"),
        pypto.Tensor([T, n_q_tp, head_dim], DataType.DT_BF16).to_tensor("q_next_out"),
        pypto.Tensor([T, n_kv_tp, head_dim], DataType.DT_BF16).to_tensor("k_next_out"),
        pypto.Tensor([T, kv_size], DataType.DT_BF16).to_tensor("v_next_out"),
    ]

    def _body(
        h_in, attn_out_in, w_o, post_nw, w_gu, w_dn,
        next_in_nw, next_w_qkv, next_q_nw, next_k_nw,
        h_next_out, q_next_out, k_next_out, v_next_out,
    ):
        for wt in (w_o, w_gu, w_dn, next_w_qkv):
            wt.set_cache_policy(pypto.CachePolicy.NONE_CACHEABLE, True)
        bA, bB = _alloc_ar_buffers(hccl_name, T, H, tp["ar_mode"])
        hm_bf, dn_bf = _emit_dspark_wo_ar1_mlp(
            h_in, attn_out_in, w_o, post_nw, w_gu, w_dn, bA,
            rank, T, H, I_tp, q_size, tp, eps,
        )
        # 7. Deterministic 0-ULP TP4 SHMEM AllReduce #2 (Set B)
        ar2_bf = _ar_dispatch(dn_bf, bB, rank, T, H, tp)

        # 8. Residual Add2 (-> h_next_out) + Standard Next Input RMSNorm
        pypto.set_vec_tile_shapes(tp["mr_h"], H)
        hn_f = _f32(hm_bf) + _f32(ar2_bf)
        pypto.assemble(_bf16(hn_f), [0, 0], h_next_out)
        x_in_bf = _bf16(hn_f * pypto.rsqrt(pypto.sum(hn_f * hn_f, -1, True) * (1.0 / float(H)) + eps) * next_in_nw)

        # 9. Next QKV projection: [T, H] BF16 x [qkv_w, H]^T BF16_NZ -> [T, qkv_w] FP32
        m_t = tp["m_t"]
        pypto.set_cube_tile_shapes([m_t, m_t], [64, tp["qkv_kal1"], tp["qkv_kbl1"]], [tp["qkv_nl0"], tp["qkv_nl0"]])
        qkv_f32 = pypto.matmul(x_in_bf, next_w_qkv, DataType.DT_FP32, b_trans=True)

        # 10. Split + Per-Head Standard QK-RMSNorm (RoPE stays native outside to preserve exact neox/interleaved style!)
        pypto.set_vec_tile_shapes(tp["mr_q"], n_q_tp, head_dim)
        q_3d = pypto.reshape(pypto.view(qkv_f32, [T, q_size], [0, 0]), [T, n_q_tp, head_dim])
        q_n = _bf16(q_3d * pypto.rsqrt(pypto.sum(q_3d * q_3d, -1, True) * (1.0 / float(head_dim)) + eps) * next_q_nw)
        pypto.assemble(q_n, [0, 0, 0], q_next_out)

        pypto.set_vec_tile_shapes(tp["mr_kv"], n_kv_tp, head_dim)
        k_3d = pypto.reshape(pypto.view(qkv_f32, [T, kv_size], [0, q_size]), [T, n_kv_tp, head_dim])
        k_n = _bf16(k_3d * pypto.rsqrt(pypto.sum(k_3d * k_3d, -1, True) * (1.0 / float(head_dim)) + eps) * next_k_nw)
        pypto.assemble(k_n, [0, 0, 0], k_next_out)

        pypto.set_vec_tile_shapes(tp["mr_kv"], kv_size)
        v_bf = _bf16(pypto.view(qkv_f32, [T, kv_size], [0, q_size + kv_size]))
        pypto.assemble(v_bf, [0, 0], v_next_out)

    return StockShmemKernel(
        f"v14_dspark_trans_r{rank}_T{T}_H{H}",
        _body,
        tdefs,
        device=dev,
        sched_mode=sched_mode,
        stitch_max=stitch_max,
        cube_l1_reuse=cube_l1_reuse,
    )


@lru_cache(maxsize=32)
def build_dspark_final_mega_v14(
    hccl_name: str,
    rank: int,
    total_tokens: int,
    device_index: int = 0,
    hidden_size: int = 5120,
    inter_size_tp: int = 4352,
    n_q_tp: int = 6,
    n_kv_tp: int = 1,
    head_dim: int = 256,
    fuse_final_ar2: bool = False,
    stitch_max: int = 6,
    sched_mode: int = 1,
    cube_l1_reuse: int = 1,
    eps: float = 1e-6,
):
    """K_DSPARK_FINAL (1x for Layer L-1 of DSpark):
    - `fuse_final_ar2=False` (default, cross-bucket SHMEM wrap safe!):
        o_proj(BF16 NZ) + SHMEM_AR1(SetA) + Add+PostRMSNorm + MLP(BF16 NZ) -> (h_mid_out, dn_local_out).
        Caller finishes AR2 + FinalRMSNorm via Mode-0 P2P (strict full 4-rank barrier on disjoint IPC buffer!).
    - `fuse_final_ar2=True` (opt-in `GDN_PYPTO_DSPARK_MEGA_FINAL_SHMEM=1`):
        Fuses SHMEM_AR2(SetB) + Add + FinalRMSNorm -> `out_norm_bf16`.
    """
    import pypto
    from pypto import DataType, TileOpFormat
    from .pypto_v14_tp4_dspark_mega import StockShmemKernel, _alloc_ar_buffers, _ar_dispatch, _bf16, _f32

    T = int(total_tokens)
    H = int(hidden_size)
    I_tp = int(inter_size_tp)
    q_size = int(n_q_tp * head_dim)
    kv_size = int(n_kv_tp * head_dim)
    gu_w = 2 * I_tp
    tp = _dspark_tile_params(T, H, I_tp, q_size, kv_size)
    NZ = TileOpFormat.TILEOP_NZ
    dev = torch.device(f"npu:{device_index}")

    if fuse_final_ar2:
        tdefs = [
            pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("h_in"),
            pypto.Tensor([T, q_size], DataType.DT_BF16).to_tensor("attn_out_in"),
            pypto.Tensor([H, q_size], DataType.DT_BF16, format=NZ).to_tensor("w_o"),
            pypto.Tensor([1, H], DataType.DT_FP32).to_tensor("post_nw"),
            pypto.Tensor([gu_w, H], DataType.DT_BF16, format=NZ).to_tensor("w_gu"),
            pypto.Tensor([H, I_tp], DataType.DT_BF16, format=NZ).to_tensor("w_dn"),
            pypto.Tensor([1, H], DataType.DT_FP32).to_tensor("final_nw"),
            pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("out_norm"),
        ]

        def _body_fused(h_in, attn_out_in, w_o, post_nw, w_gu, w_dn, final_nw, out_norm):
            for wt in (w_o, w_gu, w_dn):
                wt.set_cache_policy(pypto.CachePolicy.NONE_CACHEABLE, True)
            bA, bB = _alloc_ar_buffers(hccl_name, T, H, tp["ar_mode"])
            hm_bf, dn_bf = _emit_dspark_wo_ar1_mlp(
                h_in, attn_out_in, w_o, post_nw, w_gu, w_dn, bA,
                rank, T, H, I_tp, q_size, tp, eps,
            )
            ar2_bf = _ar_dispatch(dn_bf, bB, rank, T, H, tp)
            pypto.set_vec_tile_shapes(tp["mr_h"], H)
            hfin_f = _f32(hm_bf) + _f32(ar2_bf)
            out_bf = _bf16(hfin_f * pypto.rsqrt(pypto.sum(hfin_f * hfin_f, -1, True) * (1.0 / float(H)) + eps) * final_nw)
            pypto.assemble(out_bf, [0, 0], out_norm)

        return StockShmemKernel(
            f"v14_dspark_finf_r{rank}_T{T}_H{H}",
            _body_fused,
            tdefs,
            device=dev,
            sched_mode=sched_mode,
            stitch_max=stitch_max,
            cube_l1_reuse=cube_l1_reuse,
        )

    tdefs = [
        pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("h_in"),
        pypto.Tensor([T, q_size], DataType.DT_BF16).to_tensor("attn_out_in"),
        pypto.Tensor([H, q_size], DataType.DT_BF16, format=NZ).to_tensor("w_o"),
        pypto.Tensor([1, H], DataType.DT_FP32).to_tensor("post_nw"),
        pypto.Tensor([gu_w, H], DataType.DT_BF16, format=NZ).to_tensor("w_gu"),
        pypto.Tensor([H, I_tp], DataType.DT_BF16, format=NZ).to_tensor("w_dn"),
        pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("h_mid_out"),
        pypto.Tensor([T, H], DataType.DT_BF16).to_tensor("dn_local_out"),
    ]

    def _body_barrier(h_in, attn_out_in, w_o, post_nw, w_gu, w_dn, h_mid_out, dn_local_out):
        for wt in (w_o, w_gu, w_dn):
            wt.set_cache_policy(pypto.CachePolicy.NONE_CACHEABLE, True)
        bA, _ = _alloc_ar_buffers(hccl_name, T, H, tp["ar_mode"])
        hm_bf, dn_bf = _emit_dspark_wo_ar1_mlp(
            h_in, attn_out_in, w_o, post_nw, w_gu, w_dn, bA,
            rank, T, H, I_tp, q_size, tp, eps,
        )
        pypto.set_vec_tile_shapes(tp["mr_h"], H)
        pypto.assemble(hm_bf, [0, 0], h_mid_out)
        pypto.assemble(dn_bf, [0, 0], dn_local_out)

    return StockShmemKernel(
        f"v14_dspark_finb_r{rank}_T{T}_H{H}",
        _body_barrier,
        tdefs,
        device=dev,
        sched_mode=sched_mode,
        stitch_max=stitch_max,
        cube_l1_reuse=cube_l1_reuse,
    )


class _DsparkMegaBackboneProxy(torch.nn.Module):
    """Non-invasive wrapper over `DFlashQwen3Model` routing small draft passes (`T <= max_T`) to PyPTO SHMEM."""

    def __init__(self, inner: torch.nn.Module, engine: "DsparkDraftMegaEngine"):
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_engine", engine)

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inner = object.__getattribute__(self, "_inner")
        engine = object.__getattribute__(self, "_engine")
        return engine.forward(inner, input_ids, positions, input_embeds=input_embeds)


def _make_dspark_aclgraph_router(acl_wrapper, engine: "DsparkDraftMegaEngine"):
    """Preserve captured DSpark draft ACLGraphs for `T > engine.max_T` while routing `T <= engine.max_T` to Mega."""
    from vllm.forward_context import get_forward_context
    from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

    class _DsparkMegaOrAclGraphRouter(ACLGraphWrapper):
        def __init__(self, wrapper, owner):
            self._acl_wrapper = wrapper
            self.runnable = wrapper.runnable
            self._engine = owner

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
                    num_toks = int(getattr(fc.batch_descriptor, "num_tokens", 0) or 0)
                    if num_toks <= 0 or num_toks > self._engine.max_T:
                        self._engine.aclgraph_fallback_hits += 1
                        return wrapper(*args, **kwargs)
            return self.runnable(*args, **kwargs)

    return _DsparkMegaOrAclGraphRouter(acl_wrapper, engine)


class DsparkDraftMegaEngine:
    """5-Layer BF16 PyPTO SHMEM Mega-Kernel Engine for DSpark-7 (TP=4)."""

    def __init__(
        self,
        backbone: torch.nn.Module,
        tp_dev_grp,
        hccl_name: str,
        rank: int,
        m1_ext=None,
        bucket_tokens: tuple[int, ...] = (8, 16, 32, 64),
        fuse_final_ar2: bool = False,
        sched_mode: int = 1,
        stitch_max: int = 6,
    ):
        self.backbone = backbone
        self.tp_dev_grp = tp_dev_grp
        self.hccl_name = hccl_name
        self.rank = int(rank)
        self.m1_ext = m1_ext
        self.fuse_final_ar2 = bool(fuse_final_ar2)
        self.bucket_tokens = tuple(sorted({int(t) for t in bucket_tokens if int(t) >= 8 and (int(t) % 8) == 0}))
        assert self.bucket_tokens, f"Invalid DSpark mega bucket_tokens={bucket_tokens!r}"
        self.max_T = self.bucket_tokens[-1]

        layers = list(backbone.layers)
        self.num_layers = len(layers)
        assert self.num_layers >= 2, f"DsparkDraftMegaEngine expects >=2 layers, got {self.num_layers}"

        l0 = layers[0]
        sa0 = l0.self_attn
        self.dev = l0.input_layernorm.weight.device
        self.dev_idx = int(self.dev.index) if self.dev.index is not None else int(torch.npu.current_device())
        self.H = int(l0.input_layernorm.weight.numel())
        self.head_dim = int(getattr(sa0, "head_dim", sa0.q_norm.weight.numel()))
        self.q_size = int(getattr(sa0, "q_size", sa0.o_proj.weight.shape[1]))
        self.kv_size = int(getattr(sa0, "kv_size", (sa0.qkv_proj.weight.shape[0] - self.q_size) // 2))
        self.n_q_tp = self.q_size // self.head_dim
        self.n_kv_tp = self.kv_size // self.head_dim
        self.qkv_w = self.q_size + 2 * self.kv_size
        self.I_tp = int(l0.mlp.down_proj.weight.shape[1])
        self.eps = float(getattr(l0.input_layernorm, "variance_epsilon", getattr(l0.input_layernorm, "eps", 1e-6)))

        assert self.H % 64 == 0 and self.I_tp % 64 == 0 and self.head_dim % 64 == 0
        assert self.q_size == self.n_q_tp * self.head_dim and self.kv_size == self.n_kv_tp * self.head_dim
        assert int(sa0.qkv_proj.weight.shape[0]) == self.qkv_w

        # Ensure PyPTO env vars are initialized even if invoked standalone (without V14 target decode!)
        os.environ.setdefault("TILE_FWK_DEVICE_ID", str(self.dev_idx))
        if not os.environ.get("TILE_FWK_OUTPUT_DIR"):
            out_dir = f"/tmp/pypto_v14_dspark_r{self.rank}_{os.getpid()}"
            os.makedirs(out_dir, exist_ok=True)
            os.environ["TILE_FWK_OUTPUT_DIR"] = out_dir
        torch.npu.config.allow_internal_format = True

        # Bind zero-copy BF16 FRACTAL_NZ weights + FP32/BF16 standard RMSNorm weights
        self.layers_meta: list[dict[str, Any]] = []
        with torch.no_grad():
            for li, layer in enumerate(layers):
                sa = layer.self_attn
                mlp = layer.mlp
                for nm_attr in ("input_layernorm", "post_attention_layernorm"):
                    nm = getattr(layer, nm_attr)
                    assert not bool(getattr(nm, "bias_loaded", False)), (
                        f"DSpark layer {li}.{nm_attr} has non-zero norm bias; unsupported"
                    )
                for lin_mod in (sa.qkv_proj, sa.o_proj, mlp.gate_up_proj, mlp.down_proj):
                    assert getattr(lin_mod, "bias", None) is None, f"DSpark layer {li} linear bias unsupported"

                in_nw_f32 = _to_nd_bf16_or_fp32(layer.input_layernorm.weight, torch.float32).view(1, self.H)
                in_nw_bf16 = _to_nd_bf16_or_fp32(layer.input_layernorm.weight, torch.bfloat16).view(self.H)
                post_nw_f32 = _to_nd_bf16_or_fp32(layer.post_attention_layernorm.weight, torch.float32).view(1, self.H)
                q_nw_f32 = _to_nd_bf16_or_fp32(sa.q_norm.weight, torch.float32).view(1, 1, self.head_dim)
                k_nw_f32 = _to_nd_bf16_or_fp32(sa.k_norm.weight, torch.float32).view(1, 1, self.head_dim)

                w_qkv = _ensure_bf16_nz_readonly(sa.qkv_proj.weight, (self.qkv_w, self.H))
                w_o = _ensure_bf16_nz_readonly(sa.o_proj.weight, (self.H, self.q_size))
                w_gu = _ensure_bf16_nz_readonly(mlp.gate_up_proj.weight, (2 * self.I_tp, self.H))
                w_dn = _ensure_bf16_nz_readonly(mlp.down_proj.weight, (self.H, self.I_tp))

                self.layers_meta.append(
                    dict(
                        sa=sa,
                        in_nw_f32=in_nw_f32,
                        in_nw_bf16=in_nw_bf16,
                        post_nw_f32=post_nw_f32,
                        q_nw_f32=q_nw_f32,
                        k_nw_f32=k_nw_f32,
                        w_qkv=w_qkv,
                        w_o=w_o,
                        w_gu=w_gu,
                        w_dn=w_dn,
                    )
                )

            self.final_nw_f32 = _to_nd_bf16_or_fp32(backbone.norm.weight, torch.float32).view(1, self.H)
            self.final_nw_bf16 = _to_nd_bf16_or_fp32(backbone.norm.weight, torch.bfloat16).view(self.H)

        self.use_p2p_final_barrier = bool(
            (not self.fuse_final_ar2)
            and self.m1_ext is not None
            and hasattr(self.m1_ext, "is_p2p_ready")
            and hasattr(self.m1_ext, "run_p2p_allreduce_rmsnorm_m1")
            and self.m1_ext.is_p2p_ready()
        )
        self.use_m1_bf16_qkv0 = bool(
            self.m1_ext is not None
            and hasattr(self.m1_ext, "can_bf16_matmul_m1")
            and hasattr(self.m1_ext, "run_bf16_matmul_m1")
        )

        # Compile largest bucket first so _SHARED_WS_BUF reaches max size in 1 allocation
        self.bundles: dict[int, dict[str, Any]] = {}
        L0 = self.layers_meta[0]
        L1 = self.layers_meta[1]
        Lf = self.layers_meta[-1]

        t0 = time.perf_counter()
        for T in reversed(self.bucket_tokens):
            h_a = torch.zeros((T, self.H), dtype=torch.bfloat16, device=self.dev)
            h_b = torch.zeros((T, self.H), dtype=torch.bfloat16, device=self.dev)
            ao_buf = torch.zeros((T, self.q_size), dtype=torch.bfloat16, device=self.dev)
            q_buf = torch.zeros((T, self.n_q_tp, self.head_dim), dtype=torch.bfloat16, device=self.dev)
            k_buf = torch.zeros((T, self.n_kv_tp, self.head_dim), dtype=torch.bfloat16, device=self.dev)
            v_buf = torch.zeros((T, self.kv_size), dtype=torch.bfloat16, device=self.dev)
            dn_buf = torch.zeros((T, self.H), dtype=torch.bfloat16, device=self.dev)
            out_buf = torch.zeros((T, self.H), dtype=torch.bfloat16, device=self.dev)
            res_fin_buf = torch.zeros((T, self.H), dtype=torch.bfloat16, device=self.dev)

            k_trans = build_dspark_trans_mega_v14(
                hccl_name=self.hccl_name,
                rank=self.rank,
                total_tokens=T,
                device_index=self.dev_idx,
                hidden_size=self.H,
                inter_size_tp=self.I_tp,
                n_q_tp=self.n_q_tp,
                n_kv_tp=self.n_kv_tp,
                head_dim=self.head_dim,
                stitch_max=stitch_max,
                sched_mode=sched_mode,
                eps=self.eps,
            )
            k_final = build_dspark_final_mega_v14(
                hccl_name=self.hccl_name,
                rank=self.rank,
                total_tokens=T,
                device_index=self.dev_idx,
                hidden_size=self.H,
                inter_size_tp=self.I_tp,
                n_q_tp=self.n_q_tp,
                n_kv_tp=self.n_kv_tp,
                head_dim=self.head_dim,
                fuse_final_ar2=self.fuse_final_ar2,
                stitch_max=stitch_max,
                sched_mode=sched_mode,
                eps=self.eps,
            )

            # Warm-compile both kernels across all 4 ranks in lockstep
            dist.barrier(group=self.tp_dev_grp)
            k_trans(
                h_a, ao_buf, L0["w_o"], L0["post_nw_f32"], L0["w_gu"], L0["w_dn"],
                L1["in_nw_f32"], L1["w_qkv"], L1["q_nw_f32"], L1["k_nw_f32"],
                h_b, q_buf, k_buf, v_buf,
            )
            torch.npu.synchronize()
            dist.barrier(group=self.tp_dev_grp)

            if self.fuse_final_ar2:
                k_final(
                    h_b, ao_buf, Lf["w_o"], Lf["post_nw_f32"], Lf["w_gu"], Lf["w_dn"],
                    self.final_nw_f32, out_buf,
                )
            else:
                k_final(
                    h_b, ao_buf, Lf["w_o"], Lf["post_nw_f32"], Lf["w_gu"], Lf["w_dn"],
                    h_a, dn_buf,
                )
            torch.npu.synchronize()
            dist.barrier(group=self.tp_dev_grp)

            self.bundles[T] = dict(
                T=T,
                k_trans=k_trans,
                k_final=k_final,
                h_a=h_a,
                h_b=h_b,
                ao_buf=ao_buf,
                q_buf=q_buf,
                k_buf=k_buf,
                v_buf=v_buf,
                dn_buf=dn_buf,
                out_buf=out_buf,
                res_fin_buf=res_fin_buf,
            )

        self.compile_s = round(time.perf_counter() - t0, 3)
        self.mega_hits = 0
        self.fallback_hits = 0
        self.aclgraph_fallback_hits = 0
        self.verify_steps = int(os.environ.get("GDN_PYPTO_DSPARK_MEGA_VERIFY_STEPS", "0"))
        self.verify_done = 0
        self.verify_logs: list[dict[str, Any]] = []

    def _pick_bucket_T(self, T_act: int) -> int | None:
        for tc in self.bucket_tokens:
            if tc >= T_act:
                return tc
        return None

    def _run_layer0_qkv_attn(self, h0: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        L0 = self.layers_meta[0]
        sa0 = L0["sa"]
        T_act = int(h0.shape[0])
        x0, _ = torch_npu.npu_rms_norm(h0, L0["in_nw_bf16"], self.eps)
        if self.use_m1_bf16_qkv0 and self.m1_ext.can_bf16_matmul_m1(T_act, self.H, self.qkv_w, True):
            qkv0 = torch.empty((T_act, self.qkv_w), dtype=torch.bfloat16, device=self.dev)
            self.m1_ext.run_bf16_matmul_m1(x0.contiguous(), L0["w_qkv"], qkv0, True)
        else:
            qkv0, _ = sa0.qkv_proj(x0)
        q, k, v = qkv0.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = sa0.q_norm(q.view(T_act, self.n_q_tp, self.head_dim)).view(T_act, self.q_size)
        k = sa0.k_norm(k.view(T_act, self.n_kv_tp, self.head_dim)).view(T_act, self.kv_size)
        q, k = sa0.rotary_emb(positions, q, k)
        return sa0.attn(q, k, v)

    def forward(
        self,
        inner: torch.nn.Module,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T_act = int(input_embeds.shape[0]) if input_embeds is not None else int(input_ids.shape[0])
        T_cap = self._pick_bucket_T(T_act)
        if T_cap is None or T_act <= 0:
            self.fallback_hits += 1
            return inner(input_ids, positions, input_embeds=input_embeds)

        bun = self.bundles[T_cap]
        h0 = input_embeds if input_embeds is not None else inner.embed_input_ids(input_ids)
        if h0.dtype != torch.bfloat16:
            self.fallback_hits += 1
            return inner(input_ids, positions, input_embeds=input_embeds)

        h_cur, h_nxt = bun["h_a"], bun["h_b"]
        ao_buf = bun["ao_buf"]
        q_buf, k_buf, v_buf = bun["q_buf"], bun["k_buf"], bun["v_buf"]
        k_trans, k_final = bun["k_trans"], bun["k_final"]

        h_cur[:T_act].copy_(h0)
        if T_act < T_cap:
            h_cur[T_act:].zero_()

        # Layer 0 entry (1x native QKV + QK-Norm + RoPE + DFlash Attention)
        ao = self._run_layer0_qkv_attn(h_cur[:T_act], positions)

        # Layers 0 .. L-2: 1 PyPTO SHMEM BF16 Mega-Kernel per layer transition!
        for li in range(self.num_layers - 1):
            Lc = self.layers_meta[li]
            Ln = self.layers_meta[li + 1]
            ao_buf[:T_act].copy_(ao)
            if T_act < T_cap:
                ao_buf[T_act:].zero_()
            k_trans(
                h_cur, ao_buf, Lc["w_o"], Lc["post_nw_f32"], Lc["w_gu"], Lc["w_dn"],
                Ln["in_nw_f32"], Ln["w_qkv"], Ln["q_nw_f32"], Ln["k_nw_f32"],
                h_nxt, q_buf, k_buf, v_buf,
            )
            h_cur, h_nxt = h_nxt, h_cur
            sa_n = Ln["sa"]
            q_n, k_n = sa_n.rotary_emb(
                positions,
                q_buf[:T_act].view(T_act, self.q_size),
                k_buf[:T_act].view(T_act, self.kv_size),
            )
            ao = sa_n.attn(q_n, k_n, v_buf[:T_act])

        # Final layer L-1
        Lf = self.layers_meta[-1]
        ao_buf[:T_act].copy_(ao)
        if T_act < T_cap:
            ao_buf[T_act:].zero_()

        out_buf = bun["out_buf"]
        if self.fuse_final_ar2:
            k_final(
                h_cur, ao_buf, Lf["w_o"], Lf["post_nw_f32"], Lf["w_gu"], Lf["w_dn"],
                self.final_nw_f32, out_buf,
            )
            out = out_buf[:T_act].clone()
        else:
            dn_buf = bun["dn_buf"]
            k_final(
                h_cur, ao_buf, Lf["w_o"], Lf["post_nw_f32"], Lf["w_gu"], Lf["w_dn"],
                h_nxt, dn_buf,
            )
            if self.use_p2p_final_barrier and T_act <= 256:
                # Strict full 4-rank Mode-0 P2P barrier (add_unit_gamma=False for standard Qwen3 RMSNorm!)
                self.m1_ext.run_p2p_allreduce_rmsnorm_m1(
                    dn_buf[:T_act],
                    h_nxt[:T_act],
                    self.final_nw_bf16,
                    out_buf[:T_act],
                    bun["res_fin_buf"][:T_act],
                    self.eps,
                    False,
                )
                out = out_buf[:T_act].clone()
            else:
                ar2 = dn_buf[:T_act].clone()
                dist.all_reduce(ar2, group=self.tp_dev_grp)
                hfin = h_nxt[:T_act] + ar2
                out, _ = torch_npu.npu_rms_norm(hfin, self.final_nw_bf16, self.eps)

        self.mega_hits += 1

        if self.verify_done < self.verify_steps:
            ref = inner(input_ids, positions, input_embeds=input_embeds)
            af, bf = out.detach().float(), ref.detach().float()
            cos_all = float(torch.nn.functional.cosine_similarity(af.reshape(1, -1), bf.reshape(1, -1)).item())
            max_diff = float((af - bf).abs().max().item())
            vlog = {
                "T_act": T_act,
                "T_cap": T_cap,
                "cos": round(cos_all, 6),
                "max_diff": round(max_diff, 4),
            }
            self.verify_logs.append(vlog)
            self.verify_done += 1
            if self.rank == 0:
                print(f"[V14 DSPARK-MEGA VERIFY] {vlog}", flush=True)

        return out

    def info(self) -> dict[str, Any]:
        return {
            "installed": True,
            "rank": self.rank,
            "num_layers": self.num_layers,
            "hidden_size": self.H,
            "inter_size_tp": self.I_tp,
            "n_q_tp": self.n_q_tp,
            "n_kv_tp": self.n_kv_tp,
            "head_dim": self.head_dim,
            "bucket_tokens": list(self.bucket_tokens),
            "fuse_final_ar2": self.fuse_final_ar2,
            "use_p2p_final_barrier": self.use_p2p_final_barrier,
            "use_m1_bf16_qkv0": self.use_m1_bf16_qkv0,
            "compile_s": self.compile_s,
        }


def _resolve_dspark_bucket_tokens(batch_sizes=None, block_size: int = 7) -> tuple[int, ...]:
    env_toks = os.environ.get("GDN_PYPTO_DSPARK_MEGA_BUCKETS", "").strip()
    if env_toks:
        toks = tuple(sorted({((int(x.strip()) + 7) // 8) * 8 for x in env_toks.split(",") if x.strip() and int(x.strip()) > 0}))
        if toks:
            return toks
    if batch_sizes is not None:
        toks = tuple(sorted({max(8, ((int(b) * int(block_size) + 7) // 8) * 8) for b in batch_sizes if int(b) > 0}))
        if toks:
            return toks
    # Default covers B=1..8 for DSpark block_size=7 (T_act in 7..56 -> padded into 8, 16, 32, 64)
    return (8, 16, 32, 64)


def try_install_dspark_mega(
    worker_or_runner: Any,
    hccl_name: str | None = None,
    m1_ext=None,
    batch_sizes=None,
    force: bool = False,
) -> dict[str, Any] | None:
    """Idempotent opt-in installer for P0-4b DSpark-7 5-Layer BF16 PyPTO SHMEM Mega-Kernel.

    Safe no-op returning `None` unless `GDN_PYPTO_DSPARK_MEGA=1` (or `force=True`) and a compatible
    TP=4 BF16 `DFlashQwen3Model` drafter is attached.
    """
    if not force and not _env_flag("GDN_PYPTO_DSPARK_MEGA", "0"):
        return None

    mr = getattr(worker_or_runner, "model_runner", worker_or_runner)
    drafter = getattr(mr, "drafter", None)
    if drafter is None:
        return {"installed": False, "reason": "no_drafter"}

    existing_eng = getattr(drafter, "_pypto_dspark_mega_engine", None)
    if existing_eng is not None:
        return existing_eng.info()

    draft_mod = getattr(drafter, "model", None)
    if draft_mod is None:
        return {"installed": False, "reason": "no_drafter_model"}

    # Handle optional ACLGraphWrapper around drafter.model without mutating >max_T captured graphs
    acl_wrapper = None
    unwrapped_mod = draft_mod
    if hasattr(draft_mod, "runnable"):
        acl_wrapper = getattr(draft_mod, "_acl_wrapper", draft_mod)
        unwrapped_mod = draft_mod.runnable

    backbone = getattr(unwrapped_mod, "model", unwrapped_mod)
    if isinstance(backbone, _DsparkMegaBackboneProxy):
        return object.__getattribute__(backbone, "_engine").info()

    layers = getattr(backbone, "layers", None)
    norm_mod = getattr(backbone, "norm", None)
    if layers is None or len(layers) < 2 or norm_mod is None:
        return {"installed": False, "reason": "unsupported_draft_backbone"}

    l0 = layers[0]
    if not (hasattr(l0, "self_attn") and hasattr(l0, "mlp") and hasattr(l0, "input_layernorm")):
        return {"installed": False, "reason": "non_transformer_draft_layer"}
    if l0.self_attn.qkv_proj.weight.dtype != torch.bfloat16:
        return {"installed": False, "reason": f"non_bf16_draft_weight:{l0.self_attn.qkv_proj.weight.dtype}"}

    from vllm.distributed.parallel_state import get_tp_group

    tp_grp = get_tp_group()
    if int(tp_grp.world_size) != 4:
        return {"installed": False, "reason": f"requires_tp4_got_{tp_grp.world_size}"}

    tp_dev_grp = tp_grp.device_group
    rank = int(tp_grp.rank_in_group)
    dev = l0.input_layernorm.weight.device

    if not hccl_name:
        _warm = torch.ones(4, dtype=torch.bfloat16, device=dev)
        dist.all_reduce(_warm, group=tp_dev_grp)
        torch.npu.synchronize()
        hccl_name = tp_dev_grp._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        del _warm

    if m1_ext is None:
        m1_ext = _probe_m1_ext()

    spec_cfg = getattr(mr, "speculative_config", None)
    block_size = int(getattr(spec_cfg, "num_speculative_tokens", 7) or 7) if spec_cfg is not None else 7
    bucket_tokens = _resolve_dspark_bucket_tokens(batch_sizes=batch_sizes, block_size=block_size)
    fuse_final_ar2 = _env_flag("GDN_PYPTO_DSPARK_MEGA_FINAL_SHMEM", "0")
    sched_mode = int(os.environ.get("GDN_PYPTO_DSPARK_MEGA_SCHED_MODE", "1"))
    stitch_max = int(os.environ.get("GDN_PYPTO_DSPARK_MEGA_STITCH_MAX", "6"))

    engine = DsparkDraftMegaEngine(
        backbone=backbone,
        tp_dev_grp=tp_dev_grp,
        hccl_name=hccl_name,
        rank=rank,
        m1_ext=m1_ext,
        bucket_tokens=bucket_tokens,
        fuse_final_ar2=fuse_final_ar2,
        sched_mode=sched_mode,
        stitch_max=stitch_max,
    )

    if hasattr(unwrapped_mod, "model") and unwrapped_mod.model is backbone:
        unwrapped_mod.model = _DsparkMegaBackboneProxy(backbone, engine)
    else:
        drafter.model = _DsparkMegaBackboneProxy(backbone, engine)

    if acl_wrapper is not None and hasattr(acl_wrapper, "concrete_aclgraph_entries"):
        drafter.model = _make_dspark_aclgraph_router(acl_wrapper, engine)

    drafter._pypto_dspark_mega_engine = engine
    info = engine.info()
    if rank == 0:
        print(f"[V14 DSPARK-MEGA INSTALLED] {info}", flush=True)
    return info


__all__ = [
    "build_dspark_trans_mega_v14",
    "build_dspark_final_mega_v14",
    "DsparkDraftMegaEngine",
    "try_install_dspark_mega",
]
