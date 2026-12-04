# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused DFlash2 candidate-edge scoring implemented in TileLang-Ascend (A2/A3).

Design notes (Ascend910 / NpuArch=2201):
- Matches upstream vLLM #64916 / vllm-ascend #21052 numerical semantics:
  1. `anchor_token_ids` clamped to `[0, vocab_size - 1]` (safe for chunked-prefill
     out-of-vocab or negative dummy anchors).
  2. `weighted = to_input_dtype(predecessors.fp32 * hidden.fp32)` rounded to input
     dtype (`float16`/`bfloat16`), then dot-product accumulated in FP32 and summed
     with FP32 `unary_logits`, returning FP32 `[batch, steps, top_k, top_k]`.
- Host-side zero-copy compliance: strided `anchor_token_ids` (e.g. `[::8]`) is
  passed via a metadata-only 1D view with `anchor_stride` as a JIT compile-time
  constant; zero `.contiguous()`, zero `.to()`, zero aclnn host copies.
- Dual-path Ascend910 dispatch with full coverage:
  - Pure-Vector AIV path (`mode="vector"`, default for `top_k < 16` or general
    fallback for any `top_k`, `rank`): `TL_ASCEND_AUTO_SYNC` +
    `TL_ASCEND_MEMORY_PLANNING` only, zero CV sync / zero GM workspace, exploits
    `step == 0` single-anchor reuse.
  - Developer CV-Fused Cube+Vector path (`mode="cube"`, used when `16 <= top_k <= 32`
    and `16 <= rank <= 256` and `mode in ("auto", "cube")`): enables all 4
    `TL_ASCEND_*` pass_configs with `threads=2` and `T.gemm_v0(..., transpose_B=True,
    init=True)` respecting the Ascend910 16x16 L0C/L0A/L0B fractal requirement.
"""

from functools import lru_cache
from typing import Any

import torch
from vllm.utils.torch_utils import direct_register_custom_op

_TORCH_TO_TL_DTYPE: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
}

_DEFAULT_CORE_NUM = 20
_VEC_NUM = 2
_VEC_K_TILE = 32
_VEC_R_TILE = 256
_MAX_CV_TOP_K = 32
_MAX_CV_RANK = 256


def _get_cube_core_num(device: torch.device) -> int:
    try:
        props = torch.npu.get_device_properties(device)
        cube_num = int(getattr(props, "cube_core_num", 0))
        if cube_num > 0:
            return cube_num
    except Exception:
        pass
    return _DEFAULT_CORE_NUM


def _pure_vec_pass_configs() -> dict[Any, Any]:
    import tilelang

    return {
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
    }


def _cv_fusion_pass_configs() -> dict[Any, Any]:
    import tilelang

    return {
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: True,
        tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_COMBINE: True,
        tilelang.PassConfigKey.TL_ASCEND_AUTO_CV_SYNC: True,
    }


def _zero_copy_flat_view(tensor: torch.Tensor, flat_numel: int) -> torch.Tensor:
    return torch.as_strided(tensor, (flat_numel,), (1,))


@lru_cache(maxsize=64)
def _build_score_edges_vector_kernel(
    vocab_size: int,
    batch: int,
    steps: int,
    top_k: int,
    rank: int,
    anchor_stride: int,
    codebook_dtype: str,
    unary_dtype: str,
    cand_dtype: str,
    anchor_dtype: str,
    core_num: int,
):
    """Pure-Vector AIV TileLang-Ascend kernel covering arbitrary (top_k, rank)."""
    import tilelang
    import tilelang.language as T

    total_positions = batch * steps
    total_vcores = core_num * _VEC_NUM
    pos_per_vcore = (total_positions + total_vcores - 1) // total_vcores

    k_tile = min(top_k, _VEC_K_TILE)
    k_tile_pad = ((k_tile + 15) // 16) * 16
    r_tile = min(rank, _VEC_R_TILE)
    r_tile_pad = ((r_tile + 15) // 16) * 16
    num_k_tiles = (top_k + k_tile - 1) // k_tile
    num_r_tiles = (rank + r_tile - 1) // r_tile

    anchor_flat_len = (batch - 1) * anchor_stride + 1
    unary_need_cast = unary_dtype != "float32"
    unary_pad = ((k_tile + 15) // 16) * 16

    @tilelang.jit(out_idx=[6], pass_configs=_pure_vec_pass_configs())
    def _kernel():
        @T.prim_func
        def main(
            PredTable: T.Tensor((vocab_size, rank), codebook_dtype),
            SuccTable: T.Tensor((vocab_size, rank), codebook_dtype),
            CandIds: T.Tensor((total_positions, top_k), cand_dtype),
            UnaryLogits: T.Tensor((total_positions, top_k), unary_dtype),
            Hidden: T.Tensor((total_positions, rank), codebook_dtype),
            AnchorIds: T.Tensor((anchor_flat_len,), anchor_dtype),
            Output: T.Tensor((total_positions, top_k, top_k), "float32"),
        ):
            with T.Kernel(core_num, is_npu=True) as (cid, vid):
                v_id = cid * _VEC_NUM + vid

                pred_raw_ub = T.alloc_ub((k_tile, r_tile_pad), codebook_dtype)
                succ_raw_ub = T.alloc_ub((k_tile, r_tile_pad), codebook_dtype)
                pred_fp32_ub = T.alloc_ub((k_tile, r_tile_pad), "float32")
                succ_fp32_ub = T.alloc_ub((k_tile, r_tile_pad), "float32")
                hid_raw_ub = T.alloc_ub((r_tile_pad,), codebook_dtype)
                hid_fp32_ub = T.alloc_ub((r_tile_pad,), "float32")
                prod_ub = T.alloc_ub((k_tile, r_tile_pad), "float32")
                dot_row_ub = T.alloc_ub((k_tile,), "float32")
                out_tile_ub = T.alloc_ub((k_tile, k_tile_pad), "float32")
                unary_fp32_ub = T.alloc_ub((unary_pad,), "float32")
                unary_raw_ub = T.alloc_ub((unary_pad,), unary_dtype)

                cand_ub = T.alloc_ub((k_tile_pad,), cand_dtype)
                pred_id_ub = T.alloc_ub((k_tile_pad,), cand_dtype)
                anchor_ub = T.alloc_ub((8,), anchor_dtype)

                for local_p in T.serial(pos_per_vcore):
                    pos = v_id + local_p * total_vcores
                    if pos < total_positions:
                        req_idx = pos // steps
                        step = pos % steps

                        anchor_clamped = T.alloc_var("int32", init=0)
                        if step == 0:
                            a_off = req_idx * anchor_stride
                            T.copy(AnchorIds[a_off : a_off + 1], anchor_ub[0:1])
                            raw_a = T.cast(anchor_ub[0], "int64")
                            anchor_clamped = T.cast(
                                T.min(T.max(T.int64(0), raw_a), T.int64(vocab_size - 1)), "int32"
                            )

                        for c_tile_idx in T.serial(num_k_tiles):
                            c_start = c_tile_idx * k_tile
                            c_len = T.min(k_tile, top_k - c_start)
                            T.copy(CandIds[pos, c_start : c_start + c_len], cand_ub[0:c_len])
                            if unary_need_cast:
                                T.copy(UnaryLogits[pos, c_start : c_start + c_len], unary_raw_ub[0:c_len])
                                T.tile.cast(unary_fp32_ub, unary_raw_ub, "CAST_NONE", unary_pad)
                            else:
                                T.copy(UnaryLogits[pos, c_start : c_start + c_len], unary_fp32_ub[0:c_len])

                            if step == 0:
                                T.tile.fill(out_tile_ub, 0.0)
                                for r_tile_idx in T.serial(num_r_tiles):
                                    r_start = r_tile_idx * r_tile
                                    r_len = T.min(r_tile, rank - r_start)
                                    T.tile.fill(pred_fp32_ub, 0.0)
                                    T.tile.fill(succ_fp32_ub, 0.0)
                                    T.tile.fill(hid_fp32_ub, 0.0)

                                    T.copy(Hidden[pos, r_start : r_start + r_len], hid_raw_ub[0:r_len])
                                    T.copy(
                                        PredTable[anchor_clamped, r_start : r_start + r_len],
                                        pred_raw_ub[0, 0:r_len],
                                    )
                                    for c_i in T.serial(c_len):
                                        cid_val = T.cast(
                                            T.min(
                                                T.max(T.int64(0), T.cast(cand_ub[c_i], "int64")),
                                                T.int64(vocab_size - 1),
                                            ),
                                            "int32",
                                        )
                                        T.copy(
                                            SuccTable[cid_val, r_start : r_start + r_len],
                                            succ_raw_ub[c_i, 0:r_len],
                                        )

                                    T.tile.cast(hid_fp32_ub, hid_raw_ub, "CAST_NONE", r_tile_pad)
                                    T.tile.cast(pred_fp32_ub, pred_raw_ub, "CAST_NONE", k_tile * r_tile_pad)
                                    T.tile.cast(succ_fp32_ub, succ_raw_ub, "CAST_NONE", k_tile * r_tile_pad)

                                    # Round weighted predecessor row 0 to codebook_dtype, then upcast to fp32.
                                    for r_j in T.Parallel(r_tile_pad):
                                        pred_fp32_ub[0, r_j] = pred_fp32_ub[0, r_j] * hid_fp32_ub[r_j]
                                    T.tile.cast(pred_raw_ub, pred_fp32_ub, "CAST_RINT", k_tile * r_tile_pad)
                                    T.tile.cast(pred_fp32_ub, pred_raw_ub, "CAST_NONE", k_tile * r_tile_pad)

                                    # Zero prod_ub so padded rows [c_len:k_tile] and cols [r_len:r_tile_pad] stay exact.
                                    T.tile.fill(prod_ub, 0.0)
                                    for c_i in T.serial(c_len):
                                        for r_j in T.Parallel(r_tile_pad):
                                            prod_ub[c_i, r_j] = pred_fp32_ub[0, r_j] * succ_fp32_ub[c_i, r_j]
                                    if r_len < r_tile_pad:
                                        for c_i in T.serial(c_len):
                                            for r_j in T.serial(r_len, r_tile_pad):
                                                prod_ub[c_i, r_j] = T.float32(0.0)
                                    T.reduce_sum(prod_ub, dot_row_ub, dim=-1)
                                    for c_i in T.serial(c_len):
                                        out_tile_ub[0, c_i] = out_tile_ub[0, c_i] + dot_row_ub[c_i]

                                for c_i in T.serial(c_len):
                                    out_tile_ub[0, c_i] = out_tile_ub[0, c_i] + unary_fp32_ub[c_i]

                                for p_idx in T.serial(top_k):
                                    T.copy(
                                        out_tile_ub[0, 0:c_len],
                                        Output[pos, p_idx, c_start : c_start + c_len],
                                    )
                            else:
                                for p_tile_idx in T.serial(num_k_tiles):
                                    p_start = p_tile_idx * k_tile
                                    p_len = T.min(k_tile, top_k - p_start)
                                    T.copy(CandIds[pos - 1, p_start : p_start + p_len], pred_id_ub[0:p_len])
                                    T.tile.fill(out_tile_ub, 0.0)

                                    for r_tile_idx in T.serial(num_r_tiles):
                                        r_start = r_tile_idx * r_tile
                                        r_len = T.min(r_tile, rank - r_start)
                                        T.tile.fill(pred_fp32_ub, 0.0)
                                        T.tile.fill(succ_fp32_ub, 0.0)
                                        T.tile.fill(hid_fp32_ub, 0.0)

                                        T.copy(Hidden[pos, r_start : r_start + r_len], hid_raw_ub[0:r_len])
                                        for p_i in T.serial(p_len):
                                            pid_val = T.cast(
                                                T.min(
                                                    T.max(T.int64(0), T.cast(pred_id_ub[p_i], "int64")),
                                                    T.int64(vocab_size - 1),
                                                ),
                                                "int32",
                                            )
                                            T.copy(
                                                PredTable[pid_val, r_start : r_start + r_len],
                                                pred_raw_ub[p_i, 0:r_len],
                                            )
                                        for c_i in T.serial(c_len):
                                            cid_val = T.cast(
                                                T.min(
                                                    T.max(T.int64(0), T.cast(cand_ub[c_i], "int64")),
                                                    T.int64(vocab_size - 1),
                                                ),
                                                "int32",
                                            )
                                            T.copy(
                                                SuccTable[cid_val, r_start : r_start + r_len],
                                                succ_raw_ub[c_i, 0:r_len],
                                            )

                                        T.tile.cast(hid_fp32_ub, hid_raw_ub, "CAST_NONE", r_tile_pad)
                                        T.tile.cast(pred_fp32_ub, pred_raw_ub, "CAST_NONE", k_tile * r_tile_pad)
                                        T.tile.cast(succ_fp32_ub, succ_raw_ub, "CAST_NONE", k_tile * r_tile_pad)

                                        for p_i, r_j in T.Parallel(k_tile, r_tile_pad):
                                            pred_fp32_ub[p_i, r_j] = pred_fp32_ub[p_i, r_j] * hid_fp32_ub[r_j]
                                        T.tile.cast(pred_raw_ub, pred_fp32_ub, "CAST_RINT", k_tile * r_tile_pad)
                                        T.tile.cast(pred_fp32_ub, pred_raw_ub, "CAST_NONE", k_tile * r_tile_pad)

                                        for p_i in T.serial(p_len):
                                            T.tile.fill(prod_ub, 0.0)
                                            for c_i in T.serial(c_len):
                                                for r_j in T.Parallel(r_tile_pad):
                                                    prod_ub[c_i, r_j] = pred_fp32_ub[p_i, r_j] * succ_fp32_ub[c_i, r_j]
                                            if r_len < r_tile_pad:
                                                for c_i in T.serial(c_len):
                                                    for r_j in T.serial(r_len, r_tile_pad):
                                                        prod_ub[c_i, r_j] = T.float32(0.0)
                                            T.reduce_sum(prod_ub, dot_row_ub, dim=-1)
                                            for c_i in T.serial(c_len):
                                                out_tile_ub[p_i, c_i] = out_tile_ub[p_i, c_i] + dot_row_ub[c_i]

                                    for p_i in T.serial(p_len):
                                        for c_i in T.serial(c_len):
                                            out_tile_ub[p_i, c_i] = out_tile_ub[p_i, c_i] + unary_fp32_ub[c_i]

                                    T.copy(
                                        out_tile_ub[0:p_len, 0:c_len],
                                        Output[pos, p_start : p_start + p_len, c_start : c_start + c_len],
                                    )

        return main

    return _kernel()


@lru_cache(maxsize=64)
def _build_score_edges_cv_kernel(
    vocab_size: int,
    batch: int,
    steps: int,
    top_k: int,
    rank: int,
    anchor_stride: int,
    codebook_dtype: str,
    unary_dtype: str,
    cand_dtype: str,
    anchor_dtype: str,
):
    """Developer-mode CV-Fused TileLang-Ascend kernel using Cube `T.gemm_v0` (16 <= top_k <= 32, 16 <= rank <= 256).

    Follows Ascend910 Developer CV fusion rules (verified on Atlas A3 / tilelang 0.1.4):
    - `threads=1` + single `cid` axis (avoids AUTO_CV_COMBINE splitting 1D hidden/unary/index
      buffers across subcores) and separate `out_ub` epilogue buffer (prevents workspace_3
      copy hoisting from clobbering earlier rows).
    - All 4 `TL_ASCEND_*` pass_configs enabled, `out_idx=[6]` (safe against auto-appended workspaces).
    - `block_k` and `block_r` rounded up to multiples of 16 to satisfy Ascend910
      L0A/L0B/L0C 16x16 fractal requirements.
    """
    import tilelang
    import tilelang.language as T

    total_positions = batch * steps
    block_k = ((top_k + 15) // 16) * 16  # 16 or 32
    block_r = ((rank + 15) // 16) * 16   # multiple of 16, <= 256
    anchor_flat_len = (batch - 1) * anchor_stride + 1
    unary_need_cast = unary_dtype != "float32"

    @tilelang.jit(out_idx=[6], pass_configs=_cv_fusion_pass_configs())
    def _kernel():
        @T.prim_func
        def main(
            PredTable: T.Tensor((vocab_size, rank), codebook_dtype),
            SuccTable: T.Tensor((vocab_size, rank), codebook_dtype),
            CandIds: T.Tensor((total_positions, top_k), cand_dtype),
            UnaryLogits: T.Tensor((total_positions, top_k), unary_dtype),
            Hidden: T.Tensor((total_positions, rank), codebook_dtype),
            AnchorIds: T.Tensor((anchor_flat_len,), anchor_dtype),
            Output: T.Tensor((total_positions, top_k, top_k), "float32"),
        ):
            with T.Kernel(total_positions, threads=1, is_npu=True) as cid:
                req_idx = cid // steps
                step = cid % steps

                # Vector-side shared buffers (UB) & Cube-side shared/fragment buffers (L1/L0C).
                pred_ub = T.alloc_shared((block_k, block_r), codebook_dtype)
                succ_ub = T.alloc_shared((block_k, block_r), codebook_dtype)
                pred_fp32 = T.alloc_shared((block_k, block_r), "float32")
                hid_ub = T.alloc_shared((block_r,), codebook_dtype)
                hid_fp32 = T.alloc_shared((block_r,), "float32")
                weighted_l1 = T.alloc_shared((block_k, block_r), codebook_dtype)
                succ_l1 = T.alloc_shared((block_k, block_r), codebook_dtype)
                edges_l0c = T.alloc_fragment((block_k, block_k), "float32")
                edges_ub = T.alloc_shared((block_k, block_k), "float32")
                out_ub = T.alloc_shared((block_k, block_k), "float32")
                unary_fp32 = T.alloc_shared((block_k,), "float32")
                unary_raw = T.alloc_shared((block_k,), unary_dtype)

                cand_ub = T.alloc_shared((block_k,), cand_dtype)
                pred_id_ub = T.alloc_shared((block_k,), cand_dtype)
                anchor_ub = T.alloc_shared((8,), anchor_dtype)

                T.tile.fill(pred_ub, 0.0)
                T.tile.fill(succ_ub, 0.0)
                T.tile.fill(hid_ub, 0.0)
                T.tile.fill(unary_fp32, 0.0)

                T.copy(CandIds[cid, 0:top_k], cand_ub[0:top_k])
                T.copy(Hidden[cid, 0:rank], hid_ub[0:rank])
                if unary_need_cast:
                    T.copy(UnaryLogits[cid, 0:top_k], unary_raw[0:top_k])
                    T.tile.cast(unary_fp32, unary_raw, "CAST_NONE", block_k)
                else:
                    T.copy(UnaryLogits[cid, 0:top_k], unary_fp32[0:top_k])

                if step == 0:
                    a_off = req_idx * anchor_stride
                    T.copy(AnchorIds[a_off : a_off + 1], anchor_ub[0:1])
                    anc = T.cast(
                        T.min(T.max(T.int64(0), T.cast(anchor_ub[0], "int64")), T.int64(vocab_size - 1)), "int32"
                    )
                    for p_i in T.serial(top_k):
                        T.copy(PredTable[anc, 0:rank], pred_ub[p_i, 0:rank])
                else:
                    T.copy(CandIds[cid - 1, 0:top_k], pred_id_ub[0:top_k])
                    for p_i in T.serial(top_k):
                        pid = T.cast(
                            T.min(T.max(T.int64(0), T.cast(pred_id_ub[p_i], "int64")), T.int64(vocab_size - 1)),
                            "int32",
                        )
                        T.copy(PredTable[pid, 0:rank], pred_ub[p_i, 0:rank])

                for c_i in T.serial(top_k):
                    cid_val = T.cast(
                        T.min(T.max(T.int64(0), T.cast(cand_ub[c_i], "int64")), T.int64(vocab_size - 1)), "int32"
                    )
                    T.copy(SuccTable[cid_val, 0:rank], succ_ub[c_i, 0:rank])

                # Weighted predecessors with exact vLLM #64916 FP32->dtype rounding.
                T.tile.cast(hid_fp32, hid_ub, "CAST_NONE", block_r)
                T.tile.cast(pred_fp32, pred_ub, "CAST_NONE", block_k * block_r)
                for p_i, r_j in T.Parallel(block_k, block_r):
                    pred_fp32[p_i, r_j] = pred_fp32[p_i, r_j] * hid_fp32[r_j]
                T.tile.cast(pred_ub, pred_fp32, "CAST_RINT", block_k * block_r)

                # Direct on-chip handoff to Cube (AUTO_CV_COMBINE / AUTO_CV_SYNC inserts staging/sync).
                T.copy(pred_ub, weighted_l1)
                T.copy(succ_ub, succ_l1)
                T.gemm_v0(weighted_l1, succ_l1, edges_l0c, transpose_B=True, init=True)
                T.copy(edges_l0c, edges_ub)

                for p_i, c_j in T.Parallel(block_k, block_k):
                    out_ub[p_i, c_j] = edges_ub[p_i, c_j] + unary_fp32[c_j]

                T.copy(out_ub[0:top_k, 0:top_k], Output[cid, 0:top_k, 0:top_k])

        return main

    return _kernel()


def dflash2_score_edges_tilelang(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    mode: str = "auto",
) -> torch.Tensor:
    """Execute TileLang-Ascend fused DFlash2 candidate-edge scoring on NPU.

    Args:
        mode: `"auto"` (selects Cube CV-fusion for 16 <= top_k <= 32 & 16 <= rank <= 256,
              Pure-Vector AIV otherwise), `"vector"`, or `"cube"`.
    """
    batch, steps, top_k = candidate_ids.shape
    if batch == 0 or steps == 0 or top_k == 0:
        return candidate_ids.new_empty((batch, steps, top_k, top_k), dtype=torch.float32)

    vocab_size, rank = predecessor_table.shape
    if not predecessor_table.is_contiguous() or not successor_table.is_contiguous():
        raise ValueError("predecessor_table and successor_table must be contiguous")
    if not (candidate_ids.is_contiguous() and unary_logits.is_contiguous() and hidden.is_contiguous()):
        raise ValueError(
            "dflash2_score_edges_tilelang requires contiguous candidate_ids, unary_logits, and hidden "
            "(zero-copy host contract; non-contiguous inputs should fall back to CATLASS or reference)"
        )

    codebook_dtype = _TORCH_TO_TL_DTYPE[predecessor_table.dtype]
    unary_dtype = _TORCH_TO_TL_DTYPE[unary_logits.dtype]
    cand_dtype = _TORCH_TO_TL_DTYPE[candidate_ids.dtype]
    anchor_dtype = _TORCH_TO_TL_DTYPE[anchor_token_ids.dtype]
    anchor_stride = anchor_token_ids.stride(0)

    total_positions = batch * steps
    # Metadata-only views (zero copy, exact same storage/data_ptr).
    cand_2d = candidate_ids.view(total_positions, top_k)
    unary_2d = unary_logits.view(total_positions, top_k)
    hidden_2d = hidden.view(total_positions, rank)
    anchor_flat = _zero_copy_flat_view(anchor_token_ids, (batch - 1) * anchor_stride + 1)

    can_use_cv = 16 <= top_k <= _MAX_CV_TOP_K and 16 <= rank <= _MAX_CV_RANK
    use_cv = (mode == "cube" and can_use_cv) or (mode == "auto" and can_use_cv)

    if use_cv:
        kernel = _build_score_edges_cv_kernel(
            vocab_size,
            batch,
            steps,
            top_k,
            rank,
            anchor_stride,
            codebook_dtype,
            unary_dtype,
            cand_dtype,
            anchor_dtype,
        )
    else:
        core_num = _get_cube_core_num(candidate_ids.device)
        kernel = _build_score_edges_vector_kernel(
            vocab_size,
            batch,
            steps,
            top_k,
            rank,
            anchor_stride,
            codebook_dtype,
            unary_dtype,
            cand_dtype,
            anchor_dtype,
            core_num,
        )

    out_3d = kernel(predecessor_table, successor_table, cand_2d, unary_2d, hidden_2d, anchor_flat)
    return out_3d.view(batch, steps, top_k, top_k)


def dflash2_score_edges_tilelang_fake(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    mode: str = "auto",
) -> torch.Tensor:
    batch, steps, top_k = candidate_ids.shape
    return candidate_ids.new_empty((batch, steps, top_k, top_k), dtype=torch.float32)


direct_register_custom_op(
    op_name="ascend_dflash2_score_edges_tilelang",
    op_func=dflash2_score_edges_tilelang,
    fake_impl=dflash2_score_edges_tilelang_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
