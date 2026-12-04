# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused DFlash2 grouped causal convolution implemented in TileLang-Ascend (A2/A3).

Design notes (Ascend910 / NpuArch=2201):
- Pure Vector kernel: enables only TL_ASCEND_AUTO_SYNC and TL_ASCEND_MEMORY_PLANNING.
- Host-side zero-copy compliance: non-contiguous `delta` (sliced from
  `[rows, 2, taps, num_groups]`) and strided `x` / `base` are passed as metadata-only
  1D views sharing exact `storage()` and `data_ptr()`, with strides compiled in as
  JIT integer constants (zero `.contiguous()`, zero `.to()`, zero aclnn copies).
- Cross-request NaN/Inf isolation: taps with `pos < tap` are skipped by scalar control
  flow rather than multiplied by 0, preserving exact semantics of vllm-ascend #23193.
- Two specialized paths with complete coverage:
  1. Aligned fast path (`group_size <= 512` and `group_size % 8 == 0`): processes
     `G_TILE` contiguous groups per UB tile using 2D `T.Parallel` row broadcast and
     fused `T.tile.mul_add_dst`.
  2. Generic fallback path (all other `group_size > 0`, e.g. odd `group_size=11` or
     `group_size > 512`): processes chunked slices via `BufferRegion` `T.copy`.
"""

from functools import lru_cache
from typing import Any

import torch
from vllm.utils.torch_utils import direct_register_custom_op

_TORCH_TO_TL_DTYPE: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

_DEFAULT_CORE_NUM = 20  # Fallback for Atlas A2 (910B4); dynamically queried per device below.
_VEC_NUM = 2
_MAX_TILE_CH = 512
_FALLBACK_CH_TILE = 256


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


def _zero_copy_flat_view(tensor: torch.Tensor, flat_numel: int) -> torch.Tensor:
    """Create a metadata-only 1D view sharing storage and data_ptr with `tensor`."""
    return torch.as_strided(tensor, (flat_numel,), (1,))


@lru_cache(maxsize=64)
def _build_grouped_conv_aligned_kernel(
    num_rows: int,
    num_channels: int,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    delta_stride_row: int,
    delta_stride_tap: int,
    dtype_str: str,
    core_num: int,
):
    """Pure-Vector TileLang-Ascend kernel for contiguous X/Base and 8-aligned group_size <= 512."""
    import tilelang
    import tilelang.language as T

    eff_taps = min(taps, block_size)
    g_tile = min(num_groups, max(1, _MAX_TILE_CH // group_size))
    # Guarantee (g_tile_pad * group_size) % 16 == 0 for Ascend910 T.tile.cast 16-element alignment.
    g_tile_pad = g_tile if (g_tile * group_size) % 16 == 0 else g_tile + 1
    g_tile_align = ((g_tile_pad + 15) // 16) * 16
    num_g_tiles = (num_groups + g_tile - 1) // g_tile
    total_tasks = num_rows * num_g_tiles
    total_vcores = core_num * _VEC_NUM
    tasks_per_vcore = (total_tasks + total_vcores - 1) // total_vcores

    delta_flat_len = (num_rows - 1) * delta_stride_row + (taps - 1) * delta_stride_tap + num_groups
    need_cast = dtype_str != "float32"

    @tilelang.jit(out_idx=[3], pass_configs=_pure_vec_pass_configs())
    def _kernel():
        @T.prim_func
        def main(
            X: T.Tensor((num_rows, num_groups, group_size), dtype_str),
            Delta: T.Tensor((delta_flat_len,), dtype_str),
            Base: T.Tensor((taps, num_groups, group_size), dtype_str),
            Out: T.Tensor((num_rows, num_groups, group_size), dtype_str),
        ):
            with T.Kernel(core_num, is_npu=True) as (cid, vid):
                v_id = cid * _VEC_NUM + vid

                x_fp32_ub = T.alloc_ub((g_tile_pad, group_size), "float32")
                base_fp32_ub = T.alloc_ub((g_tile_pad, group_size), "float32")
                delta_fp32_ub = T.alloc_ub((g_tile_align,), "float32")
                delta_exp_ub = T.alloc_ub((g_tile_pad, group_size), "float32")
                bcast_tmp_ub = T.alloc_ub((g_tile_pad * group_size * 2,), "uint8")
                coeff_ub = T.alloc_ub((g_tile_pad, group_size), "float32")
                acc_ub = T.alloc_ub((g_tile_pad, group_size), "float32")

                x_raw_ub = T.alloc_ub((g_tile_pad, group_size), dtype_str)
                base_raw_ub = T.alloc_ub((g_tile_pad, group_size), dtype_str)
                delta_raw_ub = T.alloc_ub((g_tile_align,), dtype_str)
                out_raw_ub = T.alloc_ub((g_tile_pad, group_size), dtype_str)

                for local_t in T.serial(tasks_per_vcore):
                    task = v_id + local_t * total_vcores
                    if task < total_tasks:
                        row = task // num_g_tiles
                        g_tile_idx = task % num_g_tiles
                        g_start = g_tile_idx * g_tile
                        valid_g = T.min(g_tile, num_groups - g_start)
                        pos = row % block_size

                        # Tap 0 (always active).
                        d_off0 = row * delta_stride_row + g_start
                        if need_cast:
                            T.copy(X[row, g_start : g_start + valid_g, 0:group_size], x_raw_ub[0:valid_g, 0:group_size])
                            T.copy(
                                Base[0, g_start : g_start + valid_g, 0:group_size],
                                base_raw_ub[0:valid_g, 0:group_size],
                            )
                            T.copy(Delta[d_off0 : d_off0 + valid_g], delta_raw_ub[0:valid_g])
                            T.tile.cast(x_fp32_ub, x_raw_ub, "CAST_NONE", g_tile_pad * group_size)
                            T.tile.cast(base_fp32_ub, base_raw_ub, "CAST_NONE", g_tile_pad * group_size)
                            T.tile.cast(delta_fp32_ub, delta_raw_ub, "CAST_NONE", g_tile_align)
                        else:
                            T.copy(
                                X[row, g_start : g_start + valid_g, 0:group_size],
                                x_fp32_ub[0:valid_g, 0:group_size],
                            )
                            T.copy(
                                Base[0, g_start : g_start + valid_g, 0:group_size],
                                base_fp32_ub[0:valid_g, 0:group_size],
                            )
                            T.copy(Delta[d_off0 : d_off0 + valid_g], delta_fp32_ub[0:valid_g])

                        T.tile.broadcast(delta_exp_ub, delta_fp32_ub[0:g_tile_pad], tmp=bcast_tmp_ub)
                        T.tile.add(coeff_ub, base_fp32_ub, delta_exp_ub)
                        T.tile.mul(acc_ub, coeff_ub, x_fp32_ub)

                        # Causal taps 1 .. eff_taps - 1; skip entirely when pos < tap
                        # so cross-request NaN/Inf values cannot contaminate this row.
                        for tap in T.serial(1, eff_taps):
                            if pos >= tap:
                                d_off = row * delta_stride_row + tap * delta_stride_tap + g_start
                                if need_cast:
                                    T.copy(
                                        X[row - tap, g_start : g_start + valid_g, 0:group_size],
                                        x_raw_ub[0:valid_g, 0:group_size],
                                    )
                                    T.copy(
                                        Base[tap, g_start : g_start + valid_g, 0:group_size],
                                        base_raw_ub[0:valid_g, 0:group_size],
                                    )
                                    T.copy(Delta[d_off : d_off + valid_g], delta_raw_ub[0:valid_g])
                                    T.tile.cast(x_fp32_ub, x_raw_ub, "CAST_NONE", g_tile_pad * group_size)
                                    T.tile.cast(base_fp32_ub, base_raw_ub, "CAST_NONE", g_tile_pad * group_size)
                                    T.tile.cast(delta_fp32_ub, delta_raw_ub, "CAST_NONE", g_tile_align)
                                else:
                                    T.copy(
                                        X[row - tap, g_start : g_start + valid_g, 0:group_size],
                                        x_fp32_ub[0:valid_g, 0:group_size],
                                    )
                                    T.copy(
                                        Base[tap, g_start : g_start + valid_g, 0:group_size],
                                        base_fp32_ub[0:valid_g, 0:group_size],
                                    )
                                    T.copy(Delta[d_off : d_off + valid_g], delta_fp32_ub[0:valid_g])

                                T.tile.broadcast(delta_exp_ub, delta_fp32_ub[0:g_tile_pad], tmp=bcast_tmp_ub)
                                T.tile.add(coeff_ub, base_fp32_ub, delta_exp_ub)
                                T.tile.mul_add_dst(acc_ub, coeff_ub, x_fp32_ub)

                        if need_cast:
                            T.tile.cast(out_raw_ub, acc_ub, "CAST_RINT", g_tile_pad * group_size)
                            T.copy(
                                out_raw_ub[0:valid_g, 0:group_size],
                                Out[row, g_start : g_start + valid_g, 0:group_size],
                            )
                        else:
                            T.copy(
                                acc_ub[0:valid_g, 0:group_size],
                                Out[row, g_start : g_start + valid_g, 0:group_size],
                            )

        return main

    return _kernel()


@lru_cache(maxsize=64)
def _build_grouped_conv_generic_kernel(
    num_rows: int,
    num_channels: int,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
    x_stride_row: int,
    delta_stride_row: int,
    delta_stride_tap: int,
    base_stride_tap: int,
    dtype_str: str,
    core_num: int,
):
    """Generic Pure-Vector TileLang-Ascend fallback covering arbitrary group_size and strided X/Base."""
    import tilelang
    import tilelang.language as T

    eff_taps = min(taps, block_size)
    ch_tile = min(group_size, _FALLBACK_CH_TILE)
    # 16-element alignment satisfies both 32B UB alignment and T.tile.cast alignment.
    ch_tile_pad = ((ch_tile + 15) // 16) * 16
    chunks_per_group = (group_size + ch_tile - 1) // ch_tile
    total_group_chunks = num_groups * chunks_per_group
    total_tasks = num_rows * total_group_chunks
    total_vcores = core_num * _VEC_NUM
    tasks_per_vcore = (total_tasks + total_vcores - 1) // total_vcores

    x_flat_len = (num_rows - 1) * x_stride_row + num_channels
    delta_flat_len = (num_rows - 1) * delta_stride_row + (taps - 1) * delta_stride_tap + num_groups
    base_flat_len = (taps - 1) * base_stride_tap + num_channels
    need_cast = dtype_str != "float32"

    @tilelang.jit(out_idx=[3], pass_configs=_pure_vec_pass_configs())
    def _kernel():
        @T.prim_func
        def main(
            X: T.Tensor((x_flat_len,), dtype_str),
            Delta: T.Tensor((delta_flat_len,), dtype_str),
            Base: T.Tensor((base_flat_len,), dtype_str),
            Out: T.Tensor((num_rows, num_channels), dtype_str),
        ):
            with T.Kernel(core_num, is_npu=True) as (cid, vid):
                v_id = cid * _VEC_NUM + vid

                x_fp32_ub = T.alloc_ub((ch_tile_pad,), "float32")
                base_fp32_ub = T.alloc_ub((ch_tile_pad,), "float32")
                delta_fp32_ub = T.alloc_ub((16,), "float32")
                coeff_ub = T.alloc_ub((ch_tile_pad,), "float32")
                acc_ub = T.alloc_ub((ch_tile_pad,), "float32")

                x_raw_ub = T.alloc_ub((ch_tile_pad,), dtype_str)
                base_raw_ub = T.alloc_ub((ch_tile_pad,), dtype_str)
                delta_raw_ub = T.alloc_ub((16,), dtype_str)
                out_raw_ub = T.alloc_ub((ch_tile_pad,), dtype_str)

                for local_t in T.serial(tasks_per_vcore):
                    task = v_id + local_t * total_vcores
                    if task < total_tasks:
                        row = task // total_group_chunks
                        rem = task % total_group_chunks
                        g_idx = rem // chunks_per_group
                        chunk_idx = rem % chunks_per_group
                        in_g_off = chunk_idx * ch_tile
                        valid_c = T.min(ch_tile, group_size - in_g_off)
                        ch_start = g_idx * group_size + in_g_off
                        pos = row % block_size

                        # Tap 0
                        x_off0 = row * x_stride_row + ch_start
                        d_off0 = row * delta_stride_row + g_idx
                        b_off0 = ch_start
                        if need_cast:
                            T.copy(X[x_off0 : x_off0 + valid_c], x_raw_ub[0:valid_c])
                            T.copy(Base[b_off0 : b_off0 + valid_c], base_raw_ub[0:valid_c])
                            T.copy(Delta[d_off0 : d_off0 + 1], delta_raw_ub[0:1])
                            T.tile.cast(x_fp32_ub, x_raw_ub, "CAST_NONE", ch_tile_pad)
                            T.tile.cast(base_fp32_ub, base_raw_ub, "CAST_NONE", ch_tile_pad)
                            T.tile.cast(delta_fp32_ub, delta_raw_ub, "CAST_NONE", 16)
                        else:
                            T.copy(X[x_off0 : x_off0 + valid_c], x_fp32_ub[0:valid_c])
                            T.copy(Base[b_off0 : b_off0 + valid_c], base_fp32_ub[0:valid_c])
                            T.copy(Delta[d_off0 : d_off0 + 1], delta_fp32_ub[0:1])

                        d_val0 = delta_fp32_ub[0]
                        T.tile.add(coeff_ub, base_fp32_ub, d_val0)
                        T.tile.mul(acc_ub, coeff_ub, x_fp32_ub)

                        for tap in T.serial(1, eff_taps):
                            if pos >= tap:
                                x_off = (row - tap) * x_stride_row + ch_start
                                d_off = row * delta_stride_row + tap * delta_stride_tap + g_idx
                                b_off = tap * base_stride_tap + ch_start
                                if need_cast:
                                    T.copy(X[x_off : x_off + valid_c], x_raw_ub[0:valid_c])
                                    T.copy(Base[b_off : b_off + valid_c], base_raw_ub[0:valid_c])
                                    T.copy(Delta[d_off : d_off + 1], delta_raw_ub[0:1])
                                    T.tile.cast(x_fp32_ub, x_raw_ub, "CAST_NONE", ch_tile_pad)
                                    T.tile.cast(base_fp32_ub, base_raw_ub, "CAST_NONE", ch_tile_pad)
                                    T.tile.cast(delta_fp32_ub, delta_raw_ub, "CAST_NONE", 16)
                                else:
                                    T.copy(X[x_off : x_off + valid_c], x_fp32_ub[0:valid_c])
                                    T.copy(Base[b_off : b_off + valid_c], base_fp32_ub[0:valid_c])
                                    T.copy(Delta[d_off : d_off + 1], delta_fp32_ub[0:1])

                                d_val = delta_fp32_ub[0]
                                T.tile.add(coeff_ub, base_fp32_ub, d_val)
                                T.tile.mul_add_dst(acc_ub, coeff_ub, x_fp32_ub)

                        if need_cast:
                            T.tile.cast(out_raw_ub, acc_ub, "CAST_RINT", ch_tile_pad)
                            T.copy(out_raw_ub[0:valid_c], Out[row, ch_start : ch_start + valid_c])
                        else:
                            T.copy(acc_ub[0:valid_c], Out[row, ch_start : ch_start + valid_c])

        return main

    return _kernel()


def dflash2_grouped_conv_tilelang(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    """Execute TileLang-Ascend fused DFlash2 grouped convolution on NPU."""
    num_rows, num_channels = x.shape
    if num_rows == 0 or num_channels == 0:
        return torch.empty_like(x)

    if x.dtype not in _TORCH_TO_TL_DTYPE:
        raise ValueError(f"Unsupported dtype {x.dtype} for dflash2_grouped_conv_tilelang")
    if x.stride(1) != 1 or delta.stride(2) != 1 or base.stride(1) != 1:
        raise ValueError("Innermost dimension of x, delta, and base must be contiguous (stride == 1)")

    taps = base.shape[0]
    num_groups = num_channels // group_size
    x_stride_row = x.stride(0)
    delta_stride_row = delta.stride(0)
    delta_stride_tap = delta.stride(1)
    base_stride_tap = base.stride(0)
    dtype_str = _TORCH_TO_TL_DTYPE[x.dtype]

    delta_flat = _zero_copy_flat_view(
        delta, (num_rows - 1) * delta_stride_row + (taps - 1) * delta_stride_tap + num_groups
    )

    core_num = _get_cube_core_num(x.device)
    use_aligned = (
        group_size <= _MAX_TILE_CH
        and (group_size % 8 == 0)
        and x.is_contiguous()
        and base.is_contiguous()
    )
    if use_aligned:
        kernel = _build_grouped_conv_aligned_kernel(
            num_rows,
            num_channels,
            block_size,
            num_groups,
            group_size,
            taps,
            delta_stride_row,
            delta_stride_tap,
            dtype_str,
            core_num,
        )
        # Metadata-only views (zero copy, exact same storage/data_ptr).
        x_3d = x.view(num_rows, num_groups, group_size)
        base_3d = base.view(taps, num_groups, group_size)
        out_3d = kernel(x_3d, delta_flat, base_3d)
        return out_3d.view(num_rows, num_channels)

    x_flat = _zero_copy_flat_view(x, (num_rows - 1) * x_stride_row + num_channels)
    base_flat = _zero_copy_flat_view(base, (taps - 1) * base_stride_tap + num_channels)
    kernel = _build_grouped_conv_generic_kernel(
        num_rows,
        num_channels,
        block_size,
        num_groups,
        group_size,
        taps,
        x_stride_row,
        delta_stride_row,
        delta_stride_tap,
        base_stride_tap,
        dtype_str,
        core_num,
    )
    return kernel(x_flat, delta_flat, base_flat)


def dflash2_grouped_conv_tilelang_fake(
    x: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    group_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="ascend_dflash2_grouped_conv_tilelang",
    op_func=dflash2_grouped_conv_tilelang,
    fake_impl=dflash2_grouped_conv_tilelang_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
