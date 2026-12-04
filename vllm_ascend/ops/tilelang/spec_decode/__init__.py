# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""TileLang-Ascend (Ascend910 / Atlas A2 & A3) DFlash2 kernels."""

from vllm_ascend.ops.tilelang.spec_decode.dflash2_grouped_conv import (
    dflash2_grouped_conv_tilelang,
    dflash2_grouped_conv_tilelang_fake,
)
from vllm_ascend.ops.tilelang.spec_decode.dflash2_score_edges import (
    dflash2_score_edges_tilelang,
    dflash2_score_edges_tilelang_fake,
)

__all__ = [
    "dflash2_grouped_conv_tilelang",
    "dflash2_grouped_conv_tilelang_fake",
    "dflash2_score_edges_tilelang",
    "dflash2_score_edges_tilelang_fake",
]
