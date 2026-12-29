# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""PyPTO V14 Ultra-Mega SHMEM + Zero-Copy FRACTAL_NZ Decode Engine (from 091e4379).

Provides pure PyPTO in-kernel SHMEM mega-kernels (`K_GDN2GDN_MEGA`, `K_GDN2FA_MEGA`,
`K_FA2GDN_MEGA`) and vLLM-Ascend v0.30.0 `PyptoTP4V14Extension` for Qwen3.8-27B-W8A8
TP=4 + DSpark K=7 target verification.
"""

from .vllm_tp4_v14_ext import (
    PyptoTP4V14Extension,
    apply_default_pypto_runtime_env,
)

__all__ = [
    "PyptoTP4V14Extension",
    "apply_default_pypto_runtime_env",
]
