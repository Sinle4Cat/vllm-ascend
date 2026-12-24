# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Adaptive 2-Regime PyPTO Prefill Mega-Kernel Engine for Qwen3.5 / Qwen3.8 on Ascend 910B."""

from .pypto_prefill_mega_engine import PyPtoPrefillMegaEngine, try_build_prefill_mega_engine

__all__ = ["PyPtoPrefillMegaEngine", "try_build_prefill_mega_engine"]
