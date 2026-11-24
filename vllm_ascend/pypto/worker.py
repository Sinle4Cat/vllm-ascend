#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""vLLM-Ascend Worker subclass integrating PyPTO V14 SHMEM Mega-Kernels for Qwen3-Next W8A8 TP=4 + DSpark.

Strictly optimizes ONLY the target verify path (DSpark draft model remains 100% native vLLM-Ascend).
Defaults to V14-2K-Turbo (`kernel_mode="2k"`, `batch_sizes=(8,)`, `enable_mixed=False`), saving ~3.9 GiB/card
vs 9-kernel 3K while matching native GSM8K accuracy (96.74%) and accelerating decode TPOT by 14-26%.

Enable via either:
  1. `VLLM_ASCEND_ENABLE_PYPTO_V14=1 vllm serve ...` (automatic worker selection in platform.py)
  2. `vllm serve --worker-cls vllm_ascend.pypto.worker.PyptoV14Worker ...`
"""

from collections.abc import Mapping
import json
import os
from pathlib import Path
from typing import Any

import torch

from vllm_ascend.pypto.v14_extension import PyptoTP4V14Extension
from vllm_ascend.worker.worker import NPUWorker


def parse_pypto_v14_env_config(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Parse PyPTO V14 runtime configuration from environment variables."""
    src = os.environ if env is None else env
    bs_env = src.get("PYPTO_V14_BATCH_SIZES", "8")
    batch_sizes = tuple(sorted({int(x) for x in bs_env.split(",") if x.strip()}))
    if not batch_sizes or any(b <= 0 for b in batch_sizes):
        raise ValueError(f"PYPTO_V14_BATCH_SIZES must contain positive integers, got {bs_env!r}")

    kernel_mode = src.get("PYPTO_V14_KERNEL_MODE", "2k").strip().lower()
    if kernel_mode not in ("3k", "2k", "1k"):
        raise ValueError(f"PYPTO_V14_KERNEL_MODE must be one of '2k', '1k', '3k', got {kernel_mode!r}")

    return {
        "batch_sizes": batch_sizes,
        "q_len": 0,
        "max_seq": int(src.get("PYPTO_V14_MAX_SEQ", "33792")),
        "sched_mode": int(src.get("PYPTO_V14_SCHED_MODE", "1")),
        "stitch_max": int(src.get("PYPTO_V14_STITCH_MAX", "6")),
        "use_npugraph": True,
        "verify_steps": int(src.get("PYPTO_V14_VERIFY_STEPS", "0")),
        "record_events": src.get("PYPTO_V14_RECORD_EVENTS", "0") == "1",
        "fast_gdn_metadata": src.get("PYPTO_V14_FAST_GDN", "1") == "1",
        "use_prep_graph": src.get("PYPTO_V14_PREP_GRAPH", "1") == "1",
        "enable_mixed": src.get("PYPTO_V14_MIXED", "0") == "1",
        "mixed_max_tokens": int(src.get("PYPTO_V14_MIXED_MAX_T", "128")),
        "verify_mixed_steps": int(src.get("PYPTO_V14_VERIFY_MIXED_STEPS", "0")),
        "kernel_mode": kernel_mode,
    }


class PyptoV14Worker(NPUWorker, PyptoTP4V14Extension):
    """NPUWorker with PyPTO V14 SHMEM Mega-Kernel target-verify acceleration."""

    def init_device(self):
        super().init_device()
        torch.npu.matmul.allow_hf32 = False
        torch.npu.conv.allow_hf32 = False

    def compile_or_warm_up_model(self):
        res = super().compile_or_warm_up_model()
        cfg = parse_pypto_v14_env_config()
        info = self.install_pypto_v14(**cfg)
        stat_dir = os.environ.get("PYPTO_V14_STAT_DIR") or os.environ.get("PYPTO_V12_STAT_DIR")
        if stat_dir:
            p = Path(stat_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / f"install-rank{self.rank}.json").write_text(json.dumps(info, indent=2) + "\n")
        return res

    def dump_pypto_stats(self, tag: str = "final") -> dict[str, Any]:
        st = self.pop_pypto_stats()
        summary = {
            "rank": self.rank,
            "tag": tag,
            "decode_hits": st["decode_hits"],
            "mixed_hits": st.get("mixed_hits", 0),
            "mixed_pd_hits": st.get("mixed_pd_hits", 0),
            "native_prefill_hits": st.get("native_prefill_hits", 0),
            "fallback_hits": st["fallback_hits"],
            "fast_gdn_meta_hits": st["fast_gdn_meta_hits"],
            "fast_spec_meta_hits": st["fast_spec_meta_hits"],
            "prep_graph_hits": st["prep_graph_hits"],
            "avg_accepted_toks": st["avg_accepted_toks"],
            "verify_logs": st["verify_logs"],
            "mem_free_gb": round(torch.npu.mem_get_info()[0] / 1024**3, 3),
        }
        stat_dir = os.environ.get("PYPTO_V14_STAT_DIR") or os.environ.get("PYPTO_V12_STAT_DIR")
        if stat_dir:
            p = Path(stat_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / f"stats-{tag}-rank{self.rank}.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    def shutdown(self) -> None:
        try:
            self.cleanup_pypto_v14()
        finally:
            super().shutdown()


# Backward-compatible alias for legacy launch scripts
PyptoK7Worker = PyptoV14Worker

__all__ = [
    "PyptoV14Worker",
    "PyptoK7Worker",
    "parse_pypto_v14_env_config",
]
