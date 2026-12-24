#
# Copyright (c) 2026 The xLLM & vLLM-Ascend Authors. All Rights Reserved.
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
"""PyPTO v7 Full-Model Runtime integration for vLLM-Ascend v0.30.0.

Provides opt-in integration (`VLLM_ASCEND_ENABLE_PYPTO=1` or
`--worker-cls vllm_ascend.pypto.worker.GdnPyPtoWorker`) combining:
  - PyPtoPrefillMegaEngine (2-stream Cube || Direct-IPC HCCS Mode 4 SP,
    persistent sharded residual, Mode 7 SigmoidGate+DynQuant, streaming Layer 63 aux gather)
  - PyPTO V14-2K SHMEM Ultra-Mega Decode (buckets=[1,4,8], MegaGdnMtpDecode + Layer 63 P2P,
    zero-copy FRACTAL_NZ weights, zero-copy LBNHC KV writes, _V14OrTargetAclGraphRouter)
  - Target ACLGraph & DSpark-7 draft fusions backed by xllm_ops/gdn_pypto_runtime (`_gdn_pypto_ext`)
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_ascend.pypto.pypto_prefill_mega import (
        PyPtoPrefillMegaEngine,
        try_build_prefill_mega_engine,
    )
    from vllm_ascend.pypto.pypto_v14_decode import PyptoTP4V14Extension
    from vllm_ascend.pypto.worker import GdnPyPtoWorker

__all__ = [
    "GdnPyPtoWorker",
    "PyPtoPrefillMegaEngine",
    "try_build_prefill_mega_engine",
    "PyptoTP4V14Extension",
]


def __getattr__(name: str):
    if name == "GdnPyPtoWorker":
        from vllm_ascend.pypto.worker import GdnPyPtoWorker

        return GdnPyPtoWorker
    if name in ("PyPtoPrefillMegaEngine", "try_build_prefill_mega_engine"):
        from vllm_ascend.pypto.pypto_prefill_mega import (
            PyPtoPrefillMegaEngine,
            try_build_prefill_mega_engine,
        )

        return (
            PyPtoPrefillMegaEngine
            if name == "PyPtoPrefillMegaEngine"
            else try_build_prefill_mega_engine
        )
    if name == "PyptoTP4V14Extension":
        from vllm_ascend.pypto.pypto_v14_decode import PyptoTP4V14Extension

        return PyptoTP4V14Extension
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
