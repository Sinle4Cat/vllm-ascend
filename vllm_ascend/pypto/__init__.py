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
"""PyPTO V14 SHMEM Mega-Kernel integration for vLLM-Ascend (Qwen3-Next W8A8 TP=4 + DSpark)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_ascend.pypto.v14_extension import PyptoTP4V14Extension
    from vllm_ascend.pypto.worker import PyptoK7Worker, PyptoV14Worker

__all__ = [
    "PyptoTP4V14Extension",
    "PyptoV14Worker",
    "PyptoK7Worker",
]


def __getattr__(name: str):
    if name == "PyptoTP4V14Extension":
        from vllm_ascend.pypto.v14_extension import PyptoTP4V14Extension

        return PyptoTP4V14Extension
    if name in ("PyptoV14Worker", "PyptoK7Worker"):
        from vllm_ascend.pypto.worker import PyptoK7Worker, PyptoV14Worker

        return PyptoV14Worker if name == "PyptoV14Worker" else PyptoK7Worker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
