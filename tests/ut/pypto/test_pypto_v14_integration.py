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
"""Unit tests for vllm_ascend.pypto V14 integration (CPU-only, no NPU required)."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

import vllm_ascend.envs as envs_ascend
from vllm_ascend.device.hardware_profile import HardwareCapability
from vllm_ascend.pypto.v14_extension import plan_uniform_mixed_chunks
from vllm_ascend.pypto.worker import (
    PyptoK7Worker,
    PyptoV14Worker,
    parse_pypto_v14_env_config,
)


class TestPyptoV14EnvAndConfig:
    def test_env_flag_default_disabled(self, monkeypatch):
        monkeypatch.delenv("VLLM_ASCEND_ENABLE_PYPTO_V14", raising=False)
        assert envs_ascend.VLLM_ASCEND_ENABLE_PYPTO_V14 is False

    def test_env_flag_enabled(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_ENABLE_PYPTO_V14", "1")
        assert envs_ascend.VLLM_ASCEND_ENABLE_PYPTO_V14 is True

    def test_env_flag_rejects_invalid(self, monkeypatch):
        monkeypatch.setenv("VLLM_ASCEND_ENABLE_PYPTO_V14", "yes")
        with pytest.raises(ValueError, match="VLLM_ASCEND_ENABLE_PYPTO_V14"):
            _ = envs_ascend.VLLM_ASCEND_ENABLE_PYPTO_V14

    def test_parse_defaults_match_2k_turbo_b8_nomix(self):
        cfg = parse_pypto_v14_env_config({})
        assert cfg["kernel_mode"] == "2k"
        assert cfg["batch_sizes"] == (8,)
        assert cfg["enable_mixed"] is False
        assert cfg["use_npugraph"] is True
        assert cfg["fast_gdn_metadata"] is True
        assert cfg["use_prep_graph"] is True

    def test_parse_custom_1k_b18(self):
        cfg = parse_pypto_v14_env_config(
            {
                "PYPTO_V14_KERNEL_MODE": "1K",
                "PYPTO_V14_BATCH_SIZES": "8,1,8",
                "PYPTO_V14_MIXED": "1",
                "PYPTO_V14_MIXED_MAX_T": "96",
            }
        )
        assert cfg["kernel_mode"] == "1k"
        assert cfg["batch_sizes"] == (1, 8)
        assert cfg["enable_mixed"] is True
        assert cfg["mixed_max_tokens"] == 96

    def test_parse_rejects_bad_kernel_mode(self):
        with pytest.raises(ValueError, match="PYPTO_V14_KERNEL_MODE"):
            parse_pypto_v14_env_config({"PYPTO_V14_KERNEL_MODE": "4k"})

    def test_parse_rejects_bad_batch_sizes(self):
        with pytest.raises(ValueError, match="PYPTO_V14_BATCH_SIZES"):
            parse_pypto_v14_env_config({"PYPTO_V14_BATCH_SIZES": "0"})

    def test_worker_alias_and_exports(self):
        import vllm_ascend.pypto as pypto_pkg

        assert pypto_pkg.PyptoV14Worker is PyptoV14Worker
        assert pypto_pkg.PyptoK7Worker is PyptoV14Worker
        assert PyptoK7Worker is PyptoV14Worker


class TestUniformMixedChunkPlanner:
    @pytest.mark.parametrize(
        ("total_tokens", "avail_ts", "expected"),
        [
            (6, (8, 64), [(0, 6, 8)]),
            (8, (8, 64), [(0, 8, 8)]),
            (40, (8, 64), [(0, 40, 64)]),
            (64, (8, 64), [(0, 64, 64)]),
            # Multi-chunk MUST use uniform max_cap=64 (never [64, 8] or [64, 32])
            (65, (8, 64), [(0, 64, 64), (64, 65, 64)]),
            (72, (8, 64), [(0, 64, 64), (64, 72, 64)]),
            (88, (8, 32, 64), [(0, 64, 64), (64, 88, 64)]),
            (128, (8, 64), [(0, 64, 64), (64, 128, 64)]),
            (130, (8, 64), [(0, 64, 64), (64, 128, 64), (128, 130, 64)]),
        ],
    )
    def test_uniform_bucket_invariants(self, total_tokens, avail_ts, expected):
        chunks = plan_uniform_mixed_chunks(total_tokens, avail_ts)
        assert chunks == expected
        caps = {cap for _, _, cap in chunks}
        assert len(caps) == 1, f"Cross-bucket SHMEM overlap risk: got mixed caps {caps}"
        assert chunks[0][0] == 0
        assert chunks[-1][1] == total_tokens
        for (s0, e0, _), (s1, e1, _) in zip(chunks, chunks[1:]):
            assert e0 == s1
            assert e0 > s0 and e1 > s1


class TestPlatformWorkerSelection:
    def _make_stub_configs(self, worker_cls="auto", xlite_enabled=False):
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(worker_cls=worker_cls),
            compilation_config=SimpleNamespace(custom_ops=[]),
            scheduler_config=SimpleNamespace(scheduler_cls=None, async_scheduling=False),
        )
        ascend_config = SimpleNamespace(
            xlite_graph_config=SimpleNamespace(enabled=xlite_enabled),
            scheduler_config=SimpleNamespace(
                dyntra_lb_config=SimpleNamespace(enabled=False),
                recompute_scheduler_enable=False,
                profiling_chunk_config=SimpleNamespace(enabled=False),
                batch_job_sched_config=SimpleNamespace(enabled=False),
            ),
        )
        profile = SimpleNamespace(
            default_worker_cls="vllm_ascend.worker.worker.NPUWorker",
            supports=lambda cap: cap == HardwareCapability.STANDARD_WORKER_PATCHES,
        )
        return vllm_config, ascend_config, profile

    def test_default_disabled_keeps_npu_worker(self, monkeypatch):
        from vllm_ascend import platform as platform_mod

        monkeypatch.setenv("VLLM_ASCEND_ENABLE_PYPTO_V14", "0")
        vcfg, acfg, prof = self._make_stub_configs()
        with (
            patch.object(platform_mod, "get_current_hardware_profile", return_value=prof),
            patch.object(platform_mod, "refresh_block_size"),
        ):
            platform_mod._setup_worker_and_scheduler(vcfg, acfg)
        assert vcfg.parallel_config.worker_cls == "vllm_ascend.worker.worker.NPUWorker"

    def test_enabled_selects_pypto_v14_worker(self, monkeypatch):
        from vllm_ascend import platform as platform_mod

        monkeypatch.setenv("VLLM_ASCEND_ENABLE_PYPTO_V14", "1")
        vcfg, acfg, prof = self._make_stub_configs()
        with (
            patch.object(platform_mod, "get_current_hardware_profile", return_value=prof),
            patch.object(platform_mod, "refresh_block_size"),
        ):
            platform_mod._setup_worker_and_scheduler(vcfg, acfg)
        assert vcfg.parallel_config.worker_cls == "vllm_ascend.pypto.worker.PyptoV14Worker"

    def test_explicit_worker_cls_not_overridden(self, monkeypatch):
        from vllm_ascend import platform as platform_mod

        monkeypatch.setenv("VLLM_ASCEND_ENABLE_PYPTO_V14", "1")
        vcfg, acfg, prof = self._make_stub_configs(worker_cls="custom.MyWorker")
        with (
            patch.object(platform_mod, "get_current_hardware_profile", return_value=prof),
            patch.object(platform_mod, "refresh_block_size"),
        ):
            platform_mod._setup_worker_and_scheduler(vcfg, acfg)
        assert vcfg.parallel_config.worker_cls == "custom.MyWorker"

    def test_cleanup_pypto_v14_removes_tmp_dir(self, tmp_path):
        from vllm_ascend.pypto.v14_extension import PyptoTP4V14Extension

        out_dir = tmp_path / "pypto_v14_tp4_r0_12345"
        out_dir.mkdir()
        (out_dir / "dummy.bin").write_bytes(b"ok")
        ext = PyptoTP4V14Extension()
        ext._pypto_out_dir = str(out_dir)
        ext.cleanup_pypto_v14()
        assert not out_dir.exists()
        assert ext._pypto_out_dir is None
        # Idempotent second call
        ext.cleanup_pypto_v14()
