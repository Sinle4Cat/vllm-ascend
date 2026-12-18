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

import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops import gdn as gdn_mod
from vllm_ascend.worker import infer_ops_qwen_worker as worker_mod


def _make_fake_gdn_module(name: str, *, available: bool = True, legacy_prepare: bool = False):
    mod = types.ModuleType(name)
    mod.calls = []
    mod.is_available = lambda: available
    mod.initialize = lambda: None
    if legacy_prepare:

        def prepare_device(device):
            mod.calls.append((device,))

    else:

        def prepare_device(device, conv_dim=None, nv=None):
            mod.calls.append((device, conv_dim, nv))

    mod.prepare_device = prepare_device
    return mod


def test_get_xllm_mega_gdn_ops_prefers_infer_ops_when_requested(monkeypatch):
    fake_xllm = _make_fake_gdn_module("xllm_ops", available=True)
    fake_infer_gdn = _make_fake_gdn_module("infer_ops.ops.gdn", available=True)

    # Even when a legacy xllm_ops module is already imported in sys.modules,
    # VLLM_ASCEND_GDN_BACKEND=infer_ops must still resolve infer_ops.ops.gdn.
    monkeypatch.setitem(sys.modules, "xllm_ops", fake_xllm)
    monkeypatch.setenv("VLLM_ASCEND_GDN_BACKEND", "infer_ops")
    monkeypatch.setattr(gdn_mod, "_load_infer_ops_mega_gdn", lambda: fake_infer_gdn)
    gdn_mod._get_xllm_mega_gdn_ops.cache_clear()

    try:
        assert gdn_mod._get_xllm_mega_gdn_ops() is fake_infer_gdn
        # When an explicit infer_ops shim is installed, honor it.
        fake_xllm._is_infer_ops_shim = True
        gdn_mod._get_xllm_mega_gdn_ops.cache_clear()
        assert gdn_mod._get_xllm_mega_gdn_ops() is fake_xllm
        # When infer_ops is not forced, legacy xllm_ops remains backward compatible.
        fake_xllm._is_infer_ops_shim = False
        monkeypatch.setenv("VLLM_ASCEND_GDN_BACKEND", "mega")
        monkeypatch.delenv("INFER_OPS_ENABLE_GDN_SHIM", raising=False)
        monkeypatch.delenv("VLLM_ASCEND_ENABLE_INFER_OPS", raising=False)
        monkeypatch.delenv("INFER_OPS_ENABLE", raising=False)
        gdn_mod._get_xllm_mega_gdn_ops.cache_clear()
        assert gdn_mod._get_xllm_mega_gdn_ops() is fake_xllm
    finally:
        gdn_mod._get_xllm_mega_gdn_ops.cache_clear()


def test_prepare_mega_gdn_device_caches_and_supports_legacy_signature(monkeypatch):
    fake_modern = _make_fake_gdn_module("fake_modern", legacy_prepare=False)
    monkeypatch.setattr(gdn_mod, "_get_xllm_mega_gdn_ops", lambda: fake_modern)
    gdn_mod._MEGA_GDN_PREPARED_DEVICES.clear()

    dev = torch.device("npu:0")
    gdn_mod._prepare_mega_gdn_device(dev, conv_dim=2048, nv=12)
    gdn_mod._prepare_mega_gdn_device(dev, conv_dim=2048, nv=12)
    assert fake_modern.calls == [(dev, 2048, 12)]

    fake_legacy = _make_fake_gdn_module("fake_legacy", legacy_prepare=True)
    monkeypatch.setattr(gdn_mod, "_get_xllm_mega_gdn_ops", lambda: fake_legacy)
    gdn_mod._MEGA_GDN_PREPARED_DEVICES.clear()

    gdn_mod._prepare_mega_gdn_device(dev, conv_dim=2048, nv=12)
    assert fake_legacy.calls == [(dev,)]

    # CPU/meta devices must be skipped.
    gdn_mod._prepare_mega_gdn_device(torch.device("cpu"), conv_dim=2048, nv=12)
    assert len(fake_legacy.calls) == 1
    gdn_mod._MEGA_GDN_PREPARED_DEVICES.clear()


def test_infer_ops_worker_helpers_without_wheel():
    class W8A8DynamicLinearMethod:
        pass

    class UnquantizedLinearMethod:
        pass

    mod_quant = SimpleNamespace(quant_method=SimpleNamespace(quant_method=W8A8DynamicLinearMethod()))
    mod_fp = SimpleNamespace(quant_method=UnquantizedLinearMethod())
    assert worker_mod._is_w8a8_dynamic_linear(mod_quant) is True
    assert worker_mod._is_w8a8_dynamic_linear(mod_fp) is False
    assert worker_mod._is_w8a8_dynamic_linear(SimpleNamespace()) is False

    runner = worker_mod._DsparkDraftGraphRunner((8, 1, 4, 2, 2, 64))
    assert runner.buckets == (1, 2, 4, 8)
    assert runner._select_bucket(1) == 1
    assert runner._select_bucket(3) == 4
    assert runner._select_bucket(9) is None


def test_platform_setup_worker_selects_infer_ops_worker(monkeypatch):
    from vllm_ascend import platform as platform_mod
    from vllm_ascend.device.hardware_profile import HardwareCapability

    profile = MagicMock()
    profile.default_worker_cls = "vllm_ascend.worker.worker.NPUWorker"
    profile.supports.side_effect = lambda cap: cap in (
        HardwareCapability.STANDARD_WORKER_PATCHES,
        HardwareCapability.AUTO_ENABLE_CUSTOM_OPS,
    )

    monkeypatch.setattr(platform_mod, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(platform_mod, "refresh_block_size", lambda cfg: None)

    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(worker_cls="auto"),
        compilation_config=SimpleNamespace(custom_ops=[]),
        scheduler_config=SimpleNamespace(async_scheduling=False, scheduler_cls=None),
    )
    ascend_config = SimpleNamespace(
        xlite_graph_config=SimpleNamespace(enabled=False),
        scheduler_config=SimpleNamespace(
            dyntra_lb_config=SimpleNamespace(enabled=False),
            recompute_scheduler_enable=False,
            profiling_chunk_config=SimpleNamespace(enabled=False),
            batch_job_sched_config=SimpleNamespace(enabled=False),
        ),
    )

    monkeypatch.setenv("VLLM_ASCEND_ENABLE_INFER_OPS", "1")
    platform_mod._setup_worker_and_scheduler(vllm_config, ascend_config)
    assert vllm_config.parallel_config.worker_cls == "vllm_ascend.worker.infer_ops_qwen_worker.QwenFusedAscendWorker"

    # Disabled: falls back to default NPUWorker
    vllm_config.parallel_config.worker_cls = "auto"
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_INFER_OPS", raising=False)
    monkeypatch.delenv("INFER_OPS_ENABLE", raising=False)
    platform_mod._setup_worker_and_scheduler(vllm_config, ascend_config)
    assert vllm_config.parallel_config.worker_cls == "vllm_ascend.worker.worker.NPUWorker"


def test_install_xllm_ops_shim_clears_gdn_cache(monkeypatch):
    fake_gdn = _make_fake_gdn_module("infer_ops.ops.gdn", available=True)
    monkeypatch.setattr(worker_mod, "_require_infer_ops", lambda: {"gdn": fake_gdn})
    monkeypatch.delitem(sys.modules, "xllm_ops", raising=False)

    gdn_mod._get_xllm_mega_gdn_ops.cache_clear()
    try:
        shimmed = worker_mod.install_xllm_ops_shim(force=True)
        assert sys.modules["xllm_ops"] is shimmed
        assert shimmed.is_available() is True
        assert gdn_mod._get_xllm_mega_gdn_ops() is shimmed
    finally:
        sys.modules.pop("xllm_ops", None)
        gdn_mod._get_xllm_mega_gdn_ops.cache_clear()


def test_forward_core_mega_gdn_handles_padded_sources_and_rejects_undersized(monkeypatch):
    captured = {}

    def fake_paged_decode(qkv, z, b, a, *args, **kwargs):
        captured["shapes"] = (qkv.shape[0], z.shape[0], b.shape[0], a.shape[0])
        return torch.ones_like(z)

    fake_ops = SimpleNamespace(mega_gdn_paged_decode=fake_paged_decode)
    monkeypatch.setattr(gdn_mod, "_get_xllm_mega_gdn_ops", lambda: fake_ops)
    monkeypatch.setattr(gdn_mod, "_get_packed_conv_weights", lambda _layer: torch.zeros(4, 64, dtype=torch.bfloat16))
    monkeypatch.setattr(
        gdn_mod,
        "_prepare_mega_gdn_params",
        lambda _layer: (
            torch.zeros(4, dtype=torch.float32),
            torch.ones(128, dtype=torch.bfloat16),
            torch.zeros(4, dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(gdn_mod, "maybe_save_kv_layer_to_connector", lambda *_a, **_kw: None)

    layer = SimpleNamespace(
        num_v_heads=4,
        tp_size=1,
        kv_cache=(torch.zeros(4, 6, 64, dtype=torch.bfloat16), torch.zeros(4, 4, 128, 128, dtype=torch.bfloat16)),
    )
    meta = SimpleNamespace(num_actual_tokens=8, num_prefills=0, num_decodes=0)
    mega = SimpleNamespace(
        spec_pages=torch.zeros(2, 4, dtype=torch.int32),
        spec_query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        spec_num_accepted_tokens=torch.ones(2, dtype=torch.int32),
    )

    # Padded inputs (16 rows) with destination of exact active size (8 rows) must slice sources to 8!
    mixed_qkv = torch.zeros(16, 64, dtype=torch.bfloat16)
    b = torch.zeros(16, 4, dtype=torch.bfloat16)
    a = torch.zeros(16, 4, dtype=torch.bfloat16)
    core_attn_out = torch.zeros(8, 4, 128, dtype=torch.bfloat16)
    gdn_mod._forward_core_mega_gdn(layer, mixed_qkv, b, a, core_attn_out, meta, mega)
    assert captured["shapes"] == (8, 8, 8, 8)
    assert torch.all(core_attn_out == 1)

    # Undersized destination (rows > out.size(0)) must raise cleanly instead of silent truncation
    meta_oob = SimpleNamespace(num_actual_tokens=12, num_prefills=0, num_decodes=0)
    with pytest.raises(ValueError, match="exceeds tensor leading dim"):
        gdn_mod._forward_core_mega_gdn(layer, mixed_qkv, b, a, core_attn_out, meta_oob, mega)

