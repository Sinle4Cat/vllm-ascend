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

    runner = worker_mod._DsparkDraftGraphRunner((8, 1, 4, 2, 2, 64), max_batch=32)
    assert runner.buckets == (1, 2, 4, 8)
    assert runner._select_bucket(1) == 1
    assert runner._select_bucket(3) == 4
    assert runner._select_bucket(9) is None

    runner64 = worker_mod._DsparkDraftGraphRunner((64, 32, 16, 8, 4, 2, 1, 128), max_batch=64)
    assert runner64.buckets == (1, 2, 4, 8, 16, 32, 64)
    assert runner64._select_bucket(16) == 16
    assert runner64._select_bucket(33) == 64
    assert runner64._select_bucket(65) is None


def test_p2p_ar_and_dspark_high_batch_config(monkeypatch):
    legacy_fused = SimpleNamespace()
    monkeypatch.delenv("INFER_OPS_MAX_P2P_TOKENS", raising=False)
    assert worker_mod._get_p2p_ar_config(legacy_fused) == (160, 3956736)
    assert worker_mod._compute_shmem_heap_bytes(4, 3956736, False) == 32 * 1024 * 1024
    assert worker_mod._compute_shmem_heap_bytes(4, 3956736, True) == 96 * 1024 * 1024

    upgraded_fused = SimpleNamespace(P2P_AR_MAX_TOKENS=512, P2P_AR_RING_BYTES_PER_PEER=12_600_000)
    assert worker_mod._get_p2p_ar_config(upgraded_fused) == (512, 12_600_000)
    assert worker_mod._compute_shmem_heap_bytes(4, 12_600_000, False) == 64 * 1024 * 1024
    assert worker_mod._compute_shmem_heap_bytes(4, 12_600_000, True) == 128 * 1024 * 1024

    # Env override is clamped to kernel max
    monkeypatch.setenv("INFER_OPS_MAX_P2P_TOKENS", "384")
    assert worker_mod._get_p2p_ar_config(upgraded_fused) == (384, 12_600_000)
    monkeypatch.setenv("INFER_OPS_MAX_P2P_TOKENS", "9999")
    assert worker_mod._get_p2p_ar_config(upgraded_fused) == (512, 12_600_000)

    # get_p2p_ar_config() hook takes precedence when provided
    fn_fused = SimpleNamespace(get_p2p_ar_config=lambda: {"max_tokens": 512, "ring_bytes_per_peer": 12_800_000})
    monkeypatch.delenv("INFER_OPS_MAX_P2P_TOKENS", raising=False)
    assert worker_mod._get_p2p_ar_config(fn_fused) == (512, 12_800_000)

    # DSpark max batch auto-detection + env override
    monkeypatch.delenv("INFER_OPS_DSPARK_MAX_BATCH", raising=False)
    assert worker_mod._get_dspark_max_batch(SimpleNamespace()) == 32
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(MAX_MARKOV_BATCH=64)) == 64
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(get_max_markov_batch=lambda: 64)) == 64
    monkeypatch.setenv("INFER_OPS_DSPARK_MAX_BATCH", "48")
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(MAX_MARKOV_BATCH=64)) == 48

    # Runtime symbol presence guard via provider_info()
    ext_with_sym = SimpleNamespace(w8a8_quant_matmul=object())
    fused_present = SimpleNamespace(_EXT=ext_with_sym, provider_info=lambda: {"w8a8_quant_matmul": "/lib/libcust_opapi.so"})
    fused_missing = SimpleNamespace(_EXT=ext_with_sym, provider_info=lambda: {"w8a8_quant_matmul": ""})
    assert worker_mod._has_fused_ext_attr(fused_present, "w8a8_quant_matmul", "w8a8_quant_matmul") is True
    assert worker_mod._has_fused_ext_attr(fused_missing, "w8a8_quant_matmul", "w8a8_quant_matmul") is False

    # Shim exports FULL_DECODE_ZEROES_PADDING when present on infer_ops.ops.gdn
    fake_gdn_z = _make_fake_gdn_module("infer_ops.ops.gdn", available=True)
    fake_gdn_z.FULL_DECODE_ZEROES_PADDING = True
    monkeypatch.setattr(worker_mod, "_require_infer_ops", lambda: {"gdn": fake_gdn_z})
    shimmed = worker_mod.install_xllm_ops_shim(force=True)
    assert getattr(shimmed, "FULL_DECODE_ZEROES_PADDING", False) is True
    sys.modules.pop("xllm_ops", None)


def test_maybe_enable_w8a8_proj_inplace_and_hybrid(monkeypatch):
    class W8A8DynamicLinearMethod:
        pass

    class FakeQuant:
        @staticmethod
        def _check_projection(n: int, k: int) -> None:
            if (n, k) not in ((5120, 1536), (3584, 5120)):
                raise ValueError("unsupported")

        @staticmethod
        def pack_w8a8_weight(w_nk: torch.Tensor) -> torch.Tensor:
            n, k = w_nk.shape
            return w_nk.view(n // 128, 128, k // 32, 32).transpose(1, 2).contiguous()

    monkeypatch.setattr(worker_mod.torch_npu, "get_npu_format", lambda _t: 2, raising=False)

    # 1. In-place mode (max_m=0): packs weight and frees original weight storage (0 extra HBM)
    proj_inplace = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=W8A8DynamicLinearMethod()),
        bias=None,
        weight=torch.nn.Parameter(torch.randint(-10, 10, (1536, 5120), dtype=torch.int8), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.ones((5120,), dtype=torch.bfloat16), requires_grad=False),
    )
    assert worker_mod._maybe_enable_w8a8_proj(FakeQuant, proj_inplace, max_m=0) is True
    assert proj_inplace._infer_ops_w8a8_packed_weight.shape == (40, 48, 128, 32)
    assert proj_inplace._infer_ops_w8a8_scale_bf16.dtype == torch.bfloat16
    assert proj_inplace._infer_ops_w8a8_max_m == 0
    assert proj_inplace.weight.data.numel() == 0

    # 2. Hybrid mode (max_m=512): packs weight and preserves original weight for M > max_m fallback
    proj_hybrid = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=W8A8DynamicLinearMethod()),
        bias=None,
        weight=torch.nn.Parameter(torch.randint(-10, 10, (5120, 3584), dtype=torch.int8), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.ones((3584,), dtype=torch.bfloat16), requires_grad=False),
    )
    assert worker_mod._maybe_enable_w8a8_proj(FakeQuant, proj_hybrid, max_m=512) is True
    assert proj_hybrid._infer_ops_w8a8_packed_weight.shape == (28, 160, 128, 32)
    assert proj_hybrid._infer_ops_w8a8_max_m == 512
    assert proj_hybrid.weight.data.shape == (5120, 3584)

    # 3. Unsupported shape, biased proj, or non-BF16 scale must cleanly return False
    proj_bad_shape = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=W8A8DynamicLinearMethod()),
        bias=None,
        weight=torch.nn.Parameter(torch.zeros((256, 256), dtype=torch.int8), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.ones((256,), dtype=torch.bfloat16), requires_grad=False),
    )
    assert worker_mod._maybe_enable_w8a8_proj(FakeQuant, proj_bad_shape, max_m=0) is False

    proj_fp16_scale = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=W8A8DynamicLinearMethod()),
        bias=None,
        weight=torch.nn.Parameter(torch.zeros((1536, 5120), dtype=torch.int8), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.ones((5120,), dtype=torch.float16), requires_grad=False),
    )
    assert worker_mod._maybe_enable_w8a8_proj(FakeQuant, proj_fp16_scale, max_m=0) is False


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


def test_enable_target_hooks_seam_a_b_e_guards(monkeypatch):
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP

    class W8A8DynamicLinearMethod:
        pass

    class UnquantizedLinearMethod:
        pass

    def _make_proj(k: int, n: int, *, w8a8: bool = True, custom_op=None, input_is_parallel: bool = True):
        qm = SimpleNamespace(quant_method=W8A8DynamicLinearMethod()) if w8a8 else UnquantizedLinearMethod()
        return SimpleNamespace(
            quant_method=qm,
            bias=None,
            weight=torch.nn.Parameter(torch.zeros((k, n), dtype=torch.int8), requires_grad=False),
            weight_scale=torch.nn.Parameter(torch.ones((n,), dtype=torch.bfloat16), requires_grad=False),
            input_is_parallel=input_is_parallel,
            custom_op=custom_op,
        )

    class _FakeMlp(Qwen2MoeMLP):
        def __init__(self, *, w8a8_down: bool = True, expert_gate=None, down_custom_op=None):
            torch.nn.Module.__init__(self)
            self.gate_up_proj = _make_proj(5120, 8704, w8a8=True)
            self.down_proj = _make_proj(4352, 5120, w8a8=w8a8_down, custom_op=down_custom_op)
            self.expert_gate = expert_gate

    class _FakeQuant:
        @staticmethod
        def _check_projection(n: int, k: int) -> None:
            if (n, k) not in ((8704, 5120), (5120, 4352), (3584, 5120), (5120, 1536)):
                raise ValueError("unsupported")

        @staticmethod
        def pack_w8a8_weight(w_nk: torch.Tensor) -> torch.Tensor:
            n, k = w_nk.shape
            return w_nk.view(n // 128, 128, k // 32, 32).transpose(1, 2).contiguous()

    def _make_full_layer(*, o_w8a8: bool = True, o_custom_op=None, mlp=None):
        attn = SimpleNamespace(
            qkv_proj=_make_proj(5120, 3584, w8a8=True),
            o_proj=_make_proj(1536, 5120, w8a8=o_w8a8, custom_op=o_custom_op),
            q_norm=SimpleNamespace(weight=torch.ones(256, dtype=torch.bfloat16)),
            attn_output_gate=True,
        )
        return SimpleNamespace(layer_type="full_attention", self_attn=attn, mlp=mlp or _FakeMlp())

    def _make_gdn_layer(*, out_w8a8: bool = False, mlp=None):
        la = SimpleNamespace(
            in_proj_qkv=_make_proj(5120, 2048, w8a8=True),
            in_proj_z=_make_proj(5120, 1536, w8a8=True),
            out_proj=_make_proj(1536, 5120, w8a8=out_w8a8),
        )
        return SimpleNamespace(layer_type="linear_attention", linear_attn=la, mlp=mlp or _FakeMlp())

    layers = [
        _make_full_layer(o_w8a8=True, mlp=_FakeMlp(w8a8_down=True)),  # eligible for A, B, E(4)
        _make_full_layer(o_w8a8=True, o_custom_op=object(), mlp=_FakeMlp(w8a8_down=False)),  # skip A & B; E(3)
        _make_gdn_layer(out_w8a8=False, mlp=_FakeMlp(w8a8_down=True, expert_gate=object())),  # skip A (expert_gate); E(2)
        _make_gdn_layer(out_w8a8=False, mlp=_FakeMlp(w8a8_down=True)),  # eligible for A; E(2); GDN in_proj/out_proj untouched
    ]
    model = SimpleNamespace(layers=layers, start_layer=0, end_layer=len(layers))

    monkeypatch.setattr(worker_mod, "_require_infer_ops", lambda: {"gdn": SimpleNamespace(), "quant": _FakeQuant})
    monkeypatch.setattr(worker_mod._RT, "has_swiglu_dynamic_quant", True)
    monkeypatch.setattr(worker_mod._RT, "has_gated_attn_dynamic_quant", True)
    monkeypatch.setattr(worker_mod._RT, "has_w8a8_quant_matmul", True)
    monkeypatch.setattr(worker_mod.torch_npu, "get_npu_format", lambda _t: 2, raising=False)
    monkeypatch.setattr(worker_mod.torch.npu, "empty_cache", lambda: None, raising=False)

    info = worker_mod._enable_target_hooks(
        model,
        enable_ar=False,
        enable_rope=True,
        enable_gdn_inproj=False,
        enable_swiglu_quant=True,
        enable_gated_attn_quant=True,
        enable_w8a8_matmul=True,
        w8a8_max_m=0,
    )
    assert info["split_qkv_rope_layers"] == 2
    assert info["swiglu_dynamic_quant_layers"] == 2  # layer 0 and layer 3 only
    assert info["gated_attn_dynamic_quant_layers"] == 1  # layer 0 only (layer 1 has custom_op)
    assert info["w8a8_quant_matmul_layers"] == 11  # 4 + 3 + 2 + 2
    assert getattr(layers[0].mlp, "_infer_ops_fused_swiglu_quant", False) is True
    assert getattr(layers[1].mlp, "_infer_ops_fused_swiglu_quant", False) is False
    assert getattr(layers[2].mlp, "_infer_ops_fused_swiglu_quant", False) is False
    assert getattr(layers[3].mlp, "_infer_ops_fused_swiglu_quant", False) is True
    assert getattr(layers[0].self_attn, "_infer_ops_fused_gated_attn_quant", False) is True
    assert getattr(layers[1].self_attn, "_infer_ops_fused_gated_attn_quant", False) is False
    # GDN in_proj_qkv/z must NEVER be touched by Seam E
    assert not hasattr(layers[3].linear_attn.in_proj_qkv, "_infer_ops_w8a8_packed_weight")
    assert not hasattr(layers[3].linear_attn.out_proj, "_infer_ops_w8a8_packed_weight")


def test_dspark_context_kv_scatter_cfg_and_slot_normalization():
    class FakeDspark:
        pack_calls = 0

        @classmethod
        def pack_kv_cache_ptrs(cls, k_caches, v_caches, device=None):
            cls.pack_calls += 1
            return torch.tensor([t.data_ptr() for t in k_caches] + [t.data_ptr() for t in v_caches], dtype=torch.int64)

    # 1. ND layout [num_blocks=8, block_size=16, nkv=2, 128]
    nd_layers = [
        SimpleNamespace(
            impl=SimpleNamespace(use_bnsd_kv_cache=False, kv_sharing_target_layer_name=None, attn_type="DECODER", key_cache=None, value_cache=None),
            kv_cache=(torch.zeros((8, 16, 2, 128), dtype=torch.bfloat16), torch.zeros((8, 16, 2, 128), dtype=torch.bfloat16)),
        )
        for _ in range(5)
    ]
    dspark_nd = SimpleNamespace(_attn_layers=nd_layers, _num_attn_layers=5, _num_kv_heads=2)
    cfg1 = worker_mod._prepare_dspark_scatter_cfg(dspark_nd, FakeDspark)
    cfg2 = worker_mod._prepare_dspark_scatter_cfg(dspark_nd, FakeDspark)
    assert cfg1 is not None and cfg2 is cfg1
    assert cfg1[0].shape == (10,) and cfg1[1] == 128 and cfg1[2] == 0
    assert FakeDspark.pack_calls == 1  # cached!
    assert nd_layers[0].impl.key_cache is nd_layers[0].kv_cache[0]

    # 2. BNSD layout [num_blocks=4, nkv=2, block_size=32, 128]
    bnsd_layers = [
        SimpleNamespace(
            impl=SimpleNamespace(use_bnsd_kv_cache=True, kv_sharing_target_layer_name=None, attn_type="DECODER", key_cache=None, value_cache=None),
            kv_cache=(torch.zeros((4, 2, 32, 128), dtype=torch.bfloat16), torch.zeros((4, 2, 32, 128), dtype=torch.bfloat16)),
        )
        for _ in range(5)
    ]
    dspark_bnsd = SimpleNamespace(_attn_layers=bnsd_layers, _num_attn_layers=5, _num_kv_heads=2)
    cfg_bnsd = worker_mod._prepare_dspark_scatter_cfg(dspark_bnsd, FakeDspark)
    assert cfg_bnsd is not None and cfg_bnsd[1] == 128 and cfg_bnsd[2] == 32

    # 3. KV-sharing layer cleanly declines fused scatter
    nd_layers[2].impl.kv_sharing_target_layer_name = "layer0"
    assert worker_mod._prepare_dspark_scatter_cfg(dspark_nd, FakeDspark) is None

    # 4. Slot mapping normalization: shared [T], padded shared [>T], list of shared refs, list of distinct refs
    sm_pad = torch.arange(16, dtype=torch.int32)
    assert tuple(worker_mod._normalize_dspark_slot_mapping(sm_pad, 5, 6).shape) == (6,)
    assert tuple(worker_mod._normalize_dspark_slot_mapping([sm_pad] * 5, 5, 6).shape) == (6,)
    distinct = [torch.arange(16, dtype=torch.int64) + i for i in range(5)]
    norm_2d = worker_mod._normalize_dspark_slot_mapping(distinct, 5, 6)
    assert tuple(norm_2d.shape) == (5, 6) and norm_2d.dtype == torch.int64
    assert worker_mod._normalize_dspark_slot_mapping([sm_pad, None, sm_pad, sm_pad, sm_pad], 5, 6) is None
