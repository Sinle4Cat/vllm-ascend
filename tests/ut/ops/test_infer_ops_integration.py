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
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

    class W8A8DynamicLinearMethod:
        pass

    class UnquantizedLinearMethod:
        pass

    mod_quant = SimpleNamespace(quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()))
    mod_impostor = SimpleNamespace(quant_method=SimpleNamespace(quant_method=W8A8DynamicLinearMethod()))
    mod_fp = SimpleNamespace(quant_method=UnquantizedLinearMethod())
    assert worker_mod._is_w8a8_dynamic_linear(mod_quant) is True
    assert worker_mod._is_w8a8_dynamic_linear(mod_impostor) is False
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

    # DSpark max batch auto-detection + env override (clamped to provider limit)
    monkeypatch.delenv("INFER_OPS_DSPARK_MAX_BATCH", raising=False)
    assert worker_mod._get_dspark_max_batch(SimpleNamespace()) == 32
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(MAX_MARKOV_BATCH=64)) == 64
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(get_max_markov_batch=lambda: 64)) == 64
    monkeypatch.setenv("INFER_OPS_DSPARK_MAX_BATCH", "48")
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(MAX_MARKOV_BATCH=64)) == 48
    monkeypatch.setenv("INFER_OPS_DSPARK_MAX_BATCH", "64")
    assert worker_mod._get_dspark_max_batch(SimpleNamespace(MAX_MARKOV_BATCH=32)) == 32

    # Runtime symbol presence guard via provider_info()
    ext_with_sym = SimpleNamespace(w8a8_quant_matmul=object())
    fused_present = SimpleNamespace(_EXT=ext_with_sym, provider_info=lambda: {"w8a8_quant_matmul": "/lib/libcust_opapi.so"})
    fused_missing = SimpleNamespace(_EXT=ext_with_sym, provider_info=lambda: {"w8a8_quant_matmul": ""})
    assert worker_mod._has_fused_ext_attr(fused_present, "w8a8_quant_matmul", "w8a8_quant_matmul") is True
    assert worker_mod._has_fused_ext_attr(fused_missing, "w8a8_quant_matmul", "w8a8_quant_matmul") is False

    # Shim exports FULL_DECODE_ZEROES_PADDING when present on infer_ops.ops.gdn (isolated restoration)
    fake_gdn_z = _make_fake_gdn_module("infer_ops.ops.gdn", available=True)
    fake_gdn_z.FULL_DECODE_ZEROES_PADDING = True
    _missing = object()
    prev_xllm = sys.modules.get("xllm_ops", _missing)
    try:
        monkeypatch.setattr(worker_mod, "_require_infer_ops", lambda: {"gdn": fake_gdn_z})
        shimmed = worker_mod.install_xllm_ops_shim(force=True)
        assert getattr(shimmed, "FULL_DECODE_ZEROES_PADDING", False) is True
    finally:
        if prev_xllm is _missing:
            sys.modules.pop("xllm_ops", None)
        else:
            sys.modules["xllm_ops"] = prev_xllm


def test_maybe_enable_w8a8_proj_inplace_and_hybrid(monkeypatch):
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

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
        quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()),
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
        quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()),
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
        quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()),
        bias=None,
        weight=torch.nn.Parameter(torch.zeros((256, 256), dtype=torch.int8), requires_grad=False),
        weight_scale=torch.nn.Parameter(torch.ones((256,), dtype=torch.bfloat16), requires_grad=False),
    )
    assert worker_mod._maybe_enable_w8a8_proj(FakeQuant, proj_bad_shape, max_m=0) is False

    proj_fp16_scale = SimpleNamespace(
        quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()),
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
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

    class UnquantizedLinearMethod:
        pass

    def _make_proj(k: int, n: int, *, w8a8: bool = True, custom_op=None, input_is_parallel: bool = True):
        qm = SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()) if w8a8 else UnquantizedLinearMethod()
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

    monkeypatch.setattr(
        worker_mod,
        "_require_infer_ops",
        lambda: {"gdn": SimpleNamespace(), "quant": _FakeQuant, "attention": SimpleNamespace(split_qkv_rmsnorm_rope=lambda *a, **kw: None)},
    )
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
    assert info["w8a8_quant_matmul_layers"] == 10  # 4 + 2 (layer 1 o_proj skipped due to custom_op) + 2 + 2
    assert not hasattr(layers[1].self_attn.o_proj, "_infer_ops_w8a8_packed_weight")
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

    # 5. Same data_ptr with different strides must NOT collapse into shared 1D mapping
    base = torch.arange(12, dtype=torch.int32)
    strided_views = [base[:6], base[::2], base[:6], base[:6], base[:6]]
    assert strided_views[0].data_ptr() == strided_views[1].data_ptr()
    norm_strided = worker_mod._normalize_dspark_slot_mapping(strided_views, 5, 6)
    assert norm_strided is not None and tuple(norm_strided.shape) == (5, 6)
    assert torch.equal(norm_strided[0], torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32))
    assert torch.equal(norm_strided[1], torch.tensor([0, 2, 4, 6, 8, 10], dtype=torch.int32))

    # 6. Cache layout reuse at identical data_ptr refreshes impl refs and invalidates graph runner
    storage_buf = torch.zeros((8 * 16 * 2 * 128,), dtype=torch.bfloat16)
    reused_layers = [
        SimpleNamespace(
            impl=SimpleNamespace(
                use_bnsd_kv_cache=False,
                kv_sharing_target_layer_name=None,
                attn_type="DECODER",
                key_cache=None,
                value_cache=None,
            ),
            kv_cache=(storage_buf.view(8, 16, 2, 128), storage_buf.view(8, 16, 2, 128)),
        )
        for _ in range(5)
    ]
    fake_runner = worker_mod._DsparkDraftGraphRunner((1, 2), max_batch=2)
    fake_runner.entries[(1, 5, 6)] = object()  # type: ignore[assignment]
    dspark_reuse = SimpleNamespace(
        _attn_layers=reused_layers,
        _num_attn_layers=5,
        _num_kv_heads=2,
        _infer_ops_dspark_graph_runner=fake_runner,
    )
    cfg_nd = worker_mod._prepare_dspark_scatter_cfg(dspark_reuse, FakeDspark)
    assert cfg_nd is not None and cfg_nd[2] == 0
    assert len(fake_runner.entries) == 1
    # Reinterpret the EXACT same backing storage pointer as BNSD [8, 2, 16, 128]
    for layer in reused_layers:
        layer.impl.use_bnsd_kv_cache = True
        layer.kv_cache = (storage_buf.view(8, 2, 16, 128), storage_buf.view(8, 2, 16, 128))
    cfg_reused_bnsd = worker_mod._prepare_dspark_scatter_cfg(dspark_reuse, FakeDspark)
    assert cfg_reused_bnsd is not None and cfg_reused_bnsd[2] == 16
    assert reused_layers[0].impl.key_cache is reused_layers[0].kv_cache[0]
    assert len(fake_runner.entries) == 0


def test_codex_regression_guards_and_forward_paths(monkeypatch):
    """Forward-execution and eligibility regressions covering Codex audit P0/P1/P2 fixes."""
    # 1. W8A8 eligibility rejects arbitrary *W8A8Dynamic*, FP8 subclasses, LoRA wrappers, and custom_op
    class ArbitraryW8A8DynamicMethod:
        pass

    class FP8SubW8A8Dynamic(worker_mod.torch.nn.Module):
        pass

    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

    class FakeFP8DynamicMethod(AscendW8A8DynamicLinearMethod):
        act_quant_type = torch.float8_e4m3fn

        def apply(self, layer, x, bias=None, tp_rank=0):
            return x

    assert worker_mod._is_w8a8_dynamic_linear(SimpleNamespace(quant_method=ArbitraryW8A8DynamicMethod())) is False
    assert worker_mod._is_w8a8_dynamic_linear(SimpleNamespace(quant_method=FakeFP8DynamicMethod())) is False
    assert (
        worker_mod._is_w8a8_dynamic_linear(
            SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod(), lora_a_stacked=object())
        )
        is False
    )
    assert worker_mod._is_w8a8_dynamic_linear(SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod())) is True

    # 2. Unquantized BF16 BA check rejects static-quantized INT8 BA and active LoRA
    static_ba = SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros((5120, 24), dtype=torch.int8), requires_grad=False),
        weight_scale=torch.ones((24,), dtype=torch.float32),
        quant_method=SimpleNamespace(quant_method=SimpleNamespace()),
    )
    lora_ba = SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros((24, 5120), dtype=torch.bfloat16), requires_grad=False),
        lora_a_stacked=object(),
    )
    clean_ba = SimpleNamespace(
        weight=torch.nn.Parameter(torch.zeros((24, 5120), dtype=torch.bfloat16), requires_grad=False),
        quant_method=None,
    )
    assert worker_mod._is_unquantized_bf16_linear(static_ba) is False
    assert worker_mod._is_unquantized_bf16_linear(lora_ba) is False
    assert worker_mod._is_unquantized_bf16_linear(clean_ba) is True

    # 3. _unpack_w8a8_weight_kn is bit-exact inverse of pack_w8a8_weight
    w_kn = torch.randint(-120, 120, (128, 256), dtype=torch.int8)
    w_nk = w_kn.transpose(0, 1).contiguous()
    w_packed = w_nk.view(256 // 128, 128, 128 // 32, 32).transpose(1, 2).contiguous()
    assert torch.equal(worker_mod._unpack_w8a8_weight_kn(w_packed), w_kn)

    # 4. TP-sharded Markov decode without SHMEM must NOT install local-only Markov hook
    orig_called = []

    def orig_run_merged_draft(*args, **kwargs):
        orig_called.append(True)
        return torch.zeros((2, 5), dtype=torch.int64)

    lm_head = SimpleNamespace(
        tp_size=4,
        shard_indices=SimpleNamespace(org_vocab_start_index=0, num_org_elements=1024),
    )
    markov_head = SimpleNamespace(
        markov_w1=SimpleNamespace(weight=torch.zeros((4096, 64), dtype=torch.bfloat16)),
        markov_w2=SimpleNamespace(weight=torch.zeros((4096, 64), dtype=torch.bfloat16)),
    )
    dspark_inner = SimpleNamespace(
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    k_norm=SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16)),
                    head_dim=64,
                    rotary_emb=None,
                    o_proj=SimpleNamespace(tp_size=1, reduce_results=False, bias=None),
                ),
                mlp=SimpleNamespace(down_proj=SimpleNamespace(tp_size=1, reduce_results=False, bias=None)),
            )
        ],
        config=SimpleNamespace(hidden_size=5120),
        markov_head=markov_head,
    )
    drafter = SimpleNamespace(
        model=SimpleNamespace(model=dspark_inner, lm_head=lm_head, logits_processor=SimpleNamespace(scale=1.0, soft_cap=None)),
        _run_merged_draft=orig_run_merged_draft,
    )
    monkeypatch.setattr(worker_mod, "_require_infer_ops", lambda: {"dspark": SimpleNamespace()})
    monkeypatch.setattr(worker_mod._RT, "tp_size", 4)
    monkeypatch.setattr(worker_mod._RT, "shmem_ready", False)
    monkeypatch.setattr(worker_mod._RT, "markov_ipc", None)
    dspark_res = worker_mod._enable_dspark_hooks(
        drafter,
        enable_ar=False,
        enable_dspark_ops=True,
        enable_dspark_aclgraph=False,
        enable_dspark_kv_scatter=False,
    )
    assert dspark_res is not None
    assert dspark_res["dspark_markov_decode"] is False
    assert dspark_res["dspark_markov_mode"] == "skipped_sharded_no_shmem"
    assert drafter._run_merged_draft is orig_run_merged_draft

    # 5. DSpark query-layout validation rejects [5, 12] for B=2, Q=6 and accepts [6, 12]
    from vllm_ascend.attention.attention_v1 import AscendAttentionState

    runner = worker_mod._DsparkDraftGraphRunner((2, 4), max_batch=4)
    fake_drafter = SimpleNamespace(attn_layer_names=("l0",))
    bad_meta = SimpleNamespace(
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.zeros((12,), dtype=torch.int32),
        seq_lens_list=[10, 10],
        actual_seq_lengths_q=[5, 12],
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    good_meta = SimpleNamespace(
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.zeros((12,), dtype=torch.int32),
        seq_lens_list=[10, 10],
        actual_seq_lengths_q=[6, 12],
        attn_state=AscendAttentionState.ChunkedPrefill,
    )
    import vllm.forward_context as fc_mod

    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"l0": bad_meta}))
    assert runner._extract_valid_live_meta(fake_drafter, num_blk=2, num_input_tokens=12, q_per_req=6) is None
    monkeypatch.setattr(fc_mod, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"l0": good_meta}))
    assert runner._extract_valid_live_meta(fake_drafter, num_blk=2, num_input_tokens=12, q_per_req=6) is not None

    # 6. Nonzero TP-group SHMEM broadcast uses dist.get_global_rank(cpu_group, 0) & GDN_EMPTY_OUT cannot override False
    broadcast_calls = []
    fake_tp = SimpleNamespace(rank_in_group=0, world_size=4, cpu_group="tp_grp_4_7")
    fake_fused = SimpleNamespace(
        initialize_fused=lambda _p: None,
        has_shmem=lambda: True,
        ensure_acl_device=lambda _d: None,
        get_shmem_unique_id=lambda: b"uid_rank4",
        init_shmem=lambda *a, **kw: None,
        finalize_shmem=lambda: None,
        alloc_shmem_uint8=lambda n, _d: torch.zeros((n,), dtype=torch.uint8),
        shmem_barrier_all=lambda: None,
    )
    fake_gdn_no_zero = SimpleNamespace(FULL_DECODE_ZEROES_PADDING=False)
    rt = worker_mod._InferOpsFusedRuntime()
    with monkeypatch.context() as mp:
        mp.setenv("INFER_OPS_GDN_EMPTY_OUT", "1")
        mp.setattr(rt, "_register_ops", lambda: None)
        mp.setattr(worker_mod, "_ATTENTION_OP_CACHE", None)
        mp.setattr(worker_mod, "_INFER_OPS_MODULES", {"attention": None})
        mp.setattr(
            worker_mod,
            "_require_infer_ops",
            lambda: {"comm_norm": fake_fused, "dspark": SimpleNamespace(), "gdn": fake_gdn_no_zero, "attention": None},
        )
        mp.setattr(worker_mod.torch.npu, "current_device", lambda: 0, raising=False)
        mp.setattr(worker_mod.torch, "zeros", lambda shape, dtype=None, device=None: torch.empty(shape, dtype=dtype))
        mp.setattr(worker_mod.dist, "get_global_rank", lambda grp, r: 4 + r if grp == "tp_grp_4_7" else r, raising=False)
        mp.setattr(
            worker_mod.dist,
            "broadcast_object_list",
            lambda objs, src=0, group=None: broadcast_calls.append((list(objs), src, group)),
        )
        mp.setattr(worker_mod.atexit, "register", lambda _fn: None)
        import vllm.distributed as vdist

        mp.setattr(vdist, "get_tp_group", lambda: fake_tp)
        rt.init(opapi_lib=None, enable_ag=False)
    assert rt.gdn_empty_out is False
    assert rt.has_split_qkv_rmsnorm_rope is False
    assert broadcast_calls == [([b"uid_rank4"], 4, "tp_grp_4_7")]

    # 7. Forward execution of fused_w8a8_apply, mixed BF16/W8A8 fused_qwen_forward, and zero-token GDN
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeMLP
    from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention, DFlashQwen3Model
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention

    prev_installed = worker_mod._CLASS_HOOKS_INSTALLED
    saved_methods = (
        Qwen3NextAttention.forward,
        Qwen2MoeMLP.forward,
        AscendW8A8DynamicLinearMethod.apply,
        AscendGatedDeltaNetAttention.forward,
        QwenGatedDeltaNetAttention.forward,
        Qwen3_5Model.forward,
        DFlashQwen3Model.forward,
        DFlashQwen3Attention.forward,
    )
    try:
        worker_mod._CLASS_HOOKS_INSTALLED = False
        worker_mod._install_class_forward_hooks()
        method = AscendW8A8DynamicLinearMethod()
        layer_inplace = SimpleNamespace(
            weight=torch.nn.Parameter(torch.empty(0, dtype=torch.int8), requires_grad=False),
            weight_scale=torch.nn.Parameter(torch.ones((256,), dtype=torch.bfloat16), requires_grad=False),
            _infer_ops_w8a8_packed_weight=w_packed,
            _infer_ops_w8a8_scale_bf16=torch.ones((256,), dtype=torch.bfloat16),
            _infer_ops_w8a8_max_m=0,
            _infer_ops_w8a8_inplace=True,
        )
        # Mock custom op & npu_quant_matmul / npu_dynamic_quant on CPU
        mm_calls = []

        def fake_w8a8_op(q_2d, w_p, w_sc, p_sc):
            mm_calls.append(("packed", tuple(q_2d.shape), tuple(p_sc.shape)))
            return torch.zeros((q_2d.shape[0], w_sc.shape[0]), dtype=torch.bfloat16)

        def fake_npu_qmm(q_2d, w_mat, w_sc, pertoken_scale=None, bias=None, output_dtype=None):
            mm_calls.append(("npu_qmm", tuple(q_2d.shape), tuple(w_mat.shape), bias is not None, output_dtype))
            return torch.zeros((q_2d.shape[0], w_mat.shape[1]), dtype=output_dtype)

        def fake_dyn_quant(x, dst_type=torch.int8):
            flat_t = x.numel() // x.shape[-1]
            return torch.zeros(x.shape, dtype=dst_type), torch.ones((flat_t,), dtype=torch.float32)

        monkeypatch.setattr(torch.ops.vllm, "infer_ops_w8a8_quant_matmul", fake_w8a8_op, raising=False)
        monkeypatch.setattr(worker_mod.torch_npu, "npu_quant_matmul", fake_npu_qmm, raising=False)
        monkeypatch.setattr(worker_mod.torch_npu, "npu_dynamic_quant", fake_dyn_quant, raising=False)

        # 3D PreparedLinearInput [2, 3, 128] + flattened scale [6] -> [2, 3, 256]
        out_3d = method.apply(
            layer_inplace,
            PreparedLinearInput(torch.zeros((2, 3, 128), dtype=torch.int8), torch.ones((6,)), torch.bfloat16),
        )
        assert tuple(out_3d.shape) == (2, 3, 256) and out_3d.dtype == torch.bfloat16
        # 2D PreparedLinearInput [4, 128] + 2D scale [4, 1] -> [4, 256] (NOT [4, 1, 256]!)
        out_2d = method.apply(
            layer_inplace,
            PreparedLinearInput(torch.zeros((4, 128), dtype=torch.int8), torch.ones((4, 1)), torch.bfloat16),
        )
        assert tuple(out_2d.shape) == (4, 256)
        # In-place FP16 input fallback unpacks exact [128, 256] weight instead of using empty layer.weight
        out_fp16 = method.apply(layer_inplace, torch.zeros((8, 128), dtype=torch.float16))
        assert tuple(out_fp16.shape) == (8, 256) and out_fp16.dtype == torch.float16
        # In-place runtime bias fallback unpacks exact [128, 256] weight
        out_bias = method.apply(
            layer_inplace,
            torch.zeros((4, 128), dtype=torch.bfloat16),
            bias=torch.zeros((256,), dtype=torch.bfloat16),
        )
        assert tuple(out_bias.shape) == (4, 256) and out_bias.dtype == torch.bfloat16
        assert mm_calls[0] == ("packed", (6, 128), (6,))
        assert mm_calls[1] == ("packed", (4, 128), (4,))
        assert mm_calls[2] == ("npu_qmm", (8, 128), (128, 256), False, torch.float16)
        assert mm_calls[3] == ("npu_qmm", (4, 128), (128, 256), True, torch.bfloat16)

        # 8. Mixed unquantized full-attn qkv_proj & mlp gate_up_proj receive exact BF16, never PreparedLinearInput
        seen_inputs: list[tuple[str, bool]] = []

        def fake_ar_bf16(x, res, g, eps, off):
            return x + res, x + res

        monkeypatch.setattr(torch.ops.vllm, "infer_ops_p2p_ar_rmsnorm", fake_ar_bf16, raising=False)
        fake_layer = SimpleNamespace(
            layer_type="full_attention",
            _infer_ops_needs_quant=False,
            _infer_ops_needs_bf16=True,
            _infer_ops_attn_qkv_quant=False,
            _infer_ops_mlp_quant=False,
            input_layernorm=lambda t: t,
            post_attention_layernorm=SimpleNamespace(weight=torch.ones(64, dtype=torch.bfloat16), variance_epsilon=1e-6),
            self_attn=lambda hidden_states, positions: (
                seen_inputs.append(("attn", isinstance(hidden_states, PreparedLinearInput))) or hidden_states
            ),
            mlp=lambda hidden_states: (
                seen_inputs.append(("mlp", isinstance(hidden_states, PreparedLinearInput))) or hidden_states
            ),
        )
        fake_qwen = SimpleNamespace(
            _infer_ops_fused_ar_norm_quant=True,
            start_layer=0,
            end_layer=1,
            layers=[fake_layer],
            norm=SimpleNamespace(weight=torch.ones(64, dtype=torch.bfloat16), variance_epsilon=1e-6),
        )
        out_qwen = Qwen3_5Model.forward(
            fake_qwen,
            input_ids=None,
            positions=torch.arange(2),
            inputs_embeds=torch.ones((2, 64), dtype=torch.bfloat16),
        )
        assert tuple(out_qwen.shape) == (2, 64)
        assert seen_inputs == [("attn", False), ("mlp", False)]

        # 9. Zero-token GDN reshape must NOT fail with ambiguous -1
        gdn_core_shapes = []
        monkeypatch.setattr(gdn_mod, "_layer_supports_mega_gdn", lambda _layer: True)
        monkeypatch.setattr(
            torch.ops.vllm,
            "qwen_gdn_attention_core",
            lambda mqkv, b, a, out, prefix, flag: gdn_core_shapes.append(tuple(out.shape)),
            raising=False,
        )
        fake_gdn_layer = SimpleNamespace(
            prefix="layer0.linear_attn",
            head_v_dim=128,
            num_v_heads=48,
            tp_size=4,
            _infer_ops_full_decode_ready=False,
            _infer_ops_qkv_quant=True,
            _infer_ops_z_quant=True,
            _infer_ops_ba_quant=False,
            in_proj_qkv=lambda _x: (torch.empty((0, 2048), dtype=torch.bfloat16), None),
            in_proj_z=lambda _x: (torch.empty((0, 1536), dtype=torch.bfloat16), None),
            in_proj_ba=lambda _x: (torch.empty((0, 24), dtype=torch.bfloat16), None),
            _split_ba_for_tp=lambda ba: (ba[:, :12], ba[:, 12:]),
            out_proj=lambda x: (torch.empty((x.shape[0], 5120), dtype=torch.bfloat16), None),
        )
        out_gdn0 = AscendGatedDeltaNetAttention.forward(
            fake_gdn_layer,
            PreparedLinearInput(torch.empty((0, 5120), dtype=torch.int8), torch.empty((0,)), torch.bfloat16),
            bf16_hidden_states=torch.empty((0, 5120), dtype=torch.bfloat16),
        )
        assert gdn_core_shapes == [(0, 12, 128)]
        assert tuple(out_gdn0.shape) == (0, 5120)

        # 10. D1 fallback handles 2D [L, T] context_slot_mapping by slicing row i -> [T]
        kv_update_shapes = []

        class FakeDsparkFallback:
            @staticmethod
            def dspark_context_kv_norm_rope(all_kv_flat, k_w, cs, pos, eps, n_l, n_kv):
                t = all_kv_flat.shape[0]
                return (
                    torch.zeros((n_l, t, n_kv, 128), dtype=torch.bfloat16),
                    torch.zeros((n_l, t, n_kv, 128), dtype=torch.bfloat16),
                )

        attn_layers_fb = [
            SimpleNamespace(
                impl=SimpleNamespace(
                    do_kv_cache_update=lambda _a, _k, _v, _kv, sm: kv_update_shapes.append(tuple(sm.shape))
                ),
                kv_cache=(torch.zeros((2, 16, 2, 128), dtype=torch.bfloat16), torch.zeros((2, 16, 2, 128), dtype=torch.bfloat16)),
            )
            for _ in range(5)
        ]
        dspark_fb_inner = SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        k_norm=SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16)),
                        head_dim=128,
                        rotary_emb=SimpleNamespace(
                            is_neox_style=True,
                            rotary_dim=128,
                            cos_sin_cache=torch.ones((16, 128), dtype=torch.bfloat16),
                        ),
                        o_proj=SimpleNamespace(tp_size=1, reduce_results=False, bias=None),
                    ),
                    mlp=SimpleNamespace(down_proj=SimpleNamespace(tp_size=1, reduce_results=False, bias=None)),
                )
                for _ in range(5)
            ],
            config=SimpleNamespace(hidden_size=5120),
            _num_attn_layers=5,
            _num_kv_heads=2,
            _rms_norm_eps=1e-6,
            _attn_layers=attn_layers_fb,
            hidden_norm=lambda x: x,
            _fused_kv_weight=torch.zeros((5 * 2 * 2 * 128, 5120), dtype=torch.bfloat16),
            _fused_kv_bias=None,
            markov_head=None,
        )
        drafter_fb = SimpleNamespace(model=SimpleNamespace(model=dspark_fb_inner, lm_head=None, logits_processor=None))
        monkeypatch.setattr(worker_mod, "_require_infer_ops", lambda: {"dspark": FakeDsparkFallback})
        worker_mod._enable_dspark_hooks(
            drafter_fb,
            enable_ar=False,
            enable_dspark_ops=True,
            enable_dspark_aclgraph=False,
            enable_dspark_kv_scatter=False,
        )
        sm_2d = torch.arange(30, dtype=torch.int32).view(5, 6)
        dspark_fb_inner.precompute_and_store_context_kv(
            torch.zeros((6, 5120), dtype=torch.bfloat16),
            torch.arange(6, dtype=torch.int32),
            sm_2d,
        )
        assert kv_update_shapes == [(6,)] * 5
    finally:
        (
            Qwen3NextAttention.forward,
            Qwen2MoeMLP.forward,
            AscendW8A8DynamicLinearMethod.apply,
            AscendGatedDeltaNetAttention.forward,
            QwenGatedDeltaNetAttention.forward,
            Qwen3_5Model.forward,
            DFlashQwen3Model.forward,
            DFlashQwen3Attention.forward,
        ) = saved_methods
        worker_mod._CLASS_HOOKS_INSTALLED = prev_installed
