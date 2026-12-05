# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for DFlash2 CATLASS C++ and TileLang-Ascend op contracts and dispatch."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.models import qwen3_dflash2 as dflash2
from vllm_ascend.ops.tilelang.spec_decode.dflash2_grouped_conv import (
    _zero_copy_flat_view as _conv_flat_view,
    dflash2_grouped_conv_tilelang_fake,
)
from vllm_ascend.ops.tilelang.spec_decode.dflash2_score_edges import (
    _zero_copy_flat_view as _score_flat_view,
    dflash2_score_edges_tilelang_fake,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "batch,num_groups,group_size,block_size,taps",
    [
        (2, 4, 8, 4, 2),
        (3, 13, 11, 5, 3),
        (2, 8, 16, 8, 1),
    ],
)
def test_grouped_conv_reference_matches_explicit_loop(dtype, batch, num_groups, group_size, block_size, taps):
    torch.manual_seed(0)
    rows = batch * block_size
    hidden = torch.randn(rows, num_groups * group_size, dtype=dtype)
    base = torch.randn(taps, num_groups * group_size, dtype=dtype)
    projected = torch.randn(rows, 2, taps, num_groups, dtype=dtype)
    delta = projected[:, 1]

    actual = dflash2._grouped_conv_reference(hidden, delta, base, block_size, num_groups, group_size, taps)
    hidden_b = hidden.float().view(batch, block_size, num_groups, group_size)
    base_b = base.float().view(taps, num_groups, group_size)
    delta_b = delta.float().view(batch, block_size, taps, num_groups)
    expected = torch.zeros_like(hidden_b)
    for pos in range(block_size):
        for tap in range(min(taps, pos + 1)):
            expected[:, pos] += (base_b[tap] + delta_b[:, pos, tap, :, None]) * hidden_b[:, pos - tap]

    tol = 2e-2 if dtype is torch.bfloat16 else (5e-3 if dtype is torch.float16 else 1e-5)
    torch.testing.assert_close(actual, expected.flatten(0, 1).flatten(-2).to(dtype), rtol=tol, atol=tol)


def test_grouped_conv_empty_input():
    hidden = torch.empty(0, 32, dtype=torch.bfloat16)
    delta = torch.empty(0, 2, 2, dtype=torch.bfloat16)
    base = torch.ones(2, 32, dtype=torch.bfloat16)
    out = dflash2._grouped_conv(hidden, delta, base, block_size=8, num_groups=2, group_size=16, taps=2)
    assert out.shape == (0, 32)
    assert out.dtype == torch.bfloat16


def test_grouped_conv_isolates_nonfinite_across_requests():
    hidden = torch.tensor([[1.0, 2.0], [float("nan"), float("inf")], [3.0, 4.0], [5.0, 6.0]])
    delta = torch.zeros(4, 2, 1)
    base = torch.ones(2, 2)
    out = dflash2._grouped_conv_reference(hidden, delta, base, block_size=2, num_groups=1, group_size=2, taps=2)
    assert torch.isfinite(out[2:]).all()
    torch.testing.assert_close(out[2:], torch.tensor([[3.0, 4.0], [8.0, 10.0]]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_score_edges_reference_fp32_accumulation_and_anchor_clamp(dtype):
    table = torch.ones(4, 3, dtype=dtype)
    hidden = torch.tensor([[[1.0, 0.00390625, 0.0009765625]]], dtype=dtype).expand(2, -1, -1)
    candidates = torch.tensor([[[1, 2]], [[2, 3]]])
    unary = torch.zeros(2, 1, 2, dtype=dtype)
    anchors = torch.tensor([-5, 999])
    actual = dflash2._score_edges(table, table, candidates, unary, hidden, anchors, 2)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, torch.full((2, 1, 2, 2), 1.0048828125), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(0, 3, 2), (2, 0, 2), (2, 3, 0)])
def test_score_edges_empty_and_fake_contracts(shape):
    table = torch.ones(4, 3, dtype=torch.bfloat16)
    candidates = torch.empty(shape, dtype=torch.int64)
    unary = torch.empty(shape, dtype=torch.float32)
    hidden = torch.empty(*shape[:2], 3, dtype=torch.bfloat16)
    anchors = torch.zeros(shape[0], dtype=torch.int64)

    ref = dflash2._score_edges_reference(table, table, candidates, unary, hidden, anchors, shape[-1])
    fake = dflash2_score_edges_tilelang_fake(table, table, candidates, unary, hidden, anchors)
    assert ref.shape == fake.shape == (*shape, shape[-1])
    assert ref.dtype == fake.dtype == torch.float32


def test_grouped_conv_fake_contract():
    x = torch.empty(16, 64, dtype=torch.bfloat16)
    delta = torch.empty(16, 2, 4, dtype=torch.bfloat16)
    base = torch.empty(2, 64, dtype=torch.bfloat16)
    fake = dflash2_grouped_conv_tilelang_fake(x, delta, base, block_size=8, group_size=16)
    assert fake.shape == x.shape
    assert fake.dtype == x.dtype


def test_tilelang_zero_copy_flat_views_preserve_data_ptr():
    projected = torch.arange(4 * 2 * 2 * 8, dtype=torch.float32).view(4, 2, 2, 8)
    for side in (0, 1):
        delta = projected[:, side]
        assert not delta.is_contiguous()
        flat_len = (4 - 1) * delta.stride(0) + (2 - 1) * delta.stride(1) + 8
        flat = _conv_flat_view(delta, flat_len)
        assert flat.data_ptr() == delta.data_ptr()
        assert flat.untyped_storage().data_ptr() == delta.untyped_storage().data_ptr()
        for r in range(4):
            for t in range(2):
                for g in range(8):
                    off = r * delta.stride(0) + t * delta.stride(1) + g
                    assert flat[off].item() == delta[r, t, g].item()

    raw_anchors = torch.arange(32, dtype=torch.int64)
    anchors = raw_anchors[::8]
    assert anchors.stride(0) == 8
    flat_a = _score_flat_view(anchors, (anchors.shape[0] - 1) * anchors.stride(0) + 1)
    assert flat_a.data_ptr() == anchors.data_ptr()
    for b in range(anchors.shape[0]):
        assert flat_a[b * anchors.stride(0)].item() == anchors[b].item()


def test_backend_dispatch_priority_auto_catlass_tilelang_reference(monkeypatch):
    """Verify auto -> catlass -> tilelang -> reference routing without requiring NPU hardware."""

    class FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    x = torch.randn(8, 32, dtype=torch.bfloat16).as_subclass(FakeNpuTensor)
    delta = torch.randn(8, 2, 2, dtype=torch.bfloat16).as_subclass(FakeNpuTensor)
    base = torch.randn(2, 32, dtype=torch.bfloat16).as_subclass(FakeNpuTensor)

    catlass_mock = MagicMock(return_value="catlass_out")
    tl_mock = MagicMock(return_value="tilelang_out")
    monkeypatch.setattr(dflash2, "_get_catlass_dflash2_op", lambda name: catlass_mock)
    monkeypatch.setattr(dflash2, "HAS_TILELANG", True)
    monkeypatch.setattr(
        torch.ops,
        "vllm",
        SimpleNamespace(
            ascend_dflash2_grouped_conv_tilelang=tl_mock,
            ascend_dflash2_score_edges_tilelang=tl_mock,
        ),
        raising=False,
    )

    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", "auto")
    assert dflash2._grouped_conv(x, delta, base, 8, 2, 16, 2) == "catlass_out"

    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", "tilelang")
    assert dflash2._grouped_conv(x, delta, base, 8, 2, 16, 2) == "tilelang_out"

    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", "auto")
    monkeypatch.setattr(dflash2, "_get_catlass_dflash2_op", lambda name: None)
    assert dflash2._grouped_conv(x, delta, base, 8, 2, 16, 2) == "tilelang_out"

    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", "invalid_backend")
    with pytest.raises(ValueError, match="VLLM_ASCEND_DFLASH2_OPS_BACKEND"):
        dflash2._grouped_conv(x, delta, base, 8, 2, 16, 2)


def test_score_and_walk_dispatch_and_fallback(monkeypatch):
    """Verify CandidateSelector.score_and_walk dispatch rules and clean fallbacks."""

    class FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    def as_npu(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(FakeNpuTensor)

    batch, steps, top_k, rank, hidden_size, vocab = 2, 4, 16, 32, 64, 128
    selector = object.__new__(dflash2.CandidateSelector)
    torch.nn.Module.__init__(selector)
    selector.top_k = top_k
    selector.predecessor_codebook = as_npu(torch.zeros(vocab, rank, dtype=torch.bfloat16))
    selector.successor_codebook = as_npu(torch.zeros(vocab, rank, dtype=torch.bfloat16))
    projected = as_npu(torch.zeros(batch * steps, rank, dtype=torch.bfloat16))
    proj_mock = MagicMock(return_value=projected)
    selector.hidden_projection = proj_mock

    cand = as_npu(torch.zeros(batch, steps, top_k, dtype=torch.int64))
    unary = as_npu(torch.zeros(batch, steps, top_k, dtype=torch.float32))
    hidden_states = as_npu(torch.zeros(batch, steps, hidden_size, dtype=torch.bfloat16))
    anchors = as_npu(torch.zeros(batch, dtype=torch.int64))
    sample_pos = as_npu(torch.zeros(batch * steps, dtype=torch.int32))
    req_state = as_npu(torch.zeros(batch * steps, dtype=torch.int32))
    temp = as_npu(torch.zeros(batch, dtype=torch.float32))
    seeds = as_npu(torch.zeros(batch, dtype=torch.int64))
    draft_tokens = as_npu(torch.zeros(batch, steps, dtype=torch.int64))
    realized_scores = as_npu(torch.zeros(batch, steps, top_k, dtype=torch.float32))

    fused_mock = MagicMock()
    monkeypatch.setattr(
        dflash2,
        "_get_catlass_dflash2_op",
        lambda name: fused_mock if name == "dflash2_score_and_walk" else None,
    )

    for backend in ("auto", "catlass"):
        fused_mock.reset_mock()
        proj_mock.reset_mock()
        monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", backend)
        assert selector.score_and_walk(
            cand, unary, hidden_states, anchors, sample_pos, req_state, temp, seeds, draft_tokens, realized_scores, True
        )
        proj_mock.assert_called_once()
        assert proj_mock.call_args.args[0].shape == (batch * steps, hidden_size)
        fused_mock.assert_called_once()
        args = fused_mock.call_args.args
        assert len(args) == 13
        assert args[0] is selector.predecessor_codebook
        assert args[1] is selector.successor_codebook
        assert args[2] is cand
        assert args[3] is unary
        assert args[4].shape == (batch, steps, rank)
        assert args[5] is anchors
        assert args[10] is draft_tokens
        assert args[11] is realized_scores
        assert args[12] is True

    for backend in ("reference", "tilelang", "tilelang_vector", "tilelang_cube"):
        fused_mock.reset_mock()
        monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", backend)
        assert not selector.score_and_walk(
            cand, unary, hidden_states, anchors, sample_pos, req_state, temp, seeds, draft_tokens, realized_scores, False
        )
        fused_mock.assert_not_called()

    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", "auto")
    # CPU tensor -> fallback
    assert not selector.score_and_walk(
        torch.zeros(batch, steps, top_k, dtype=torch.int64),
        unary,
        hidden_states,
        anchors,
        sample_pos,
        req_state,
        temp,
        seeds,
        draft_tokens,
        realized_scores,
        False,
    )
    # Non-contiguous output -> fallback
    non_contig_tokens = as_npu(torch.zeros(batch, steps * 2, dtype=torch.int64)[:, ::2])
    assert not non_contig_tokens.is_contiguous()
    assert not selector.score_and_walk(
        cand, unary, hidden_states, anchors, sample_pos, req_state, temp, seeds, non_contig_tokens, realized_scores, False
    )
    # top_k > 256 -> fallback
    selector.top_k = dflash2._MAX_FUSED_WALK_TOP_K + 1
    assert not selector.score_and_walk(
        cand, unary, hidden_states, anchors, sample_pos, req_state, temp, seeds, draft_tokens, realized_scores, False
    )
    selector.top_k = top_k
    # Missing CATLASS op -> fallback
    monkeypatch.setattr(dflash2, "_get_catlass_dflash2_op", lambda name: None)
    assert not selector.score_and_walk(
        cand, unary, hidden_states, anchors, sample_pos, req_state, temp, seeds, draft_tokens, realized_scores, False
    )
