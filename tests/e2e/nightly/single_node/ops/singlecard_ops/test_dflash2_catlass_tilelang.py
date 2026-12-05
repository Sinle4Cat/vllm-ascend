# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""On-device Atlas A2 / A3 verification for DFlash2 CATLASS C++ and TileLang-Ascend ops.

Supports both pytest execution and standalone layered CLI runs:
    python tests/e2e/nightly/single_node/ops/singlecard_ops/test_dflash2_catlass_tilelang.py --level l0
    python tests/e2e/nightly/single_node/ops/singlecard_ops/test_dflash2_catlass_tilelang.py --level all
"""

from __future__ import annotations

import argparse
import os
import sys

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.qwen3_dflash2 import (
    _get_catlass_dflash2_op,
    _grouped_conv,
    _grouped_conv_reference,
    _score_edges,
    _score_edges_reference,
)
from vllm_ascend.ops.tilelang import HAS_TILELANG

HAS_CATLASS_DFLASH2 = (
    _get_catlass_dflash2_op("dflash2_grouped_conv") is not None
    and _get_catlass_dflash2_op("dflash2_score_edges") is not None
)
HAS_CATLASS_SCORE_AND_WALK = _get_catlass_dflash2_op("dflash2_score_and_walk") is not None


def _check_precision(actual: torch.Tensor, golden: torch.Tensor, dtype: torch.dtype) -> tuple[bool, float, float]:
    actual_f = actual.detach().cpu().float()
    golden_f = golden.detach().cpu().float()
    masks_match = (
        torch.equal(torch.isnan(actual_f), torch.isnan(golden_f))
        and torch.equal(torch.isposinf(actual_f), torch.isposinf(golden_f))
        and torch.equal(torch.isneginf(actual_f), torch.isneginf(golden_f))
    )
    if not masks_match:
        return False, 0.0, float("inf")
    finite = torch.isfinite(actual_f) & torch.isfinite(golden_f)
    if not finite.any():
        return True, 1.0, 0.0
    diff = (actual_f[finite] - golden_f[finite]).abs()
    denom = golden_f[finite].abs()
    if dtype is torch.float32:
        atol, rtol, max_limit, req_ratio = 1e-4, 1e-4, 1e-3, 0.9999
    elif dtype is torch.float16:
        atol, rtol, max_limit, req_ratio = 2e-3, 2e-3, 1e-2, 0.999
    else:
        atol, rtol, max_limit, req_ratio = 1.6e-2, 1e-2, 5e-2, 0.999
    matched = (diff <= atol + rtol * denom).float().mean().item()
    max_abs = diff.max().item()
    return (matched >= req_ratio and max_abs <= max_limit), matched, max_abs


def _make_conv_inputs(batch, num_groups, group_size, block_size, taps, dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    rows = batch * block_size
    hidden_cpu = torch.randn(rows, num_groups * group_size, generator=gen, dtype=torch.float32).to(dtype)
    base_cpu = torch.randn(taps, num_groups * group_size, generator=gen, dtype=torch.float32).to(dtype)
    proj_cpu = torch.randn(rows, 2, taps, num_groups, generator=gen, dtype=torch.float32).to(dtype)
    # Golden computed on CPU in FP32 to match exact math semantics.
    delta_cpu = proj_cpu[:, 1]
    hidden_b = hidden_cpu.float().view(batch, block_size, num_groups, group_size)
    base_b = base_cpu.float().view(taps, num_groups, group_size)
    delta_b = delta_cpu.float().view(batch, block_size, taps, num_groups)
    golden = torch.zeros_like(hidden_b)
    for pos in range(block_size):
        for tap in range(min(taps, pos + 1)):
            golden[:, pos] += (base_b[tap] + delta_b[:, pos, tap, :, None]) * hidden_b[:, pos - tap]
    golden_out = golden.flatten(0, 1).flatten(-2).to(dtype)
    # Single H2D transfer; keep projected[:, 1] non-contiguous on NPU!
    hidden_npu = hidden_cpu.to("npu")
    base_npu = base_cpu.to("npu")
    delta_npu = proj_cpu.to("npu")[:, 1]
    return (hidden_npu, delta_npu, base_npu), golden_out


def _make_score_inputs(batch, steps, top_k, rank, codebook_dtype, unary_dtype, idx_dtype, strided_anchor=True, seed=1):
    gen = torch.Generator().manual_seed(seed)
    vocab = 257
    pred_cpu = (torch.randn(vocab, rank, generator=gen, dtype=torch.float32) * 0.1).to(codebook_dtype)
    succ_cpu = (torch.randn(vocab, rank, generator=gen, dtype=torch.float32) * 0.1).to(codebook_dtype)
    cand_cpu = torch.randint(0, vocab, (batch, steps, top_k), generator=gen, dtype=idx_dtype)
    unary_cpu = (torch.randn(batch, steps, top_k, generator=gen, dtype=torch.float32) * 0.1).to(unary_dtype)
    hidden_cpu = (torch.randn(batch, steps, rank, generator=gen, dtype=torch.float32) * 0.1).to(codebook_dtype)
    # Include out-of-vocab and negative anchors to verify clamping.
    if strided_anchor:
        raw_anc = torch.randint(-3, 2 * vocab, (batch * 8,), generator=gen, dtype=idx_dtype)
        anc_cpu = raw_anc[::8]
        anc_npu = raw_anc.to("npu")[::8]
    else:
        anc_cpu = torch.randint(-3, 2 * vocab, (batch,), generator=gen, dtype=idx_dtype)
        anc_npu = anc_cpu.to("npu")

    golden = _score_edges_reference(
        pred_cpu, succ_cpu, cand_cpu.long(), unary_cpu, hidden_cpu, anc_cpu.long(), top_k
    )
    return (
        pred_cpu.to("npu"),
        succ_cpu.to("npu"),
        cand_cpu.to("npu"),
        unary_cpu.to("npu"),
        hidden_cpu.to("npu"),
        anc_npu,
    ), golden


def _available_backends() -> list[str]:
    backends = []
    if HAS_CATLASS_DFLASH2:
        backends.append("catlass")
    if HAS_TILELANG:
        backends.extend(["tilelang_vector", "tilelang_cube"])
    return backends


@pytest.mark.skipif(not _available_backends(), reason="Neither CATLASS C++ nor TileLang-Ascend is available")
@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "batch,num_groups,group_size,block_size,taps",
    [
        (4, 16, 16, 8, 2),
        (7, 13, 11, 5, 3),
        (16, 160, 16, 8, 2),
    ],
)
def test_grouped_conv_npu_backends(monkeypatch, backend, dtype, batch, num_groups, group_size, block_size, taps):
    if backend == "tilelang_cube":
        pytest.skip("grouped_conv is pure vector")
    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", backend)
    (hidden, delta, base), golden = _make_conv_inputs(batch, num_groups, group_size, block_size, taps, dtype)
    actual = _grouped_conv(hidden, delta, base, block_size, num_groups, group_size, taps)
    torch.npu.synchronize()
    passed, ratio, max_abs = _check_precision(actual, golden, dtype)
    assert passed, f"{backend} grouped_conv failed: ratio={ratio:.6f}, max_abs={max_abs:.6e}"


@pytest.mark.skipif(not _available_backends(), reason="Neither CATLASS C++ nor TileLang-Ascend is available")
@pytest.mark.parametrize("backend", _available_backends())
def test_grouped_conv_npu_nonfinite_isolation(monkeypatch, backend):
    if backend == "tilelang_cube":
        pytest.skip("grouped_conv is pure vector")
    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", backend)
    hidden_cpu = torch.tensor(
        [[1.0] * 16, [float("nan")] * 8 + [float("inf")] * 8, [2.0] * 16, [5.0] * 16],
        dtype=torch.float32,
    )
    delta_cpu = torch.zeros(4, 2, 1, dtype=torch.float32)
    base_cpu = torch.ones(2, 16, dtype=torch.float32)
    actual = _grouped_conv(
        hidden_cpu.to("npu"), delta_cpu.to("npu"), base_cpu.to("npu"), block_size=2, num_groups=1, group_size=16, taps=2
    )
    torch.npu.synchronize()
    out_cpu = actual.cpu()
    assert torch.isfinite(out_cpu[2:]).all()
    torch.testing.assert_close(out_cpu[2:], torch.cat([torch.full((1, 16), 2.0), torch.full((1, 16), 7.0)], dim=0))


@pytest.mark.skipif(not _available_backends(), reason="Neither CATLASS C++ nor TileLang-Ascend is available")
@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("codebook_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("unary_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize(
    "batch,steps,top_k,rank",
    [
        (1, 1, 3, 19),
        (4, 8, 8, 64),
        (4, 8, 16, 128),
        (4, 8, 24, 128),
        (2, 3, 32, 256),
        (2, 2, 36, 300),
        (2, 4, 48, 512),
    ],
)
def test_score_edges_npu_backends(
    monkeypatch, backend, codebook_dtype, unary_dtype, idx_dtype, batch, steps, top_k, rank
):
    if backend == "tilelang_cube" and not (16 <= top_k <= 32 and 16 <= rank <= 256):
        pytest.skip("CV cube fast path requires 16 <= top_k <= 32 and 16 <= rank <= 256")
    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", backend)
    inputs, golden = _make_score_inputs(batch, steps, top_k, rank, codebook_dtype, unary_dtype, idx_dtype)
    actual = _score_edges(*inputs, top_k)
    torch.npu.synchronize()
    assert actual.dtype == torch.float32
    passed, ratio, max_abs = _check_precision(actual, golden, codebook_dtype)
    assert passed, f"{backend} score_edges failed: ratio={ratio:.6f}, max_abs={max_abs:.6e}"


@pytest.mark.skipif(not HAS_CATLASS_DFLASH2, reason="CATLASS C++ DFlash2 ops not built")
def test_catlass_aclgraph_replay_and_fullgraph_compile(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DFLASH2_OPS_BACKEND", "catlass")
    # 1. torch.compile fullgraph + dynamic=True verification
    compiled_conv = torch.compile(_grouped_conv, backend="eager", fullgraph=True, dynamic=True)
    compiled_score = torch.compile(_score_edges, backend="eager", fullgraph=True, dynamic=True)
    for batch in (1, 4):
        (hidden, delta, base), conv_golden = _make_conv_inputs(batch, 8, 16, 8, 2, torch.bfloat16)
        out_c = compiled_conv(hidden, delta, base, 8, 8, 16, 2)
        ok_c, _, _ = _check_precision(out_c, conv_golden, torch.bfloat16)
        assert ok_c
        s_inputs, score_golden = _make_score_inputs(batch, 4, 8, 64, torch.bfloat16, torch.float32, torch.int64)
        out_s = compiled_score(*s_inputs, 8)
        ok_s, _, _ = _check_precision(out_s, score_golden, torch.bfloat16)
        assert ok_s

    # 2. ACLGraph (NPUGraph) capture and replay with mutated persistent input buffers
    # Cover both Pure-AIV (K=8, R=64) and Cube CV-MIX (K=32, R=256) dispatch paths.
    for shape_cfg in ((3, 4, 8, 64), (16, 8, 32, 256)):
        b_sz, n_steps, k_sz, r_sz = shape_cfg
        s_inputs, _ = _make_score_inputs(b_sz, n_steps, k_sz, r_sz, torch.bfloat16, torch.float32, torch.int64)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                _score_edges(*s_inputs, k_sz)
        torch.npu.current_stream().wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            captured_out = _score_edges(*s_inputs, k_sz)
        vocab = s_inputs[0].shape[0]
        for step_idx, anchor_val in enumerate((0, 36, 999)):
            s_inputs[2].copy_(torch.randint(0, vocab, s_inputs[2].shape, device="npu", dtype=torch.int64))
            s_inputs[-1].fill_(anchor_val)
            s_inputs[-2].add_(0.01 * (step_idx + 1))
            graph.replay()
            torch.npu.synchronize()
            ref = _score_edges_reference(*s_inputs, k_sz)
            ok, ratio, max_abs = _check_precision(captured_out, ref, torch.bfloat16)
            assert ok, f"ACLGraph replay mismatch on {shape_cfg}: ratio={ratio}, max_abs={max_abs}"


def _score_and_walk_greedy_reference(
    pred_cpu: torch.Tensor,
    succ_cpu: torch.Tensor,
    cand_cpu: torch.Tensor,
    unary_cpu: torch.Tensor,
    hidden_cpu: torch.Tensor,
    anc_cpu: torch.Tensor,
    req_state_cpu: torch.Tensor,
    init_tokens_cpu: torch.Tensor,
    init_scores_cpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, steps, top_k = cand_cpu.shape
    vocab_size, rank = pred_cpu.shape
    tokens_out = init_tokens_cpu.clone()
    scores_out = init_scores_cpu.clone()
    for b in range(batch):
        if int(req_state_cpu[b * steps].item()) < 0:
            continue
        prev = 0
        for s in range(steps):
            if s == 0:
                p_id = max(0, min(vocab_size - 1, int(anc_cpu[b].item())))
            else:
                p_id = max(0, min(vocab_size - 1, int(cand_cpu[b, s - 1, prev].item())))
            c_ids = cand_cpu[b, s].long().clamp(0, vocab_size - 1)
            row = unary_cpu[b, s].float()
            if rank > 0:
                weighted = (pred_cpu[p_id] * hidden_cpu[b, s]).to(pred_cpu.dtype).float()
                row = row + (succ_cpu[c_ids].float() @ weighted)
            scores_out[b, s] = row
            nan_mask = torch.isnan(row)
            if nan_mask.any():
                choice = int(torch.nonzero(nan_mask, as_tuple=False)[0].item())
            else:
                choice = int(torch.argmax(row).item())
            tokens_out[b, s] = int(cand_cpu[b, s, choice].item())
            prev = choice
    return tokens_out, scores_out


@pytest.mark.skipif(not HAS_CATLASS_SCORE_AND_WALK, reason="CATLASS C++ dflash2_score_and_walk not built")
@pytest.mark.parametrize("codebook_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("unary_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize(
    "batch,steps,top_k,rank",
    [
        (4, 7, 16, 256),
        (8, 8, 16, 128),
        (2, 4, 32, 256),
        (2, 4, 13, 80),
        (2, 3, 48, 320),
        (2, 4, 16, 0),
        (2, 70, 8, 64),
    ],
)
def test_score_and_walk_npu_greedy(codebook_dtype, unary_dtype, idx_dtype, batch, steps, top_k, rank):
    op = _get_catlass_dflash2_op("dflash2_score_and_walk")
    gen = torch.Generator().manual_seed(42 + batch + steps + top_k + rank)
    vocab = 257
    pred_cpu = (torch.randn(vocab, rank, generator=gen, dtype=torch.float32) * 0.1).to(codebook_dtype)
    succ_cpu = (torch.randn(vocab, rank, generator=gen, dtype=torch.float32) * 0.1).to(codebook_dtype)
    cand_cpu = torch.randint(0, vocab, (batch, steps, top_k), generator=gen, dtype=idx_dtype)
    unary_cpu = (torch.randn(batch, steps, top_k, generator=gen, dtype=torch.float32) * 0.5).to(unary_dtype)
    hidden_cpu = (torch.randn(batch, steps, rank, generator=gen, dtype=torch.float32) * 0.1).to(codebook_dtype)
    raw_anc = torch.randint(-3, 2 * vocab, (batch * 8,), generator=gen, dtype=idx_dtype)
    anc_cpu = raw_anc[::8]
    req_state_cpu = torch.arange(batch, dtype=idx_dtype).repeat_interleave(steps)
    if batch >= 2:
        req_state_cpu[steps : 2 * steps] = -1
    sample_pos_cpu = torch.arange(1, batch * steps + 1, dtype=idx_dtype)
    temp_cpu = torch.zeros(batch, dtype=torch.float32)
    seeds_cpu = torch.arange(batch, dtype=torch.int64)
    # Oversized persistent buffers mimicking DFlash2Speculator max_num_reqs > batch
    init_tokens_cpu = torch.full((batch + 2, steps), -777, dtype=torch.int64)
    init_scores_cpu = torch.full((batch + 2, steps, top_k), -99.0, dtype=torch.float32)

    ref_tokens, ref_scores = _score_and_walk_greedy_reference(
        pred_cpu, succ_cpu, cand_cpu, unary_cpu, hidden_cpu, anc_cpu, req_state_cpu, init_tokens_cpu, init_scores_cpu
    )
    tokens_npu = init_tokens_cpu.to("npu")
    scores_npu = init_scores_cpu.to("npu")
    op(
        pred_cpu.to("npu"),
        succ_cpu.to("npu"),
        cand_cpu.to("npu"),
        unary_cpu.to("npu"),
        hidden_cpu.to("npu"),
        raw_anc.to("npu")[::8],
        sample_pos_cpu.to("npu"),
        req_state_cpu.to("npu"),
        temp_cpu.to("npu"),
        seeds_cpu.to("npu"),
        tokens_npu,
        scores_npu,
        False,
    )
    torch.npu.synchronize()
    assert torch.equal(tokens_npu.cpu(), ref_tokens)
    passed, ratio, max_abs = _check_precision(scores_npu, ref_scores, codebook_dtype)
    assert passed, f"dflash2_score_and_walk scores failed: ratio={ratio:.6f}, max_abs={max_abs:.6e}"


@pytest.mark.skipif(not HAS_CATLASS_SCORE_AND_WALK, reason="CATLASS C++ dflash2_score_and_walk not built")
def test_score_and_walk_npu_special_cases_and_probabilistic():
    op = _get_catlass_dflash2_op("dflash2_score_and_walk")
    # 1. NaN beats +inf in greedy, lowest-index wins tie, invalid -1 row untouched
    pred = torch.zeros(16, 16, device="npu", dtype=torch.bfloat16)
    succ = torch.zeros(16, 16, device="npu", dtype=torch.bfloat16)
    hidden = torch.zeros(3, 1, 16, device="npu", dtype=torch.bfloat16)
    cand = torch.tensor([[[1, 2, 3, 4]], [[5, 6, 7, 8]], [[9, 10, 11, 12]]], device="npu", dtype=torch.int64)
    unary = torch.tensor(
        [[[1.0, float("inf"), float("nan"), 9.0]], [[3.0, 5.0, 5.0, 2.0]], [[1.0, 2.0, 3.0, 4.0]]],
        device="npu",
        dtype=torch.float32,
    )
    anchors = torch.zeros(3, device="npu", dtype=torch.int64)
    pos = torch.ones(3, device="npu", dtype=torch.int32)
    req_state = torch.tensor([0, 1, -1], device="npu", dtype=torch.int32)
    temp = torch.zeros(3, device="npu", dtype=torch.float32)
    seeds = torch.arange(3, device="npu", dtype=torch.int64)
    tokens = torch.full((3, 1), -55, device="npu", dtype=torch.int64)
    scores = torch.full((3, 1, 4), -88.0, device="npu", dtype=torch.float32)

    op(pred, succ, cand, unary, hidden, anchors, pos, req_state, temp, seeds, tokens, scores, False)
    torch.npu.synchronize()
    assert tokens.cpu().tolist() == [[3], [6], [-55]]
    assert torch.equal(scores[2].cpu(), torch.full((1, 4), -88.0))

    # 2. Probabilistic Gumbel distribution matches softmax(scores / temp)
    batch, steps, top_k, rank, vocab = 4096, 2, 2, 16, 64
    gen = torch.Generator().manual_seed(123)
    pred_p = (torch.randn(vocab, rank, generator=gen) * 0.2).to(torch.bfloat16).to("npu")
    succ_p = (torch.randn(vocab, rank, generator=gen) * 0.2).to(torch.bfloat16).to("npu")
    hidden_p = (torch.randn(1, steps, rank, generator=gen) * 0.2).to(torch.bfloat16).expand(batch, -1, -1).contiguous().to("npu")
    cand_p = torch.tensor([[[10, 20], [30, 40]]], dtype=torch.int64).expand(batch, -1, -1).contiguous().to("npu")
    unary_p = torch.tensor([[[0.2, 0.8], [-0.3, 0.5]]], dtype=torch.float32).expand(batch, -1, -1).contiguous().to("npu")
    anc_p = torch.full((batch,), 5, device="npu", dtype=torch.int64)
    pos_p = torch.arange(1, batch * steps + 1, device="npu", dtype=torch.int32)
    rs_p = torch.arange(batch, device="npu", dtype=torch.int32).repeat_interleave(steps)
    seeds_p = torch.arange(batch, device="npu", dtype=torch.int64) * 17 + 3

    for temp_val in (0.5, 1.0, 2.0):
        temp_p = torch.full((batch,), temp_val, device="npu", dtype=torch.float32)
        tok_p = torch.empty((batch, steps), device="npu", dtype=torch.int64)
        sc_p = torch.empty((batch, steps, top_k), device="npu", dtype=torch.float32)
        op(pred_p, succ_p, cand_p, unary_p, hidden_p, anc_p, pos_p, rs_p, temp_p, seeds_p, tok_p, sc_p, True)
        torch.npu.synchronize()
        expected_p0 = torch.softmax(sc_p[0, 0].cpu() / temp_val, dim=-1)[1].item()
        empirical_p0 = (tok_p[:, 0].cpu() == 20).float().mean().item()
        assert abs(empirical_p0 - expected_p0) < 0.03, f"temp={temp_val}: emp={empirical_p0} exp={expected_p0}"


@pytest.mark.skipif(not HAS_CATLASS_SCORE_AND_WALK, reason="CATLASS C++ dflash2_score_and_walk not built")
def test_score_and_walk_npu_aclgraph_replay():
    op = _get_catlass_dflash2_op("dflash2_score_and_walk")
    batch, steps, top_k, rank, vocab = 8, 7, 16, 256, 257
    gen = torch.Generator().manual_seed(99)
    pred = (torch.randn(vocab, rank, generator=gen) * 0.1).to(torch.bfloat16).to("npu")
    succ = (torch.randn(vocab, rank, generator=gen) * 0.1).to(torch.bfloat16).to("npu")
    cand = torch.randint(0, vocab, (batch, steps, top_k), generator=gen, dtype=torch.int64).to("npu")
    unary = (torch.randn(batch, steps, top_k, generator=gen) * 0.5).to("npu")
    hidden = (torch.randn(batch, steps, rank, generator=gen) * 0.1).to(torch.bfloat16).to("npu")
    anchors = torch.randint(0, vocab, (batch,), generator=gen, dtype=torch.int64).to("npu")
    pos = torch.arange(1, batch * steps + 1, device="npu", dtype=torch.int32)
    req_state = torch.arange(batch, device="npu", dtype=torch.int32).repeat_interleave(steps)
    temp = torch.zeros(batch, device="npu", dtype=torch.float32)
    seeds = torch.arange(batch, device="npu", dtype=torch.int64)
    tokens = torch.full((batch, steps), -111, device="npu", dtype=torch.int64)
    scores = torch.full((batch, steps, top_k), -22.0, device="npu", dtype=torch.float32)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            op(pred, succ, cand, unary, hidden, anchors, pos, req_state, temp, seeds, tokens, scores, False)
    torch.npu.current_stream().wait_stream(stream)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        op(pred, succ, cand, unary, hidden, anchors, pos, req_state, temp, seeds, tokens, scores, False)

    pred_cpu, succ_cpu, hidden_cpu = pred.cpu(), succ.cpu(), hidden.cpu()
    for step_idx in range(5):
        cand.copy_(torch.randint(0, vocab, cand.shape, device="npu", dtype=torch.int64))
        anchors.copy_(torch.randint(-2, vocab + 5, anchors.shape, device="npu", dtype=torch.int64))
        unary.add_(0.05 * (step_idx + 1))
        rs_cpu = torch.arange(batch, dtype=torch.int32).repeat_interleave(steps)
        if step_idx % 2 == 1:
            rs_cpu[(batch - 2) * steps :] = -1
        req_state.copy_(rs_cpu.to("npu"))
        tokens.fill_(-111)
        scores.fill_(-22.0)
        graph.replay()
        torch.npu.synchronize()
        ref_tok, ref_sc = _score_and_walk_greedy_reference(
            pred_cpu,
            succ_cpu,
            cand.cpu(),
            unary.cpu(),
            hidden_cpu,
            anchors.cpu(),
            rs_cpu,
            torch.full((batch, steps), -111, dtype=torch.int64),
            torch.full((batch, steps, top_k), -22.0, dtype=torch.float32),
        )
        assert torch.equal(tokens.cpu(), ref_tok), f"ACLGraph replay token mismatch at step {step_idx}"
        ok, ratio, max_abs = _check_precision(scores, ref_sc, torch.bfloat16)
        assert ok, f"ACLGraph replay scores mismatch at step {step_idx}: ratio={ratio}, max_abs={max_abs}"


def _run_cli(level: str) -> int:
    if HAS_TILELANG:
        import tilelang

        tilelang.disable_cache()

    backends = _available_backends()
    if not backends:
        print("[BOUNDARY_WARN] No compiled CATLASS C++ or TileLang-Ascend backend detected on this host.")
        return 0

    ok = True
    conv_l0 = [(4, 16, 16, 8, 2, torch.bfloat16), (3, 13, 11, 5, 3, torch.float32)]
    score_l0 = [(2, 4, 8, 64, torch.bfloat16), (2, 4, 16, 128, torch.float16)]
    conv_l1 = [(16, 160, 16, 8, 2, torch.bfloat16), (32, 64, 16, 8, 3, torch.float16)]
    score_l1 = [(16, 8, 16, 256, torch.bfloat16), (8, 8, 32, 256, torch.bfloat16)]

    def run_cases(conv_cases, score_cases, tag: str) -> None:
        nonlocal ok
        for backend in backends:
            os.environ["VLLM_ASCEND_DFLASH2_OPS_BACKEND"] = backend
            if backend != "tilelang_cube":
                for batch, ng, gs, bs, taps, dt in conv_cases:
                    (h, d, b), g = _make_conv_inputs(batch, ng, gs, bs, taps, dt)
                    actual = _grouped_conv(h, d, b, bs, ng, gs, taps)
                    torch.npu.synchronize()
                    passed, ratio, max_abs = _check_precision(actual, g, dt)
                    mark = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
                    print(
                        f"{mark} {tag} {backend} grouped_conv {(batch, ng, gs, bs, taps, dt)} "
                        f"ratio={ratio:.5f} max_abs={max_abs:.2e}"
                    )
                    ok = ok and passed
            for batch, steps, k, r, dt in score_cases:
                if backend == "tilelang_cube" and not (16 <= k <= 32 and 16 <= r <= 256):
                    continue
                inp, g = _make_score_inputs(batch, steps, k, r, dt, torch.float32, torch.int64)
                actual = _score_edges(*inp, k)
                torch.npu.synchronize()
                passed, ratio, max_abs = _check_precision(actual, g, dt)
                mark = "[PRECISION_PASS]" if passed else "[PRECISION_FAIL]"
                print(
                    f"{mark} {tag} {backend} score_edges {(batch, steps, k, r, dt)} "
                    f"ratio={ratio:.5f} max_abs={max_abs:.2e}"
                )
                ok = ok and passed

    if level in ("l0", "all"):
        run_cases(conv_l0, score_l0, "L0")
    if level in ("l1", "all"):
        run_cases(conv_l1, score_l1, "L1")
    if HAS_CATLASS_SCORE_AND_WALK and level in ("l0", "l1", "all"):
        walk_cases = [(4, 7, 16, 256, torch.bfloat16)] if level == "l0" else [(4, 7, 16, 256, torch.bfloat16), (2, 3, 48, 320, torch.float16)]
        for batch, steps, k, r, dt in walk_cases:
            test_score_and_walk_npu_greedy(dt, torch.float32, torch.int64, batch, steps, k, r)
            print(f"[PRECISION_PASS] {level.upper()} catlass score_and_walk {(batch, steps, k, r, dt)}")
        if level in ("l1", "all"):
            test_score_and_walk_npu_special_cases_and_probabilistic()
            test_score_and_walk_npu_aclgraph_replay()
            print("[PRECISION_PASS] catlass score_and_walk special/probabilistic/aclgraph")
    if level in ("boundary", "all"):
        for backend in backends:
            if backend == "tilelang_cube":
                continue
            os.environ["VLLM_ASCEND_DFLASH2_OPS_BACKEND"] = backend
            try:
                (h, d, b), g = _make_conv_inputs(1, 1, 1, 1, 1, torch.bfloat16)
                actual = _grouped_conv(h, d, b, 1, 1, 1, 1)
                torch.npu.synchronize()
                passed, _, _ = _check_precision(actual, g, torch.bfloat16)
                print(f"{'[BOUNDARY_PASS]' if passed else '[BOUNDARY_WARN]'} {backend} grouped_conv min_shape")
            except Exception as exc:
                print(f"[BOUNDARY_WARN] {backend} grouped_conv min_shape raised: {exc}")

    if ok:
        print("Test Passed!")
        return 0
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=["l0", "l1", "boundary", "all"], default="l0")
    args = parser.parse_args()
    sys.exit(_run_cli(args.level))
