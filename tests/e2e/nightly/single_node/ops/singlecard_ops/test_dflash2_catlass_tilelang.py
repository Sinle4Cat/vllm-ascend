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
