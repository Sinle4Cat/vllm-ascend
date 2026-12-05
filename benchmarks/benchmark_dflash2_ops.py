# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Benchmark DFlash2 grouped_conv and score_edges across Reference, Triton, CATLASS C++, and TileLang on A2/A3."""

from __future__ import annotations

import argparse
import os
import statistics
from functools import partial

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

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _triton_dflash2_grouped_conv_kernel(
        x_ptr,
        delta_ptr,
        base_ptr,
        output_ptr,
        x_stride_row,
        delta_stride_row,
        delta_stride_tap,
        base_stride_tap,
        output_stride_row,
        NUM_CHANNELS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        TAPS: tl.constexpr,
        ELEMENT_BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0) // triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
        col_block = tl.program_id(0) % triton.cdiv(NUM_CHANNELS, ELEMENT_BLOCK)
        channels = col_block * ELEMENT_BLOCK + tl.arange(0, ELEMENT_BLOCK)
        mask = channels < NUM_CHANNELS
        groups = channels // GROUP_SIZE
        position = row % BLOCK_SIZE
        delta_row = delta_ptr + row * delta_stride_row
        x_row = x_ptr + row * x_stride_row
        acc = (
            tl.load(base_ptr + channels, mask=mask, other=0.0).to(tl.float32)
            + tl.load(delta_row + groups, mask=mask, other=0.0).to(tl.float32)
        ) * tl.load(x_row + channels, mask=mask, other=0.0).to(tl.float32)
        for tap in tl.static_range(1, TAPS):
            tap_mask = mask & (position >= tap)
            coeff = tl.load(base_ptr + tap * base_stride_tap + channels, mask=tap_mask, other=0.0).to(
                tl.float32
            ) + tl.load(delta_row + tap * delta_stride_tap + groups, mask=tap_mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + (row - tap) * x_stride_row + channels, mask=tap_mask, other=0.0).to(tl.float32)
            acc += coeff * xv
        tl.store(output_ptr + row * output_stride_row + channels, acc, mask=mask)

    @triton.jit
    def _triton_dflash2_score_edges_kernel(
        predecessor_ptr,
        successor_ptr,
        candidate_ptr,
        unary_ptr,
        hidden_ptr,
        anchor_ptr,
        output_ptr,
        anchor_stride,
        vocab_size,
        NUM_STEPS: tl.constexpr,
        TOP_K: tl.constexpr,
        RANK: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        position = tl.program_id(0)
        req_idx = position // NUM_STEPS
        step = position % NUM_STEPS
        k = tl.arange(0, BLOCK_K)
        r = tl.arange(0, BLOCK_R)
        k_mask = k < TOP_K
        r_mask = r < RANK
        candidate_ids = tl.load(candidate_ptr + position * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
        if step == 0:
            anchor = tl.load(anchor_ptr + req_idx * anchor_stride).to(tl.int64)
            anchor = tl.minimum(tl.maximum(0, anchor), vocab_size - 1)
            predecessor_ids = tl.zeros_like(candidate_ids) + anchor
        else:
            predecessor_ids = tl.load(candidate_ptr + (position - 1) * TOP_K + k, mask=k_mask, other=0).to(tl.int64)
        unary = tl.load(unary_ptr + position * TOP_K + k, mask=k_mask, other=0.0)
        hidden = tl.load(hidden_ptr + position * RANK + r, mask=r_mask, other=0.0)
        mask = k_mask[:, None] & r_mask[None, :]
        predecessors = tl.load(predecessor_ptr + predecessor_ids[:, None] * RANK + r[None, :], mask=mask, other=0.0)
        successors = tl.load(successor_ptr + candidate_ids[:, None] * RANK + r[None, :], mask=mask, other=0.0)
        weighted = predecessors.to(tl.float32) * hidden[None, :].to(tl.float32)
        edges = tl.dot(weighted.to(successors.dtype), tl.trans(successors))
        tl.store(
            output_ptr + (position * TOP_K + k[:, None]) * TOP_K + k[None, :],
            unary[None, :].to(tl.float32) + edges.to(tl.float32),
            mask=k_mask[:, None] & k_mask[None, :],
        )


def _triton_grouped_conv(x: torch.Tensor, delta: torch.Tensor, base: torch.Tensor, block_size: int, group_size: int):
    num_rows, num_channels = x.shape
    output = torch.empty_like(x)
    if num_rows == 0:
        return output
    element_block = 1024 if num_rows >= 128 and num_channels % 1024 == 0 else 512
    grid = (num_rows * triton.cdiv(num_channels, element_block),)
    _triton_dflash2_grouped_conv_kernel[grid](
        x,
        delta,
        base,
        output,
        x.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        output.stride(0),
        NUM_CHANNELS=num_channels,
        BLOCK_SIZE=block_size,
        GROUP_SIZE=group_size,
        TAPS=base.shape[0],
        ELEMENT_BLOCK=element_block,
    )
    return output


def _triton_score_edges(
    pred_table: torch.Tensor,
    succ_table: torch.Tensor,
    cand_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_ids: torch.Tensor,
):
    batch, steps, top_k = cand_ids.shape
    output = cand_ids.new_empty((batch, steps, top_k, top_k), dtype=torch.float32)
    if batch == 0 or steps == 0 or top_k == 0:
        return output
    vocab_size, rank = pred_table.shape
    _triton_dflash2_score_edges_kernel[(batch * steps,)](
        pred_table,
        succ_table,
        cand_ids.contiguous(),
        unary_logits.contiguous(),
        hidden.contiguous(),
        anchor_ids,
        output,
        anchor_ids.stride(0),
        vocab_size,
        NUM_STEPS=steps,
        TOP_K=top_k,
        RANK=rank,
        BLOCK_K=max(16, triton.next_power_of_2(top_k)),
        BLOCK_R=max(16, triton.next_power_of_2(rank)),
    )
    return output


def measure_us(fn, iterations: int, use_graph: bool, replay_inner: int = 20) -> float:
    for _ in range(10):
        fn()
    torch.npu.synchronize()

    if use_graph:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(replay_inner):
                fn()
        torch.npu.synchronize()
        for _ in range(3):
            graph.replay()
        torch.npu.synchronize()
        run_fn = graph.replay
        denom = iterations * replay_inner
    else:
        run_fn = fn
        denom = iterations

    timings = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            run_fn()
        end.record()
        torch.npu.synchronize()
        timings.append(start.elapsed_time(end) * 1000.0 / denom)
    return statistics.median(timings)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 128])
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--num-groups", type=int, default=160)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--taps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=151936)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--include-triton", action="store_true")
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    backends = ["reference"]
    if args.include_triton and HAS_TRITON:
        backends.append("triton")
    if _get_catlass_dflash2_op("dflash2_grouped_conv") is not None:
        backends.append("catlass")
    if HAS_TILELANG:
        backends.extend(["tilelang_vector", "tilelang_cube"])

    print(f"device={torch.npu.get_device_name()}, dtype={dtype}, graph={args.graph}, backends={backends}")

    print("\n=== DFlash2 grouped_conv (us) ===")
    conv_backends = [b for b in backends if b != "tilelang_cube"]
    print("batch," + ",".join(conv_backends))
    for batch in args.batches:
        torch.npu.empty_cache()
        rows = batch * args.block_size
        hidden = torch.randn(rows, args.num_groups * args.group_size, device="npu", dtype=dtype) * 0.1
        base = torch.randn(args.taps, args.num_groups * args.group_size, device="npu", dtype=dtype) * 0.1
        proj = torch.randn(rows, 2, args.taps, args.num_groups, device="npu", dtype=dtype) * 0.1
        delta = proj[:, 1]
        ref_out = _grouped_conv_reference(
            hidden, delta, base, args.block_size, args.num_groups, args.group_size, args.taps
        )
        row_vals = [str(batch)]
        for backend in conv_backends:
            if backend == "triton":
                fn = partial(_triton_grouped_conv, hidden, delta, base, args.block_size, args.group_size)
            else:
                os.environ["VLLM_ASCEND_DFLASH2_OPS_BACKEND"] = backend
                fn = partial(
                    _grouped_conv, hidden, delta, base, args.block_size, args.num_groups, args.group_size, args.taps
                )
            torch.testing.assert_close(fn(), ref_out, rtol=2e-2, atol=2e-2)
            row_vals.append(f"{measure_us(fn, args.iterations, args.graph):.2f}")
        print(",".join(row_vals))

    print("\n=== DFlash2 score_edges (us) ===")
    print("batch," + ",".join(backends))
    for batch in args.batches:
        torch.npu.empty_cache()
        pred = torch.randn(args.vocab, args.rank, device="npu", dtype=dtype) * 0.1
        succ = torch.randn_like(pred) * 0.1
        ids = torch.randint(args.vocab, (batch, args.steps, args.top_k), device="npu")
        unary = torch.randn(batch, args.steps, args.top_k, device="npu", dtype=torch.float32) * 0.1
        hidden = torch.randn(batch, args.steps, args.rank, device="npu", dtype=dtype) * 0.1
        anchor = torch.randint(args.vocab, (batch * args.block_size,), device="npu")[:: args.block_size]
        ref_out = _score_edges_reference(pred, succ, ids, unary, hidden, anchor, args.top_k)
        row_vals = [str(batch)]
        for backend in backends:
            if backend == "tilelang_cube" and not (16 <= args.top_k <= 32 and 16 <= args.rank <= 256):
                row_vals.append("N/A")
                continue
            if backend == "triton":
                fn = partial(_triton_score_edges, pred, succ, ids, unary, hidden, anchor)
            else:
                os.environ["VLLM_ASCEND_DFLASH2_OPS_BACKEND"] = backend
                fn = partial(_score_edges, pred, succ, ids, unary, hidden, anchor, args.top_k)
            torch.testing.assert_close(fn(), ref_out, rtol=2e-2, atol=2e-2)
            row_vals.append(f"{measure_us(fn, args.iterations, args.graph):.2f}")
        print(",".join(row_vals))

    fused_walk_op = _get_catlass_dflash2_op("dflash2_score_and_walk")
    if fused_walk_op is not None and args.top_k <= 256:
        walk_kernel = None
        if HAS_TRITON:
            try:
                from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import _selector_walk_kernel_ascend

                walk_kernel = _selector_walk_kernel_ascend
            except Exception:
                walk_kernel = None
        walk_backends = []
        if args.include_triton and HAS_TRITON and walk_kernel is not None:
            walk_backends.append("triton+walk")
        if _get_catlass_dflash2_op("dflash2_score_edges") is not None and walk_kernel is not None:
            walk_backends.append("catlass+walk")
        walk_backends.append("catlass_fused_walk")
        print("\n=== DFlash2 score_and_walk (us) ===")
        print("batch," + ",".join(walk_backends))
        block_k = max(16, 1 << (args.top_k - 1).bit_length())
        for batch in args.batches:
            torch.npu.empty_cache()
            pred = torch.randn(args.vocab, args.rank, device="npu", dtype=dtype) * 0.1
            succ = torch.randn_like(pred) * 0.1
            ids = torch.randint(args.vocab, (batch, args.steps, args.top_k), device="npu")
            unary = torch.randn(batch, args.steps, args.top_k, device="npu", dtype=torch.float32) * 0.1
            hidden = torch.randn(batch, args.steps, args.rank, device="npu", dtype=dtype) * 0.1
            anchor = torch.randint(args.vocab, (batch * args.block_size,), device="npu")[:: args.block_size]
            pos = torch.arange(1, batch * args.steps + 1, device="npu", dtype=torch.int32)
            req_state = torch.arange(batch, device="npu", dtype=torch.int32).repeat_interleave(args.steps)
            temp = torch.zeros(batch, device="npu", dtype=torch.float32)
            seeds = torch.arange(batch, device="npu", dtype=torch.int64)
            tokens = torch.empty((batch, args.steps), device="npu", dtype=torch.int64)
            realized = torch.empty((batch, args.steps, args.top_k), device="npu", dtype=torch.float32)

            def _run_walk(score_fn):
                scores = score_fn()
                walk_kernel[(batch,)](
                    scores,
                    ids,
                    pos,
                    req_state,
                    temp,
                    seeds,
                    tokens,
                    realized,
                    num_steps=args.steps,
                    top_k=args.top_k,
                    BLOCK_K=block_k,
                    SAMPLE_PROBABILISTIC=False,
                    USE_FP64=False,
                )
                return tokens

            row_vals = [str(batch)]
            for backend in walk_backends:
                if backend == "triton+walk":
                    fn = partial(_run_walk, partial(_triton_score_edges, pred, succ, ids, unary, hidden, anchor))
                elif backend == "catlass+walk":
                    os.environ["VLLM_ASCEND_DFLASH2_OPS_BACKEND"] = "catlass"
                    fn = partial(_run_walk, partial(_score_edges, pred, succ, ids, unary, hidden, anchor, args.top_k))
                else:
                    fn = partial(
                        fused_walk_op,
                        pred,
                        succ,
                        ids,
                        unary,
                        hidden,
                        anchor,
                        pos,
                        req_state,
                        temp,
                        seeds,
                        tokens,
                        realized,
                        False,
                    )
                row_vals.append(f"{measure_us(fn, args.iterations, args.graph):.2f}")
            print(",".join(row_vals))


if __name__ == "__main__":
    main()
