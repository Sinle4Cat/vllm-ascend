# PyPTO V14 SHMEM Mega-Kernel Integration (Qwen3-Next W8A8 TP=4 + DSpark K=7)

> Detailed Chinese deployment & operations guide: [`USAGE_zh.md`](USAGE_zh.md)

This directory contains the launch script and configuration reference for `vllm_ascend.pypto`, an opt-in PyPTO V14 SHMEM Mega-Kernel target-verify acceleration package built on stock `pypto 0.3.0`, CANN 9.2.1, and vLLM-Ascend v0.30.0.

## Key Properties

- **Opt-in & zero impact on default runs**: Disabled by default (`VLLM_ASCEND_ENABLE_PYPTO_V14=0`). When enabled, `vllm_ascend/platform.py` selects `vllm_ascend.pypto.worker.PyptoV14Worker` automatically (or pass `--worker-cls vllm_ascend.pypto.worker.PyptoV14Worker`).
- **Target-verify only**: DSpark 5-layer draft model and native prefill/mixed paths remain 100% untouched vLLM-Ascend.
- **Zero-copy FRACTAL_NZ weights + zero-copy LBNHC KV cache**: Zero weight format mutations, keeping native prefill TTFT unregressed.
- **In-kernel direct-HCCS SHMEM AllReduce + zero-VRAM Ascend Triton boundary ops**: Eliminates 126 HCCL calls, 111 launches, and 16 `reshape_and_cache` calls per verify step via direct paged KV-cache writes.

## Quickstart

```bash
# Default mode: V14-2K-Turbo (B=8, MIXED=0) — best C8 speed, GSM8K 96.74%, ~6.2-6.8 GiB free HBM
bash examples/pypto_v14/serve_qwen3_next_dspark_k7.sh /tmp/run-2k 49518 16384

# Alternative: V14-1K-Turbo (B=1,8, MIXED=0) — adds dedicated B=1 bucket for C1 latency, fastest compile (~57s)
PYPTO_V14_KERNEL_MODE=1k PYPTO_V14_BATCH_SIZES=1,8 \
  bash examples/pypto_v14/serve_qwen3_next_dspark_k7.sh /tmp/run-1k 49518 8192
```

## Environment Variables

| Variable | Default | Description |
| :--- | :---: | :--- |
| `VLLM_ASCEND_ENABLE_PYPTO_V14` | `0` | Set `1` to enable `PyptoV14Worker` automatically via `platform.py` |
| `PYPTO_V14_KERNEL_MODE` | `2k` | Kernel preset: `2k` (recommended default), `1k` (single mega-kernel), `3k` (legacy 3-kernel) |
| `PYPTO_V14_BATCH_SIZES` | `8` | Comma-separated static verify buckets (`8`, `1,8`, `1,4,8`) |
| `PYPTO_V14_MIXED` | `0` | Keep `0` (native compiled prefill/mixed + PyPTO `NPUGraph` pure spec-decode verify) |
| `PYPTO_V14_WS_MIN_MB` | `0` | Dynamic shared workspace floor in MiB (`0` allocates exact max workspace ~81–85 MiB) |
| `PYPTO_V14_STAT_DIR` | unset | Optional directory to write `install-rank*.json` and `stats-*-rank*.json` |

## Verified 910B4 x 4 Benchmarks (Qwen3.8-27B-W8A8 + DSpark K=7, KV=11.0 GiB)

### Full GSM8K 1319 (`C=8, max_num_batched_tokens=16384`)

| Config | Accuracy | Accept Rate | Wall Time | TTFT / TPOT_mean / TPOT_wt | Steady Free HBM | Compile |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Official Native (v0.30.0) | 1277/1319 (96.82%) | 58.89% | 1528.5 s | 594.1 / 17.68 / 18.28 ms | ~8.28 GiB | — |
| V14-3K (`B=1,4,8`) | 1275/1319 (96.66%) | 59.04% | 1198.6 s | 509.5 / 15.13 / 15.80 ms | 2.34 GiB | 271 s (9 kernels) |
| **V14-2K-Turbo (`B=8`, default)** | **1276/1319 (96.74%)** | **58.95%** | **1179.4 s** | **504.8 / 15.25 / 15.89 ms** | **6.24–6.31 GiB** | **87 s (2 kernels)** |
| V14-1K-Turbo (`B=1,8`) | 1275/1319 (96.66%) | 59.30% | 1184.1 s | 508.8 / 15.31 / 15.92 ms | 6.08–6.14 GiB | 57 s (2 kernels) |
