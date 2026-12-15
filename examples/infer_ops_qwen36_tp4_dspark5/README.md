# Qwen3.6-27B-W8A8 (TP4 + DSpark=5) with `infer-ops`

This integration connects `vllm-ascend` (`v0.30.0` + `AscendMegaGDNBackend`) with the custom Ascend C operator library [`NAIE-lab/infer-ops`](https://github.com/NAIE-lab/infer-ops) for **Qwen3.6-27B-W8A8** (and **Qwen3.8-27B-W8A8**) TP4 + DSpark speculative decoding.

## Integrated Operators

- **GDN Linear Attention (48 layers)**:
  - `MegaGdnFullDecode` (`INFER_OPS_FUSE_GDN_INPROJ=1`): zero-copy `FRACTAL_NZ` `in_proj_qkv`/`in_proj_z` (or merged `in_proj_qkvz`) + BF16 `in_proj_ba` + paged discrete-SSM decode in 1 ACLGraph-captured `MIX_AIC_1_2` kernel launch.
  - `MegaGdnPrefillOp` / `MegaGdnMtpDecode`: prefill & mixed-batch native backend via `vllm_ascend/ops/gdn.py` (`VLLM_ASCEND_GDN_BACKEND=mega` or `infer_ops`).
  - V1 profile-run workspace pre-allocation (`_prepare_mega_gdn_device`) so `determine_available_memory()` accounts for MegaGDN persistent buffers before KV cache sizing.
- **Target Model Comm + Norm + Quant + Attention**:
  - 47× dual-output P2P AllReduce + GemmaRMSNorm + DynamicQuant (`Key 2`: INT8 + FP32 scale + residual + exact BF16 for mixed W8A8/BF16 GDN layers).
  - 80× pure-INT8 P2P AllReduce + GemmaRMSNorm + DynamicQuant (`Key 1` direct for `T < 24`, `Key 3` TP4 2-stage RS+AG for `T >= 24 && T % 4 == 0`) + prefill `GammaAddRmsNormQuant`.
  - 1× final P2P AllReduce + GemmaRMSNorm (BF16) + 16× full-attention `SplitQkvRmsnormRope`.
- **DSpark 5-Layer Drafter**:
  - 10× P2P AllReduce + RMSNorm (`gamma_offset=0.0`).
  - `DsparkContextKvNormRope`, `DsparkSplitQkvRmsnormRope`, and `DsparkMarkovDecode` (`Key 2` TP4 P2P sharded, skipping LMHead HCCL AllGather).
  - Phase-2 `UpdatableGraph` ACLGraph (`INFER_OPS_DSPARK_ACLGRAPH=1`, default buckets `[1, 2, 4, 8]`).

## Quick Start

Install the `infer-ops` wheel (built from `https://github.com/NAIE-lab/infer-ops`), then launch with either:

1. The provided script:
   ```bash
   bash examples/infer_ops_qwen36_tp4_dspark5/serve_qwen36_tp4_dspark5.sh \
       0,1,4,5 18080 /path/to/Qwen3.6-27B-W8A8 /path/to/Qwen3.6-27B-DSpark 1
   ```
2. Or auto-select the worker via environment variable without passing `--worker-cls`:
   ```bash
   export VLLM_ASCEND_ENABLE_INFER_OPS=1
   export VLLM_ASCEND_GDN_BACKEND=mega
   ```

## Runtime Inspection

With `--enable-server-load-tracking` or dev endpoints enabled, inspect all active hooks, ACLGraph capture hits, and P2P sticky error flags across TP ranks:

```bash
curl -s http://127.0.0.1:18080/collective_rpc \
    -H 'Content-Type: application/json' \
    -d '{"method":"inspect_infer_ops"}'
```

## Paired Full GSM8K Validation (`Qwen3.6-27B-W8A8`, TP4, DSpark=5, 1,319 Questions)

| Arm | Exact Match | Delta | Throughput | Mean Accept Len | P2P `sticky_err` |
|---|---:|---:|---:|---:|---|
| Stock `NPUWorker` (`VLLM_ASCEND_GDN_BACKEND=fla`) | `1281 / 1319` (`97.12%`) | — | `404.4 tok/s` | `4.715` | — |
| `QwenFusedAscendWorker` (`infer-ops` full fusion) | `1281 / 1319` (`97.12%`) | `+0` (`0.00 pp`) | `699.3 tok/s` (`1.73x`) | `4.731` | `ar=0, ag=0, markov=0` |
