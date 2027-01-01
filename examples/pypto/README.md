# PyPTO v10 Pure-BF16 Full-Model Runtime Integration for vLLM-Ascend v0.30.0

Zero-invasion, opt-in integration of the Ascend 910B PyPTO v10 **Pure-BF16 / Zero-Quantization** full-model runtime
(`PyPtoPrefillMegaEngine` with SP Padding + Sharded L63/SP-fc + `K=3` 8K 2-stream pipeline + `PyPTO V14-2K SHMEM Decode` with `m_t=48` / `ab_pad32` zero-copy + `TP-Sharded Fast Greedy LM Head (M1 BF16 + Mode-5 Direct-IPC P2P Argmax)` + **Pure-BF16** `DSpark Single-Pass M1 BF16 + K-Sharded fc + Sharded P2P Markov UpdatableGraph v3` + Mechanism 1 Ascend C operators)
for `Qwen3.8-27B-W8A8` (`TP=4`, `DSpark K=7` and `DSpark K=5`, **ZERO quantization applied to DSpark**) and `Qwen3.5` hybrid GDN/Full-Attention models.

## 1. Build Companion Operator Runtime (`sinle4cat/xllm_ops` `pypto` branch)

```bash
git clone -b pypto https://gitcode.com/sinle4cat/xllm_ops.git
cd xllm_ops/xllm_ops/gdn_pypto_runtime
bash build_gdn_pypto_runtime.sh
```

This builds all Mechanism 1 device fatbins (`build/*.o`, including single-pass `TileM=32/48/64` BF16 FRACTAL_NZ GEMM and Mode-5 Direct-IPC P2P global argmax merge) and `_gdn_pypto_ext*.so` in `xllm_ops/xllm_ops/gdn_pypto_runtime/`.

## 2. Launch vLLM Server

Enable either via the single opt-in env flag `VLLM_ASCEND_ENABLE_PYPTO=1` (zero impact
when `0` / unset) or explicitly via `--worker-cls vllm_ascend.pypto.worker.GdnPyPtoWorker`:

```bash
export GDN_PYPTO_RUNTIME_DIR=/path/to/xllm_ops/xllm_ops/gdn_pypto_runtime
export VLLM_ASCEND_ENABLE_PYPTO=1
bash examples/pypto/serve_qwen38_27b_tp4_dspark7_v7.sh
# Or for DSpark K=5 (Q=6, StaticS=6 + V14-2K T=6/24/48):
bash examples/pypto/serve_qwen38_27b_tp4_dspark5_v7.sh
```

### Key Runtime Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VLLM_ASCEND_ENABLE_PYPTO` | `0` | Opt-in switch selecting `vllm_ascend.pypto.worker.GdnPyPtoWorker` (`pypto_mech1` + V14-2K + v10 pure-BF16 opts) |
| `GDN_PYPTO_RUNTIME_DIR` | — | Path to compiled `xllm_ops/gdn_pypto_runtime` containing `_gdn_pypto_ext*.so` & `build/` |
| `GDN_PYPTO_BACKEND` | `pypto_mech1` (when `VLLM_ASCEND_ENABLE_PYPTO=1`) | `official` / `aclnn_megagdn` / `pypto_mech1` |
| `GDN_PYPTO_ENABLE_V14_DECODE` | `1` (when `VLLM_ASCEND_ENABLE_PYPTO=1`) | Enable PyPTO V14 SHMEM Mega-Kernel Decode for `B<=8` |
| `GDN_PYPTO_V14_KERNEL_MODE` | `2k` | V14-2K-Turbo (`2k`: 2 mega-kernels/bucket, `16.40 GiB` KV on 32GB 910B4) |
| `GDN_PYPTO_V14_BUCKETS` | `1,4,8` | Decode buckets (`1,4,8`, `1,4,8,16`, or `auto`) |
| `GDN_PYPTO_V14_USE_MEGA_MTP` | `1` | Fuse 5-op GDN MTP decode into single-kernel `MegaGdnMtpDecode` inside V14-2K |
| `GDN_PYPTO_V14_T48_MT` | `48` | Tile `m_t=48` for `T=48` (`B=8, K=5`) inside V14-2K |
| `GDN_PYPTO_V14_AB_PAD32_ZEROCOPY` | `1` | Single-MTE2 strided `ab_pad32` zero-copy read in `MegaGdnMtpDecode` (eliminates 47 `unpack_ab_pad32_triton` launches/step, bit-exact `0.0`) |
| `GDN_PYPTO_V14_L63_P2P` | `1` | Replace Layer 63 HCCL with Direct-IPC HCCS P2P inside V14-2K |
| `GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB` | `96` | Streaming Layer 63 `aux_hidden_states` AllGather memory cap (prevents HBM spikes at `T=8192/8448`) |
| `GDN_PYPTO_PREFILL_PAD_SP` | `1` | Virtually pad unaligned `T>=256` mixed prefills to `8*TP`, eliminating 127 Mode-3 tail kernels and unlocking Sharded L63 + SP-fc |
| `GDN_PYPTO_PREFILL_SHARDED_L63` | `1` | Sharded Layer-63 RS+RMSNorm on SP partitions |
| `GDN_PYPTO_PREFILL_SP_FC` | `1` | 4-way SP-sharded DSpark `combine_hidden_states` `fc` + single reused AG buffer |
| `GDN_PYPTO_PREFILL_PIPE_CHUNKS` | `auto` (`3` for `T>=4096`) | Override 2-stream W8A8 prefill pipeline chunks; `K=3` for `T>=4096` saves `16~19 ms` on live 64L 8K mixed prefill vs `K=4` |
| `GDN_PYPTO_DSPARK_DRAFT_GRAPH` | `1` | **v10**: Pure-BF16 `UpdatableGraph v3` for DSpark 5L (single-pass `TileM=16/32/48/64` M1 BF16 GEMM + Mode-0 Direct-IPC P2P+Res+RMSNorm + non-causal FIA + TP-sharded Markov, ZERO quantization) |
| `GDN_PYPTO_DSPARK_CTX_KV_GRAPH` | `1` | **v10**: Dual capture `g_full` (folds pure-BF16 `_fused_kv_weight` + `k_norm` + `RoPE` + KV write into 1 graph for 100% of pure decode steps) & `g_query` (large-context prefill/mixed) |
| `GDN_PYPTO_DSPARK_FC_KSHARD` | `1` | **v10**: Zero-copy K-sharded pure-BF16 `fc` via FRACTAL_NZ outer-K byte offset (0 extra HBM, 4x less weight traffic on decode `1<=T<=64`) + fused Mode-0 P2P `hidden_norm` (`0.509 -> 0.304 ms / -40.2%`) |
| `GDN_PYPTO_DSPARK_P2P_MARKOV` | `1` | **v10**: TP-sharded `draft.lm_head` + `markov_w2` + Mode-5 Direct-IPC P2P global argmax merge (0 HCCL, `0.668 -> 0.441 ms / -34.0%`, 100% bit-exact) |
| `GDN_PYPTO_DSPARK_FAST_AM` | `1` | **v10**: O(1) zero-sync `build_draft_attn_metadata` shortcut (`draft_build_am_cpu_ms`: `0.57 -> 0.19 ms`) |
| `GDN_PYPTO_FAST_GREEDY_LOGITS` | `1` | **v10**: TP-sharded pure-BF16 fast greedy target LM head (`T=6/24/48` padded static `NPUGraph`s covering all `1<=T<=48`, single-pass M1 BF16 GEMM + Mode-5 Direct-IPC P2P Argmax, 0 HCCL, 100% bit-exact; auto fallback for non-greedy / active logit processors / logprobs / grammar) |
| `GDN_PYPTO_FAST_GREEDY_M1_GEMM` | `1` | **v10**: Use single-pass `TileM=16/32/48/64` pure-BF16 `run_bf16_matmul_m1` inside `FAST_GREEDY_LM` |
| `GDN_PYPTO_FAST_GREEDY_P2P_ARGMAX` | `1` | **v10**: Use Mode-5 Direct-IPC P2P global argmax merge instead of HCCL AllGather inside `FAST_GREEDY_LM` |
| `GDN_PYPTO_LM_HEAD_NZ` | `1` | **v10**: Lossless in-place FRACTAL_NZ cast for untied target `lm_head.weight` (0 extra HBM) |
| `GDN_PYPTO_DSPARK_MEGA` | `0` | Optional 5-layer DSpark draft megakernel |
| `GDN_PYPTO_OPT_MAMBA_ALIGN_POST` | `1` | Bit-exact CPU upper-bound fast-skip for `mamba_cache_mode="align"` `postprocess_mamba_align_gpu` |
| `GDN_PYPTO_MAMBA_TEMPORAL_TILES` | `1` | Override H100/GB200 `_TEMPORAL_TILES=16` to `1` for 40-AIV Ascend 910B4 |
| `PYPTO_PKG_DIR` (serve script) | — | Prepend patched `pypto 0.3.1` package directory to `PYTHONPATH` |
| `ENABLE_PREFIX_CACHING` (serve script) | `0` | Toggle `--no-enable-prefix-caching` (`0`) vs `--enable-prefix-caching` (`1`, `mamba_cache_mode="align"`) |

## 3. Verified 4× Ascend 910B4 (32GB) Performance (`Qwen3.8-27B-W8A8`, TP=4, DSpark-7, KV=16.40 GiB)

| Scenario | Metric | Official v0.30.0 | PyPTO `v6 2k` | **PyPTO `v7`** | vs Official |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `20k300_c1` | TTFT / TPOT (ms) | 2972.57 / 15.16 | 1811.05 / 10.86 | **1800.77 / 10.80** | **-39.4% / -28.8%** |
| `20k300_c4` | TTFT / TPOT (ms) | 6040.47 / 39.88 | 3686.32 / 28.37 | **3794.01 / 27.60** | **-37.2% / -30.8%** |
| `8k8k_c8` | TTFT / TPOT (ms) | 3364.89 / 11.71 | 1998.35 / 9.80 | **2010.16 / 8.87** | **-40.3% / -24.3%** |
| `8k8k_c8` | Output Throughput | 587.73 tok/s | 635.70 tok/s | **782.64 tok/s** | **+33.2%** |
| `2k2k_c32` | TPOT / Throughput | 22.12 ms / 1240.7 tok/s | 19.62 ms / 1407.0 tok/s | **19.52 ms / 1378.9 tok/s** | **-11.8% / +11.1%** |
| `gsm8k_32` (`C=16`) | Accuracy / Throughput | — | 96.88% / 732.1 tok/s | **96.88% / 783.1 tok/s** | 0 errors / 0 sticky |

## 4. Verified 4× Ascend 910B4 (32GB) Performance (`Qwen3.8-27B-W8A8`, TP=4, DSpark-5, KV=16.40 GiB)

| Scenario | Metric | Official v0.30.0 (`K=5`) | **PyPTO `v7` (`K=5`)** | vs Official |
| :--- | :--- | ---: | ---: | ---: |
| `20k300_c1` | TTFT / TPOT (ms) | 2972.76 / 17.14 | **1799.52 / 10.93** | **-39.5% / -36.2%** |
| `20k300_c1` | Output Throughput | 37.04 tok/s | **59.17 tok/s** | **+59.7%** |
| `20k300_c4` | TTFT / TPOT (ms) | 5321.66 / 44.39 | **3392.99 / 28.94** | **-36.2% / -34.8%** |
| `20k300_c4` | Output Throughput | 63.75 tok/s | **97.24 tok/s** | **+52.5%** |
| `8k8k_c8` | TTFT / TPOT (ms) | 3330.63 / 14.31 | **1966.79 / 11.37** | **-40.9% / -20.5%** |
| `8k8k_c8` | Output Throughput | 510.21 tok/s | **628.74 tok/s** | **+23.2%** |
| `2k2k_c32` | TTFT / TPOT (ms) | 3056.14 / 24.97 | **2070.32 / 20.03** | **-32.3% / -19.8%** |
| `2k2k_c32` | Output Throughput | 1045.09 tok/s | **1400.16 tok/s** | **+34.0%** |
| `gsm8k_32` (`C=16`) | Accuracy / Throughput | 93.75% (30/32) / 608.2 tok/s | **96.88% (31/32) / 700.1 tok/s** | **+3.13pp / +15.1%** |

## 5. PyPTO `v10` Pure-BF16 Zero-Quantization Paired 4×910B4 Benchmark (`DSpark K=5`, Clean Zero-Profiler, Identical `"V8PAIR"` Prompts)

- **Strict Zero Quantization**: ALL DSpark weights (5 layers, `fc`, `_fused_kv_weight`, `draft.lm_head`, `markov_w2`) and target `lm_head` stay **100% native BF16** (lossless in-place FRACTAL_NZ layout only).
- **Single-Pass `TileM=32/48/64` M1 BF16 GEMM + Mode-5 Direct-IPC P2P Argmax**:
  - 5-layer pure-BF16 DSpark body (`T_q=40`): **`1.73 ms`** (`0` P2P errors, `cos=1.000000`).
  - Zero-copy K-sharded `fc` + fused Mode-0 P2P `hidden_norm` (`T=48`): `0.509 -> 0.304 ms` (**-40.2%**, `0` extra HBM).
  - TP-sharded Draft LM + 5× sharded Markov + Mode-5 Direct-IPC P2P Argmax (`B=8, K=5`): `0.668 -> 0.441 ms` (**-34.0%**, `0` HCCL, **100% bit-exact**).
  - Target `FAST_GREEDY_LM` (`T=48`, M1 BF16 GEMM + Mode-5 P2P Argmax): `2.070 -> 0.954 ms` (**-53.9% vs v8**, `0` HCCL, **100% bit-exact**).
  - Online L2 verify: `FAST_GREEDY_LM` (`T=1/8/23`) and `DSPARK_GRAPH` (`B=1/3/8`) both **`mismatches=0`**; `free_hbm = 1.29~1.31 GiB` (zero errors / zero fallbacks).

| Scenario (`DSpark K=5`, `V8PAIR` paired) | Metric | `v7` Clean (`align`) | `v8` (`align`) | **`v10` Pure BF16 (`align`)** | `v10` vs `v8` / `v7` (`align`) | `v8` (`noprefix`) | **`v10` Pure BF16 (`noprefix`)** | `v10` vs `v8` (`noprefix`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `8k2k_c8` (`n=16, c=8`, `8192->2048`) | TPOT mean / p50 (ms) | 21.514 / 20.477 | 16.163 / 15.674 | **13.976 / 14.301** | **-13.5% / -35.0%** | 16.857 / 16.979 | **15.503 / 14.339** | **-8.0% / -15.5%** |
| | TTFT mean / p50 (s) | 2.2363 / 1.0162 | 2.2402 / 1.5044 | **2.0628 / 0.8899** | **-7.9% / -7.8%** | 1.9215 / 1.3257 | **1.7544 / 0.7328** | **-8.7% / -44.7%** |
| | Wall (s) / Throughput | 105.357s / 311.02 tok/s | 88.950s / 368.39 tok/s | **72.303s / 453.20 tok/s** | **+23.0% / +45.7%** | 92.354s / 354.81 tok/s | **77.620s / 422.16 tok/s** | **-16.0% / +19.0%** |
| `8k8k_c8` (`n=8, c=8`, `8192->4096`) | TPOT mean / p50 (ms) | 23.050 / 24.034 | 18.649 / 19.572 | **15.872 / 16.067** | **-14.9% / -31.1%** | 16.274 / 16.139 | **14.291 / 15.257** | **-12.2% / -5.5%** |
| | TTFT mean / p50 (s) | 3.4280 / 3.8507 | 3.3646 / 3.7834 | **3.2441 / 3.6472** | **-3.6% / -5.4%** | 3.0070 / 3.2643 | **2.8059 / 3.0327** | **-6.7% / -7.1%** |
| | Wall (s) / Throughput | 126.508s / 259.02 tok/s | 100.410s / 326.34 tok/s | **87.021s / 376.55 tok/s** | **+15.4% / +45.4%** | 97.520s / 336.01 tok/s | **80.001s / 409.60 tok/s** | **-18.0% / +21.9%** |
| `13.6k->300, C=1` (`n=4, c=1`) | TTFT (s) / TPOT (ms) | 1.3072s / 12.547 ms | 1.2644s / 9.348 ms | **1.1866s / 7.351 ms** | **-6.2% / -21.4%** (vs v7 **-41.4%**) | — | — | — |
| | Wall (s) / Throughput | 20.238s / 59.29 tok/s | 16.239s / 73.90 tok/s | **13.539s / 88.63 tok/s** | **+19.9% / +49.5%** | — | — | — |
| `13.6k->300, C=4` (`n=8, c=4`) | TPOT mean / p50 (ms) | 21.583 / 21.335 ms | 18.608 / 19.470 ms | **15.074 / 14.140 ms** | **-19.0% / -30.2%** | — | — | — |
| | Wall (s) / Throughput | 22.086s / 108.67 tok/s | 17.113s / 140.24 tok/s | **17.812s / 134.74 tok/s** | vs v7 **-19.4% / +24.0%** | — | — | — |
| `gsm8k_32` (`c=8`) | Accuracy / garble / Wall | — | 96.88% (31/32) / 0 / 18.7s | **96.88% (31/32) / 0 / 15.46s** | **-17.3% Wall** | 96.88% / 0 / 18.8s | **96.88% (31/32) / 0 / 15.33s** | **-18.5% Wall** |

## 6. Deployment Startup & Runtime Log Checklist

Confirm these lines appear when deploying v10 (with `ENABLE_PREFIX_CACHING=1` if prefix caching is enabled):

1. `[PyPTO PrefillMega] Bound sharded DSpark SP-fc (cls=AscendReplicatedLinear, num_aux=5, 25600->5120, TP=4)`
2. `[V14 PYPTO_RT] file=.../pypto_pkg/pypto/__init__.py version=0.3.1 tpot_memreuse_patch=True | PYPTO_SHARED_RING_BUFFER=1 ... PYPTO_LAUNCH_EARLY_MODE=1` (no `[V14 PYPTO_RT WARNING]`).
3. `[DSPARK_BF16_NZ] Prepared lossless BF16 FRACTAL_NZ weights (5L=True, ctx_kv=True, fc=True, lm=True, mw2=True, mw2_sharded=True, free_hbm=1.66GiB, 0.01s)`
4. `[DSPARK_GRAPH] Installed Pure-BF16 UpdatableGraph v3 for DSpark 5L+CtxKV+Markov (buckets=(1, 4, 8), K=5, bf16_m1=True, fc_kshard=True, p2p_markov=True, ctx_graph=True, fast_am=True, free_hbm=1.32GiB, 0.26s)`
5. `[FAST_GREEDY_LM] Installed TP-sharded fast greedy LM head (buckets=(6, 24, 48), lm_head_nz=True, m1_gemm=True, p2p_argmax=True, free_hbm=1.29GiB, 0.06s)`
6. `[V14 INSTALLED] ... 'ab_pad32_zerocopy': True, 'dspark_draft_graph_installed': True, 'fast_greedy_lm_installed': True, 'free_hbm_gb': 1.291`.
7. First-hit runtime logs:
   - `[PyPTO PrefillMega] first SP-fc + ShardedL63 hit active (...)`
   - `[FAST_GREEDY_LM] first hit active (T=1, T_cap=6, nz=True, m1_gemm=True, p2p_argmax=True)`
   - `[DSPARK_FAST_AM] first O(1) fast draft_am hit active (...)`
   - `[DSPARK_GRAPH] first Pure-BF16 UpdatableGraph v3 hit active (...)`
   - `[DSPARK_FC_KSHARD] first zero-copy pure-BF16 K-sharded fc + P2P hidden_norm hit active (...)`
   - `[V14 PREP_GRAPH] first 1-replay prep_graph hit active (...)`
   - `[PyPTO MambaAlignPost] first fast-skip hit active (...)` (when prefix caching enabled)
   - `[PyPTO Route4b] first mixed_megagdn_zerocopy hit active (...)`
