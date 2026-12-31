# PyPTO v8 Full-Model Runtime Integration for vLLM-Ascend v0.30.0

Zero-invasion, opt-in integration of the Ascend 910B PyPTO v8 full-model runtime
(`PyPtoPrefillMegaEngine` with SP Padding + Sharded L63/SP-fc + `PyPTO V14-2K SHMEM Decode` with `m_t=48` / `ab_pad32` zero-copy + `DSpark 5L+Markov UpdatableGraph` + Mechanism 1 Ascend C operators)
for `Qwen3.8-27B-W8A8` (`TP=4`, `DSpark K=7` and `DSpark K=5`) and `Qwen3.5` hybrid GDN/Full-Attention models.

## 1. Build Companion Operator Runtime (`sinle4cat/xllm_ops` `pypto` branch)

```bash
git clone -b pypto https://gitcode.com/sinle4cat/xllm_ops.git
cd xllm_ops/xllm_ops/gdn_pypto_runtime
bash build_gdn_pypto_runtime.sh
```

This builds all Mechanism 1 device fatbins (`build/*.o`) and the PyTorch C++ extension
`_gdn_pypto_ext*.so` in `xllm_ops/xllm_ops/gdn_pypto_runtime/`.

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
| `VLLM_ASCEND_ENABLE_PYPTO` | `0` | Opt-in switch selecting `vllm_ascend.pypto.worker.GdnPyPtoWorker` (`pypto_mech1` + V14-2K + v8 dual-line opts) |
| `GDN_PYPTO_RUNTIME_DIR` | — | Path to compiled `xllm_ops/gdn_pypto_runtime` containing `_gdn_pypto_ext*.so` & `build/` |
| `GDN_PYPTO_BACKEND` | `pypto_mech1` (when `VLLM_ASCEND_ENABLE_PYPTO=1`) | `official` / `aclnn_megagdn` / `pypto_mech1` |
| `GDN_PYPTO_ENABLE_V14_DECODE` | `1` (when `VLLM_ASCEND_ENABLE_PYPTO=1`) | Enable PyPTO V14 SHMEM Mega-Kernel Decode for `B<=8` |
| `GDN_PYPTO_V14_KERNEL_MODE` | `2k` | V14-2K-Turbo (`2k`: 2 mega-kernels/bucket, `16.40 GiB` KV on 32GB 910B4) |
| `GDN_PYPTO_V14_BUCKETS` | `1,4,8` | Decode buckets (`1,4,8`, `1,4,8,16`, or `auto`) |
| `GDN_PYPTO_V14_USE_MEGA_MTP` | `1` | Fuse 5-op GDN MTP decode into single-kernel `MegaGdnMtpDecode` inside V14-2K |
| `GDN_PYPTO_V14_T48_MT` | `48` | **v8**: Tile `m_t=48` for `T=48` (`B=8, K=5`) inside V14-2K (was `32` in v7) |
| `GDN_PYPTO_V14_AB_PAD32_ZEROCOPY` | `1` | **v8**: Single-MTE2 strided `ab_pad32` zero-copy read in `MegaGdnMtpDecode` (eliminates 47 `unpack_ab_pad32_triton` launches/step, bit-exact `0.0`) |
| `GDN_PYPTO_V14_L63_P2P` | `1` | Replace Layer 63 HCCL with Direct-IPC HCCS P2P inside V14-2K |
| `GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB` | `96` | Streaming Layer 63 `aux_hidden_states` AllGather memory cap (prevents HBM spikes at `T=8192/8448`) |
| `GDN_PYPTO_PREFILL_PAD_SP` | `1` | **v8**: Virtually pad unaligned `T>=256` mixed prefills to `8*TP`, eliminating 127 Mode-3 tail kernels and unlocking Sharded L63 + SP-fc |
| `GDN_PYPTO_PREFILL_SHARDED_L63` | `1` | **v8**: Sharded Layer-63 RS+RMSNorm on SP partitions |
| `GDN_PYPTO_PREFILL_SP_FC` | `1` | **v8**: 4-way SP-sharded DSpark `combine_hidden_states` `fc` + single reused AG buffer (`draft_fc_gpu_ms 24~26.6 ms -> 0 ms`) |
| `GDN_PYPTO_DSPARK_DRAFT_GRAPH` | `1` | **v8**: Capture full DSpark 5-layer + non-causal FIA + `compute_draft_logits` + contiguous Markov `UpdatableGraph` for `B=1,4,8` (`0.18s` capture, cuts `B=8` `samp_gpu_ms` from ~20 ms to ~10 ms) |
| `GDN_PYPTO_DSPARK_MEGA` | `0` | Optional 5-layer DSpark draft megakernel |
| `GDN_PYPTO_OPT_MAMBA_ALIGN_POST` | `1` | Bit-exact CPU upper-bound fast-skip for `mamba_cache_mode="align"` `postprocess_mamba_align_gpu` (skips Triton launch when no request can cross a Mamba block boundary) |
| `GDN_PYPTO_MAMBA_TEMPORAL_TILES` | `1` | Override H100/GB200 `_TEMPORAL_TILES=16` to `1` for 40-AIV Ascend 910B4 (16x smaller Triton launch grid on boundary-crossing steps) |
| `PYPTO_PKG_DIR` (serve script) | — | Prepend patched `pypto 0.3.1` package directory to `PYTHONPATH` (required to avoid `+16~26 ms/step` TPOT regression on stock `pypto 0.3.0`) |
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

## 5. PyPTO `v8` Dual-Line Optimization Paired 4×910B4 Benchmark (`DSpark K=5`, Clean Zero-Profiler, Identical `"V8PAIR"` Prompts)

- **Prefill/Mixed Line**: `GDN_PYPTO_PREFILL_PAD_SP=1` + `GDN_PYPTO_PREFILL_SHARDED_L63=1` + `GDN_PYPTO_PREFILL_SP_FC=1` eliminates 127 Mode-3 tail kernels on unaligned mixed prefills and computes DSpark `combine_hidden_states` `fc` sharded across 4 SP ranks (`draft_fc_gpu_ms`: `24.0~26.6 ms -> 0.00 ms`; 8K mixed `samp_gpu_ms`: `49.0 -> 12.5 ms`).
- **Decode Line**: V14-2K `m_t=48` (`T=48`) + `MegaGdnMtpDecode` single-MTE2 `ab_pad32` zero-copy read (`0.0` bit-exact across `T=6/24/48/64`, eliminating 47 `unpack_ab_pad32_triton` launches/step) + `DsparkDraftUpdatableGraph` (`buckets=(1,4,8)`, `0.18s` capture, cutting `B=8` `samp_gpu_ms` from `~20 ms` to `~10 ms`; `free_hbm=1.39~1.41 GiB`).

| Scenario (`DSpark K=5`, `V8PAIR` paired) | Metric | `v7` Clean (`align`) | **`v8` (`align`)** | `v8` vs `v7` (`align`) | **`v8` (`noprefix`)** | `v8 noprefix` vs `v7 align` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `8k2k_c8` (`n=16, c=8`, `8192->2048`) | TPOT mean / p50 (ms) | 21.514 / 20.477 | **16.163 / 15.674** | **-24.9% / -23.5%** | 16.857 / 16.979 | **-21.6%** |
| | TTFT mean / p90 (s) | 2.2363 / 5.1774 | **2.2402 / 5.0618** | +0.2% / **-2.2%** | **1.9215 / 4.5988** | **-14.1% / -11.2%** |
| | Wall (s) / Throughput | 105.357s / 311.02 tok/s | **88.950s / 368.39 tok/s** | **-15.6% / +18.4%** | 92.354s / 354.81 tok/s | **-12.3% / +14.1%** |
| `8k8k_c8` (`n=8, c=8`, `8192->4096`) | TPOT mean / p50 (ms) | 23.050 / 24.034 | **18.649 / 19.572** | **-19.1% / -18.6%** | **16.274 / 16.139** | **-29.4% / -32.9%** |
| | TTFT mean / p50 (s) | 3.4280 / 3.8507 | **3.3646 / 3.7834** | **-1.8% / -1.7%** | **3.0070 / 3.2643** | **-12.3% / -15.2%** |
| | Wall (s) / Throughput | 126.508s / 259.02 tok/s | **100.410s / 326.34 tok/s** | **-20.6% / +26.0%** | **97.520s / 336.01 tok/s** | **-22.9% / +29.7%** |
| `13.6k->300, C=1` (`n=4, c=1`) | TTFT (s) / TPOT (ms) | 1.3072s / 12.547 ms | **1.2644s / 9.348 ms** | **-3.3% / -25.5%** | — | — |
| | Wall (s) / Throughput | 20.238s / 59.29 tok/s | **16.239s / 73.90 tok/s** | **-19.8% / +24.6%** | — | — |
| `13.6k->300, C=4` (`n=8, c=4`) | TTFT mean / p50 (s) | 4.4325s / 5.0809s | **2.7004s / 2.3921s** | **-39.1% / -52.9%** | — | — |
| | TPOT (ms) / Throughput | 21.583 ms / 108.67 tok/s | **18.608 ms / 140.24 tok/s** | **-13.8% / +29.1%** | — | — |
| `gsm8k_32` (`c=8`) | Accuracy / garble / Wall | — | **96.88% (31/32) / 0 / 18.7s** | 0 errors / 0 sticky | **96.88% (31/32) / 0 / 18.8s** | 0 errors / 0 sticky |

## 6. `--enable-prefix-caching` (`align` Mode), `MambaAlignPost` Fast-Skip & Deployment Verification Checklist

- **Zero-misconfiguration 10 `PYPTO_*` runtime flags**: Both `vllm_ascend/pypto/worker.py` and `vllm_tp4_v14_ext.py` automatically `setdefault(..., "1")` all 10 patched PyPTO runtime optimization env vars (`PYPTO_SHARED_RING_BUFFER`, `PYPTO_TRIM_EMBEDDED_CF_CACHE`, `PYPTO_FREE_ON_DESTROY`, `PYPTO_SHMEM_HOST_ARENA`, `PYPTO_FAST_CTRL_ENTRY`, `PYPTO_EARLY_STOP_BEFORE_RESTORE`, `PYPTO_FAST_SCHE_ALLOC`, `PYPTO_SKIP_RESERVED_CPU_CALL`, `PYPTO_SKIP_RING_EVENTS`, `PYPTO_LAUNCH_EARLY_MODE`) before `import pypto` (preserving any explicit caller override). Pass `PYPTO_PKG_DIR=/path/to/pypto_pkg` to `serve_qwen38_27b_tp4_dspark{5,7}_v7.sh` to prepend the patched `0.3.1` runtime automatically.
- **Full `--enable-prefix-caching` (`mamba_cache_mode="align"`) support**: `V14-2K` supports `mamba_cache_mode="align"` across `_fast_build_attention_metadata`, 1-replay `prep_graph` (`torch.gather` on `mr.seq_lens` + `MambaSpec` via `UniformTypeKVCacheSpecs.first_spec`), and `pypto_v14_forward` (toggle via `ENABLE_PREFIX_CACHING=1` in the serve scripts).
- **Bit-exact `MambaAlignPost` Fast-Skip & 40-AIV `_TEMPORAL_TILES=1`**: Checks the already-staged CPU numpy upper bound (zero GPU sync, verified 0 violations across 50,000 randomized full-`na` cases) to skip the Triton launch when no request can cross a block boundary (>95.5% skip at `bs=128`, >99% at hybrid `bs=896`), and sets `_TEMPORAL_TILES=1` on boundary-crossing steps (16× smaller grid).
- **Mixed Prefill + Decode `Route 4b` Zero-Copy**: CPU-side contiguous-slice detection in `AscendGDNAttentionMetadataBuilder.build` eliminates `index_select`/`empty_like`/`index_copy_` on contiguous spec/non-spec mixed batches (`-45.07 ms` / `-30.4%` across 48 GDN layers at `T=8234 = 7x6 + 8192`, bit-exact `0.0` diff).

### Deployment Startup & Runtime Log Checklist

Confirm these lines appear when deploying v8 (with `ENABLE_PREFIX_CACHING=1` if prefix caching is enabled):

1. `[PyPTO PrefillMega] Bound sharded DSpark SP-fc (cls=AscendReplicatedLinear, num_aux=5, 25600->5120, TP=4)`
2. `[V14 PYPTO_RT] file=.../pypto_pkg/pypto/__init__.py version=0.3.1 tpot_memreuse_patch=True | PYPTO_SHARED_RING_BUFFER=1 ... PYPTO_LAUNCH_EARLY_MODE=1` (no `[V14 PYPTO_RT WARNING]`).
3. `[DSPARK_GRAPH] Installed UpdatableGraph for DSpark 5L+Markov (buckets=(1, 4, 8), K=5, Q_d=5, bnsd=False, free_hbm=1.39GiB, 0.18s)`
4. `[V14 INSTALLED] ... 'ab_pad32_zerocopy': True, 'dspark_draft_graph_installed': True, 'mamba_cache_mode': 'align', 'align_mode_supported': True, 'fast_build_am_hooked': True, 'prep_graphs_captured': 8, 'routed_target_aclgraph': True`.
5. First-hit runtime logs:
   - `[PyPTO PrefillMega] first SP-fc + ShardedL63 hit active (...)`
   - `[DSPARK_GRAPH] first UpdatableGraph hit active (...)`
   - `[V14 PREP_GRAPH] first 1-replay prep_graph hit active (...)`
   - `[PyPTO MambaAlignPost] first fast-skip hit active (...)` (when prefix caching enabled)
   - `[PyPTO Route4b] first mixed_megagdn_zerocopy hit active (...)`
6. On multi-container 910B4 hosts when using non-zero starting card blocks (e.g., NPUs `4,5,6,7`), launch Docker with `--privileged -e ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` so `triton` `get_arch()` and `torch.npu.device_count()` cleanly see the 4 target devices.
