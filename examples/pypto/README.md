# PyPTO v7 Full-Model Runtime Integration for vLLM-Ascend v0.30.0

Zero-invasion, opt-in integration of the Ascend 910B PyPTO v7 full-model runtime
(`PyPtoPrefillMegaEngine` + `PyPTO V14-2K SHMEM Decode` + Mechanism 1 Ascend C operators)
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
| `VLLM_ASCEND_ENABLE_PYPTO` | `0` | Opt-in switch selecting `vllm_ascend.pypto.worker.GdnPyPtoWorker` (`pypto_mech1` + V14-2K) |
| `GDN_PYPTO_RUNTIME_DIR` | — | Path to compiled `xllm_ops/gdn_pypto_runtime` containing `_gdn_pypto_ext*.so` & `build/` |
| `GDN_PYPTO_BACKEND` | `pypto_mech1` (when `VLLM_ASCEND_ENABLE_PYPTO=1`) | `official` / `aclnn_megagdn` / `pypto_mech1` |
| `GDN_PYPTO_ENABLE_V14_DECODE` | `1` (when `VLLM_ASCEND_ENABLE_PYPTO=1`) | Enable PyPTO V14 SHMEM Mega-Kernel Decode for `B<=8` |
| `GDN_PYPTO_V14_KERNEL_MODE` | `2k` | V14-2K-Turbo (`2k`: 2 mega-kernels/bucket, `16.40 GiB` KV on 32GB 910B4) |
| `GDN_PYPTO_V14_BUCKETS` | `1,4,8` | Decode buckets (`1,4,8`, `1,4,8,16`, or `auto`) |
| `GDN_PYPTO_V14_USE_MEGA_MTP` | `1` | Fuse 5-op GDN MTP decode into single-kernel `MegaGdnMtpDecode` inside V14-2K |
| `GDN_PYPTO_V14_L63_P2P` | `1` | Replace Layer 63 HCCL with Direct-IPC HCCS P2P inside V14-2K |
| `GDN_PYPTO_PREFILL_AUX_AG_MAX_MIB` | `96` | Streaming Layer 63 `aux_hidden_states` AllGather memory cap (prevents HBM spikes at `T=8192/8448`) |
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

## 5. `--enable-prefix-caching` (`align` Mode), `MambaAlignPost` Fast-Skip & Deployment Verification Checklist

- **Zero-misconfiguration 10 `PYPTO_*` runtime flags**: Both `vllm_ascend/pypto/worker.py` and `vllm_tp4_v14_ext.py` automatically `setdefault(..., "1")` all 10 patched PyPTO runtime optimization env vars (`PYPTO_SHARED_RING_BUFFER`, `PYPTO_TRIM_EMBEDDED_CF_CACHE`, `PYPTO_FREE_ON_DESTROY`, `PYPTO_SHMEM_HOST_ARENA`, `PYPTO_FAST_CTRL_ENTRY`, `PYPTO_EARLY_STOP_BEFORE_RESTORE`, `PYPTO_FAST_SCHE_ALLOC`, `PYPTO_SKIP_RESERVED_CPU_CALL`, `PYPTO_SKIP_RING_EVENTS`, `PYPTO_LAUNCH_EARLY_MODE`) before `import pypto` (preserving any explicit caller override). Pass `PYPTO_PKG_DIR=/path/to/pypto_pkg` to `serve_qwen38_27b_tp4_dspark{5,7}_v7.sh` to prepend the patched `0.3.1` runtime automatically.
- **Full `--enable-prefix-caching` (`mamba_cache_mode="align"`) support**: `V14-2K` supports `mamba_cache_mode="align"` across `_fast_build_attention_metadata`, 1-replay `prep_graph` (`torch.gather` on `mr.seq_lens` + `MambaSpec` via `UniformTypeKVCacheSpecs.first_spec`), and `pypto_v14_forward` (toggle via `ENABLE_PREFIX_CACHING=1` in the serve scripts).
- **Bit-exact `MambaAlignPost` Fast-Skip & 40-AIV `_TEMPORAL_TILES=1`**: Stock vLLM hardcodes `_TEMPORAL_TILES=16` (for H100/GB200) and unconditionally launches `postprocess_mamba_fused_kernel[grid=(num_reqs, 96, 16)]` (up to 49,152 blocks at `C=32` on 40 AIV cores) every decode step. `GdnPyPtoWorker` checks the already-staged CPU numpy upper bound (`((num_computed + num_scheduled) // block_size) * block_size < num_computed + num_scheduled - num_draft`, zero GPU sync, verified 0 violations across 50,000 randomized full-`na` cases) to skip the Triton launch when no request can cross a block boundary (>95.5% skip at `bs=128`, >99% at hybrid `bs=896`), and sets `_TEMPORAL_TILES=1` on boundary-crossing steps (16× smaller grid).
- **Mixed Prefill + Decode `Route 4b` Zero-Copy (`S8/S9`)**: CPU-side contiguous-slice detection in `AscendGDNAttentionMetadataBuilder.build` (zero GPU sync) eliminates `index_select`/`empty_like`/`index_copy_` on contiguous spec/non-spec mixed batches (`-45.07 ms` / `-30.4%` across 48 GDN layers at `T=8234 = 7x6 + 8192`, bit-exact `0.0` diff), paired with `_PREFILL_MEGA_MIXED_MIN_TOKENS=64` and zero-memset `_run_prefill` state scratch.

### Deployment Startup & Runtime Log Checklist

Confirm these lines appear when deploying with `ENABLE_PREFIX_CACHING=1`:

1. `[V14 PYPTO_RT] file=.../pypto_pkg/pypto/__init__.py version=0.3.1 tpot_memreuse_patch=True | PYPTO_SHARED_RING_BUFFER=1 ... PYPTO_LAUNCH_EARLY_MODE=1` (no `[V14 PYPTO_RT WARNING]`).
2. `[V14 INSTALLED] ... 'mamba_cache_mode': 'align', 'align_mode_supported': True, 'align_max_seq_supported': 33152, 'fast_build_am_hooked': True, 'prep_graphs_captured': 8, 'routed_target_aclgraph': True`.
3. First-hit runtime logs:
   - `[V14 PREP_GRAPH] first 1-replay prep_graph hit active (B_act=1, B_cap=1, mamba_cache_mode=align)`
   - `[PyPTO MambaAlignPost] first fast-skip hit active (num_reqs=1, block_size=896, temporal_tiles=1)`
   - `[PyPTO Route4b] first mixed_megagdn_zerocopy hit active (sp_slice=(0, 6), ns_slice=(6, 8070), T_act=8070)`
4. On multi-container 910B4 hosts when using non-zero starting card blocks (e.g., NPUs `4,5,6,7`), launch Docker with `--privileged -e ASCEND_RT_VISIBLE_DEVICES=4,5,6,7` so `triton` `get_arch()` and `torch.npu.device_count()` cleanly see the 4 target devices.

### Live 4×910B4 `--enable-prefix-caching` (`align`, DSpark `K=5`, 0 manual `PYPTO_*` env vars)

| Scenario | Metric | Run #1 (pre-`first_spec` & pre-`MambaAlignPost`) | **Run #2 (full `align` + `prep_graph` + `MambaAlignPost`)** | Run #2 vs Run #1 |
| :--- | :--- | ---: | ---: | ---: |
| `hit_2k` (84.82% hit) | Warm TTFT / TPOT | 0.1744s / 13.031 ms | **0.1631s / 11.079 ms** | **-6.5% / -15.0%** (`exact_200=True`) |
| `hit_8k` (97.73% hit) | Warm TTFT / TPOT | 0.1969s / 17.358 ms | **0.1785s / 14.518 ms** | **-9.3% / -16.4%** (**`exact_full=True`**) |
| `20k300_c1` (0% hit) | TTFT / TPOT mean (p50) | 1.7818s / 14.115 ms | **1.8101s / 13.503 ms (12.637 ms)** | TPOT **-4.3%** (51.30 tok/s) |
| `20k300_c4` (0% hit) | TTFT / TPOT mean (p50) | 8.3415s / 24.387 ms | **8.4038s / 22.767 ms (21.731 ms)** | TPOT **-6.6%** (77.26 tok/s) |
| `8k_c8_cold_mixed` (0% hit, 8192/1024) | TTFT / TPOT mean (p50) | — | **2.2052s (p50 0.9195s) / 16.732 ms (15.120 ms)** | **404.86 tok/s**, `accept_len=4.297` |
| `8k_c8_hit_mixed` (57.42% hit) | TTFT / TPOT mean (p50) | 1.4091s / 19.056 ms | **1.4186s / 17.761 ms (16.698 ms)** | TPOT **-6.8%** (358.05 tok/s) |
| `gsm8k_32` (Run #1) | Accuracy / Throughput | **96.88% (31/32)** / 400.04 tok/s | — | `draft_accept_len=4.6125` (0 errors) |

