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

### Auto-Defaulted PyPTO Runtime Flags, `--enable-prefix-caching` (`align` mode) & `Route 4b` Zero-Copy

- **Zero-misconfiguration 10 `PYPTO_*` runtime flags**: Both `vllm_ascend/pypto/worker.py` and `vllm_tp4_v14_ext.py` automatically `setdefault(..., "1")` all 10 patched PyPTO runtime optimization env vars (`PYPTO_SHARED_RING_BUFFER`, `PYPTO_TRIM_EMBEDDED_CF_CACHE`, `PYPTO_FREE_ON_DESTROY`, `PYPTO_SHMEM_HOST_ARENA`, `PYPTO_FAST_CTRL_ENTRY`, `PYPTO_EARLY_STOP_BEFORE_RESTORE`, `PYPTO_FAST_SCHE_ALLOC`, `PYPTO_SKIP_RESERVED_CPU_CALL`, `PYPTO_SKIP_RING_EVENTS`, `PYPTO_LAUNCH_EARLY_MODE`) before `import pypto` (preserving any explicit caller override). Startup prints `[V14 PYPTO_RT]` with `pypto.__file__`, version, and `tpot_memreuse_patch=True|False` (emitting a warning if stock unpatched `pypto 0.3.0` is loaded). Pass `PYPTO_PKG_DIR=/path/to/pypto_pkg` to `serve_qwen38_27b_tp4_dspark{5,7}_v7.sh` to prepend the patched `0.3.1` runtime automatically.
- **Full `--enable-prefix-caching` (`mamba_cache_mode="align"`) support**: `V14-2K` supports `mamba_cache_mode="align"` across `_fast_build_attention_metadata`, 1-replay `prep_graph` (`torch.gather` on `mr.seq_lens` + `MambaSpec` via `UniformTypeKVCacheSpecs.first_spec`), and `pypto_v14_forward` (toggle via `ENABLE_PREFIX_CACHING=1` in the serve scripts). Verified on Ascend 910B4: 9/9 block-boundary `NPUGraph` cases 100% bit-exact vs `mamba_get_block_table_tensor` (`B=8` replay `302.2 us`), real 2K/8K prefix-cache hits (`84.8%` / `97.7%`, `prefix_200_exact=True`), and `GSM8K-32 = 31/32 (96.88%)`.
- **Mixed Prefill + Decode `Route 4b` Zero-Copy (`S8/S9`)**: CPU-side contiguous-slice detection in `AscendGDNAttentionMetadataBuilder.build` (zero GPU sync) eliminates `index_select`/`empty_like`/`index_copy_` on contiguous spec/non-spec mixed batches (`-45.07 ms` / `-30.4%` across 48 GDN layers at `T=8234 = 7x6 + 8192`, bit-exact `0.0` diff), paired with `_PREFILL_MEGA_MIXED_MIN_TOKENS=64` and zero-memset `_run_prefill` state scratch.
