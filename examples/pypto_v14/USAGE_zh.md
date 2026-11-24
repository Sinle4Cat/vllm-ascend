# PyPTO V14 SHMEM Mega-Kernel 使用指南

本指南说明如何在 Ascend 910B4 × 4 环境下部署、启动、调优与验证 `vllm_ascend.pypto`（PyPTO V14 SHMEM Mega-Kernel 目标模型校验加速方案）。

- **代码仓库**：https://github.com/Sinle4Cat/vllm-ascend
- **特性分支**：[`feat/pypto-v14-qwen3-next-dspark`](https://github.com/Sinle4Cat/vllm-ascend/tree/feat/pypto-v14-qwen3-next-dspark)（基于官方 `vllm-ascend v0.30.0` / `c09d3e20b`）
- **核心功能提交**：[`4162bfecf`](https://github.com/Sinle4Cat/vllm-ascend/commit/4162bfecf5323ced376e73c8b316bb4bb88b5c2e)

---

## 1. 方案简介与设计边界

`vllm_ascend.pypto` 是纯用户态的 `vllm-ascend` 扩展子包，基于原生 `pypto 0.3.0`、CANN `9.2.1` 和 `vLLM-Ascend v0.30.0` 实现，**无需修改任何 PyPTO / CANN / vLLM 底层源码，也无需额外编译 C++ 算子**。

核心特性：
1. **默认关闭、零侵入**：通过 `VLLM_ASCEND_ENABLE_PYPTO_V14` 控制（默认 `0`）。不开启时完全走原生 `NPUWorker`，对现有服务零影响。
2. **仅优化 Target Verify 路径**：投机解码中的 DSpark 5 层 Draft 模型、以及所有 Prefill / Mixed 路径均 100% 保持原生 `vLLM-Ascend` 执行。
3. **零拷贝 `FRACTAL_NZ` 权重 + 零拷贝 `LBNHC` KV Cache**：不修改模型原始 `FRACTAL_NZ` 权重格式，避免 Prefill TTFT 回退；FA 边界 Ascend Triton 算子直接将 K/V 写入分页 KV Cache，省去 16 次 `reshape_and_cache` 调用。
4. **核内直连 HCCS SHMEM AllReduce**：采用确定性乒乓 Butterfly / Dual-Path Butterfly SHMEM AllReduce，每步校验省去 126 次 `HCCL_strict` 通信调用、111 次算子下发和 252 次 GM 往返。
5. **默认档位 `V14-2K-Turbo`（`kernel_mode=2k`, `batch_sizes=8`, `enable_mixed=0`）**：全桶仅编译 2 个 Mega-Kernel（约 87–92s），覆盖 `B=1..8` 全部并发且 100% 命中 `prep_graph`，单卡稳态空闲显存高达 **6.2–6.8 GiB**（较 9 核 3K 节省约 3.9 GiB/卡）。

---

## 2. 环境要求与模型支持矩阵

### 2.1 已验证软硬件环境

| 组件 | 已验证版本 / 规格 |
| :--- | :--- |
| 硬件平台 | Ascend 910B4 × 4（32 GiB HBM/卡，HCCS 互联） |
| 驱动 / 固件 | `npu-smi 26.1.1` |
| CANN / ATB | CANN `9.2.1` + NNAL ATB |
| PyPTO & Triton | 原生 `pypto 0.3.0` + Ascend Triton（随 CANN/torch_npu 环境提供） |
| 算子依赖 | `fla_npu.ops.ascendc`（`causal_conv1d_fn`、`causal_conv1d_update`、`recurrent_gated_delta_rule`） |
| Python / 框架 | Python `3.12.16`、`vllm-ascend v0.30.0`（`c09d3e20b`） |

### 2.2 模型支持范围（重要）

| 模型 / 配置 | `VLLM_ASCEND_ENABLE_PYPTO_V14=0`（原生） | `VLLM_ASCEND_ENABLE_PYPTO_V14=1`（PyPTO V14） | 说明 |
| :--- | :---: | :---: | :--- |
| **Qwen3.8-27B-W8A8 + DSpark K=7 (TP=4)** | 支持 | **已完整验证支持** | 64 层（16 × `[3×GDN + 1×FA]`）、Dense MLP、全层 W8A8 INT8 |
| **Qwen3.8-27B-W8A8 + MTP (TP=4)** | 支持 | 支持（自动识别 `q_len` 与 `aux_hidden_state_layers`） | 目标校验路径通用 |
| **Qwen3.5-35B-A3B (MoE)** | 走原生 `vllm-ascend` | **暂不支持** | 见下方限制说明 |
| 非 `TP=4`（如 TP=1/2/8）或 BF16 非量化权重 | 走原生 `vllm-ascend` | **暂不支持** | 当前硬断言 `TP=4` 与 `INT8` 权重 |

> **为什么当前 PyPTO V14 暂不支持 `35B-A3B`？**
> 当前 `vllm_ascend/pypto/v14_extension.py` 与 `mega_kernels.py` 针对 27B Dense 架构做了静态融合与形状绑定：
> 1. **Dense MLP vs MoE**：Mega-Kernel 内联的是稠密 SwiGLU（`layer.mlp.gate_up_proj` `[5120, 8704]` + `down_proj` `[4352, 5120]`），而 `35B-A3B` 是 Sparse MoE（Router Top-K + 多专家 GroupedMatmul + Shared Expert）。
> 2. **层数与维度**：硬编码 64 层、`hidden_size=5120`、GDN TP4 分片（`n_k=4, n_v=12, d=128`）、FA TP4 分片（`n_q=6, n_kv=1, d=256`）。
> 3. **并行与量化**：硬断言 `TP=4`（4 卡 SHMEM Butterfly）及全层 `W8A8 INT8`。

---

## 3. 获取代码与安装

下面提供三种接入方式，按你的容器环境任选其一即可。

### 方式 A：在已有 `vllm-ascend v0.30.0` 容器中免编译挂载（推荐，5 秒生效）

如果容器内 `/vllm-workspace/vllm-ascend` 已经编译好了二进制扩展（`vllm_ascend_C.*.so`、`libvllm_ascend_kernels.so`、`_cann_ops_custom/vendors`），可直接克隆本分支并软链已编译产物，**不污染原容器仓库、无需重新编译 C++**：

```bash
export WORK_DIR=/data/vllm-ascend-pypto-v14
git clone -b feat/pypto-v14-qwen3-next-dspark \
  https://github.com/Sinle4Cat/vllm-ascend.git "$WORK_DIR"

# 软链容器内已编译好的 v0.30.0 原生二进制产物（均已被 .gitignore 忽略）
BASE_PKG=/vllm-workspace/vllm-ascend/vllm_ascend
for f in libvllm_ascend_kernels.so vllm_ascend_C.*.so _version.py _build_info.py; do
  for src in "$BASE_PKG"/$f; do
    [[ -e "$src" ]] && ln -sfn "$src" "$WORK_DIR/vllm_ascend/$(basename "$src")"
  done
done
mkdir -p "$WORK_DIR/vllm_ascend/_cann_ops_custom"
ln -sfn "$BASE_PKG/_cann_ops_custom/vendors" \
  "$WORK_DIR/vllm_ascend/_cann_ops_custom/vendors"

# 启动时将 $WORK_DIR 放在 PYTHONPATH 最前面即可覆盖系统包
export PYTHONPATH="$WORK_DIR:${PYTHONPATH:-}"
```

验证 Python 已加载到本分支代码：

```bash
python3 -c "import vllm_ascend, vllm_ascend.pypto; print(vllm_ascend.__file__)"
# 预期输出：$WORK_DIR/vllm_ascend/__init__.py
```

### 方式 B：源码可编辑安装（新环境或完整编译）

```bash
git clone -b feat/pypto-v14-qwen3-next-dspark --recurse-submodules \
  https://github.com/Sinle4Cat/vllm-ascend.git vllm-ascend-pypto-v14
cd vllm-ascend-pypto-v14

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
pip install --no-build-isolation --no-deps -e .
```

### 方式 C：通过 Patch 合入已有干净的 `v0.30.0` 仓库

```bash
cd /path/to/your/vllm-ascend   # 基线为 v0.30.0 (c09d3e20b)
git am 0001-Feature-PyPTO-Integrate-V14-SHMEM-Mega-Kernel-target.patch
```

---

## 4. 启动服务

### 4.1 方式一：使用内置启动脚本（最简，推荐）

脚本 [`examples/pypto_v14/serve_qwen3_next_dspark_k7.sh`](serve_qwen3_next_dspark_k7.sh) 已自动配置好 CANN/ATB 环境变量、自定义 OPP 路径、`PYTHONPATH` 与默认 `V14-2K-Turbo` 参数，**无需手动传 `--worker-cls`**：

```bash
# 基本用法：
# bash examples/pypto_v14/serve_qwen3_next_dspark_k7.sh [运行日志/缓存目录] [端口] [MAX_NUM_BATCHED_TOKENS]

MODEL_PATH=/home/models/Qwen3.8-27B-W8A8 \
DRAFT_MODEL_PATH=/home/models/Qwen3.8-27B-DSpark \
ASCEND_VISIBLE_DEVICES=0,1,4,5 \
  bash examples/pypto_v14/serve_qwen3_next_dspark_k7.sh /tmp/run-v14-2k 49518 16384
```

脚本支持通过环境变量覆盖的关键路径与参数：
- `MODEL_PATH`：主模型权重路径（默认 `/home/models/Qwen3.8-27B-W8A8`）
- `DRAFT_MODEL_PATH`：DSpark 草稿模型权重路径（默认 `/home/models/Qwen3.8-27B-DSpark`）
- `SERVED_MODEL_NAME`：对外暴露的模型名（默认 `qwen3.8-27b`）
- `ASCEND_VISIBLE_DEVICES`：使用的 4 张物理卡号（默认 `0,1,4,5`）
- `KV_CACHE_BYTES`：显式指定 KV Cache 字节数（默认 `11811160064`，即 11.0 GiB）

### 4.2 方式二：原生 `vllm serve` + 环境变量开关（推荐集成到现有平台）

只需在标准 `vllm serve` 命令前设置 `VLLM_ASCEND_ENABLE_PYPTO_V14=1`，`vllm_ascend/platform.py` 会自动选择 `vllm_ascend.pypto.worker.PyptoV14Worker`：

```bash
# 1. 加载昇腾环境（注意：PYTHONPATH 务必保留原有 :${PYTHONPATH:-}，否则会缺少 acl 模块）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="/path/to/vllm-ascend-pypto-v14:${PYTHONPATH:-}"

# 2. 必需的运行时环境
export ASCEND_VISIBLE_DEVICES=0,1,4,5
export ASCEND_RT_VISIBLE_DEVICES=0,1,4,5
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_DETERMINISTIC=strict
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# 3. 开启 PyPTO V14（默认即 V14-2K-Turbo: kernel_mode=2k, batch_sizes=8, enable_mixed=0）
export VLLM_ASCEND_ENABLE_PYPTO_V14=1
export PYPTO_V14_STAT_DIR=/tmp/run-v14/pypto-stats   # 可选：落盘安装与运行统计 JSON

# 4. 启动原生 vllm serve（无需 --worker-cls）
vllm serve /home/models/Qwen3.8-27B-W8A8 \
  --served-model-name qwen3.8-27b \
  --host 127.0.0.1 \
  --port 49518 \
  --tensor-parallel-size 4 \
  --data-parallel-size 1 \
  --dtype bfloat16 \
  --quantization ascend \
  --mamba-ssm-cache-dtype float32 \
  --seed 1024 \
  --language-model-only \
  --trust-remote-code \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 16384 \
  --kv-cache-memory-bytes 11811160064 \
  --block-size 128 \
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --async-scheduling \
  --reasoning-parser qwen3 \
  --additional-config '{"ascend_compilation_config":{"fuse_norm_quant":false}}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"model":"/home/models/Qwen3.8-27B-DSpark"}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[64],"pass_config":{"fuse_norm_quant":false,"fuse_act_quant":true}}'
```

> **关键参数说明**：
> - `VLLM_USE_V2_MODEL_RUNNER=0`：V14 当前对接 V1 `NPUModelRunner`（含 `prep_graph` 与快速 GDN/Spec 元数据旁路）。
> - `HCCL_DETERMINISTIC=strict`：保证 4 卡确定性规约与数值一致。
> - `cudagraph_mode="FULL_DECODE_ONLY"` + `cudagraph_capture_sizes=[64]`：目标模型会在 V14 安装阶段解绑 ACLGraph 并由 V14 自建 `UpdatableGraph` + `prep_graph`，同时保留 DSpark 5 层 Draft 模型的原生图捕获。
> - `--mamba-ssm-cache-dtype float32`：保障 GDN 长序列数值精度。

### 4.3 方式三：显式指定 `--worker-cls`

若部署系统偏好显式声明 Worker 类（或不希望使用环境变量切换），可直接传参：

```bash
vllm serve /home/models/Qwen3.8-27B-W8A8 \
  --worker-cls vllm_ascend.pypto.worker.PyptoV14Worker \
  ...
```

> 同时保留向后兼容别名 `vllm_ascend.pypto.worker.PyptoK7Worker`（与 `PyptoV14Worker` 完全等价）。注意：如果同时传了自定义 `--worker-cls` 与 `VLLM_ASCEND_ENABLE_PYPTO_V14=1`，`platform.py` 会尊重显式 `--worker-cls` 而不会覆盖。

---

## 5. 三种核预设档位与切换

| 档位 | 配置组合 | 编译核数 / 耗时 | 稳态空闲显存 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **V14-2K-Turbo（默认推荐）** | `PYPTO_V14_KERNEL_MODE=2k`<br>`PYPTO_V14_BATCH_SIZES=8`<br>`PYPTO_V14_MIXED=0` | 2 核 / ~87–92 s | **6.24–6.80 GiB** | **高并发 C4–C8 综合最优**：GSM8K 最高精度（96.74%）、最短端到端耗时、显存最充裕 |
| **V14-1K-Turbo（低并发/极速编译）** | `PYPTO_V14_KERNEL_MODE=1k`<br>`PYPTO_V14_BATCH_SIZES=1,8`<br>`PYPTO_V14_MIXED=0` | 2 核 / ~57 s | **6.08–6.14 GiB** | 增加独立 `B=1` 桶，适合 **C1 单路极低时延** 或需要更快冷启动编译的场景 |
| **V14-3K（历史全核对照）** | `PYPTO_V14_KERNEL_MODE=3k`<br>`PYPTO_V14_BATCH_SIZES=1,4,8`<br>`PYPTO_V14_MIXED=0` | 9 核 / ~271 s | 2.34 GiB | 仅用于回溯对比实验；日常不推荐（显存与编译开销显著大于 2K/1K） |

切换示例（切换到 `1K-Turbo B=1,8`）：

```bash
PYPTO_V14_KERNEL_MODE=1k \
PYPTO_V14_BATCH_SIZES=1,8 \
  bash examples/pypto_v14/serve_qwen3_next_dspark_k7.sh /tmp/run-v14-1k 49518 8192
```

---

## 6. 环境变量完整参考

| 环境变量 | 默认值 | 可选值 | 说明 |
| :--- | :---: | :---: | :--- |
| `VLLM_ASCEND_ENABLE_PYPTO_V14` | `0` | `0`, `1` | 总开关。`1` 时 `platform.py` 自动启用 `PyptoV14Worker`；非法值将直接报错拒绝启动 |
| `PYPTO_V14_KERNEL_MODE` | `2k` | `2k`, `1k`, `3k` | Mega-Kernel 融合模式：`2k`（默认）、`1k`（单通用核心 + 原生 NZ 投影）、`3k`（传统 3 核） |
| `PYPTO_V14_BATCH_SIZES` | `8` | 逗号分隔正整数 | 静态校验桶集合（如 `8`、`1,8`、`1,4,8`），每个桶自动覆盖向下所有 `B_act` |
| `PYPTO_V14_MIXED` | `0` | `0`, `1` | 是否让混合批次走 PyPTO 微切分路径。**强烈建议保持 `0`**（原生编译 prefill/mixed 精度最高且零退化） |
| `PYPTO_V14_MIXED_MAX_T` | `128` | 正整数 | 仅在 `PYPTO_V14_MIXED=1` 时生效，混合批次触发阈值 |
| `PYPTO_V14_MAX_SEQ` | `33792` | 正整数 | RoPE 预计算表与 FIA block table 最大长度上限 |
| `PYPTO_V14_SCHED_MODE` | `1` | `0`, `1` | PyPTO `device_sched_mode`（`1` 为设备侧调度，显著降低核内调度开销） |
| `PYPTO_V14_STITCH_MAX` | `6` | 正整数 | PyPTO `stitch_function_max_num` 融合深度 |
| `PYPTO_V14_FAST_GDN` | `1` | `0`, `1` | 启用纯投机校验步的静态 GDN / SpecDecode 元数据快速构造旁路 |
| `PYPTO_V14_PREP_GRAPH` | `1` | `0`, `1` | 为 `B_act = 1..max_B` 捕获独立 `NPUGraph` 输入准备图，实现 100% 图化准备 |
| `PYPTO_V14_WS_MIN_MB` | `0` | 非负整数 | 共享 workspace 下限（MiB）。`0` 表示按需精确分配（约 81–85 MiB，不浪费显存） |
| `PYPTO_V14_RECORD_EVENTS` | `0` | `0`, `1` | 是否记录逐 step NPU Event 耗时（性能剖析时开启，压测/生产保持 `0`） |
| `PYPTO_V14_VERIFY_STEPS` | `0` | 非负整数 | 启动后前 N 个校验步与原生 `orig_fwd` 逐层比对余弦相似度（上线抽检可用 `3`） |
| `PYPTO_V14_STAT_DIR` | 未设置 | 目录路径 | 设置后自动输出 `install-rank*.json` 和 `stats-<tag>-rank*.json` |

---

## 7. 验证与健康检查

### 7.1 CPU 单元测试（无需占用 NPU，约 1 秒）

```bash
export PYTHONPATH="/path/to/vllm-ascend-pypto-v14:${PYTHONPATH:-}"
python3 -m pytest -v tests/ut/pypto/test_pypto_v14_integration.py
# 预期：21 passed
```

### 7.2 启动日志检查

服务冷启动总计约 5–6 分钟（含权重加载、Draft 图捕获和约 87–92s PyPTO 核编译）。启动成功后，日志中应依次出现以下两条关键记录：

1. 自动选择 Worker：
   ```text
   INFO ... [platform.py:1375] PyPTO V14 SHMEM Mega-Kernel worker enabled via VLLM_ASCEND_ENABLE_PYPTO_V14=1.
   ```
2. PyPTO V14 安装完成：
   ```text
   [V14 INSTALLED] {'rank': 0, 'world_size': 4, 'kernel_mode': '2k', 'spec_method': 'dspark', 'q_len': 8,
     'fa_kv_mode': 'zero_copy_lbnhc', 'fa_direct_kv': True, 'shared_ws_mb': 85.3,
     'fast_spec_meta_hooked': True, 'fast_build_am_hooked': True, 'prep_graphs_captured': 8,
     'batch_sizes': [8], 'enable_mixed': False, 'free_hbm_gb': 6.793, 't_comp_s': 92.206, ...}
   ```

### 7.3 在线推理与内部命中率检查

先发一条推理请求验证端到端生成正确：

```bash
curl -s http://127.0.0.1:49518/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Janet'\''s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers'\'' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers'\'' market?"}],
    "temperature": 0.0,
    "max_tokens": 512,
    "seed": 1024
  }'
```

若启动时开启了 `VLLM_SERVER_DEV_MODE=1`（内置脚本已默认开启），可通过 `/collective_rpc` 实时拉取 4 卡 PyPTO 命中统计：

```bash
curl -s http://127.0.0.1:49518/collective_rpc \
  -H "Content-Type: application/json" \
  -d '{"method": "dump_pypto_stats", "kwargs": {"tag": "check"}}' | python3 -m json.tool
```

正常健康指标判据：
- `decode_hits > 0`
- `prep_graph_hits == decode_hits`（100% 命中 `prep_graph`）
- `fast_gdn_meta_hits == decode_hits` 且 `fast_spec_meta_hits == decode_hits`
- `fallback_hits == 0`
- `mixed_hits == 0`（默认 `PYPTO_V14_MIXED=0`）
- `mem_free_gb >= 6.0`（单卡稳态空闲显存）

### 7.4 可选：开启在线数值自检

如需在目标新环境验证 PyPTO 核与原生前向的数值一致性，可临时设置 `PYPTO_V14_VERIFY_STEPS=3`，前 3 个校验步会自动双跑原生前向并打印 `[V14 VERIFY]` 日志（预期 hidden states / aux / conv / ssm 余弦相似度 `> 0.9999`）。验证完成后请恢复为 `0`。

---

## 8. 已验证基准数据（Ascend 910B4 × 4）

测试条件：`Qwen3.8-27B-W8A8` + `DSpark K=7`、`TP=4`、`KV=11.0 GiB`、`C=8`、`max_num_batched_tokens=16384`，全量 GSM8K 1319 题：

| 配置 | GSM8K 准确率 | 草稿接受率 | 端到端总耗时 | TTFT / TPOT_mean / TPOT_wt | 稳态空闲 HBM | 核编译耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方原生 `v0.30.0` | 1277/1319 (96.82%) | 58.89% | 1528.5 s | 594.1 / 17.68 / 18.28 ms | ~8.28 GiB | — |
| V14-3K (`B=1,4,8`) | 1275/1319 (96.66%) | 59.04% | 1198.6 s | 509.5 / 15.13 / 15.80 ms | 2.34 GiB | 271 s (9 核) |
| **V14-2K-Turbo (`B=8`, 默认)** | **1276/1319 (96.74%)** | **58.95%** | **1179.4 s** | **504.8 / 15.25 / 15.89 ms** | **6.24–6.31 GiB** | **87 s (2 核)** |
| V14-1K-Turbo (`B=1,8`) | 1275/1319 (96.66%) | 59.30% | 1184.1 s | 508.8 / 15.31 / 15.92 ms | 6.08–6.14 GiB | 57 s (2 核) |

---

## 9. 常见问题排查（FAQ）

1. **启动报错 `ModuleNotFoundError: No module named 'acl'`**
   - 原因：覆写 `PYTHONPATH` 时漏掉了 `:${PYTHONPATH:-}`，导致 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` 注入的昇腾 Python 路径丢失。
   - 解决：务必先 `source set_env.sh`，再执行 `export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"`。

2. **启动报错 `AssertionError: PyptoTP4V14Extension requires TP=4` 或 `len(backbone.layers) == 64`**
   - 原因：当前启用了 `VLLM_ASCEND_ENABLE_PYPTO_V14=1`，但模型不是 64 层 27B W8A8 模型或未使用 `--tensor-parallel-size 4`。
   - 解决：确认模型与 `--tensor-parallel-size 4`；若要跑其他模型（如 `35B-A3B`），请设置 `VLLM_ASCEND_ENABLE_PYPTO_V14=0`（或不设置该变量）回退原生 `NPUWorker`。

3. **首次启动长时间停在编译阶段是否正常？**
   - 正常。`V14-2K-Turbo` 默认编译 2 个 PyPTO SHMEM Mega-Kernel 约耗时 87–92s，加上 4 卡权重加载与 DSpark 图捕获，整个服务就绪约需 5–6 分钟。

4. **为什么不建议开启 `PYPTO_V14_MIXED=1`？**
   - 实测全量 GSM8K 1319 显示：开启混合路径（`PYPTO_V14_MIXED=1`）时，长上下文 Prefill 逐层微切分叠加量化舍入放大，会使 GSM8K 从 `1275–1276/1319` 下降约 8 题且无性能收益；保持默认 `PYPTO_V14_MIXED=0` 时，Prefill/Mixed 走原生编译路径、纯投机校验走 PyPTO NPUGraph，速度更快且精度与原生一致。

5. **强制 `kill -9` 进程后 `/tmp/pypto_v14_tp4_*` 有残留目录**
   - 正常关闭（`Worker.shutdown()` / `atexit`）会自动清理临时编译目录；若被 `SIGKILL` 强杀，可手动执行 `rm -rf /tmp/pypto_v14_tp4_*` 释放 `/tmp` 空间。
