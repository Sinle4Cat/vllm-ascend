# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Model-level verification & A/B/C benchmark harness for vllm-ascend 0.30.0.

Measures against a live OpenAI-compatible vllm server (`VLLM_SERVER_DEV_MODE=1`):
  1. GSM8K-64 greedy accuracy (score + exact token-ID match across arms)
  2. Prefill TTFT & Peak HBM sweep at L in {512, 2048, 8192} (prefix cache off)
  3. Decode TPOT & Throughput sweep at concurrency C in {1, 4, 8} (ignore_eos=True)
  4. Per-rank worker route counts (`prefill_megagdn`, `decode_megagdn`, `mtp_megagdn`,
     `fallback_native`) and PyPTO Shared Workspace Pool stats via `/collective_rpc`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.request
from typing import Any


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(base_url: str, timeout_s: float = 600.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Server at {base_url} not healthy after {timeout_s}s")


def collective_rpc(base_url: str, method: str, kwargs: dict[str, Any] | None = None) -> Any:
    payload: dict[str, Any] = {"method": method}
    if kwargs:
        payload["kwargs"] = kwargs
    return http_json(f"{base_url}/collective_rpc", payload, timeout=120.0)


def snapshot_workers(base_url: str, reset: bool = False) -> list[dict[str, Any]]:
    res = collective_rpc(base_url, "ab_snapshot", {"reset": reset})
    if isinstance(res, dict) and "results" in res:
        return res["results"]
    if isinstance(res, list):
        return res
    return [res]


def extract_number(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip().rstrip(".")
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", boxed[-1])
        if nums:
            return nums[-1].replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip(".")
    return None


def norm_num(s: str | None) -> str | None:
    if s is None:
        return None
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
        return f"{v:.6g}"
    except Exception:
        return s.strip()


def run_completion_nonstream(
    base_url: str,
    body: dict[str, Any],
    timeout: float = 600.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = http_json(f"{base_url}/v1/completions", body, timeout=timeout)
    t1 = time.perf_counter()
    choice = resp["choices"][0]
    usage = resp.get("usage", {})
    return {
        "text": choice.get("text", ""),
        "token_ids": choice.get("token_ids"),
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "wall_ms": (t1 - t0) * 1000.0,
    }


def run_completion_stream(
    base_url: str,
    body: dict[str, Any],
    timeout: float = 600.0,
) -> dict[str, Any]:
    req_body = dict(body)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}
    data = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks_with_text = 0
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            obj = json.loads(payload_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                txt = choices[0].get("text")
                if txt is not None and len(txt) > 0:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks_with_text += 1
    t1 = time.perf_counter()
    if first_tok_t is None:
        first_tok_t = t1
    out_toks = int(usage.get("completion_tokens") or max(chunks_with_text, 1))
    ttft_ms = (first_tok_t - t0) * 1000.0
    total_ms = (t1 - t0) * 1000.0
    decode_ms = max(total_ms - ttft_ms, 0.0)
    tpot_ms = decode_ms / max(out_toks - 1, 1)
    return {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": out_toks,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "total_ms": total_ms,
    }


def make_synthetic_prompt_ids(length: int, seed_offset: int) -> list[int]:
    # Deterministic safe vocab IDs in standard ASCII/word range [300, 12000]
    return [300 + ((i * 131 + seed_offset * 997) % 10000) for i in range(length)]


def eval_gsm8k(
    base_url: str,
    model_name: str,
    fixture_path: str,
    num_samples: int,
    concurrency: int,
    max_tokens: int,
) -> dict[str, Any]:
    rows = []
    with open(fixture_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= num_samples:
                break

    snapshot_workers(base_url, reset=True)
    t0 = time.perf_counter()

    def _one(row: dict[str, Any]) -> dict[str, Any]:
        body = dict(row["body"])
        body["model"] = model_name
        body["max_tokens"] = max_tokens
        body["temperature"] = 0
        body["top_p"] = 1
        body["seed"] = 1024
        body["stream"] = False
        body["return_token_ids"] = True
        out = run_completion_nonstream(base_url, body)
        gold = norm_num(extract_number(row["reference_answer"]))
        pred = norm_num(extract_number(out["text"]))
        return {
            "id": row["id"],
            "gold": gold,
            "pred": pred,
            "correct": (gold is not None and pred == gold),
            "finish_reason": out["finish_reason"],
            "prompt_tokens": out["prompt_tokens"],
            "completion_tokens": out["completion_tokens"],
            "wall_ms": round(out["wall_ms"], 2),
            "token_ids": out["token_ids"],
            "text": out["text"],
        }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [ex.submit(_one, r) for r in rows]
        for idx_done, fut in enumerate(futs, 1):
            results.append(fut.result())
            if idx_done % 200 == 0 or idx_done == len(rows):
                cur_ok = sum(1 for r in results if r["correct"])
                cur_dt = time.perf_counter() - t0
                print(
                    f"  GSM8K progress: {idx_done}/{len(rows)} "
                    f"acc={cur_ok}/{idx_done} ({cur_ok/idx_done*100:.2f}%) "
                    f"elapsed={cur_dt:.1f}s",
                    flush=True,
                )

    elapsed_s = time.perf_counter() - t0
    snap = snapshot_workers(base_url, reset=False)
    correct = sum(1 for r in results if r["correct"])
    total_out = sum(int(r["completion_tokens"] or 0) for r in results)
    return {
        "num_samples": len(results),
        "concurrency": concurrency,
        "correct": correct,
        "accuracy": round(correct / max(len(results), 1), 4),
        "elapsed_s": round(elapsed_s, 3),
        "total_completion_tokens": total_out,
        "throughput_tok_s": round(total_out / max(elapsed_s, 1e-6), 2),
        "worker_snapshot": snap,
        "items": results,
    }


def bench_prefill_sweep(
    base_url: str,
    model_name: str,
    lengths: list[int],
    warmup: int,
    iters: int,
) -> list[dict[str, Any]]:
    out_list = []
    salt = 100
    for L in lengths:
        for _ in range(warmup):
            salt += 1
            run_completion_stream(
                base_url,
                {
                    "model": model_name,
                    "prompt": make_synthetic_prompt_ids(L, salt),
                    "max_tokens": 8,
                    "ignore_eos": True,
                    "temperature": 0,
                    "seed": 1024,
                },
            )
        snapshot_workers(base_url, reset=True)
        ttfts = []
        for _ in range(iters):
            salt += 1
            r = run_completion_stream(
                base_url,
                {
                    "model": model_name,
                    "prompt": make_synthetic_prompt_ids(L, salt),
                    "max_tokens": 8,
                    "ignore_eos": True,
                    "temperature": 0,
                    "seed": 1024,
                },
            )
            ttfts.append(r["ttft_ms"])
        snap = snapshot_workers(base_url, reset=False)
        out_list.append(
            {
                "prompt_len": L,
                "iters": iters,
                "ttft_median_ms": round(statistics.median(ttfts), 2),
                "ttft_mean_ms": round(statistics.mean(ttfts), 2),
                "ttft_all_ms": [round(x, 2) for x in ttfts],
                "worker_snapshot": snap,
            }
        )
    return out_list


def bench_decode_sweep(
    base_url: str,
    model_name: str,
    concurrencies: list[int],
    prompt_len: int,
    out_tokens: int,
    rounds: int,
) -> list[dict[str, Any]]:
    out_list = []
    salt = 5000
    for C in concurrencies:
        # 1 warmup round
        with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
            futs = []
            for j in range(C):
                salt += 1
                futs.append(
                    ex.submit(
                        run_completion_stream,
                        base_url,
                        {
                            "model": model_name,
                            "prompt": make_synthetic_prompt_ids(prompt_len, salt),
                            "max_tokens": 16,
                            "ignore_eos": True,
                            "temperature": 0,
                            "seed": 1024,
                        },
                    )
                )
            for f in futs:
                f.result()

        snapshot_workers(base_url, reset=True)
        all_ttft = []
        all_tpot = []
        round_tok_s = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=C) as ex:
                futs = []
                for j in range(C):
                    salt += 1
                    futs.append(
                        ex.submit(
                            run_completion_stream,
                            base_url,
                            {
                                "model": model_name,
                                "prompt": make_synthetic_prompt_ids(prompt_len, salt),
                                "max_tokens": out_tokens,
                                "ignore_eos": True,
                                "temperature": 0,
                                "seed": 1024,
                            },
                        )
                    )
                round_res = [f.result() for f in futs]
            wall_s = time.perf_counter() - t0
            for r in round_res:
                all_ttft.append(r["ttft_ms"])
                all_tpot.append(r["tpot_ms"])
            tot_out = sum(r["completion_tokens"] for r in round_res)
            round_tok_s.append(tot_out / max(wall_s, 1e-6))

        snap = snapshot_workers(base_url, reset=False)
        out_list.append(
            {
                "concurrency": C,
                "prompt_len": prompt_len,
                "out_tokens": out_tokens,
                "rounds": rounds,
                "ttft_median_ms": round(statistics.median(all_ttft), 2),
                "tpot_median_ms": round(statistics.median(all_tpot), 3),
                "tpot_mean_ms": round(statistics.mean(all_tpot), 3),
                "system_out_tok_s_median": round(statistics.median(round_tok_s), 2),
                "worker_snapshot": snap,
            }
        )
    return out_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--fixture", default="/home/datasets/fixtures/gsm8k64-requests.jsonl")
    ap.add_argument("--gsm8k-samples", type=int, default=64)
    ap.add_argument("--gsm8k-concurrency", type=int, default=4)
    ap.add_argument("--gsm8k-max-tokens", type=int, default=1024)
    ap.add_argument("--prefill-lengths", default="512,2048,8192")
    ap.add_argument("--prefill-iters", type=int, default=5)
    ap.add_argument("--decode-concurrencies", default="1,4,8")
    ap.add_argument("--decode-prompt-len", type=int, default=512)
    ap.add_argument("--decode-out-tokens", type=int, default=128)
    ap.add_argument("--decode-rounds", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    wait_health(args.base_url)
    print(f"[{args.arm}] Server healthy at {args.base_url}", flush=True)

    prefill_lens = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
    decode_cs = [int(x) for x in args.decode_concurrencies.split(",") if x.strip()]

    result: dict[str, Any] = {"arm": args.arm, "model": args.model}

    if args.gsm8k_samples > 0:
        print(f"[{args.arm}] Running GSM8K-{args.gsm8k_samples} (C={args.gsm8k_concurrency})...", flush=True)
        gsm = eval_gsm8k(
            args.base_url,
            args.model,
            args.fixture,
            args.gsm8k_samples,
            args.gsm8k_concurrency,
            args.gsm8k_max_tokens,
        )
        print(
            f"[{args.arm}] GSM8K: {gsm['correct']}/{gsm['num_samples']} "
            f"({gsm['accuracy']*100:.2f}%) elapsed={gsm['elapsed_s']}s "
            f"tok/s={gsm['throughput_tok_s']} routes={gsm['worker_snapshot'][0]['routes']}",
            flush=True,
        )
        result["gsm8k"] = gsm

    if prefill_lens:
        print(f"[{args.arm}] Running Prefill TTFT sweep {prefill_lens}...", flush=True)
        pf = bench_prefill_sweep(args.base_url, args.model, prefill_lens, warmup=2, iters=args.prefill_iters)
        for row in pf:
            r0 = row["worker_snapshot"][0]
            print(
                f"[{args.arm}] Prefill L={row['prompt_len']}: TTFT_med={row['ttft_median_ms']}ms "
                f"max_alloc={r0['max_memory_allocated']/1048576:.1f}MiB "
                f"max_res={r0['max_memory_reserved']/1048576:.1f}MiB "
                f"routes={r0['routes']}",
                flush=True,
            )
        result["prefill_sweep"] = pf

    if decode_cs:
        print(f"[{args.arm}] Running Decode TPOT sweep C={decode_cs}...", flush=True)
        dc = bench_decode_sweep(
            args.base_url,
            args.model,
            decode_cs,
            args.decode_prompt_len,
            args.decode_out_tokens,
            args.decode_rounds,
        )
        for row in dc:
            r0 = row["worker_snapshot"][0]
            print(
                f"[{args.arm}] Decode C={row['concurrency']}: TPOT_med={row['tpot_median_ms']}ms "
                f"sys_tok_s={row['system_out_tok_s_median']} "
                f"max_alloc={r0['max_memory_allocated']/1048576:.1f}MiB "
                f"routes={r0['routes']}",
                flush=True,
            )
        result["decode_sweep"] = dc

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[{args.arm}] Saved results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
