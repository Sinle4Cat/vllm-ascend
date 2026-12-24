# Copyright 2026 The xLLM Authors. All Rights Reserved.
"""Compare official vs aclnn_megagdn vs pypto_mech1 model-level results."""

from __future__ import annotations

import argparse
import json
from typing import Any


def compare_items(base_items: list[dict[str, Any]], cand_items: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {x["id"]: x for x in base_items}
    exact_text = 0
    exact_toks = 0
    same_pred = 0
    first_diffs: list[int] = []
    diffs_preview = []
    for c in cand_items:
        b = by_id.get(c["id"])
        if b is None:
            continue
        if b["text"] == c["text"]:
            exact_text += 1
        if b.get("pred") == c.get("pred"):
            same_pred += 1
        bt = b.get("token_ids") or []
        ct = c.get("token_ids") or []
        if bt == ct:
            exact_toks += 1
        else:
            d_idx = next((i for i, (x, y) in enumerate(zip(bt, ct)) if x != y), min(len(bt), len(ct)))
            first_diffs.append(d_idx)
            if len(diffs_preview) < 5:
                diffs_preview.append(
                    {
                        "id": c["id"],
                        "gold": c["gold"],
                        "base_pred": b["pred"],
                        "cand_pred": c["pred"],
                        "first_diff_tok": d_idx,
                        "base_len": len(bt),
                        "cand_len": len(ct),
                    }
                )
    n = max(len(cand_items), 1)
    return {
        "n": len(cand_items),
        "exact_token_match": exact_toks,
        "exact_token_match_pct": round(100.0 * exact_toks / n, 2),
        "exact_text_match": exact_text,
        "same_final_answer": same_pred,
        "same_final_answer_pct": round(100.0 * same_pred / n, 2),
        "min_first_diff_tok": min(first_diffs) if first_diffs else None,
        "diffs_preview": diffs_preview,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", required=True)
    ap.add_argument("--aclnn", required=True)
    ap.add_argument("--mech1", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    off = json.load(open(args.official, "r", encoding="utf-8"))
    acl = json.load(open(args.aclnn, "r", encoding="utf-8"))
    m1 = json.load(open(args.mech1, "r", encoding="utf-8"))

    summary: dict[str, Any] = {"model": off["model"]}

    if "gsm8k" in off and "gsm8k" in acl and "gsm8k" in m1:
        summary["gsm8k"] = {
            "official": {
                "correct": off["gsm8k"]["correct"],
                "num_samples": off["gsm8k"]["num_samples"],
                "accuracy": off["gsm8k"]["accuracy"],
                "elapsed_s": off["gsm8k"]["elapsed_s"],
                "throughput_tok_s": off["gsm8k"]["throughput_tok_s"],
                "routes_rank0": off["gsm8k"]["worker_snapshot"][0]["routes"],
            },
            "aclnn_megagdn": {
                "correct": acl["gsm8k"]["correct"],
                "num_samples": acl["gsm8k"]["num_samples"],
                "accuracy": acl["gsm8k"]["accuracy"],
                "elapsed_s": acl["gsm8k"]["elapsed_s"],
                "throughput_tok_s": acl["gsm8k"]["throughput_tok_s"],
                "routes_rank0": acl["gsm8k"]["worker_snapshot"][0]["routes"],
            },
            "pypto_mech1": {
                "correct": m1["gsm8k"]["correct"],
                "num_samples": m1["gsm8k"]["num_samples"],
                "accuracy": m1["gsm8k"]["accuracy"],
                "elapsed_s": m1["gsm8k"]["elapsed_s"],
                "throughput_tok_s": m1["gsm8k"]["throughput_tok_s"],
                "routes_rank0": m1["gsm8k"]["worker_snapshot"][0]["routes"],
                "workspace_pool_rank0": m1["gsm8k"]["worker_snapshot"][0].get("workspace_pool"),
            },
            "aclnn_vs_official": compare_items(off["gsm8k"]["items"], acl["gsm8k"]["items"]),
            "mech1_vs_official": compare_items(off["gsm8k"]["items"], m1["gsm8k"]["items"]),
            "mech1_vs_aclnn": compare_items(acl["gsm8k"]["items"], m1["gsm8k"]["items"]),
        }

    if "prefill_sweep" in off:
        pf_rows = []
        for o, a, m in zip(off["prefill_sweep"], acl["prefill_sweep"], m1["prefill_sweep"]):
            or0, ar0, mr0 = o["worker_snapshot"][0], a["worker_snapshot"][0], m["worker_snapshot"][0]
            pf_rows.append(
                {
                    "prompt_len": o["prompt_len"],
                    "official_ttft_ms": o["ttft_median_ms"],
                    "aclnn_ttft_ms": a["ttft_median_ms"],
                    "mech1_ttft_ms": m["ttft_median_ms"],
                    "mech1_vs_official_pct": round((m["ttft_median_ms"] - o["ttft_median_ms"]) / o["ttft_median_ms"] * 100.0, 2),
                    "mech1_vs_aclnn_pct": round((m["ttft_median_ms"] - a["ttft_median_ms"]) / a["ttft_median_ms"] * 100.0, 2),
                    "official_peak_alloc_mib": round(or0["max_memory_allocated"] / 1048576.0, 1),
                    "aclnn_peak_alloc_mib": round(ar0["max_memory_allocated"] / 1048576.0, 1),
                    "mech1_peak_alloc_mib": round(mr0["max_memory_allocated"] / 1048576.0, 1),
                    "official_peak_res_mib": round(or0["max_memory_reserved"] / 1048576.0, 1),
                    "aclnn_peak_res_mib": round(ar0["max_memory_reserved"] / 1048576.0, 1),
                    "mech1_peak_res_mib": round(mr0["max_memory_reserved"] / 1048576.0, 1),
                    "mech1_routes": mr0["routes"],
                    "mech1_ws_pool": mr0.get("workspace_pool"),
                }
            )
        summary["prefill_sweep"] = pf_rows

    if "decode_sweep" in off:
        dc_rows = []
        for o, a, m in zip(off["decode_sweep"], acl["decode_sweep"], m1["decode_sweep"]):
            or0, ar0, mr0 = o["worker_snapshot"][0], a["worker_snapshot"][0], m["worker_snapshot"][0]
            dc_rows.append(
                {
                    "concurrency": o["concurrency"],
                    "official_tpot_ms": o["tpot_median_ms"],
                    "aclnn_tpot_ms": a["tpot_median_ms"],
                    "mech1_tpot_ms": m["tpot_median_ms"],
                    "mech1_vs_official_pct": round((m["tpot_median_ms"] - o["tpot_median_ms"]) / o["tpot_median_ms"] * 100.0, 2),
                    "mech1_vs_aclnn_pct": round((m["tpot_median_ms"] - a["tpot_median_ms"]) / a["tpot_median_ms"] * 100.0, 2),
                    "official_sys_tok_s": o["system_out_tok_s_median"],
                    "aclnn_sys_tok_s": a["system_out_tok_s_median"],
                    "mech1_sys_tok_s": m["system_out_tok_s_median"],
                    "mech1_routes": mr0["routes"],
                    "mech1_cumulative_routes": mr0.get("cumulative_routes"),
                    "mech1_p2p_sticky_error": mr0.get("p2p_sticky_error"),
                }
            )
        summary["decode_sweep"] = dc_rows
        last_mr0 = m1["decode_sweep"][-1]["worker_snapshot"][0]
        summary["mech1_final_diagnostics"] = {
            "features_rank0": last_mr0.get("features"),
            "cumulative_routes_rank0": last_mr0.get("cumulative_routes"),
            "p2p_sticky_error_rank0": last_mr0.get("p2p_sticky_error"),
            "workspace_pool_rank0": last_mr0.get("workspace_pool"),
        }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
