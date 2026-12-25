"""6-Configuration Benchmark: Why 6-Channel Dynamic Backfill + CGIR + MMR vs Full-Market Traversal?"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from alphaforge.sandbox import load_panel_npz, make_synthetic_panel
from alphaforge.sandbox.recommender import UserPreference, recommend_stocks


def run_6way_benchmark(data_npz: str, out_json: str, top_k: int = 5, horizon: int = 10) -> Dict[str, Any]:
    p = Path(data_npz)
    panel = load_panel_npz(p) if p.exists() else make_synthetic_panel(n_days=240, n_stocks=80)
    # Strictly evaluate on OOS tail dates (final 20%, every 5 trading days).
    i_oos = int(panel.n_days * 0.80)
    eval_dates = [str(d) for d in panel.dates[i_oos : panel.n_days - horizon - 2 : 5]]
    if not eval_dates:
        eval_dates = [str(panel.dates[max(65, panel.n_days - horizon - 10)])]

    # Pick a representative anchor stock (e.g., 000001.SZ if present else first stock) to test CGIR I2I.
    anchor = "000001.SZ" if "000001.SZ" in set(panel.symbols) else str(panel.symbols[0])

    configs: List[tuple[str, UserPreference]] = [
        (
            "1_FullMarket_DefaultSort",
            UserPreference(
                style="balanced",
                top_k=top_k,
                bypass_recall_full_market=True,
                use_mmr=False,
                crowding_penalty_alpha=0.0,
            ),
        ),
        (
            "2_FullMarket_IntentExact",
            UserPreference(
                style="defensive_value",
                top_k=top_k,
                bypass_recall_full_market=True,
                use_mmr=False,
                crowding_penalty_alpha=0.15,
            ),
        ),
        (
            "3_SingleChannel_Composite",
            UserPreference(
                style="defensive_value",
                top_k=top_k,
                enabled_channels=("ch_factor_composite",),
                use_dynamic_backfill=False,
                use_mmr=False,
            ),
        ),
        (
            "4_6Channel_StaticQuota",
            UserPreference(
                style="defensive_value",
                top_k=top_k,
                use_dynamic_backfill=False,
                use_mmr=False,
            ),
        ),
        (
            "5_6Channel_DynamicBackfill_MMR",
            UserPreference(
                style="defensive_value",
                top_k=top_k,
                use_dynamic_backfill=True,
                use_mmr=True,
            ),
        ),
        (
            "6_6Channel_CGIR_I2I_DynamicMMR",
            UserPreference(
                style="defensive_value",
                anchor_symbol=anchor,
                improve_dim="volatility",
                top_k=top_k,
                use_dynamic_backfill=True,
                use_mmr=True,
            ),
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for label, pref in configs:
        corrs, divs, ndcgs, excesses, hits, pool_sizes, cgir_gains = [], [], [], [], [], [], []
        for d in eval_dates:
            res = recommend_stocks(panel, as_of_date=d, preference=pref, reveal_horizon=horizon)
            corrs.append(res.avg_pairwise_corr)
            divs.append(res.industry_diversity)
            pool_sizes.append(res.recall_pool_size)
            if res.ndcg_at_k is not None:
                ndcgs.append(res.ndcg_at_k)
            if res.portfolio_excess_return is not None:
                excesses.append(res.portfolio_excess_return * 100.0)
            if res.hit_rate_outperform_market is not None:
                hits.append(res.hit_rate_outperform_market * 100.0)
            g_list = [r.cgir_gain for r in res.recommendations if r.cgir_gain is not None]
            if g_list:
                cgir_gains.append(float(np.mean(g_list)))

        row = {
            "config": label,
            "n_dates": len(eval_dates),
            "avg_recall_pool": round(float(np.mean(pool_sizes)), 1),
            "avg_pairwise_corr": round(float(np.mean(corrs)), 4),
            "avg_industry_diversity": round(float(np.mean(divs)), 2),
            "mean_ndcg_at_k": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
            "mean_excess_ret_pct": round(float(np.mean(excesses)), 2) if excesses else 0.0,
            "mean_hit_rate_pct": round(float(np.mean(hits)), 1) if hits else 0.0,
            "mean_cgir_target_gain_pct": round(float(np.mean(cgir_gains)), 1) if cgir_gains else None,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {"data": str(p), "eval_dates": eval_dates, "horizon_days": horizon, "top_k": top_k, "rows": rows}
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-npz", default="data/processed/ashare_top500.npz")
    parser.add_argument("--out", default="runs/retrieval_6way_benchmark.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()
    run_6way_benchmark(args.data_npz, args.out, top_k=args.top_k, horizon=args.horizon)
