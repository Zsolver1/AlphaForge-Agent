"""Rigorous offline evaluation utilities: Bootstrap 95% CI, Walk-Forward splits,
60-task sealed benchmark, Portfolio Marginal ΔSharpe/ΔMDD, MMR Risk-Adjusted IR Pareto,
and honest Point-in-Time / Survivorship provenance cards.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from alphaforge.eval.hard_bench import build_hard_agent_suite
from alphaforge.sandbox.backtester import (
    BacktestConfig,
    backtest_expression,
    backtest_factor_matrix,
)
from alphaforge.sandbox.dsl import evaluate_expression
from alphaforge.sandbox.panel import MarketPanel
from alphaforge.sandbox.recommender import UserPreference, recommend_stocks
from alphaforge.sandbox.scorer import default_starter_pool


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Deterministic percentile Bootstrap 95% confidence interval for a 1-D sample."""
    arr = np.asarray([float(x) for x in values if np.isfinite(x)], dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": round(v, 4), "ci_low": round(v, 4), "ci_high": round(v, 4), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n": int(arr.size),
    }


def paired_bootstrap_delta_ci(
    old_values: Sequence[float],
    new_values: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired Bootstrap 95% CI for (new - old), used for conflict arbitration and ΔSharpe."""
    a = np.asarray(old_values, dtype=np.float64)
    b = np.asarray(new_values, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired bootstrap requires equal-length non-empty arrays.")
    mask = np.isfinite(a) & np.isfinite(b)
    diff = b[mask] - a[mask]
    return bootstrap_ci(diff.tolist(), n_boot=n_boot, alpha=alpha, seed=seed)


@dataclass
class WalkForwardFold:
    fold_id: str
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    n_is_days: int
    n_oos_days: int


def build_walk_forward_splits(
    panel: MarketPanel,
    *,
    n_folds: int = 3,
    min_is_ratio: float = 0.55,
) -> List[WalkForwardFold]:
    """Build expanding-window Walk-Forward rolling OOS folds with zero overlap across OOS blocks."""
    n = panel.n_days
    if n < 60:
        raise ValueError(f"Need at least 60 trading days for walk-forward splits, got {n}.")
    first_oos = int(n * min_is_ratio)
    rem = n - first_oos
    step = max(rem // n_folds, 15)
    folds: List[WalkForwardFold] = []
    for k in range(n_folds):
        oos_s = first_oos + k * step
        oos_e = n if k == n_folds - 1 else min(n, oos_s + step)
        if oos_e - oos_s < 10 or oos_s < 30:
            continue
        folds.append(
            WalkForwardFold(
                fold_id=f"wf_fold_{k + 1}",
                is_start=str(panel.dates[0]),
                is_end=str(panel.dates[oos_s - 1]),
                oos_start=str(panel.dates[oos_s]),
                oos_end=str(panel.dates[oos_e - 1]),
                n_is_days=int(oos_s),
                n_oos_days=int(oos_e - oos_s),
            )
        )
    return folds


def build_sealed_eval_60(
    panel: MarketPanel,
    *,
    dates_pool: Sequence[str],
    seed: int = 20261226,
) -> Dict[str, Any]:
    """Build a 60-task sealed non-saturating evaluation benchmark with SHA-256 pre-registration hash."""
    tasks = build_hard_agent_suite(
        panel,
        dates_pool=dates_pool,
        n_implicit_rec=20,
        n_adversarial=20,
        n_multihop=20,
        seed=seed,
    )
    canonical = json.dumps(tasks, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "suite_name": "HardAgent-Sealed-60",
        "seed": seed,
        "n_tasks": len(tasks),
        "buckets": {
            "implicit_cgir_rec": 20,
            "adversarial_trap": 20,
            "multihop_cf": 20,
        },
        "sha256": digest,
        "tasks": tasks,
    }


def _daily_portfolio_stats(daily_rets: np.ndarray) -> Dict[str, float]:
    r = np.nan_to_num(np.asarray(daily_rets, dtype=np.float64), nan=0.0)
    if r.size == 0:
        return {"sharpe": 0.0, "arr_pct": 0.0, "mdd_pct": 0.0, "ann_vol_pct": 0.0}
    std = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    sharpe = float(np.mean(r) / std * np.sqrt(242.0)) if std > 1e-12 else 0.0
    eq = np.cumprod(1.0 + np.clip(r, -0.5, 0.5))
    arr_pct = (float(eq[-1]) ** (242.0 / max(r.size, 1)) - 1.0) * 100.0
    peaks = np.maximum.accumulate(eq)
    dd = np.where(peaks > 1e-12, (peaks - eq) / peaks, 0.0)
    mdd_pct = float(np.max(dd)) * 100.0
    ann_vol_pct = std * np.sqrt(242.0) * 100.0
    return {
        "sharpe": round(sharpe, 3),
        "arr_pct": round(arr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
    }


def _bootstrap_sharpe_delta(
    base_rets: np.ndarray,
    ens_rets: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired day-level Bootstrap 95% CI for (Sharpe(ens) - Sharpe(base))."""
    b = np.nan_to_num(base_rets, nan=0.0)
    e = np.nan_to_num(ens_rets, nan=0.0)
    n = min(b.size, e.size)
    if n < 5:
        return {"delta_sharpe": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    b, e = b[:n], e[:n]
    obs_delta = _daily_portfolio_stats(e)["sharpe"] - _daily_portfolio_stats(b)["sharpe"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_s = b[idx]
    e_s = e[idx]
    b_std = np.std(b_s, axis=1, ddof=1)
    e_std = np.std(e_s, axis=1, ddof=1)
    b_sh = np.where(b_std > 1e-12, np.mean(b_s, axis=1) / b_std * np.sqrt(242.0), 0.0)
    e_sh = np.where(e_std > 1e-12, np.mean(e_s, axis=1) / e_std * np.sqrt(242.0), 0.0)
    deltas = e_sh - b_sh
    return {
        "delta_sharpe": round(float(obs_delta), 3),
        "ci_low": round(float(np.quantile(deltas, 0.025)), 3),
        "ci_high": round(float(np.quantile(deltas, 0.975)), 3),
    }


def evaluate_marginal_portfolio_contribution(
    is_panel: MarketPanel,
    oos_panel: MarketPanel,
    candidates: Sequence[Tuple[str, str]],
    *,
    blend_weights: Sequence[float] = (0.10, 0.15, 0.20, 0.25),
    bt_cfg: Optional[BacktestConfig] = None,
) -> Dict[str, Any]:
    """Measure marginal OOS portfolio ΔSharpe & ΔMDD when adding each candidate factor to the 6-factor baseline pool.

    Factor sign orientation is determined strictly on `is_panel` (zero OOS peeking).
    """
    cfg = bt_cfg or BacktestConfig()
    starter = default_starter_pool()

    base_is_rets: Dict[str, np.ndarray] = {}
    base_oos_list: List[np.ndarray] = []
    for pf in starter:
        is_bt = backtest_expression(pf.expression, is_panel, config=cfg)
        sign = 1.0 if float(is_bt.rank_ic_mean) >= 0.0 else -1.0
        base_is_rets[pf.factor_id] = sign * np.nan_to_num(is_bt.ls_daily_returns, nan=0.0)
        oos_bt = backtest_expression(pf.expression, oos_panel, config=cfg)
        base_oos_list.append(sign * np.nan_to_num(oos_bt.ls_daily_returns, nan=0.0))

    base_oos_port = np.mean(np.stack(base_oos_list, axis=0), axis=0)
    base_stats = _daily_portfolio_stats(base_oos_port)

    rows: List[Dict[str, Any]] = []
    for name, expr in candidates:
        is_mat = evaluate_expression(expr, is_panel, max_depth=12, max_length=420)
        is_bt = backtest_factor_matrix(is_mat, is_panel, expression=expr, config=cfg)
        sign = 1.0 if float(is_bt.rank_ic_mean) >= 0.0 else -1.0
        cand_is = sign * np.nan_to_num(is_bt.ls_daily_returns, nan=0.0)

        # Max absolute return correlation to the crowded 6-factor pool strictly on IS.
        max_corr = 0.0
        for p_ret in base_is_rets.values():
            m = min(cand_is.size, p_ret.size)
            if m >= 10 and np.std(cand_is[:m]) > 1e-12 and np.std(p_ret[:m]) > 1e-12:
                c = abs(float(np.corrcoef(cand_is[:m], p_ret[:m])[0, 1]))
                if c > max_corr:
                    max_corr = c

        oos_mat = evaluate_expression(expr, oos_panel, max_depth=12, max_length=420)
        oos_bt = backtest_factor_matrix(oos_mat, oos_panel, expression=expr, config=cfg)
        cand_oos = sign * np.nan_to_num(oos_bt.ls_daily_returns, nan=0.0)
        cand_stats = _daily_portfolio_stats(cand_oos)

        weight_curve: List[Dict[str, Any]] = []
        best_blend: Optional[Dict[str, Any]] = None
        for w in blend_weights:
            ens = (1.0 - w) * base_oos_port + w * cand_oos
            estats = _daily_portfolio_stats(ens)
            boot = _bootstrap_sharpe_delta(base_oos_port, ens, n_boot=2000, seed=42)
            item = {
                "weight": float(w),
                "ensemble_sharpe": estats["sharpe"],
                "delta_sharpe": boot["delta_sharpe"],
                "delta_sharpe_ci95": [boot["ci_low"], boot["ci_high"]],
                "ensemble_mdd_pct": estats["mdd_pct"],
                "delta_mdd_pct": round(estats["mdd_pct"] - base_stats["mdd_pct"], 2),
                "ensemble_arr_pct": estats["arr_pct"],
            }
            weight_curve.append(item)
            if best_blend is None or item["delta_sharpe"] > best_blend["delta_sharpe"]:
                best_blend = item

        rows.append(
            {
                "name": name,
                "expression": expr,
                "is_max_corr_to_pool": round(max_corr, 4),
                "ortho_pass": bool(max_corr < 0.70),
                "standalone_oos_sharpe": cand_stats["sharpe"],
                "standalone_oos_mdd_pct": cand_stats["mdd_pct"],
                "standalone_oos_arr_pct": cand_stats["arr_pct"],
                "standalone_oos_turnover": round(float(oos_bt.avg_daily_turnover), 4),
                "best_blend": best_blend,
                "blend_curve": weight_curve,
            }
        )

    return {
        "oos_window": [str(oos_panel.dates[0]), str(oos_panel.dates[-1]), int(oos_panel.n_days)],
        "baseline_6factor_pool": base_stats,
        "candidates": rows,
    }


def run_mmr_pareto_benchmark(
    panel: MarketPanel,
    *,
    start_date: str,
    end_date: Optional[str] = None,
    step_days: int = 5,
    horizon_days: int = 10,
    top_k: int = 5,
    mmr_lambdas: Sequence[float] = (1.00, 0.85, 0.72, 0.55, 0.40),
    style: str = "defensive_value",
) -> Dict[str, Any]:
    """Sweep MMR λ on rolling weekly OOS snapshots to quantify the Risk-Return Pareto frontier (IR & CVaR)."""
    s_idx = panel.date_index(start_date)
    e_idx = panel.date_index(end_date) if end_date else (panel.n_days - 1 - horizon_days)
    e_idx = min(e_idx, panel.n_days - 1 - horizon_days)
    eval_dates = [str(panel.dates[i]) for i in range(s_idx, e_idx + 1, max(1, step_days))]
    if not eval_dates:
        raise ValueError("No valid rolling dates for MMR Pareto benchmark.")

    # Pick a stable liquid anchor stock present across the window.
    reg_idx = [i for i in range(panel.n_stocks) if not bool(panel.is_st[i])]
    anchor_sym = str(panel.symbols[reg_idx[0]]) if reg_idx else str(panel.symbols[0])

    configs: List[Tuple[str, Dict[str, Any]]] = [
        ("FullMarket_IntentExact", {"full_market": True, "mmr_lambda": 1.0, "cgir": False}),
    ]
    for lam in mmr_lambdas:
        configs.append((f"6Ch_CGIR_MMR(lambda={lam:.2f})", {"full_market": False, "mmr_lambda": float(lam), "cgir": True}))

    rows: List[Dict[str, Any]] = []
    for label, cfg in configs:
        corrs: List[float] = []
        ndcgs: List[float] = []
        excesses: List[float] = []
        divs: List[float] = []
        hits: List[float] = []
        for d in eval_dates:
            pref = UserPreference(
                style=style,
                top_k=top_k,
                anchor_symbol=anchor_sym if cfg["cgir"] else None,
                improve_dim="volatility" if cfg["cgir"] else None,
                mmr_lambda=float(cfg["mmr_lambda"]),
                crowding_penalty_alpha=0.0 if cfg["full_market"] else 0.15,
                use_mmr=not bool(cfg["full_market"]),
                bypass_recall_full_market=bool(cfg["full_market"]),
            )
            res = recommend_stocks(
                panel,
                preference=pref,
                as_of_date=d,
                reveal_horizon=horizon_days,
            )
            corrs.append(float(res.avg_pairwise_corr))
            divs.append(float(res.industry_diversity))
            if res.ndcg_at_k is not None:
                ndcgs.append(float(res.ndcg_at_k))
            if res.portfolio_excess_return is not None:
                excesses.append(float(res.portfolio_excess_return) * 100.0)
            if res.hit_rate_outperform_market is not None:
                hits.append(float(res.hit_rate_outperform_market) * 100.0)

        ex_arr = np.asarray(excesses, dtype=np.float64)
        mean_ex = float(np.mean(ex_arr)) if ex_arr.size else 0.0
        std_ex = float(np.std(ex_arr, ddof=1)) if ex_arr.size > 1 else 0.0
        # Annualized Information Ratio over rolling 10-day horizons (~24.2 periods/year).
        ir = float(mean_ex / std_ex * np.sqrt(242.0 / max(horizon_days, 1))) if std_ex > 1e-9 else 0.0
        worst_ex = float(np.min(ex_arr)) if ex_arr.size else 0.0
        q10 = float(np.quantile(ex_arr, 0.10)) if ex_arr.size else 0.0
        tail = ex_arr[ex_arr <= q10] if ex_arr.size else np.asarray([0.0])
        cvar10 = float(np.mean(tail)) if tail.size else worst_ex
        ex_ci = bootstrap_ci(excesses, n_boot=2000, seed=42)
        ndcg_ci = bootstrap_ci(ndcgs, n_boot=2000, seed=42)

        rows.append(
            {
                "config": label,
                "n_snapshots": len(eval_dates),
                "mmr_lambda": float(cfg["mmr_lambda"]),
                "avg_pairwise_corr": round(float(np.mean(corrs)), 4),
                "avg_industry_diversity": round(float(np.mean(divs)), 2),
                "mean_ndcg_at_k": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
                "ndcg_ci95": [ndcg_ci["ci_low"], ndcg_ci["ci_high"]],
                "mean_excess_pct": round(mean_ex, 2),
                "excess_ci95_pct": [round(ex_ci["ci_low"], 2), round(ex_ci["ci_high"], 2)],
                "excess_std_pct": round(std_ex, 2),
                "risk_adjusted_ir": round(ir, 3),
                "worst_period_excess_pct": round(worst_ex, 2),
                "cvar_10_pct": round(cvar10, 2),
                "hit_rate_pct": round(float(np.mean(hits)), 1) if hits else 0.0,
            }
        )

    return {
        "window": [eval_dates[0], eval_dates[-1]],
        "n_snapshots": len(eval_dates),
        "horizon_days": horizon_days,
        "top_k": top_k,
        "anchor_symbol": anchor_sym,
        "rows": rows,
    }


def build_data_provenance_card(panel: MarketPanel, data_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Build an auditable data-provenance & honest PIT/survivorship disclosure card."""
    file_sha256: Optional[str] = None
    if data_path is not None and Path(data_path).is_file():
        h = hashlib.sha256()
        with Path(data_path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        file_sha256 = h.hexdigest()

    is_synthetic = str(panel.metadata.get("source", "")).lower().startswith("synthetic")
    wf_folds = [asdict(f) for f in build_walk_forward_splits(panel, n_folds=3)] if panel.n_days >= 60 else []

    return {
        "source": str(panel.metadata.get("source", "local_market_panel")),
        "is_synthetic_demo": bool(is_synthetic),
        "file_sha256": file_sha256,
        "date_range": [str(panel.dates[0]), str(panel.dates[-1])],
        "n_days": int(panel.n_days),
        "n_stocks": int(panel.n_stocks),
        "walk_forward_folds": wf_folds,
        "methodology_disclosures": {
            "price_adjustment": "Backward-adjusted prices (raw * adj_factor_t) depend solely on corporate actions <= t; raw OHLC retained separately for exact A-share board limit-up/limit-down checks.",
            "execution_realism": "T-day close signal executed at T+1 open; T+1 lock-up; board-specific limit-up/down blocking (10%/20%/30%/5% ST); 5 bps buy / 15 bps sell transaction cost.",
            "survivorship_bias": "DISCLOSED: Top-N liquid snapshots pulled from active exchanges exclude delisted historical issuers unless full delisted constituent tables are supplied.",
            "point_in_time_fundamentals": "DISCLOSED: Valuation fields (pe_ttm, pb, ps_ttm, dv_ttm) use exchange daily snapshot values without separate restated filing-lag audit.",
            "anti_peeking_protocol": "Model/skill selection uses IS & Val splits strictly; sealed OOS metrics are computed only on pre-registered checkpoints with Bootstrap 95% CI.",
        },
    }
