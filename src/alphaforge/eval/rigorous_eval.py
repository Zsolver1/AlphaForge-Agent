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
import pandas as pd

from alphaforge.eval.hard_bench import build_hard_agent_suite
from alphaforge.sandbox.backtester import (
    BacktestConfig,
    BacktestResult,
    backtest_factor_matrix,
)
from alphaforge.sandbox.dsl import evaluate_expression
from alphaforge.sandbox.panel import MarketPanel
from alphaforge.sandbox.recommender import UserPreference, recommend_stocks
from alphaforge.sandbox.scorer import PoolFactor, default_starter_pool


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
    # Include initial equity 1.0 before day 0 so an immediate day-0 drawdown is accurately captured.
    eq = np.concatenate([[1.0], np.cumprod(1.0 + np.clip(r, -0.95, 2.0))])
    arr_pct = (float(eq[-1]) ** (242.0 / max(r.size, 1)) - 1.0) * 100.0
    peaks = np.maximum.accumulate(eq)
    dd = np.where(peaks > 1e-12, (peaks - eq) / peaks, 0.0)
    mdd_pct = float(np.max(dd)) * 100.0
    ann_vol_pct = std * np.sqrt(242.0) * 100.0
    return {
        "sharpe": round(sharpe, 3),
        "arr_pct": round(arr_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "ann_vol_pct": round(float(ann_vol_pct), 2),
    }


def _cs_centered_rank(mat: np.ndarray) -> np.ndarray:
    """Strictly causal per-row centered percentile rank in [-0.5, +0.5]."""
    return pd.DataFrame(mat).rank(axis=1, pct=True, method="average").to_numpy(dtype=np.float64) - 0.5


def _backtest_oriented_pair(
    expr: str,
    is_panel: MarketPanel,
    oos_panel: MarketPanel,
    cfg: BacktestConfig,
    *,
    max_depth: int = 12,
    max_length: int = 420,
) -> Tuple[float, BacktestResult, BacktestResult, np.ndarray]:
    """Determine sign strictly on `is_panel`, then flip the SIGNAL BEFORE backtesting so fees are always subtracted."""
    is_mat = evaluate_expression(expr, is_panel, max_depth=max_depth, max_length=max_length)
    is_bt_raw = backtest_factor_matrix(is_mat, is_panel, expression=expr, config=cfg)
    sign = 1.0 if float(is_bt_raw.rank_ic_mean) >= 0.0 else -1.0
    if sign < 0.0:
        is_bt = backtest_factor_matrix(-is_mat, is_panel, expression=f"-({expr})", config=cfg)
    else:
        is_bt = is_bt_raw
    oos_mat = evaluate_expression(expr, oos_panel, max_depth=max_depth, max_length=max_length)
    oos_oriented_mat = sign * oos_mat
    oos_bt = backtest_factor_matrix(
        oos_oriented_mat,
        oos_panel,
        expression=expr if sign > 0.0 else f"-({expr})",
        config=cfg,
    )
    return sign, is_bt, oos_bt, oos_oriented_mat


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
    base_pool: Optional[Sequence[PoolFactor]] = None,
    portfolio_mode: str = "long_short",
    long_only_cfg: Optional[BacktestConfig] = None,
) -> Dict[str, Any]:
    """Measure marginal OOS portfolio ΔSharpe & ΔMDD when adding each candidate factor to the active pool.

    Factor sign orientation is determined strictly on `is_panel` (zero OOS peeking) and applied to the
    signal matrix BEFORE backtesting so transaction costs are always properly deducted (never sign-flipped).
    When `portfolio_mode` is `"long_only"` or `"both"`, also evaluates a unified combined-signal executable
    buffered Long-Only portfolio (single turnover & fee-inclusive cash ledger).
    """
    if portfolio_mode not in {"long_short", "long_only", "both"}:
        raise ValueError(f"portfolio_mode must be 'long_short', 'long_only', or 'both', got {portfolio_mode!r}")
    for w_chk in blend_weights:
        wf = float(w_chk)
        if (not np.isfinite(wf)) or wf < 0.0 or wf > 1.0:
            raise ValueError(f"Each blend weight must be finite and in [0.0, 1.0], got {w_chk!r}")

    cfg = bt_cfg or BacktestConfig()
    lo_cfg = long_only_cfg or BacktestConfig(
        execution_delay=cfg.execution_delay,
        enforce_t_plus_1=cfg.enforce_t_plus_1,
        enforce_limit_up_down=cfg.enforce_limit_up_down,
        neutralize_industry_and_cap=cfg.neutralize_industry_and_cap,
        commission_buy_bps=cfg.commission_buy_bps,
        commission_sell_bps=cfg.commission_sell_bps,
        top_k_long_only=cfg.top_k_long_only,
        max_weight_per_stock=cfg.max_weight_per_stock,
        annualization_days=cfg.annualization_days,
        rebalance_period=cfg.rebalance_period if cfg.rebalance_period > 1 else 5,
        hold_buffer_ratio=cfg.hold_buffer_ratio if cfg.hold_buffer_ratio > 0.0 else 0.5,
    )
    pool = list(base_pool) if base_pool is not None else default_starter_pool()
    if not pool:
        raise ValueError("base_pool cannot be empty.")

    base_is_rets: Dict[str, np.ndarray] = {}
    base_oos_list: List[np.ndarray] = []
    base_oos_rank_num = np.zeros((oos_panel.n_days, oos_panel.n_stocks), dtype=np.float64)
    base_oos_rank_den = np.zeros((oos_panel.n_days, oos_panel.n_stocks), dtype=np.float64)

    for pf in pool:
        _sign, is_bt, oos_bt, oos_oriented_mat = _backtest_oriented_pair(
            pf.expression, is_panel, oos_panel, cfg
        )
        base_is_rets[pf.factor_id] = np.nan_to_num(is_bt.ls_daily_returns, nan=0.0)
        base_oos_list.append(np.nan_to_num(oos_bt.ls_daily_returns, nan=0.0))
        if portfolio_mode in {"long_only", "both"}:
            r_pf = _cs_centered_rank(oos_oriented_mat)
            w_pf = max(abs(float(pf.weight)), 1e-6)
            ok = np.isfinite(r_pf)
            base_oos_rank_num = np.where(ok, base_oos_rank_num + w_pf * r_pf, base_oos_rank_num)
            base_oos_rank_den = np.where(ok, base_oos_rank_den + w_pf, base_oos_rank_den)

    base_oos_port = np.mean(np.stack(base_oos_list, axis=0), axis=0)
    base_stats = _daily_portfolio_stats(base_oos_port)

    need_lo = portfolio_mode in {"long_only", "both"}
    base_comp_sig: Optional[np.ndarray] = None
    base_lo_bt: Optional[BacktestResult] = None
    base_lo_stats: Optional[Dict[str, float]] = None
    base_lo_ex_stats: Optional[Dict[str, float]] = None
    if need_lo:
        with np.errstate(divide="ignore", invalid="ignore"):
            base_comp_sig = np.where(base_oos_rank_den > 0.0, base_oos_rank_num / base_oos_rank_den, np.nan)
        base_lo_bt = backtest_factor_matrix(
            base_comp_sig, oos_panel, expression="<base_pool_composite>", config=lo_cfg
        )
        assert base_lo_bt.long_only_daily_returns is not None
        base_lo_stats = {
            **_daily_portfolio_stats(base_lo_bt.long_only_daily_returns),
            "long_only_turnover": round(float(base_lo_bt.long_only_avg_daily_turnover), 4),
        }
        base_lo_ex_stats = _daily_portfolio_stats(base_lo_bt.excess_daily_returns)

    rows: List[Dict[str, Any]] = []
    for name, expr in candidates:
        sign, is_bt, oos_bt, oos_oriented_mat = _backtest_oriented_pair(expr, is_panel, oos_panel, cfg)
        cand_is = np.nan_to_num(is_bt.ls_daily_returns, nan=0.0)

        # Max absolute return correlation to the active pool strictly on IS.
        max_corr = 0.0
        for p_ret in base_is_rets.values():
            m = min(cand_is.size, p_ret.size)
            if m >= 10 and np.std(cand_is[:m]) > 1e-12 and np.std(p_ret[:m]) > 1e-12:
                c = abs(float(np.corrcoef(cand_is[:m], p_ret[:m])[0, 1]))
                if c > max_corr:
                    max_corr = c

        cand_oos = np.nan_to_num(oos_bt.ls_daily_returns, nan=0.0)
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

        row_entry: Dict[str, Any] = {
            "name": name,
            "expression": expr,
            "is_sign": float(sign),
            "is_max_corr_to_pool": round(max_corr, 4),
            "ortho_pass": bool(max_corr < 0.70),
            "standalone_oos_sharpe": cand_stats["sharpe"],
            "standalone_oos_mdd_pct": cand_stats["mdd_pct"],
            "standalone_oos_arr_pct": cand_stats["arr_pct"],
            "standalone_oos_turnover": round(float(oos_bt.avg_daily_turnover), 4),
            "best_blend": best_blend,
            "blend_curve": weight_curve,
        }

        if need_lo and base_comp_sig is not None and base_lo_bt is not None and base_lo_stats is not None:
            assert base_lo_bt.long_only_daily_returns is not None
            assert base_lo_ex_stats is not None
            cand_rank = _cs_centered_rank(oos_oriented_mat)
            lo_curve: List[Dict[str, Any]] = []
            lo_best: Optional[Dict[str, Any]] = None
            for w in blend_weights:
                wf = float(w)
                if wf <= 0.0:
                    ens_sig = base_comp_sig
                elif wf >= 1.0:
                    ens_sig = cand_rank
                else:
                    ens_sig = np.where(
                        np.isfinite(cand_rank) & np.isfinite(base_comp_sig),
                        (1.0 - wf) * base_comp_sig + wf * cand_rank,
                        np.where(np.isfinite(base_comp_sig), base_comp_sig, cand_rank),
                    )
                ens_lo_bt = backtest_factor_matrix(
                    ens_sig, oos_panel, expression=f"lo_blend({wf:g},{name})", config=lo_cfg
                )
                assert ens_lo_bt.long_only_daily_returns is not None
                lo_st = _daily_portfolio_stats(ens_lo_bt.long_only_daily_returns)
                lo_ex_st = _daily_portfolio_stats(ens_lo_bt.excess_daily_returns)
                boot_lo = _bootstrap_sharpe_delta(
                    base_lo_bt.long_only_daily_returns, ens_lo_bt.long_only_daily_returns, n_boot=2000, seed=42
                )
                boot_ex = _bootstrap_sharpe_delta(
                    base_lo_bt.excess_daily_returns, ens_lo_bt.excess_daily_returns, n_boot=2000, seed=42
                )
                lo_item = {
                    "weight": float(w),
                    "ensemble_sharpe": lo_st["sharpe"],
                    "delta_sharpe": boot_lo["delta_sharpe"],
                    "delta_sharpe_ci95": [boot_lo["ci_low"], boot_lo["ci_high"]],
                    "ensemble_excess_sharpe": lo_ex_st["sharpe"],
                    "delta_excess_sharpe": boot_ex["delta_sharpe"],
                    "delta_excess_sharpe_ci95": [boot_ex["ci_low"], boot_ex["ci_high"]],
                    "ensemble_mdd_pct": lo_st["mdd_pct"],
                    "delta_mdd_pct": round(lo_st["mdd_pct"] - base_lo_stats["mdd_pct"], 2),
                    "ensemble_arr_pct": lo_st["arr_pct"],
                    "long_only_turnover": round(float(ens_lo_bt.long_only_avg_daily_turnover), 4),
                }
                lo_curve.append(lo_item)
                if lo_best is None or lo_item["delta_excess_sharpe"] > lo_best["delta_excess_sharpe"]:
                    lo_best = lo_item
            row_entry["long_only_best_blend"] = lo_best
            row_entry["long_only_blend_curve"] = lo_curve

        rows.append(row_entry)

    out: Dict[str, Any] = {
        "oos_window": [str(oos_panel.dates[0]), str(oos_panel.dates[-1]), int(oos_panel.n_days)],
        "portfolio_mode": portfolio_mode,
        "base_pool_size": len(pool),
        "baseline_6factor_pool": base_stats,
        "candidates": rows,
    }
    if need_lo and base_lo_stats is not None and base_lo_ex_stats is not None:
        out["long_only_baseline_pool"] = {
            **base_lo_stats,
            "excess_sharpe": base_lo_ex_stats["sharpe"],
            "excess_arr_pct": base_lo_ex_stats["arr_pct"],
            "rebalance_period": int(lo_cfg.rebalance_period),
            "hold_buffer_ratio": float(lo_cfg.hold_buffer_ratio),
        }
    return out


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
    # Last valid signal date must have entry at as_of+1 and exit at as_of+1+horizon_days < n_days.
    max_valid_idx = panel.n_days - 2 - horizon_days
    e_idx = panel.date_index(end_date) if end_date else max_valid_idx
    e_idx = min(e_idx, max_valid_idx)
    eval_dates = [str(panel.dates[i]) for i in range(s_idx, e_idx + 1, max(1, step_days))]
    if not eval_dates:
        raise ValueError("No valid rolling dates for MMR Pareto benchmark.")

    # Pick a stable liquid anchor stock using strictly point-in-time status at `s_idx` (no future ST peeking).
    st_at_start = (
        panel.is_st_daily[s_idx]
        if panel.is_st_daily is not None
        else panel.is_st
    )
    raw_close_s = panel.fields["raw_close"][s_idx]
    reg_idx = [
        i
        for i in range(panel.n_stocks)
        if (not bool(st_at_start[i]))
        and (not bool(panel.is_suspended[s_idx, i]))
        and np.isfinite(raw_close_s[i])
        and raw_close_s[i] > 0.0
    ]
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
