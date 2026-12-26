"""Vectorized A-share factor backtester enforcing T+1, limit-up/down masks, costs, and neutralization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from alphaforge.sandbox.dsl import evaluate_expression, validate_expression
from alphaforge.sandbox.panel import MarketPanel


@dataclass(frozen=True)
class BacktestConfig:
    execution_delay: int = 1  # Signal at day t close -> execute on day t+1 open -> earn t+1..t+2 return
    enforce_t_plus_1: bool = True
    enforce_limit_up_down: bool = True
    neutralize_industry_and_cap: bool = True
    commission_buy_bps: float = 5.0
    commission_sell_bps: float = 15.0  # Includes A-share stamp duty + market impact slippage
    top_k_long_only: int = 30
    max_weight_per_stock: float = 0.05
    annualization_days: int = 242
    rebalance_period: int = 1  # 1 = daily (default); e.g. 5 = weekly, 10 = bi-weekly swing rebalance
    hold_buffer_ratio: float = 0.0  # 0.0 = strict Top-K; e.g. 0.5 keeps held names ranked in Top-K*(1+0.5)
    eval_start_idx: int = 0  # Optional warm-up prefix excluded from reported metrics & simulation


@dataclass
class BacktestResult:
    expression: str
    ast_hash: str
    n_days: int
    coverage: float
    # Pure factor quality metrics (long-short / cross-sectional rank correlation)
    rank_ic_mean: float
    rank_ic_std: float
    icir: float
    ic_win_rate: float
    ls_ann_return: float
    ls_sharpe: float
    ls_max_drawdown: float
    avg_daily_turnover: float
    # A-share executable Top-K Long-Only metrics
    long_only_ann_return: float
    benchmark_ann_return: float
    excess_ann_return: float
    excess_sharpe: float
    long_only_max_drawdown: float
    blocked_buys: int
    blocked_sells: int
    # Series saved for downstream Correlation Wall (0.70) & Residual Repair
    dates: np.ndarray = field(repr=False)
    daily_rank_ic: np.ndarray = field(repr=False)
    ls_daily_returns: np.ndarray = field(repr=False)
    excess_daily_returns: np.ndarray = field(repr=False)
    long_only_avg_daily_turnover: float = 0.0
    long_only_daily_returns: Optional[np.ndarray] = field(default=None, repr=False)
    ls_daily_turnovers: Optional[np.ndarray] = field(default=None, repr=False)
    realized_dates: Optional[np.ndarray] = field(default=None, repr=False)

    def summary_dict(self) -> Dict[str, float]:
        return {
            "n_days": float(self.n_days),
            "coverage": round(self.coverage, 4),
            "rank_ic": round(self.rank_ic_mean, 5),
            "icir": round(self.icir, 4),
            "ic_win_rate": round(self.ic_win_rate, 4),
            "ls_ann_return": round(self.ls_ann_return, 4),
            "ls_sharpe": round(self.ls_sharpe, 4),
            "ls_max_dd": round(self.ls_max_drawdown, 4),
            "turnover": round(self.avg_daily_turnover, 4),
            "long_only_turnover": round(self.long_only_avg_daily_turnover, 4),
            "long_only_ann_return": round(self.long_only_ann_return, 4),
            "benchmark_ann_return": round(self.benchmark_ann_return, 4),
            "excess_ann_return": round(self.excess_ann_return, 4),
            "excess_sharpe": round(self.excess_sharpe, 4),
            "long_only_max_dd": round(self.long_only_max_drawdown, 4),
            "blocked_buys": float(self.blocked_buys),
            "blocked_sells": float(self.blocked_sells),
        }


def neutralize_cross_section(
    factor: np.ndarray,
    industries: np.ndarray,
    log_mv: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Neutralize each cross-section against industry fixed effects and log market cap via OLS."""
    t_len, n_stocks = factor.shape
    out = np.full((t_len, n_stocks), np.nan, dtype=np.float64)

    uniq_ind, ind_codes = np.unique(industries, return_inverse=True)
    n_ind = len(uniq_ind)
    ind_ohe = np.zeros((n_stocks, n_ind), dtype=np.float64)
    ind_ohe[np.arange(n_stocks), ind_codes] = 1.0

    for t in range(t_len):
        y = factor[t]
        valid = np.isfinite(y)
        if log_mv is not None:
            mv_t = log_mv[t]
            use_mv = np.isfinite(mv_t)
            if np.sum(valid & use_mv) >= max(10, n_ind + 2):
                valid = valid & use_mv
                mv_sub = mv_t[valid]
                mv_std = float(np.std(mv_sub))
                mv_col = (mv_sub - float(np.mean(mv_sub))) / mv_std if mv_std > 1e-12 else np.zeros_like(mv_sub)
                x_mat = np.column_stack([ind_ohe[valid], mv_col])
            else:
                x_mat = ind_ohe[valid]
        else:
            x_mat = ind_ohe[valid]

        if int(np.sum(valid)) < 5:
            continue

        # Drop empty industry columns on day t for numerical stability.
        col_mask = np.sum(np.abs(x_mat), axis=0) > 0.0
        x_use = x_mat[:, col_mask]
        if x_use.shape[1] == 0:
            out[t, valid] = y[valid] - np.mean(y[valid])
            continue
        coef, *_ = np.linalg.lstsq(x_use, y[valid], rcond=None)
        out[t, valid] = y[valid] - x_use @ coef

    return out


def _max_drawdown(daily_returns: np.ndarray) -> float:
    clean = np.where(np.isfinite(daily_returns), daily_returns, 0.0)
    if clean.size == 0:
        return 0.0
    equity = np.concatenate([[1.0], np.cumprod(1.0 + clean)])
    peaks = np.maximum.accumulate(equity)
    dd = np.where(peaks > 0.0, equity / peaks - 1.0, 0.0)
    return float(np.min(dd))


def _annualized_sharpe(daily_returns: np.ndarray, ann_days: int) -> float:
    clean = daily_returns[np.isfinite(daily_returns)]
    if clean.size < 2:
        return 0.0
    sd = float(np.std(clean, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(np.mean(clean) / sd * np.sqrt(ann_days))


def _annualized_return(daily_returns: np.ndarray, ann_days: int) -> float:
    clean = daily_returns[np.isfinite(daily_returns)]
    if clean.size == 0:
        return 0.0
    return float(np.mean(clean) * ann_days)


def _compute_forward_returns(panel: MarketPanel, delay: int) -> np.ndarray:
    """Strict zero-lookahead forward execution return: enter at t+delay open, exit at t+delay+1 open."""
    adj_open = panel.fields["open"]
    t_len, n_stocks = adj_open.shape
    fwd = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
    if delay < 1:
        raise ValueError(f"execution_delay must be >= 1 to avoid lookahead, got {delay}")
    # Signal at t -> execute at t+delay open -> realize return to t+delay+1 open.
    if t_len > delay + 1:
        entry = adj_open[delay:-1]
        exit_p = adj_open[delay + 1 :]
        with np.errstate(divide="ignore", invalid="ignore"):
            fwd[: -(delay + 1)] = np.where((entry > 0.0) & (exit_p > 0.0), exit_p / entry - 1.0, np.nan)
    return fwd


def _cross_sectional_rank_ic(signal: np.ndarray, fwd_ret: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    t_len = signal.shape[0]
    ics = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        m = valid_mask[t] & np.isfinite(signal[t]) & np.isfinite(fwd_ret[t])
        if int(np.sum(m)) < 5:
            continue
        sx = pd.Series(signal[t, m]).rank(method="average").to_numpy(dtype=np.float64, copy=True)
        sy = pd.Series(fwd_ret[t, m]).rank(method="average").to_numpy(dtype=np.float64, copy=True)
        sx = sx - sx.mean()
        sy = sy - sy.mean()
        denom = float(np.sqrt(np.sum(sx * sx) * np.sum(sy * sy)))
        if denom > 1e-12:
            ics[t] = float(np.sum(sx * sy) / denom)
    return ics


def backtest_factor_matrix(
    factor: np.ndarray,
    panel: MarketPanel,
    *,
    expression: str = "<matrix>",
    ast_hash: str = "",
    config: Optional[BacktestConfig] = None,
    eval_start_idx: int = 0,
) -> BacktestResult:
    """Backtest a precomputed [T, N] factor matrix under strict A-share constraints.

    When `eval_start_idx > 0`, rows `[0 : eval_start_idx)` are treated strictly as warm-up history
    (already consumed when evaluating rolling factor expressions) and excluded from all reported
    metrics, returns, IC, turnover, and portfolio simulation.
    """
    cfg = config or BacktestConfig()
    if cfg.rebalance_period < 1:
        raise ValueError(f"rebalance_period must be >= 1, got {cfg.rebalance_period}")
    if not np.isfinite(cfg.hold_buffer_ratio) or cfg.hold_buffer_ratio < 0.0:
        raise ValueError(f"hold_buffer_ratio must be finite and >= 0.0, got {cfg.hold_buffer_ratio}")
    if cfg.top_k_long_only < 1:
        raise ValueError(f"top_k_long_only must be >= 1, got {cfg.top_k_long_only}")
    if eval_start_idx < 0 or cfg.eval_start_idx < 0:
        raise ValueError(f"eval_start_idx must be >= 0, got {eval_start_idx} / config={cfg.eval_start_idx}")
    eff_start = int(eval_start_idx) if int(eval_start_idx) > 0 else int(cfg.eval_start_idx)
    if factor.shape != (panel.n_days, panel.n_stocks):
        raise ValueError(
            f"Factor shape {factor.shape} does not match panel shape {(panel.n_days, panel.n_stocks)}"
        )

    if eff_start > 0:
        if eff_start >= panel.n_days:
            raise ValueError(f"eval_start_idx={eff_start} >= panel.n_days={panel.n_days}")
        panel = panel.slice_by_indices(eff_start, panel.n_days)
        factor = factor[eff_start:]

    delay = cfg.execution_delay
    t_len, n_stocks = factor.shape
    fwd_ret = _compute_forward_returns(panel, delay=delay)

    # Active evaluation window excludes the final (delay + 1) rows with undefined forward returns.
    eff_days = max(0, t_len - delay - 1)
    if eff_days < 3:
        raise ValueError(f"Panel too short for backtesting (n_days={t_len}, delay={delay}).")

    # Mask tradable universe at signal day t (using strictly point-in-time daily ST when available).
    st_mask = panel.is_st_daily if panel.is_st_daily is not None else np.broadcast_to(panel.is_st[None, :], (t_len, n_stocks))
    open_ok = panel.open_tradable if panel.open_tradable is not None else (~panel.is_suspended)
    universe_mask = (~panel.is_suspended) & (~st_mask) & (~panel.is_new_listing)
    sig = np.where(universe_mask, factor, np.nan)

    # Coverage measured on signal days inside the active evaluation window.
    denom_cov = int(np.sum(universe_mask[:eff_days]))
    coverage = float(np.sum(np.isfinite(sig[:eff_days]))) / max(denom_cov, 1)

    if cfg.neutralize_industry_and_cap:
        sig_used = neutralize_cross_section(sig, panel.industries, panel.fields.get("log_mv"))
    else:
        sig_used = sig

    # 1. RankIC against next-period execution returns.
    daily_ic = _cross_sectional_rank_ic(sig_used[:eff_days], fwd_ret[:eff_days], universe_mask[:eff_days])
    valid_ic = daily_ic[np.isfinite(daily_ic)]
    rank_ic_mean = float(np.mean(valid_ic)) if valid_ic.size > 0 else 0.0
    rank_ic_std = float(np.std(valid_ic, ddof=1)) if valid_ic.size > 1 else 0.0
    icir = float(rank_ic_mean / rank_ic_std * np.sqrt(cfg.annualization_days)) if rank_ic_std > 1e-12 else 0.0
    ic_win_rate = float(np.mean(valid_ic > 0.0)) if valid_ic.size > 0 else 0.0

    # 2. Dollar-Neutral Long-Short portfolio (standard pure factor benchmark with costs).
    # Entry eligibility depends strictly on exec_day open availability (never future exit open!).
    adj_open = panel.fields["open"]
    ls_weights = np.zeros((eff_days, n_stocks), dtype=np.float64)
    ls_rets = np.zeros(eff_days, dtype=np.float64)
    ls_turnovers = np.zeros(eff_days, dtype=np.float64)
    buy_cost = cfg.commission_buy_bps / 10000.0
    sell_cost = cfg.commission_sell_bps / 10000.0
    avg_cost = 0.5 * (buy_cost + sell_cost)

    prev_w = np.zeros(n_stocks, dtype=np.float64)
    for t in range(eff_days):
        row = sig_used[t]
        exec_day = t + delay
        can_trade = open_ok[exec_day] & np.isfinite(adj_open[exec_day]) & (adj_open[exec_day] > 0.0)
        m = np.isfinite(row) & can_trade
        if int(np.sum(m)) >= 4:
            ranks = pd.Series(row[m]).rank(pct=True, method="average").to_numpy(dtype=np.float64) - 0.5
            gross = float(np.sum(np.abs(ranks)))
            if gross > 1e-12:
                w = np.zeros(n_stocks, dtype=np.float64)
                w[m] = np.clip(ranks / gross, -cfg.max_weight_per_stock, cfg.max_weight_per_stock)
                # Re-normalize after weight truncation.
                g2 = float(np.sum(np.abs(w)))
                if g2 > 1e-12:
                    w /= g2
                ls_weights[t] = w
        delta_w = ls_weights[t] - prev_w
        to = float(np.sum(np.abs(delta_w)))
        ls_turnovers[t] = to
        r_vec = np.where(np.isfinite(fwd_ret[t]), fwd_ret[t], 0.0)
        ls_rets[t] = float(np.dot(ls_weights[t], r_vec)) - to * avg_cost
        prev_w = ls_weights[t]

    # 3. Executable A-Share Top-K Long-Only portfolio (strict T+1 + open-auction limit blocking + swing buffer).
    # Causal forward-filled open valuation matrix prevents missing/suspended bars from swallowing resumption PnL.
    causal_open = np.full_like(adj_open, np.nan, dtype=np.float64)
    last_open = np.full(n_stocks, np.nan, dtype=np.float64)
    for d_idx in range(t_len):
        cur_o = adj_open[d_idx]
        ok_o = np.isfinite(cur_o) & (cur_o > 0.0)
        last_open = np.where(ok_o, cur_o, last_open)
        causal_open[d_idx] = last_open

    lo_rets = np.zeros(eff_days, dtype=np.float64)
    lo_turnovers = np.zeros(eff_days, dtype=np.float64)
    bench_rets = np.zeros(eff_days, dtype=np.float64)
    blocked_buys = 0
    blocked_sells = 0
    prev_lo = np.zeros(n_stocks, dtype=np.float64)
    rebal_period = int(cfg.rebalance_period)
    buffer_ratio = float(cfg.hold_buffer_ratio)
    days_since_rebal = rebal_period
    has_ever_rebalanced = False

    for t in range(eff_days):
        exec_day = t + delay
        # Valuation return from exec_day open to exec_day+1 open (freezes on missing bar, realizes on resumption).
        p_ent = causal_open[exec_day]
        p_ext = causal_open[exec_day + 1]
        has_val = np.isfinite(p_ent) & (p_ent > 0.0) & np.isfinite(p_ext) & (p_ext > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            val_ret = np.where(has_val, p_ext / p_ent - 1.0, np.nan)
        safe_r = np.where(np.isfinite(val_ret), val_ret, 0.0)

        # Synchronize benchmark valuation with Long-Only causal_open so resumption gaps don't distort excess returns.
        valid_r = has_val & (~st_mask[exec_day]) & (~panel.is_new_listing[exec_day]) & (
            open_ok[exec_day] | (np.abs(p_ext - p_ent) > 1e-12)
        )
        bench_rets[t] = float(np.mean(val_ret[valid_r])) if np.any(valid_r) else 0.0

        should_rebal = (not has_ever_rebalanced) or (days_since_rebal >= rebal_period)
        if should_rebal:
            row = sig_used[t]
            m = np.isfinite(row) & universe_mask[t]
            if int(np.sum(m)) > 0:
                target = np.zeros(n_stocks, dtype=np.float64)
                has_ever_rebalanced = True
                days_since_rebal = 0
                idx_valid = np.where(m)[0]
                k_eff = min(cfg.top_k_long_only, len(idx_valid))
                # Deterministic descending rank (stable tie-break by descending stock index).
                order_desc = np.argsort(row[idx_valid], kind="stable")[::-1]
                ranked_idx = idx_valid[order_desc]

                if buffer_ratio > 0.0:
                    buffer_k = min(len(ranked_idx), int(np.floor(k_eff * (1.0 + buffer_ratio) + 1e-9)))
                    buffer_ranked = ranked_idx[:buffer_k]
                    kept = [int(i) for i in buffer_ranked if prev_lo[i] > 1e-12][:k_eff]
                    kept_set = set(kept)
                    need = k_eff - len(kept)
                    if need > 0:
                        entrants = [int(i) for i in ranked_idx if int(i) not in kept_set][:need]
                        chosen = kept + entrants
                    else:
                        chosen = kept
                else:
                    chosen = ranked_idx[:k_eff].tolist()

                if chosen:
                    target[chosen] = 1.0 / float(len(chosen))
            elif has_ever_rebalanced:
                # All signals missing on a scheduled rebalance day: hold existing portfolio instead of panic-liquidating.
                target = prev_lo.copy()
                days_since_rebal = 0
            else:
                target = np.zeros(n_stocks, dtype=np.float64)
        else:
            # Holding day between scheduled rebalances: keep current drifted weights unchanged.
            target = prev_lo.copy()

        if cfg.enforce_limit_up_down:
            can_buy = panel.tradable_buy[exec_day]
            can_sell = panel.tradable_sell[exec_day]
        else:
            can_buy = open_ok[exec_day]
            can_sell = open_ok[exec_day]

        desired_delta = target - prev_lo
        actual = prev_lo.copy()
        cash_start = max(0.0, 1.0 - float(np.sum(prev_lo)))

        # Process sells first: blocked if suspended or open-auction limit-down!
        sell_mask = desired_delta < -1e-12
        blocked_sell_mask = sell_mask & (~can_sell)
        allowed_sell_mask = sell_mask & can_sell
        blocked_sells += int(np.sum(blocked_sell_mask))
        actual[allowed_sell_mask] = target[allowed_sell_mask]

        sell_vol = float(np.sum(np.maximum(prev_lo - actual, 0.0)))
        cash_after_sell = cash_start + sell_vol * (1.0 - sell_cost)

        # Process buys: blocked if suspended, ST/new-listing, or open-auction limit-up!
        # Fee-inclusive cash budget strictly enforces: sum(actual) + cash_after_trade + fees == 1.0.
        buy_mask = desired_delta > 1e-12
        blocked_buy_mask = buy_mask & (~can_buy)
        allowed_buy_mask = buy_mask & can_buy
        blocked_buys += int(np.sum(blocked_buy_mask))

        max_buy_notional = max(0.0, cash_after_sell / (1.0 + buy_cost))
        req_buy = float(np.sum(desired_delta[allowed_buy_mask]))
        if req_buy > 1e-12 and max_buy_notional > 1e-12:
            scale_buy = min(1.0, max_buy_notional / req_buy)
            actual[allowed_buy_mask] += desired_delta[allowed_buy_mask] * scale_buy

        buy_vol = float(np.sum(np.maximum(actual - prev_lo, 0.0)))
        lo_turnovers[t] = buy_vol + sell_vol
        cash_after_trade = max(0.0, cash_after_sell - buy_vol * (1.0 + buy_cost))

        # Exact fee-inclusive NAV & mark-to-market drift: V_end == V_start + PnL - fees.
        stock_vals = actual * np.maximum(1.0 + safe_r, 0.0)
        v_end = cash_after_trade + float(np.sum(stock_vals))
        lo_rets[t] = v_end - 1.0
        if v_end > 1e-12:
            prev_lo = stock_vals / v_end
        else:
            prev_lo = np.zeros(n_stocks, dtype=np.float64)

        if has_ever_rebalanced:
            days_since_rebal += 1

    excess_rets = lo_rets - bench_rets

    return BacktestResult(
        expression=expression,
        ast_hash=ast_hash,
        n_days=eff_days,
        coverage=coverage,
        rank_ic_mean=rank_ic_mean,
        rank_ic_std=rank_ic_std,
        icir=icir,
        ic_win_rate=ic_win_rate,
        ls_ann_return=_annualized_return(ls_rets, cfg.annualization_days),
        ls_sharpe=_annualized_sharpe(ls_rets, cfg.annualization_days),
        ls_max_drawdown=_max_drawdown(ls_rets),
        avg_daily_turnover=float(np.mean(ls_turnovers)) if eff_days > 0 else 0.0,
        long_only_ann_return=_annualized_return(lo_rets, cfg.annualization_days),
        benchmark_ann_return=_annualized_return(bench_rets, cfg.annualization_days),
        excess_ann_return=_annualized_return(excess_rets, cfg.annualization_days),
        excess_sharpe=_annualized_sharpe(excess_rets, cfg.annualization_days),
        long_only_max_drawdown=_max_drawdown(lo_rets),
        blocked_buys=blocked_buys,
        blocked_sells=blocked_sells,
        dates=panel.dates[:eff_days].copy(),
        daily_rank_ic=daily_ic,
        ls_daily_returns=ls_rets,
        excess_daily_returns=excess_rets,
        long_only_avg_daily_turnover=float(np.mean(lo_turnovers)) if eff_days > 0 else 0.0,
        long_only_daily_returns=lo_rets,
        ls_daily_turnovers=ls_turnovers,
        realized_dates=panel.dates[delay + 1 : delay + 1 + eff_days].copy(),
    )


def backtest_expression(
    expr: str,
    panel: MarketPanel,
    *,
    config: Optional[BacktestConfig] = None,
    eval_start_idx: int = 0,
) -> BacktestResult:
    """Validate, evaluate, and backtest a DSL factor expression on an A-share MarketPanel."""
    val = validate_expression(expr)
    if not val.valid:
        raise ValueError(f"Expression blocked by static safety gate: {', '.join(val.violations)}")
    factor = evaluate_expression(expr, panel)
    return backtest_factor_matrix(
        factor,
        panel,
        expression=expr.strip(),
        ast_hash=val.ast_hash,
        config=config,
        eval_start_idx=eval_start_idx,
    )
