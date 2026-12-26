"""Grounded A-share stock scorer powered by an evolved orthogonal factor pool + Time-Machine reveal."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.backtester import neutralize_cross_section
from alphaforge.sandbox.dsl import evaluate_expression
from alphaforge.sandbox.panel import MarketPanel, normalize_trade_date


@dataclass(frozen=True)
class PoolFactor:
    """One verified factor living inside the orthogonal factor pool."""

    factor_id: str
    name: str
    expression: str
    weight: float = 1.0  # Typically proportional to historical IS/OOS ICIR (positive => higher is bullish)
    category: str = "price_volume"
    historical_rank_ic: Optional[float] = None
    historical_sharpe: Optional[float] = None


@dataclass(frozen=True)
class FactorContribution:
    factor_id: str
    name: str
    category: str
    expression: str
    weight: float
    raw_value: Optional[float]
    percentile: Optional[float]  # Cross-sectional percentile in [0, 1]
    signed_points: float  # Contribution to the 0-100 score relative to neutral 50
    historical_rank_ic: Optional[float]


@dataclass(frozen=True)
class TimeMachineOutcome:
    """Post-hoc future return realization strictly separated from scoring (for blind testing)."""

    entry_date: str
    exit_date: str
    horizon_days: int
    stock_return: float
    market_return: float
    industry_return: float
    excess_vs_market: float
    excess_vs_industry: float


@dataclass
class StockScorecard:
    ts_code: str
    name: str
    industry: str
    as_of_date: str
    close_price: float
    pct_chg: Optional[float]
    score: float  # Grounded 0-100 composite quantitative score
    uncertainty: float  # Dispersion-based +/- uncertainty band across factors
    market_percentile: float  # 0-100 rank across all scored stocks on as_of_date
    industry_rank: int
    industry_total: int
    n_factors_active: int
    n_factors_total: int
    risk_flags: Tuple[str, ...]
    contributions: List[FactorContribution] = field(default_factory=list)
    time_machine: Optional[TimeMachineOutcome] = None
    snapshot_id: Optional[str] = None

    @property
    def score_band(self) -> Tuple[float, float]:
        return (
            round(max(0.0, self.score - self.uncertainty), 1),
            round(min(100.0, self.score + self.uncertainty), 1),
        )

    def to_dict(self) -> Dict[str, Any]:
        lo, hi = self.score_band
        out: Dict[str, Any] = {
            "ts_code": self.ts_code,
            "name": self.name,
            "industry": self.industry,
            "as_of_date": self.as_of_date,
            "close_price": round(self.close_price, 3),
            "pct_chg": None if self.pct_chg is None else round(self.pct_chg, 2),
            "score": round(self.score, 2),
            "uncertainty": round(self.uncertainty, 2),
            "score_band": [lo, hi],
            "market_percentile": round(self.market_percentile, 2),
            "industry_rank": f"{self.industry_rank}/{self.industry_total}",
            "n_factors_active": self.n_factors_active,
            "n_factors_total": self.n_factors_total,
            "risk_flags": list(self.risk_flags),
            "top_positive": [
                {
                    "factor_id": c.factor_id,
                    "name": c.name,
                    "expression": c.expression,
                    "percentile": None if c.percentile is None else round(c.percentile * 100.0, 1),
                    "signed_points": round(c.signed_points, 2),
                    "historical_rank_ic": c.historical_rank_ic,
                }
                for c in self.contributions
                if c.signed_points > 0
            ][:3],
            "top_negative": [
                {
                    "factor_id": c.factor_id,
                    "name": c.name,
                    "expression": c.expression,
                    "percentile": None if c.percentile is None else round(c.percentile * 100.0, 1),
                    "signed_points": round(c.signed_points, 2),
                    "historical_rank_ic": c.historical_rank_ic,
                }
                for c in sorted(self.contributions, key=lambda x: x.signed_points)
                if c.signed_points < 0
            ][:3],
            "time_machine": None
            if self.time_machine is None
            else {
                "entry_date": self.time_machine.entry_date,
                "exit_date": self.time_machine.exit_date,
                "horizon_days": self.time_machine.horizon_days,
                "stock_return_pct": round(self.time_machine.stock_return * 100.0, 2),
                "market_return_pct": round(self.time_machine.market_return * 100.0, 2),
                "industry_return_pct": round(self.time_machine.industry_return * 100.0, 2),
                "excess_vs_market_pct": round(self.time_machine.excess_vs_market * 100.0, 2),
                "excess_vs_industry_pct": round(self.time_machine.excess_vs_industry * 100.0, 2),
            },
        }
        if self.snapshot_id is not None:
            out["snapshot_id"] = self.snapshot_id
            out["all_contributions"] = [
                {
                    "factor_id": c.factor_id,
                    "name": c.name,
                    "category": c.category,
                    "expression": c.expression,
                    "weight": round(float(c.weight), 4),
                    "percentile": None if c.percentile is None else round(c.percentile * 100.0, 1),
                    "signed_points": round(c.signed_points, 2),
                    "historical_rank_ic": None if c.historical_rank_ic is None else round(float(c.historical_rank_ic), 5),
                }
                for c in self.contributions
            ]
        return out


def default_starter_pool() -> List[PoolFactor]:
    """Six transparent, low-overlap starter A-share factors used before custom Forge evolution."""
    return [
        PoolFactor(
            factor_id="seed_rev5",
            name="5日缩量短线反转",
            expression="rank(-ts_delta(close, 5) / delay(close, 5))",
            weight=1.0,
            category="reversal",
        ),
        PoolFactor(
            factor_id="seed_lowvol20",
            name="20日低波动防御",
            expression="rank(-ts_std(returns, 20))",
            weight=1.0,
            category="volatility",
        ),
        PoolFactor(
            factor_id="seed_pv_corr10",
            name="10日量价背离",
            expression="rank(-ts_corr(close, volume, 10))",
            weight=1.0,
            category="price_volume",
        ),
        PoolFactor(
            factor_id="seed_turn_cool",
            name="换手率降温",
            expression="rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))",
            weight=0.8,
            category="liquidity",
        ),
        PoolFactor(
            factor_id="seed_val_ep",
            name="估值性价比(EP)",
            expression="group_rank(1.0 / clip(pe_ttm, 3.0, 200.0))",
            weight=0.9,
            category="value",
        ),
        PoolFactor(
            factor_id="seed_div_yield",
            name="股息率防御",
            expression="group_rank(dv_ttm)",
            weight=0.7,
            category="value",
        ),
    ]


def resolve_snapshot_date(panel: MarketPanel, snapshot: Any, as_of_date: Optional[str]) -> str:
    """Resolve and strictly verify that `snapshot.as_of_date` exists in `panel` and matches the requested trading date."""
    snap_date = normalize_trade_date(str(snapshot.as_of_date))
    if as_of_date is None or (isinstance(as_of_date, str) and as_of_date.strip().lower() in {"", "latest"}):
        resolved = str(panel.dates[panel.date_index(snap_date)])
    else:
        resolved = str(panel.dates[panel.date_index(as_of_date)])
    if resolved != snap_date:
        raise ValueError(
            f"snapshot.as_of_date ({snap_date}) does not match resolved panel trading date ({resolved})."
        )
    return resolved


def score_stock(
    panel: MarketPanel,
    symbol: str,
    *,
    pool: Optional[Sequence[PoolFactor]] = None,
    snapshot: Optional[Any] = None,
    as_of_date: Optional[str] = None,
    neutralize: bool = True,
    reveal_horizon: int = 0,
    lookback_days: int = 120,
) -> StockScorecard:
    """Score a stock on `as_of_date` using strict physical Time-Machine truncation (zero lookahead)."""
    if pool is not None and snapshot is not None:
        raise ValueError("Pass either `pool` or `snapshot`, not both.")
    snap_id: Optional[str] = None
    if snapshot is not None:
        as_of_date = resolve_snapshot_date(panel, snapshot, as_of_date)
        factors = list(snapshot.factors)
        snap_id = str(snapshot.snapshot_id)
    else:
        factors = list(pool) if pool is not None else default_starter_pool()
    if not factors:
        raise ValueError("Factor pool cannot be empty.")
    seen_fids: set[str] = set()
    for pf in factors:
        if pf.factor_id in seen_fids:
            raise ValueError(f"Duplicate factor_id in pool: {pf.factor_id!r}")
        if not np.isfinite(float(pf.weight)):
            raise ValueError(f"Non-finite weight for factor {pf.factor_id!r}: {pf.weight!r}")
        seen_fids.add(pf.factor_id)

    target_idx = panel.symbol_index(symbol)
    as_of_idx = panel.date_index(as_of_date)
    as_of_str = str(panel.dates[as_of_idx])

    # Physically slice panel so NO date > as_of_date ever enters factor evaluation!
    start_idx = max(0, as_of_idx - max(lookback_days, 60))
    obs_panel = panel.slice_by_indices(start_idx, as_of_idx + 1)
    last_t = obs_panel.n_days - 1

    st_obs = obs_panel.is_st_daily[last_t] if obs_panel.is_st_daily is not None else obs_panel.is_st
    universe_mask = (
        (~obs_panel.is_suspended[last_t])
        & (~st_obs)
        & (~obs_panel.is_new_listing[last_t])
    )
    # Keep target stock visible even if flagged ST/suspended so we can report its risk flags clearly.
    eval_mask = universe_mask.copy()
    eval_mask[target_idx] = True

    n_stocks = obs_panel.n_stocks
    weight_sum = np.zeros(n_stocks, dtype=np.float64)
    weighted_pct = np.zeros(n_stocks, dtype=np.float64)
    factor_pcts_target: List[float] = []
    factor_weights_target: List[float] = []
    contributions: List[FactorContribution] = []

    log_mv = obs_panel.fields.get("log_mv")
    for pf in factors:
        w = abs(float(pf.weight))
        is_active_factor = w > 1e-12
        if not is_active_factor:
            contributions.append(
                FactorContribution(
                    factor_id=pf.factor_id,
                    name=pf.name,
                    category=pf.category,
                    expression=pf.expression,
                    weight=pf.weight,
                    raw_value=None,
                    percentile=None,
                    signed_points=0.0,
                    historical_rank_ic=pf.historical_rank_ic,
                )
            )
            continue

        mat = evaluate_expression(pf.expression, obs_panel)
        if neutralize:
            # Neutralize only the final observed day slice (strictly causal).
            day_vec = neutralize_cross_section(
                mat[last_t : last_t + 1],
                obs_panel.industries,
                None if log_mv is None else log_mv[last_t : last_t + 1],
            )[0]
        else:
            day_vec = mat[last_t]

        raw_val = float(mat[last_t, target_idx]) if np.isfinite(mat[last_t, target_idx]) else None
        masked_day = np.where(eval_mask, day_vec, np.nan)
        pct_vec = pd.Series(masked_day).rank(pct=True, method="average").to_numpy(dtype=np.float64)

        valid_i = np.isfinite(pct_vec)
        signed_pct = pct_vec if pf.weight >= 0.0 else (1.0 - pct_vec)
        weighted_pct = np.where(valid_i, weighted_pct + w * signed_pct, weighted_pct)
        weight_sum = np.where(valid_i, weight_sum + w, weight_sum)

        if np.isfinite(signed_pct[target_idx]):
            p_t = float(signed_pct[target_idx])
            factor_pcts_target.append(p_t)
            factor_weights_target.append(w)
            contributions.append(
                FactorContribution(
                    factor_id=pf.factor_id,
                    name=pf.name,
                    category=pf.category,
                    expression=pf.expression,
                    weight=pf.weight,
                    raw_value=raw_val,
                    percentile=p_t,
                    signed_points=0.0,  # filled after total weight normalization
                    historical_rank_ic=pf.historical_rank_ic,
                )
            )
        else:
            contributions.append(
                FactorContribution(
                    factor_id=pf.factor_id,
                    name=pf.name,
                    category=pf.category,
                    expression=pf.expression,
                    weight=pf.weight,
                    raw_value=raw_val,
                    percentile=None,
                    signed_points=0.0,
                    historical_rank_ic=pf.historical_rank_ic,
                )
            )

    with np.errstate(divide="ignore", invalid="ignore"):
        composite_all = np.where(weight_sum > 0.0, (weighted_pct / weight_sum) * 100.0, np.nan)

    target_score = float(composite_all[target_idx]) if np.isfinite(composite_all[target_idx]) else 50.0
    total_w_target = float(sum(factor_weights_target))

    # Populate exact additive signed contributions around neutral 50.0.
    final_contribs: List[FactorContribution] = []
    for c in contributions:
        if c.percentile is not None and total_w_target > 0.0:
            pts = (abs(c.weight) / total_w_target) * (c.percentile - 0.5) * 100.0
        else:
            pts = 0.0
        final_contribs.append(
            FactorContribution(
                factor_id=c.factor_id,
                name=c.name,
                category=c.category,
                expression=c.expression,
                weight=c.weight,
                raw_value=c.raw_value,
                percentile=c.percentile,
                signed_points=pts,
                historical_rank_ic=c.historical_rank_ic,
            )
        )
    final_contribs.sort(key=lambda x: -x.signed_points)

    # Uncertainty band from cross-factor disagreement (standard error * 1.96, scaled to 0-100).
    if len(factor_pcts_target) >= 2:
        p_arr = np.asarray(factor_pcts_target, dtype=np.float64) * 100.0
        uncertainty = float(np.std(p_arr, ddof=1) / np.sqrt(len(p_arr)) * 1.64)
    else:
        uncertainty = 25.0

    # Market-wide & same-industry ranking on as_of_date.
    valid_market = composite_all[universe_mask & np.isfinite(composite_all)]
    if valid_market.size > 0 and np.isfinite(composite_all[target_idx]):
        market_pct = float(np.mean(valid_market <= target_score) * 100.0)
    else:
        market_pct = 50.0

    ind_name = str(obs_panel.industries[target_idx])
    ind_mask = (obs_panel.industries == ind_name) & eval_mask & np.isfinite(composite_all)
    ind_scores = composite_all[ind_mask]
    ind_total = int(ind_scores.size)
    ind_rank = int(np.sum(ind_scores > target_score)) + 1 if ind_total > 0 else 1

    # Hard A-share tradability & signal risk flags.
    risk_flags: List[str] = []
    if bool(st_obs[target_idx]):
        risk_flags.append("ST_RISK_STOCK")
    if bool(obs_panel.is_suspended[last_t, target_idx]):
        risk_flags.append("SUSPENDED")
    if bool(obs_panel.is_limit_up[last_t, target_idx]):
        risk_flags.append("LIMIT_UP_UNBUYABLE")
    if bool(obs_panel.is_limit_down[last_t, target_idx]):
        risk_flags.append("LIMIT_DOWN_UNSELLABLE")
    if bool(obs_panel.is_new_listing[last_t, target_idx]):
        risk_flags.append("NEW_LISTING_UNDER_60D")
    if uncertainty >= 15.0:
        risk_flags.append("HIGH_FACTOR_DISPERSION")
    active_pool_count = sum(1 for f in factors if abs(float(f.weight)) > 1e-12)
    if len(factor_pcts_target) < max(1, active_pool_count // 2):
        risk_flags.append("LOW_FACTOR_COVERAGE")

    raw_close = float(obs_panel.fields["raw_close"][last_t, target_idx])
    pct_val = obs_panel.fields["pct_chg"][last_t, target_idx]
    pct_chg = float(pct_val) if np.isfinite(pct_val) else None

    # Optional Time-Machine reveal strictly AFTER scoring is completed.
    tm_outcome: Optional[TimeMachineOutcome] = None
    if reveal_horizon > 0:
        entry_idx = as_of_idx + 1
        exit_idx = as_of_idx + 1 + int(reveal_horizon)
        if exit_idx < panel.n_days:
            adj_open = panel.fields["open"]
            e_p = adj_open[entry_idx]
            x_p = adj_open[exit_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                all_ret = np.where((e_p > 0.0) & (x_p > 0.0), x_p / e_p - 1.0, np.nan)
            if np.isfinite(all_ret[target_idx]):
                s_ret = float(all_ret[target_idx])
                # Use strictly point-in-time ST status at decision date (never future end-of-panel ST status!).
                st_at_asof = panel.is_st_daily[as_of_idx] if panel.is_st_daily is not None else panel.is_st
                m_mask = np.isfinite(all_ret) & (~st_at_asof)
                m_ret = float(np.mean(all_ret[m_mask])) if np.any(m_mask) else 0.0
                i_mask = m_mask & (panel.industries == ind_name)
                i_ret = float(np.mean(all_ret[i_mask])) if np.any(i_mask) else m_ret
                tm_outcome = TimeMachineOutcome(
                    entry_date=str(panel.dates[entry_idx]),
                    exit_date=str(panel.dates[exit_idx]),
                    horizon_days=int(reveal_horizon),
                    stock_return=s_ret,
                    market_return=m_ret,
                    industry_return=i_ret,
                    excess_vs_market=s_ret - m_ret,
                    excess_vs_industry=s_ret - i_ret,
                )

    return StockScorecard(
        ts_code=str(obs_panel.symbols[target_idx]),
        name=str(obs_panel.names[target_idx]),
        industry=ind_name,
        as_of_date=as_of_str,
        close_price=raw_close,
        pct_chg=pct_chg,
        score=target_score,
        uncertainty=uncertainty,
        market_percentile=market_pct,
        industry_rank=ind_rank,
        industry_total=ind_total,
        n_factors_active=len(factor_pcts_target),
        n_factors_total=len(factors),
        risk_flags=tuple(risk_flags),
        contributions=final_contribs,
        time_machine=tm_outcome,
        snapshot_id=snap_id,
    )
