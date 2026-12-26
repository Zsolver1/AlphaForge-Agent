"""6-Channel Dynamic Quota & Backfill Recommender + CGIR Controllable I2I + Real Counterfactual Engine.

Key RecSys design principles:
1. 6 dynamic retrieval channels with deterministic integer quota allocation, shortfall/overlap backfill,
   and tail backfill (the LLM only picks intent/priorities; Python guarantees exact quotas & provenance).
2. CGIR (Controllable Factor-Complementary I2I):
      S_CGIR(i | A, t) = alpha * Sim_{not t}(A, i) + beta * Gain_t(A, i) + gamma * Quality(i)
   Preserves anchor stock A's style on non-target dimensions while upgrading weak/requested dimension t.
3. Crowding Penalty (NOT mislabeled as LogQ!) penalizes over-crowded high-turnover stocks.
4. MMR diversity reranking on 60-day return correlation matrix + industry cap.
5. Real recomputed counterfactual explanations (why recommended / why not recommended / what-if reweight).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.backtester import (
    BacktestConfig,
    backtest_factor_matrix,
    neutralize_cross_section,
)
from alphaforge.sandbox.dsl import evaluate_expression
from alphaforge.sandbox.evidence import EvidenceBundle, build_recommendation_evidence
from alphaforge.sandbox.panel import MarketPanel
from alphaforge.sandbox.scorer import (
    PoolFactor,
    default_starter_pool,
    resolve_snapshot_date,
    score_stock,
)

ALL_CHANNELS: Tuple[str, ...] = (
    "ch_factor_composite",  # 1. Grounded orthogonal factor pool composite
    "ch_style_value",       # 2. Value & dividend defensive channel
    "ch_style_reversal",    # 3. Low-turnover short-term reversal channel
    "ch_style_lowvol",      # 4. Low-volatility defensive channel
    "ch_style_pv_liq",      # 5. Price-volume divergence & liquidity cooling channel
    "ch_cgir_i2i",          # 6. CGIR controllable factor-complementary I2I channel
)

DEFAULT_STYLE_PRIORITIES: Dict[str, Dict[str, float]] = {
    "balanced": {
        "ch_factor_composite": 2.0,
        "ch_style_value": 1.2,
        "ch_style_reversal": 1.0,
        "ch_style_lowvol": 1.2,
        "ch_style_pv_liq": 1.2,
        "ch_cgir_i2i": 0.0,
    },
    "defensive_value": {
        "ch_factor_composite": 1.5,
        "ch_style_value": 2.5,
        "ch_style_lowvol": 2.0,
        "ch_style_pv_liq": 1.0,
        "ch_style_reversal": 0.5,
        "ch_cgir_i2i": 0.0,
    },
    "short_reversal": {
        "ch_factor_composite": 1.5,
        "ch_style_reversal": 2.5,
        "ch_style_pv_liq": 2.0,
        "ch_style_lowvol": 0.8,
        "ch_style_value": 0.5,
        "ch_cgir_i2i": 0.0,
    },
    "low_vol": {
        "ch_factor_composite": 1.5,
        "ch_style_lowvol": 2.8,
        "ch_style_value": 1.8,
        "ch_style_pv_liq": 1.0,
        "ch_style_reversal": 0.4,
        "ch_cgir_i2i": 0.0,
    },
    "momentum": {
        "ch_factor_composite": 2.0,
        "ch_style_pv_liq": 2.4,
        "ch_style_reversal": 1.2,
        "ch_style_lowvol": 0.8,
        "ch_style_value": 0.6,
        "ch_cgir_i2i": 0.0,
    },
}

STYLE_CATEGORY_BOOSTS: Dict[str, Dict[str, float]] = {
    "balanced": {},
    "defensive_value": {"value": 1.8, "volatility": 1.5, "liquidity": 1.2},
    "short_reversal": {"reversal": 2.0, "price_volume": 1.5, "liquidity": 1.2},
    "low_vol": {"volatility": 2.2, "value": 1.4},
    "momentum": {"price_volume": 1.8, "momentum": 2.0},
}


@dataclass(frozen=True)
class UserPreference:
    """User intent profile routed by the Agent (LLM outputs intent/priorities; Python runs exact math)."""

    style: str = "balanced"
    anchor_symbol: Optional[str] = None  # Anchor stock A for CGIR controllable I2I retrieval
    improve_dim: Optional[str] = None    # Target weak dimension t (e.g. 'volatility', 'value', 'liquidity')
    cgir_weights: Tuple[float, float, float] = (0.35, 0.40, 0.25)  # (alpha Sim_not_t, beta Gain_t, gamma Quality)
    enabled_channels: Optional[Tuple[str, ...]] = None
    channel_priorities: Optional[Dict[str, float]] = None
    preferred_industries: Tuple[str, ...] = ()
    excluded_industries: Tuple[str, ...] = ()
    max_per_industry: int = 2
    mmr_lambda: float = 0.72
    crowding_penalty_alpha: float = 0.15  # Trading crowding penalty on high recent turnover
    top_k: int = 5
    recall_budget: int = 90
    use_dynamic_backfill: bool = True
    use_mmr: bool = True
    bypass_recall_full_market: bool = False  # For full-market traversal baseline comparison!
    # Backwards-compatible alias
    crowding_debias_alpha: Optional[float] = None

    @property
    def effective_crowding_alpha(self) -> float:
        if self.crowding_debias_alpha is not None:
            return float(self.crowding_debias_alpha)
        return float(self.crowding_penalty_alpha)


@dataclass(frozen=True)
class ChannelAudit:
    channel: str
    target_quota: int
    filled_count: int
    unique_to_channel: int
    backfilled_count: int
    in_final_topk: int


@dataclass(frozen=True)
class RecommendedStock:
    rank: int
    ts_code: str
    name: str
    industry: str
    close_price: float
    raw_score: float       # 0-100 grounded factor pool score
    debiased_score: float  # Score after trading crowding penalty
    rrf_score: float
    max_corr_to_selected: float
    recall_channels: Tuple[str, ...]
    top_reasons: Tuple[str, ...]
    cgir_score: Optional[float] = None
    cgir_sim_non_target: Optional[float] = None
    cgir_gain: Optional[float] = None  # Percentage point gain on target dimension vs anchor A
    realized_return: Optional[float] = None
    realized_excess_vs_market: Optional[float] = None


@dataclass
class RecommendationResult:
    as_of_date: str
    style: str
    universe_size: int
    recall_pool_size: int
    anchor_symbol: Optional[str] = None
    improve_dim: Optional[str] = None
    recommendations: List[RecommendedStock] = field(default_factory=list)
    channel_audits: List[ChannelAudit] = field(default_factory=list)
    avg_pairwise_corr: float = 0.0
    industry_diversity: int = 0
    tail_backfill_count: int = 0
    # Optional Time-Machine RecSys + Quant metrics
    eval_horizon_days: int = 0
    ndcg_at_k: Optional[float] = None
    hit_rate_outperform_market: Optional[float] = None
    portfolio_return: Optional[float] = None
    market_return: Optional[float] = None
    portfolio_excess_return: Optional[float] = None
    snapshot_id: Optional[str] = None
    # Internal diagnostics for real recomputed counterfactual explanations
    _diagnostics: Dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "as_of_date": self.as_of_date,
            "style": self.style,
            "anchor_symbol": self.anchor_symbol,
            "improve_dim": self.improve_dim,
            "universe_size": self.universe_size,
            "recall_pool_size": self.recall_pool_size,
            "avg_pairwise_corr": round(self.avg_pairwise_corr, 4),
            "industry_diversity": self.industry_diversity,
            "tail_backfill_count": self.tail_backfill_count,
            "eval_horizon_days": self.eval_horizon_days,
            "ndcg_at_k": None if self.ndcg_at_k is None else round(self.ndcg_at_k, 4),
            "hit_rate_outperform_market": None
            if self.hit_rate_outperform_market is None
            else round(self.hit_rate_outperform_market, 4),
            "portfolio_return_pct": None
            if self.portfolio_return is None
            else round(self.portfolio_return * 100.0, 2),
            "market_return_pct": None
            if self.market_return is None
            else round(self.market_return * 100.0, 2),
            "portfolio_excess_return_pct": None
            if self.portfolio_excess_return is None
            else round(self.portfolio_excess_return * 100.0, 2),
            "channel_audits": [
                {
                    "channel": ca.channel,
                    "target_quota": ca.target_quota,
                    "filled": ca.filled_count,
                    "unique": ca.unique_to_channel,
                    "backfilled": ca.backfilled_count,
                    "in_final_topk": ca.in_final_topk,
                }
                for ca in self.channel_audits
            ],
            "recommendations": [
                {
                    "rank": r.rank,
                    "ts_code": r.ts_code,
                    "name": r.name,
                    "industry": r.industry,
                    "close_price": round(r.close_price, 3),
                    "raw_score": round(r.raw_score, 2),
                    "debiased_score": round(r.debiased_score, 2),
                    "max_corr_to_selected": round(r.max_corr_to_selected, 3),
                    "recall_channels": list(r.recall_channels),
                    "top_reasons": list(r.top_reasons),
                    "cgir_score": None if r.cgir_score is None else round(r.cgir_score, 4),
                    "cgir_gain": None if r.cgir_gain is None else round(r.cgir_gain, 1),
                    "realized_return_pct": None
                    if r.realized_return is None
                    else round(r.realized_return * 100.0, 2),
                    "realized_excess_pct": None
                    if r.realized_excess_vs_market is None
                    else round(r.realized_excess_vs_market * 100.0, 2),
                }
                for r in self.recommendations
            ],
        }
        eb: EvidenceBundle = build_recommendation_evidence(out)
        out["evidence"] = eb.to_prompt_table()
        if self.snapshot_id is not None:
            out["snapshot_id"] = self.snapshot_id
        return out


def _compute_return_corr_matrix(returns_win: np.ndarray, cand_indices: np.ndarray) -> np.ndarray:
    sub = returns_win[:, cand_indices]
    corr = pd.DataFrame(sub).corr(min_periods=10).to_numpy(dtype=np.float64, copy=True)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _compute_ndcg_at_k(
    relevances: np.ndarray,
    k: int,
    universe_relevances: Optional[np.ndarray] = None,
) -> float:
    gains = np.maximum(relevances[:k], 0.0)
    if gains.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(gains) + 2, dtype=np.float64))
    dcg = float(np.sum(gains / discounts))
    ref = relevances if universe_relevances is None else universe_relevances
    ideal_gains = np.sort(np.maximum(ref, 0.0))[::-1][:k]
    idcg = float(np.sum(ideal_gains / np.log2(np.arange(2, len(ideal_gains) + 2, dtype=np.float64))))
    return (dcg / idcg) if idcg > 1e-12 else 0.0


def _allocate_integer_quotas(priorities: Dict[str, float], total_budget: int) -> Dict[str, int]:
    """Deterministic largest-remainder integer quota allocation across enabled channels."""
    active = {k: max(0.0, float(v)) for k, v in priorities.items() if float(v) > 0.0}
    if not active or total_budget <= 0:
        return {k: 0 for k in priorities}
    s = sum(active.values())
    raw = {k: (v / s) * total_budget for k, v in active.items()}
    quotas = {k: int(np.floor(x)) for k, x in raw.items()}
    rem = total_budget - sum(quotas.values())
    order = sorted(active.keys(), key=lambda k: (-(raw[k] - quotas[k]), k))
    for k in order[:rem]:
        quotas[k] += 1
    return {k: quotas.get(k, 0) for k in priorities}


def _compute_cgir_scores(
    category_pcts: Dict[str, np.ndarray],
    quality_norm: np.ndarray,
    anchor_idx: int,
    improve_dim: Optional[str],
    eligible: np.ndarray,
    weights: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """CGIR Controllable Factor-Complementary I2I:
    S(i) = alpha * Sim_{not t}(A, i) + beta * Gain_t(A, i) + gamma * Quality(i).
    Auto-selects anchor A's weakest dimension if `improve_dim` is None.
    """
    cats = sorted(category_pcts.keys())
    n_stocks = quality_norm.shape[0]
    if not cats:
        zeros = np.full(n_stocks, np.nan, dtype=np.float64)
        return zeros, zeros, zeros, "none"

    if improve_dim:
        if improve_dim not in category_pcts:
            # Explicit target dimension missing from active pool: never silently retarget to another category!
            zeros = np.full(n_stocks, np.nan, dtype=np.float64)
            return zeros, zeros, zeros, improve_dim
        target_dim = improve_dim
    else:
        # Automatically pick anchor A's weakest factor dimension as the targeted upgrade axis!
        weak_candidates = [
            (float(category_pcts[c][anchor_idx]), c)
            for c in cats
            if np.isfinite(category_pcts[c][anchor_idx])
        ]
        target_dim = min(weak_candidates, key=lambda x: x[0])[1] if weak_candidates else cats[0]

    anchor_t = category_pcts[target_dim][anchor_idx]
    anchor_t_val = float(anchor_t) if np.isfinite(anchor_t) else 0.5
    gain_t = np.maximum(0.0, np.nan_to_num(category_pcts[target_dim], nan=anchor_t_val) - anchor_t_val)

    other_cats = [c for c in cats if c != target_dim and np.isfinite(category_pcts[c][anchor_idx])]
    if other_cats:
        diffs = [
            np.abs(np.nan_to_num(category_pcts[c], nan=0.5) - float(category_pcts[c][anchor_idx]))
            for c in other_cats
        ]
        sim_not_t = 1.0 - np.mean(diffs, axis=0)
    else:
        sim_not_t = np.full(n_stocks, 0.5, dtype=np.float64)

    alpha, beta, gamma = weights
    s_cgir = alpha * sim_not_t + beta * gain_t + gamma * np.nan_to_num(quality_norm, nan=0.0)
    # Require finite underlying quality & finite target-dimension exposure; never recommend NaN-score stocks!
    mask = eligible & np.isfinite(quality_norm) & np.isfinite(category_pcts[target_dim])
    mask[anchor_idx] = False
    s_cgir = np.where(mask, s_cgir, np.nan)
    return s_cgir, sim_not_t, gain_t * 100.0, target_dim


def recommend_stocks(
    panel: MarketPanel,
    *,
    pool: Optional[Sequence[PoolFactor]] = None,
    snapshot: Optional[Any] = None,
    as_of_date: Optional[str] = None,
    preference: Optional[UserPreference] = None,
    neutralize: bool = True,
    reveal_horizon: int = 0,
    lookback_days: int = 120,
) -> RecommendationResult:
    """Run 6-channel dynamic-quota retrieval + CGIR I2I + Crowding Penalty + MMR reranking (zero lookahead)."""
    if pool is not None and snapshot is not None:
        raise ValueError("Pass either `pool` or `snapshot`, not both.")
    pref = preference or UserPreference()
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

    as_of_idx = panel.date_index(as_of_date)
    as_of_str = str(panel.dates[as_of_idx])
    start_idx = max(0, as_of_idx - max(lookback_days, 65))
    obs_panel = panel.slice_by_indices(start_idx, as_of_idx + 1)
    last_t = obs_panel.n_days - 1
    n_stocks = obs_panel.n_stocks

    # Freeze defensive copy of preference for exact counterfactual replay.
    frozen_pref = replace(
        pref,
        channel_priorities=dict(pref.channel_priorities) if pref.channel_priorities is not None else None,
    )

    eligible = obs_panel.tradable_buy[last_t].copy()
    if pref.preferred_industries:
        pref_set = set(pref.preferred_industries)
        eligible &= np.array([str(ind) in pref_set for ind in obs_panel.industries], dtype=bool)
    if pref.excluded_industries:
        excl_set = set(pref.excluded_industries)
        eligible &= np.array([str(ind) not in excl_set for ind in obs_panel.industries], dtype=bool)

    anchor_idx: Optional[int] = None
    resolved_anchor: Optional[str] = None
    if pref.anchor_symbol:
        anchor_idx = obs_panel.symbol_index(pref.anchor_symbol)
        resolved_anchor = str(obs_panel.symbols[anchor_idx])

    universe_size = int(np.sum(eligible))
    if universe_size == 0:
        empty_arr = np.full(n_stocks, np.nan, dtype=np.float64)
        return RecommendationResult(
            as_of_date=as_of_str,
            style=pref.style,
            anchor_symbol=resolved_anchor,
            improve_dim=pref.improve_dim,
            universe_size=0,
            recall_pool_size=0,
            snapshot_id=snap_id,
            _diagnostics={
                "eligible": eligible,
                "raw_score_all": empty_arr,
                "debiased_all": empty_arr,
                "crowding_pen": np.zeros(n_stocks, dtype=np.float64),
                "recalled_set": set(),
                "selected_global": [],
                "obs_panel": obs_panel,
                "last_t": last_t,
                "pref": frozen_pref,
                "pool": tuple(factors),
                "snapshot": snapshot,
                "neutralize": bool(neutralize),
                "lookback_days": int(lookback_days),
            },
        )

    style_boost = STYLE_CATEGORY_BOOSTS.get(pref.style, {})
    log_mv = obs_panel.fields.get("log_mv")

    weight_sum = np.zeros(n_stocks, dtype=np.float64)
    weighted_pct = np.zeros(n_stocks, dtype=np.float64)
    factor_pct_map: Dict[str, np.ndarray] = {}
    cat_num: Dict[str, np.ndarray] = {}
    cat_den: Dict[str, np.ndarray] = {}

    eval_mask = eligible.copy()
    if anchor_idx is not None:
        eval_mask[anchor_idx] = True

    for pf in factors:
        abs_w = abs(float(pf.weight))
        if abs_w <= 1e-12:
            factor_pct_map[pf.factor_id] = np.full(n_stocks, np.nan, dtype=np.float64)
            continue
        mat = evaluate_expression(pf.expression, obs_panel)
        if neutralize:
            day_vec = neutralize_cross_section(
                mat[last_t : last_t + 1],
                obs_panel.industries,
                None if log_mv is None else log_mv[last_t : last_t + 1],
            )[0]
        else:
            day_vec = mat[last_t]

        masked = np.where(eval_mask, day_vec, np.nan)
        pct = pd.Series(masked).rank(pct=True, method="average").to_numpy(dtype=np.float64, copy=True)
        signed_pct = pct if pf.weight >= 0.0 else (1.0 - pct)
        valid_i = np.isfinite(signed_pct)

        boost = float(style_boost.get(pf.category, 1.0))
        eff_w = abs_w * boost
        factor_pct_map[pf.factor_id] = signed_pct
        weighted_pct = np.where(valid_i, weighted_pct + eff_w * signed_pct, weighted_pct)
        weight_sum = np.where(valid_i, weight_sum + eff_w, weight_sum)

        cat = pf.category
        if cat not in cat_num:
            cat_num[cat] = np.zeros(n_stocks, dtype=np.float64)
            cat_den[cat] = np.zeros(n_stocks, dtype=np.float64)
        cat_num[cat] = np.where(valid_i, cat_num[cat] + abs_w * signed_pct, cat_num[cat])
        cat_den[cat] = np.where(valid_i, cat_den[cat] + abs_w, cat_den[cat])

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_score_all = np.where(weight_sum > 0.0, (weighted_pct / weight_sum) * 100.0, np.nan)
    category_pcts: Dict[str, np.ndarray] = {}
    for c in cat_num:
        with np.errstate(divide="ignore", invalid="ignore"):
            category_pcts[c] = np.where(cat_den[c] > 0.0, cat_num[c] / cat_den[c], np.nan)

    # Trading Crowding Penalty (replaces misnamed LogQ; penalizes top-30% crowded high-turnover names).
    turn_mat = obs_panel.fields.get("turnover")
    if turn_mat is not None:
        sub_turn = turn_mat[max(0, last_t - 4) : last_t + 1]
        has_turn = np.any(np.isfinite(sub_turn), axis=0)
        recent_turn = np.full(n_stocks, np.nan, dtype=np.float64)
        if np.any(has_turn):
            with np.errstate(invalid="ignore"):
                recent_turn[has_turn] = np.nanmean(sub_turn[:, has_turn], axis=0)
        turn_pct = pd.Series(np.where(eligible, recent_turn, np.nan)).rank(pct=True).to_numpy(dtype=np.float64, copy=True)
        crowding_pen = np.where(np.isfinite(turn_pct), np.maximum(0.0, turn_pct - 0.70) * 100.0, 0.0)
    else:
        crowding_pen = np.zeros(n_stocks, dtype=np.float64)

    debiased_all = np.clip(raw_score_all - pref.effective_crowding_alpha * crowding_pen, 0.0, 100.0)

    # Build the 6 channel score vectors.
    def _cat_or_nan(keys: Sequence[str]) -> np.ndarray:
        avail = [category_pcts[k] for k in keys if k in category_pcts]
        if not avail:
            return np.full(n_stocks, np.nan, dtype=np.float64)
        stacked = np.vstack(avail)
        has_val = np.any(np.isfinite(stacked), axis=0)
        out = np.full(n_stocks, np.nan, dtype=np.float64)
        if np.any(has_val):
            with np.errstate(invalid="ignore"):
                out[has_val] = np.nanmean(stacked[:, has_val], axis=0)
        return out

    cgir_scores = np.full(n_stocks, np.nan, dtype=np.float64)
    cgir_sim = np.full(n_stocks, np.nan, dtype=np.float64)
    cgir_gain = np.full(n_stocks, np.nan, dtype=np.float64)
    resolved_improve_dim = pref.improve_dim
    if anchor_idx is not None:
        cgir_scores, cgir_sim, cgir_gain, resolved_improve_dim = _compute_cgir_scores(
            category_pcts,
            debiased_all / 100.0,
            anchor_idx,
            pref.improve_dim,
            eligible,
            pref.cgir_weights,
        )

    has_finite_score = eligible & np.isfinite(debiased_all)
    channel_vectors: Dict[str, np.ndarray] = {
        "ch_factor_composite": np.where(has_finite_score, debiased_all / 100.0, np.nan),
        "ch_style_value": np.where(has_finite_score, _cat_or_nan(["value"]), np.nan),
        "ch_style_reversal": np.where(has_finite_score, _cat_or_nan(["reversal"]), np.nan),
        "ch_style_lowvol": np.where(has_finite_score, _cat_or_nan(["volatility"]), np.nan),
        "ch_style_pv_liq": np.where(has_finite_score, _cat_or_nan(["price_volume", "liquidity"]), np.nan),
        "ch_cgir_i2i": np.where(has_finite_score, cgir_scores, np.nan),
    }

    # Resolve priorities & quotas across the 6 channels.
    base_prios = dict(DEFAULT_STYLE_PRIORITIES.get(pref.style, DEFAULT_STYLE_PRIORITIES["balanced"]))
    if anchor_idx is not None:
        base_prios["ch_cgir_i2i"] = 3.2
    if pref.channel_priorities:
        for k, v in pref.channel_priorities.items():
            if k in ALL_CHANNELS:
                base_prios[k] = max(0.0, float(v))
    if pref.enabled_channels is not None:
        en_set = set(pref.enabled_channels)
        for k in ALL_CHANNELS:
            if k not in en_set:
                base_prios[k] = 0.0

    # Stage 1: Either full-market traversal baseline OR 6-channel dynamic-quota retrieval + backfill.
    rrf = np.zeros(n_stocks, dtype=np.float64)
    stock_channels: Dict[int, List[str]] = {}
    channel_picks: Dict[str, List[int]] = {c: [] for c in ALL_CHANNELS}
    channel_backfills: Dict[str, int] = {c: 0 for c in ALL_CHANNELS}
    quotas: Dict[str, int] = {c: 0 for c in ALL_CHANNELS}
    tail_backfill_count = 0

    if pref.bypass_recall_full_market:
        valid_all = np.where(eligible & np.isfinite(debiased_all))[0]
        if anchor_idx is not None:
            valid_all = valid_all[valid_all != anchor_idx]
        recalled_idx = valid_all.astype(np.int64)
        for s_idx in recalled_idx:
            stock_channels[int(s_idx)] = ["full_market_scan"]
    else:
        budget = min(int(pref.recall_budget), universe_size)
        quotas = _allocate_integer_quotas(base_prios, budget)

        # Pre-sort each channel's valid candidates descending.
        ch_ranked: Dict[str, List[int]] = {}
        for ch in ALL_CHANNELS:
            vec = channel_vectors[ch]
            v_idx = np.where(eligible & np.isfinite(vec))[0]
            if anchor_idx is not None:
                v_idx = v_idx[v_idx != anchor_idx]
            order = v_idx[np.argsort(-vec[v_idx])] if v_idx.size > 0 else np.array([], dtype=np.int64)
            ch_ranked[ch] = [int(x) for x in order]

        # Pass A: Fill primary quota per channel (preserving multi-channel source tags on overlap).
        k0 = 60.0
        global_pool: List[int] = []
        global_seen: set[int] = set()
        ch_cursor: Dict[str, int] = {c: 0 for c in ALL_CHANNELS}

        for ch in ALL_CHANNELS:
            q = quotas[ch]
            if q <= 0:
                continue
            ranked_list = ch_ranked[ch]
            take = ranked_list[:q]
            ch_cursor[ch] = len(take)
            for rank_pos, s_idx in enumerate(take, start=1):
                channel_picks[ch].append(s_idx)
                rrf[s_idx] += (1.0 + 0.15 * base_prios[ch]) / (k0 + rank_pos)
                stock_channels.setdefault(s_idx, []).append(ch)
                if s_idx not in global_seen:
                    global_seen.add(s_idx)
                    global_pool.append(s_idx)

        # Pass B: Dynamic shortfall & overlap backfill (when overlap shrinks unique pool < budget).
        if pref.use_dynamic_backfill and len(global_pool) < budget:
            active_chs = sorted([c for c in ALL_CHANNELS if quotas[c] > 0], key=lambda c: (-base_prios[c], c))
            progressed = True
            while len(global_pool) < budget and progressed:
                progressed = False
                for ch in active_chs:
                    if len(global_pool) >= budget:
                        break
                    ranked_list = ch_ranked[ch]
                    while ch_cursor[ch] < len(ranked_list):
                        cand = ranked_list[ch_cursor[ch]]
                        ch_cursor[ch] += 1
                        if cand not in global_seen:
                            global_seen.add(cand)
                            global_pool.append(cand)
                            channel_picks[ch].append(cand)
                            channel_backfills[ch] += 1
                            rrf[cand] += 1.0 / (k0 + ch_cursor[ch])
                            stock_channels.setdefault(cand, []).append(ch)
                            progressed = True
                            break

        # Pass C: Tail backfill from composite score if pool still under budget.
        if pref.use_dynamic_backfill and len(global_pool) < budget:
            for cand in ch_ranked["ch_factor_composite"]:
                if len(global_pool) >= budget:
                    break
                if cand not in global_seen:
                    global_seen.add(cand)
                    global_pool.append(cand)
                    tail_backfill_count += 1
                    stock_channels.setdefault(cand, []).append("tail_backfill")

        recalled_idx = np.array(global_pool, dtype=np.int64)

    if recalled_idx.size == 0:
        return RecommendationResult(
            as_of_date=as_of_str,
            style=pref.style,
            anchor_symbol=resolved_anchor,
            improve_dim=resolved_improve_dim,
            universe_size=universe_size,
            recall_pool_size=0,
            snapshot_id=snap_id,
            _diagnostics={
                "eligible": eligible,
                "raw_score_all": raw_score_all,
                "debiased_all": debiased_all,
                "crowding_pen": crowding_pen,
                "recalled_set": set(),
                "selected_global": [],
                "obs_panel": obs_panel,
                "last_t": last_t,
                "pref": frozen_pref,
                "pool": tuple(factors),
                "snapshot": snapshot,
                "neutralize": bool(neutralize),
                "lookback_days": int(lookback_days),
            },
        )

    # Fine ranking score blends grounded debiased score (+ CGIR boost if anchor is active).
    fine_norm = np.nan_to_num(debiased_all[recalled_idx], nan=0.0) / 100.0
    if anchor_idx is not None:
        cgir_sub = np.nan_to_num(cgir_scores[recalled_idx], nan=0.0)
        cand_scores = 0.45 * fine_norm + 0.55 * cgir_sub
    else:
        cand_scores = fine_norm

    # Stage 4: MMR Diversity Reranking using 60-day return correlation + industry cap.
    ret_win = obs_panel.fields["returns"][max(0, last_t - 59) : last_t + 1]
    corr_mat = _compute_return_corr_matrix(ret_win, recalled_idx)

    selected_local: List[int] = []
    selected_max_corrs: List[float] = []
    ind_counts: Dict[str, int] = {}
    lam = float(np.clip(pref.mmr_lambda, 0.1, 1.0)) if pref.use_mmr else 1.0
    target_k = min(int(pref.top_k), len(recalled_idx))

    while len(selected_local) < target_k:
        best_loc = -1
        best_mmr = -1e9
        best_max_c = 0.0
        for loc_i in range(len(recalled_idx)):
            if loc_i in selected_local:
                continue
            g_idx = int(recalled_idx[loc_i])
            ind = str(obs_panel.industries[g_idx])
            if ind_counts.get(ind, 0) >= pref.max_per_industry:
                continue
            max_c = float(np.max(np.abs(corr_mat[loc_i, selected_local]))) if selected_local else 0.0
            mmr_val = lam * float(cand_scores[loc_i]) - (1.0 - lam) * max_c
            if mmr_val > best_mmr:
                best_mmr = mmr_val
                best_loc = loc_i
                best_max_c = max_c
        if best_loc < 0:
            break
        selected_local.append(best_loc)
        selected_max_corrs.append(best_max_c)
        chosen_ind = str(obs_panel.industries[int(recalled_idx[best_loc])])
        ind_counts[chosen_ind] = ind_counts.get(chosen_ind, 0) + 1

    # Channel audit statistics (unique hits & final Top-K hits per channel).
    final_global_set = {int(recalled_idx[loc_i]) for loc_i in selected_local}
    channel_audits: List[ChannelAudit] = []
    for ch in ALL_CHANNELS:
        picks = set(channel_picks[ch])
        uniq = sum(1 for s in picks if len(set(stock_channels.get(s, []))) == 1 and ch in stock_channels.get(s, []))
        in_topk = sum(1 for s in picks if s in final_global_set)
        channel_audits.append(
            ChannelAudit(
                channel=ch,
                target_quota=quotas[ch],
                filled_count=len(picks),
                unique_to_channel=uniq,
                backfilled_count=channel_backfills[ch],
                in_final_topk=in_topk,
            )
        )

    # Optional Time-Machine reveal strictly AFTER ranking is locked.
    realized_all: Optional[np.ndarray] = None
    market_ret: Optional[float] = None
    if reveal_horizon > 0:
        entry_idx = as_of_idx + 1
        exit_idx = as_of_idx + 1 + int(reveal_horizon)
        if exit_idx < panel.n_days:
            adj_open = panel.fields["open"]
            e_p = adj_open[entry_idx]
            x_p = adj_open[exit_idx]
            with np.errstate(divide="ignore", invalid="ignore"):
                realized_all = np.where((e_p > 0.0) & (x_p > 0.0), x_p / e_p - 1.0, np.nan)
            m_mask = np.isfinite(realized_all) & eligible
            market_ret = float(np.mean(realized_all[m_mask])) if np.any(m_mask) else 0.0

    recs: List[RecommendedStock] = []
    sel_rets: List[float] = []
    for rank_i, (loc_i, max_c) in enumerate(zip(selected_local, selected_max_corrs), start=1):
        g_idx = int(recalled_idx[loc_i])
        per_f: List[Tuple[float, str]] = []
        for pf in factors:
            if abs(float(pf.weight)) <= 1e-12:
                continue
            p_val = factor_pct_map[pf.factor_id][g_idx]
            if np.isfinite(p_val):
                per_f.append((float(p_val), f"{pf.name}(分位 {p_val * 100.0:.0f}%)"))
        per_f.sort(key=lambda x: -x[0])
        reasons = tuple(txt for _, txt in per_f[:2])

        r_ret: Optional[float] = None
        r_exc: Optional[float] = None
        if realized_all is not None and market_ret is not None and np.isfinite(realized_all[g_idx]):
            r_ret = float(realized_all[g_idx])
            r_exc = r_ret - market_ret
            sel_rets.append(r_ret)

        recs.append(
            RecommendedStock(
                rank=rank_i,
                ts_code=str(obs_panel.symbols[g_idx]),
                name=str(obs_panel.names[g_idx]),
                industry=str(obs_panel.industries[g_idx]),
                close_price=float(obs_panel.fields["raw_close"][last_t, g_idx]),
                raw_score=float(raw_score_all[g_idx]),
                debiased_score=float(debiased_all[g_idx]),
                rrf_score=float(rrf[g_idx]),
                max_corr_to_selected=max_c,
                recall_channels=tuple(sorted(set(stock_channels.get(g_idx, [])))),
                top_reasons=reasons,
                cgir_score=None if anchor_idx is None or not np.isfinite(cgir_scores[g_idx]) else float(cgir_scores[g_idx]),
                cgir_sim_non_target=None if anchor_idx is None or not np.isfinite(cgir_sim[g_idx]) else float(cgir_sim[g_idx]),
                cgir_gain=None if anchor_idx is None or not np.isfinite(cgir_gain[g_idx]) else float(cgir_gain[g_idx]),
                realized_return=r_ret,
                realized_excess_vs_market=r_exc,
            )
        )

    if len(selected_local) >= 2:
        sub_c = np.abs(corr_mat[np.ix_(selected_local, selected_local)])
        tri = sub_c[np.triu_indices(len(selected_local), k=1)]
        avg_pair_corr = float(np.mean(tri)) if tri.size > 0 else 0.0
    else:
        avg_pair_corr = 0.0

    ndcg_k: Optional[float] = None
    hit_rate: Optional[float] = None
    port_ret: Optional[float] = None
    port_exc: Optional[float] = None
    if realized_all is not None and market_ret is not None and sel_rets:
        port_ret = float(np.mean(sel_rets))
        port_exc = port_ret - market_ret
        hit_rate = float(np.mean([1.0 if (r.realized_excess_vs_market or 0.0) > 0.0 else 0.0 for r in recs]))
        sel_global = np.array([int(recalled_idx[loc_i]) for loc_i in selected_local], dtype=np.int64)
        sel_excess = np.where(
            np.isfinite(realized_all[sel_global]),
            realized_all[sel_global] - market_ret,
            -1.0,
        )
        elig_mask = eligible & np.isfinite(realized_all)
        univ_excess = realized_all[elig_mask] - market_ret
        ndcg_k = _compute_ndcg_at_k(sel_excess, k=len(selected_local), universe_relevances=univ_excess)

    return RecommendationResult(
        as_of_date=as_of_str,
        style=pref.style,
        anchor_symbol=resolved_anchor,
        improve_dim=resolved_improve_dim,
        universe_size=universe_size,
        recall_pool_size=int(len(recalled_idx)),
        recommendations=recs,
        channel_audits=channel_audits,
        avg_pairwise_corr=avg_pair_corr,
        industry_diversity=len({r.industry for r in recs}),
        tail_backfill_count=tail_backfill_count,
        eval_horizon_days=reveal_horizon if realized_all is not None else 0,
        ndcg_at_k=ndcg_k,
        hit_rate_outperform_market=hit_rate,
        portfolio_return=port_ret,
        market_return=market_ret,
        portfolio_excess_return=port_exc,
        snapshot_id=snap_id,
        _diagnostics={
            "eligible": eligible,
            "raw_score_all": raw_score_all,
            "debiased_all": debiased_all,
            "crowding_pen": crowding_pen,
            "recalled_set": {int(x) for x in recalled_idx},
            "selected_global": [int(recalled_idx[loc_i]) for loc_i in selected_local],
            "obs_panel": obs_panel,
            "last_t": last_t,
            "pref": frozen_pref,
            "pool": tuple(factors),
            "snapshot": snapshot,
            "neutralize": bool(neutralize),
            "lookback_days": int(lookback_days),
        },
    )


def explain_why_not_recommended(
    panel: MarketPanel,
    rec_result: RecommendationResult,
    other_symbol: str,
) -> Dict[str, Any]:
    """Real recomputed counterfactual diagnosis: why was `other_symbol` NOT in Top-K?"""
    diag = rec_result._diagnostics
    obs_panel: MarketPanel = diag["obs_panel"]
    last_t: int = diag["last_t"]
    pref: UserPreference = diag["pref"]

    idx = obs_panel.symbol_index(other_symbol)
    ts_code = str(obs_panel.symbols[idx])
    name = str(obs_panel.names[idx])
    ind = str(obs_panel.industries[idx])

    top_codes = {r.ts_code: r.rank for r in rec_result.recommendations}
    if ts_code in top_codes:
        return {
            "ts_code": ts_code,
            "name": name,
            "already_recommended": True,
            "rank": top_codes[ts_code],
            "summary": f"{name}（{ts_code}）已在本次推荐榜单第 {top_codes[ts_code]} 名。",
        }

    reasons: List[str] = []
    st_obs = obs_panel.is_st_daily[last_t] if obs_panel.is_st_daily is not None else obs_panel.is_st
    if not bool(diag["eligible"][idx]):
        if bool(st_obs[idx]):
            reasons.append("触发 ST/退市风险过滤")
        if bool(obs_panel.is_suspended[last_t, idx]):
            reasons.append("当日停牌不可买入")
        if bool(obs_panel.is_limit_up[last_t, idx]):
            reasons.append("当日涨停一字板不可买入")
        if bool(obs_panel.is_new_listing[last_t, idx]):
            reasons.append("上市不足 60 天次新股过滤")
        if not reasons:
            reasons.append("不在用户指定的行业过滤范围内")

    raw_s = float(diag["raw_score_all"][idx]) if np.isfinite(diag["raw_score_all"][idx]) else 0.0
    deb_s = float(diag["debiased_all"][idx]) if np.isfinite(diag["debiased_all"][idx]) else 0.0
    crowd_p = float(diag["crowding_pen"][idx])
    in_recall = idx in diag["recalled_set"]
    cutoff = min((r.debiased_score for r in rec_result.recommendations), default=0.0)

    if not in_recall and not reasons:
        reasons.append(f"未进入 6 路动态召回候选池（拥挤度调整分 {deb_s:.1f} vs Top-{pref.top_k} 门槛 {cutoff:.1f}）")
    if crowd_p > 5.0:
        reasons.append(f"近期换手率过高触发交易拥挤度惩罚（扣减 {pref.effective_crowding_alpha * crowd_p:.1f} 分）")
    if deb_s < cutoff and in_recall:
        reasons.append(f"综合量化分 {deb_s:.1f} 低于入选末位门槛 {cutoff:.1f}（差 {cutoff - deb_s:.1f} 分）")

    # Check industry cap & correlation with already-selected names.
    ind_cnt = sum(1 for r in rec_result.recommendations if r.industry == ind)
    if ind_cnt >= pref.max_per_industry:
        reasons.append(f"所属行业「{ind}」已达单行业上限 {pref.max_per_industry} 只")

    sel_g = diag["selected_global"]
    max_corr = 0.0
    if sel_g:
        ret_win = obs_panel.fields["returns"][max(0, last_t - 59) : last_t + 1]
        cmat = _compute_return_corr_matrix(ret_win, np.array([idx] + sel_g, dtype=np.int64))
        max_corr = float(np.max(np.abs(cmat[0, 1:])))
        if in_recall and deb_s >= cutoff and max_corr >= 0.45:
            reasons.append(f"与已入选标的近 60 日收益最高相关性达 {max_corr:.3f}，在 MMR 多样性重排中被更低相关标的替代")

    return {
        "ts_code": ts_code,
        "name": name,
        "industry": ind,
        "already_recommended": False,
        "in_recall_pool": in_recall,
        "raw_score": round(raw_s, 2),
        "debiased_score": round(deb_s, 2),
        "topk_cutoff_score": round(cutoff, 2),
        "max_corr_to_topk": round(max_corr, 3),
        "reasons": reasons,
        "summary": f"{name}（{ts_code}，{ind}）未入选 Top-{pref.top_k}：" + "；".join(reasons) + "。",
    }


def counterfactual_reweight(
    panel: MarketPanel,
    base_result: RecommendationResult,
    *,
    new_style: str = "low_vol",
    new_improve_dim: Optional[str] = None,
    new_mmr_lambda: Optional[float] = None,
    pool: Optional[Sequence[PoolFactor]] = None,
    snapshot: Optional[Any] = None,
) -> Dict[str, Any]:
    """Real recomputed what-if counterfactual: genuinely re-run retrieval + scoring + MMR preserving all other settings."""
    if pool is not None and snapshot is not None:
        raise ValueError("Pass either `pool` or `snapshot`, not both.")
    diag = base_result._diagnostics
    old_pref: UserPreference = diag["pref"]
    new_pref = replace(
        old_pref,
        style=new_style,
        improve_dim=new_improve_dim if new_improve_dim is not None else old_pref.improve_dim,
        mmr_lambda=old_pref.mmr_lambda if new_mmr_lambda is None else float(new_mmr_lambda),
        channel_priorities=dict(old_pref.channel_priorities) if old_pref.channel_priorities is not None else None,
    )
    eff_snapshot = snapshot if snapshot is not None else (None if pool is not None else diag.get("snapshot"))
    eff_pool = pool if pool is not None else (None if eff_snapshot is not None else diag.get("pool"))
    new_res = recommend_stocks(
        panel,
        pool=eff_pool,
        snapshot=eff_snapshot,
        as_of_date=base_result.as_of_date,
        preference=new_pref,
        neutralize=bool(diag.get("neutralize", True)),
        reveal_horizon=base_result.eval_horizon_days,
        lookback_days=int(diag.get("lookback_days", 120)),
    )
    old_ranks = {r.ts_code: (r.rank, r.name) for r in base_result.recommendations}
    new_ranks = {r.ts_code: (r.rank, r.name) for r in new_res.recommendations}

    entered = [f"{nm}({code}, 新排名#{rk})" for code, (rk, nm) in new_ranks.items() if code not in old_ranks]
    dropped = [f"{nm}({code}, 原排名#{rk})" for code, (rk, nm) in old_ranks.items() if code not in new_ranks]
    retained = [
        f"{nm}({code}: #{old_ranks[code][0]}->#{rk})"
        for code, (rk, nm) in new_ranks.items()
        if code in old_ranks
    ]
    return {
        "old_style": base_result.style,
        "new_style": new_style,
        "old_avg_corr": round(base_result.avg_pairwise_corr, 4),
        "new_avg_corr": round(new_res.avg_pairwise_corr, 4),
        "entered": entered,
        "dropped": dropped,
        "retained": retained,
        "new_result": new_res.to_dict(),
        "summary": (
            f"将偏好切换为「{new_style}」真实重算后：新进入 {len(entered)} 只（{', '.join(entered) or '无'}），"
            f"移出 {len(dropped)} 只（{', '.join(dropped) or '无'}），保留 {len(retained)} 只，"
            f"组合平均相关性由 {base_result.avg_pairwise_corr:.3f} 变为 {new_res.avg_pairwise_corr:.3f}。"
        ),
    }


def counterfactual_ablate_factor(
    panel: MarketPanel,
    *,
    factor_id: str,
    symbol: Optional[str] = None,
    preference: Optional[UserPreference] = None,
    snapshot: Optional[Any] = None,
    pool: Optional[Sequence[PoolFactor]] = None,
    as_of_date: Optional[str] = None,
    neutralize: bool = True,
    lookback_days: int = 120,
    reveal_horizon: int = 0,
) -> Dict[str, Any]:
    """Strict single-variable leave-one-factor-out counterfactual on a fixed snapshot/pool and frozen preferences.

    Holds `as_of_date`, `UserPreference`, resolved CGIR `improve_dim`, channel controls, MMR lambda,
    and all remaining factor weights strictly constant while removing ONLY `factor_id`.
    """
    if pool is not None and snapshot is not None:
        raise ValueError("Pass either `pool` or `snapshot`, not both.")
    if snapshot is not None:
        eff_date = resolve_snapshot_date(panel, snapshot, as_of_date)
        full_pool = tuple(snapshot.factors)
        snap_id: Optional[str] = str(snapshot.snapshot_id)
    else:
        full_pool = tuple(pool) if pool is not None else tuple(default_starter_pool())
        eff_date = str(panel.dates[panel.date_index(as_of_date)])
        snap_id = None

    matches = [f for f in full_pool if f.factor_id == factor_id]
    if len(matches) != 1:
        raise ValueError(f"Factor {factor_id!r} is not uniquely present in the active pool at {eff_date}.")
    target_pf = matches[0]
    without_pool = tuple(f for f in full_pool if f.factor_id != factor_id)

    pref = preference or UserPreference()
    full_rec = recommend_stocks(
        panel,
        pool=full_pool,
        as_of_date=eff_date,
        preference=pref,
        neutralize=neutralize,
        reveal_horizon=reveal_horizon,
        lookback_days=lookback_days,
    )
    full_card = (
        score_stock(
            panel,
            symbol,
            pool=full_pool,
            as_of_date=eff_date,
            neutralize=neutralize,
            reveal_horizon=reveal_horizon,
            lookback_days=lookback_days,
        )
        if symbol
        else None
    )

    # Freeze exact preference INCLUDING resolved CGIR improve_dim so removing a factor never silently retargets CGIR!
    frozen_pref = replace(
        pref,
        improve_dim=full_rec.improve_dim,
        channel_priorities=dict(pref.channel_priorities) if pref.channel_priorities is not None else None,
    )

    if abs(float(target_pf.weight)) <= 1e-12:
        score_block = None
        if full_card is not None:
            score_block = {
                "ts_code": full_card.ts_code,
                "name": full_card.name,
                "full": float(full_card.score),
                "without": float(full_card.score),
                "delta_points": 0.0,
                "insufficient_evidence": full_card.n_factors_active == 0,
            }
        retained_list = [
            {"ts_code": r.ts_code, "name": r.name, "rank_full": r.rank, "rank_without": r.rank, "rank_gain": 0}
            for r in full_rec.recommendations
        ]
        return {
            "status": "inactive",
            "factor_id": target_pf.factor_id,
            "factor_name": target_pf.name,
            "factor_weight": 0.0,
            "snapshot_id": snap_id,
            "as_of_date": eff_date,
            "cgir_target_eliminated": False,
            "score": score_block,
            "recommendation": {
                "style": frozen_pref.style,
                "top_k": frozen_pref.top_k,
                "anchor_symbol": full_rec.anchor_symbol,
                "improve_dim": full_rec.improve_dim,
                "entered_with_factor": [],
                "dropped_with_factor": [],
                "retained": retained_list,
                "overlap_at_k": 1.0 if full_rec.recommendations else 1.0,
                "avg_corr_full": round(full_rec.avg_pairwise_corr, 4),
                "avg_corr_without": round(full_rec.avg_pairwise_corr, 4),
            },
            "summary": f"因子 {target_pf.name}（{target_pf.factor_id}）在 {eff_date} 权重为 0（未激活），移除后评分与推荐列表无变化。",
        }

    remaining_active = [f for f in without_pool if abs(float(f.weight)) > 1e-12]
    if not remaining_active:
        raise ValueError(f"Cannot ablate {factor_id!r}: it is the final active factor in the pool.")

    remaining_cats = {f.category for f in remaining_active}
    cgir_target_eliminated = bool(
        full_rec.anchor_symbol is not None
        and full_rec.improve_dim is not None
        and full_rec.improve_dim not in remaining_cats
    )

    without_rec = recommend_stocks(
        panel,
        pool=without_pool,
        as_of_date=eff_date,
        preference=frozen_pref,
        neutralize=neutralize,
        reveal_horizon=reveal_horizon,
        lookback_days=lookback_days,
    )
    without_card = (
        score_stock(
            panel,
            symbol,
            pool=without_pool,
            as_of_date=eff_date,
            neutralize=neutralize,
            reveal_horizon=reveal_horizon,
            lookback_days=lookback_days,
        )
        if symbol
        else None
    )

    score_block = None
    if full_card is not None and without_card is not None:
        insufficient = (full_card.n_factors_active == 0) or (without_card.n_factors_active == 0)
        delta_pts = None if insufficient else float(full_card.score - without_card.score)
        score_block = {
            "ts_code": full_card.ts_code,
            "name": full_card.name,
            "full": float(full_card.score),
            "without": None if without_card.n_factors_active == 0 else float(without_card.score),
            "delta_points": None if delta_pts is None else round(delta_pts, 6),
            "n_active_full": full_card.n_factors_active,
            "n_active_without": without_card.n_factors_active,
            "insufficient_evidence": insufficient,
        }

    full_ranks = {r.ts_code: (r.rank, r.name) for r in full_rec.recommendations}
    wo_ranks = {r.ts_code: (r.rank, r.name) for r in without_rec.recommendations}

    # Sign convention: "entered_with_factor" = stocks present WITH the factor that drop out WITHOUT it.
    entered_with = [
        {"ts_code": code, "name": nm, "rank_full": rk}
        for code, (rk, nm) in full_ranks.items()
        if code not in wo_ranks
    ]
    dropped_with = [
        {"ts_code": code, "name": nm, "rank_without": rk}
        for code, (rk, nm) in wo_ranks.items()
        if code not in full_ranks
    ]
    retained = [
        {
            "ts_code": code,
            "name": nm,
            "rank_full": rk,
            "rank_without": wo_ranks[code][0],
            "rank_gain": int(wo_ranks[code][0] - rk),  # positive => higher rank WITH the factor
        }
        for code, (rk, nm) in full_ranks.items()
        if code in wo_ranks
    ]
    denom_k = max(len(full_ranks), len(wo_ranks), 1)
    overlap = len(retained) / float(denom_k) if (full_ranks or wo_ranks) else 1.0

    reveal_delta = None
    if (
        reveal_horizon > 0
        and full_rec.portfolio_excess_return is not None
        and without_rec.portfolio_excess_return is not None
    ):
        reveal_delta = {
            "horizon_days": int(reveal_horizon),
            "full_excess_pct": round(full_rec.portfolio_excess_return * 100.0, 2),
            "without_excess_pct": round(without_rec.portfolio_excess_return * 100.0, 2),
            "delta_excess_pct": round((full_rec.portfolio_excess_return - without_rec.portfolio_excess_return) * 100.0, 2),
        }

    score_msg = ""
    if score_block is not None:
        if score_block["insufficient_evidence"]:
            score_msg = f"个股 {score_block['name']} 移除该因子后缺少有效暴露；"
        else:
            score_msg = (
                f"个股 {score_block['name']}（{score_block['ts_code']}）评分 "
                f"{score_block['without']:.2f} → {score_block['full']:.2f}"
                f"（边际贡献 {score_block['delta_points']:+.2f} 分）；"
            )
    summary = (
        f"单因子剥离反事实（{target_pf.name} / {target_pf.factor_id}，权重 {target_pf.weight:+.3f}，日期 {eff_date}）："
        f"{score_msg}"
        f"Top-{frozen_pref.top_k} 重合度 {overlap * 100.0:.0f}%（因该因子新入选 {len(entered_with)} 只、替代移出 {len(dropped_with)} 只，保留 {len(retained)} 只）。"
    )
    return {
        "status": "ok",
        "factor_id": target_pf.factor_id,
        "factor_name": target_pf.name,
        "factor_weight": round(float(target_pf.weight), 4),
        "snapshot_id": snap_id,
        "as_of_date": eff_date,
        "cgir_target_eliminated": cgir_target_eliminated,
        "score": score_block,
        "recommendation": {
            "style": frozen_pref.style,
            "top_k": frozen_pref.top_k,
            "anchor_symbol": full_rec.anchor_symbol,
            "improve_dim": full_rec.improve_dim,
            "entered_with_factor": entered_with,
            "dropped_with_factor": dropped_with,
            "retained": retained,
            "overlap_at_k": round(overlap, 4),
            "avg_corr_full": round(full_rec.avg_pairwise_corr, 4),
            "avg_corr_without": round(without_rec.avg_pairwise_corr, 4),
        },
        "reveal": reveal_delta,
        "summary": summary,
    }


def evaluate_pit_pool_ablation_long_only(
    panel: MarketPanel,
    store: Any,
    *,
    factor_id: str,
    oos_start_idx: int,
    oos_end_idx: Optional[int] = None,
    bt_cfg: Optional[BacktestConfig] = None,
    window: int = 60,
    min_obs: int = 20,
    shrinkage: float = 20.0,
    include_starters: bool = True,
    evaluation_key: Optional[str] = None,
    neutralize: bool = True,
) -> Dict[str, Any]:
    """Strictly walk-forward PIT Long-Only portfolio attribution comparing Snapshot(D) with vs without `factor_id`.

    For every OOS trading date `D`, queries `store.get_pool_snapshot(D)` (never applying final weights
    retrospectively!), builds causal cross-sectional rank composites, and runs identical buffered
    swing Long-Only backtests via `backtest_factor_matrix` (without double neutralization).
    """
    end_idx = panel.n_days if oos_end_idx is None else min(int(oos_end_idx), panel.n_days)
    if oos_start_idx < 0 or end_idx - oos_start_idx < 6:
        raise ValueError(f"Invalid OOS window [{oos_start_idx}, {end_idx}) for panel n_days={panel.n_days}.")

    lo_cfg = bt_cfg or BacktestConfig(
        execution_delay=1,
        rebalance_period=5,
        hold_buffer_ratio=0.5,
        top_k_long_only=20,
        commission_buy_bps=5.0,
        commission_sell_bps=15.0,
        neutralize_industry_and_cap=False,
    )
    # Component signals are already neutralized per-day before compositing; never double-neutralize!
    exec_cfg = replace(lo_cfg, neutralize_industry_and_cap=False, eval_start_idx=0)

    # Pre-collect snapshots for each OOS date D strictly <= D.
    oos_dates = [str(panel.dates[d]) for d in range(oos_start_idx, end_idx)]
    snapshots = [
        store.get_pool_snapshot(
            d,
            window=window,
            min_obs=min_obs,
            shrinkage=shrinkage,
            include_starters=include_starters,
            evaluation_key=evaluation_key,
        )
        for d in oos_dates
    ]

    # Validate factor_id exists either in OOS snapshots, starters, or ledger (reject completely unknown IDs).
    known_ids = {pf.factor_id for snap in snapshots for pf in snap.factors}
    if factor_id not in known_ids:
        exists_in_store = (
            store.conn.execute("SELECT 1 FROM factors WHERE factor_id = ?", (factor_id,)).fetchone() is not None
            if hasattr(store, "conn")
            else False
        )
        if not exists_in_store:
            raise ValueError(f"Unknown factor_id {factor_id!r}: not found in OOS snapshots or ledger.")

    # Evaluate ONLY active expressions on causal prefix [0 : end_idx) (skip inactive zero-weight factors).
    prefix_panel = panel.slice_by_indices(0, end_idx)
    uniq_exprs = sorted(
        {pf.expression for snap in snapshots for pf in snap.factors if abs(float(pf.weight)) > 1e-12}
    )
    expr_mats = {expr: evaluate_expression(expr, prefix_panel) for expr in uniq_exprs}

    n_oos = end_idx - oos_start_idx
    n_stocks = panel.n_stocks
    full_comp = np.full((n_oos, n_stocks), np.nan, dtype=np.float64)
    wo_comp = np.full((n_oos, n_stocks), np.nan, dtype=np.float64)
    log_mv = prefix_panel.fields.get("log_mv")
    active_by_day = np.zeros(n_oos, dtype=bool)

    for rel_t, snap in enumerate(snapshots):
        abs_t = oos_start_idx + rel_t
        st_day = prefix_panel.is_st_daily[abs_t] if prefix_panel.is_st_daily is not None else prefix_panel.is_st
        um = (~prefix_panel.is_suspended[abs_t]) & (~st_day) & (~prefix_panel.is_new_listing[abs_t])

        num_f = np.zeros(n_stocks, dtype=np.float64)
        den_f = np.zeros(n_stocks, dtype=np.float64)
        num_w = np.zeros(n_stocks, dtype=np.float64)
        den_w = np.zeros(n_stocks, dtype=np.float64)
        active_today = False

        for pf in snap.factors:
            abs_w = abs(float(pf.weight))
            if abs_w <= 1e-12:
                continue
            raw_row = expr_mats[pf.expression][abs_t : abs_t + 1]
            if neutralize:
                masked_in = np.where(um[None, :], raw_row, np.nan)
                day_vec = neutralize_cross_section(
                    masked_in,
                    prefix_panel.industries,
                    None if log_mv is None else log_mv[abs_t : abs_t + 1],
                )[0]
            else:
                day_vec = np.where(um, raw_row[0], np.nan)
            pct = pd.Series(day_vec).rank(pct=True, method="average").to_numpy(dtype=np.float64)
            signed_pct = (pct - 0.5) if pf.weight >= 0.0 else (0.5 - pct)
            ok = np.isfinite(signed_pct)
            num_f = np.where(ok, num_f + abs_w * signed_pct, num_f)
            den_f = np.where(ok, den_f + abs_w, den_f)
            if pf.factor_id == factor_id:
                active_today = bool(np.any(ok))
            else:
                num_w = np.where(ok, num_w + abs_w * signed_pct, num_w)
                den_w = np.where(ok, den_w + abs_w, den_w)

        active_by_day[rel_t] = active_today
        with np.errstate(divide="ignore", invalid="ignore"):
            full_comp[rel_t] = np.where(den_f > 0.0, num_f / den_f, np.nan)
            wo_comp[rel_t] = np.where(den_w > 0.0, num_w / den_w, np.nan)

    oos_panel = panel.slice_by_indices(oos_start_idx, end_idx)
    bt_full = backtest_factor_matrix(full_comp, oos_panel, expression=f"<pit_full:{factor_id}>", config=exec_cfg)
    bt_wo = backtest_factor_matrix(wo_comp, oos_panel, expression=f"<pit_without:{factor_id}>", config=exec_cfg)
    # Count active days strictly over realizable signal dates `[0 : bt_full.n_days)` (never terminal unrealizable rows!).
    n_days_active = int(np.sum(active_by_day[: bt_full.n_days]))

    def _lo_summary(bt: Any) -> Dict[str, float]:
        assert bt.long_only_daily_returns is not None
        r = np.nan_to_num(bt.long_only_daily_returns, nan=0.0)
        std = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
        lo_sh = float(np.mean(r) / std * np.sqrt(exec_cfg.annualization_days)) if std > 1e-12 else 0.0
        return {
            "ann_return_pct": round(float(bt.long_only_ann_return) * 100.0, 2),
            "sharpe": round(lo_sh, 3),
            "excess_ann_return_pct": round(float(bt.excess_ann_return) * 100.0, 2),
            "excess_sharpe": round(float(bt.excess_sharpe), 3),
            "mdd_pct": round(abs(float(bt.long_only_max_drawdown)) * 100.0, 2),
            "turnover": round(float(bt.long_only_avg_daily_turnover), 4),
            "blocked_buys": int(bt.blocked_buys),
            "blocked_sells": int(bt.blocked_sells),
        }

    f_m = _lo_summary(bt_full)
    w_m = _lo_summary(bt_wo)
    return {
        "factor_id": factor_id,
        "oos_window": [oos_dates[0], oos_dates[-1]],
        "n_oos_days": int(bt_full.n_days),
        "n_days_factor_active": int(n_days_active),
        "rebalance_period": int(exec_cfg.rebalance_period),
        "hold_buffer_ratio": float(exec_cfg.hold_buffer_ratio),
        "full": f_m,
        "without": w_m,
        "delta": {
            "ann_return_pct": round(f_m["ann_return_pct"] - w_m["ann_return_pct"], 2),
            "sharpe": round(f_m["sharpe"] - w_m["sharpe"], 3),
            "excess_ann_return_pct": round(f_m["excess_ann_return_pct"] - w_m["excess_ann_return_pct"], 2),
            "excess_sharpe": round(f_m["excess_sharpe"] - w_m["excess_sharpe"], 3),
            # Positive mdd delta means higher drawdown with the factor; negative means drawdown reduction.
            "mdd_pct": round(f_m["mdd_pct"] - w_m["mdd_pct"], 2),
            "turnover": round(f_m["turnover"] - w_m["turnover"], 4),
        },
    }
