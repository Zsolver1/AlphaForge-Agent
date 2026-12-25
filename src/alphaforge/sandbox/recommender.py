"""RecSys-style active A-share stock recommender: Multi-Channel Retrieval -> Debiasing -> Scoring -> MMR Rerank."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.backtester import neutralize_cross_section
from alphaforge.sandbox.dsl import evaluate_expression
from alphaforge.sandbox.panel import MarketPanel
from alphaforge.sandbox.scorer import PoolFactor, default_starter_pool


@dataclass(frozen=True)
class UserPreference:
    """User intent profile routing retrieval channel weights and hard risk filters."""

    style: str = "balanced"  # balanced | defensive_value | short_reversal | low_vol | momentum
    preferred_industries: Tuple[str, ...] = ()
    excluded_industries: Tuple[str, ...] = ()
    max_per_industry: int = 2
    mmr_lambda: float = 0.72  # Higher => favor score, lower => favor low return correlation diversity
    crowding_debias_alpha: float = 0.15  # RecSys LogQ-inspired turnover/crowding penalty
    top_k: int = 5


STYLE_CATEGORY_BOOSTS: Dict[str, Dict[str, float]] = {
    "balanced": {},
    "defensive_value": {"value": 1.8, "volatility": 1.5, "liquidity": 1.2},
    "short_reversal": {"reversal": 2.0, "price_volume": 1.5, "liquidity": 1.2},
    "low_vol": {"volatility": 2.2, "value": 1.4},
    "momentum": {"price_volume": 1.8, "momentum": 2.0},
}


@dataclass(frozen=True)
class RecommendedStock:
    rank: int
    ts_code: str
    name: str
    industry: str
    close_price: float
    raw_score: float  # 0-100 grounded factor pool score
    debiased_score: float  # Score after crowding/popularity debiasing
    rrf_score: float  # Multi-channel retrieval RRF score
    max_corr_to_selected: float  # Max 60d return correlation against higher-ranked picks
    recall_channels: Tuple[str, ...]
    top_reasons: Tuple[str, ...]
    realized_return: Optional[float] = None
    realized_excess_vs_market: Optional[float] = None


@dataclass
class RecommendationResult:
    as_of_date: str
    style: str
    universe_size: int
    recall_pool_size: int
    recommendations: List[RecommendedStock] = field(default_factory=list)
    avg_pairwise_corr: float = 0.0
    industry_diversity: int = 0
    # Optional Time-Machine RecSys + Quant validation metrics
    eval_horizon_days: int = 0
    ndcg_at_k: Optional[float] = None
    hit_rate_outperform_market: Optional[float] = None
    portfolio_return: Optional[float] = None
    market_return: Optional[float] = None
    portfolio_excess_return: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of_date": self.as_of_date,
            "style": self.style,
            "universe_size": self.universe_size,
            "recall_pool_size": self.recall_pool_size,
            "avg_pairwise_corr": round(self.avg_pairwise_corr, 4),
            "industry_diversity": self.industry_diversity,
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


def _compute_return_corr_matrix(returns_win: np.ndarray, cand_indices: np.ndarray) -> np.ndarray:
    """Compute pairwise Pearson return correlation among recalled candidates over recent lookback."""
    sub = returns_win[:, cand_indices]
    df = pd.DataFrame(sub)
    corr = df.corr(min_periods=10).to_numpy(dtype=np.float64)
    corr = np.where(np.isfinite(corr), corr, 0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def _compute_ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Normalized DCG@K using positive excess-return gains (standard RecSys ranking quality metric)."""
    gains = np.maximum(relevances[:k], 0.0)
    discounts = np.log2(np.arange(2, len(gains) + 2, dtype=np.float64))
    dcg = float(np.sum(gains / discounts))
    ideal_gains = np.sort(np.maximum(relevances, 0.0))[::-1][:k]
    idcg = float(np.sum(ideal_gains / np.log2(np.arange(2, len(ideal_gains) + 2, dtype=np.float64))))
    if idcg <= 1e-12:
        return 0.0
    return dcg / idcg


def recommend_stocks(
    panel: MarketPanel,
    *,
    pool: Optional[Sequence[PoolFactor]] = None,
    as_of_date: Optional[str] = None,
    preference: Optional[UserPreference] = None,
    recall_per_channel: int = 40,
    recall_pool_cap: int = 100,
    neutralize: bool = True,
    reveal_horizon: int = 0,
    lookback_days: int = 120,
) -> RecommendationResult:
    """Actively recommend Top-K A-share stocks using a 4-stage RecSys funnel (zero lookahead).

    Stage 1 (Multi-Channel Retrieval + RRF): Each factor category recalls top candidates; merged via RRF.
    Stage 2 (Crowding/Popularity Debiasing): Penalizes over-crowded high-turnover stocks (LogQ analogue).
    Stage 3 (Grounded Fine Ranking): Weighted composite score from the verified orthogonal factor pool.
    Stage 4 (MMR Diversity Reranking): Balances score against 60-day return correlation & industry cap.
    """
    pref = preference or UserPreference()
    factors = list(pool) if pool is not None else default_starter_pool()
    if not factors:
        raise ValueError("Factor pool cannot be empty.")

    as_of_idx = panel.date_index(as_of_date)
    as_of_str = str(panel.dates[as_of_idx])
    start_idx = max(0, as_of_idx - max(lookback_days, 65))
    obs_panel = panel.slice_by_indices(start_idx, as_of_idx + 1)
    last_t = obs_panel.n_days - 1
    n_stocks = obs_panel.n_stocks

    # Hard tradability & user industry filter (only buyable stocks enter active recommendations).
    eligible = obs_panel.tradable_buy[last_t].copy()
    if pref.preferred_industries:
        pref_set = set(pref.preferred_industries)
        eligible &= np.array([str(ind) in pref_set for ind in obs_panel.industries], dtype=bool)
    if pref.excluded_industries:
        excl_set = set(pref.excluded_industries)
        eligible &= np.array([str(ind) not in excl_set for ind in obs_panel.industries], dtype=bool)

    universe_size = int(np.sum(eligible))
    if universe_size == 0:
        return RecommendationResult(
            as_of_date=as_of_str,
            style=pref.style,
            universe_size=0,
            recall_pool_size=0,
        )

    style_boost = STYLE_CATEGORY_BOOSTS.get(pref.style, {})
    log_mv = obs_panel.fields.get("log_mv")

    # Compute per-factor cross-sectional percentiles & per-category retrieval channels.
    weight_sum = np.zeros(n_stocks, dtype=np.float64)
    weighted_pct = np.zeros(n_stocks, dtype=np.float64)
    factor_pct_map: Dict[str, np.ndarray] = {}
    channel_scores: Dict[str, np.ndarray] = {}
    channel_weights: Dict[str, np.ndarray] = {}

    for pf in factors:
        mat = evaluate_expression(pf.expression, obs_panel)
        if neutralize:
            day_vec = neutralize_cross_section(
                mat[last_t : last_t + 1],
                obs_panel.industries,
                None if log_mv is None else log_mv[last_t : last_t + 1],
            )[0]
        else:
            day_vec = mat[last_t]

        masked = np.where(eligible, day_vec, np.nan)
        pct = pd.Series(masked).rank(pct=True, method="average").to_numpy(dtype=np.float64)
        signed_pct = pct if pf.weight >= 0.0 else (1.0 - pct)
        valid_i = np.isfinite(signed_pct)

        boost = float(style_boost.get(pf.category, 1.0))
        eff_w = abs(float(pf.weight)) * boost
        weighted_pct = np.where(valid_i, weighted_pct + eff_w * signed_pct, weighted_pct)
        weight_sum = np.where(valid_i, weight_sum + eff_w, weight_sum)
        factor_pct_map[pf.factor_id] = signed_pct

        cat = pf.category
        if cat not in channel_scores:
            channel_scores[cat] = np.zeros(n_stocks, dtype=np.float64)
            channel_weights[cat] = np.zeros(n_stocks, dtype=np.float64)
        channel_scores[cat] = np.where(valid_i, channel_scores[cat] + eff_w * signed_pct, channel_scores[cat])
        channel_weights[cat] = np.where(valid_i, channel_weights[cat] + eff_w, channel_weights[cat])

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_score_all = np.where(weight_sum > 0.0, (weighted_pct / weight_sum) * 100.0, np.nan)

    # Stage 1: Multi-channel retrieval + Reciprocal Rank Fusion (RRF, k0=60).
    rrf = np.zeros(n_stocks, dtype=np.float64)
    stock_channels: Dict[int, List[str]] = {}
    k0 = 60.0
    for cat, ch_num in channel_scores.items():
        ch_den = channel_weights[cat]
        with np.errstate(divide="ignore", invalid="ignore"):
            ch_val = np.where((ch_den > 0.0) & eligible, ch_num / ch_den, np.nan)
        valid_idx = np.where(np.isfinite(ch_val))[0]
        if valid_idx.size == 0:
            continue
        order = valid_idx[np.argsort(-ch_val[valid_idx])]
        top_ch = order[: min(recall_per_channel, len(order))]
        for rank_pos, s_idx in enumerate(top_ch, start=1):
            rrf[s_idx] += 1.0 / (k0 + rank_pos)
            stock_channels.setdefault(int(s_idx), []).append(cat)

    recalled_idx = np.array(sorted(stock_channels.keys()), dtype=np.int64)
    if recalled_idx.size == 0:
        return RecommendationResult(
            as_of_date=as_of_str,
            style=pref.style,
            universe_size=universe_size,
            recall_pool_size=0,
        )

    # Cap recall pool by RRF + fine score blend.
    if recalled_idx.size > recall_pool_cap:
        order_pool = np.argsort(-(rrf[recalled_idx] * 100.0 + np.nan_to_num(raw_score_all[recalled_idx], nan=0.0)))
        recalled_idx = recalled_idx[order_pool[:recall_pool_cap]]

    # Stage 2: Crowding / Popularity Debiasing (RecSys LogQ analogue using recent turnover percentile).
    turn_mat = obs_panel.fields.get("turnover")
    if turn_mat is not None:
        sub_turn = turn_mat[max(0, last_t - 4) : last_t + 1]
        has_turn = np.any(np.isfinite(sub_turn), axis=0)
        recent_turn = np.full(n_stocks, np.nan, dtype=np.float64)
        if np.any(has_turn):
            with np.errstate(invalid="ignore"):
                recent_turn[has_turn] = np.nanmean(sub_turn[:, has_turn], axis=0)
        turn_pct = pd.Series(np.where(eligible, recent_turn, np.nan)).rank(pct=True).to_numpy(dtype=np.float64)
        crowding_pen = np.where(np.isfinite(turn_pct), np.maximum(0.0, turn_pct - 0.70) * 100.0, 0.0)
    else:
        crowding_pen = np.zeros(n_stocks, dtype=np.float64)

    debiased_all = np.clip(
        raw_score_all - float(pref.crowding_debias_alpha) * crowding_pen,
        0.0,
        100.0,
    )

    # Stage 4: MMR Diversity Reranking using 60-day return correlation + industry cap.
    ret_win = obs_panel.fields["returns"][max(0, last_t - 59) : last_t + 1]
    corr_mat = _compute_return_corr_matrix(ret_win, recalled_idx)

    selected_local: List[int] = []
    selected_max_corrs: List[float] = []
    ind_counts: Dict[str, int] = {}
    lam = float(np.clip(pref.mmr_lambda, 0.1, 1.0))

    cand_scores = np.nan_to_num(debiased_all[recalled_idx], nan=0.0) / 100.0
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
            max_c = (
                float(np.max(np.abs(corr_mat[loc_i, selected_local])))
                if selected_local
                else 0.0
            )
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

    # Optional Time-Machine evaluation (both RecSys NDCG@K and Quant Excess Return!).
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
        # Build top-2 factor reasons for this stock.
        per_f: List[Tuple[float, str]] = []
        for pf in factors:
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
                realized_return=r_ret,
                realized_excess_vs_market=r_exc,
            )
        )

    # Portfolio diversity summary.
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
        # NDCG@K computed over the entire recalled candidate pool ranked by chosen top-K first.
        pool_excess = np.where(
            np.isfinite(realized_all[recalled_idx]),
            realized_all[recalled_idx] - market_ret,
            -1.0,
        )
        rest_locs = [i for i in range(len(recalled_idx)) if i not in selected_local]
        ranked_locs = selected_local + sorted(rest_locs, key=lambda i: -float(cand_scores[i]))
        ndcg_k = _compute_ndcg_at_k(pool_excess[ranked_locs], k=len(selected_local))

    return RecommendationResult(
        as_of_date=as_of_str,
        style=pref.style,
        universe_size=universe_size,
        recall_pool_size=int(len(recalled_idx)),
        recommendations=recs,
        avg_pairwise_corr=avg_pair_corr,
        industry_diversity=len({r.industry for r in recs}),
        eval_horizon_days=reveal_horizon if realized_all is not None else 0,
        ndcg_at_k=ndcg_k,
        hit_rate_outperform_market=hit_rate,
        portfolio_return=port_ret,
        market_return=market_ret,
        portfolio_excess_return=port_exc,
    )
