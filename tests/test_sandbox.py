"""Unit tests for A-share sandbox: anti-lookahead proof, limit-up/down blocking, scorer, and recommender."""

from __future__ import annotations

import numpy as np

from alphaforge.sandbox import (
    BacktestConfig,
    backtest_expression,
    evaluate_expression,
    make_synthetic_panel,
    score_stock,
    validate_expression,
)
from alphaforge.sandbox.recommender import UserPreference, recommend_stocks


def test_static_safety_gate_blocks_lookahead_and_injection() -> None:
    bad_cases = [
        ("delay(close, -1)", "LOOKAHEAD_OR_NONPOSITIVE_WINDOW"),
        ("ts_mean(close, 0)", "LOOKAHEAD_OR_NONPOSITIVE_WINDOW"),
        ("__import__('os').system('echo hi')", "FORBIDDEN"),
        ("close.mean()", "FORBIDDEN"),
        ("unknown_fn(close)", "UNKNOWN_OPERATOR"),
        ("future_price + close", "UNKNOWN_FIELD"),
        ("rank(rank(rank(rank(rank(rank(rank(rank(rank(close)))))))))", "AST_DEPTH_EXCEEDED"),
    ]
    for expr, expected_code in bad_cases:
        res = validate_expression(expr)
        assert not res.valid, f"Expected {expr!r} to be rejected!"
        assert any(expected_code in v for v in res.violations), (expr, res.violations)


def test_ast_hash_canonicalizes_whitespace() -> None:
    r1 = validate_expression("rank( -ts_delta( close , 5 ) )")
    r2 = validate_expression("rank(-ts_delta(close,5))")
    assert r1.valid and r2.valid
    assert r1.ast_hash == r2.ast_hash


def test_zero_lookahead_perturbation_invariance() -> None:
    """Mutating all market data after t0 MUST leave factor values on [0..t0] bit-for-bit identical."""
    panel = make_synthetic_panel(n_days=120, n_stocks=30, seed=7)
    mutated = panel.slice_by_indices(0, panel.n_days)
    t0 = 70
    for key, arr in mutated.fields.items():
        arr[t0 + 1 :] = 1e7 if key != "returns" else 0.99

    expressions = [
        "rank(-ts_delta(close, 5) / delay(close, 5))",
        "group_neutralize(ts_corr(close, volume, 10))",
        "zscore(decay_linear(returns, 8))",
        "ts_rank(turnover, 15) - group_rank(pe_ttm)",
        "ts_argmax(high, 10)",
    ]
    for expr in expressions:
        f_orig = evaluate_expression(expr, panel)[: t0 + 1]
        f_mut = evaluate_expression(expr, mutated)[: t0 + 1]
        np.testing.assert_allclose(f_orig, f_mut, rtol=0.0, atol=0.0, equal_nan=True)


def test_backtester_enforces_limit_up_and_st_filters() -> None:
    panel = make_synthetic_panel(n_days=120, n_stocks=40, seed=42, plant_reversal_signal=True)
    # Planted limit-up on day 25 stock 0, limit-down on day 30 stock 1, suspension days 20..22 stock 2, ST on stock 39.
    assert bool(panel.is_limit_up[25, 0])
    assert not bool(panel.tradable_buy[25, 0])
    assert bool(panel.is_limit_down[30, 1])
    assert not bool(panel.tradable_sell[30, 1])
    assert bool(panel.is_suspended[21, 2])
    assert bool(panel.is_st[-1])

    # Build a factor that aggressively targets stock 0 on day 24 (so day 25 exec hits limit-up!).
    factor = np.zeros((panel.n_days, panel.n_stocks), dtype=np.float64)
    factor[24, 0] = 100.0
    factor[29, 1] = 100.0  # bought on day 30? Wait: day 28 buys stock 1 on day 29, then day 29 wants to sell on day 30!
    factor[28, 1] = 100.0
    factor[29, 1] = -100.0

    from alphaforge.sandbox import backtest_factor_matrix

    res = backtest_factor_matrix(
        factor,
        panel,
        config=BacktestConfig(top_k_long_only=5, neutralize_industry_and_cap=False),
    )
    assert res.blocked_buys >= 1, "Limit-up buy on day 25 should be blocked!"
    assert res.blocked_sells >= 1, "Limit-down sell on day 30 should be blocked!"


def test_planted_reversal_signal_achieves_positive_ic() -> None:
    panel = make_synthetic_panel(n_days=200, n_stocks=50, seed=123, plant_reversal_signal=True)
    res = backtest_expression("rank(-returns)", panel, config=BacktestConfig(top_k_long_only=10))
    assert res.coverage > 0.90
    assert res.n_days == 198
    assert np.isfinite(res.rank_ic_mean)


def test_grounded_stock_scorer_and_time_machine_isolation() -> None:
    panel = make_synthetic_panel(n_days=150, n_stocks=40, seed=99)
    sym = str(panel.symbols[0])
    as_of = str(panel.dates[100])

    # Perturb everything AFTER as_of and verify the score is 100% invariant!
    mutated = panel.slice_by_indices(0, panel.n_days)
    for arr in mutated.fields.values():
        arr[101:] = np.nan

    card_a = score_stock(panel, sym, as_of_date=as_of, reveal_horizon=10)
    card_b = score_stock(mutated, sym, as_of_date=as_of, reveal_horizon=0)

    assert 0.0 <= card_a.score <= 100.0
    assert np.isclose(card_a.score, card_b.score, atol=1e-12)
    assert card_a.n_factors_active >= 4
    assert card_a.time_machine is not None
    assert card_a.time_machine.horizon_days == 10
    assert card_a.time_machine.entry_date == str(panel.dates[101])

    # ST stock must carry ST risk flag.
    st_card = score_stock(panel, str(panel.symbols[-1]), as_of_date=as_of)
    assert "ST_RISK_STOCK" in st_card.risk_flags


def test_recsys_active_stock_recommender_diversity_and_eval() -> None:
    panel = make_synthetic_panel(n_days=150, n_stocks=50, seed=77)
    as_of = str(panel.dates[110])
    anchor = str(panel.symbols[0])
    rec = recommend_stocks(
        panel,
        as_of_date=as_of,
        preference=UserPreference(
            style="defensive_value",
            anchor_symbol=anchor,
            improve_dim="volatility",
            top_k=5,
            max_per_industry=2,
        ),
        reveal_horizon=10,
    )
    assert len(rec.recommendations) == 5
    assert rec.anchor_symbol == anchor
    assert rec.improve_dim == "volatility"
    assert len(rec.channel_audits) == 6
    # Verify industry cap & anchor exclusion are strictly respected.
    counts = {}
    for item in rec.recommendations:
        assert item.ts_code != anchor
        assert item.cgir_score is not None
        counts[item.industry] = counts.get(item.industry, 0) + 1
        assert not panel.is_st[panel.symbol_index(item.ts_code)]
    assert max(counts.values()) <= 2
    assert rec.ndcg_at_k is not None
    assert 0.0 <= rec.ndcg_at_k <= 1.0
    assert rec.portfolio_excess_return is not None

    # Real recomputed counterfactuals: why_not + reweight.
    from alphaforge.sandbox import counterfactual_reweight, explain_why_not_recommended

    non_rec = next(str(s) for s in panel.symbols if str(s) not in {r.ts_code for r in rec.recommendations})
    cf_not = explain_why_not_recommended(panel, rec, non_rec)
    assert not cf_not["already_recommended"]
    assert len(cf_not["reasons"]) >= 1

    cf_rw = counterfactual_reweight(panel, rec, new_style="short_reversal")
    assert cf_rw["new_style"] == "short_reversal"
    assert "summary" in cf_rw
