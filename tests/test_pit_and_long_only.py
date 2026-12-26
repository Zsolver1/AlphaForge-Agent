"""PIT zero-lookahead, BaoStock data integrity, open-auction limits, and buffered Long-Only tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaforge.sandbox import (
    PANEL_SCHEMA_VERSION,
    BacktestConfig,
    MarketPanel,
    backtest_expression,
    backtest_factor_matrix,
    compute_causal_adj_factor,
    compute_causal_dv_ttm,
    compute_causal_volume_ratio,
    evaluate_expression,
    load_panel_npz,
    make_synthetic_panel,
    neutralize_cross_section,
    save_panel_npz,
    score_stock,
)
from alphaforge.sandbox.panel import _build_tradability_masks, _compute_derived_fields


def _load_fetch_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_ashare_data.py"
    spec = importlib.util.spec_from_file_location("fetch_ashare_data", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_future_poisoning_zero_drift_end_to_end() -> None:
    """Scrambling all market data after t0 MUST yield 0.000000 (<=1e-12) drift in factors, scoring, and NAVs."""
    panel = make_synthetic_panel(n_days=160, n_stocks=40, seed=2026, plant_reversal_signal=True)
    t0 = 95
    as_of_date = str(panel.dates[t0])
    rng = np.random.default_rng(999)

    # Clone panel and violently scramble + poison all future bars strictly after t0.
    poisoned = panel.slice_by_indices(0, panel.n_days)
    tail_len = panel.n_days - (t0 + 1)
    perm_t = rng.permutation(tail_len)
    perm_s = rng.permutation(panel.n_stocks)
    for key, arr in poisoned.fields.items():
        if key in {"returns", "log_mv"}:
            continue
        tail = arr[t0 + 1 :].copy()
        tail = tail[perm_t][:, perm_s] * rng.uniform(0.3, 3.5, size=tail.shape)
        arr[t0 + 1 :] = tail

    # Recompute derived fields & tradability masks on the poisoned panel to prove full pipeline causality.
    _compute_derived_fields(poisoned.fields)
    masks = _build_tradability_masks(
        dates=poisoned.dates,
        symbols=poisoned.symbols,
        names=poisoned.names,
        list_dates=poisoned.list_dates,
        raw_open=poisoned.fields["raw_open"],
        raw_high=poisoned.fields["raw_high"],
        raw_low=poisoned.fields["raw_low"],
        raw_close=poisoned.fields["raw_close"],
        raw_pre_close=poisoned.fields["raw_pre_close"],
        vol=poisoned.fields["volume"],
    )
    poisoned = MarketPanel(
        dates=poisoned.dates,
        symbols=poisoned.symbols,
        names=poisoned.names,
        industries=poisoned.industries,
        list_dates=poisoned.list_dates,
        fields=poisoned.fields,
        tradable_buy=masks["tradable_buy"],
        tradable_sell=masks["tradable_sell"],
        is_suspended=masks["is_suspended"],
        is_st=masks["is_st"],
        is_limit_up=masks["is_limit_up"],
        is_limit_down=masks["is_limit_down"],
        is_new_listing=masks["is_new_listing"],
        metadata=poisoned.metadata,
    )

    # 1. Derived panel fields must remain identical on [0..t0].
    for k in ("returns", "log_mv", "volume_ratio", "circ_mv", "total_mv"):
        np.testing.assert_allclose(
            panel.fields[k][: t0 + 1],
            poisoned.fields[k][: t0 + 1],
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )

    # 2. Factor matrices must have zero drift on [0..t0].
    expressions = [
        "rank(-ts_delta(close, 5) / delay(close, 5))",
        "group_neutralize(ts_corr(close, volume, 10))",
        "rank(volume_ratio) - rank(log_mv)",
        "zscore(decay_linear(returns, 8))",
    ]
    for expr in expressions:
        f_orig = evaluate_expression(expr, panel)[: t0 + 1]
        f_pois = evaluate_expression(expr, poisoned)[: t0 + 1]
        np.testing.assert_allclose(f_orig, f_pois, rtol=0.0, atol=1e-12, equal_nan=True)

    # 3. Grounded stock scorer 0-100 score & every factor contribution on as_of_date must have zero drift.
    for s_idx in (0, 5, 17):
        sym = str(panel.symbols[s_idx])
        c_orig = score_stock(panel, sym, as_of_date=as_of_date, reveal_horizon=0)
        c_pois = score_stock(poisoned, sym, as_of_date=as_of_date, reveal_horizon=0)
        assert np.isclose(c_orig.score, c_pois.score, rtol=0.0, atol=1e-12)
        assert np.isclose(c_orig.market_percentile, c_pois.market_percentile, rtol=0.0, atol=1e-12)
        assert np.isclose(c_orig.uncertainty, c_pois.uncertainty, rtol=0.0, atol=1e-12)
        orig_pts = {c.factor_id: c.signed_points for c in c_orig.contributions}
        pois_pts = {c.factor_id: c.signed_points for c in c_pois.contributions}
        for fid in orig_pts:
            assert np.isclose(orig_pts[fid], pois_pts[fid], rtol=0.0, atol=1e-12)

    # 4. Backtest daily returns & cumulative NAVs on [0 : t0 - delay] must have <= 1e-12 drift
    #    under both daily (rebalance_period=1) and buffered swing (rebalance_period=5, hold_buffer_ratio=0.5).
    delay = 1
    nav_cutoff = t0 - delay  # Last signal day whose exit open is on day t0: t + delay + 1 <= t0.
    configs = [
        BacktestConfig(execution_delay=delay, top_k_long_only=10, rebalance_period=1, hold_buffer_ratio=0.0),
        BacktestConfig(execution_delay=delay, top_k_long_only=10, rebalance_period=5, hold_buffer_ratio=0.5),
    ]
    for cfg in configs:
        bt_orig = backtest_expression("rank(-ts_delta(close, 5) / delay(close, 5))", panel, config=cfg)
        bt_pois = backtest_expression("rank(-ts_delta(close, 5) / delay(close, 5))", poisoned, config=cfg)
        np.testing.assert_allclose(
            bt_orig.ls_daily_returns[:nav_cutoff],
            bt_pois.ls_daily_returns[:nav_cutoff],
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            bt_orig.excess_daily_returns[:nav_cutoff],
            bt_pois.excess_daily_returns[:nav_cutoff],
            rtol=0.0,
            atol=1e-12,
        )
        assert bt_orig.long_only_daily_returns is not None
        assert bt_pois.long_only_daily_returns is not None
        nav_orig = np.cumprod(1.0 + bt_orig.long_only_daily_returns[:nav_cutoff])
        nav_pois = np.cumprod(1.0 + bt_pois.long_only_daily_returns[:nav_cutoff])
        np.testing.assert_allclose(nav_orig, nav_pois, rtol=0.0, atol=1e-12)


def test_baostock_builder_restores_circ_mv_and_activates_cap_neutralization() -> None:
    """BaoStock builder must derive causal adj_factor, circ_mv/log_mv, volume_ratio, dv_ttm, and real IPO dates."""
    fetch_mod = _load_fetch_module()
    dates = pd.bdate_range("2024-01-02", periods=35)
    n_stocks = 15
    codes = [f"sh.{600000 + i:06d}" for i in range(n_stocks)]
    names_map = {c: f"样本股{i:02d}" for i, c in enumerate(codes)}
    ind_map = {c: ["银行", "医药", "半导体"][i % 3] for i, c in enumerate(codes)}
    # Stock 0 is a recent IPO (listed 2024-01-01 -> <60 days old during the entire 35-bday window).
    ipo_map = {c: ("2024-01-01" if i == 0 else "2010-05-10") for i, c in enumerate(codes)}

    rng = np.random.default_rng(123)
    true_float_shares = np.linspace(2e8, 5e9, n_stocks)  # 2亿..50亿流通股
    frames = []
    for i, bs_code in enumerate(codes):
        rows = []
        price = 10.0 + 3.0 * i
        for t, dt in enumerate(dates):
            pre_c = price
            # Plant a 2-for-1 stock split + cash dividend on stock 1 at t=15: preclose halves!
            if i == 1 and t == 15:
                pre_c = price * 0.5
                price = pre_c
            ret = float(rng.normal(0.001, 0.015))
            open_p = pre_c * (1.0 + 0.3 * ret)
            close_p = pre_c * (1.0 + ret)
            high_p = max(open_p, close_p) * 1.01
            low_p = min(open_p, close_p) * 0.99
            turn_pct = float(rng.uniform(0.8, 3.5))
            # Exact shares traded = float_shares * (turn_pct / 100), doubled after 2-for-1 split on stock 1.
            shares_mult = 2.0 if (i == 1 and t >= 15) else 1.0
            vol_shares = true_float_shares[i] * shares_mult * (turn_pct / 100.0)
            amt_rmb = vol_shares * close_p
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "code": bs_code,
                    "open": f"{open_p:.4f}",
                    "high": f"{high_p:.4f}",
                    "low": f"{low_p:.4f}",
                    "close": f"{close_p:.4f}",
                    "preclose": f"{pre_c:.4f}",
                    "volume": f"{vol_shares:.2f}",
                    "amount": f"{amt_rmb:.2f}",
                    "turn": f"{turn_pct:.6f}",
                    "pctChg": f"{(close_p / pre_c - 1.0) * 100.0:.4f}",
                    "peTTM": f"{12.0 + i:.2f}",
                    "pbMRQ": f"{1.5 + 0.2 * i:.2f}",
                    "psTTM": f"{2.0 + 0.3 * i:.2f}",
                    "isST": "0",
                }
            )
            price = close_p
        frames.append(pd.DataFrame(rows))

    # Plant a cash dividend of 1.0 RMB/share on stock 2 on date index 10.
    ex_date_str = dates[10].strftime("%Y-%m-%d")
    div_records = {f"{600000 + i:06d}.SH": ([(ex_date_str, 1.0)] if i == 2 else []) for i in range(n_stocks)}

    panel = fetch_mod.build_panel_from_baostock_frames(
        frames,
        codes=codes,
        names_map=names_map,
        ind_map=ind_map,
        ipo_map=ipo_map,
        dividend_records=div_records,
    )

    # 1. Verify exact circ_mv (10,000 RMB) and non-NaN log_mv restoration, while honest total_mv remains NaN.
    assert np.all(np.isfinite(panel.fields["circ_mv"]))
    assert np.all(np.isnan(panel.fields["total_mv"])), "BaoStock has no total share count; must not fake total_mv."
    assert np.all(np.isfinite(panel.fields["log_mv"]))
    expected_circ_day5 = (true_float_shares * panel.fields["raw_close"][5]) / 10000.0
    np.testing.assert_allclose(panel.fields["circ_mv"][5], expected_circ_day5, rtol=1e-5)

    # 2. Verify market-cap neutralization is truly activated: neutralizing `log_mv` itself yields 0 residual!
    resid_with_cap = neutralize_cross_section(
        panel.fields["log_mv"], panel.industries, panel.fields["log_mv"]
    )
    resid_without_cap = neutralize_cross_section(
        panel.fields["log_mv"], panel.industries, np.full_like(panel.fields["log_mv"], np.nan)
    )
    assert float(np.nanmax(np.abs(resid_with_cap))) < 1e-10
    assert float(np.nanstd(resid_without_cap)) > 0.3

    # 3. Verify causal HFQ adj_factor on stock 1's 2-for-1 split at t=15 & VWAP scale consistency.
    assert np.isclose(panel.fields["adj_factor"][14, 1], 1.0, atol=1e-12)
    assert np.isclose(panel.fields["adj_factor"][15, 1], 2.0, rtol=1e-4)
    # Continuous HFQ return across split day matches raw_close / raw_pre_close - 1.
    expected_split_ret = panel.fields["raw_close"][15, 1] / panel.fields["raw_pre_close"][15, 1] - 1.0
    assert np.isclose(panel.fields["returns"][15, 1], expected_split_ret, atol=1e-6)
    # HFQ vwap must be on the exact same adjusted price scale as HFQ close.
    assert np.isclose(panel.fields["vwap"][20, 1], panel.fields["close"][20, 1], rtol=1e-4)

    # 4. Verify causal 5-day volume_ratio.
    assert np.isnan(panel.fields["volume_ratio"][0, 0])
    assert np.all(np.isfinite(panel.fields["volume_ratio"][1:]))
    expected_vr = panel.fields["volume"][10, 3] / float(np.mean(panel.fields["volume"][5:10, 3]))
    assert np.isclose(panel.fields["volume_ratio"][10, 3], expected_vr, rtol=1e-10)

    # 5. Verify causal dv_ttm: 0 before ex-date, exact yield on/after ex-date.
    assert np.isclose(panel.fields["dv_ttm"][9, 2], 0.0, atol=1e-12)
    expected_dv = (1.0 / panel.fields["raw_close"][10, 2]) * 100.0
    assert np.isclose(panel.fields["dv_ttm"][10, 2], expected_dv, rtol=1e-6)

    # 6. Verify real IPO date activates new-listing mask (< 60 calendar days).
    assert str(panel.list_dates[0]) == "20240101"
    assert bool(panel.is_new_listing[0, 0])
    assert not bool(panel.is_new_listing[0, 1])


def test_open_auction_tradability_eliminates_intraday_close_lookahead() -> None:
    """Flat 09:30 open + 15:00 limit-up close MUST remain buyable at 09:30 open (no intraday lookahead)."""
    panel = make_synthetic_panel(n_days=60, n_stocks=12, seed=17, plant_reversal_signal=False)
    # Assign stock 2 a ChiNext code (20% limit) to also verify multi-board limit logic.
    symbols = panel.symbols.copy()
    symbols[2] = "300001.SZ"

    raw_open = panel.fields["raw_open"].copy()
    raw_high = panel.fields["raw_high"].copy()
    raw_low = panel.fields["raw_low"].copy()
    raw_close = panel.fields["raw_close"].copy()
    raw_pre = panel.fields["raw_pre_close"].copy()
    vol = panel.fields["volume"].copy()

    exec_day = 25
    # Stock 0 (Main 10%): opens flat (+0.5%), closes at +10% limit-up -> MUST be buyable at 09:30 open!
    pre0 = raw_pre[exec_day, 0]
    raw_open[exec_day, 0] = pre0 * 1.005
    raw_low[exec_day, 0] = pre0 * 1.000
    raw_close[exec_day, 0] = pre0 * 1.100
    raw_high[exec_day, 0] = pre0 * 1.100
    # Next day open stays at +10% level so open-to-next-open return is cleanly positive (~+9.45%).
    raw_open[exec_day + 1, 0] = pre0 * 1.100

    # Stock 1 (Main 10%): opens at one-word +10% limit-up -> MUST be blocked at 09:30 open!
    pre1 = raw_pre[exec_day, 1]
    raw_open[exec_day, 1] = pre1 * 1.100
    raw_high[exec_day, 1] = pre1 * 1.100
    raw_low[exec_day, 1] = pre1 * 1.100
    raw_close[exec_day, 1] = pre1 * 1.100

    # Stock 2 (ChiNext 20%): opens +12% (< 20% board limit) and closes +20% -> buyable at 09:30 open!
    pre2 = raw_pre[exec_day, 2]
    raw_open[exec_day, 2] = pre2 * 1.120
    raw_low[exec_day, 2] = pre2 * 1.110
    raw_close[exec_day, 2] = pre2 * 1.200
    raw_high[exec_day, 2] = pre2 * 1.200

    # Stock 3 (Main 10%): opens flat (-0.5%), closes at -10% limit-down -> MUST be sellable at 09:30 open!
    pre3 = raw_pre[exec_day, 3]
    raw_open[exec_day, 3] = pre3 * 0.995
    raw_high[exec_day, 3] = pre3 * 1.000
    raw_close[exec_day, 3] = pre3 * 0.900
    raw_low[exec_day, 3] = pre3 * 0.900

    masks = _build_tradability_masks(
        dates=panel.dates,
        symbols=symbols,
        names=panel.names,
        list_dates=panel.list_dates,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        raw_pre_close=raw_pre,
        vol=vol,
    )
    assert bool(masks["is_limit_up"][exec_day, 0])
    assert bool(masks["tradable_buy"][exec_day, 0]), "Intraday limit-up after flat open must NOT block 09:30 buy!"

    assert bool(masks["is_limit_up"][exec_day, 1])
    assert not bool(masks["tradable_buy"][exec_day, 1]), "One-word limit-up open MUST block 09:30 buy!"

    assert bool(masks["is_limit_up"][exec_day, 2])
    assert bool(masks["tradable_buy"][exec_day, 2]), "ChiNext +12% open is below 20% limit and must be buyable!"

    assert bool(masks["is_limit_down"][exec_day, 3])
    assert bool(masks["tradable_sell"][exec_day, 3]), "Intraday limit-down after flat open must NOT block 09:30 sell!"

    fields = dict(panel.fields)
    fields["raw_open"] = raw_open
    fields["raw_high"] = raw_high
    fields["raw_low"] = raw_low
    fields["raw_close"] = raw_close
    fields["open"] = raw_open * fields["adj_factor"]
    fields["high"] = raw_high * fields["adj_factor"]
    fields["low"] = raw_low * fields["adj_factor"]
    fields["close"] = raw_close * fields["adj_factor"]
    _compute_derived_fields(fields)

    test_panel = MarketPanel(
        dates=panel.dates,
        symbols=symbols,
        names=panel.names,
        industries=panel.industries,
        list_dates=panel.list_dates,
        fields=fields,
        tradable_buy=masks["tradable_buy"],
        tradable_sell=masks["tradable_sell"],
        is_suspended=masks["is_suspended"],
        is_st=masks["is_st"],
        is_limit_up=masks["is_limit_up"],
        is_limit_down=masks["is_limit_down"],
        is_new_listing=masks["is_new_listing"],
        metadata=panel.metadata,
    )

    # Signal day 24 targets ONLY stock 0 (top_k=1) -> must fill cleanly on day 25 open with 0 blocked buys!
    sig_flat_open = np.zeros((test_panel.n_days, test_panel.n_stocks), dtype=np.float64)
    sig_flat_open[exec_day - 1, 0] = 100.0
    bt_flat = backtest_factor_matrix(
        sig_flat_open,
        test_panel,
        config=BacktestConfig(top_k_long_only=1, neutralize_industry_and_cap=False),
    )
    assert bt_flat.blocked_buys == 0
    assert bt_flat.long_only_daily_returns is not None
    # Exact fee-inclusive formula: sell 100% prior holding (15bps) -> buy stock 0 (5bps) -> earn open-to-open return.
    expected_ret_day24 = (
        ((1.0 - 0.0015) / (1.0 + 0.0005)) * (raw_open[exec_day + 1, 0] / raw_open[exec_day, 0]) - 1.0
    )
    assert bt_flat.long_only_daily_returns[exec_day - 1] > 0.08
    assert np.isclose(bt_flat.long_only_daily_returns[exec_day - 1], expected_ret_day24, atol=1e-12)

    # Signal day 24 targets ONLY stock 1 (one-word limit-up open) -> must be blocked on day 25!
    sig_one_word = np.zeros((test_panel.n_days, test_panel.n_stocks), dtype=np.float64)
    sig_one_word[exec_day - 1, 1] = 100.0
    bt_one_word = backtest_factor_matrix(
        sig_one_word,
        test_panel,
        config=BacktestConfig(top_k_long_only=1, neutralize_industry_and_cap=False),
    )
    assert bt_one_word.blocked_buys >= 1


def test_buffered_swing_long_only_turnover_lock_and_conservation() -> None:
    """Buffered swing rebalance cuts turnover, blocks limit-up adds & limit-down sells, and conserves weight <= 1."""
    panel = make_synthetic_panel(n_days=180, n_stocks=50, seed=55, plant_reversal_signal=True)
    expr = "rank(-ts_delta(close, 5) / delay(close, 5))"

    bt_daily = backtest_expression(
        expr,
        panel,
        config=BacktestConfig(top_k_long_only=10, rebalance_period=1, hold_buffer_ratio=0.0),
    )
    bt_swing = backtest_expression(
        expr,
        panel,
        config=BacktestConfig(top_k_long_only=10, rebalance_period=5, hold_buffer_ratio=0.5),
    )
    assert bt_swing.long_only_avg_daily_turnover < bt_daily.long_only_avg_daily_turnover * 0.35

    # Controlled hysteresis + limit-up no-add + limit-down lock + strict cash conservation test.
    # Build a clean panel with flat prices (zero return except one controlled drift day) so every weight is exact.
    p = make_synthetic_panel(n_days=25, n_stocks=12, seed=3, plant_reversal_signal=False)
    for k in ("open", "high", "low", "close", "vwap", "raw_open", "raw_high", "raw_low", "raw_close", "raw_pre_close"):
        p.fields[k][:] = 10.0
    p.fields["volume"][:] = 1e5
    # Day 4 open: all stocks at 10.0 (weights = 0.25 each).
    # Day 4 intraday: stock 0 drops to close at 9.05; stocks 2 & 3 rally on day 5 open to 10.80 (+8%).
    # Day 5 open (exec for signal day 4): stock 0 gaps +10% limit-up from 9.05 to 9.955 (< 10.0), so its
    #   drifted weight (~0.245) is strictly < 0.25 AND it opens limit-up -> held-stock top-up MUST be blocked!
    p.fields["raw_close"][4, 0] = 9.05
    p.fields["close"][4, 0] = 9.05
    p.fields["raw_pre_close"][5, 0] = 9.05
    p.fields["raw_open"][5, 0] = 9.05 * 1.10
    p.fields["open"][5, 0] = 9.05 * 1.10
    p.fields["raw_high"][5, 0] = 9.05 * 1.10
    p.fields["raw_close"][5, 0] = 9.05 * 1.10
    p.fields["close"][5, 0] = 9.05 * 1.10
    p.fields["raw_open"][5, 2] = 10.80
    p.fields["open"][5, 2] = 10.80
    p.fields["raw_close"][5, 2] = 10.80
    p.fields["close"][5, 2] = 10.80
    p.fields["raw_open"][5, 3] = 10.80
    p.fields["open"][5, 3] = 10.80
    p.fields["raw_close"][5, 3] = 10.80
    p.fields["close"][5, 3] = 10.80
    # Day 5 open: stock 1 opens at -10% limit-down -> dropped stock MUST stay locked (cannot sell)!
    p.fields["raw_open"][5, 1] = 10.0 * 0.90
    p.fields["open"][5, 1] = 10.0 * 0.90
    p.fields["raw_low"][5, 1] = 10.0 * 0.90
    p.fields["raw_close"][5, 1] = 10.0 * 0.90
    p.fields["close"][5, 1] = 10.0 * 0.90
    # Day 6 open: every stock rises uniformly +5% from Day 5 open -> proves sum(actual) <= 1.0 iff lo_ret[4] <= 0.05!
    p.fields["raw_pre_close"][6, :] = p.fields["raw_close"][5, :]
    p.fields["raw_open"][6, :] = p.fields["raw_open"][5, :] * 1.05
    p.fields["open"][6, :] = p.fields["open"][5, :] * 1.05
    p.fields["raw_close"][6, :] = p.fields["raw_open"][6, :]
    p.fields["close"][6, :] = p.fields["open"][6, :]
    p.fields["raw_high"][6, :] = p.fields["raw_open"][6, :]
    p.fields["raw_low"][6, :] = p.fields["raw_open"][6, :]
    p.fields["raw_pre_close"][7, :] = p.fields["raw_close"][6, :]
    p.fields["raw_open"][7:, :] = p.fields["raw_open"][6:7, :]
    p.fields["open"][7:, :] = p.fields["open"][6:7, :]
    p.fields["raw_close"][7:, :] = p.fields["raw_close"][6:7, :]
    p.fields["close"][7:, :] = p.fields["close"][6:7, :]
    p.fields["raw_high"][7:, :] = p.fields["raw_high"][6:7, :]
    p.fields["raw_low"][7:, :] = p.fields["raw_low"][6:7, :]
    p.fields["raw_pre_close"][8:, :] = p.fields["raw_close"][6:7, :]

    # Ensure all 12 stocks are non-ST & old listings for clean deterministic ranks.
    names_clean = np.array([f"纯净股{i:02d}" for i in range(12)], dtype=object)
    lists_clean = np.array(["20150101"] * 12, dtype=object)
    masks = _build_tradability_masks(
        dates=p.dates,
        symbols=p.symbols,
        names=names_clean,
        list_dates=lists_clean,
        raw_open=p.fields["raw_open"],
        raw_high=p.fields["raw_high"],
        raw_low=p.fields["raw_low"],
        raw_close=p.fields["raw_close"],
        raw_pre_close=p.fields["raw_pre_close"],
        vol=p.fields["volume"],
    )
    clean_panel = MarketPanel(
        dates=p.dates,
        symbols=p.symbols,
        names=names_clean,
        industries=p.industries,
        list_dates=lists_clean,
        fields=p.fields,
        tradable_buy=masks["tradable_buy"],
        tradable_sell=masks["tradable_sell"],
        is_suspended=masks["is_suspended"],
        is_st=masks["is_st"],
        is_limit_up=masks["is_limit_up"],
        is_limit_down=masks["is_limit_down"],
        is_new_listing=masks["is_new_listing"],
    )
    assert not bool(clean_panel.tradable_buy[5, 0])
    assert not bool(clean_panel.tradable_sell[5, 1])

    # Top-4 portfolio (`hold_buffer_ratio=0.5` -> `buffer_k=6`):
    # Days 0..3: hold stocks [0, 1, 2, 3].
    # Day 4 (exec day 5): stock 0 still rank #1 (drifted down < 0.25, opens limit-up -> top-up blocked!),
    #   stock 2 drops to rank #5 (inside buffer_k=6 -> kept without selling!),
    #   stock 1 drops to rank #12 (outside buffer -> wants to sell, but opens limit-down -> locked!),
    #   stock 4 rises to rank #2 (wants to buy, must be scaled down because stock 1 locked cash!).
    sig = np.zeros((25, 12), dtype=np.float64)
    for t in range(4):
        sig[t, [0, 1, 2, 3]] = [10.0, 9.0, 8.0, 7.0]
        sig[t, 4:] = np.linspace(5.0, 1.0, 8)
    for t in range(4, 25):
        # Ranks descending: 0 (#1), 4 (#2), 3 (#3), 5 (#4), 2 (#5, in buffer!), 6 (#6), ..., 1 (#12)
        sig[t] = [10.0, 0.1, 6.0, 8.0, 9.0, 7.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.5]

    bt_buf = backtest_factor_matrix(
        sig,
        clean_panel,
        config=BacktestConfig(
            top_k_long_only=4,
            neutralize_industry_and_cap=False,
            rebalance_period=1,
            hold_buffer_ratio=0.5,
            commission_buy_bps=0.0,
            commission_sell_bps=0.0,
        ),
    )
    bt_nobuf = backtest_factor_matrix(
        sig,
        clean_panel,
        config=BacktestConfig(
            top_k_long_only=4,
            neutralize_industry_and_cap=False,
            rebalance_period=1,
            hold_buffer_ratio=0.0,
            commission_buy_bps=0.0,
            commission_sell_bps=0.0,
        ),
    )
    # 1. Held stock 0's top-up on limit-up day 5 MUST be blocked, AND dropped stock 1's sell on limit-down day 5 MUST be blocked!
    assert bt_buf.blocked_buys >= 1
    assert bt_buf.blocked_sells >= 1
    # 2. Because stock 2 (rank #5 <= buffer_k=6) stays held under buffer=0.5 (unlike buffer=0.0 which churns stock 2 -> stock 5),
    #    buffered turnover MUST be strictly lower!
    assert bt_buf.long_only_avg_daily_turnover < bt_nobuf.long_only_avg_daily_turnover
    # 3. Verify strict weight + cash conservation (sum(actual) <= 1.0):
    #    Every stock rises +5% on Day 5->6 open; with zero fees, lo_ret[4] MUST NOT exceed 0.05 (no leverage leak!).
    assert bt_buf.long_only_daily_returns is not None
    assert np.all(np.isfinite(bt_buf.long_only_daily_returns))
    assert bt_buf.long_only_daily_returns[4] <= 0.05 + 1e-12
    assert bt_buf.long_only_daily_returns[4] > 0.045  # Invested near 100% with locked stock 1 + scaled stock 4.

    # Validation checks on invalid config parameters.
    with pytest.raises(ValueError, match="rebalance_period"):
        backtest_factor_matrix(sig, clean_panel, config=BacktestConfig(rebalance_period=0))
    with pytest.raises(ValueError, match="hold_buffer_ratio"):
        backtest_factor_matrix(sig, clean_panel, config=BacktestConfig(hold_buffer_ratio=-0.2))
    with pytest.raises(ValueError, match="top_k_long_only"):
        backtest_factor_matrix(sig, clean_panel, config=BacktestConfig(top_k_long_only=0))


def test_audit_regressions_pit_corporate_actions_ticks_and_fee_ledger(tmp_path: Path) -> None:
    """Deterministic regression suite covering every P1/P2 audit counterexample."""
    # 1. P1-01: Future NaN in circ_mv MUST NOT mutate historical day-0 circ_mv/log_mv when day-0 was 0.
    base_fields = {
        "close": np.full((5, 2), 10.0),
        "raw_close": np.full((5, 2), 10.0),
        "volume": np.full((5, 2), 100.0),
        "amount": np.full((5, 2), 100.0),
        "turnover": np.full((5, 2), 2.0),
        "circ_mv": np.array([[0.0, 500.0], [500.0, 500.0], [500.0, 500.0], [500.0, 500.0], [500.0, 500.0]]),
        "total_mv": np.full((5, 2), np.nan),
    }
    pois_fields = {k: v.copy() for k, v in base_fields.items()}
    pois_fields["circ_mv"][4, 0] = np.nan
    _compute_derived_fields(base_fields)
    _compute_derived_fields(pois_fields)
    np.testing.assert_allclose(base_fields["circ_mv"][:4], pois_fields["circ_mv"][:4], atol=0.0, equal_nan=True)
    np.testing.assert_allclose(base_fields["log_mv"][:4], pois_fields["log_mv"][:4], atol=0.0, equal_nan=True)

    # 2. P1-02 + P2-02 + P1-07: Open tradability independent of raw_close, exact 0.01 tick limits, dynamic daily isST.
    dates = np.array(["20240102", "20240103", "20240104"], dtype=object)
    syms = np.array(["600000.SH", "600001.SH"], dtype=object)
    names = np.array(["测试A", "测试B"], dtype=object)
    lists = np.array(["20150101", "20150101"], dtype=object)
    raw_pre = np.full((3, 2), 10.0)
    raw_open = np.array([[10.99, 9.01], [11.00, 9.00], [10.00, 10.00]])
    raw_close_ok = np.array([[10.50, 9.50], [11.00, 9.00], [10.00, 10.00]])
    raw_close_nan = raw_close_ok.copy()
    raw_close_nan[0, 0] = np.nan
    vol = np.full((3, 2), 1000.0)
    is_st_daily = np.array([[False, False], [False, False], [True, False]])
    ts_mat = np.ones((3, 2), dtype=bool)

    m_ok = _build_tradability_masks(
        dates, syms, names, lists, raw_open, raw_open, raw_open, raw_close_ok, raw_pre, vol,
        is_st_daily=is_st_daily, trade_status=ts_mat,
    )
    m_nan = _build_tradability_masks(
        dates, syms, names, lists, raw_open, raw_open, raw_open, raw_close_nan, raw_pre, vol,
        is_st_daily=is_st_daily, trade_status=ts_mat,
    )
    # 10.99 is NOT limit-up and 9.01 is NOT limit-down; 11.00 IS limit-up and 9.00 IS limit-down.
    assert bool(m_ok["tradable_buy"][0, 0]) and bool(m_ok["tradable_sell"][0, 1])
    assert not bool(m_ok["tradable_buy"][1, 0]) and not bool(m_ok["tradable_sell"][1, 1])
    # Mutating raw_close[0, 0] to NaN MUST NOT change open tradability masks.
    assert bool(m_nan["tradable_buy"][0, 0]) == bool(m_ok["tradable_buy"][0, 0])
    assert bool(m_nan["tradable_sell"][0, 0]) == bool(m_ok["tradable_sell"][0, 0])
    # Dynamic daily ST on day 2 blocks stock 0 only on day 2.
    assert not bool(m_ok["tradable_buy"][2, 0]) and bool(m_ok["tradable_buy"][2, 1])

    # 3. P1-03: Pure cash dividend vs cash+split dividend yield exactness & expiration.
    d_div = np.array(["20240102", "20240103", "20250105"], dtype=object)
    s_div = np.array(["600000.SH", "600001.SH", "600002.SH"], dtype=object)
    rc_div = np.array([[10.0, 10.0, 10.0], [9.0, 4.5, 10.0], [9.0, 4.5, 10.0]])
    # Stock 0: pure cash 1 RMB on 20240103 -> 1/9 = 11.1111% (not 10%!), expires by 20250105 (>365d) -> 0%.
    # Stock 1: 1 RMB cash + 10-for-10 split (share_mult=2.0) on 20240103 -> (1/2)/4.5 = 11.1111%.
    # Stock 2: omitted (query failure) -> stays NaN.
    dv = compute_causal_dv_ttm(
        d_div,
        s_div,
        rc_div,
        dividend_records={
            "600000.SH": [("2024-01-03", 1.0, 1.0)],
            "600001.SH": [("2024-01-03", 1.0, 2.0)],
        },
    )
    assert np.isclose(dv[0, 0], 0.0, atol=1e-12)
    assert np.isclose(dv[1, 0], 100.0 / 9.0, atol=1e-8)
    assert np.isclose(dv[2, 0], 0.0, atol=1e-12)
    assert np.isclose(dv[1, 1], 100.0 / 9.0, atol=1e-8)
    assert np.all(np.isnan(dv[:, 2]))

    # 4. P1-04: Data gap [10, NaN, 11] MUST NOT fabricate an ex-dividend adj_factor.
    af_gap = compute_causal_adj_factor(
        np.array([[10.0], [np.nan], [11.0]]),
        np.array([[10.0], [10.0], [11.0]]),
    )
    np.testing.assert_allclose(af_gap[:, 0], [1.0, 1.0, 1.0], atol=1e-12)

    # 5. P2-03: Volume ratio after 5 consecutive zero-volume suspended days still uses prior active days.
    vol_susp = np.array([[100.0], [200.0], [0.0], [0.0], [0.0], [0.0], [0.0], [300.0]])
    vr_susp = compute_causal_volume_ratio(vol_susp, window=5)
    assert np.isclose(vr_susp[7, 0], 300.0 / 150.0, atol=1e-12)

    # 6. P1-05 + P1-08 + P1-09 + P2-07: Fee-inclusive cash ledger, suspension resumption PnL,
    #    no LS exit-open lookahead, and all-NaN rebalance day holds existing portfolio.
    p = make_synthetic_panel(n_days=12, n_stocks=6, seed=11, plant_reversal_signal=False)
    for k in ("open", "high", "low", "close", "vwap", "raw_open", "raw_high", "raw_low", "raw_close", "raw_pre_close"):
        p.fields[k][:] = 10.0
    p.fields["volume"][:] = 1e5
    # Plant a suspension/missing-open gap on stock 0 at day 2, resuming at 9.10 (-9%) on day 3.
    p.fields["open"][2, 0] = np.nan
    p.fields["raw_open"][2, 0] = np.nan
    p.fields["open"][3:, 0] = 9.10
    p.fields["raw_open"][3:, 0] = 9.10
    p.fields["close"][3:, 0] = 9.10
    p.fields["raw_close"][3:, 0] = 9.10
    names6 = np.array([f"净股{i}" for i in range(6)], dtype=object)
    lists6 = np.array(["20150101"] * 6, dtype=object)
    m6 = _build_tradability_masks(
        p.dates, p.symbols, names6, lists6,
        p.fields["raw_open"], p.fields["raw_high"], p.fields["raw_low"], p.fields["raw_close"],
        p.fields["raw_pre_close"], p.fields["volume"],
    )
    p6 = MarketPanel(
        dates=p.dates, symbols=p.symbols, names=names6, industries=p.industries, list_dates=lists6,
        fields=p.fields, tradable_buy=m6["tradable_buy"], tradable_sell=m6["tradable_sell"],
        is_suspended=m6["is_suspended"], is_st=m6["is_st"], is_limit_up=m6["is_limit_up"],
        is_limit_down=m6["is_limit_down"], is_new_listing=m6["is_new_listing"],
    )
    # Hold ONLY stock 0 from day 0 across the day-2 NaN gap with 5 bps buy fee and 5-day rebalance.
    sig_hold0 = np.tile(np.array([10.0, 1.0, 1.0, 1.0, 1.0, 1.0]), (12, 1))
    # Also make day 5 all-NaN signal (scheduled rebalance day) -> must hold existing portfolio with 0 fee!
    sig_hold0[5, :] = np.nan
    bt_fee = backtest_factor_matrix(
        sig_hold0,
        p6,
        config=BacktestConfig(
            top_k_long_only=1,
            neutralize_industry_and_cap=False,
            rebalance_period=5,
            commission_buy_bps=5.0,
            commission_sell_bps=15.0,
        ),
    )
    assert bt_fee.long_only_daily_returns is not None
    # Day 0: buy stock 0 with fee-inclusive budget max_buy = 1 / 1.0005, flat return -> v_end = 1 / 1.0005!
    expected_day0 = (1.0 / 1.0005) - 1.0
    assert np.isclose(bt_fee.long_only_daily_returns[0], expected_day0, atol=1e-12)
    # Day 1 (exec_day=2 open=NaN -> exec_day+1=3 open=9.10): exact -9% resumption loss realized!
    assert np.isclose(bt_fee.long_only_daily_returns[1], -0.09, atol=1e-12)
    # Day 5 (all-NaN signal on rebalance day): holds existing position cleanly -> 0 return, 0 panic sell fee!
    assert np.isclose(bt_fee.long_only_daily_returns[5], 0.0, atol=1e-12)

    # P1-08 (fixed test B-P2-03): LS portfolio on day 0 must not depend on future exit open[2]
    # for an actually eligible non-ST, non-new-listing stock (index 5, explicitly verified eligible!).
    p_ls_a = make_synthetic_panel(n_days=15, n_stocks=8, seed=21, plant_reversal_signal=False)
    assert not bool(p_ls_a.is_st[5]) and not bool(p_ls_a.is_new_listing[0, 5])
    p_ls_b = p_ls_a.slice_by_indices(0, p_ls_a.n_days)
    sig_ls = np.tile(np.arange(8, dtype=np.float64), (15, 1))
    # Give eligible stocks 0..4 a +1% return and eligible stock 5 a 0% return; mutating stock 5's
    # future exit open[2, 5] to NaN MUST NOT change weights on stocks 0..4 (thus ls_daily_returns[0] is identical).
    p_ls_a.fields["open"][2, :5] = p_ls_a.fields["open"][1, :5] * 1.01
    p_ls_a.fields["open"][2, 5] = p_ls_a.fields["open"][1, 5] * 1.00
    p_ls_b.fields["open"][2, :5] = p_ls_b.fields["open"][1, :5] * 1.01
    p_ls_b.fields["open"][2, 5] = np.nan
    bt_a = backtest_factor_matrix(sig_ls, p_ls_a, config=BacktestConfig(neutralize_industry_and_cap=False))
    bt_b = backtest_factor_matrix(sig_ls, p_ls_b, config=BacktestConfig(neutralize_industry_and_cap=False))
    assert np.isclose(bt_a.ls_daily_returns[0], bt_b.ls_daily_returns[0], atol=1e-12)

    # 7. P1-10: Schema v2 metadata round-trip (preserving original source tag) + legacy v1 snapshot warning detection.
    p6.metadata["source"] = "synthetic_calibrated_demo"
    npz_v2 = tmp_path / "panel_v2.npz"
    save_panel_npz(p6, npz_v2)
    loaded_v2 = load_panel_npz(npz_v2)
    assert loaded_v2.metadata.get("panel_schema_version") == PANEL_SCHEMA_VERSION
    assert loaded_v2.metadata.get("tradability_policy") == "open_auction_v2"
    assert loaded_v2.metadata.get("source") == "synthetic_calibrated_demo"
    assert loaded_v2.metadata.get("path") == str(npz_v2)

    # Simulate legacy v1 snapshot without __metadata_json__.
    npz_v1 = tmp_path / "panel_v1.npz"
    with np.load(str(npz_v2), allow_pickle=False) as d_in:
        v1_payload = {k: d_in[k] for k in d_in.files if k != "__metadata_json__"}
    np.savez_compressed(str(npz_v1), **v1_payload)
    loaded_v1 = load_panel_npz(npz_v1)
    assert loaded_v1.metadata.get("panel_schema_version") == "1"
    assert "legacy_snapshot_warning" in loaded_v1.metadata

    # 8. P2-08: Raw-frame BaoStock future-poisoning zero-drift proof (rebuilds panel from scratch).
    fetch_mod = _load_fetch_module()
    raw_dates = pd.bdate_range("2024-02-01", periods=24)
    raw_codes = [f"sh.{600100 + i:06d}" for i in range(6)]
    raw_names = {c: f"原料{i}" for i, c in enumerate(raw_codes)}
    raw_inds = {c: "工业" for c in raw_codes}
    raw_ipos = {c: "2010-01-01" for c in raw_codes}
    rng_raw = np.random.default_rng(77)

    clean_frames = []
    poison_frames = []
    t_cut = 14
    for i, bc in enumerate(raw_codes):
        rows_c, rows_p = [], []
        px = 12.0 + i
        for t, dt in enumerate(raw_dates):
            pre = px
            c_px = pre * (1.0 + float(rng_raw.normal(0.0, 0.01)))
            o_px = pre * (1.0 + float(rng_raw.normal(0.0, 0.005)))
            h_px = max(o_px, c_px) * 1.005
            l_px = min(o_px, c_px) * 0.995
            v_sh = 1e6 * (1.0 + 0.1 * i)
            turn = 1.5
            row_c = {
                "date": dt.strftime("%Y-%m-%d"),
                "code": bc,
                "open": f"{o_px:.4f}",
                "high": f"{h_px:.4f}",
                "low": f"{l_px:.4f}",
                "close": f"{c_px:.4f}",
                "preclose": f"{pre:.4f}",
                "volume": f"{v_sh:.2f}",
                "amount": f"{v_sh * c_px:.2f}",
                "turn": f"{turn:.4f}",
                "tradestatus": "1",
                "pctChg": f"{(c_px / pre - 1.0) * 100.0:.4f}",
                "peTTM": "15.0",
                "pbMRQ": "1.8",
                "psTTM": "2.2",
                "isST": "0",
            }
            rows_c.append(row_c)
            row_p = dict(row_c)
            if t > t_cut:
                # Violently poison tail prices, volumes, turnover, and inject NaNs after t_cut!
                row_p["open"] = f"{o_px * 3.7:.4f}"
                row_p["close"] = "" if t == t_cut + 2 else f"{c_px * 0.25:.4f}"
                row_p["volume"] = "0" if t == t_cut + 1 else f"{v_sh * 9.0:.2f}"
                row_p["turn"] = "" if t == t_cut + 3 else "19.5"
            rows_p.append(row_p)
            px = c_px
        clean_frames.append(pd.DataFrame(rows_c))
        poison_frames.append(pd.DataFrame(rows_p))

    div_clean = {f"{600100 + i:06d}.SH": [(raw_dates[5].strftime("%Y-%m-%d"), 0.5, 1.0)] for i in range(6)}
    # Add a future dividend + 2-for-1 split strictly AFTER t_cut in the poisoned run!
    div_poison = {
        f"{600100 + i:06d}.SH": [
            (raw_dates[5].strftime("%Y-%m-%d"), 0.5, 1.0),
            (raw_dates[t_cut + 2].strftime("%Y-%m-%d"), 2.0, 2.0),
        ]
        for i in range(6)
    }
    pan_c = fetch_mod.build_panel_from_baostock_frames(
        clean_frames, codes=raw_codes, names_map=raw_names, ind_map=raw_inds, ipo_map=raw_ipos, dividend_records=div_clean
    )
    pan_p = fetch_mod.build_panel_from_baostock_frames(
        poison_frames, codes=raw_codes, names_map=raw_names, ind_map=raw_inds, ipo_map=raw_ipos, dividend_records=div_poison
    )
    for fld in ("adj_factor", "open", "close", "vwap", "circ_mv", "log_mv", "volume_ratio", "dv_ttm", "returns"):
        np.testing.assert_allclose(
            pan_c.fields[fld][: t_cut + 1],
            pan_p.fields[fld][: t_cut + 1],
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )
    np.testing.assert_array_equal(pan_c.tradable_buy[: t_cut + 1], pan_p.tradable_buy[: t_cut + 1])
    np.testing.assert_array_equal(pan_c.tradable_sell[: t_cut + 1], pan_p.tradable_sell[: t_cut + 1])


def test_round2_audit_regressions_daily_st_incremental_and_rules(tmp_path: Path) -> None:
    """Regressions for daily ST causality, LS open_tradable, pre-panel div+split, benchmark sync, 2026 ST rule, and incremental guards."""
    import pickle

    update_path = Path(__file__).resolve().parents[1] / "scripts" / "update_ashare_baostock.py"
    spec_u = importlib.util.spec_from_file_location("update_ashare_baostock", update_path)
    assert spec_u is not None and spec_u.loader is not None
    upd_mod = importlib.util.module_from_spec(spec_u)
    spec_u.loader.exec_module(upd_mod)

    # 1. B-P1-01 & B-P1-02: Future ST on day 7 MUST NOT leak into day 0..5 returns or slice_as_of;
    #    missing raw_close on exec_day MUST NOT alter LS or LO returns when open_tradable is True.
    p = make_synthetic_panel(n_days=8, n_stocks=6, seed=31, plant_reversal_signal=False)
    for k in ("open", "high", "low", "close", "vwap", "raw_open", "raw_high", "raw_low", "raw_close", "raw_pre_close"):
        p.fields[k][:] = 10.0
    p.fields["open"][2:, 0] = 10.5
    p.fields["raw_open"][2:, 0] = 10.5
    p.fields["close"][2:, 0] = 10.5
    p.fields["raw_close"][2:, 0] = 10.5
    p.fields["volume"][:] = 1e5
    names6 = np.array([f"纯净{i}" for i in range(6)], dtype=object)
    lists6 = np.array(["20150101"] * 6, dtype=object)
    st_clean = np.zeros((8, 6), dtype=bool)
    st_future = np.zeros((8, 6), dtype=bool)
    st_future[7, 0] = True  # Stock 0 turns ST ONLY on final day 7!
    ts_all = np.ones((8, 6), dtype=bool)

    m_c = _build_tradability_masks(
        p.dates, p.symbols, names6, lists6,
        p.fields["raw_open"], p.fields["raw_high"], p.fields["raw_low"], p.fields["raw_close"],
        p.fields["raw_pre_close"], p.fields["volume"], is_st_daily=st_clean, trade_status=ts_all,
    )
    m_f = _build_tradability_masks(
        p.dates, p.symbols, names6, lists6,
        p.fields["raw_open"], p.fields["raw_high"], p.fields["raw_low"], p.fields["raw_close"],
        p.fields["raw_pre_close"], p.fields["volume"], is_st_daily=st_future, trade_status=ts_all,
    )
    pan_c = MarketPanel(
        dates=p.dates, symbols=p.symbols, names=names6, industries=p.industries, list_dates=lists6,
        fields={k: v.copy() for k, v in p.fields.items()},
        tradable_buy=m_c["tradable_buy"], tradable_sell=m_c["tradable_sell"],
        is_suspended=m_c["is_suspended"], is_st=m_c["is_st"],
        is_limit_up=m_c["is_limit_up"], is_limit_down=m_c["is_limit_down"],
        is_new_listing=m_c["is_new_listing"], is_st_daily=m_c["is_st_daily"], open_tradable=m_c["open_tradable"],
    )
    pan_f = MarketPanel(
        dates=p.dates, symbols=p.symbols, names=names6, industries=p.industries, list_dates=lists6,
        fields={k: v.copy() for k, v in p.fields.items()},
        tradable_buy=m_f["tradable_buy"], tradable_sell=m_f["tradable_sell"],
        is_suspended=m_f["is_suspended"], is_st=m_f["is_st"],
        is_limit_up=m_f["is_limit_up"], is_limit_down=m_f["is_limit_down"],
        is_new_listing=m_f["is_new_listing"], is_st_daily=m_f["is_st_daily"], open_tradable=m_f["open_tradable"],
    )
    sig = np.tile(np.array([10.0, 5.0, 4.0, 3.0, 2.0, 1.0]), (8, 1))
    bt_c = backtest_factor_matrix(sig, pan_c, config=BacktestConfig(top_k_long_only=1, neutralize_industry_and_cap=False))
    bt_f = backtest_factor_matrix(sig, pan_f, config=BacktestConfig(top_k_long_only=1, neutralize_industry_and_cap=False))
    assert bt_c.long_only_daily_returns is not None and bt_f.long_only_daily_returns is not None
    assert np.isclose(bt_c.long_only_daily_returns[0], bt_f.long_only_daily_returns[0], atol=1e-12)
    assert bt_f.long_only_daily_returns[0] > 0.04
    # Historical slice before day 7 must see is_st[0] == False!
    assert not bool(pan_f.slice_as_of(str(p.dates[5])).is_st[0])

    # B-P1-02: Missing raw_close on exec_day=1 MUST NOT alter LS or LO returns when open_tradable is True.
    fields_nan_c = {k: v.copy() for k, v in p.fields.items()}
    fields_nan_c["raw_close"][1, 1] = np.nan
    m_nc = _build_tradability_masks(
        p.dates, p.symbols, names6, lists6,
        fields_nan_c["raw_open"], fields_nan_c["raw_high"], fields_nan_c["raw_low"], fields_nan_c["raw_close"],
        fields_nan_c["raw_pre_close"], fields_nan_c["volume"], is_st_daily=st_clean, trade_status=ts_all,
    )
    pan_nc = MarketPanel(
        dates=p.dates, symbols=p.symbols, names=names6, industries=p.industries, list_dates=lists6,
        fields=fields_nan_c, tradable_buy=m_nc["tradable_buy"], tradable_sell=m_nc["tradable_sell"],
        is_suspended=m_nc["is_suspended"], is_st=m_nc["is_st"],
        is_limit_up=m_nc["is_limit_up"], is_limit_down=m_nc["is_limit_down"],
        is_new_listing=m_nc["is_new_listing"], is_st_daily=m_nc["is_st_daily"], open_tradable=m_nc["open_tradable"],
    )
    bt_nc = backtest_factor_matrix(sig, pan_nc, config=BacktestConfig(top_k_long_only=1, neutralize_industry_and_cap=False))
    assert np.isclose(bt_c.ls_daily_returns[0], bt_nc.ls_daily_returns[0], atol=1e-12)
    assert bt_nc.long_only_daily_returns is not None
    assert np.isclose(bt_c.long_only_daily_returns[0], bt_nc.long_only_daily_returns[0], atol=1e-12)

    # 2. B-P1-05: Pre-panel cash dividend (2024-01-02, 1 RMB) + pre-panel 2-for-1 split (2024-02-01)
    #    MUST give identical 5.0% dv_ttm on 2024-03-01 whether panel starts Jan 2 or Mar 1!
    ev = {"600000.SH": [("2024-01-02", 1.0, 1.0), ("2024-02-01", 0.0, 2.0)]}
    dv_full = compute_causal_dv_ttm(
        np.array(["20240102", "20240201", "20240301"], dtype=object),
        np.array(["600000.SH"], dtype=object),
        np.array([[20.0], [10.0], [10.0]]),
        ev,
    )
    dv_late = compute_causal_dv_ttm(
        np.array(["20240301"], dtype=object),
        np.array(["600000.SH"], dtype=object),
        np.array([[10.0]]),
        ev,
    )
    assert np.isclose(dv_full[2, 0], 5.0, atol=1e-12)
    assert np.isclose(dv_late[0, 0], 5.0, atol=1e-12)

    # 3. B-P1-07: Single-stock suspension/resumption gap 10 -> NaN -> 9.10 MUST produce 0.0 excess return!
    p1 = make_synthetic_panel(n_days=8, n_stocks=4, seed=41, plant_reversal_signal=False)
    for k in ("open", "high", "low", "close", "vwap", "raw_open", "raw_high", "raw_low", "raw_close", "raw_pre_close"):
        p1.fields[k][:] = 10.0
    p1.fields["volume"][:] = 1e5
    p1.fields["open"][2, :] = np.nan
    p1.fields["raw_open"][2, :] = np.nan
    p1.fields["open"][3:, :] = 9.10
    p1.fields["raw_open"][3:, :] = 9.10
    p1.fields["close"][3:, :] = 9.10
    p1.fields["raw_close"][3:, :] = 9.10
    n4 = np.array([f"同步{i}" for i in range(4)], dtype=object)
    l4 = np.array(["20150101"] * 4, dtype=object)
    m4 = _build_tradability_masks(
        p1.dates, p1.symbols, n4, l4,
        p1.fields["raw_open"], p1.fields["raw_high"], p1.fields["raw_low"], p1.fields["raw_close"],
        p1.fields["raw_pre_close"], p1.fields["volume"],
    )
    pan_sync = MarketPanel(
        dates=p1.dates, symbols=p1.symbols, names=n4, industries=p1.industries, list_dates=l4,
        fields=p1.fields, tradable_buy=m4["tradable_buy"], tradable_sell=m4["tradable_sell"],
        is_suspended=m4["is_suspended"], is_st=m4["is_st"],
        is_limit_up=m4["is_limit_up"], is_limit_down=m4["is_limit_down"],
        is_new_listing=m4["is_new_listing"], is_st_daily=m4["is_st_daily"], open_tradable=m4["open_tradable"],
    )
    bt_sync = backtest_factor_matrix(
        np.ones((8, 4)),
        pan_sync,
        config=BacktestConfig(
            top_k_long_only=4, neutralize_industry_and_cap=False, rebalance_period=5,
            commission_buy_bps=0.0, commission_sell_bps=0.0,
        ),
    )
    assert np.isclose(bt_sync.excess_daily_returns[1], 0.0, atol=1e-12)

    # 4. B-P1-08: 2026-07-06 Main Board ST 10% limit rule vs pre-2026-07-06 5% limit rule.
    st_dates = np.array(["20260703", "20260707"], dtype=object)
    st_syms = np.array(["600000.SH"], dtype=object)
    st_names = np.array(["*ST样例"], dtype=object)
    st_lists = np.array(["20150101"], dtype=object)
    m_st = _build_tradability_masks(
        st_dates, st_syms, st_names, st_lists,
        raw_open=np.array([[9.40], [9.40]]),
        raw_high=np.array([[9.50], [9.50]]),
        raw_low=np.array([[9.40], [9.40]]),
        raw_close=np.array([[9.40], [9.40]]),
        raw_pre_close=np.array([[10.00], [10.00]]),
        vol=np.array([[1000.0], [1000.0]]),
    )
    assert not bool(m_st["tradable_sell"][0, 0]), "Before 2026-07-06, Main ST -6% hits 5% limit-down."
    assert bool(m_st["tradable_sell"][1, 0]), "From 2026-07-06, Main ST has 10% limit so -6% is sellable."

    # 5. B-P1-03, B-P1-04, B-P1-06, C-P1-06: Incremental extension freezes history, applies event dividends,
    #    refuses silent v1 upgrade, and refuses --max-stocks in-place overwrite.
    # Setup v2 snapshot with exact 10.15 -> 11.16 non-limit day & historical ST on day 3 (removed by day 6).
    p_old = pan_c.slice_by_indices(0, 7)
    p_old.fields["raw_pre_close"][1, 0] = 10.15
    p_old.fields["raw_open"][1, 0] = 11.16  # 10.15 * 1.10 = 11.165 -> tick 11.17, so 11.16 is buyable!
    p_old.tradable_buy[1, 0] = True
    p_old.tradable_buy[3, 0] = False  # historical ST day 3
    p_old.is_st_daily[3, 0] = True
    p_old.is_st[0] = False  # ST removed before end of old panel
    v2_in = tmp_path / "old_v2.npz"
    v2_out = tmp_path / "ext_v2.npz"
    save_panel_npz(p_old, v2_in)

    # Create cached BaoStock dataframe for day 7 (2024-01-11).
    next_d = str(p.dates[7])
    next_iso = f"{next_d[:4]}-{next_d[4:6]}-{next_d[6:8]}"
    cache_data = {}
    for sym in p_old.symbols:
        cache_data[str(sym)] = pd.DataFrame(
            [
                {
                    "date": next_iso,
                    "trade_date": next_d,
                    "open": 10.0,
                    "high": 10.2,
                    "low": 9.9,
                    "close": 10.0,
                    "preclose": 10.0,
                    "volume": 1e7,
                    "amount": 1e8,
                    "turn": 1.0,
                    "tradestatus": 1.0,
                    "pctChg": 0.0,
                    "peTTM": 12.0,
                    "pbMRQ": 1.5,
                    "psTTM": 2.0,
                    "isST": 0.0,
                }
            ]
        )
    cache_pkl = tmp_path / "bs_cache.pkl"
    with cache_pkl.open("wb") as fh:
        pickle.dump(cache_data, fh)

    # C-P1-06: max_stocks truncating in-place must raise ValueError.
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        upd_mod.extend_panel_via_baostock(
            v2_in, v2_in, end_date=next_iso, max_stocks=2, cache_pkl=cache_pkl, fetch_dividends=False
        )

    # B-P1-03 & B-P1-04: Frozen historical masks + exact event-based dividend on appended day!
    div_ext = {str(p_old.symbols[0]): [(next_iso, 1.0, 1.0)]}
    ext_panel = upd_mod.extend_panel_via_baostock(
        v2_in, v2_out, end_date=next_iso, cache_pkl=cache_pkl, dividend_records=div_ext, fetch_dividends=False
    )
    np.testing.assert_array_equal(ext_panel.tradable_buy[:7], p_old.tradable_buy)
    np.testing.assert_array_equal(ext_panel.tradable_sell[:7], p_old.tradable_sell)
    assert np.isclose(ext_panel.fields["dv_ttm"][7, 0], 10.0, atol=1e-8)

    # B-P1-06: Legacy v1 snapshot refused by default unless allow_legacy_v1=True.
    v1_in = tmp_path / "legacy_v1.npz"
    with np.load(str(v2_in), allow_pickle=False) as d_in:
        np.savez_compressed(str(v1_in), **{k: d_in[k] for k in d_in.files if k != "__metadata_json__"})
    with pytest.raises(ValueError, match="legacy schema v1"):
        upd_mod.extend_panel_via_baostock(
            v1_in, tmp_path / "bad_v1_ext.npz", end_date=next_iso, cache_pkl=cache_pkl, fetch_dividends=False
        )
