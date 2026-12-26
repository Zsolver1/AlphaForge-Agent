"""PIT zero-lookahead, BaoStock data integrity, open-auction limits, and buffered Long-Only tests."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    backtest_expression,
    backtest_factor_matrix,
    evaluate_expression,
    make_synthetic_panel,
    neutralize_cross_section,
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

    # 1. Verify exact circ_mv (10,000 RMB) and non-NaN log_mv restoration.
    assert np.all(np.isfinite(panel.fields["circ_mv"]))
    assert np.all(np.isfinite(panel.fields["total_mv"]))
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
    expected_ret_day24 = (raw_open[exec_day + 1, 0] / raw_open[exec_day, 0] - 1.0) - 0.0020
    assert bt_flat.long_only_daily_returns[exec_day - 1] > 0.08
    assert np.isclose(bt_flat.long_only_daily_returns[exec_day - 1], expected_ret_day24, atol=1e-4)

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
