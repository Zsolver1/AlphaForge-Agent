"""Comprehensive PR #3 tests: immutable PIT FactorPoolSnapshot, rolling shrunk ICIR, controlled ablation, and cross-surface parity."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from alphaforge import cli as cli_mod
from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    FactorStructureHook,
    ScriptedBackend,
)
from alphaforge.harness import mcp_server as mcp_mod
from alphaforge.sandbox import (
    BacktestConfig,
    PoolFactor,
    UserPreference,
    backtest_expression,
    counterfactual_ablate_factor,
    counterfactual_reweight,
    default_starter_pool,
    evaluate_pit_pool_ablation_long_only,
    explain_why_not_recommended,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    save_panel_npz,
    score_stock,
)


def _create_legacy_db(db_path: Path) -> None:
    """Create a pre-PR3 SQLite ledger without evaluated_asof/admitted_asof/factor_daily_ic."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE factors (
            factor_id TEXT PRIMARY KEY,
            parent_id TEXT,
            lane TEXT NOT NULL,
            category TEXT NOT NULL,
            name TEXT NOT NULL,
            expression TEXT NOT NULL,
            ast_hash TEXT NOT NULL,
            hypothesis TEXT,
            rank_ic REAL,
            icir REAL,
            ls_sharpe REAL,
            excess_ann_return REAL,
            turnover REAL,
            coverage REAL,
            max_corr REAL,
            conflict_peer_id TEXT,
            stage TEXT NOT NULL,
            wall_reason TEXT NOT NULL,
            epoch INTEGER NOT NULL,
            in_pool INTEGER NOT NULL DEFAULT 0,
            returns_json TEXT,
            created_at REAL NOT NULL
        );
        CREATE TABLE traces (
            episode_id TEXT PRIMARY KEY,
            task_type TEXT NOT NULL,
            prompt TEXT NOT NULL,
            model_id TEXT,
            skill_ids_json TEXT,
            turns_json TEXT NOT NULL,
            final_answer TEXT,
            reward REAL,
            success INTEGER NOT NULL DEFAULT 0,
            meta_json TEXT,
            created_at REAL NOT NULL
        );
        INSERT INTO factors VALUES (
            'legacy_f1', NULL, 'explore', 'liquidity', 'Legacy Amihud',
            'rank(-ts_mean(abs(returns) / (amount + 1.0), 20))', 'legacy_hash_1', 'hyp',
            0.03, 1.8, 1.2, 0.1, 0.25, 0.95, 0.2, NULL, 'qualified', 'clear', 1, 1, '[0.01, -0.005]', 1700000000.0
        );
        INSERT INTO traces VALUES (
            'ep_legacy', 'ask_stock', 'q', 'm', '[]', '[]', 'ans', 1.0, 1, '{}', 1700000000.0
        );
        """
    )
    conn.commit()
    conn.close()


def test_legacy_sqlite_migration_idempotent_and_pit_excludes_undated_rows(tmp_path: Path) -> None:
    """Opening a legacy DB migrates idempotently, preserves legacy rows/traces, and excludes undated factors from strict PIT."""
    db_path = tmp_path / "legacy_ledger.db"
    _create_legacy_db(db_path)

    s1 = AlphaStore(db_path)
    # Legacy API still sees legacy_f1 and existing traces.
    assert [f.factor_id for f in s1.get_pool_factors()] == ["legacy_f1"]
    assert s1.conn.execute("SELECT COUNT(*) FROM traces WHERE episode_id = 'ep_legacy'").fetchone()[0] == 1

    # Strict PIT snapshot MUST NOT invent an admission date for undated legacy_f1.
    snap = s1.get_pool_snapshot("20250101", include_starters=True)
    assert "legacy_f1" not in [f.factor_id for f in snap.factors]
    assert len(snap.factors) == len(default_starter_pool())
    assert snap.epoch == 0
    s1.close()

    # Reopening is idempotent.
    s2 = AlphaStore(db_path)
    assert [f.factor_id for f in s2.get_pool_factors()] == ["legacy_f1"]
    s2.close()


def test_pit_snapshot_realization_boundary_rolling_icir_and_zero_future_drift() -> None:
    """Realized IC boundary (T+2 open for delay=1), exact rolling shrunk ICIR, immutability, and 1e-12 zero future drift."""
    panel = make_synthetic_panel(n_days=220, n_stocks=36, seed=42, plant_reversal_signal=True)
    cfg_d1 = BacktestConfig(execution_delay=1)
    cfg_d2 = BacktestConfig(execution_delay=2)

    expr_a = "rank(-ts_mean(abs(returns) / (amount + 1.0), 20))"
    expr_future = "rank(-ts_mean((close - vwap) / (vwap + 0.0001), 15))"

    # Verify BacktestResult.realized_dates aligns strictly to open[t + delay + 1] (T+2 for delay=1, T+3 for delay=2).
    is_cut = 130
    bt_is = backtest_expression(expr_a, panel.slice_by_indices(0, is_cut), config=cfg_d1)
    assert bt_is.realized_dates is not None
    assert str(bt_is.dates[0]) == str(panel.dates[0])
    assert str(bt_is.realized_dates[0]) == str(panel.dates[2])
    assert str(bt_is.realized_dates[-1]) == str(panel.dates[is_cut - 1])

    bt_d2 = backtest_expression(expr_a, panel.slice_by_indices(0, is_cut), config=cfg_d2)
    assert bt_d2.realized_dates is not None
    assert str(bt_d2.realized_dates[0]) == str(panel.dates[3])

    # Record & admit factor_a strictly at panel.dates[is_cut - 1].
    store = AlphaStore(":memory:")
    adm_date = str(panel.dates[is_cut - 1])
    fid_a, _, admitted = store.record_factor(
        bt_is,
        name="Amihud-20D",
        category="liquidity",
        fixed_factor_id="ev_amihud20",
        force_admit=True,
        evaluated_asof=adm_date,
        admitted_asof=adm_date,
        evaluation_key="csi_v1",
    )
    assert fid_a == "ev_amihud20" and admitted is True

    # Before admitted_asof, ev_amihud20 MUST NOT appear in PIT snapshot!
    snap_before = store.get_pool_snapshot(str(panel.dates[is_cut - 2]), include_starters=True)
    assert "ev_amihud20" not in [f.factor_id for f in snap_before.factors]

    # At admitted_asof, ev_amihud20 appears alongside all 6 starters (additive continuity!).
    snap_d = store.get_pool_snapshot(adm_date, window=60, min_obs=20, shrinkage=20.0, include_starters=True)
    assert len(snap_d.factors) == 7
    assert snap_d.epoch == 1
    ev_a = snap_d.evidence_for("ev_amihud20")
    assert ev_a is not None and ev_a.admitted_asof == adm_date and ev_a.last_realized_at <= adm_date

    # Exact rolling shrunk RankICIR arithmetic verification.
    ic_rows = store.conn.execute(
        "SELECT rank_ic FROM factor_daily_ic WHERE factor_id = ? AND realized_at <= ? AND rank_ic IS NOT NULL "
        "ORDER BY realized_at DESC, signal_date DESC LIMIT 60",
        ("ev_amihud20", adm_date),
    ).fetchall()
    ics = np.asarray([float(r[0]) for r in ic_rows], dtype=np.float64)
    exp_icir = math.sqrt(242.0) * float(np.mean(ics)) / float(np.std(ics, ddof=1))
    exp_shrunk = (ics.size / (ics.size + 20.0)) * exp_icir
    exp_w = float(np.clip(exp_shrunk / 2.0, -3.0, 3.0))
    assert np.isclose(ev_a.weight, exp_w, atol=1e-12)

    # Snapshot is genuinely frozen/immutable.
    with pytest.raises(FrozenInstanceError):
        snap_d.epoch = 999  # type: ignore[misc]

    # Capture historical score & recommendation at adm_date BEFORE future admissions & IC updates.
    sym0 = str(panel.symbols[0])
    card_before = score_stock(panel, sym0, snapshot=snap_d, as_of_date=adm_date)
    rec_before = recommend_stocks(panel, snapshot=snap_d, as_of_date=adm_date, preference=UserPreference(style="balanced", top_k=5))

    # Now append newly realized future IC history AND admit a future factor at panel.dates[200]!
    bt_full = backtest_expression(expr_a, panel, config=cfg_d1)
    added = store.refresh_factor_ic_history("ev_amihud20", bt_full)
    assert added > 0
    # Conflicting historical revision must raise unless allow_revision=True.
    bad_bt = replace(bt_is, daily_rank_ic=bt_is.daily_rank_ic + 0.5)
    with pytest.raises(ValueError, match="Conflicting historical IC"):
        store.refresh_factor_ic_history("ev_amihud20", bad_bt)

    bt_fut = backtest_expression(expr_future, panel, config=cfg_d1)
    store.record_factor(
        bt_fut,
        name="Future-VWAP",
        category="price_volume",
        fixed_factor_id="ev_future_vwap",
        force_admit=True,
        evaluated_asof=str(panel.dates[-1]),
        admitted_asof=str(panel.dates[-1]),
        evaluation_key="csi_v1",
    )

    # Historical snapshot, score, and Top-K at `adm_date` MUST remain 1e-12 invariant!
    snap_d_after = store.get_pool_snapshot(adm_date, window=60, min_obs=20, shrinkage=20.0, include_starters=True)
    assert snap_d_after.snapshot_id == snap_d.snapshot_id
    assert snap_d_after == snap_d
    card_after = score_stock(panel, sym0, snapshot=snap_d_after, as_of_date=adm_date)
    rec_after = recommend_stocks(panel, snapshot=snap_d_after, as_of_date=adm_date, preference=UserPreference(style="balanced", top_k=5))
    assert abs(card_after.score - card_before.score) < 1e-12
    assert [r.ts_code for r in rec_after.recommendations] == [r.ts_code for r in rec_before.recommendations]

    # Verify zero positive floor on insufficient observations / zero-variance IC!
    store.conn.execute(
        """
        INSERT INTO factors VALUES (
            'ev_const_ic', NULL, 'explore', 'value', 'ConstIC', 'rank(close)', 'h_const', '',
            0.01, 0.0, 0.0, 0.0, 0.1, 1.0, 0.0, NULL, 'qualified', 'clear', 2, 1, '[0.0]', ?, ?, ?, 'csi_v1'
        )
        """,
        (time.time(), adm_date, adm_date),
    )
    for i in range(25):
        store.conn.execute(
            "INSERT INTO factor_daily_ic VALUES (?, ?, ?, ?, ?)",
            ("ev_const_ic", str(panel.dates[i]), str(panel.dates[i + 2]), 0.05, 0.0),
        )
    store.conn.commit()
    snap_zv = store.get_pool_snapshot(adm_date, window=60, min_obs=20, include_starters=True)
    ev_zv = snap_zv.evidence_for("ev_const_ic")
    assert ev_zv is not None and ev_zv.source == "zero_variance" and ev_zv.weight == 0.0


def test_controlled_ablation_analytic_identity_cgir_freeze_and_reweight_invariance() -> None:
    """Single-factor ablation matches exact analytic identity, freezes CGIR target, and fixes P0 reweight/ST/empty bugs."""
    panel = make_synthetic_panel(n_days=160, n_stocks=36, seed=19, plant_reversal_signal=True)
    as_of = str(panel.dates[130])
    sym0 = str(panel.symbols[0])

    # 1. Confirmed P0 fix: same-style counterfactual_reweight MUST be 100% invariant with custom channel/MMR/backfill settings.
    custom_pref = UserPreference(
        style="balanced",
        enabled_channels=("ch_style_value",),
        use_dynamic_backfill=False,
        use_mmr=False,
        recall_budget=12,
        top_k=5,
    )
    r_base = recommend_stocks(panel, as_of_date=as_of, preference=custom_pref)
    cf_same = counterfactual_reweight(panel, r_base, new_style="balanced")
    assert cf_same["entered"] == [] and cf_same["dropped"] == []
    assert [x["ts_code"] for x in cf_same["new_result"]["recommendations"]] == [r.ts_code for r in r_base.recommendations]

    # 2. Confirmed P1 fix: explain_why_not_recommended does not crash on empty industry-filtered recommendation.
    r_empty = recommend_stocks(panel, as_of_date=as_of, preference=UserPreference(preferred_industries=("NON_EXISTENT",)))
    wn_empty = explain_why_not_recommended(panel, r_empty, sym0)
    assert wn_empty["already_recommended"] is False and wn_empty["in_recall_pool"] is False

    # 3. Confirmed P0 fix: mutating future daily ST status after reveal exit must leave historical reveal market_return invariant!
    st_daily_a = np.zeros((panel.n_days, panel.n_stocks), dtype=bool)
    st_daily_b = st_daily_a.copy()
    st_daily_b[145:, 1::2] = True  # Future ST changes well after as_of=130 and reveal exit=136
    p_a = replace(panel, is_st_daily=st_daily_a, is_st=st_daily_a[-1].copy())
    p_b = replace(panel, is_st_daily=st_daily_b, is_st=st_daily_b[-1].copy())
    sc_a = score_stock(p_a, sym0, as_of_date=as_of, reveal_horizon=5)
    sc_b = score_stock(p_b, sym0, as_of_date=as_of, reveal_horizon=5)
    assert sc_a.time_machine is not None and sc_b.time_machine is not None
    assert abs(sc_a.score - sc_b.score) < 1e-12
    assert abs(sc_a.time_machine.market_return - sc_b.time_machine.market_return) < 1e-12

    # 4. Exact single-factor ablation analytic identity: Delta S_f == (a_f / (W - a_f)) * (100 * p_f - S).
    evolved_pf = PoolFactor(
        factor_id="ev_amihud20",
        name="Amihud-20D",
        expression="rank(-ts_mean(abs(returns) / (amount + 1.0), 20))",
        weight=1.25,
        category="microstructure",
    )
    inactive_pf = PoolFactor(
        factor_id="ev_zero_w",
        name="InactiveFactor",
        expression="rank(close)",
        weight=0.0,
        category="price_volume",
    )
    pool = list(default_starter_pool()) + [evolved_pf, inactive_pf]
    full_card = score_stock(panel, sym0, pool=pool, as_of_date=as_of)

    ab = counterfactual_ablate_factor(
        panel,
        factor_id="ev_amihud20",
        symbol=sym0,
        pool=pool,
        as_of_date=as_of,
        preference=UserPreference(style="defensive_value", top_k=5),
    )
    assert ab["status"] == "ok"
    c_ev = next(c for c in full_card.contributions if c.factor_id == "ev_amihud20")
    assert c_ev.percentile is not None
    active_weights = sum(
        abs(c.weight) for c in full_card.contributions if c.percentile is not None and abs(c.weight) > 1e-12
    )
    a_f = abs(c_ev.weight)
    expected_delta = (a_f / (active_weights - a_f)) * (100.0 * c_ev.percentile - full_card.score)
    assert np.isclose(ab["score"]["delta_points"], expected_delta, atol=1e-5)

    # Inactive zero-weight factor reports status='inactive' and exact 0.0 delta.
    ab_zero = counterfactual_ablate_factor(panel, factor_id="ev_zero_w", symbol=sym0, pool=pool, as_of_date=as_of)
    assert ab_zero["status"] == "inactive" and ab_zero["score"]["delta_points"] == 0.0

    # Unknown / future factor ID rejected cleanly.
    with pytest.raises(ValueError, match="not uniquely present"):
        counterfactual_ablate_factor(panel, factor_id="future_unknown_id", symbol=sym0, pool=pool, as_of_date=as_of)

    # Controlled CGIR ablation: removing the sole factor in `microstructure` freezes improve_dim and flags cgir_target_eliminated!
    ab_cgir = counterfactual_ablate_factor(
        panel,
        factor_id="ev_amihud20",
        symbol=sym0,
        pool=pool,
        as_of_date=as_of,
        preference=UserPreference(style="balanced", anchor_symbol=sym0, improve_dim="microstructure", top_k=5),
    )
    assert ab_cgir["cgir_target_eliminated"] is True
    assert ab_cgir["recommendation"]["improve_dim"] == "microstructure"


def test_walk_forward_pit_long_only_ablation_and_cross_surface_parity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Walk-forward PIT Long-Only attribution, strict agent cutoff, scoped hook, CLI/MCP parity, and headless UI import."""
    panel = make_synthetic_panel(n_days=190, n_stocks=32, seed=29, plant_reversal_signal=True)
    npz_path = tmp_path / "panel.npz"
    save_panel_npz(panel, npz_path)
    ledger_path = tmp_path / "ledger.db"
    store = AlphaStore(ledger_path)

    is_cut = 110
    adm_date = str(panel.dates[is_cut - 1])
    bt_is = backtest_expression("rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", panel.slice_by_indices(0, is_cut))
    store.record_factor(
        bt_is,
        name="Amihud-20D",
        category="liquidity",
        fixed_factor_id="ev_amihud20",
        force_admit=True,
        evaluated_asof=adm_date,
        admitted_asof=adm_date,
    )
    # Refresh full causal IC history so every OOS date D uses strictly realized_at <= D.
    bt_all = backtest_expression("rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", panel)
    store.refresh_factor_ic_history("ev_amihud20", bt_all)

    # Also admit a FUTURE factor at panel.dates[-1] to verify strict cutoff isolation!
    fut_date = str(panel.dates[-1])
    bt_fut = backtest_expression("rank(-ts_mean((close - vwap) / (vwap + 0.0001), 15))", panel)
    store.record_factor(
        bt_fut,
        name="Future-VWAP",
        category="price_volume",
        fixed_factor_id="ev_future_only",
        force_admit=True,
        evaluated_asof=fut_date,
        admitted_asof=fut_date,
    )

    # 1. Walk-forward PIT buffered Long-Only portfolio attribution.
    lo_attr = evaluate_pit_pool_ablation_long_only(
        panel,
        store,
        factor_id="ev_amihud20",
        oos_start_idx=120,
        oos_end_idx=185,
        bt_cfg=BacktestConfig(top_k_long_only=10, rebalance_period=5, hold_buffer_ratio=0.5),
    )
    assert lo_attr["n_oos_days"] > 40
    assert lo_attr["n_days_factor_active"] > 0
    assert "delta" in lo_attr and "excess_sharpe" in lo_attr["delta"]

    # 2. Strict cutoff AlphaForgeAgent: CANNOT see ev_future_only when cutoff == eval_date < fut_date!
    eval_date = str(panel.dates[140])
    sym0 = str(panel.symbols[0])
    hook = FactorStructureHook(store=store, as_of_date=eval_date)
    assert "ev_future_only" not in hook._indexed_pool_ids
    assert "ev_amihud20" in hook._indexed_pool_ids

    agent = AlphaForgeAgent(
        panel,
        store=store,
        strict_as_of_cutoff=eval_date,
        default_as_of_date=eval_date,
        use_pit_pool=True,
        pre_tool_hooks=[hook],
        max_turns=5,
    )
    ep = agent.run_episode(
        "检查快照并做单因子剥离反事实",
        ScriptedBackend(
            [
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym0, "as_of_date": eval_date}}),
                json.dumps({"action": "tool", "tool": "recommend_stocks", "args": {"style": "defensive_value", "top_k": 5, "as_of_date": eval_date}}),
                json.dumps({"action": "tool", "tool": "counterfactual_check", "args": {"mode": "ablate_factor", "factor_id": "ev_amihud20", "symbol": sym0}}),
                json.dumps({"action": "final", "answer": "已完成 PIT 归因 {{E1}}，仅供参考。", "evidence_ids": ["E1"]}),
            ]
        ),
        task_type="recommend_stocks",
        record_trace=False,
    )
    assert ep.success is True
    sc_res = ep.artifacts["scorecards"][0]
    ab_res = ep.artifacts["counterfactuals"][0]
    assert sc_res["n_factors_total"] == 7  # 6 starters + ev_amihud20 (NOT ev_future_only!)
    assert ab_res["factor_id"] == "ev_amihud20" and ab_res["status"] == "ok"

    # Unknown counterfactual mode rejected cleanly (no silent fallthrough).
    bad_cf = agent.execute_tool("counterfactual_check", {"mode": "bogus_mode"}, ep.artifacts)
    assert bad_cf["ok"] is False and "Unknown counterfactual mode" in bad_cf["error"]

    # 3. Cross-surface parity: CLI `--ledger --pit-pool --ablate-factor` matches Python & Agent identically!
    store.close()
    rc = cli_mod.main(
        [
            "score",
            sym0,
            "--data",
            str(npz_path),
            "--ledger",
            str(ledger_path),
            "--as-of",
            eval_date,
            "--pit-pool",
            "--ablate-factor",
            "ev_amihud20",
        ]
    )
    assert rc == 0
    cli_sc = json.loads(capsys.readouterr().out)
    assert cli_sc["snapshot_id"] == sc_res["snapshot_id"]
    assert cli_sc["score"] == sc_res["score"]
    assert cli_sc["ablation"]["score"]["delta_points"] == ab_res["score"]["delta_points"]

    rc_rec = cli_mod.main(
        [
            "recommend",
            "--style",
            "defensive_value",
            "--top-k",
            "5",
            "--data",
            str(npz_path),
            "--ledger",
            str(ledger_path),
            "--as-of",
            eval_date,
            "--pit-pool",
            "--ablate-factor",
            "ev_amihud20",
            "--json",
        ]
    )
    assert rc_rec == 0
    cli_rec = json.loads(capsys.readouterr().out)
    assert cli_rec["snapshot_id"] == sc_res["snapshot_id"]
    assert cli_rec["ablation"]["recommendation"]["overlap_at_k"] == ab_res["recommendation"]["overlap_at_k"]

    # Explicit missing --ledger fails closed.
    with pytest.raises(FileNotFoundError, match="Explicitly specified --ledger"):
        cli_mod.main(["score", sym0, "--data", str(npz_path), "--ledger", str(tmp_path / "missing.db")])

    # MCP server explicit missing data fails closed (when fastmcp is absent or present).
    try:
        mcp_mod.create_mcp_server(data_path=str(tmp_path / "no_such_panel.npz"), ledger_path=str(ledger_path))
    except (ImportError, FileNotFoundError):
        pass

    # 4. Headless UI import succeeds cleanly and renders pure-Python PIT cards.
    import alphaforge.ui.app as ui_app

    store2 = AlphaStore(ledger_path)
    snap2 = store2.get_pool_snapshot(eval_date, include_starters=True)
    card2 = score_stock(panel, sym0, snapshot=snap2, as_of_date=eval_date)
    strip_html = ui_app.build_pit_snapshot_strip_html(snap2)
    attr_html = ui_app.build_evolved_attribution_html(snap2, card2)
    ab_html = ui_app.build_ablation_summary_html(ab_res)
    assert snap2.snapshot_id[:8] in strip_html
    assert "ev_amihud20" in attr_html
    assert "ΔScore" in ab_html
    store2.close()


def test_pr3_audit_p0_p1_p2_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Adversarial regression suite locking every P0/P1/P2 finding from the independent read-only audit."""
    import sys
    import types

    panel = make_synthetic_panel(n_days=200, n_stocks=30, seed=42, plant_reversal_signal=True)
    sym0 = str(panel.symbols[0])
    d_hist = str(panel.dates[120])
    d_fut = str(panel.dates[180])

    store = AlphaStore(":memory:")
    hist_panel = panel.slice_as_of(d_hist)
    fut_panel = panel.slice_as_of(d_fut)
    bt_hist = backtest_expression("rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", hist_panel)
    bt_fut = backtest_expression("rank(-ts_mean((close - vwap) / (vwap + 0.0001), 15))", fut_panel)

    store.record_factor(
        bt_hist,
        name="HistAmihud",
        category="liquidity",
        fixed_factor_id="f_hist",
        force_admit=True,
        evaluated_asof=d_hist,
        admitted_asof=d_hist,
    )
    store.record_factor(
        bt_fut,
        name="FutVWAP",
        category="price_volume",
        fixed_factor_id="f_fut",
        force_admit=True,
        evaluated_asof=d_fut,
        admitted_asof=d_fut,
    )

    # P0-1: Future snapshot MUST be rejected on an earlier market panel even when as_of_date is omitted or "latest"!
    fut_snap = store.get_pool_snapshot(d_fut, include_starters=True)
    with pytest.raises(ValueError, match="does not match resolved panel trading date"):
        score_stock(hist_panel, sym0, snapshot=fut_snap)
    with pytest.raises(ValueError, match="does not match resolved panel trading date"):
        recommend_stocks(hist_panel, snapshot=fut_snap, as_of_date="latest")
    with pytest.raises(ValueError, match="does not match resolved panel trading date"):
        counterfactual_ablate_factor(hist_panel, factor_id="f_fut", symbol=sym0, snapshot=fut_snap)

    # P0-2: Historical CLI `score --ledger ... --as-of <past>` auto-activates PIT (same baseline with or without --ablate-factor).
    npz_path = tmp_path / "p_audit.npz"
    save_panel_npz(panel, npz_path)
    panel_disk = load_panel_npz(npz_path)
    bt_hist_disk = backtest_expression("rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", panel_disk.slice_as_of(d_hist))
    bt_fut_disk = backtest_expression("rank(-ts_mean((close - vwap) / (vwap + 0.0001), 15))", panel_disk.slice_as_of(d_fut))
    db_path = tmp_path / "ledger_audit.db"
    s_disk = AlphaStore(db_path)
    s_disk.record_factor(bt_hist_disk, name="HistAmihud", category="liquidity", fixed_factor_id="f_hist", force_admit=True, evaluated_asof=d_hist, admitted_asof=d_hist)
    s_disk.record_factor(bt_fut_disk, name="FutVWAP", category="price_volume", fixed_factor_id="f_fut", force_admit=True, evaluated_asof=d_fut, admitted_asof=d_fut)
    s_disk.close()

    assert cli_mod.main(["score", sym0, "--data", str(npz_path), "--ledger", str(db_path), "--as-of", d_hist]) == 0
    out_auto = json.loads(capsys.readouterr().out)
    assert cli_mod.main(["score", sym0, "--data", str(npz_path), "--ledger", str(db_path), "--as-of", d_hist, "--pit-pool"]) == 0
    out_pit = json.loads(capsys.readouterr().out)
    assert out_auto["score"] == out_pit["score"] and out_auto["n_factors_total"] == 7

    # P0-3 & P2-4: Agent with use_pit_pool=True & default_as_of_date=d_hist scopes research tools + unscoped hook + advertises ablate_factor.
    unscoped_hook = FactorStructureHook(store=store)
    assert "f_fut" in unscoped_hook._indexed_pool_ids  # Initially unscoped!
    ag = AlphaForgeAgent(panel, store=store, use_pit_pool=True, default_as_of_date=d_hist, pre_tool_hooks=[unscoped_hook])
    assert "f_fut" not in unscoped_hook._indexed_pool_ids  # Automatically scoped to d_hist!
    assert "ablate_factor" in ag.build_system_prompt("test", "recommend_stocks")[0]
    insp = ag.execute_tool("inspect_pool", {}, {})["result"]
    assert insp["pool_size"] == 1
    assert store.get_factor_expression("f_fut", as_of_date=d_hist) is None

    # P0-4: Pinned future snapshot rejected at construction; commit_factor blocks future admitted_asof & already-future-admitted factor.
    with pytest.raises(ValueError, match="LOOKAHEAD_BLOCKED"):
        AlphaForgeAgent(panel, store=store, strict_as_of_cutoff=d_hist, pinned_snapshot=fut_snap)
    ag_strict = AlphaForgeAgent(panel, store=store, strict_as_of_cutoff=d_hist, default_as_of_date=d_hist)
    res_commit_fut_date = ag_strict.execute_tool("commit_factor", {"factor_id": "f_hist", "admitted_asof": d_fut}, {})
    assert res_commit_fut_date["ok"] is False and "LOOKAHEAD_BLOCKED" in res_commit_fut_date["message"]
    res_commit_already_fut = ag_strict.execute_tool("commit_factor", {"factor_id": "f_fut"}, {})
    assert res_commit_already_fut["ok"] is False and "LOOKAHEAD_BLOCKED" in res_commit_already_fut["message"]

    # P0-5 & P0-6: Inferred PIT dates ignore future correlation walls; later admission does NOT erase historical AST visibility!
    s_wall = AlphaStore(":memory:", min_abs_icir=0.0, max_turnover=2.0, min_coverage=0.0)
    bt_h_only = backtest_expression("rank(-returns)", hist_panel)
    bt_f_same = backtest_expression("rank(-returns)", fut_panel)
    s_wall.record_factor(bt_h_only, name="H_eval", fixed_factor_id="h_eval", auto_admit_if_qualified=False)
    # Admit future factor with identical PnL at d_fut.
    s_wall.record_factor(bt_f_same, name="F_fut", fixed_factor_id="f_fut_same", force_admit=True)
    # Implicit admit_factor("h_eval") uses inferred eval_asof (d_hist) and MUST NOT be blocked by f_fut_same!
    ok_adm, msg_adm = s_wall.admit_factor("h_eval")
    assert ok_adm, f"Future peer must not block historical admission: {msg_adm}"
    # Now re-admit another factor evaluated at d_hist but admitted at d_fut -> still visible at d_hist via has_ast_hash!
    bt_delayed = backtest_expression("rank(close)", hist_panel)
    s_wall.record_factor(bt_delayed, name="Delayed", fixed_factor_id="f_delayed", auto_admit_if_qualified=False)
    assert s_wall.has_ast_hash(bt_delayed.ast_hash, as_of_date=d_hist) == "f_delayed"
    ok_del, _ = s_wall.admit_factor("f_delayed", admitted_asof=d_fut)
    assert ok_del
    assert s_wall.has_ast_hash(bt_delayed.ast_hash, as_of_date=d_hist) == "f_delayed"

    # P0-7, P0-8, P2-1, P2-2: Identity check, reversed/mismatched validation, atomic rollback on conflict, LS-only revision, full snapshot_id hash!
    with pytest.raises(ValueError, match="does not match stored factor"):
        store.refresh_factor_ic_history("f_hist", backtest_expression("rank(open)", fut_panel))
    bad_rev_bt = replace(
        bt_fut,
        dates=bt_fut.dates[::-1],
        realized_dates=bt_fut.realized_dates[::-1],
        daily_rank_ic=bt_fut.daily_rank_ic[::-1],
        ls_daily_returns=bt_fut.ls_daily_returns[::-1],
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        store.record_factor(bad_rev_bt, name="Reversed", evaluated_asof=d_hist)

    # Atomic rollback: insert a valid missing row BEFORE hitting a conflict on an existing finite row -> ZERO partial writes survive!
    bt_full_amihud = backtest_expression("rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", panel)
    ic_conflict = bt_full_amihud.daily_rank_ic.copy()
    assert np.isfinite(ic_conflict[30])
    ic_conflict[30] = float(ic_conflict[30]) + 0.25
    store.conn.execute("DELETE FROM factor_daily_ic WHERE factor_id = 'f_hist' AND signal_date = ?", (str(bt_hist.dates[25]),))
    store.conn.commit()
    count_before = store.conn.execute("SELECT COUNT(*) FROM factor_daily_ic WHERE factor_id = 'f_hist'").fetchone()[0]
    with pytest.raises(ValueError, match="Conflicting historical IC"):
        store.refresh_factor_ic_history("f_hist", replace(bt_full_amihud, daily_rank_ic=ic_conflict))
    assert store.conn.in_transaction is False
    count_after = store.conn.execute("SELECT COUNT(*) FROM factor_daily_ic WHERE factor_id = 'f_hist'").fetchone()[0]
    assert count_after == count_before, "Failed refresh MUST roll back completely!"

    # P2-2: LS-return-only revision is detected and applied under allow_revision=True.
    store.refresh_factor_ic_history("f_hist", bt_hist)  # restore row 25
    ls_mod = bt_hist.ls_daily_returns.copy()
    ls_mod[30] = float(ls_mod[30]) + 0.05
    with pytest.raises(ValueError, match="Conflicting historical IC/return"):
        store.refresh_factor_ic_history("f_hist", replace(bt_hist, ls_daily_returns=ls_mod))
    n_rev = store.refresh_factor_ic_history("f_hist", replace(bt_hist, ls_daily_returns=ls_mod), allow_revision=True)
    assert n_rev == 1
    # Restore original true LS return before testing refresh_pool_ic_history.
    assert store.refresh_factor_ic_history("f_hist", bt_hist, allow_revision=True) == 1

    # P1-1: Disjoint date ranges with identical numerical returns produce 0.0 correlation (not 1.0!).
    s_disj = AlphaStore(":memory:", min_abs_icir=0.0, max_turnover=2.0, min_coverage=0.0)
    bt_early = backtest_expression("rank(-returns)", panel.slice_by_indices(0, 50))
    bt_late = backtest_expression("rank(-returns)", panel.slice_by_indices(100, 150))
    # Force identical numerical return arrays on completely disjoint trading dates!
    bt_late_same_nums = replace(bt_late, ls_daily_returns=bt_early.ls_daily_returns[: len(bt_late.ls_daily_returns)].copy())
    s_disj.record_factor(bt_early, name="Early", fixed_factor_id="f_early", force_admit=True)
    diag_disj = s_disj.diagnose_backtest(bt_late_same_nums)
    assert diag_disj.max_corr == 0.0

    # P1-2: refresh_pool_ic_history + max_staleness_days + P2-1 full evidence hash!
    updated_map = store.refresh_pool_ic_history(panel, as_of_date=d_fut)
    assert updated_map["f_hist"] > 0
    snap_stale = store.get_pool_snapshot(str(panel.dates[-1]), max_staleness_days=1, include_starters=True)
    ev_stale = snap_stale.evidence_for("f_hist")
    assert ev_stale is not None and ev_stale.source == "stale_ic" and ev_stale.weight == 0.0

    # P2-1: Changing mean_rank_ic while weight stays clipped at 3.0 MUST change snapshot_id!
    s_hash = AlphaStore(":memory:")
    s_hash.conn.execute(
        "INSERT INTO factors VALUES ('f_clip', NULL, 'explore', 'value', 'Clip', 'rank(close)', 'h_c', '', "
        "0.2, 5.0, 2.0, 0.1, 0.1, 1.0, 0.0, NULL, 'qualified', 'clear', 1, 1, '[0.0]', ?, ?, ?, NULL)",
        (time.time(), d_hist, d_hist),
    )
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.01, size=30)
    for i in range(30):
        s_hash.conn.execute(
            "INSERT INTO factor_daily_ic VALUES ('f_clip', ?, ?, ?, 0.0)",
            (str(panel.dates[i]), str(panel.dates[i + 2]), float(0.25 + noise[i])),
        )
    s_hash.conn.commit()
    id1 = s_hash.get_pool_snapshot(d_hist, include_starters=False).snapshot_id
    s_hash.conn.execute("UPDATE factor_daily_ic SET rank_ic = rank_ic + 0.10 WHERE factor_id = 'f_clip'")
    s_hash.conn.commit()
    id2 = s_hash.get_pool_snapshot(d_hist, include_starters=False).snapshot_id
    assert id1 != id2

    # P1-3: Inactive evolved clone of starter `seed_rev5` MUST NOT suppress active starter `seed_rev5`!
    starter0 = default_starter_pool()[0]
    s_dup = AlphaStore(":memory:")
    s_dup.conn.execute(
        "INSERT INTO factors VALUES ('ev_rev5_inactive', NULL, 'explore', 'reversal', 'InactiveRev5', ?, 'h_r5', '', "
        "0.0, 0.0, 0.0, 0.0, 0.1, 1.0, 0.0, NULL, 'qualified', 'clear', 1, 1, '[0.0]', ?, ?, ?, NULL)",
        (starter0.expression, time.time(), d_hist, d_hist),
    )
    s_dup.conn.commit()
    snap_dup = s_dup.get_pool_snapshot(d_hist, include_starters=True)
    fids_dup = [f.factor_id for f in snap_dup.factors]
    assert starter0.factor_id in fids_dup and "ev_rev5_inactive" in fids_dup

    # P1-5: Non-finite weights raise ValueError; all-NaN factor + anchor returns 0 recommendations (never NaN scores).
    with pytest.raises(ValueError, match="Non-finite weight"):
        score_stock(panel, sym0, pool=[PoolFactor("bad_w", "Bad", "rank(close)", weight=float("nan"))], as_of_date=d_hist)
    nan_panel = replace(panel, fields={**panel.fields, "dv_ttm": np.full_like(panel.fields["close"], np.nan)})
    rec_nan = recommend_stocks(
        nan_panel,
        pool=[PoolFactor("only_nan", "OnlyNaN", "rank(dv_ttm)", weight=1.0, category="value")],
        as_of_date=d_hist,
        preference=UserPreference(anchor_symbol=sym0, top_k=5),
    )
    assert rec_nan.recommendations == []

    # P1-6: Walk-forward Long-Only rejects unknown factor_id and caps n_days_factor_active <= n_oos_days.
    with pytest.raises(ValueError, match="Unknown factor_id"):
        evaluate_pit_pool_ablation_long_only(panel, store, factor_id="nonexistent_xyz", oos_start_idx=130, oos_end_idx=160)
    lo_ok = evaluate_pit_pool_ablation_long_only(panel, store, factor_id="f_hist", oos_start_idx=130, oos_end_idx=160)
    assert lo_ok["n_days_factor_active"] <= lo_ok["n_oos_days"]

    # P1-7 & P2-3: Exercise actual MCP handlers via lightweight FastMCP stub -> preferred_industries & PIT parity!
    fake_fastmcp = types.ModuleType("fastmcp")

    class _StubMCP:
        def __init__(self, name: str) -> None:
            self.name = name
            self.tools: dict[str, Any] = {}

        def tool(self):
            def _dec(fn):
                self.tools[fn.__name__] = fn
                return fn
            return _dec

    fake_fastmcp.FastMCP = _StubMCP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastmcp", fake_fastmcp)
    mcp_srv = mcp_mod.create_mcp_server(data_path=str(npz_path), ledger_path=str(db_path))
    m_rec = json.loads(
        mcp_srv.tools["mcp_recommend_stocks"](
            style="balanced", top_k=5, as_of_date=d_hist, preferred_industries=["NON_EXISTENT_IND"]
        )
    )
    m_ab = json.loads(
        mcp_srv.tools["mcp_ablate_factor"](
            factor_id="f_hist", symbol=sym0, style="balanced", top_k=5, as_of_date=d_hist, preferred_industries=["NON_EXISTENT_IND"]
        )
    )
    assert m_rec["recommendations"] == []
    assert m_ab["recommendation"]["entered_with_factor"] == [] and m_ab["recommendation"]["retained"] == []
    assert m_rec["snapshot_id"] == m_ab["snapshot_id"]
    m_ref = json.loads(mcp_srv.tools["mcp_refresh_pool_ic"](as_of_date=d_fut))
    assert "updated_rows" in m_ref

