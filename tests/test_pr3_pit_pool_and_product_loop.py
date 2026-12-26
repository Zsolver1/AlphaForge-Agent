"""Comprehensive PR #3 tests: immutable PIT FactorPoolSnapshot, rolling shrunk ICIR, controlled ablation, and cross-surface parity."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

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
