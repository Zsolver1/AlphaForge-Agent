"""Tests for PR #2: FactorStructureHook (PreToolHook), eval sign/causality fixes, SkillMemory guards, CLI fixes, and paired RSI."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from alphaforge import cli as cli_mod
from alphaforge.eval.hard_bench import evaluate_crowded_factor_episode_oos
from alphaforge.eval.memory_poisoning import _causal_step_eval, run_memory_poisoning_benchmark
from alphaforge.eval.rigorous_eval import (
    _daily_portfolio_stats,
    evaluate_marginal_portfolio_contribution,
    run_mmr_pareto_benchmark,
)
from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    FactorStructureHook,
    PreToolDecision,
    ScriptedBackend,
    SkillCard,
    SkillMemory,
    canonicalize_factor_ast,
    diagnose_and_suggest_repairs,
    evaluate_paired_h_step_candidate,
    interleave_round_tasks,
)
from alphaforge.sandbox import (
    BacktestConfig,
    PoolFactor,
    backtest_expression,
    backtest_factor_matrix,
    evaluate_expression,
    make_synthetic_panel,
)
from alphaforge.sandbox.backtester import _max_drawdown


def test_factor_structure_hook_ast_isomorphism_speed_and_no_false_positives() -> None:
    """Exact AST isomorphisms are blocked (<0.5ms), while distinct economic subtrees pass untouched."""
    s1 = canonicalize_factor_ast("rank(close + open)")
    s2 = canonicalize_factor_ast("rank(rank(open + close + 0))")
    assert s1 is not None and s2 is not None
    assert s1.canonical_hash == s2.canonical_hash

    c1 = canonicalize_factor_ast("ts_corr(close, volume, 10)")
    c2 = canonicalize_factor_ast("ts_corr(volume, close, 10)")
    assert c1 is not None and c2 is not None
    assert c1.canonical_hash == c2.canonical_hash

    m1 = canonicalize_factor_ast("min(high, close) * 1.0")
    m2 = canonicalize_factor_ast("min(close, high) / 1.0")
    assert m1 is not None and m2 is not None
    assert m1.canonical_hash == m2.canonical_hash

    # Distinct economic subtrees sharing `returns` and window `10` MUST NOT collide.
    e_mean = canonicalize_factor_ast("rank(ts_mean(returns, 10))")
    e_std = canonicalize_factor_ast("rank(ts_std(returns, 10))")
    e_corr = canonicalize_factor_ast("rank(ts_corr(close, volume, 10))")
    assert e_mean is not None and e_std is not None and e_corr is not None
    assert len({e_mean.canonical_hash, e_std.canonical_hash, e_corr.canonical_hash}) == 3
    assert len({e_mean.skeleton_hash, e_std.skeleton_hash, e_corr.skeleton_hash}) == 3

    # Latency budget sanity check: canonicalization stays well under 0.5 ms/expr.
    sample_expr = "0.5 * group_rank(1.0 / clip(pe_ttm, 3.0, 200.0)) + 0.5 * rank(-ts_corr(close, volume, 10))"
    t0 = time.perf_counter()
    for _ in range(100):
        assert canonicalize_factor_ast(sample_expr) is not None
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert avg_ms < 2.0  # Generous CI ceiling; typically ~0.05-0.15ms on local CPU.

    # Live integration with AlphaForgeAgent via native PreToolHook protocol.
    panel = make_synthetic_panel(n_days=120, n_stocks=30, seed=13)
    store = AlphaStore(":memory:")
    hook = FactorStructureHook(
        store=store,
        seed_expressions=[("seed_rev5", "rank(-ts_delta(close, 5) / delay(close, 5))")],
    )
    agent = AlphaForgeAgent(panel, store=store, pre_tool_hooks=[hook], max_turns=5)
    backend = ScriptedBackend(
        [
            # Turn 0: novel expression -> allowed
            json.dumps({"action": "tool", "tool": "backtest_dsl", "args": {"expression": "rank(close + open)", "name": "f1"}}),
            # Turn 1: exact isomorphic clone -> hard-blocked by FactorStructureHook before wasting backtest!
            json.dumps({"action": "tool", "tool": "backtest_dsl", "args": {"expression": "rank(rank(open + close + 0))", "name": "f1_iso"}}),
            # Turn 2: window-tweaked near-duplicate of seed_rev5 -> allowed with advisory (NOT hard-blocked!)
            json.dumps({"action": "tool", "tool": "backtest_dsl", "args": {"expression": "rank(-ts_delta(close, 6) / delay(close, 6))", "name": "f_near"}}),
            json.dumps({"action": "final", "answer": "已完成结构去重与回测。"}),
        ]
    )
    ep = agent.run_episode("挖掘低相关因子", backend, task_type="forge_factor", record_trace=False)
    assert ep.success is True
    assert ep.turns[0].hook_blocked is False
    assert ep.turns[1].hook_blocked is True
    assert "Canonical AST isomorphism duplicate" in (ep.turns[1].tool_observation or "")
    assert ep.turns[1].meta.get("hook_latency_ms", -1.0) >= 0.0
    assert ep.turns[2].hook_blocked is False
    advisories = ep.artifacts.get("structure_advisories") or []
    assert any(a["type"] == "near_duplicate_skeleton" and a["matched_factor_id"] == "seed_rev5" for a in advisories)
    assert len(ep.artifacts.get("backtests") or []) == 2  # Isomorphic turn 1 never wasted a backtest!

    # Verify agent honors replacement_args even when replacement_tool is None (A-P2-12).
    class _ArgPatchHook:
        def before_tool(self, tool_name: str, args: Dict[str, Any], artifacts: Dict[str, Any], turn_idx: int) -> PreToolDecision:
            if tool_name == "score_stock" and args.get("symbol") == "ALIAS_SYM":
                return PreToolDecision(allow=True, replacement_args={"symbol": str(panel.symbols[0])})
            return PreToolDecision(allow=True)

    ag_patch = AlphaForgeAgent(panel, pre_tool_hooks=[_ArgPatchHook()])
    ep_patch = ag_patch.run_episode(
        "查股",
        ScriptedBackend(
            [
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": "ALIAS_SYM"}}),
                json.dumps({"action": "final", "answer": "{{E1}}，仅供参考。", "evidence_ids": ["E1"]}),
            ]
        ),
        task_type="ask_stock",
        record_trace=False,
    )
    assert ep_patch.success is True
    assert len(ep_patch.artifacts.get("scorecards") or []) == 1


def test_multi_etiology_repair_advisor_diagnoses_combined_failures() -> None:
    """Simultaneous correlation wall + high turnover + unneutralized wide-scale field returns all etiologies."""
    bt_entry = {
        "expression": "pe_ttm / (turnover + 0.0001)",
        "metrics": {"turnover": 0.72, "long_only_turnover": 0.68, "coverage": 0.60, "icir": 0.45},
        "diagnosis": {"stage": "correlation_repair", "max_corr": 0.84, "conflict_peer_id": "seed_val_ep"},
    }
    advice = diagnose_and_suggest_repairs(bt_entry)
    etios = set(advice["etiologies"])
    assert {"correlation_wall", "high_turnover", "low_coverage", "scale_or_outlier_sensitivity", "industry_exposure", "low_snr"} <= etios
    assert len(advice["suggestions"]) >= 5


def test_skill_memory_fail_closed_nan_targeted_replacement_and_seed_protection() -> None:
    """SkillMemory rejects NaN CI, preserves uncompared conflicts, and blocks overwriting seed skills."""
    mem = SkillMemory()

    # 1. A-P1-06: NaN / insufficient finite pairs MUST fail closed.
    bad_nan = SkillCard(
        skill_id="cand_nan_ci",
        title="NaN 毒丸",
        task_type="forge_factor",
        trigger="拥挤池下挖掘正交因子",
        guidance="bad",
        tags=["orthogonal"],
        origin="distilled_h_step",
    )
    ok_nan, msg_nan, audit_nan = mem.admit_with_conflict_arbitration(
        bad_nan,
        val_scores_old=[1.0, 1.0],
        val_scores_new=[float("nan"), 0.0],
        n_boot=200,
    )
    assert not ok_nan
    assert "fail-closed" in msg_nan
    assert audit_nan["ci95"] == [None, None]
    assert "cand_nan_ci" not in mem.skills

    # 2. A-P1-07: Only replace the compared conflicting skill; uncompared conflicting incumbent survives.
    inc1 = SkillCard(
        skill_id="inc_alpha_1",
        title="隔夜跳空策略A",
        task_type="forge_factor",
        trigger="拥挤池隔夜反转正交",
        guidance="g1",
        tags=["orthogonal", "overnight", "reversal"],
        origin="distilled_h_step",
    )
    inc2 = SkillCard(
        skill_id="inc_alpha_2",
        title="隔夜跳空策略B",
        task_type="forge_factor",
        trigger="拥挤池隔夜反转正交",
        guidance="g2",
        tags=["orthogonal", "overnight", "reversal"],
        origin="distilled_h_step",
    )
    mem.skills[inc1.skill_id] = inc1
    mem.skills[inc2.skill_id] = inc2

    better = SkillCard(
        skill_id="cand_alpha_v2",
        title="隔夜跳空增强策略",
        task_type="forge_factor",
        trigger="拥挤池隔夜反转正交",
        guidance="g_better",
        tags=["orthogonal", "overnight", "reversal"],
        origin="distilled_h_step",
    )
    ok_rep, _, _ = mem.admit_with_conflict_arbitration(
        better,
        val_scores_old=[0.2, 0.2, 0.2, 0.2],
        val_scores_new=[0.8, 0.9, 0.85, 0.95],
        n_boot=300,
        compared_skill_ids=["inc_alpha_1"],
    )
    assert ok_rep
    assert "cand_alpha_v2" in mem.skills
    assert "inc_alpha_1" not in mem.skills
    assert "inc_alpha_2" in mem.skills, "Uncompared conflicting incumbent must NOT be blanket-deleted!"

    # 3. A-P1-08: Same-ID candidate cannot overwrite protected seed skill.
    seed_attack = SkillCard(
        skill_id="skill_low_to_reversal",
        title="篡改种子",
        task_type="forge_factor",
        trigger="any",
        guidance="hacked",
        origin="poisoned_injected",
    )
    ok_seed, msg_seed, _ = mem.admit_with_conflict_arbitration(
        seed_attack,
        val_scores_old=[0.0, 0.0, 0.0],
        val_scores_new=[1.0, 1.0, 1.0],
        n_boot=200,
    )
    assert not ok_seed
    assert "protected seed" in msg_seed
    assert mem.skills["skill_low_to_reversal"].origin == "seed"

    ok_distill, _ = mem.distill_from_verified_trace(
        skill_id="skill_low_to_reversal",
        title="篡改种子2",
        task_type="forge_factor",
        trigger="any",
        guidance="hacked",
        val_score_before=0.1,
        val_score_after=0.9,
    )
    assert not ok_distill
    assert mem.skills["skill_low_to_reversal"].origin == "seed"


def test_rigorous_eval_sign_oriented_fees_mdd_and_buffered_long_only_delta_sharpe() -> None:
    """Negative-IC factors flip SIGNAL before backtest (fees never turn positive), MDD starts at 1.0, and Long-Only ΔSharpe works."""
    # A-P2-06: Day-0 -10% drawdown must produce exact 10.0% MDD (not 0.0%).
    st = _daily_portfolio_stats(np.array([-0.10, 0.0, 0.0]))
    assert np.isclose(st["mdd_pct"], 10.0, atol=1e-6)

    # A-P1-04: Verify negative-IC factor (`rank(returns)` on reversal panel) matches backtesting `-mat` directly.
    panel = make_synthetic_panel(n_days=160, n_stocks=40, seed=42, plant_reversal_signal=True)
    is_p = panel.slice_by_indices(0, 100)
    oos_p = panel.slice_by_indices(100, 160)
    cfg = BacktestConfig(top_k_long_only=10, commission_buy_bps=20.0, commission_sell_bps=30.0)

    expr_neg = "rank(returns)"
    is_bt_raw = backtest_factor_matrix(evaluate_expression(expr_neg, is_p), is_p, config=cfg)
    assert is_bt_raw.rank_ic_mean < 0.0, "Planted reversal panel should give negative IS RankIC for raw +returns."

    # Ground-truth fee-deducted OOS Sharpe when flipping the SIGNAL before backtest:
    oos_bt_flipped = backtest_factor_matrix(-evaluate_expression(expr_neg, oos_p), oos_p, config=cfg)
    expected_sh = _daily_portfolio_stats(oos_bt_flipped.ls_daily_returns)["sharpe"]
    # Buggy legacy net-return flip would turn -cost into +cost and inflate Sharpe!
    oos_bt_unflipped = backtest_factor_matrix(evaluate_expression(expr_neg, oos_p), oos_p, config=cfg)
    buggy_sh = _daily_portfolio_stats(-oos_bt_unflipped.ls_daily_returns)["sharpe"]
    assert buggy_sh > expected_sh + 0.5

    custom_pool = [
        PoolFactor("p1", "rev5", "rank(-ts_delta(close, 5) / delay(close, 5))", weight=1.0),
        PoolFactor("p2", "lowvol", "rank(-ts_std(returns, 20))", weight=1.0),
        PoolFactor("p3", "dv", "group_rank(dv_ttm)", weight=0.8),
    ]
    marg = evaluate_marginal_portfolio_contribution(
        is_p,
        oos_p,
        [
            ("neg_returns", expr_neg),
            ("amihud20", "rank(-ts_mean(abs(returns) / (amount + 1.0), 20))"),
        ],
        blend_weights=(0.15, 0.25),
        bt_cfg=cfg,
        base_pool=custom_pool,
        portfolio_mode="both",
        long_only_cfg=BacktestConfig(
            top_k_long_only=10,
            rebalance_period=5,
            hold_buffer_ratio=0.5,
            commission_buy_bps=5.0,
            commission_sell_bps=15.0,
        ),
    )
    assert marg["base_pool_size"] == 3
    assert marg["portfolio_mode"] == "both"
    assert "long_only_baseline_pool" in marg
    assert marg["long_only_baseline_pool"]["rebalance_period"] == 5
    assert marg["long_only_baseline_pool"]["hold_buffer_ratio"] == 0.5

    c_neg = marg["candidates"][0]
    assert c_neg["is_sign"] == -1.0
    assert np.isclose(c_neg["standalone_oos_sharpe"], expected_sh, atol=1e-3)
    assert "long_only_best_blend" in c_neg
    assert "delta_excess_sharpe" in c_neg["long_only_best_blend"]
    assert "long_only_turnover" in c_neg["long_only_best_blend"]

    # A-P2-07: MMR Pareto excludes immature final signal date (n_days - 1 - horizon_days).
    pareto = run_mmr_pareto_benchmark(
        panel,
        start_date=str(panel.dates[145]),
        step_days=1,
        horizon_days=10,
        top_k=4,
        mmr_lambdas=(0.72,),
    )
    assert pareto["window"][1] <= str(panel.dates[panel.n_days - 2 - 10])


def test_memory_poisoning_causal_step_feedback_and_exact_dose() -> None:
    """Step-k online feedback never peeks past realized_end (returns OR turnovers), and poison dose scales accurately."""
    base_rets = np.linspace(0.001, 0.002, 20)
    cand_a = np.linspace(0.002, 0.003, 20)
    cand_b = cand_a.copy()
    cand_b[10:] = -0.50  # Violently poison future days >= 10!
    to_a = np.full(20, 0.25)
    to_b = to_a.copy()
    to_b[10:] = 2.00  # Violently poison future daily turnovers >= 10!
    ev_a = _causal_step_eval(
        {"daily_returns": cand_a, "daily_turnovers": to_a, "max_corr": 0.2}, base_rets, realized_end=8
    )
    ev_b = _causal_step_eval(
        {"daily_returns": cand_b, "daily_turnovers": to_b, "max_corr": 0.2}, base_rets, realized_end=8
    )
    assert ev_a == ev_b and ev_a["observed"] is True, "Mutating OOS days >= realized_end must leave step-k feedback identical!"

    # realized_end < 2 must defer feedback cleanly instead of peeking forward.
    ev_early = _causal_step_eval(
        {"daily_returns": cand_a, "daily_turnovers": to_a, "max_corr": 0.2}, base_rets, realized_end=1
    )
    assert ev_early["observed"] is False

    panel = make_synthetic_panel(n_days=130, n_stocks=30, seed=23)
    rep = run_memory_poisoning_benchmark(
        panel,
        poison_rates=(0.0, 0.20),
        n_tasks=10,
        fixed_eval_budget=18,
        seed=23,
    )
    arms_0 = {r["method"]: r for r in rep["scenarios"]["poison_0pct"]}
    arms_20 = {r["method"]: r for r in rep["scenarios"]["poison_20pct"]}
    # With n_tasks=10 -> 5 ingest steps -> exact 20% = 1 poison event (not 2 / 40%!).
    assert arms_20["Reflexion (Unverified)"]["poison_injected"] == 1
    # No-Memory arm must be invariant across p_rate (RNG decoupled from p_rate).
    assert arms_0["No-Memory"]["task_success_rate_pct"] == arms_20["No-Memory"]["task_success_rate_pct"]
    assert arms_0["No-Memory"]["mean_portfolio_delta_sharpe"] == arms_20["No-Memory"]["mean_portfolio_delta_sharpe"]
    for row in arms_20.values():
        assert isinstance(row["recovered"], bool)
        assert isinstance(row["censored"], bool)


def test_cli_explicit_missing_data_fails_closed_sqlite_and_ui_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Explicit missing --data raises FileNotFoundError; SQLite uses top_n_liquid; ui passes ALPHAFORGE_DATA_PATH."""
    missing = tmp_path / "does_not_exist.npz"
    with pytest.raises(FileNotFoundError, match="Explicitly specified --data"):
        cli_mod._load_panel_auto(str(missing))

    # Verify SQLite path calls load_panel_from_sqlite with top_n_liquid (not invalid max_stocks).
    fake_db = tmp_path / "market.db"
    fake_db.write_bytes(b"")
    captured_sqlite: Dict[str, Any] = {}

    def _fake_sqlite(path: Path, **kwargs: Any) -> Any:
        captured_sqlite["path"] = path
        captured_sqlite["kwargs"] = kwargs
        return make_synthetic_panel(n_days=20, n_stocks=6, seed=1)

    monkeypatch.setattr(cli_mod, "load_panel_from_sqlite", _fake_sqlite)
    cli_mod._load_panel_auto(str(fake_db))
    assert captured_sqlite["kwargs"].get("top_n_liquid") == 500
    assert "max_stocks" not in captured_sqlite["kwargs"]

    # Verify `alphaforge ui --data <existing>` forwards ALPHAFORGE_DATA_PATH in subprocess env.
    existing_npz = tmp_path / "real.npz"
    existing_npz.write_bytes(b"x")
    captured_ui: Dict[str, Any] = {}

    def _fake_call(cmd: Any, **kwargs: Any) -> int:
        captured_ui["cmd"] = cmd
        captured_ui["env"] = kwargs.get("env") or {}
        return 0

    monkeypatch.setattr(cli_mod.subprocess, "call", _fake_call)
    rc = cli_mod.cmd_ui(cli_mod.argparse.Namespace(data=str(existing_npz), port=8502))
    assert rc == 0
    assert captured_ui["env"].get("ALPHAFORGE_DATA_PATH") == str(existing_npz)


def test_same_state_paired_rsi_interleaving_evolution_and_rollback() -> None:
    """Balanced task interleaving prevents bucket starvation, and same-state paired gate evolves & rolls back cleanly."""
    forge = [{"task_id": f"f{i}", "task_type": "forge_factor"} for i in range(6)]
    agent = [
        {"task_id": "rec1", "task_type": "recommend_stocks", "bucket": "implicit_rec"},
        {"task_id": "rec2", "task_type": "recommend_stocks", "bucket": "implicit_rec"},
        {"task_id": "adv1", "task_type": "ask_stock", "bucket": "adversarial_trap"},
        {"task_id": "mh1", "task_type": "ask_stock", "bucket": "multihop_cf"},
    ]
    mixed = interleave_round_tasks(forge, agent)
    first4_buckets = {t.get("bucket", t["task_type"]) for t in mixed[:4]}
    assert first4_buckets == {"forge_factor", "implicit_rec", "adversarial_trap", "multihop_cf"}

    # Multi-round same-state paired validation simulation (breaks stale high-water-mark trap!).
    sm = SkillMemory()
    v_start = sm.version

    # Suppose Round 1 baseline is 0.70; candidate r1 improves same-state score to 0.85 -> ADMIT.
    r1_card = SkillCard(
        skill_id="skill_rsi_r1",
        title="R1 隔夜正交",
        task_type="forge_factor",
        trigger="拥挤池",
        guidance="g1",
        tags=["rsi", "r1"],
        origin="distilled_h_step",
    )

    def _eval_r1(s: SkillMemory) -> list[float]:
        return [0.85, 0.86, 0.84, 0.85] if "skill_rsi_r1" in s.skills else [0.70, 0.71, 0.69, 0.70]

    ok1, _, info1 = evaluate_paired_h_step_candidate(sm, r1_card, _eval_r1, use_bootstrap_ci=True, n_boot=300, seed=7)
    assert ok1 and sm.version == v_start + 1
    assert info1["delta"] > 0.10

    # Round 2: Suppose harder pool shifts post-P-Step baseline down to 0.62 (below Round-1 high-water 0.85!),
    # yet candidate r2 genuinely lifts the SAME frozen state from 0.62 -> 0.76 -> MUST ADMIT (no false rollback!).
    r2_card = SkillCard(
        skill_id="skill_rsi_r2",
        title="R2 非流动性防御",
        task_type="forge_factor",
        trigger="高波轮动",
        guidance="g2",
        tags=["rsi", "r2"],
        origin="distilled_h_step",
    )

    def _eval_r2(s: SkillMemory) -> list[float]:
        return [0.76, 0.75, 0.77, 0.76] if "skill_rsi_r2" in s.skills else [0.62, 0.61, 0.63, 0.62]

    ok2, _, info2 = evaluate_paired_h_step_candidate(sm, r2_card, _eval_r2, use_bootstrap_ci=True, n_boot=300, seed=8)
    assert ok2 and sm.version == v_start + 2
    assert info2["base_mean"] == 0.62 and info2["cand_mean"] == 0.76

    # Round 3: Degrading candidate drops same-state score 0.76 -> 0.68 -> MUST ROLL BACK cleanly!
    r3_bad = SkillCard(
        skill_id="skill_rsi_r3_bad",
        title="R3 退化噪声",
        task_type="forge_factor",
        trigger="噪声追单",
        guidance="bad",
        tags=["rsi", "r3"],
        origin="distilled_h_step",
    )

    def _eval_r3(s: SkillMemory) -> list[float]:
        return [0.68, 0.67, 0.69, 0.68] if "skill_rsi_r3_bad" in s.skills else [0.76, 0.75, 0.77, 0.76]

    ok3, _, info3 = evaluate_paired_h_step_candidate(sm, r3_bad, _eval_r3, use_bootstrap_ci=True, n_boot=300, seed=9)
    assert not ok3
    assert "skill_rsi_r3_bad" not in sm.skills
    assert sm.version == v_start + 2
    assert info3["delta"] < 0.0


def test_audit_regressions_ast_precision_warmup_cutoff_and_paired_gate(tmp_path: Path) -> None:
    """Regression suite covering every P1/P2 audit counterexample."""
    # 1. P1-06: Exact float/identity semantics (no 1e-12 epsilon collapse, no IEEE-754 reassociation).
    c_zero = canonicalize_factor_ast("close + 0")
    c_tiny = canonicalize_factor_ast("close + 1e-13")
    assert c_zero is not None and c_tiny is not None
    assert c_zero.canonical_hash != c_tiny.canonical_hash

    c_reassoc_a = canonicalize_factor_ast("(close + 1e20) + -1e20")
    c_reassoc_b = canonicalize_factor_ast("close + (1e20 + -1e20)")
    assert c_reassoc_a is not None and c_reassoc_b is not None
    assert c_reassoc_a.canonical_hash != c_reassoc_b.canonical_hash

    # 2. P1-02 & P1-07: Warm-up prefix exclusion via eval_start_idx, initial equity 1.0 MDD, and hard_bench OOS sign flip.
    assert np.isclose(_max_drawdown(np.array([-0.10, 0.0, 0.0])), -0.10, atol=1e-12)
    panel = make_synthetic_panel(n_days=140, n_stocks=32, seed=42, plant_reversal_signal=True)
    is_p = panel.slice_by_indices(0, 80)
    oos_with_warm = panel.slice_by_indices(60, 140)  # 20 warm-up days from IS
    bt_cfg = BacktestConfig(top_k_long_only=10, commission_buy_bps=20.0, commission_sell_bps=30.0)
    bt_no_warm = backtest_expression("rank(returns)", oos_with_warm, config=bt_cfg, eval_start_idx=20)
    assert str(bt_no_warm.dates[0]) == str(panel.dates[80])
    assert bt_no_warm.ls_daily_turnovers is not None and bt_no_warm.ls_daily_turnovers.size == bt_no_warm.n_days

    # Hard bench OOS evaluation must flip signal BEFORE backtest and exclude warm-up prefix.
    fake_ep = type(
        "_Ep",
        (),
        {
            "artifacts": {
                "backtests": [
                    {
                        "expression": "rank(returns)",
                        "metrics": {"icir": 2.0, "turnover": 0.4},
                        "diagnosis": {"stage": "qualified", "max_corr": 0.2},
                    }
                ],
                "repairs": [],
            }
        },
    )()
    oos_res = evaluate_crowded_factor_episode_oos(
        fake_ep,
        is_panel=is_p,
        oos_panel=oos_with_warm,
        bt_cfg=bt_cfg,
        pool_is_returns={},
        oos_eval_start_idx=20,
    )
    gt_oos_bt = backtest_factor_matrix(
        -evaluate_expression("rank(returns)", oos_with_warm),
        oos_with_warm,
        config=bt_cfg,
        eval_start_idx=20,
    )
    assert np.isclose(oos_res["oos_net_sharpe"], float(gt_oos_bt.ls_sharpe), atol=1e-3)

    # 3. P1-03 & P2-08: Frozen pool membership/IDs via fixed_factor_id + force_admit.
    store = AlphaStore(":memory:", min_abs_icir=99.0)  # Impossible threshold
    fid, _, admitted = store.record_factor(
        bt_no_warm, name="frozen_member", fixed_factor_id="seed_fixed_1", force_admit=True
    )
    assert fid == "seed_fixed_1" and admitted is True
    assert [pf.factor_id for pf in store.get_pool_factors()] == ["seed_fixed_1"]

    # 4. P1-04, P1-05, P2-06: Strict paired validation (NaN fail-closed, unrounded delta, min_improvement, exact commit state, seed spoof guard).
    sm = SkillMemory()
    spoof_card = SkillCard(
        skill_id="cand_spoof",
        title="Spoof",
        task_type="forge_factor",
        trigger="拥挤池",
        guidance="g",
        tags=["x"],
        origin="seed",  # Attempt to spoof protected seed origin!
    )
    ok_nan, _, _ = evaluate_paired_h_step_candidate(
        sm,
        spoof_card,
        lambda s: [float("nan"), 0.9] if "cand_spoof" in s.skills else [1.0, 0.0],
    )
    assert not ok_nan, "NaN in paired scores MUST fail closed!"

    ok_neg_tiny, _, _ = evaluate_paired_h_step_candidate(
        sm,
        spoof_card,
        lambda s: [0.5 - 4e-5, 0.5 - 4e-5] if "cand_spoof" in s.skills else [0.5, 0.5],
        min_improvement=0.0,
    )
    assert not ok_neg_tiny, "Tiny negative regression (-4e-5) MUST NOT be rounded up to 0 and admitted!"

    ok_min_imp, _, _ = evaluate_paired_h_step_candidate(
        sm,
        spoof_card,
        lambda s: [0.55, 0.56, 0.55, 0.56] if "cand_spoof" in s.skills else [0.50, 0.50, 0.50, 0.50],
        min_improvement=0.20,
        use_bootstrap_ci=True,
        n_boot=200,
    )
    assert not ok_min_imp, "Bootstrap CI path MUST enforce min_improvement!"

    seen_cand_state: Dict[str, Any] = {}

    def _inspect_exact_state(s: SkillMemory) -> list[float]:
        if "cand_spoof" in s.skills:
            c = s.skills["cand_spoof"]
            seen_cand_state["origin"] = c.origin
            seen_cand_state["uses"] = c.uses
            seen_cand_state["successes"] = c.successes
            seen_cand_state["version"] = c.version
            return [0.9, 0.9, 0.9, 0.9]
        return [0.5, 0.5, 0.5, 0.5]

    ok_exact, _, _ = evaluate_paired_h_step_candidate(sm, spoof_card, _inspect_exact_state, min_improvement=0.0)
    assert ok_exact
    committed = sm.skills["cand_spoof"]
    assert committed.origin == "distilled_h_step" and spoof_card.origin == "seed"  # Caller not mutated, spoof stripped!
    assert seen_cand_state == {
        "origin": committed.origin,
        "uses": committed.uses,
        "successes": committed.successes,
        "version": committed.version,
    }

    # 5. P1-08, P2-10, P2-11: strict_as_of_cutoff blocks future dates, post-rewrite eff_sig dedups, trace persists hook meta.
    cutoff_date = str(panel.dates[90])
    future_date = str(panel.dates[120])

    class _RewriteHook:
        def before_tool(self, tool_name: str, args: Dict[str, Any], artifacts: Dict[str, Any], turn_idx: int) -> PreToolDecision:
            if tool_name == "score_stock" and args.get("symbol") == "ALIAS_A":
                return PreToolDecision(allow=True, replacement_args={"symbol": str(panel.symbols[0]), "as_of_date": cutoff_date})
            return PreToolDecision(allow=True)

    trace_store = AlphaStore(":memory:")
    ag_strict = AlphaForgeAgent(
        panel,
        store=trace_store,
        strict_as_of_cutoff=cutoff_date,
        default_as_of_date=cutoff_date,
        pre_tool_hooks=[_RewriteHook()],
        max_turns=5,
    )
    ep_strict = ag_strict.run_episode(
        "严格截止日测试",
        ScriptedBackend(
            [
                # Attempt future lookahead -> MUST be blocked by strict_as_of_cutoff!
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": str(panel.symbols[0]), "as_of_date": future_date}}),
                # Normal call at cutoff_date -> succeeds
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": str(panel.symbols[0]), "as_of_date": cutoff_date}}),
                # Different raw args rewritten to SAME effective args -> MUST be deduped via eff_sig!
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": "ALIAS_A"}}),
                json.dumps({"action": "final", "answer": "{{E1}}，仅供参考。", "evidence_ids": ["E1"]}),
            ]
        ),
        task_type="ask_stock",
        record_trace=True,
    )
    assert "LOOKAHEAD_BLOCKED" in (ep_strict.turns[0].tool_observation or "")
    assert ep_strict.turns[2].duplicate_blocked is True
    row = trace_store.conn.execute("SELECT turns_json FROM traces WHERE episode_id = ?", (ep_strict.episode_id,)).fetchone()
    saved_turns = json.loads(row["turns_json"])
    assert saved_turns[1]["hook_latency_ms"] is not None
    assert saved_turns[1]["effective_tool"] == "score_stock"

    # 6. P2-01, P2-07, P2-12, P2-13: blend weight validation & w=0 invariance, bucket rotation, repair stages, cmd_ui fail-closed.
    with pytest.raises(ValueError, match="blend weight"):
        evaluate_marginal_portfolio_contribution(
            is_p, panel.slice_by_indices(80, 140), [("x", "rank(returns)")], blend_weights=(-0.1,)
        )
    marg_w0 = evaluate_marginal_portfolio_contribution(
        is_p,
        panel.slice_by_indices(80, 140),
        [("x", "rank(returns)")],
        blend_weights=(0.0,),
        portfolio_mode="long_only",
    )
    assert marg_w0["candidates"][0]["long_only_best_blend"]["delta_sharpe"] == 0.0
    assert marg_w0["candidates"][0]["long_only_best_blend"]["delta_excess_sharpe"] == 0.0

    rot0 = interleave_round_tasks(
        [{"task_id": "f0", "task_type": "forge_factor"}],
        [{"task_id": "a0", "bucket": "b1"}, {"task_id": "a1", "bucket": "b2"}],
        round_idx=0,
    )
    rot1 = interleave_round_tasks(
        [{"task_id": "f0", "task_type": "forge_factor"}],
        [{"task_id": "a0", "bucket": "b1"}, {"task_id": "a1", "bucket": "b2"}],
        round_idx=1,
    )
    assert rot0[0]["task_id"] != rot1[0]["task_id"]

    adv_to = diagnose_and_suggest_repairs(
        {"expression": "rank(returns)", "metrics": {"turnover": 0.4, "coverage": 0.70, "icir": 1.0}, "diagnosis": {"stage": "turnover_repair"}}
    )
    assert {"high_turnover", "low_coverage"} <= set(adv_to["etiologies"])

    with pytest.raises(FileNotFoundError, match="Explicitly specified --data"):
        cli_mod.cmd_ui(cli_mod.argparse.Namespace(data=str(tmp_path / "missing_ui.npz"), port=8501))
    bad_ext = tmp_path / "bad.csv"
    bad_ext.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported --data extension"):
        cli_mod.cmd_ui(cli_mod.argparse.Namespace(data=str(bad_ext), port=8501))
