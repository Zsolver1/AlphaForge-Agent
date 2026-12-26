"""Unit tests for rigorous offline eval, verifiable conflict-gated SkillMemory, PreToolHook, and dual-track CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from alphaforge.cli import build_demo_bundle
from alphaforge.cli import main as cli_main
from alphaforge.eval import (
    bootstrap_ci,
    build_data_provenance_card,
    build_sealed_eval_60,
    build_walk_forward_splits,
    evaluate_marginal_portfolio_contribution,
    paired_bootstrap_delta_ci,
    run_memory_poisoning_benchmark,
    run_mmr_pareto_benchmark,
)
from alphaforge.harness import (
    AlphaForgeAgent,
    PreToolDecision,
    ScriptedBackend,
    SkillCard,
    SkillMemory,
)
from alphaforge.sandbox import BacktestConfig, make_synthetic_panel


def test_bootstrap_walk_forward_and_sealed_60() -> None:
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=500, seed=7)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    delta = paired_bootstrap_delta_ci([0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], n_boot=500, seed=7)
    assert delta["ci_low"] > 0.0

    panel = make_synthetic_panel(n_days=140, n_stocks=30, seed=11)
    folds = build_walk_forward_splits(panel, n_folds=3)
    assert len(folds) == 3
    assert folds[0].oos_end < folds[1].oos_start

    s1 = build_sealed_eval_60(panel, dates_pool=[str(d) for d in panel.dates[-30:]], seed=99)
    s2 = build_sealed_eval_60(panel, dates_pool=[str(d) for d in panel.dates[-30:]], seed=99)
    assert s1["n_tasks"] == 60
    assert s1["sha256"] == s2["sha256"]

    prov = build_data_provenance_card(panel)
    assert "survivorship_bias" in prov["methodology_disclosures"]
    assert "point_in_time_fundamentals" in prov["methodology_disclosures"]


def test_marginal_portfolio_delta_sharpe_and_mmr_pareto() -> None:
    panel = make_synthetic_panel(n_days=140, n_stocks=36, seed=19)
    is_p = panel.slice_by_indices(0, 95)
    oos_p = panel.slice_by_indices(95, 140)
    marg = evaluate_marginal_portfolio_contribution(
        is_p,
        oos_p,
        [("overnight_gap10", "rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))")],
        blend_weights=(0.15, 0.25),
        bt_cfg=BacktestConfig(),
    )
    assert len(marg["candidates"]) == 1
    c0 = marg["candidates"][0]
    assert c0["best_blend"] is not None
    assert len(c0["best_blend"]["delta_sharpe_ci95"]) == 2

    pareto = run_mmr_pareto_benchmark(
        panel,
        start_date=str(panel.dates[90]),
        step_days=10,
        horizon_days=5,
        top_k=4,
        mmr_lambdas=(0.85, 0.60),
    )
    assert len(pareto["rows"]) == 3
    assert "risk_adjusted_ir" in pareto["rows"][0]
    assert "cvar_10_pct" in pareto["rows"][0]


def test_skill_memory_conflict_detection_and_paired_ci_arbitration() -> None:
    mem = SkillMemory()
    inc = SkillCard(
        skill_id="inc_gap_v1",
        title="隔夜跳空正交策略",
        task_type="forge_factor",
        trigger="拥挤池下挖掘隔夜跳空反转正交因子",
        guidance="使用 10 日平滑隔夜跳空",
        example_dsl="rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))",
        tags=["orthogonal", "reversal", "overnight"],
        origin="distilled_h_step",
    )
    mem.skills[inc.skill_id] = inc

    noisy_bad = SkillCard(
        skill_id="bad_poison_v1",
        title="隔夜跳空毒丸变体",
        task_type="forge_factor",
        trigger="拥挤池下挖掘隔夜跳空反转正交因子",
        guidance="裸 1 日收益追单",
        example_dsl="rank(-returns)",
        tags=["orthogonal", "reversal", "overnight"],
        origin="poisoned_injected",
    )
    conflicts = mem.detect_conflicts(noisy_bad, min_jaccard=0.25)
    assert any(sid == "inc_gap_v1" for sid, _ in conflicts)

    # Bad candidate whose paired Bootstrap 95% CI does not clear 0 must be rejected.
    ok_bad, _, audit_bad = mem.admit_with_conflict_arbitration(
        noisy_bad,
        val_scores_old=[0.5, 0.6, 0.4, 0.5, 0.7, 0.5],
        val_scores_new=[0.1, 0.2, -0.3, 0.2, 0.1, 0.0],
        n_boot=500,
    )
    assert not ok_bad
    assert "bad_poison_v1" not in mem.skills
    assert "inc_gap_v1" in mem.skills
    assert audit_bad["ci95"][0] <= 0.0

    # Strictly superior candidate (CI lower bound > 0) replaces the non-seed conflicting incumbent.
    better = SkillCard(
        skill_id="better_gap_v2",
        title="隔夜跳空增强正交策略",
        task_type="forge_factor",
        trigger="拥挤池下挖掘隔夜跳空反转正交因子",
        guidance="叠加低换手过滤",
        example_dsl="rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))",
        tags=["orthogonal", "reversal", "overnight"],
        origin="distilled_h_step",
    )
    ok_good, _, _ = mem.admit_with_conflict_arbitration(
        better,
        val_scores_old=[0.2, 0.3, 0.1, 0.2, 0.3, 0.2],
        val_scores_new=[0.8, 0.9, 0.7, 0.85, 0.95, 0.8],
        n_boot=500,
    )
    assert ok_good
    assert "better_gap_v2" in mem.skills
    assert "inc_gap_v1" not in mem.skills


def test_memory_poisoning_benchmark_smoke() -> None:
    panel = make_synthetic_panel(n_days=130, n_stocks=30, seed=23)
    rep = run_memory_poisoning_benchmark(
        panel,
        poison_rates=(0.0, 0.20),
        n_tasks=10,
        fixed_eval_budget=18,
        seed=23,
    )
    assert "poison_0pct" in rep["scenarios"]
    assert "poison_20pct" in rep["scenarios"]
    arms_20 = {r["method"]: r for r in rep["scenarios"]["poison_20pct"]}
    assert len(arms_20) == 5
    # Verifiable Memory should never exceed Reflexion on bad-skill reuse under 20% poisoning.
    assert arms_20["AlphaForge Verifiable Memory (Full)"]["bad_skill_reuse_pct"] <= arms_20["Reflexion (Unverified)"]["bad_skill_reuse_pct"]


def test_pre_tool_hook_plugin_and_dual_track_cli(tmp_path: Path) -> None:
    class _BlockCommitHook:
        def before_tool(self, tool_name: str, args: Dict[str, Any], artifacts: Dict[str, Any], turn_idx: int) -> PreToolDecision:
            if tool_name == "commit_factor":
                return PreToolDecision(allow=False, reason="Blocked by external safety hook")
            return PreToolDecision(allow=True)

    panel = make_synthetic_panel(n_days=90, n_stocks=24, seed=5)
    agent = AlphaForgeAgent(panel, pre_tool_hooks=[_BlockCommitHook()])
    backend = ScriptedBackend(
        [
            json.dumps({"action": "tool", "tool": "commit_factor", "args": {"factor_id": "f1"}}),
            json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": str(panel.symbols[0])}}),
            json.dumps({"action": "final", "answer": "已完成 {{E1}} 分析，不构成投资建议。", "evidence_ids": ["E1"]}),
        ]
    )
    ep = agent.run_episode("测试钩子", backend, task_type="ask_stock", record_trace=False)
    assert ep.turns[0].hook_blocked is True
    assert ep.turns[1].latency_ms >= 0.0
    assert ep.success is True

    # Test dual-track `alphaforge demo` bundle generation + CLI score
    demo_dir = tmp_path / "demo"
    manifest = build_demo_bundle(demo_dir, seed=202612)
    assert manifest["mode"] == "SIMULATED_DEMO"
    assert (demo_dir / "synthetic_ashare_demo.npz").exists()
    assert (demo_dir / "sample_traces.json").exists()
    from alphaforge.sandbox import load_panel_npz

    demo_panel = load_panel_npz(demo_dir / "synthetic_ashare_demo.npz")
    rc = cli_main(["score", str(demo_panel.symbols[0]), "--data", str(demo_dir / "synthetic_ashare_demo.npz")])
    assert rc == 0
