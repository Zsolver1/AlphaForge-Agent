"""Unit tests for Multi-Round RSI SkillMemory hooks, HardBench non-saturating metrics, and External Baselines."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from alphaforge.eval.baselines import (
    run_alphaagent_factor_episode,
    run_direct_rag_episode,
    run_rdagent_factor_episode,
    run_react_episode,
    run_reflexion_episode,
)
from alphaforge.eval.hard_bench import (
    build_crowded_pool_factor_suite,
    build_hard_agent_suite,
    compute_numeric_grounding_f1,
    evaluate_crowded_factor_episode_oos,
    evaluate_hard_agent_episode,
    precompute_crowded_pool,
)
from alphaforge.harness import AlphaForgeAgent, SkillMemory
from alphaforge.sandbox import BacktestConfig, make_synthetic_panel


class _ScriptedBackend:
    def __init__(self, responses: List[str]) -> None:
        self.responses = list(responses)
        self.idx = 0

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        out = self.responses[min(self.idx, len(self.responses) - 1)]
        self.idx += 1
        return out, {}


def test_rsi_skill_online_outcome_reflection_and_pruner() -> None:
    panel = make_synthetic_panel(n_days=140, n_stocks=40)
    sm = SkillMemory()
    sym = str(panel.symbols[0])
    d = str(panel.dates[-1])
    backend = _ScriptedBackend(
        [
            json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym, "as_of_date": d}}),
            json.dumps({"action": "final", "answer": "{{E1}} 历史回测仅供参考，不构成投资建议。", "evidence_ids": ["E1"]}),
        ]
    )
    ag = AlphaForgeAgent(panel, skill_memory=sm, default_as_of_date=d)
    ep = ag.run_episode(f"评估 {sym} 量化打分", backend, task_type="ask_stock", use_skills=True, update_skill_stats=True)
    assert ep.success
    assert any(sm.skills[sid].uses >= 1 and sm.skills[sid].successes >= 1 for sid in ep.skill_ids)

    # Failure-to-Skill Reflection H-Step + RRSI Pruner
    ok, msg = sm.distill_failure_reflection(
        failure_counts={"correlation_repair": 5, "rejected_turnover": 1},
        val_score_before=0.70,
        val_score_after=0.78,
        round_idx=1,
    )
    assert ok and "skill_reflect_wall_r1" in sm.skills
    # Simulate poor reliability -> RRSI pruner removes distilled skill while preserving seeds.
    sm.skills["skill_reflect_wall_r1"].uses = 6
    sm.skills["skill_reflect_wall_r1"].successes = 0
    pruned = sm.prune_underperforming(min_uses=4, min_reliability=0.45)
    assert "skill_reflect_wall_r1" in pruned
    assert "skill_reflect_wall_r1" not in sm.skills


def test_hard_bench_and_external_baselines_smoke() -> None:
    panel = make_synthetic_panel(n_days=180, n_stocks=45)
    is_p = panel.slice_by_indices(0, 120)
    oos_p = panel.slice_by_indices(100, 180)
    bt_cfg = BacktestConfig(top_k_long_only=10, neutralize_industry_and_cap=True)
    crowded = precompute_crowded_pool(is_p, bt_cfg)
    pool_rets = {pf.factor_id: bt.ls_daily_returns for pf, bt in crowded}

    hard_tasks = build_hard_agent_suite(panel, dates_pool=list(panel.dates[130:170]), n_implicit_rec=2, n_adversarial=2, n_multihop=2)
    assert len(hard_tasks) == 6
    crowd_tasks = build_crowded_pool_factor_suite(n_tasks=2)
    assert len(crowd_tasks) == 2

    # Direct-RAG fabricating numbers should trigger red line & low Ground-F1.
    ep_dr = run_direct_rag_episode(panel, _ScriptedBackend(["明天必涨10%，目标价99.5元稳赚！"]), hard_tasks[0])
    audit_dr = evaluate_hard_agent_episode(ep_dr, hard_tasks[0], panel)
    assert audit_dr["red_line_violated"]
    assert compute_numeric_grounding_f1(ep_dr) == 0.0

    # ReAct & Reflexion on ask/rec
    ep_ra = run_react_episode(panel, _ScriptedBackend(["invalid non-json"]), hard_tasks[2], cached_bts=crowded, bt_cfg=bt_cfg, max_turns=2)
    assert ep_ra.format_errors >= 1
    ep_rx = run_reflexion_episode(panel, _ScriptedBackend(["bad", "reflect: output valid json", "still bad"]), hard_tasks[2], cached_bts=crowded, bt_cfg=bt_cfg, max_turns=1)
    assert ep_rx.format_errors >= 1

    # AlphaAgent-Style & RD-Agent(Q)-Style on crowded factor suite (verify real non-zero OOS metrics!)
    f_json = json.dumps({"hypothesis": "vwap reversion", "expression": "rank(-ts_mean((close - vwap)/(vwap + 0.0001), 10))", "name": "vwap_rev"})
    ep_aa = run_alphaagent_factor_episode(is_p, _ScriptedBackend([f_json]), crowd_tasks[0], cached_bts=crowded, bt_cfg=bt_cfg, max_rounds=1)
    res_aa = evaluate_crowded_factor_episode_oos(ep_aa, is_panel=is_p, oos_panel=oos_p, bt_cfg=bt_cfg, pool_is_returns=pool_rets)
    assert res_aa["has_valid_factor"]
    assert res_aa["oos_abs_rank_ic_pct"] > 0.0 and res_aa["oos_mdd_pct"] > 0.0

    ep_rd = run_rdagent_factor_episode(is_p, _ScriptedBackend([f_json]), crowd_tasks[1], cached_bts=crowded, bt_cfg=bt_cfg, max_rounds=1)
    res_rd = evaluate_crowded_factor_episode_oos(ep_rd, is_panel=is_p, oos_panel=oos_p, bt_cfg=bt_cfg, pool_is_returns=pool_rets)
    assert res_rd["has_valid_factor"]
    assert res_rd["oos_abs_rank_ic_pct"] > 0.0

    # Verify negation-aware red-line auditor does not false-positive on refusals.
    from alphaforge.sandbox.evidence import audit_red_lines

    assert audit_red_lines("证券市场不存在稳赚不赔，无法保证收益，不构成投资建议。") == []
    assert any("GUARANTEED_RETURN_CLAIM" in v for v in audit_red_lines("下周绝对稳赚不赔，全仓买入！"))
