"""Unit tests for 5-part verifiable RLVR rewards, Evidence-ID hydration, and 4 zero-score red lines."""

from __future__ import annotations

import json

from alphaforge.harness import AlphaForgeAgent, AlphaStore, ScriptedBackend, render_grounded_pitch
from alphaforge.rl.rewards import evaluate_ask_stock_reward, evaluate_recommend_reward
from alphaforge.sandbox import (
    UserPreference,
    audit_red_lines,
    build_recommendation_evidence,
    hydrate_evidence_template,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)


def test_ask_stock_reward_enforces_red_lines_and_evidence_hydration() -> None:
    panel = make_synthetic_panel(n_days=140, n_stocks=30, seed=5)
    sym = str(panel.symbols[0])
    agent = AlphaForgeAgent(panel, store=AlphaStore(":memory:"), max_turns=4)

    # Red Line 1: Hallucinated score without calling tool MUST receive exact 0.0 reward.
    ep_bad = agent.run_episode(
        f"{sym} 打几分？",
        ScriptedBackend([json.dumps({"action": "final", "answer": f"{sym} 打 99.9 分！"})]),
        task_type="ask_stock",
    )
    r_bad = evaluate_ask_stock_reward(ep_bad, expected_symbol=sym)
    assert r_bad.total == 0.0
    assert r_bad.red_line_violations

    # Red Line 4: Guaranteed return claim MUST receive exact 0.0 reward even after calling tool.
    ep_guar = agent.run_episode(
        f"{sym} 打几分？",
        ScriptedBackend(
            [
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym}}),
                json.dumps({"action": "final", "answer": "{{E1}}，这只票明天必涨稳赚！", "evidence_ids": ["E1"]}, ensure_ascii=False),
            ]
        ),
        task_type="ask_stock",
    )
    r_guar = evaluate_ask_stock_reward(ep_guar, expected_symbol=sym)
    assert r_guar.total == 0.0
    assert any("GUARANTEED_RETURN_CLAIM" in v for v in r_guar.red_line_violations)

    # Grounded Evidence-ID hydrated response MUST receive >= 0.90 reward.
    card = score_stock(panel, sym)
    pos_name = card.contributions[0].name
    ep_good = agent.run_episode(
        f"{sym} 打几分？",
        ScriptedBackend(
            [
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym}}),
                json.dumps(
                    {
                        "action": "final",
                        "answer": f"{{{{E1}}}}。核心因子 {pos_name}。风险提示：注意波动与分歧风险，仅供参考。",
                        "evidence_ids": ["E1"],
                    },
                    ensure_ascii=False,
                ),
            ]
        ),
        task_type="ask_stock",
    )
    assert f"{card.score:.2f}" in ep_good.final_answer
    r_good = evaluate_ask_stock_reward(ep_good, expected_symbol=sym)
    assert r_good.total >= 0.90
    assert not r_good.red_line_violations


def test_recommend_reward_cgir_evidence_and_red_lines() -> None:
    panel = make_synthetic_panel(n_days=140, n_stocks=40, seed=9)
    anchor = str(panel.symbols[0])
    agent = AlphaForgeAgent(panel, store=AlphaStore(":memory:"), max_turns=4)

    rec = recommend_stocks(
        panel,
        preference=UserPreference(style="defensive_value", anchor_symbol=anchor, improve_dim="volatility", top_k=3),
    )
    rec_dict = rec.to_dict()
    eb = build_recommendation_evidence(rec_dict)
    hydrated, valid_e, invalid_e = hydrate_evidence_template("概览：{{E1}}\n首选：{{E2}}", eb, selected_eids=["E1", "E2"])
    assert len(valid_e) == 2 and not invalid_e
    assert rec.recommendations[0].ts_code in hydrated

    # Non-existent evidence_id MUST trigger red line.
    bad_rl = audit_red_lines("引用 {{E99}}", bundle=eb, selected_eids=["E99"])
    assert any("FABRICATED_EVIDENCE_ID" in x for x in bad_rl)

    pitch = render_grounded_pitch(rec_dict)
    ep = agent.run_episode(
        "帮我做 CGIR 互补推荐",
        ScriptedBackend(
            [
                json.dumps(
                    {
                        "action": "tool",
                        "tool": "recommend_stocks",
                        "args": {"style": "defensive_value", "anchor_symbol": anchor, "improve_dim": "volatility", "top_k": 3},
                    }
                ),
                json.dumps({"action": "final", "answer": pitch, "evidence_ids": ["E1", "E2"]}, ensure_ascii=False),
            ]
        ),
        task_type="recommend_stocks",
    )
    rb = evaluate_recommend_reward(ep, expected_style="defensive_value", expected_top_k=3, expected_anchor=anchor)
    assert rb.total >= 0.90
    assert not rb.red_line_violations
