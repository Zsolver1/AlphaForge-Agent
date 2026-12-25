"""Unit tests for verifiable multi-task RL rewards (zero hallucination checks)."""

from __future__ import annotations

import json

from alphaforge.harness import AlphaForgeAgent, AlphaStore, ScriptedBackend, render_grounded_pitch
from alphaforge.rl.rewards import evaluate_ask_stock_reward, evaluate_recommend_reward
from alphaforge.sandbox import make_synthetic_panel


def test_ask_stock_reward_penalizes_hallucinated_score() -> None:
    panel = make_synthetic_panel(n_days=140, n_stocks=30, seed=5)
    sym = str(panel.symbols[0])
    agent = AlphaForgeAgent(panel, store=AlphaStore(":memory:"), max_turns=4)

    # Hallucinated answer without calling score_stock MUST receive negative/low reward.
    ep_bad = agent.run_episode(
        f"{sym} 打几分？",
        ScriptedBackend([json.dumps({"action": "final", "answer": f"{sym} 打 99.9 分！"})]),
        task_type="ask_stock",
    )
    r_bad = evaluate_ask_stock_reward(ep_bad, expected_symbol=sym)
    assert r_bad.total < 0.0

    # Grounded episode calling score_stock and quoting exact score MUST receive high reward.
    from alphaforge.sandbox import score_stock

    card = score_stock(panel, sym)
    pos_name = card.contributions[0].name
    good_ans = (
        f"{card.name}（{card.ts_code}）量化打分为 {card.score:.2f} 分，行业排名 {card.industry_rank}，"
        f"核心因子 {pos_name}。风险提示：注意波动与分歧风险，仅供参考。"
    )
    ep_good = agent.run_episode(
        f"{sym} 打几分？",
        ScriptedBackend(
            [
                json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym}}),
                json.dumps({"action": "final", "answer": good_ans}, ensure_ascii=False),
            ]
        ),
        task_type="ask_stock",
    )
    r_good = evaluate_ask_stock_reward(ep_good, expected_symbol=sym)
    assert r_good.total >= 0.85
    assert r_good.total > r_bad.total + 0.8


def test_recommend_reward_scores_grounded_pitch_high() -> None:
    panel = make_synthetic_panel(n_days=140, n_stocks=40, seed=9)
    agent = AlphaForgeAgent(panel, store=AlphaStore(":memory:"), max_turns=4)
    from alphaforge.sandbox import UserPreference, recommend_stocks

    rec = recommend_stocks(panel, preference=UserPreference(style="defensive_value", top_k=3))
    pitch = render_grounded_pitch(rec.to_dict())

    ep = agent.run_episode(
        "帮我推荐 3 只稳健股票",
        ScriptedBackend(
            [
                json.dumps({"action": "tool", "tool": "recommend_stocks", "args": {"style": "defensive_value", "top_k": 3}}),
                json.dumps({"action": "final", "answer": pitch}, ensure_ascii=False),
            ]
        ),
        task_type="recommend_stocks",
    )
    rb = evaluate_recommend_reward(ep, expected_style="defensive_value", expected_top_k=3)
    assert rb.total >= 0.90
