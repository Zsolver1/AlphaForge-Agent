"""Unit tests for SkillMemory, AlphaStore correlation wall, rank-space residual repair, and multi-turn agent."""

from __future__ import annotations

import json

from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    ScriptedBackend,
    SkillMemory,
    render_grounded_pitch,
    run_residual_repair,
)
from alphaforge.sandbox import BacktestConfig, backtest_expression, make_synthetic_panel


def test_skill_memory_retrieval_and_val_rollback() -> None:
    mem = SkillMemory()
    picked = mem.retrieve("因子撞相关性墙了怎么修复", task_type="repair_factor", top_k=1)
    assert len(picked) == 1
    assert picked[0].skill_id == "skill_corr_partial_hedge"

    # Regression on Val split MUST roll back cleanly.
    ok_bad, _ = mem.distill_from_verified_trace(
        skill_id="skill_bad",
        title="Bad Skill",
        task_type="forge_factor",
        trigger="always",
        guidance="bad",
        val_score_before=0.50,
        val_score_after=0.45,
    )
    assert not ok_bad
    assert "skill_bad" not in mem.skills
    assert mem.version == 1

    # Improvement on Val split MUST admit and increment version.
    ok_good, _ = mem.distill_from_verified_trace(
        skill_id="skill_good",
        title="Good Skill",
        task_type="forge_factor",
        trigger="high vol",
        guidance="smooth turnover",
        val_score_before=0.50,
        val_score_after=0.62,
    )
    assert ok_good
    assert "skill_good" in mem.skills
    assert mem.version == 2


def test_correlation_wall_and_residual_repair() -> None:
    panel = make_synthetic_panel(n_days=160, n_stocks=40, seed=42, plant_reversal_signal=True)
    store = AlphaStore(":memory:", corr_limit=0.70, min_abs_icir=0.1, max_turnover=2.0)
    cfg = BacktestConfig(top_k_long_only=10)

    bt1 = backtest_expression("rank(-ts_delta(close, 5) / delay(close, 5))", panel, config=cfg)
    fid1, diag1, admitted1 = store.record_factor(
        bt1, name="rev5", category="reversal", auto_admit_if_qualified=True
    )
    assert admitted1 and diag1.stage == "qualified"

    # Near-clone factor MUST hit correlation wall >= 0.70 against fid1.
    bt2 = backtest_expression("rank(-ts_delta(close, 5) / delay(close, 5)) + 0.05 * rank(-returns)", panel, config=cfg)
    fid2, diag2, admitted2 = store.record_factor(
        bt2, name="rev5_clone", category="reversal", auto_admit_if_qualified=True
    )
    assert not admitted2
    assert diag2.max_corr >= 0.70
    assert diag2.conflict_peer_id == fid1
    assert diag2.stage == "correlation_repair"

    # Residual repair sweeps w-grid cleanly and drops correlation when blending an orthogonal feature.
    cand = "rank(-ts_delta(close, 5) / delay(close, 5)) + 0.6 * rank(-ts_std(returns, 20))"
    rep, _ = run_residual_repair(
        cand,
        bt1.expression,
        panel,
        store.pool_returns_map(),
        corr_limit=0.70,
        min_abs_icir=0.1,
        backtest_config=cfg,
    )
    assert len(rep.sweep) == 5
    assert min(p.max_corr_to_pool for p in rep.sweep) < rep.original_corr


def test_multi_turn_agent_ask_stock_and_recommend_pitch() -> None:
    panel = make_synthetic_panel(n_days=150, n_stocks=40, seed=11)
    sym = str(panel.symbols[0])
    store = AlphaStore(":memory:")
    agent = AlphaForgeAgent(panel, store=store, max_turns=4)

    # 1. Ask-a-stock episode
    backend_ask = ScriptedBackend(
        [
            json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym}}),
            json.dumps({"action": "final", "answer": f"{sym} 已完成全市场正交因子打分，结果如上，仅供参考。"}),
        ]
    )
    ep_ask = agent.run_episode(f"{sym} 现在打几分？", backend_ask, task_type="ask_stock")
    assert ep_ask.success
    assert ep_ask.tool_calls_count == 1
    assert len(ep_ask.artifacts["scorecards"]) == 1

    # 2. Active stock recommendation episode + pitch rendering
    backend_rec = ScriptedBackend(
        [
            json.dumps(
                {
                    "action": "tool",
                    "tool": "recommend_stocks",
                    "args": {"style": "defensive_value", "top_k": 3},
                }
            ),
            json.dumps({"action": "final", "answer": "推荐话术：已按低波高股息风格完成多路召回与 MMR 去重，仅供参考。"}),
        ]
    )
    ep_rec = agent.run_episode("帮我主动推荐 3 只稳健低波股票", backend_rec, task_type="recommend_stocks")
    assert ep_rec.success
    rec_dict = ep_rec.artifacts["recommendations"][0]
    assert len(rec_dict["recommendations"]) == 3
    pitch = render_grounded_pitch(rec_dict)
    assert "AlphaForge 主动荐股话术" in pitch
    assert "风险提示" in pitch

    # Traces persisted to Agent-Lightning-style SQLite store.
    n_traces = store.conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
    assert n_traces == 2
