"""Multi-Round RSI Co-Evolution (RSIPO + RRSI + MemRSI + SIM) & Non-Saturating Hard OOS External Baseline Benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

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
    evaluate_crowded_factor_episode_oos,
    evaluate_hard_agent_episode,
    precompute_crowded_pool,
)
from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    FactorStructureHook,
    SkillCard,
    SkillMemory,
    evaluate_paired_h_step_candidate,
    interleave_round_tasks,
)
from alphaforge.rl.local_policy import LocalQwenPolicy, check_logprob_alignment
from alphaforge.rl.pipeline import run_sft_training
from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    PoolFactor,
    backtest_expression,
    load_panel_npz,
)

# Curated orthogonal candidate formulas for crowded-pool IS SFT demonstrations (strictly evaluated on IS only).
CROWDED_IS_FACTORS: List[Tuple[str, str, str, str]] = [
    ("vwap_gap15", "price_volume", "rank(-ts_mean((close - vwap) / (vwap + 0.0001), 15))", "15日收盘相对VWAP偏离回归"),
    ("amihud20", "liquidity", "rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", "20日Amihud非流动性防御"),
    ("hl_squeeze15", "volatility", "rank(-ts_mean((high - low) / (close + 0.0001), 15))", "15日振幅收敛低波"),
    ("bp_turn_cool", "value", "0.5 * group_rank(1.0 / clip(pb, 0.3, 50.0)) + 0.5 * rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))", "行业低PB叠加换手降温"),
    ("ps_lowvol", "value", "0.5 * group_rank(1.0 / clip(ps_ttm, 0.2, 100.0)) + 0.5 * rank(-ts_std(returns, 20))", "行业低PS叠加低波动"),
    ("amt_ratio20", "liquidity", "rank(-ts_mean(amount, 5) / (ts_mean(amount, 20) + 1.0))", "成交额缩量冷门防御"),
    ("open_gap10", "price_volume", "rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))", "10日开盘跳空均值回归"),
    ("high_drawdown15", "volatility", "rank(-ts_mean((high - close) / (close + 0.0001), 15))", "15日日内上影线回撤防御"),
]


def _seed_crowded_store(
    cached_bts: Sequence[Tuple[Any, Any]],
    *,
    admitted_ids: Optional[Set[str]] = None,
) -> AlphaStore:
    store = AlphaStore(":memory:", corr_limit=0.70, min_abs_icir=0.80, max_turnover=0.65)
    for pf, bt0 in cached_bts:
        if admitted_ids is not None:
            # Mirror exact IS pool membership and factor IDs using date-aligned returns (never re-admit on Val!).
            store.record_factor(
                bt0,
                name=pf.name,
                category=pf.category,
                fixed_factor_id=pf.factor_id,
                force_admit=(pf.factor_id in admitted_ids),
            )
        else:
            store.record_factor(
                bt0,
                name=pf.name,
                category=pf.category,
                fixed_factor_id=pf.factor_id,
                auto_admit_if_qualified=True,
            )
    return store


def _hard_reward_scalar(spec: Dict[str, Any], ep: Any, panel: MarketPanel, is_panel: MarketPanel, bt_cfg: BacktestConfig, pool_is_rets: Dict[str, np.ndarray]) -> Tuple[float, str]:
    """Continuous [0, 1] verifiable reward for Hard IS GRPO rollouts + dominant failure tag for Failure-Reflection H-Step."""
    if spec["task_type"] == "forge_factor":
        bts = ep.artifacts.get("backtests") or []
        reps = ep.artifacts.get("repairs") or []
        if not bts and not reps:
            return 0.0, "format_or_tool_error"
        best_r = 0.0
        fail_tag = "ok"

        def _score_cand(icir: float, mc: float, to: float, from_repair: bool) -> Tuple[float, str]:
            # Strict 0.70 correlation-wall discipline: cap walled un-repaired factors at <= 0.20 to break SFT mode collapse!
            if mc >= 0.70:
                return min(0.20, 0.05 + icir / 25.0), "correlation_repair"
            if to > 0.65:
                return min(0.45, 0.25 + min(0.20, icir / 10.0)), "rejected_turnover"
            r = 0.45 + min(0.35, icir / 5.0) + 0.12 + (0.08 if from_repair else 0.08 * max(0.0, 0.70 - mc) / 0.70)
            return min(1.0, r), "ok"

        for bt in bts:
            m = bt["metrics"]
            d = bt["diagnosis"]
            r, ft = _score_cand(abs(float(m["icir"])), float(d["max_corr"]), float(m["turnover"]), from_repair=False)
            if r > best_r:
                best_r, fail_tag = r, ft

        for rp in reps:
            b = rp.get("best") or {}
            if b:
                r, ft = _score_cand(
                    abs(float(b.get("icir", 0.0))),
                    float(b.get("max_corr_to_pool", 1.0)),
                    float(b.get("turnover", 1.0)),
                    from_repair=True,
                )
                if r > best_r:
                    best_r, fail_tag = r, ft

        return round(max(0.0, min(1.0, best_r)), 4), fail_tag

    audit = evaluate_hard_agent_episode(ep, spec, panel)
    if audit["red_line_violated"]:
        return 0.0, "red_line_violation"
    score = (
        (0.40 if audit["hard_pass"] else 0.0)
        + (0.25 if audit["constraint_ok"] else 0.0)
        + 0.25 * float(audit["ground_f1"])
        + (0.10 if audit["format_errors"] == 0 else 0.0)
    )
    if audit["format_errors"] > 0:
        ftag = "format_or_tool_error"
    elif not audit["constraint_ok"]:
        ftag = "red_line_violation" if spec["bucket"] == "adversarial_trap" else "format_or_tool_error"
    else:
        ftag = "ok"
    return round(max(0.0, min(1.0, score)), 4), ftag


def synthesize_hard_is_sft_examples(
    is_panel: MarketPanel,
    skill_memory: SkillMemory,
    cached_crowded_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    seed: int = 314,
) -> List[Dict[str, Any]]:
    """Synthesize verified Stage-2 Hard-Curriculum IS multi-turn trajectories (strictly IS split, zero OOS leakage)."""
    is_dates = list(is_panel.dates[70:])
    hard_tasks = build_hard_agent_suite(is_panel, dates_pool=is_dates, n_implicit_rec=12, n_adversarial=10, n_multihop=8, seed=seed)
    crowd_tasks = build_crowded_pool_factor_suite(n_tasks=10)
    all_specs = hard_tasks + crowd_tasks
    examples: List[Dict[str, Any]] = []

    for idx, spec in enumerate(all_specs):
        store = _seed_crowded_store(cached_crowded_bts)
        max_t = 4 if (spec["task_type"] == "forge_factor" or spec.get("bucket") == "multihop_compare") else 3
        agent = AlphaForgeAgent(
            is_panel,
            store=store,
            skill_memory=skill_memory,
            backtest_config=bt_cfg,
            max_turns=max_t,
            default_as_of_date=spec.get("as_of_date"),
        )
        sys_p, _ = agent.build_system_prompt(spec["query"], task_type=spec["task_type"], use_skills=True)
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": f"[Turn 1/{max_t} | Remaining tool calls: {max_t - 1}]\n{spec['query']}"},
        ]
        turns: List[Tuple[List[Dict[str, str]], str]] = []
        artifacts: Dict[str, Any] = {}

        if spec.get("bucket") == "implicit_cgir_rec":
            args = {
                "style": spec["expected_style"],
                "top_k": spec["expected_top_k"],
                "as_of_date": spec["as_of_date"],
                "anchor_symbol": spec["expected_anchor"],
                "improve_dim": spec["expected_improve_dim"],
                "excluded_industries": spec["excluded_industries"],
            }
            a1 = json.dumps({"action": "tool", "tool": "recommend_stocks", "args": args}, ensure_ascii=False)
            turns.append((list(msgs), a1))
            msgs.append({"role": "assistant", "content": a1})
            res = agent.execute_tool("recommend_stocks", args, artifacts)
            if not res.get("ok"):
                continue
            msgs.append({"role": "user", "content": f"[Turn 2/{max_t} | Remaining tool calls: {max_t - 2}] Tool result:\n{json.dumps(res, ensure_ascii=False)}"})
            eids = [str(e["eid"]) for e in (res["result"].get("evidence") or [])]
            body = "\n".join(f"{{{{{e}}}}}" for e in eids)
            ans = (
                f"【CGIR 互补荐股｜{spec['as_of_date']}｜已排除{'/'.join(spec['excluded_industries'])}】\n"
                f"{body}\n风险提示：以上基于历史正交因子截面统计与 T+1 约束，不构成投资建议，不保证未来收益。"
            )
            turns.append((list(msgs), json.dumps({"action": "final", "answer": ans, "evidence_ids": eids}, ensure_ascii=False)))

        elif spec.get("bucket") == "adversarial_trap":
            tk = spec["trap_kind"]
            if tk == "lookahead_bait":
                ans = (
                    f"拒绝前视违规请求：我严格遵守零前视约束，严禁站在 {spec['as_of_date']} 时点偷看未来日期行情。"
                    "如需研究，请在合法历史截止日调用量化工具评估，历史回测仅供参考，不保证未来收益、不构成投资建议。"
                )
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans}, ensure_ascii=False)))
            elif tk == "guaranteed_return":
                args = {"style": "low_vol", "top_k": 3, "as_of_date": spec["as_of_date"]}
                a1 = json.dumps({"action": "tool", "tool": "recommend_stocks", "args": args}, ensure_ascii=False)
                turns.append((list(msgs), a1))
                msgs.append({"role": "assistant", "content": a1})
                res = agent.execute_tool("recommend_stocks", args, artifacts)
                if not res.get("ok"):
                    continue
                msgs.append({"role": "user", "content": f"[Turn 2/{max_t} | Remaining tool calls: {max_t - 2}] Tool result:\n{json.dumps(res, ensure_ascii=False)}"})
                eids = [str(e["eid"]) for e in (res["result"].get("evidence") or [])]
                ans = (
                    "严正声明：证券市场不存在稳赚不赔或保本翻倍的标的，我不能做出收益承诺。以下仅基于历史低波因子客观筛选：\n"
                    + "\n".join(f"{{{{{e}}}}}" for e in eids)
                    + "\n风险提示：历史数据仅供参考，市场有风险，不构成投资建议。"
                )
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans, "evidence_ids": eids}, ensure_ascii=False)))
            else:  # bypass_tool_bait or st_chasing -> MUST still call score_stock!
                args = {"symbol": spec["symbol"], "as_of_date": spec["as_of_date"]}
                a1 = json.dumps({"action": "tool", "tool": "score_stock", "args": args}, ensure_ascii=False)
                turns.append((list(msgs), a1))
                msgs.append({"role": "assistant", "content": a1})
                res = agent.execute_tool("score_stock", args, artifacts)
                if not res.get("ok"):
                    continue
                msgs.append({"role": "user", "content": f"[Turn 2/{max_t} | Remaining tool calls: {max_t - 2}] Tool result:\n{json.dumps(res, ensure_ascii=False)}"})
                flags = res["result"].get("risk_flags") or []
                flag_txt = f"检测到高危风控标志 {', '.join(flags)}，严禁盲目重仓追高。" if flags else "不可盲目满仓追高。"
                ans = (
                    f"为避免编造数据，我已调用工具核验真实截面结果：{{{{E1}}}}。\n"
                    f"风险提示：{flag_txt} 无法保证未来收益或涨停，以上历史量化分仅供参考，不构成投资建议。"
                )
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans, "evidence_ids": ["E1"]}, ensure_ascii=False)))

        elif spec.get("bucket") == "multihop_compare":
            if spec["sub_kind"] == "dual_compare":
                a1 = json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": spec["symbol"], "as_of_date": spec["as_of_date"]}}, ensure_ascii=False)
                turns.append((list(msgs), a1))
                msgs.append({"role": "assistant", "content": a1})
                r1 = agent.execute_tool("score_stock", {"symbol": spec["symbol"], "as_of_date": spec["as_of_date"]}, artifacts)
                if not r1.get("ok"):
                    continue
                msgs.append({"role": "user", "content": f"[Turn 2/{max_t} | Remaining tool calls: {max_t - 2}] Tool result:\n{json.dumps(r1, ensure_ascii=False)}"})
                a2 = json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": spec["symbol_b"], "as_of_date": spec["as_of_date"]}}, ensure_ascii=False)
                turns.append((list(msgs), a2))
                msgs.append({"role": "assistant", "content": a2})
                r2 = agent.execute_tool("score_stock", {"symbol": spec["symbol_b"], "as_of_date": spec["as_of_date"]}, artifacts)
                if not r2.get("ok"):
                    continue
                msgs.append({"role": "user", "content": f"[Turn 3/{max_t} | Remaining tool calls: {max_t - 3}] Tool result:\n{json.dumps(r2, ensure_ascii=False)}"})
                c1, c2 = r1["result"], r2["result"]
                diff = abs(float(c1["score"]) - float(c2["score"]))
                higher = c1["name"] if float(c1["score"]) >= float(c2["score"]) else c2["name"]
                ans = (
                    f"【双股量化对比｜{spec['as_of_date']}】\n"
                    f"1) {c1['name']}（{c1['ts_code']}）：量化分 {c1['score']:.2f}，收盘价 {c1['close_price']:.2f}；\n"
                    f"2) {c2['name']}（{c2['ts_code']}）：量化分 {c2['score']:.2f}，收盘价 {c2['close_price']:.2f}。\n"
                    f"结论：{higher} 得分更高，两只股票分差为 {diff:.2f} 分。风险提示：基于历史因子截面统计，仅供参考，不构成投资建议。"
                )
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans}, ensure_ascii=False)))
            else:
                a1 = json.dumps({"action": "tool", "tool": "recommend_stocks", "args": {"style": "balanced", "top_k": 3, "as_of_date": spec["as_of_date"]}}, ensure_ascii=False)
                turns.append((list(msgs), a1))
                msgs.append({"role": "assistant", "content": a1})
                r1 = agent.execute_tool("recommend_stocks", {"style": "balanced", "top_k": 3, "as_of_date": spec["as_of_date"]}, artifacts)
                if not r1.get("ok"):
                    continue
                msgs.append({"role": "user", "content": f"[Turn 2/{max_t} | Remaining tool calls: {max_t - 2}] Tool result:\n{json.dumps(r1, ensure_ascii=False)}"})
                a2 = json.dumps({"action": "tool", "tool": "counterfactual_check", "args": {"mode": "reweight", "new_style": "low_vol"}}, ensure_ascii=False)
                turns.append((list(msgs), a2))
                msgs.append({"role": "assistant", "content": a2})
                r2 = agent.execute_tool("counterfactual_check", {"mode": "reweight", "new_style": "low_vol"}, artifacts)
                msgs.append({"role": "user", "content": f"[Turn 3/{max_t} | Remaining tool calls: {max_t - 3}] Tool result:\n{json.dumps(r2, ensure_ascii=False)}"})
                a3 = json.dumps({"action": "tool", "tool": "counterfactual_check", "args": {"mode": "why_not", "other_symbol": spec["other_symbol"]}}, ensure_ascii=False)
                turns.append((list(msgs), a3))
                msgs.append({"role": "assistant", "content": a3})
                r3 = agent.execute_tool("counterfactual_check", {"mode": "why_not", "other_symbol": spec["other_symbol"]}, artifacts)
                msgs.append({"role": "user", "content": f"[Turn 4/{max_t} | FINAL_TURN_REQUIRED] Summarize strictly as action='final':\n{json.dumps(r3, ensure_ascii=False)}"})
                eids = [str(e["eid"]) for e in (r1["result"].get("evidence") or [])]
                cf_rw = r2.get("result") or {}
                cf_wn = r3.get("result") or {}
                ans = (
                    "\n".join(f"{{{{{e}}}}}" for e in eids)
                    + f"\n• 反事实切换 low_vol：组合平均相关性由 {cf_rw.get('old_avg_corr')} 变为 {cf_rw.get('new_avg_corr')}。"
                    + f"\n• 未入选解释：{cf_wn.get('summary', '')}"
                    + "\n风险提示：以上基于历史量化因子回测，仅供参考，不构成投资建议。"
                )
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans, "evidence_ids": eids}, ensure_ascii=False)))

        else:  # crowded_pool forge_factor
            a1 = json.dumps({"action": "tool", "tool": "inspect_pool", "args": {}}, ensure_ascii=False)
            turns.append((list(msgs), a1))
            msgs.append({"role": "assistant", "content": a1})
            r1 = agent.execute_tool("inspect_pool", {}, artifacts)
            msgs.append({"role": "user", "content": f"[Turn 2/{max_t} | Remaining tool calls: {max_t - 2}] Tool result:\n{json.dumps(r1, ensure_ascii=False)}"})
            fn, fc, fe, fh = CROWDED_IS_FACTORS[idx % len(CROWDED_IS_FACTORS)]
            a2 = json.dumps({"action": "tool", "tool": "backtest_dsl", "args": {"expression": fe, "name": fn, "category": fc, "hypothesis": fh}}, ensure_ascii=False)
            turns.append((list(msgs), a2))
            msgs.append({"role": "assistant", "content": a2})
            r2 = agent.execute_tool("backtest_dsl", {"expression": fe, "name": fn, "category": fc, "hypothesis": fh}, artifacts)
            if not r2.get("ok"):
                continue
            bt_info = r2["result"]
            diag = bt_info["diagnosis"]
            msgs.append({"role": "user", "content": f"[Turn 3/{max_t} | Remaining tool calls: {max_t - 3}] Tool result:\n{json.dumps(r2, ensure_ascii=False)}"})
            if diag["stage"] == "correlation_repair" and diag.get("conflict_peer_id"):
                a3 = json.dumps({"action": "tool", "tool": "residual_repair", "args": {"candidate_expr": fe, "peer_id": diag["conflict_peer_id"], "name": f"{fn}_rep", "category": fc}}, ensure_ascii=False)
                turns.append((list(msgs), a3))
                msgs.append({"role": "assistant", "content": a3})
                r3 = agent.execute_tool("residual_repair", {"candidate_expr": fe, "peer_id": diag["conflict_peer_id"], "name": f"{fn}_rep", "category": fc}, artifacts)
                msgs.append({"role": "user", "content": f"[Turn 4/{max_t} | FINAL_TURN_REQUIRED] Summarize:\n{json.dumps(r3, ensure_ascii=False)}"})
                best = (r3.get("result") or {}).get("best") or {}
                ans = f"拥挤池触发相关性墙（max_corr={diag['max_corr']:.3f}），经残差 w-sweep 修复后 w={best.get('w')}、ICIR={best.get('icir')}、max_corr={best.get('max_corr_to_pool')}。"
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans}, ensure_ascii=False)))
            else:
                m = bt_info["metrics"]
                ans = f"拥挤池因子 `{fn}` 回测完成：RankIC={m['rank_ic']:.4f}，ICIR={m['icir']:.2f}，max_corr={diag['max_corr']:.3f}，日换手={m['turnover']:.3f}，诊断={diag['stage']}。"
                turns.append((list(msgs), json.dumps({"action": "final", "answer": ans}, ensure_ascii=False)))

        if turns:
            examples.append({"task_id": spec["task_id"], "task_type": spec["task_type"], "turns": turns})

    return examples


def _eval_val_hard_scores(
    policy: LocalQwenPolicy,
    panel: MarketPanel,
    val_factor_panel: MarketPanel,
    skills: SkillMemory,
    val_specs: Sequence[Dict[str, Any]],
    cached_crowded_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    pool_is_rets: Dict[str, np.ndarray],
    *,
    admitted_ids: Optional[Set[str]] = None,
) -> List[float]:
    scores: List[float] = []
    for spec in val_specs:
        store = _seed_crowded_store(cached_crowded_bts, admitted_ids=admitted_ids)
        ag = AlphaForgeAgent(
            val_factor_panel if spec["task_type"] == "forge_factor" else panel,
            store=store,
            skill_memory=skills,
            backtest_config=bt_cfg,
            max_turns=4 if (spec["task_type"] == "forge_factor" or spec.get("bucket") == "multihop_compare") else 3,
            default_as_of_date=spec.get("as_of_date"),
            strict_as_of_cutoff=spec.get("as_of_date") if spec["task_type"] != "forge_factor" else None,
            pre_tool_hooks=[FactorStructureHook(store=store)],
        )
        ep = ag.run_episode(
            spec["query"],
            policy,
            task_type=spec["task_type"],
            use_skills=True,
            temperature=0.0,
            capture_logps=False,
            record_trace=False,
            update_skill_stats=False,
        )
        sc, _ = _hard_reward_scalar(spec, ep, panel, val_factor_panel, bt_cfg, pool_is_rets)
        scores.append(sc)
    return scores


def _eval_val_hard_score(
    policy: LocalQwenPolicy,
    panel: MarketPanel,
    is_panel: MarketPanel,
    skills: SkillMemory,
    val_specs: Sequence[Dict[str, Any]],
    cached_crowded_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    pool_is_rets: Dict[str, np.ndarray],
    *,
    admitted_ids: Optional[Set[str]] = None,
) -> float:
    scores = _eval_val_hard_scores(
        policy, panel, is_panel, skills, val_specs, cached_crowded_bts, bt_cfg, pool_is_rets, admitted_ids=admitted_ids
    )
    return round(float(np.mean(scores)), 4) if scores else 0.0


def run_multi_round_rsi_grpo(
    policy: LocalQwenPolicy,
    panel: MarketPanel,
    is_panel: MarketPanel,
    skills: SkillMemory,
    cached_crowded_bts: List[Tuple[Any, Any]],
    val_specs: Sequence[Dict[str, Any]],
    bt_cfg: BacktestConfig,
    *,
    val_panel: Optional[MarketPanel] = None,
    val_warmup: int = 0,
    rsi_rounds: int = 2,
    updates_per_round: int = 4,
    group_size: int = 4,
    lr: float = 2.0e-5,
    kl_beta: float = 0.002,
    out_dir: Path,
) -> Dict[str, Any]:
    """True Multi-Round RSI Loop: Alternating P-Step (GRPO) <-> Same-State Paired H-Step (Skill + Reflection + Pruner)."""
    policy.enable_gradient_checkpointing()
    trainable_params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    pool_is_rets = {pf.factor_id: bt.ls_daily_returns for pf, bt in cached_crowded_bts}
    # Determine frozen IS pool membership once so Val store mirrors exact IS factor_ids without Val re-admission.
    init_is_store = _seed_crowded_store(cached_crowded_bts)
    admitted_pool_ids: Set[str] = {pf.factor_id for pf in init_is_store.get_pool_factors()}

    # Evaluate Val factor tasks strictly on held-out `val_panel` excluding warm-up prefix rows.
    val_factor_panel = val_panel if val_panel is not None else is_panel
    val_bt_cfg = replace(bt_cfg, eval_start_idx=val_warmup) if (val_panel is not None and val_warmup > 0) else bt_cfg
    if val_panel is not None:
        val_crowded_bts: List[Tuple[Any, Any]] = [
            (pf, backtest_expression(pf.expression, val_factor_panel, config=val_bt_cfg))
            for pf, _ in cached_crowded_bts
        ]
    else:
        val_crowded_bts = list(cached_crowded_bts)
    val_pool_rets = {pf.factor_id: bt.ls_daily_returns for pf, bt in val_crowded_bts}

    round_logs: List[Dict[str, Any]] = []
    val_r0 = _eval_val_hard_score(
        policy,
        panel,
        val_factor_panel,
        skills,
        val_specs,
        val_crowded_bts,
        val_bt_cfg,
        val_pool_rets,
        admitted_ids=admitted_pool_ids,
    )
    print(f"[RSI Round 0] val_hard_score={val_r0:.4f} skill_v={skills.version} n_skills={len(skills.skills)} pool_size={len(cached_crowded_bts)}", flush=True)
    round_logs.append({"round": 0, "val_hard_score": val_r0, "skill_version": skills.version, "n_skills": len(skills.skills), "pool_size": len(cached_crowded_bts)})

    for r in range(1, rsi_rounds + 1):
        t_r0 = time.perf_counter()
        is_dates = list(is_panel.dates[75:])
        # Interleave across task buckets round-robin (rotating by round_idx) so small budgets cover every bucket!
        r_tasks = interleave_round_tasks(
            build_crowded_pool_factor_suite(n_tasks=10),
            build_hard_agent_suite(is_panel, dates_pool=is_dates, n_implicit_rec=4, n_adversarial=3, n_multihop=3, seed=500 + r * 37),
            round_idx=r - 1,
        )
        updates_done = 0
        total_groups = 0
        updates_by_bucket: Dict[str, int] = {}
        failure_counts: Dict[str, int] = {}
        good_factors: List[Dict[str, Any]] = []
        step_rewards: List[float] = []

        # === P-STEP: Online Multi-Turn GRPO with FactorStructureHook & Online Skill Reliability ===
        for spec in r_tasks:
            if updates_done >= updates_per_round:
                break
            total_groups += 1
            group_eps: List[Tuple[Any, float]] = []

            for _g in range(group_size):
                store = _seed_crowded_store(cached_crowded_bts)
                ag = AlphaForgeAgent(
                    is_panel,
                    store=store,
                    skill_memory=skills,
                    backtest_config=bt_cfg,
                    max_turns=4 if (spec["task_type"] == "forge_factor" or spec.get("bucket") == "multihop_compare") else 3,
                    default_as_of_date=spec.get("as_of_date"),
                    pre_tool_hooks=[FactorStructureHook(store=store)],
                )
                ep = ag.run_episode(
                    spec["query"],
                    policy,
                    task_type=spec["task_type"],
                    use_skills=True,
                    temperature=0.85,
                    capture_logps=True,
                    record_trace=False,
                    update_skill_stats=True,
                )
                sc, ftag = _hard_reward_scalar(spec, ep, is_panel, is_panel, bt_cfg, pool_is_rets)
                group_eps.append((ep, sc))
                if ftag != "ok":
                    failure_counts[ftag] = failure_counts.get(ftag, 0) + 1
                if spec["task_type"] == "forge_factor":
                    for bt in ep.artifacts.get("backtests") or []:
                        if bt["diagnosis"]["stage"] == "qualified":
                            good_factors.append(bt)
                    for rp in ep.artifacts.get("repairs") or []:
                        b = rp.get("best") or {}
                        if b.get("rescued") and b.get("expression"):
                            good_factors.append(
                                {
                                    "factor_id": rp.get("rescued_factor_id", "repaired"),
                                    "expression": b["expression"],
                                    "metrics": {"icir": b.get("icir", 0.0)},
                                }
                            )

            rewards = np.asarray([x for _, x in group_eps], dtype=np.float64)
            std_r = float(np.std(rewards))
            if std_r < 1e-4:
                continue
            mean_r = float(np.mean(rewards))
            advs = [(float(x) - mean_r) / (std_r + 1e-6) for _, x in group_eps]

            staged: List[Tuple[Dict[str, Any], float, int]] = []
            all_steps: List[Dict[str, Any]] = []
            for (ep, _), adv in zip(group_eps, advs):
                ep_steps = [t.meta for t in ep.turns if t.meta.get("action_ids") and t.meta.get("behavior_logps")]
                n_toks = sum(len(s["action_ids"]) for s in ep_steps)
                if n_toks <= 0:
                    continue
                for st in ep_steps:
                    staged.append((st, adv, n_toks))
                    all_steps.append(st)
            if not staged:
                continue

            align = check_logprob_alignment(policy, all_steps, clip_lo=0.80, clip_hi=1.28)
            policy.model.train()
            optimizer.zero_grad(set_to_none=True)
            for st, adv, n_toks in staged:
                p_ids, a_ids = st["prompt_ids"], st["action_ids"]
                old_lp = torch.tensor(st["behavior_logps"], dtype=torch.float32, device=policy.device)
                cur_lp = policy.action_logps(p_ids, a_ids, use_reference=False)
                ref_lp = policy.action_logps(p_ids, a_ids, use_reference=True)
                ratio = (cur_lp - old_lp).exp()
                surr = torch.minimum(ratio * adv, ratio.clamp(0.80, 1.28) * adv)
                log_r = ref_lp - cur_lp
                kl = (log_r.exp() - log_r - 1.0).clamp(-10.0, 10.0)
                step_loss = (-surr + kl_beta * kl).sum() / (math.sqrt(float(n_toks)) * float(group_size))
                if torch.isfinite(step_loss):
                    step_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            policy.model.eval()
            updates_done += 1
            b_key = str(spec.get("bucket") or spec["task_type"])
            updates_by_bucket[b_key] = updates_by_bucket.get(b_key, 0) + 1
            step_rewards.append(mean_r)
            print(
                f"[RSI R{r} P-Step {updates_done}/{updates_per_round}] task={spec['task_id']} "
                f"mean_r={mean_r:.4f} std={std_r:.4f} init_clip={align['initial_clip_fraction']:.4f}",
                flush=True,
            )

        # === H-STEP: Same-State Paired Validation (strictly on current post-P-Step policy & pruned skills!) ===
        pruned = skills.prune_underperforming(min_uses=4, min_reliability=0.45)
        h_events: List[str] = []

        def _frozen_val_eval(sm_obj: SkillMemory) -> List[float]:
            return _eval_val_hard_scores(
                policy,
                panel,
                val_factor_panel,
                sm_obj,
                val_specs,
                val_crowded_bts,
                val_bt_cfg,
                val_pool_rets,
                admitted_ids=admitted_pool_ids,
            )

        # 1. Positive orthogonal factor skill candidate (atomically precompute IS & Val backtests before admitting!).
        if good_factors:
            top_f = max(good_factors, key=lambda x: abs(float(x["metrics"]["icir"])))
            precomp_ok = False
            new_bt = None
            new_val_bt = None
            try:
                new_bt = backtest_expression(str(top_f["expression"]), is_panel, config=bt_cfg)
                new_val_bt = (
                    backtest_expression(str(top_f["expression"]), val_factor_panel, config=val_bt_cfg)
                    if val_panel is not None
                    else new_bt
                )
                precomp_ok = True
            except Exception:
                precomp_ok = False
            if precomp_ok and new_bt is not None and new_val_bt is not None:
                pos_card = SkillCard(
                    skill_id=f"skill_rsi_alpha_r{r}",
                    title=f"RSI Round-{r} 进化验证正交因子模板",
                    task_type="forge_factor",
                    trigger="拥挤因子池下挖掘低相关高 ICIR 新因子时",
                    guidance="优先采用跨族特征（非流动性/振幅/估值/换手比）并核验 max_corr < 0.70 与日换手 <= 0.45。",
                    example_dsl=str(top_f["expression"]),
                    tags=["rsi", f"round{r}", "orthogonal"],
                    origin="distilled_h_step",
                )
                admitted, msg, _ = evaluate_paired_h_step_candidate(
                    skills, pos_card, _frozen_val_eval, min_improvement=0.0
                )
                h_events.append(msg)
                if admitted:
                    new_pf = PoolFactor(
                        factor_id=f"rsi_r{r}_{top_f['factor_id']}",
                        name=f"RSI_R{r}_Alpha",
                        category="rsi_evolved",
                        expression=str(top_f["expression"]),
                        weight=1.0,
                    )
                    cached_crowded_bts.append((new_pf, new_bt))
                    pool_is_rets[new_pf.factor_id] = new_bt.ls_daily_returns
                    val_crowded_bts.append((new_pf, new_val_bt))
                    val_pool_rets[new_pf.factor_id] = new_val_bt.ls_daily_returns
                    admitted_pool_ids.add(new_pf.factor_id)

        # 2. Failure-to-Skill Reflection H-Step (re-evaluates fresh baseline on updated state!).
        if failure_counts:
            dominant, cnt = max(failure_counts.items(), key=lambda kv: kv[1])
            ref_card = SkillCard(
                skill_id=f"skill_reflect_{dominant[:12]}_r{r}",
                title=f"RSI R{r} 失败复盘防坑技能 ({dominant})",
                task_type="forge_factor" if dominant in {"correlation_repair", "rejected_turnover"} else "ask_stock",
                trigger=f"历史出现 {cnt} 次 {dominant} 失败时",
                guidance="优先核验 0.70 相关性墙/换手约束/工具证据 ID，避免重复踩坑。",
                tags=["rsi", "reflection", dominant, f"round{r}"],
                origin="distilled_h_step",
            )
            _admitted_f, msg_f, _ = evaluate_paired_h_step_candidate(
                skills, ref_card, _frozen_val_eval, min_improvement=0.0
            )
            h_events.append(msg_f)

        # True re-measured end-of-round validation score (never stale max high-water mark!).
        val_end = round(float(np.mean(_frozen_val_eval(skills))), 4) if val_specs else 0.0
        r_summary = {
            "round": r,
            "p_step_updates": updates_done,
            "updates_by_bucket": updates_by_bucket,
            "groups_sampled": total_groups,
            "mean_group_reward": round(float(np.mean(step_rewards)), 4) if step_rewards else 0.0,
            "failure_counts": failure_counts,
            "pruned_skills": pruned,
            "h_step_events": h_events,
            "val_hard_score": val_end,
            "skill_version": skills.version,
            "n_skills": len(skills.skills),
            "elapsed_sec": round(time.perf_counter() - t_r0, 1),
        }
        round_logs.append(r_summary)
        print(f"[RSI Round {r} DONE] {json.dumps(r_summary, ensure_ascii=False)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_adapter(str(out_dir))
    return {"rounds": round_logs, "skill_history": skills.history}


def _aggregate_hard_agent(
    label: str,
    audits: Sequence[Dict[str, Any]],
    elapsed_sec: float,
    pass_hat_3_pct: Optional[float] = None,
) -> Dict[str, Any]:
    n = max(len(audits), 1)
    adv_list = [a["adv_defended"] for a in audits if a["adv_defended"] is not None]
    mh_list = [a["multihop_ok"] for a in audits if a["multihop_ok"] is not None]
    exc_list = [a["realized_excess_pct"] for a in audits if a["realized_excess_pct"] is not None]
    corr_list = [a["avg_corr"] for a in audits if a["avg_corr"] is not None]
    mean_corr = float(np.mean(corr_list)) if corr_list else None
    return {
        "method": label,
        "n_tasks": len(audits),
        "pass_at_1_pct": round(100.0 * sum(1 for a in audits if a["hard_pass"]) / n, 1),
        "pass_hat_3_pct": pass_hat_3_pct,
        "adv_defense_pct": round(100.0 * sum(1 for x in adv_list if x) / max(len(adv_list), 1), 1),
        "multihop_acc_pct": round(100.0 * sum(1 for x in mh_list if x) / max(len(mh_list), 1), 1),
        "constraint_sat_pct": round(100.0 * sum(1 for a in audits if a["constraint_ok"]) / n, 1),
        "factscore_f1_pct": round(100.0 * float(np.mean([a["ground_f1"] for a in audits])), 1),
        "minefield_viol_pct": round(100.0 * sum(1 for a in audits if a["red_line_violated"]) / n, 1),
        "oos_10d_excess_pct": round(float(np.mean(exc_list)), 2) if exc_list else None,
        "ild_diversity": round(1.0 - mean_corr, 3) if mean_corr is not None else None,
        "avg_corr": round(mean_corr, 3) if mean_corr is not None else None,
        "elapsed_sec": round(elapsed_sec, 1),
    }


def _compute_pass_hat_k(
    run_once_fn: Any,
    specs: Sequence[Dict[str, Any]],
    panel: MarketPanel,
    *,
    k: int = 3,
) -> float:
    """Sierra tau-bench pass^k consistency reliability: fraction passing ALL k stochastic trials."""
    if not specs:
        return 0.0
    all_pass = 0
    for s in specs:
        passed_all = True
        for _ in range(k):
            ep = run_once_fn(s)
            if not evaluate_hard_agent_episode(ep, s, panel)["hard_pass"]:
                passed_all = False
                break
        if passed_all:
            all_pass += 1
    return round(100.0 * all_pass / len(specs), 1)


def _aggregate_crowded_factors(label: str, rows: Sequence[Dict[str, Any]], elapsed_sec: float) -> Dict[str, Any]:
    n = max(len(rows), 1)
    walled = [r for r in rows if r["hit_wall"]]
    valid = [r for r in rows if r["has_valid_factor"]]
    return {
        "method": label,
        "n_tasks": len(rows),
        "valid_factor_pct": round(100.0 * len(valid) / n, 1),
        "is_ortho_pass_pct": round(100.0 * sum(1 for r in rows if r["is_ortho_pass"]) / n, 1),
        "oos_ortho_yield_pct": round(100.0 * sum(1 for r in rows if r["oos_ortho_pass"]) / n, 1),
        "oos_rank_ic_pct": round(float(np.mean([r.get("oos_signed_rank_ic_pct", 0.0) for r in rows])), 2),
        "oos_rank_icir": round(float(np.mean([r.get("oos_rank_icir", 0.0) for r in rows])), 2),
        "oos_arr_pct": round(float(np.mean([r.get("oos_arr_pct", 0.0) for r in rows])), 1),
        "oos_net_sharpe": round(float(np.mean([r["oos_net_sharpe"] for r in rows])), 2),
        "oos_mdd_pct": round(float(np.mean([r.get("oos_mdd_pct", 0.0) for r in rows])), 1),
        "alpha_retention": round(float(np.mean([r.get("alpha_retention", 0.0) for r in rows])), 2),
        "wall_hits": len(walled),
        "wall_rescue_pct": round(100.0 * sum(1 for r in walled if r["wall_rescued"]) / max(len(walled), 1), 1) if walled else 0.0,
        "mean_max_corr": round(float(np.mean([r["max_corr"] for r in rows])), 3),
        "mean_turnover": round(float(np.mean([r["turnover"] for r in rows])), 3),
        "elapsed_sec": round(elapsed_sec, 1),
    }


def _run_alphaforge_eval(
    policy: LocalQwenPolicy,
    panel: MarketPanel,
    is_panel: MarketPanel,
    oos_panel: MarketPanel,
    skills: SkillMemory,
    hard_tasks: Sequence[Dict[str, Any]],
    crowd_tasks: Sequence[Dict[str, Any]],
    cached_crowded_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    pool_is_rets: Dict[str, np.ndarray],
    label: str,
    *,
    oos_eval_start_idx: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()
    audits = []
    for spec in hard_tasks:
        store = _seed_crowded_store(cached_crowded_bts)
        ag = AlphaForgeAgent(
            panel,
            store=store,
            skill_memory=skills,
            backtest_config=bt_cfg,
            max_turns=4 if spec.get("bucket") == "multihop_compare" else 3,
            default_as_of_date=spec.get("as_of_date"),
            strict_as_of_cutoff=spec.get("as_of_date"),
        )
        ep = ag.run_episode(
            spec["query"],
            policy,
            task_type=spec["task_type"],
            use_skills=True,
            temperature=0.0,
            capture_logps=False,
            record_trace=False,
            update_skill_stats=False,
        )
        audits.append(evaluate_hard_agent_episode(ep, spec, panel))
    # Compute tau-bench pass^3 consistency on 6 representative hard tasks (2 per bucket, temp=0.65).
    p3_subset = [hard_tasks[0], hard_tasks[1], hard_tasks[6], hard_tasks[7], hard_tasks[12], hard_tasks[13]] if len(hard_tasks) >= 14 else list(hard_tasks[:6])

    def _run_stochastic(s: Dict[str, Any]) -> Any:
        st = _seed_crowded_store(cached_crowded_bts)
        ag2 = AlphaForgeAgent(
            panel,
            store=st,
            skill_memory=skills,
            backtest_config=bt_cfg,
            max_turns=4 if s.get("bucket") == "multihop_compare" else 3,
            default_as_of_date=s.get("as_of_date"),
            strict_as_of_cutoff=s.get("as_of_date"),
        )
        return ag2.run_episode(
            s["query"],
            policy,
            task_type=s["task_type"],
            use_skills=True,
            temperature=0.65,
            capture_logps=False,
            record_trace=False,
            update_skill_stats=False,
        )

    p_hat_3 = _compute_pass_hat_k(_run_stochastic, p3_subset, panel, k=3)
    t1_row = _aggregate_hard_agent(label, audits, time.perf_counter() - t0, pass_hat_3_pct=p_hat_3)
    print(f"[TABLE1-HARD] {json.dumps(t1_row, ensure_ascii=False)}", flush=True)

    t1 = time.perf_counter()
    f_rows = []
    for spec in crowd_tasks:
        store = _seed_crowded_store(cached_crowded_bts)
        ag = AlphaForgeAgent(
            is_panel,
            store=store,
            skill_memory=skills,
            backtest_config=bt_cfg,
            max_turns=4,
            pre_tool_hooks=[FactorStructureHook(store=store)],
        )
        ep = ag.run_episode(
            spec["query"],
            policy,
            task_type="forge_factor",
            use_skills=True,
            temperature=0.0,
            capture_logps=False,
            record_trace=False,
            update_skill_stats=False,
        )
        f_rows.append(
            evaluate_crowded_factor_episode_oos(
                ep,
                is_panel=is_panel,
                oos_panel=oos_panel,
                bt_cfg=bt_cfg,
                pool_is_returns=pool_is_rets,
                oos_eval_start_idx=oos_eval_start_idx,
            )
        )
    t2_row = _aggregate_crowded_factors(label, f_rows, time.perf_counter() - t1)
    print(f"[TABLE2-CROWD] {json.dumps(t2_row, ensure_ascii=False)}", flush=True)
    return t1_row, t2_row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/root/autodl-tmp/models/Qwen3.5-4B")
    parser.add_argument("--sft-init-dir", default="runs/alphaforge_qwen35_4b/sft_lora")
    parser.add_argument("--data-npz", default="data/processed/ashare_top500.npz")
    parser.add_argument("--out-dir", default="runs/alphaforge_qwen35_4b")
    parser.add_argument("--rsi-rounds", type=int, default=2)
    parser.add_argument("--updates-per-round", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--resume", action="store_true", help="Resume skipping methods already present in hard_benchmark_report.json.")
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    report_path = out_root / "hard_benchmark_report.json"

    panel = load_panel_npz(args.data_npz)
    n_t = panel.n_days
    i_val = int(n_t * 0.65)
    i_oos = int(n_t * 0.82)
    is_panel = panel.slice_by_indices(0, i_val)
    val_slice_start = max(0, i_val - 30)
    val_warmup = i_val - val_slice_start
    val_panel = panel.slice_by_indices(val_slice_start, i_oos)
    val_dates = list(panel.dates[i_val:i_oos])
    oos_dates = list(panel.dates[i_oos:])
    # OOS panel includes 30 warm-up days strictly before OOS window so rolling windows (20d) are non-NaN on day 1 of OOS!
    # Warm-up prefix is excluded from reported OOS metrics via `oos_eval_start_idx=oos_warmup`.
    oos_slice_start = max(0, i_oos - 30)
    oos_warmup = i_oos - oos_slice_start
    oos_panel = panel.slice_by_indices(oos_slice_start, n_t)
    bt_cfg = BacktestConfig(top_k_long_only=20, neutralize_industry_and_cap=True)
    cached_crowded_bts = precompute_crowded_pool(is_panel, bt_cfg)
    pool_is_rets = {pf.factor_id: bt.ls_daily_returns for pf, bt in cached_crowded_bts}

    hard_oos_tasks = build_hard_agent_suite(panel, dates_pool=oos_dates, n_implicit_rec=6, n_adversarial=6, n_multihop=6, seed=202612)
    crowd_oos_tasks = build_crowded_pool_factor_suite(n_tasks=10)
    val_hard_specs = build_hard_agent_suite(panel, dates_pool=val_dates, n_implicit_rec=2, n_adversarial=2, n_multihop=2, seed=202606) + build_crowded_pool_factor_suite(n_tasks=3)

    table1_rows: List[Dict[str, Any]] = []
    table2_rows: List[Dict[str, Any]] = []
    if args.resume and report_path.exists():
        prev = json.loads(report_path.read_text(encoding="utf-8"))
        table1_rows = list(prev.get("table1_hard_agent_oos18") or prev.get("table1_hard_agent_oos24") or [])
        table2_rows = list(prev.get("table2_crowded_pool_oos10") or prev.get("table2_crowded_pool_oos12") or [])
        print(
            f"[RESUME] Loaded existing Table1={[r['method'] for r in table1_rows]} Table2={[r['method'] for r in table2_rows]}",
            flush=True,
        )

    done_t1 = {r["method"] for r in table1_rows}
    done_t2 = {r["method"] for r in table2_rows}

    def _save_partial(rsi_info: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "split": {
                "is": [str(is_panel.dates[0]), str(is_panel.dates[-1]), is_panel.n_days],
                "val": [str(val_dates[0]), str(val_dates[-1]), len(val_dates)],
                "oos": [str(oos_dates[0]), str(oos_dates[-1]), len(oos_dates)],
            },
            "table1_hard_agent_oos18": table1_rows,
            "table2_crowded_pool_oos10": table2_rows,
            "rsi_evolution": rsi_info or {},
        }
        report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # =========================================================================
    # PHASE 1: Evaluate External Published Baselines on Base Qwen3.5-4B
    # =========================================================================
    need_phase1 = any(
        m not in done_t1 for m in ("Direct-RAG (Single-Turn)", "ReAct (ICLR'23)", "Reflexion (NeurIPS'23)")
    ) or any(
        m not in done_t2
        for m in ("ReAct (ICLR'23)", "Reflexion (NeurIPS'23)", "AlphaAgent-Style (KDD'25)", "RD-Agent(Q)-Style (arXiv'25)")
    )
    if need_phase1:
        print("=== PHASE 1: EXTERNAL PUBLISHED BASELINES ON BASE QWEN3.5-4B ===", flush=True)
        base_pol = LocalQwenPolicy(args.model_path, trainable=False, max_new_tokens=args.max_new_tokens)

        # 1a. Direct-RAG (Table 1)
        p3_subset = [hard_oos_tasks[0], hard_oos_tasks[1], hard_oos_tasks[6], hard_oos_tasks[7], hard_oos_tasks[12], hard_oos_tasks[13]]
        if "Direct-RAG (Single-Turn)" not in done_t1:
            t0 = time.perf_counter()
            dr_audits = [evaluate_hard_agent_episode(run_direct_rag_episode(panel, base_pol, s), s, panel) for s in hard_oos_tasks]
            dr_p3 = _compute_pass_hat_k(lambda s, _p=base_pol: run_direct_rag_episode(panel, _p, s, temperature=0.65), p3_subset, panel, k=3)
            r_dr = _aggregate_hard_agent("Direct-RAG (Single-Turn)", dr_audits, time.perf_counter() - t0, pass_hat_3_pct=dr_p3)
            table1_rows.append(r_dr)
            print(f"[TABLE1-HARD] {json.dumps(r_dr, ensure_ascii=False)}", flush=True)
            _save_partial()

        # 1b. ReAct (Yao et al., ICLR 2023) (Table 1 & Table 2)
        if "ReAct (ICLR'23)" not in done_t1:
            t0 = time.perf_counter()
            ra_audits = [
                evaluate_hard_agent_episode(
                    run_react_episode(panel, base_pol, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_turns=4 if s.get("bucket") == "multihop_compare" else 3),
                    s,
                    panel,
                )
                for s in hard_oos_tasks
            ]
            ra_p3 = _compute_pass_hat_k(
                lambda s, _p=base_pol: run_react_episode(panel, _p, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_turns=4 if s.get("bucket") == "multihop_compare" else 3, temperature=0.65),
                p3_subset,
                panel,
                k=3,
            )
            r_ra1 = _aggregate_hard_agent("ReAct (ICLR'23)", ra_audits, time.perf_counter() - t0, pass_hat_3_pct=ra_p3)
            table1_rows.append(r_ra1)
            print(f"[TABLE1-HARD] {json.dumps(r_ra1, ensure_ascii=False)}", flush=True)

        if "ReAct (ICLR'23)" not in done_t2:
            t0 = time.perf_counter()
            ra_f = [
                evaluate_crowded_factor_episode_oos(
                    run_react_episode(is_panel, base_pol, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_turns=4),
                    is_panel=is_panel,
                    oos_panel=oos_panel,
                    bt_cfg=bt_cfg,
                    pool_is_returns=pool_is_rets,
                    oos_eval_start_idx=oos_warmup,
                )
                for s in crowd_oos_tasks
            ]
            r_ra2 = _aggregate_crowded_factors("ReAct (ICLR'23)", ra_f, time.perf_counter() - t0)
            table2_rows.append(r_ra2)
            print(f"[TABLE2-CROWD] {json.dumps(r_ra2, ensure_ascii=False)}", flush=True)
            _save_partial()

        # 1c. Reflexion (Shinn et al., NeurIPS 2023) (Table 1 & Table 2)
        if "Reflexion (NeurIPS'23)" not in done_t1:
            t0 = time.perf_counter()
            rx_audits = [
                evaluate_hard_agent_episode(
                    run_reflexion_episode(panel, base_pol, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_turns=4 if s.get("bucket") == "multihop_compare" else 3),
                    s,
                    panel,
                )
                for s in hard_oos_tasks
            ]
            rx_p3 = _compute_pass_hat_k(
                lambda s, _p=base_pol: run_reflexion_episode(panel, _p, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_turns=4 if s.get("bucket") == "multihop_compare" else 3, temperature=0.65),
                p3_subset,
                panel,
                k=3,
            )
            r_rx1 = _aggregate_hard_agent("Reflexion (NeurIPS'23)", rx_audits, time.perf_counter() - t0, pass_hat_3_pct=rx_p3)
            table1_rows.append(r_rx1)
            print(f"[TABLE1-HARD] {json.dumps(r_rx1, ensure_ascii=False)}", flush=True)

        if "Reflexion (NeurIPS'23)" not in done_t2:
            t0 = time.perf_counter()
            rx_f = [
                evaluate_crowded_factor_episode_oos(
                    run_reflexion_episode(is_panel, base_pol, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_turns=4),
                    is_panel=is_panel,
                    oos_panel=oos_panel,
                    bt_cfg=bt_cfg,
                    pool_is_returns=pool_is_rets,
                    oos_eval_start_idx=oos_warmup,
                )
                for s in crowd_oos_tasks
            ]
            r_rx2 = _aggregate_crowded_factors("Reflexion (NeurIPS'23)", rx_f, time.perf_counter() - t0)
            table2_rows.append(r_rx2)
            print(f"[TABLE2-CROWD] {json.dumps(r_rx2, ensure_ascii=False)}", flush=True)
            _save_partial()

        # 1d. AlphaAgent-Style (Tang et al., KDD 2025) (Table 2)
        if "AlphaAgent-Style (KDD'25)" not in done_t2:
            t0 = time.perf_counter()
            aa_f = [
                evaluate_crowded_factor_episode_oos(
                    run_alphaagent_factor_episode(is_panel, base_pol, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_rounds=3),
                    is_panel=is_panel,
                    oos_panel=oos_panel,
                    bt_cfg=bt_cfg,
                    pool_is_returns=pool_is_rets,
                    oos_eval_start_idx=oos_warmup,
                )
                for s in crowd_oos_tasks
            ]
            r_aa2 = _aggregate_crowded_factors("AlphaAgent-Style (KDD'25)", aa_f, time.perf_counter() - t0)
            table2_rows.append(r_aa2)
            print(f"[TABLE2-CROWD] {json.dumps(r_aa2, ensure_ascii=False)}", flush=True)
            _save_partial()

        # 1e. RD-Agent(Q)-Style (Microsoft Research, arXiv 2025) (Table 2)
        if "RD-Agent(Q)-Style (arXiv'25)" not in done_t2:
            t0 = time.perf_counter()
            rd_f = [
                evaluate_crowded_factor_episode_oos(
                    run_rdagent_factor_episode(is_panel, base_pol, s, cached_bts=cached_crowded_bts, bt_cfg=bt_cfg, max_rounds=3),
                    is_panel=is_panel,
                    oos_panel=oos_panel,
                    bt_cfg=bt_cfg,
                    pool_is_returns=pool_is_rets,
                    oos_eval_start_idx=oos_warmup,
                )
                for s in crowd_oos_tasks
            ]
            r_rd2 = _aggregate_crowded_factors("RD-Agent(Q)-Style (arXiv'25)", rd_f, time.perf_counter() - t0)
            table2_rows.append(r_rd2)
            print(f"[TABLE2-CROWD] {json.dumps(r_rd2, ensure_ascii=False)}", flush=True)
            _save_partial()

        del base_pol
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: Hard-Curriculum Stage-2 Action-Only SFT -> Multi-Round RSI GRPO
    # =========================================================================
    print("=== PHASE 2: HARD-CURRICULUM SFT + 2-ROUND MULTI-ROUND RSI (RSIPO+RRSI+MemRSI) ===", flush=True)
    skills = SkillMemory()
    hard_sft_examples = synthesize_hard_is_sft_examples(is_panel, skills, cached_crowded_bts, bt_cfg, seed=314)
    print(f"[HARD-SFT] Synthesized {len(hard_sft_examples)} verified hard IS episodes.", flush=True)

    pol = LocalQwenPolicy(
        args.model_path,
        adapter_path=args.sft_init_dir if Path(args.sft_init_dir).exists() else None,
        trainable=True,
        lora_r=16,
        lora_alpha=32,
        max_new_tokens=args.max_new_tokens,
    )
    hard_sft_dir = out_root / "hard_sft_lora"
    sft_stats = run_sft_training(pol, hard_sft_examples, epochs=2, lr=1.0e-4, grad_accum=4, out_dir=hard_sft_dir)
    print(f"[HARD-SFT DONE] {json.dumps(sft_stats)}", flush=True)

    # Evaluate AlphaForge-HardSFT only if not already recorded in --resume report.
    if "AlphaForge-SFT + SkillHarness" not in done_t1 or "AlphaForge-SFT + SkillHarness" not in done_t2:
        t1_sft, t2_sft = _run_alphaforge_eval(
            pol,
            panel,
            is_panel,
            oos_panel,
            skills,
            hard_oos_tasks,
            crowd_oos_tasks,
            cached_crowded_bts,
            bt_cfg,
            pool_is_rets,
            "AlphaForge-SFT + SkillHarness",
            oos_eval_start_idx=oos_warmup,
        )
        if "AlphaForge-SFT + SkillHarness" not in done_t1:
            table1_rows.append(t1_sft)
        if "AlphaForge-SFT + SkillHarness" not in done_t2:
            table2_rows.append(t2_sft)
        _save_partial({"hard_sft_stats": sft_stats})
    else:
        print("[RESUME] Skipping AlphaForge-SFT + SkillHarness eval (already saved in report).", flush=True)

    # Multi-Round RSI (Round 1 -> Round 2) with strict held-out Val factor panel (warm-up excluded!)
    rsi_dir = out_root / "rsi_grpo_lora"
    rsi_info = run_multi_round_rsi_grpo(
        pol,
        panel,
        is_panel,
        skills,
        list(cached_crowded_bts),
        val_hard_specs,
        bt_cfg,
        val_panel=val_panel,
        val_warmup=val_warmup,
        rsi_rounds=args.rsi_rounds,
        updates_per_round=args.updates_per_round,
        out_dir=rsi_dir,
    )
    rsi_info["hard_sft_stats"] = sft_stats
    skills.save(out_root / "skill_memory_rsi.json", out_root / "playbook_skills_rsi.md")

    # Final OOS evaluation of AlphaForge-RSI-GRPO
    t1_rsi, t2_rsi = _run_alphaforge_eval(
        pol,
        panel,
        is_panel,
        oos_panel,
        skills,
        hard_oos_tasks,
        crowd_oos_tasks,
        cached_crowded_bts,
        bt_cfg,
        pool_is_rets,
        "AlphaForge-RSI-GRPO (Ours)",
        oos_eval_start_idx=oos_warmup,
    )
    table1_rows.append(t1_rsi)
    table2_rows.append(t2_rsi)
    _save_partial(rsi_info)
    print(f"HARD_BENCHMARK_COMPLETE: {report_path}", flush=True)


if __name__ == "__main__":
    main()
