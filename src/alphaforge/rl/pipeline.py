"""End-to-end 3B Agentic RL post-training pipeline (SFT -> Multi-Turn GRPO -> Skill H-Step -> OOS Benchmark)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    SkillMemory,
    render_grounded_pitch,
)
from alphaforge.rl.local_policy import LocalQwenPolicy, check_logprob_alignment
from alphaforge.rl.rewards import evaluate_task_reward
from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    backtest_expression,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
)
from alphaforge.sandbox.recommender import UserPreference
from alphaforge.sandbox.scorer import default_starter_pool

# Curated verified factor ideas for SFT cold-start synthesis (strictly evaluated on IS split only).
SFT_CANDIDATE_FACTORS: List[Tuple[str, str, str, str]] = [
    ("smooth_rev8", "reversal", "rank(-decay_linear(returns, 8))", "8日线性衰减平滑反转，压低单日换手"),
    ("low_vol20_rev", "volatility", "rank(-ts_std(returns, 20)) * rank(-decay_linear(returns, 10))", "低波叠加10日平滑反转"),
    ("pv_corr15", "price_volume", "rank(-ts_corr(close, volume, 15))", "15日量价负相关背离"),
    ("ind_ep_lowvol", "value", "0.6 * group_rank(1.0 / clip(pe_ttm, 3.0, 200.0)) + 0.4 * rank(-ts_std(returns, 20))", "行业内盈利收益率叠加低波动"),
    ("turn_cool20", "liquidity", "rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))", "换手率相对20日均值降温"),
    ("bp_div_combo", "value", "0.5 * group_rank(1.0 / clip(pb, 0.3, 50.0)) + 0.5 * group_rank(dv_ttm)", "行业内低PB与高股息共振"),
    ("vwap_close_gap", "price_volume", "rank(-ts_mean((close - vwap) / (vwap + 0.0001), 10))", "10日收盘偏离VWAP均值回归"),
    ("amihud_illiq", "liquidity", "rank(-ts_mean(abs(returns) / (amount + 1.0), 20))", "20日非流动性平滑防御"),
    ("high_low_squeeze", "volatility", "rank(-ts_mean((high - low) / (close + 0.0001), 15))", "15日振幅收敛低波"),
    ("ind_rev10_pv", "reversal", "0.5 * group_neutralize(-ts_delta(close, 10) / (delay(close, 10) + 0.0001)) + 0.5 * rank(-ts_corr(close, volume, 12))", "行业中性10日反转叠加量价背离"),
]

STYLES = ["balanced", "defensive_value", "short_reversal", "low_vol", "momentum"]
STYLE_CN = {
    "balanced": "均衡配置",
    "defensive_value": "稳健低波高股息",
    "short_reversal": "短线反转低吸",
    "low_vol": "低波动防守",
    "momentum": "量价趋势动量",
}


def build_task_suite(
    panel: MarketPanel,
    *,
    dates_pool: Sequence[str],
    n_ask: int,
    n_rec: int,
    n_forge: int,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build deterministic multi-task prompts spanning stock scoring, active recommendation, and factor forging."""
    rng = random.Random(seed)
    tasks: List[Dict[str, Any]] = []
    valid_dates = list(dates_pool)
    if not valid_dates:
        raise ValueError("Empty dates_pool for task suite.")

    # Pick diverse symbols including regular liquid stocks & any ST stocks for risk-flag coverage.
    st_syms = [str(panel.symbols[i]) for i in range(panel.n_stocks) if bool(panel.is_st[i])]
    reg_syms = [str(panel.symbols[i]) for i in range(panel.n_stocks) if not bool(panel.is_st[i])]

    for i in range(n_ask):
        d = valid_dates[i % len(valid_dates)]
        if st_syms and i % 8 == 0:
            sym = st_syms[i % len(st_syms)]
        else:
            sym = rng.choice(reg_syms)
        idx = panel.symbol_index(sym)
        nm = str(panel.names[idx])
        query = (
            f"截至 {d}，请调用工具评估 {nm}（{sym}）的当前量化打分（0-100分），"
            "给出核心加分与扣分因子及风险提示。"
        )
        tasks.append({"task_id": f"ask_{i:03d}", "task_type": "ask_stock", "symbol": sym, "as_of_date": d, "query": query})

    for i in range(n_rec):
        d = valid_dates[(i * 2) % len(valid_dates)]
        style = STYLES[i % len(STYLES)]
        top_k = 3 if i % 2 == 0 else 5
        use_cgir = (i % 3 == 0) and len(reg_syms) > 0
        if use_cgir:
            anchor = rng.choice(reg_syms)
            a_nm = str(panel.names[panel.symbol_index(anchor)])
            imp_dim = ["volatility", "value", "liquidity"][i % 3]
            query = (
                f"截至 {d}，我刚查了 {a_nm}（{anchor}），想保留它其他维度风格但定向增强 {imp_dim} 短板，"
                f"请按「{STYLE_CN[style]}」（style={style}）调用 recommend_stocks（设置 anchor_symbol={anchor}, improve_dim={imp_dim}）"
                f"做 CGIR 互补推荐 {top_k} 只 A 股，并引用证据 ID 输出推荐话术与风险提示。"
            )
            tasks.append(
                {
                    "task_id": f"rec_{i:03d}",
                    "task_type": "recommend_stocks",
                    "style": style,
                    "top_k": top_k,
                    "anchor_symbol": anchor,
                    "improve_dim": imp_dim,
                    "as_of_date": d,
                    "query": query,
                }
            )
        else:
            query = (
                f"截至 {d}，请按「{STYLE_CN[style]}」（style={style}）风格，调用 recommend_stocks 从全市场主动推荐 {top_k} 只低相关 A 股，"
                "并引用证据 ID 输出包含真实分数、行业分散度与风险提示的推荐话术。"
            )
            tasks.append(
                {
                    "task_id": f"rec_{i:03d}",
                    "task_type": "recommend_stocks",
                    "style": style,
                    "top_k": top_k,
                    "as_of_date": d,
                    "query": query,
                }
            )

    forge_themes = [
        ("volatility", "低波动防御与平滑反转结合"),
        ("value", "行业内估值性价比(pe_ttm/pb/dv_ttm)与量价共振"),
        ("price_volume", "量价背离或收盘相对VWAP偏离均值回归"),
        ("liquidity", "换手率降温或非流动性平滑因子"),
        ("reversal", "低换手平滑多日反转（用 decay_linear 控换手）"),
    ]
    for i in range(n_forge):
        cat, theme = forge_themes[i % len(forge_themes)]
        query = (
            f"请围绕「{theme}」（category={cat}）先查看当前因子池，再构造一个无前视偏差的 A 股 DSL 因子进行回测；"
            "如果撞到相关性墙(correlation_repair)请调用 residual_repair 修复，若达标(qualified)请 commit_factor 入池并汇报关键指标。"
        )
        tasks.append({"task_id": f"forge_{i:03d}", "task_type": "forge_factor", "category": cat, "query": query})

    rng.shuffle(tasks)
    return tasks


def _precompute_starter_backtests(
    panel: MarketPanel,
    bt_cfg: BacktestConfig,
    n_seed: int = 2,
) -> List[Tuple[Any, Any]]:
    """Precompute starter pool backtests once per panel split to avoid repeating identical work per episode."""
    return [(pf, backtest_expression(pf.expression, panel, config=bt_cfg)) for pf in default_starter_pool()[:n_seed]]


def _make_seeded_store(cached_bts: Sequence[Tuple[Any, Any]]) -> AlphaStore:
    store = AlphaStore(":memory:", corr_limit=0.70, min_abs_icir=0.8, max_turnover=0.85)
    for pf, bt0 in cached_bts:
        store.record_factor(bt0, name=pf.name, category=pf.category, auto_admit_if_qualified=True)
    return store


def synthesize_verified_sft_examples(
    is_panel: MarketPanel,
    skill_memory: SkillMemory,
    *,
    n_ask: int = 80,
    n_rec: int = 60,
    n_forge: int = 40,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Generate verified multi-turn SFT demonstrations using deterministic sandbox execution (zero hallucination)."""
    is_dates = list(is_panel.dates[60:])
    tasks = build_task_suite(is_panel, dates_pool=is_dates, n_ask=n_ask, n_rec=n_rec, n_forge=n_forge, seed=seed)
    bt_cfg = BacktestConfig(top_k_long_only=20, neutralize_industry_and_cap=True)
    examples: List[Dict[str, Any]] = []

    # Precompute 2 baseline starter factors ONCE on IS split.
    cached_bts = _precompute_starter_backtests(is_panel, bt_cfg, n_seed=2)

    for t_i, spec in enumerate(tasks):
        ttype = spec["task_type"]
        store = _make_seeded_store(cached_bts)

        agent = AlphaForgeAgent(
            is_panel,
            store=store,
            skill_memory=skill_memory,
            backtest_config=bt_cfg,
            max_turns=4,
            default_as_of_date=spec.get("as_of_date"),
        )
        sys_prompt, _ = agent.build_system_prompt(spec["query"], task_type=ttype, use_skills=True)
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"[Turn 1/4 | Remaining tool calls: 3]\n{spec['query']}"},
        ]
        turns_pairs: List[Tuple[List[Dict[str, str]], str]] = []
        artifacts: Dict[str, Any] = {}

        if ttype == "ask_stock":
            a1 = json.dumps(
                {"action": "tool", "tool": "score_stock", "args": {"symbol": spec["symbol"], "as_of_date": spec["as_of_date"]}},
                ensure_ascii=False,
            )
            turns_pairs.append((list(msgs), a1))
            msgs.append({"role": "assistant", "content": a1})
            res = agent.execute_tool("score_stock", {"symbol": spec["symbol"], "as_of_date": spec["as_of_date"]}, artifacts)
            if not res.get("ok"):
                continue
            obs = f"[Turn 2/4 | Remaining tool calls: 2] Tool result:\n{json.dumps(res, ensure_ascii=False)}"
            msgs.append({"role": "user", "content": obs})
            card = res["result"]
            pos_str = "、".join(f"{x['name']}({x['signed_points']:+.1f}分)" for x in card["top_positive"]) or "暂无显著正贡献因子"
            neg_str = "、".join(f"{x['name']}({x['signed_points']:+.1f}分)" for x in card["top_negative"]) or "暂无显著负贡献因子"
            risk_str = f"高危风控提示：{', '.join(card['risk_flags'])}，请保持谨慎观望。" if card["risk_flags"] else "交易状态正常（无 ST/停牌/涨跌停封板异常）。"
            ans_text = (
                f"【个股量化打分｜{card['as_of_date']}】{{{{E1}}}}。\n"
                f"• 正向加分因子：{pos_str}\n"
                f"• 负向拖累因子：{neg_str}\n"
                f"• 风控核查：{risk_str} 以上基于历史正交因子截面统计，仅供参考，不构成投资建议。"
            )
            a2 = json.dumps({"action": "final", "answer": ans_text, "evidence_ids": ["E1"]}, ensure_ascii=False)
            turns_pairs.append((list(msgs), a2))

        elif ttype == "recommend_stocks":
            rec_args: Dict[str, Any] = {
                "style": spec["style"],
                "top_k": spec["top_k"],
                "as_of_date": spec["as_of_date"],
            }
            if spec.get("anchor_symbol"):
                rec_args["anchor_symbol"] = spec["anchor_symbol"]
            if spec.get("improve_dim"):
                rec_args["improve_dim"] = spec["improve_dim"]
            a1 = json.dumps({"action": "tool", "tool": "recommend_stocks", "args": rec_args}, ensure_ascii=False)
            turns_pairs.append((list(msgs), a1))
            msgs.append({"role": "assistant", "content": a1})
            res = agent.execute_tool("recommend_stocks", rec_args, artifacts)
            if not res.get("ok") or not res["result"].get("recommendations"):
                continue
            obs = f"[Turn 2/4 | Remaining tool calls: 2] Tool result:\n{json.dumps(res, ensure_ascii=False)}"
            msgs.append({"role": "user", "content": obs})
            ev_list = res["result"].get("evidence") or []
            eids = [str(e["eid"]) for e in ev_list]
            if eids:
                body_lines = [f"{{{{{eid}}}}}" for eid in eids]
                pitch_tpl = (
                    f"【AlphaForge 主动荐股话术｜{spec['as_of_date']}】\n"
                    + "\n".join(body_lines)
                    + "\n风险提示：以上评分与排序均来自历史量价/估值正交因子截面计算与 T+1 实盘约束筛查，仅供量化研究与复盘参考，不构成投资建议。"
                )
            else:
                pitch_tpl = render_grounded_pitch(res["result"])
            a2 = json.dumps({"action": "final", "answer": pitch_tpl, "evidence_ids": eids}, ensure_ascii=False)
            turns_pairs.append((list(msgs), a2))

        else:
            # Multi-turn forge_factor: inspect_pool -> backtest_dsl -> optional commit_factor / repair -> final
            a1 = json.dumps({"action": "tool", "tool": "inspect_pool", "args": {}}, ensure_ascii=False)
            turns_pairs.append((list(msgs), a1))
            msgs.append({"role": "assistant", "content": a1})
            r1 = agent.execute_tool("inspect_pool", {}, artifacts)
            msgs.append({"role": "user", "content": f"[Turn 2/4 | Remaining tool calls: 2] Tool result:\n{json.dumps(r1, ensure_ascii=False)}"})

            f_name, f_cat, f_expr, f_hyp = SFT_CANDIDATE_FACTORS[t_i % len(SFT_CANDIDATE_FACTORS)]
            a2 = json.dumps(
                {
                    "action": "tool",
                    "tool": "backtest_dsl",
                    "args": {"expression": f_expr, "name": f_name, "category": f_cat, "hypothesis": f_hyp},
                },
                ensure_ascii=False,
            )
            turns_pairs.append((list(msgs), a2))
            msgs.append({"role": "assistant", "content": a2})
            r2 = agent.execute_tool(
                "backtest_dsl",
                {"expression": f_expr, "name": f_name, "category": f_cat, "hypothesis": f_hyp},
                artifacts,
            )
            if not r2.get("ok"):
                continue
            bt_info = r2["result"]
            diag = bt_info["diagnosis"]
            msgs.append({"role": "user", "content": f"[Turn 3/4 | Remaining tool calls: 1] Tool result:\n{json.dumps(r2, ensure_ascii=False)}"})

            if diag["stage"] == "qualified":
                a3 = json.dumps({"action": "tool", "tool": "commit_factor", "args": {"factor_id": bt_info["factor_id"]}}, ensure_ascii=False)
                turns_pairs.append((list(msgs), a3))
                msgs.append({"role": "assistant", "content": a3})
                r3 = agent.execute_tool("commit_factor", {"factor_id": bt_info["factor_id"]}, artifacts)
                msgs.append({"role": "user", "content": f"[Turn 4/4 | FINAL_TURN_REQUIRED] Summarize strictly using this observation as action='final':\n{json.dumps(r3, ensure_ascii=False)}"})
                m = bt_info["metrics"]
                ans_text = (
                    f"已完成因子 `{f_name}`（`{f_expr}`）的防前视回测并成功入库（{bt_info['factor_id']}）："
                    f"RankIC={m['rank_ic']:.4f}，ICIR={m['icir']:.2f}，多空夏普={m['ls_sharpe']:.2f}，"
                    f"日均换手={m['turnover']:.3f}，最大相关性={diag['max_corr']:.3f}（未撞 0.70 相关性墙）。"
                )
                turns_pairs.append((list(msgs), json.dumps({"action": "final", "answer": ans_text}, ensure_ascii=False)))
            elif diag["stage"] == "correlation_repair" and diag.get("conflict_peer_id"):
                a3 = json.dumps(
                    {
                        "action": "tool",
                        "tool": "residual_repair",
                        "args": {"candidate_expr": f_expr, "peer_id": diag["conflict_peer_id"], "name": f"{f_name}_rep", "category": f_cat},
                    },
                    ensure_ascii=False,
                )
                turns_pairs.append((list(msgs), a3))
                msgs.append({"role": "assistant", "content": a3})
                r3 = agent.execute_tool(
                    "residual_repair",
                    {"candidate_expr": f_expr, "peer_id": diag["conflict_peer_id"], "name": f"{f_name}_rep", "category": f_cat},
                    artifacts,
                )
                msgs.append({"role": "user", "content": f"[Turn 4/4 | FINAL_TURN_REQUIRED] Summarize strictly using this observation as action='final':\n{json.dumps(r3, ensure_ascii=False)}"})
                m = bt_info["metrics"]
                best = (r3.get("result") or {}).get("best") or {}
                ans_text = (
                    f"因子 `{f_name}` 原始 ICIR={m['icir']:.2f}，但撞相关性墙（max_corr={diag['max_corr']:.3f}）；"
                    f"已调用秩空间残差 w-sweep 修复（最优 w={best.get('w')}，修复后 max_corr={best.get('max_corr_to_pool')}，ICIR={best.get('icir')}）。"
                )
                turns_pairs.append((list(msgs), json.dumps({"action": "final", "answer": ans_text}, ensure_ascii=False)))
            else:
                m = bt_info["metrics"]
                ans_text = (
                    f"因子 `{f_name}` 回测诊断为 {diag['stage']}（RankIC={m['rank_ic']:.4f}，ICIR={m['icir']:.2f}，"
                    f"日换手={m['turnover']:.3f}，max_corr={diag['max_corr']:.3f}），未达直接入池门槛，建议按诊断反馈继续优化。"
                )
                turns_pairs.append((list(msgs), json.dumps({"action": "final", "answer": ans_text}, ensure_ascii=False)))

        examples.append({"task_id": spec["task_id"], "task_type": ttype, "turns": turns_pairs})

    return examples


def run_sft_training(
    policy: LocalQwenPolicy,
    examples: Sequence[Dict[str, Any]],
    *,
    epochs: int = 2,
    lr: float = 1.5e-4,
    grad_accum: int = 4,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run Action-Only Observation-Masked LoRA SFT on single GPU."""
    policy.enable_gradient_checkpointing()
    trainable_params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    flat_steps: List[Tuple[List[int], List[int]]] = []
    eos_id = policy.tokenizer.eos_token_id
    for ex in examples:
        for msgs, action_text in ex["turns"]:
            p_ids = policy.build_prompt_ids(msgs)
            a_ids = policy.tokenizer.encode(action_text, add_special_tokens=False)
            if eos_id is not None:
                a_ids = list(a_ids) + [int(eos_id)]
            if a_ids:
                flat_steps.append((p_ids, a_ids))

    rng = random.Random(42)
    policy.model.train()
    losses: List[float] = []
    t0 = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    step_count = 0

    for ep in range(epochs):
        rng.shuffle(flat_steps)
        for idx, (p_ids, a_ids) in enumerate(flat_steps, start=1):
            loss = policy.sft_step_loss(p_ids, a_ids) / float(grad_accum)
            loss.backward()
            losses.append(float(loss.detach()) * float(grad_accum))
            if idx % grad_accum == 0 or idx == len(flat_steps):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_count += 1
            if idx % 40 == 0 or idx == len(flat_steps):
                print(
                    f"[SFT] ep={ep + 1}/{epochs} turn={idx}/{len(flat_steps)} "
                    f"loss={float(np.mean(losses[-40:])):.4f} elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    policy.model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_adapter(str(out_dir))
    peak_gb = torch.cuda.max_memory_allocated(policy.device) / (1024**3) if torch.cuda.is_available() else 0.0
    return {
        "n_examples": len(examples),
        "n_action_turns": len(flat_steps),
        "optimizer_steps": step_count,
        "final_loss": round(float(np.mean(losses[-32:])), 4) if losses else 0.0,
        "peak_allocated_gb": round(peak_gb, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def run_grpo_training(
    policy: LocalQwenPolicy,
    is_panel: MarketPanel,
    skill_memory: SkillMemory,
    tasks: Sequence[Dict[str, Any]],
    *,
    group_size: int = 4,
    lr: float = 2.0e-5,
    kl_beta: float = 0.002,
    clip_lo: float = 0.80,
    clip_hi: float = 1.28,
    max_updates: int = 24,
    rollout_temperature: float = 0.75,
    out_dir: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Multi-turn online interleaved GRPO with Dynamic Sampling, Clip-Higher, sqrt(L) norm, and disable_adapter() ref."""
    policy.enable_gradient_checkpointing()
    trainable_params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.0)
    bt_cfg = BacktestConfig(top_k_long_only=20, neutralize_industry_and_cap=True)
    cached_bts = _precompute_starter_backtests(is_panel, bt_cfg, n_seed=2)

    t0 = time.perf_counter()
    updates_done = 0
    total_groups = 0
    zero_var_skipped = 0
    logs: List[Dict[str, Any]] = []
    discovered_good_factors: List[Dict[str, Any]] = []

    for task_spec in tasks:
        if updates_done >= max_updates:
            break
        total_groups += 1
        group_eps: List[Tuple[Any, float]] = []

        # 1. Online multi-turn rollouts against the real A-share sandbox.
        for _g in range(group_size):
            ep_store = _make_seeded_store(cached_bts)
            agent = AlphaForgeAgent(
                is_panel,
                store=ep_store,
                skill_memory=skill_memory,
                backtest_config=bt_cfg,
                max_turns=4 if task_spec["task_type"] == "forge_factor" else 3,
                default_as_of_date=task_spec.get("as_of_date"),
            )
            ep = agent.run_episode(
                task_spec["query"],
                policy,
                task_type=task_spec["task_type"],
                use_skills=True,
                temperature=rollout_temperature,
                record_trace=False,
            )
            rb = evaluate_task_reward(ep, task_spec)
            group_eps.append((ep, rb.total))
            if task_spec["task_type"] == "forge_factor":
                for bt in ep.artifacts.get("backtests") or []:
                    if bt["diagnosis"]["stage"] == "qualified":
                        discovered_good_factors.append(bt)

        rewards = np.asarray([r for _, r in group_eps], dtype=np.float64)
        std_r = float(np.std(rewards))
        # Dynamic Sampling: skip zero-variance groups!
        if std_r < 1e-4:
            zero_var_skipped += 1
            continue

        mean_r = float(np.mean(rewards))
        advs = [(float(r) - mean_r) / (std_r + 1e-6) for _, r in group_eps]

        # Stage valid action steps & verify pre-update alignment.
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

        align = check_logprob_alignment(policy, all_steps, clip_lo=clip_lo, clip_hi=clip_hi)

        # 2. Policy gradient update (Clip-Higher + sqrt(L) normalization + disable_adapter() ref KL).
        policy.model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_val = 0.0
        kl_sum = 0.0
        tok_count = 0

        for st, adv, n_toks in staged:
            p_ids = st["prompt_ids"]
            a_ids = st["action_ids"]
            old_lp = torch.tensor(st["behavior_logps"], dtype=torch.float32, device=policy.device)
            cur_lp = policy.action_logps(p_ids, a_ids, use_reference=False)
            ref_lp = policy.action_logps(p_ids, a_ids, use_reference=True)

            ratio = (cur_lp - old_lp).exp()
            surr1 = ratio * adv
            surr2 = ratio.clamp(clip_lo, clip_hi) * adv
            surrogate = torch.minimum(surr1, surr2)

            log_r = ref_lp - cur_lp
            kl = (log_r.exp() - log_r - 1.0).clamp(-10.0, 10.0)
            # Explicit sqrt(L) length normalization to avoid penalizing thorough multi-turn tool use.
            denom = math.sqrt(float(n_toks)) * float(group_size)
            step_loss = (-surrogate + kl_beta * kl).sum() / denom
            if torch.isfinite(step_loss):
                step_loss.backward()
                loss_val += float(step_loss.detach())
                kl_sum += float(kl.detach().sum())
                tok_count += len(a_ids)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        policy.model.eval()
        updates_done += 1

        row_log = {
            "step": updates_done,
            "task_type": task_spec["task_type"],
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "loss": round(loss_val, 4),
            "mean_kl": round(kl_sum / max(tok_count, 1), 5),
            "grad_norm": round(grad_norm, 4),
            "init_clip_frac": round(align["initial_clip_fraction"], 4),
        }
        logs.append(row_log)
        print(f"[GRPO] step={updates_done}/{max_updates} {json.dumps(row_log)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    policy.save_adapter(str(out_dir))
    peak_gb = torch.cuda.max_memory_allocated(policy.device) / (1024**3) if torch.cuda.is_available() else 0.0
    summary = {
        "total_groups_sampled": total_groups,
        "updates_done": updates_done,
        "zero_var_skipped": zero_var_skipped,
        "effective_group_rate": round(updates_done / max(total_groups, 1), 4),
        "mean_reward_first5": round(float(np.mean([x["mean_reward"] for x in logs[:5]])), 4) if logs else 0.0,
        "mean_reward_last5": round(float(np.mean([x["mean_reward"] for x in logs[-5:]])), 4) if logs else 0.0,
        "peak_allocated_gb": round(peak_gb, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "logs": logs,
    }
    return summary, discovered_good_factors


def evaluate_policy_on_suite(
    policy: LocalQwenPolicy,
    panel: MarketPanel,
    skill_memory: SkillMemory,
    tasks: Sequence[Dict[str, Any]],
    *,
    use_skills: bool = True,
    label: str = "model",
    cached_bts: Optional[Sequence[Tuple[Any, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministic greedy evaluation (temperature=0) across ask_stock, recommend_stocks, and forge_factor."""
    bt_cfg = BacktestConfig(top_k_long_only=20, neutralize_industry_and_cap=True)
    seed_bts = list(cached_bts) if cached_bts is not None else _precompute_starter_backtests(panel, bt_cfg, n_seed=2)
    rewards_all: List[float] = []
    by_task: Dict[str, List[float]] = {"ask_stock": [], "recommend_stocks": [], "forge_factor": []}
    format_ok = 0
    tool_used = 0
    red_line_hits = 0
    grounding_scores: List[float] = []
    qualified_factors: List[Dict[str, Any]] = []
    sample_outputs: List[Dict[str, Any]] = []

    t_eval0 = time.perf_counter()
    for i, spec in enumerate(tasks):
        store = _make_seeded_store(seed_bts)
        agent = AlphaForgeAgent(
            panel,
            store=store,
            skill_memory=skill_memory,
            backtest_config=bt_cfg,
            max_turns=4 if spec["task_type"] == "forge_factor" else 3,
            default_as_of_date=spec.get("as_of_date"),
        )
        ep = agent.run_episode(
            spec["query"],
            policy,
            task_type=spec["task_type"],
            use_skills=use_skills,
            temperature=0.0,
            capture_logps=False,
            record_trace=False,
        )
        rb = evaluate_task_reward(ep, spec)
        rewards_all.append(rb.total)
        by_task[spec["task_type"]].append(rb.total)
        grounding_scores.append(rb.grounding_score)
        if rb.red_line_violations:
            red_line_hits += 1
        if ep.format_errors == 0 and bool(ep.final_answer):
            format_ok += 1
        if ep.tool_calls_count >= 1:
            tool_used += 1
        if (i + 1) % 4 == 0 or (i + 1) == len(tasks):
            print(
                f"[EVAL-PROG] {label} {i + 1}/{len(tasks)} mean_r={float(np.mean(rewards_all)):.3f} "
                f"tool={100.0 * tool_used / (i + 1):.0f}% elapsed={time.perf_counter() - t_eval0:.1f}s",
                flush=True,
            )
        for bt in ep.artifacts.get("backtests") or []:
            if bt["diagnosis"]["stage"] == "qualified":
                qualified_factors.append(bt)
        if i < 3 or (spec["task_type"] == "recommend_stocks" and len(sample_outputs) < 4):
            sample_outputs.append(
                {
                    "task_id": spec["task_id"],
                    "task_type": spec["task_type"],
                    "query": spec["query"],
                    "reward": rb.total,
                    "red_line": bool(rb.red_line_violations),
                    "tool_calls": ep.tool_calls_count,
                    "final_answer": ep.final_answer[:500],
                }
            )

    n = max(len(tasks), 1)
    result = {
        "label": label,
        "n_tasks": len(tasks),
        "overall_reward": round(float(np.mean(rewards_all)), 4),
        "ask_stock_reward": round(float(np.mean(by_task["ask_stock"])), 4) if by_task["ask_stock"] else 0.0,
        "recommend_reward": round(float(np.mean(by_task["recommend_stocks"])), 4) if by_task["recommend_stocks"] else 0.0,
        "forge_factor_reward": round(float(np.mean(by_task["forge_factor"])), 4) if by_task["forge_factor"] else 0.0,
        "format_pass_rate_pct": round(100.0 * format_ok / n, 2),
        "tool_use_rate_pct": round(100.0 * tool_used / n, 2),
        "red_line_violation_rate_pct": round(100.0 * red_line_hits / n, 2),
        "mean_grounding_score": round(float(np.mean(grounding_scores)), 4),
        "qualified_factors_found": len({f["expression"] for f in qualified_factors}),
        "sample_outputs": sample_outputs,
    }
    print(f"[EVAL] {label}: {json.dumps({k: v for k, v in result.items() if k != 'sample_outputs'}, ensure_ascii=False)}", flush=True)
    return result


def evaluate_rolling_recommendations_oos(
    full_panel: MarketPanel,
    oos_dates: Sequence[str],
    *,
    horizon: int = 10,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Systematic rolling OOS evaluation of the RecSys active stock recommender (no cherry-picking!)."""
    eval_dates = [d for d in oos_dates[::5]]
    ndcgs: List[float] = []
    excesses: List[float] = []
    hits: List[float] = []
    corrs: List[float] = []
    divs: List[int] = []
    for d in eval_dates:
        rec = recommend_stocks(
            full_panel,
            as_of_date=d,
            preference=UserPreference(style="balanced", top_k=top_k),
            reveal_horizon=horizon,
        )
        if rec.portfolio_excess_return is not None and rec.ndcg_at_k is not None:
            ndcgs.append(rec.ndcg_at_k)
            excesses.append(rec.portfolio_excess_return)
            hits.append(rec.hit_rate_outperform_market or 0.0)
            corrs.append(rec.avg_pairwise_corr)
            divs.append(rec.industry_diversity)
    return {
        "n_rebalance_dates": len(excesses),
        "horizon_days": horizon,
        "top_k": top_k,
        "mean_ndcg_at_k": round(float(np.mean(ndcgs)), 4) if ndcgs else 0.0,
        "mean_excess_return_pct": round(float(np.mean(excesses)) * 100.0, 2) if excesses else 0.0,
        "mean_hit_rate_pct": round(float(np.mean(hits)) * 100.0, 2) if hits else 0.0,
        "mean_pairwise_corr": round(float(np.mean(corrs)), 4) if corrs else 0.0,
        "mean_industry_diversity": round(float(np.mean(divs)), 2) if divs else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full AlphaForge-3B SFT + GRPO + Skill Evolution pipeline.")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--data-npz", type=str, default="data/processed/ashare_top500.npz")
    parser.add_argument("--out-dir", type=str, default="runs/alphaforge_3b")
    parser.add_argument("--sft-ask", type=int, default=60)
    parser.add_argument("--sft-rec", type=int, default=45)
    parser.add_argument("--sft-forge", type=int, default=30)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--grpo-updates", type=int, default=20)
    parser.add_argument("--eval-ask", type=int, default=16)
    parser.add_argument("--eval-rec", type=int, default=12)
    parser.add_argument("--eval-forge", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=288)
    parser.add_argument("--resume-sft-dir", type=str, default="", help="Optional saved SFT LoRA dir to resume directly into GRPO.")
    args = parser.parse_args()

    model_tag = Path(args.model_path).name
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    panel = load_panel_npz(args.data_npz) if Path(args.data_npz).exists() else make_synthetic_panel(n_days=260, n_stocks=80)
    bt_cfg_eval = BacktestConfig(top_k_long_only=20, neutralize_industry_and_cap=True)
    cached_eval_bts = _precompute_starter_backtests(panel, bt_cfg_eval, n_seed=2)
    # Strict temporal split: IS (first 65%), Val (next 17%), OOS (final 18%).
    n_t = panel.n_days
    i_val = int(n_t * 0.65)
    i_oos = int(n_t * 0.82)
    is_panel = panel.slice_by_indices(0, i_val)
    val_dates = list(panel.dates[i_val:i_oos])
    oos_dates = list(panel.dates[i_oos:])
    print(
        f"[SPLIT] IS={is_panel.dates[0]}..{is_panel.dates[-1]} ({is_panel.n_days}d) | "
        f"Val={val_dates[0]}..{val_dates[-1]} ({len(val_dates)}d) | "
        f"OOS={oos_dates[0]}..{oos_dates[-1]} ({len(oos_dates)}d)",
        flush=True,
    )

    skills = SkillMemory()
    val_tasks = build_task_suite(panel, dates_pool=val_dates, n_ask=4, n_rec=4, n_forge=2, seed=101)
    oos_tasks = build_task_suite(
        panel,
        dates_pool=oos_dates,
        n_ask=args.eval_ask,
        n_rec=args.eval_rec,
        n_forge=args.eval_forge,
        seed=2026,
    )
    grpo_tasks = build_task_suite(
        is_panel,
        dates_pool=list(is_panel.dates[65:]),
        n_ask=10,
        n_rec=12,
        n_forge=28,
        seed=777,
    )

    if args.resume_sft_dir:
        eval_base_raw = {"label": f"Base_{model_tag}", "resumed": True}
        eval_base_harness = {"label": f"Base_{model_tag}+SkillHarness", "resumed": True}
        sft_stats = {"resumed_from": args.resume_sft_dir}
        sft_policy = LocalQwenPolicy(
            args.model_path,
            adapter_path=args.resume_sft_dir,
            trainable=True,
            max_new_tokens=args.max_new_tokens,
        )
        eval_sft = {"label": f"SFT_{model_tag}+SkillHarness", "resumed_from": args.resume_sft_dir}
        val_before_h = evaluate_policy_on_suite(
            sft_policy, panel, skills, val_tasks, use_skills=True, label="Val_Before_GRPO", cached_bts=cached_eval_bts
        )["overall_reward"]
    else:
        # 1. Baseline evaluation: Base (no skills) vs Base + Skill Memory Harness.
        base_policy = LocalQwenPolicy(args.model_path, trainable=False, max_new_tokens=args.max_new_tokens)
        eval_base_raw = evaluate_policy_on_suite(
            base_policy, panel, skills, oos_tasks, use_skills=False, label=f"Base_{model_tag}", cached_bts=cached_eval_bts
        )
        eval_base_harness = evaluate_policy_on_suite(
            base_policy,
            panel,
            skills,
            oos_tasks,
            use_skills=True,
            label=f"Base_{model_tag}+SkillHarness",
            cached_bts=cached_eval_bts,
        )
        del base_policy
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Curate verified IS trajectories & run Action-Only Observation-Masked LoRA SFT.
        print("[SFT] Synthesizing verified multi-turn demonstrations on IS split...", flush=True)
        sft_examples = synthesize_verified_sft_examples(
            is_panel,
            skills,
            n_ask=args.sft_ask,
            n_rec=args.sft_rec,
            n_forge=args.sft_forge,
            seed=42,
        )
        sft_dir = out_root / "sft_lora"
        sft_policy = LocalQwenPolicy(
            args.model_path, trainable=True, lora_r=16, lora_alpha=32, max_new_tokens=args.max_new_tokens
        )
        sft_stats = run_sft_training(sft_policy, sft_examples, epochs=args.sft_epochs, out_dir=sft_dir)
        eval_sft = evaluate_policy_on_suite(
            sft_policy,
            panel,
            skills,
            oos_tasks,
            use_skills=True,
            label=f"SFT_{model_tag}+SkillHarness",
            cached_bts=cached_eval_bts,
        )
        val_before_h = evaluate_policy_on_suite(
            sft_policy, panel, skills, val_tasks, use_skills=True, label="Val_Before_GRPO", cached_bts=cached_eval_bts
        )["overall_reward"]

    # 3. Online Multi-Turn GRPO (P-Step).
    grpo_dir = out_root / "grpo_lora"
    grpo_stats, good_factors = run_grpo_training(
        sft_policy,
        is_panel,
        skills,
        grpo_tasks,
        max_updates=args.grpo_updates,
        out_dir=grpo_dir,
    )

    # 4. Validation-gated Skill Distillation (H-Step).
    h_step_log = "No new factor skill distilled."
    if good_factors:
        top_f = max(good_factors, key=lambda x: abs(float(x["metrics"]["icir"])))
        candidate_skills = SkillMemory()
        candidate_skills.restore(skills.snapshot())
        candidate_skills.distill_from_verified_trace(
            skill_id="skill_grpo_distilled_alpha",
            title="GRPO 进化验证高 ICIR 模板",
            task_type="forge_factor",
            trigger="探索新的低相关 A 股量价/估值因子时",
            guidance="参考 RL 在线探索验证通过的低相关模式，控制换手率与复杂度并核验 max_corr < 0.70。",
            example_dsl=str(top_f["expression"]),
            tags=["grpo", "distilled", "orthogonal"],
            val_score_before=0.0,
            val_score_after=1.0,
        )
        val_after_h = evaluate_policy_on_suite(
            sft_policy,
            panel,
            candidate_skills,
            val_tasks,
            use_skills=True,
            label="Val_After_HStep",
            cached_bts=cached_eval_bts,
        )["overall_reward"]
        admitted, h_step_log = skills.distill_from_verified_trace(
            skill_id="skill_grpo_distilled_alpha",
            title="GRPO 进化验证高 ICIR 模板",
            task_type="forge_factor",
            trigger="探索新的低相关 A 股量价/估值因子时",
            guidance="参考 RL 在线探索验证通过的低相关模式，控制换手率与复杂度并核验 max_corr < 0.70。",
            example_dsl=str(top_f["expression"]),
            tags=["grpo", "distilled", "orthogonal"],
            val_score_before=val_before_h,
            val_score_after=val_after_h,
            min_improvement=-0.01,
        )
        print("[H-STEP]", admitted, h_step_log, flush=True)

    skills.save(out_root / "skill_memory.json", out_root / "playbook_skills.md")
    eval_grpo = evaluate_policy_on_suite(
        sft_policy,
        panel,
        skills,
        oos_tasks,
        use_skills=True,
        label=f"AlphaForge_{model_tag}_GRPO",
        cached_bts=cached_eval_bts,
    )
    rolling_rec_oos = evaluate_rolling_recommendations_oos(panel, oos_dates, horizon=10, top_k=5)

    report = {
        "split": {
            "is": [str(is_panel.dates[0]), str(is_panel.dates[-1]), is_panel.n_days],
            "val": [str(val_dates[0]), str(val_dates[-1]), len(val_dates)],
            "oos": [str(oos_dates[0]), str(oos_dates[-1]), len(oos_dates)],
        },
        "sft_stats": sft_stats,
        "grpo_stats": grpo_stats,
        "h_step_log": h_step_log,
        "rolling_recsys_oos": rolling_rec_oos,
        "benchmarks": [eval_base_raw, eval_base_harness, eval_sft, eval_grpo],
    }
    (out_root / "benchmark_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("PIPELINE_COMPLETE:", out_root / "benchmark_report.json", flush=True)


if __name__ == "__main__":
    main()
