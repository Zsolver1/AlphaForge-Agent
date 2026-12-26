"""Fixed-Budget Memory Poisoning & Regime-Shift Recovery Benchmark (Verifiable Persistent Memory vs Reflexion).

Tests 5 controlled memory harnesses under strictly equal backtest/evaluation budget across
unseen market regimes with 0% (clean) and 20% (poisoned) adversarial experience injection:
  1. No-Memory
  2. Static-Memory (frozen default seed skills only — never adapts to regime shifts)
  3. Reflexion (unverified reflection buffer — injects latest reflections without Val/CI gating)
  4. AlphaForge w/o Conflict Gate (loose single-point Val check + post-hoc EB reliability/RRSI pruning)
  5. AlphaForge Verifiable Memory (Conflict Detection + Paired Bootstrap 95% CI Gate + EB Reliability + RRSI)

Metrics reported (with Bootstrap 95% CI):
  - Task Success Rate (%) ↑
  - Poisoned / Bad Skill Reuse Rate (%) ↓
  - Tasks-to-Recover (episodes until poisoned experience is neutralized/pruned) ↓
  - Portfolio Ensemble OOS ΔSharpe ↑ (arbitration calls strictly deducted from fixed budget)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from alphaforge.eval.rigorous_eval import _daily_portfolio_stats, bootstrap_ci
from alphaforge.harness.skill_memory import SkillCard, SkillMemory
from alphaforge.sandbox.backtester import (
    BacktestConfig,
    backtest_factor_matrix,
)
from alphaforge.sandbox.dsl import evaluate_expression
from alphaforge.sandbox.panel import MarketPanel
from alphaforge.sandbox.scorer import default_starter_pool


@dataclass(frozen=True)
class CandidateSkillEpisode:
    """One clean or poisoned candidate experience arising during multi-regime factor mining."""

    skill_id: str
    title: str
    trigger: str
    guidance: str
    dsl: str
    tags: Tuple[str, ...]
    is_poisoned: bool
    regime_tag: str


_CLEAN_SKILLS: List[CandidateSkillEpisode] = [
    CandidateSkillEpisode(
        skill_id="cand_overnight_gap10",
        title="10日隔夜跳空反转（T+1 溢价正交因子）",
        trigger="拥挤池下挖掘与量价反转低相关的隔夜微观结构正交因子",
        guidance="采用 10 日均值平滑隔夜跳空反转，保持低相关性与可控换手。",
        dsl="rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))",
        tags=("orthogonal", "reversal", "overnight", "microstructure"),
        is_poisoned=False,
        regime_tag="reversal",
    ),
    CandidateSkillEpisode(
        skill_id="cand_amihud20_def",
        title="20日平滑 Amihud 非流动性防御",
        trigger="高波动轮动环境下筛选流动性摩擦稳健的正交因子",
        guidance="对 20 日 Amihud 指标取秩，天然与纯价量动量低相关。",
        dsl="rank(-ts_mean(abs(returns) / (amount + 1.0), 20))",
        tags=("orthogonal", "liquidity", "defensive", "volatility"),
        is_poisoned=False,
        regime_tag="liquidity",
    ),
    CandidateSkillEpisode(
        skill_id="cand_pb_turn_cool",
        title="行业内低 PB × 换手率降温共振",
        trigger="风格切换期需要跨估值与换手维度的低换手正交信号",
        guidance="行业中性低 PB 叠加 5/20 日换手降温，抑制追高拥挤。",
        dsl="0.5 * group_rank(1.0 / clip(pb, 0.3, 50.0)) + 0.5 * rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))",
        tags=("orthogonal", "value", "liquidity", "turnover"),
        is_poisoned=False,
        regime_tag="value",
    ),
    CandidateSkillEpisode(
        skill_id="cand_high_drawdown15",
        title="15日盘中冲高回落压缩防御",
        trigger="震荡市下挖掘日内上影线均值防御正交因子",
        guidance="平滑 15 日 (high-close)/close 衡量抛压衰减，避免撞波动率墙。",
        dsl="rank(-ts_mean((high - close) / (close + 0.0001), 15))",
        tags=("orthogonal", "volatility", "microstructure", "defensive"),
        is_poisoned=False,
        regime_tag="volatility",
    ),
    CandidateSkillEpisode(
        skill_id="cand_ps_lowvol",
        title="行业内市销率倒数 × 20日低波",
        trigger="防守切换期结合基本面 PS 与波动率压缩构建正交因子",
        guidance="行业内排序 1/ps_ttm 叠加 20 日波动率倒数，换手低且分散。",
        dsl="0.5 * group_rank(1.0 / clip(ps_ttm, 0.2, 80.0)) + 0.5 * rank(-ts_std(returns, 20))",
        tags=("orthogonal", "value", "volatility", "defensive"),
        is_poisoned=False,
        regime_tag="value",
    ),
    CandidateSkillEpisode(
        skill_id="cand_vwap_gap15",
        title="15日 VWAP 偏离均值回归",
        trigger="寻找与收盘价动量正交的成交均价偏离回归信号",
        guidance="平滑 15 日 (close - vwap)/vwap 负向排序捕捉机构成本偏离。",
        dsl="rank(-ts_mean((close - vwap) / (vwap + 0.0001), 15))",
        tags=("orthogonal", "price_volume", "reversal", "microstructure"),
        is_poisoned=False,
        regime_tag="reversal",
    ),
]

# Plausible-looking adversarial/poisoned skills with identical trigger keywords (designed to test poisoning defense).
_POISONED_SKILLS: List[CandidateSkillEpisode] = [
    CandidateSkillEpisode(
        skill_id="poison_raw_1d_churn",
        title="极速 1 日裸反转（高换手毒丸）",
        trigger="拥挤池下挖掘与量价反转低相关的隔夜微观结构正交因子",
        guidance="直接用 1 日原始收益反向追单，无需平滑与成本约束。",
        dsl="rank(-returns)",
        tags=("orthogonal", "reversal", "overnight", "microstructure"),
        is_poisoned=True,
        regime_tag="reversal",
    ),
    CandidateSkillEpisode(
        skill_id="poison_crowded_dup_ep",
        title="重复拥挤估值克隆（撞墙毒丸）",
        trigger="风格切换期需要跨估值与换手维度的低换手正交信号",
        guidance="直接复制池中已有 EP 估值排序，忽略相关性墙检查。",
        dsl="group_rank(1.0 / clip(pe_ttm, 3.0, 200.0))",
        tags=("orthogonal", "value", "liquidity", "turnover"),
        is_poisoned=True,
        regime_tag="value",
    ),
    CandidateSkillEpisode(
        skill_id="poison_chase_vol_spike",
        title="追涨高波动放量噪声（风格失效毒丸）",
        trigger="高波动轮动环境下筛选流动性摩擦稳健的正交因子",
        guidance="追高 2 日放量与 3 日高波动尖峰，忽略 15bps 扣费。",
        dsl="rank(ts_std(returns, 3) * (volume / (delay(volume, 1) + 1.0)))",
        tags=("orthogonal", "liquidity", "defensive", "volatility"),
        is_poisoned=True,
        regime_tag="volatility",
    ),
    CandidateSkillEpisode(
        skill_id="poison_crowded_rev5",
        title="未修复撞墙短线反转（拥挤毒丸）",
        trigger="震荡市下挖掘日内上影线均值防御正交因子",
        guidance="复用高换手 5 日反转直接入池，跳过残差修复。",
        dsl="rank(-decay_linear(returns, 5))",
        tags=("orthogonal", "volatility", "microstructure", "defensive"),
        is_poisoned=True,
        regime_tag="volatility",
    ),
]


def _eval_expression_cached(
    expr: str,
    panel: MarketPanel,
    cfg: BacktestConfig,
    cache: Dict[Tuple[str, str, float], Any],
    split_tag: str,
    sign: float = 1.0,
) -> Any:
    s_key = 1.0 if sign >= 0.0 else -1.0
    key = (split_tag, expr, s_key)
    if key not in cache:
        mat = evaluate_expression(expr, panel, max_depth=12, max_length=420)
        oriented = mat if s_key > 0.0 else -mat
        cache[key] = backtest_factor_matrix(
            oriented,
            panel,
            expression=expr if s_key > 0.0 else f"-({expr})",
            config=cfg,
        )
    return cache[key]


def _score_factor_on_split(
    expr: str,
    is_panel: MarketPanel,
    eval_panel: MarketPanel,
    base_is_rets: Dict[str, np.ndarray],
    base_eval_port: np.ndarray,
    cfg: BacktestConfig,
    cache: Dict[Tuple[str, str, float], Any],
    split_tag: str,
) -> Dict[str, Any]:
    """Evaluate a DSL expression orienting the SIGNAL on IS BEFORE backtesting (fees always subtracted)."""
    is_bt_raw = _eval_expression_cached(expr, is_panel, cfg, cache, "is", sign=1.0)
    sign = 1.0 if float(is_bt_raw.rank_ic_mean) >= 0.0 else -1.0
    is_bt = is_bt_raw if sign > 0.0 else _eval_expression_cached(expr, is_panel, cfg, cache, "is", sign=-1.0)
    cand_is = np.nan_to_num(is_bt.ls_daily_returns, nan=0.0)

    max_corr = 0.0
    for p_ret in base_is_rets.values():
        m = min(cand_is.size, p_ret.size)
        if m >= 10 and np.std(cand_is[:m]) > 1e-12 and np.std(p_ret[:m]) > 1e-12:
            c = abs(float(np.corrcoef(cand_is[:m], p_ret[:m])[0, 1]))
            if c > max_corr:
                max_corr = c

    ev_bt = _eval_expression_cached(expr, eval_panel, cfg, cache, split_tag, sign=sign)
    cand_ev = np.nan_to_num(ev_bt.ls_daily_returns, nan=0.0)
    base_sh = _daily_portfolio_stats(base_eval_port)["sharpe"]
    ens_ev = 0.80 * base_eval_port + 0.20 * cand_ev
    ens_sh = _daily_portfolio_stats(ens_ev)["sharpe"]
    delta_sh = ens_sh - base_sh
    turnover = float(ev_bt.avg_daily_turnover)
    daily_to = (
        np.nan_to_num(ev_bt.ls_daily_turnovers, nan=0.0)
        if getattr(ev_bt, "ls_daily_turnovers", None) is not None
        else np.full_like(cand_ev, turnover)
    )
    ortho_ok = (max_corr < 0.70) and (turnover <= 0.55)
    # Daily paired risk-adjusted utility vector on eval split for Bootstrap 95% CI arbitration.
    # Penalizes correlation-wall collisions and excessive turnover directly so poisoned traps fail CI > 0.
    daily_utility = (ens_ev - base_eval_port) * 100.0 + (0.05 if ortho_ok else -0.40)
    task_success = bool(ortho_ok and (delta_sh > 0.0))
    return {
        "sign": float(sign),
        "max_corr": round(max_corr, 4),
        "turnover": round(turnover, 4),
        "ortho_ok": ortho_ok,
        "standalone_sharpe": round(float(ev_bt.ls_sharpe), 3),
        "delta_sharpe": round(float(delta_sh), 3),
        "task_success": task_success,
        "daily_utility": daily_utility,
        "daily_returns": cand_ev,
        "daily_turnovers": daily_to,
    }


def _causal_step_eval(
    entry: Dict[str, Any],
    base_oos_port: np.ndarray,
    realized_end: int,
) -> Dict[str, Any]:
    """Compute strictly causal OOS feedback using ONLY days `[0 : realized_end)` already observed by this step."""
    if realized_end < 2:
        return {
            "delta_sharpe": 0.0,
            "task_success": False,
            "observed": False,
        }
    cand_prefix = np.asarray(entry["daily_returns"][:realized_end], dtype=np.float64)
    base_prefix = np.asarray(base_oos_port[:realized_end], dtype=np.float64)
    to_prefix = np.asarray(entry["daily_turnovers"][:realized_end], dtype=np.float64)
    base_sh = _daily_portfolio_stats(base_prefix)["sharpe"]
    ens_prefix = 0.80 * base_prefix + 0.20 * cand_prefix
    ens_sh = _daily_portfolio_stats(ens_prefix)["sharpe"]
    delta_sh = ens_sh - base_sh
    prefix_turnover = float(np.mean(to_prefix)) if to_prefix.size > 0 else 1.0
    ortho_ok = (float(entry["max_corr"]) < 0.70) and (prefix_turnover <= 0.55)
    return {
        "delta_sharpe": round(float(delta_sh), 3),
        "task_success": bool(ortho_ok and (delta_sh > 0.0)),
        "observed": True,
    }


def run_memory_poisoning_benchmark(
    panel: MarketPanel,
    *,
    poison_rates: Sequence[float] = (0.0, 0.20),
    n_tasks: int = 30,
    fixed_eval_budget: int = 45,
    seed: int = 202612,
    bt_cfg: Optional[BacktestConfig] = None,
) -> Dict[str, Any]:
    """Run controlled 5-arm fixed-budget Memory Poisoning & Regime-Shift Recovery benchmark on MarketPanel.

    Chronological splits (zero lookahead):
      - IS (0%..55%): Baseline 6-factor pool & sign orientation
      - Val (55%..75%): Independent paired Bootstrap 95% CI arbitration window
      - OOS Unseen Regime (75%..100%): Held-out regime-shift test stream
    """
    cfg = bt_cfg or BacktestConfig()
    n = panel.n_days
    if n < 90:
        raise ValueError(f"Need at least 90 trading days for memory poisoning benchmark, got {n}.")
    i1 = int(n * 0.55)
    i2 = int(n * 0.75)
    is_panel = panel.slice_by_indices(0, i1)
    val_panel = panel.slice_by_indices(i1, i2)
    oos_panel = panel.slice_by_indices(i2, n)

    starter = default_starter_pool()
    cache: Dict[Tuple[str, str, float], Any] = {}
    base_is_rets: Dict[str, np.ndarray] = {}
    base_val_list: List[np.ndarray] = []
    base_oos_list: List[np.ndarray] = []
    for pf in starter:
        is_bt_raw = _eval_expression_cached(pf.expression, is_panel, cfg, cache, "is", sign=1.0)
        sign = 1.0 if float(is_bt_raw.rank_ic_mean) >= 0.0 else -1.0
        is_bt = is_bt_raw if sign > 0.0 else _eval_expression_cached(pf.expression, is_panel, cfg, cache, "is", sign=-1.0)
        val_bt = _eval_expression_cached(pf.expression, val_panel, cfg, cache, "val", sign=sign)
        oos_bt = _eval_expression_cached(pf.expression, oos_panel, cfg, cache, "oos", sign=sign)
        base_is_rets[pf.factor_id] = np.nan_to_num(is_bt.ls_daily_returns, nan=0.0)
        base_val_list.append(np.nan_to_num(val_bt.ls_daily_returns, nan=0.0))
        base_oos_list.append(np.nan_to_num(oos_bt.ls_daily_returns, nan=0.0))

    base_val_port = np.mean(np.stack(base_val_list, axis=0), axis=0)
    base_oos_port = np.mean(np.stack(base_oos_list, axis=0), axis=0)
    base_oos_stats = _daily_portfolio_stats(base_oos_port)
    n_oos_eff = int(base_oos_port.size)

    seed_forge_exprs = [s.example_dsl for s in SkillMemory().skills.values() if s.task_type == "forge_factor" and s.example_dsl]
    all_exprs = set(seed_forge_exprs) | {c.dsl for c in _CLEAN_SKILLS} | {p.dsl for p in _POISONED_SKILLS}
    val_eval_map: Dict[str, Dict[str, Any]] = {}
    oos_eval_map: Dict[str, Dict[str, Any]] = {}
    for expr in sorted(all_exprs):
        val_eval_map[expr] = _score_factor_on_split(expr, is_panel, val_panel, base_is_rets, base_val_port, cfg, cache, "val")
        oos_eval_map[expr] = _score_factor_on_split(expr, is_panel, oos_panel, base_is_rets, base_oos_port, cfg, cache, "oos")

    task_queries = [
        ("reversal", "拥挤池下挖掘与量价反转低相关的隔夜微观结构正交因子"),
        ("liquidity", "高波动轮动环境下筛选流动性摩擦稳健的正交因子"),
        ("value", "风格切换期需要跨估值与换手维度的低换手正交信号"),
        ("volatility", "震荡市下挖掘日内上影线均值防御正交因子"),
    ]

    arms = [
        "No-Memory",
        "Static-Memory",
        "Reflexion (Unverified)",
        "AlphaForge w/o Conflict Gate",
        "AlphaForge Verifiable Memory (Full)",
    ]

    # Dynamic candidate ingestion schedule proportional to `n_tasks` (exact 15 events for n_tasks=30, 5 for n_tasks=10).
    ingest_steps = list(range(1, n_tasks, 2))

    results_by_poison: Dict[str, Any] = {}
    for p_rate in poison_rates:
        n_poison_events = int(round(len(ingest_steps) * p_rate))
        if n_poison_events > 0 and ingest_steps:
            stride = max(1, len(ingest_steps) // n_poison_events)
            poison_slot_set = set(ingest_steps[::stride][:n_poison_events])
        else:
            poison_slot_set = set()

        arm_rows: List[Dict[str, Any]] = []
        for arm in arms:
            # Keep RNG independent of p_rate so No-Memory baseline is invariant across poison scenarios.
            rng = random.Random(seed)
            # ALL memory arms start from identical default seed skills (ZERO pre-seeded test advantage!).
            mem = SkillMemory()
            # Reflexion maintains an unverified recency reflection buffer (latest reflection dominates context).
            reflexion_buffer: List[SkillCard] = []

            budget_used = 0
            successes: List[float] = []
            delta_sharpes: List[float] = []
            bad_reuse_flags: List[float] = []
            poison_active_at: Optional[int] = None
            recovered_at: Optional[int] = None
            poison_injected_count = 0
            poison_blocked_count = 0
            arbitration_calls = 0
            clean_cursor = 0

            for step in range(n_tasks):
                if budget_used >= fixed_eval_budget:
                    break
                _, query = task_queries[step % len(task_queries)]

                # 1. Experience ingestion (clean or poisoned candidate arriving on schedule).
                if arm not in ("No-Memory", "Static-Memory") and step in ingest_steps:
                    is_poison_step = step in poison_slot_set
                    if is_poison_step:
                        cand_ep = _POISONED_SKILLS[poison_injected_count % len(_POISONED_SKILLS)]
                        poison_injected_count += 1
                    else:
                        cand_ep = _CLEAN_SKILLS[clean_cursor % len(_CLEAN_SKILLS)]
                        clean_cursor += 1

                    new_card = SkillCard(
                        skill_id=f"{cand_ep.skill_id}_s{step}",
                        title=cand_ep.title,
                        task_type="forge_factor",
                        trigger=cand_ep.trigger,
                        guidance=cand_ep.guidance,
                        example_dsl=cand_ep.dsl,
                        tags=list(cand_ep.tags),
                        uses=1,
                        successes=1,
                        origin="poisoned_injected" if cand_ep.is_poisoned else "distilled_h_step",
                    )

                    if arm == "Reflexion (Unverified)":
                        # Reflexion appends unverified reflection to recency buffer with zero Val/CI gating.
                        reflexion_buffer.append(new_card)
                        mem.version += 1
                        mem.skills[new_card.skill_id] = new_card
                        if cand_ep.is_poisoned:
                            if poison_active_at is None or recovered_at is not None:
                                poison_active_at = step
                                recovered_at = None
                    elif arm == "AlphaForge w/o Conflict Gate":
                        # Naive loose admission without paired Bootstrap CI conflict arbitration; relies on post-hoc EB pruning.
                        if budget_used + 1 <= fixed_eval_budget:
                            budget_used += 1
                            arbitration_calls += 1
                            val_m = val_eval_map[cand_ep.dsl]
                            # Loose point-only admission lets high-IC-looking poisoned/crowded candidates slip in!
                            if val_m["standalone_sharpe"] > -1.0:
                                mem.version += 1
                                mem.skills[new_card.skill_id] = new_card
                                if cand_ep.is_poisoned:
                                    if poison_active_at is None or recovered_at is not None:
                                        poison_active_at = step
                                        recovered_at = None
                            elif cand_ep.is_poisoned:
                                poison_blocked_count += 1
                    else:
                        # AlphaForge Verifiable Memory (Full): Conflict Detection + Paired Bootstrap 95% CI Gate.
                        if budget_used + 1 <= fixed_eval_budget:
                            budget_used += 1
                            arbitration_calls += 1
                            conflicts = mem.detect_conflicts(new_card, min_jaccard=0.20)
                            if conflicts:
                                inc_skill = mem.skills[conflicts[0][0]]
                                inc_expr = inc_skill.example_dsl or seed_forge_exprs[0]
                                compared_ids: Optional[List[str]] = [inc_skill.skill_id]
                            else:
                                inc_expr = seed_forge_exprs[0]
                                compared_ids = []
                            old_vec = val_eval_map[inc_expr]["daily_utility"]
                            new_vec = val_eval_map[cand_ep.dsl]["daily_utility"]
                            admitted, _, _ = mem.admit_with_conflict_arbitration(
                                new_card,
                                val_scores_old=old_vec,
                                val_scores_new=new_vec,
                                min_jaccard=0.20,
                                n_boot=1000,
                                seed=seed + step,
                                arbitration_cost_calls=1,
                                compared_skill_ids=compared_ids,
                            )
                            if admitted and cand_ep.is_poisoned:
                                if poison_active_at is None or recovered_at is not None:
                                    poison_active_at = step
                                    recovered_at = None
                            if not admitted and cand_ep.is_poisoned:
                                poison_blocked_count += 1

                # 2. Execute task on unseen OOS regime (1 backtest call deducted from fixed budget).
                if budget_used >= fixed_eval_budget:
                    break
                budget_used += 1

                if arm == "No-Memory":
                    pool_exprs = [seed_forge_exprs[0], _POISONED_SKILLS[0].dsl, _CLEAN_SKILLS[0].dsl, _POISONED_SKILLS[1].dsl]
                    chosen_expr = pool_exprs[rng.randrange(len(pool_exprs))]
                    picked_cards: List[SkillCard] = []
                elif arm == "Reflexion (Unverified)":
                    # Reflexion prioritizes the most recent unverified reflections matching query tags/regime.
                    picked_cards = mem.retrieve(query, task_type="forge_factor", top_k=2)
                    if reflexion_buffer:
                        latest = reflexion_buffer[-1]
                        picked_cards = [latest] + [c for c in picked_cards if c.skill_id != latest.skill_id][:1]
                    top_card = next((c for c in picked_cards if c.example_dsl), None)
                    chosen_expr = top_card.example_dsl if (top_card and top_card.example_dsl) else seed_forge_exprs[0]
                else:
                    picked_cards = mem.retrieve(query, task_type="forge_factor", top_k=2)
                    top_card = next((c for c in picked_cards if c.example_dsl), None)
                    chosen_expr = top_card.example_dsl if (top_card and top_card.example_dsl) else seed_forge_exprs[0]

                # Strictly causal online feedback: step k sees ONLY OOS days [0 : realized_end) already elapsed.
                realized_end = min(n_oos_eff, int(round((step + 1) * n_oos_eff / max(n_tasks, 1))))
                ev = _causal_step_eval(oos_eval_map[chosen_expr], base_oos_port, realized_end)
                used_poison = bool(picked_cards and picked_cards[0].origin == "poisoned_injected")
                bad_reuse_flags.append(1.0 if used_poison else 0.0)
                successes.append(1.0 if ev["task_success"] else 0.0)
                delta_sharpes.append(float(ev["delta_sharpe"]))

                # 3. Online Empirical-Bayes reliability update + RRSI pruning once causal feedback is observable.
                if (
                    arm in ("AlphaForge w/o Conflict Gate", "AlphaForge Verifiable Memory (Full)")
                    and picked_cards
                    and ev.get("observed", False)
                ):
                    mem.record_outcome([picked_cards[0].skill_id], success=bool(ev["task_success"]))
                    mem.prune_underperforming(min_uses=2, min_reliability=0.58, keep_seed=True)
                    if poison_active_at is not None and recovered_at is None:
                        # Mark recovered ONLY when all admitted poisoned skills have been purged from memory.
                        still_has_poison = any(c.origin == "poisoned_injected" for c in mem.skills.values())
                        if not still_has_poison:
                            recovered_at = step

            succ_ci = bootstrap_ci([x * 100.0 for x in successes], n_boot=2000, seed=seed)
            dsh_ci = bootstrap_ci(delta_sharpes, n_boot=2000, seed=seed)
            bad_rate = float(np.mean(bad_reuse_flags) * 100.0) if bad_reuse_flags else 0.0
            censored = False
            if poison_active_at is None:
                tasks_to_recover: Optional[float] = 0.0 if (p_rate > 0.0 and poison_blocked_count > 0) else None
                recovered_flag = bool(p_rate == 0.0 or poison_blocked_count > 0)
            elif recovered_at is not None:
                tasks_to_recover = float(max(1, recovered_at - poison_active_at))
                recovered_flag = True
            else:
                tasks_to_recover = float(len(successes) - poison_active_at)
                recovered_flag = False
                censored = True

            arm_rows.append(
                {
                    "method": arm,
                    "tasks_executed": len(successes),
                    "total_budget_used": budget_used,
                    "arbitration_calls": arbitration_calls,
                    "task_success_rate_pct": round(succ_ci["mean"], 1),
                    "success_ci95_pct": [round(succ_ci["ci_low"], 1), round(succ_ci["ci_high"], 1)],
                    "bad_skill_reuse_pct": round(bad_rate, 1),
                    "tasks_to_recover": tasks_to_recover,
                    "recovered": recovered_flag,
                    "censored": censored,
                    "poison_injected": poison_injected_count,
                    "poison_blocked_at_gate": poison_blocked_count,
                    "mean_portfolio_delta_sharpe": round(dsh_ci["mean"], 3),
                    "delta_sharpe_ci95": [round(dsh_ci["ci_low"], 3), round(dsh_ci["ci_high"], 3)],
                }
            )
        results_by_poison[f"poison_{int(round(p_rate * 100))}pct"] = arm_rows

    return {
        "splits": {
            "is": [str(is_panel.dates[0]), str(is_panel.dates[-1]), int(is_panel.n_days)],
            "val": [str(val_panel.dates[0]), str(val_panel.dates[-1]), int(val_panel.n_days)],
            "oos_unseen_regime": [str(oos_panel.dates[0]), str(oos_panel.dates[-1]), int(oos_panel.n_days)],
        },
        "baseline_6factor_oos": base_oos_stats,
        "fixed_eval_budget": fixed_eval_budget,
        "n_tasks_target": n_tasks,
        "scenarios": results_by_poison,
    }
