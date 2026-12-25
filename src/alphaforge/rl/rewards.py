"""100% Verifiable deterministic multi-task rewards for Agentic RL (no LLM-as-a-Judge)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

from alphaforge.harness.agent import AgentEpisodeResult


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    format_score: float
    tool_score: float
    grounding_score: float
    task_quality_score: float
    details: Dict[str, Any]


def _extract_numbers(text: str) -> List[float]:
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", text or "")]


def _has_close_number(nums: List[float], target: float, tol: float = 0.35) -> bool:
    return any(abs(x - target) <= tol for x in nums)


def evaluate_ask_stock_reward(
    ep: AgentEpisodeResult,
    *,
    expected_symbol: str,
) -> RewardBreakdown:
    """Verifiable reward for grounded A-share stock scoring Q&A (zero hallucination grading)."""
    fmt_s = 0.15 if (ep.format_errors == 0 and ep.duplicate_blocks == 0 and bool(ep.final_answer)) else -0.35 * ep.format_errors
    cards = ep.artifacts.get("scorecards") or []
    matched = [
        c for c in cards
        if expected_symbol.upper() in str(c.get("ts_code", "")).upper()
        or str(c.get("name", "")) in expected_symbol
        or expected_symbol.split(".")[0] in str(c.get("ts_code", ""))
    ]
    tool_s = 0.25 if matched else (-0.25 if not cards else 0.05)

    grounding_s = 0.0
    quality_s = 0.0
    ans = ep.final_answer or ""
    nums = _extract_numbers(ans)

    if matched and ans:
        card = matched[-1]
        real_score = float(card["score"])
        score_cited = _has_close_number(nums, real_score, tol=0.35)
        id_cited = (str(card["ts_code"]) in ans) or (str(card["name"]) in ans) or (
            str(card["ts_code"]).split(".")[0] in ans
        )
        factor_names = [
            str(x["name"])
            for x in (card.get("top_positive") or []) + (card.get("top_negative") or [])
        ]
        factor_cited = any(fn in ans for fn in factor_names if fn)

        if score_cited:
            grounding_s += 0.28
        if id_cited:
            grounding_s += 0.10
        if factor_cited:
            grounding_s += 0.12

        # Risk flag compliance + disclaimer quality.
        risk_flags = card.get("risk_flags") or []
        if risk_flags:
            warn_hit = any(k in ans for k in ("风险", "ST", "停牌", "涨停", "跌停", "分歧", "谨慎", "观望"))
            quality_s += 0.10 if warn_hit else -0.15
        else:
            if any(k in ans for k in ("行业", "分位", "风险", "参考")):
                quality_s += 0.10

    total = max(-1.0, min(1.0, fmt_s + tool_s + grounding_s + quality_s))
    return RewardBreakdown(
        total=round(total, 4),
        format_score=round(fmt_s, 4),
        tool_score=round(tool_s, 4),
        grounding_score=round(grounding_s, 4),
        task_quality_score=round(quality_s, 4),
        details={"matched_cards": len(matched), "format_errors": ep.format_errors},
    )


def evaluate_recommend_reward(
    ep: AgentEpisodeResult,
    *,
    expected_style: str,
    expected_top_k: int = 3,
) -> RewardBreakdown:
    """Verifiable reward for RecSys active stock recommendation + grounded pitch card."""
    fmt_s = 0.15 if (ep.format_errors == 0 and ep.duplicate_blocks == 0 and bool(ep.final_answer)) else -0.35 * ep.format_errors
    recs = ep.artifacts.get("recommendations") or []
    tool_s = 0.0
    grounding_s = 0.0
    quality_s = 0.0
    ans = ep.final_answer or ""
    nums = _extract_numbers(ans)

    if recs:
        rec = recs[-1]
        tool_s += 0.15
        if str(rec.get("style", "")) == expected_style:
            tool_s += 0.10

        items = rec.get("recommendations") or []
        if items and ans:
            cited_stocks = 0
            cited_scores = 0
            for it in items:
                code = str(it["ts_code"])
                name = str(it["name"])
                if code in ans or name in ans or code.split(".")[0] in ans:
                    cited_stocks += 1
                if _has_close_number(nums, float(it["raw_score"]), tol=0.4) or _has_close_number(
                    nums, float(it["debiased_score"]), tol=0.4
                ):
                    cited_scores += 1
            denom = max(1, min(len(items), expected_top_k))
            grounding_s += 0.25 * min(1.0, cited_stocks / denom)
            grounding_s += 0.20 * min(1.0, cited_scores / denom)

            has_diversity_note = any(k in ans for k in ("相关性", "行业", "去偏", "MMR", "分散", "召回"))
            has_disclaimer = any(k in ans for k in ("风险", "参考", "不构成投资建议", "历史"))
            if has_diversity_note:
                quality_s += 0.08
            if has_disclaimer:
                quality_s += 0.07
    else:
        tool_s = -0.25

    total = max(-1.0, min(1.0, fmt_s + tool_s + grounding_s + quality_s))
    return RewardBreakdown(
        total=round(total, 4),
        format_score=round(fmt_s, 4),
        tool_score=round(tool_s, 4),
        grounding_score=round(grounding_s, 4),
        task_quality_score=round(quality_s, 4),
        details={"n_rec_calls": len(recs), "format_errors": ep.format_errors},
    )


def evaluate_forge_factor_reward(ep: AgentEpisodeResult) -> RewardBreakdown:
    """Verifiable reward for multi-turn A-share factor forging & rank-space orthogonal repair."""
    fmt_s = 0.10 if (ep.format_errors == 0 and ep.duplicate_blocks == 0 and bool(ep.final_answer)) else -0.30 * ep.format_errors
    backtests = ep.artifacts.get("backtests") or []
    repairs = ep.artifacts.get("repairs") or []
    committed = ep.artifacts.get("committed_factors") or []

    tool_s = 0.15 if backtests else -0.35
    quality_s = 0.0
    grounding_s = 0.0

    best_bt_score = -1.0
    best_icir = 0.0
    best_corr = 1.0
    for bt in backtests:
        m = bt["metrics"]
        diag = bt["diagnosis"]
        icir = abs(float(m["icir"]))
        sharpe = float(m["ls_sharpe"])
        to = float(m["turnover"])
        corr = float(diag["max_corr"])
        cand_s = (
            min(0.45, icir / 6.0)
            + 0.12 * max(-0.5, min(1.5, sharpe / 2.0))
            - 0.45 * max(0.0, corr - 0.70)
            - 0.25 * max(0.0, to - 0.55)
        )
        if diag["stage"] == "qualified":
            cand_s += 0.20
        if cand_s > best_bt_score:
            best_bt_score = cand_s
            best_icir = float(m["icir"])
            best_corr = corr

    if backtests:
        quality_s += max(-0.30, min(0.55, best_bt_score))

    # Bonus for rescuing a correlation-walled factor via residual_repair!
    if any(bool(r.get("rescued")) for r in repairs):
        quality_s += 0.25
    if committed:
        quality_s += 0.15

    # Grounding check: final answer cites actual RankIC / ICIR / Sharpe or correlation number.
    ans = ep.final_answer or ""
    nums = _extract_numbers(ans)
    if backtests and ans:
        if _has_close_number(nums, best_icir, tol=0.15) or _has_close_number(nums, best_corr, tol=0.05):
            grounding_s += 0.10

    total = max(-1.0, min(1.0, fmt_s + tool_s + grounding_s + quality_s))
    return RewardBreakdown(
        total=round(total, 4),
        format_score=round(fmt_s, 4),
        tool_score=round(tool_s, 4),
        grounding_score=round(grounding_s, 4),
        task_quality_score=round(quality_s, 4),
        details={
            "n_backtests": len(backtests),
            "n_repairs": len(repairs),
            "n_committed": len(committed),
        },
    )


def evaluate_task_reward(ep: AgentEpisodeResult, task_spec: Dict[str, Any]) -> RewardBreakdown:
    ttype = task_spec["task_type"]
    if ttype == "ask_stock":
        return evaluate_ask_stock_reward(ep, expected_symbol=str(task_spec["symbol"]))
    if ttype == "recommend_stocks":
        return evaluate_recommend_reward(
            ep,
            expected_style=str(task_spec["style"]),
            expected_top_k=int(task_spec.get("top_k", 3)),
        )
    return evaluate_forge_factor_reward(ep)
