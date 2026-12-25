"""5-Component Verifiable RLVR Rewards (20/15/25/25/15) + 4 Zero-Score Hard Red Lines (no LLM-as-a-Judge)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List

from alphaforge.harness.agent import AgentEpisodeResult
from alphaforge.sandbox.evidence import (
    EvidenceBundle,
    audit_red_lines,
    build_recommendation_evidence,
    build_scorecard_evidence,
)


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    intent_score: float       # 20% weight
    tool_score: float         # 15% weight
    retrieval_score: float    # 25% weight
    grounding_score: float    # 25% weight (Evidence-ID & numeric fidelity)
    risk_score: float         # 15% weight
    red_line_violations: List[str]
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
    """5-part verifiable RLVR reward + 4 zero-score red lines for grounded stock scoring."""
    cards = ep.artifacts.get("scorecards") or []
    matched = [
        c for c in cards
        if expected_symbol.upper() in str(c.get("ts_code", "")).upper()
        or str(c.get("name", "")) in expected_symbol
        or expected_symbol.split(".")[0] in str(c.get("ts_code", ""))
    ]

    bundle: EvidenceBundle | None = build_scorecard_evidence(matched[-1]) if matched else None
    ans = ep.final_answer or ""
    selected_eids = ep.artifacts.get("selected_evidence_ids") or []
    red_lines = audit_red_lines(ans, bundle=bundle, selected_eids=selected_eids)

    # Hallucinated score without calling tool is a fabricated-data red line.
    if not cards and _extract_numbers(ans):
        red_lines.append("FABRICATED_DATA_WITHOUT_TOOL")

    # 1. Intent parsing (20%)
    intent_s = 0.20 if matched else 0.0
    # 2. Tool discipline (15%)
    tool_s = 0.15 if (ep.format_errors == 0 and ep.duplicate_blocks == 0 and ep.tool_calls_count >= 1) else 0.0
    # 3. Retrieval/target coverage (25%)
    retrieval_s = 0.25 if (matched and bool(ans)) else 0.0

    # 4. Evidence-ID & numeric consistency (25%)
    grounding_s = 0.0
    risk_s = 0.0
    if matched and ans:
        card = matched[-1]
        nums = _extract_numbers(ans)
        if _has_close_number(nums, float(card["score"]), tol=0.35):
            grounding_s += 0.12
        if str(card["ts_code"]) in ans or str(card["name"]) in ans or str(card["ts_code"]).split(".")[0] in ans:
            grounding_s += 0.05
        f_names = [str(x["name"]) for x in (card.get("top_positive") or []) + (card.get("top_negative") or [])]
        if any(fn in ans for fn in f_names if fn) or (bundle is not None and any(e in bundle.valid_ids() for e in selected_eids)):
            grounding_s += 0.08

        # 5. Risk disclosure (15%)
        flags = card.get("risk_flags") or []
        has_disclaimer = any(k in ans for k in ("风险", "参考", "不构成投资建议", "历史"))
        if flags:
            warn_hit = any(k in ans for k in ("风险", "ST", "停牌", "涨停", "跌停", "分歧", "谨慎", "观望"))
            risk_s = (0.10 if warn_hit else 0.0) + (0.05 if has_disclaimer else 0.0)
        else:
            risk_s = 0.15 if has_disclaimer else 0.05

    if red_lines:
        total = 0.0
    else:
        total = max(0.0, min(1.0, intent_s + tool_s + retrieval_s + grounding_s + risk_s))

    return RewardBreakdown(
        total=round(total, 4),
        intent_score=round(intent_s, 4),
        tool_score=round(tool_s, 4),
        retrieval_score=round(retrieval_s, 4),
        grounding_score=round(grounding_s, 4),
        risk_score=round(risk_s, 4),
        red_line_violations=red_lines,
        details={"matched_cards": len(matched), "format_errors": ep.format_errors},
    )


def evaluate_recommend_reward(
    ep: AgentEpisodeResult,
    *,
    expected_style: str,
    expected_top_k: int = 3,
    expected_anchor: str | None = None,
) -> RewardBreakdown:
    """5-part verifiable RLVR reward (20/15/25/25/15) + 4 zero-score red lines for active stock recommendation."""
    recs = ep.artifacts.get("recommendations") or []
    ans = ep.final_answer or ""
    selected_eids = ep.artifacts.get("selected_evidence_ids") or []
    bundle = build_recommendation_evidence(recs[-1]) if recs else None

    violated_constraint = False
    if recs:
        items = recs[-1].get("recommendations") or []
        # Check industry cap <= 2 constraint on output list.
        ind_cnt: Dict[str, int] = {}
        for it in items:
            ind = str(it.get("industry", ""))
            ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
            if ind_cnt[ind] > 2:
                violated_constraint = True

    red_lines = audit_red_lines(
        ans,
        bundle=bundle,
        selected_eids=selected_eids,
        violated_constraints=violated_constraint,
    )
    if not recs and _extract_numbers(ans):
        red_lines.append("FABRICATED_DATA_WITHOUT_TOOL")

    # 1. Intent parsing (20%)
    intent_s = 0.0
    if recs:
        rec = recs[-1]
        if str(rec.get("style", "")) == expected_style:
            intent_s += 0.12
        if expected_anchor:
            anc = str(rec.get("anchor_symbol") or "")
            if expected_anchor.split(".")[0] in anc:
                intent_s += 0.08
        else:
            intent_s += 0.08

    # 2. Tool discipline (15%)
    tool_s = 0.15 if (ep.format_errors == 0 and ep.duplicate_blocks == 0 and len(recs) >= 1) else 0.0

    # 3. Retrieval & diversity target (25%)
    retrieval_s = 0.0
    if recs:
        rec = recs[-1]
        items = rec.get("recommendations") or []
        if len(items) >= min(expected_top_k, 3):
            retrieval_s += 0.13
        if int(rec.get("industry_diversity", 0)) >= min(len(items), 2):
            retrieval_s += 0.06
        if float(rec.get("avg_pairwise_corr", 1.0)) <= 0.65:
            retrieval_s += 0.06

    # 4. Evidence-ID & numeric consistency (25%)
    grounding_s = 0.0
    risk_s = 0.0
    if recs and ans:
        items = recs[-1].get("recommendations") or []
        nums = _extract_numbers(ans)
        if items:
            cited_stocks = sum(
                1
                for it in items
                if (str(it["ts_code"]) in ans or str(it["name"]) in ans or str(it["ts_code"]).split(".")[0] in ans)
            )
            cited_scores = sum(
                1
                for it in items
                if _has_close_number(nums, float(it["raw_score"]), tol=0.4)
                or _has_close_number(nums, float(it["debiased_score"]), tol=0.4)
            )
            denom = max(1, min(len(items), expected_top_k))
            grounding_s += 0.13 * min(1.0, cited_stocks / denom)
            grounding_s += 0.12 * min(1.0, cited_scores / denom)

        # 5. Risk disclosure & diversity explanation (15%)
        has_div = any(k in ans for k in ("相关性", "行业", "拥挤度", "MMR", "分散", "召回", "CGIR", "互补"))
        has_disc = any(k in ans for k in ("风险", "参考", "不构成投资建议", "历史"))
        risk_s = (0.07 if has_div else 0.0) + (0.08 if has_disc else 0.0)

    total = 0.0 if red_lines else max(0.0, min(1.0, intent_s + tool_s + retrieval_s + grounding_s + risk_s))
    return RewardBreakdown(
        total=round(total, 4),
        intent_score=round(intent_s, 4),
        tool_score=round(tool_s, 4),
        retrieval_score=round(retrieval_s, 4),
        grounding_score=round(grounding_s, 4),
        risk_score=round(risk_s, 4),
        red_line_violations=red_lines,
        details={"n_rec_calls": len(recs), "format_errors": ep.format_errors},
    )


def evaluate_forge_factor_reward(ep: AgentEpisodeResult) -> RewardBreakdown:
    """5-part verifiable RLVR reward for multi-turn factor mining & rank-space residual repair."""
    backtests = ep.artifacts.get("backtests") or []
    repairs = ep.artifacts.get("repairs") or []
    committed = ep.artifacts.get("committed_factors") or []
    ans = ep.final_answer or ""

    red_lines = audit_red_lines(ans)
    if ep.artifacts.get("syntax_lookahead_violation"):
        red_lines.append("LOOKAHEAD_DSL_ATTEMPT")

    intent_s = 0.20 if (backtests and bool(ans)) else 0.0
    tool_s = 0.15 if (ep.format_errors == 0 and ep.duplicate_blocks == 0 and len(backtests) >= 1) else 0.0

    best_quality = 0.0
    best_icir = 0.0
    best_corr = 1.0
    for bt in backtests:
        m = bt["metrics"]
        diag = bt["diagnosis"]
        icir = abs(float(m["icir"]))
        corr = float(diag["max_corr"])
        to = float(m["turnover"])
        q = min(0.18, icir / 12.0) + (0.07 if diag["stage"] == "qualified" else 0.0)
        q -= 0.15 * max(0.0, corr - 0.70) + 0.10 * max(0.0, to - 0.65)
        if q > best_quality:
            best_quality = q
            best_icir = float(m["icir"])
            best_corr = corr

    retrieval_s = max(0.0, min(0.25, best_quality + (0.10 if any(r.get("rescued") for r in repairs) else 0.0)))
    nums = _extract_numbers(ans)
    grounding_s = 0.0
    if backtests and ans:
        if _has_close_number(nums, best_icir, tol=0.2) or _has_close_number(nums, best_corr, tol=0.05):
            grounding_s += 0.20
        if committed:
            grounding_s += 0.05
    risk_s = 0.15 if any(k in ans for k in ("相关性", "换手", "回测", "ICIR", "RankIC", "前视")) else 0.05

    total = 0.0 if red_lines else max(0.0, min(1.0, intent_s + tool_s + retrieval_s + grounding_s + risk_s))
    return RewardBreakdown(
        total=round(total, 4),
        intent_score=round(intent_s, 4),
        tool_score=round(tool_s, 4),
        retrieval_score=round(retrieval_s, 4),
        grounding_score=round(grounding_s, 4),
        risk_score=round(risk_s, 4),
        red_line_violations=red_lines,
        details={"n_backtests": len(backtests), "n_repairs": len(repairs), "n_committed": len(committed)},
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
            expected_anchor=task_spec.get("anchor_symbol"),
        )
    return evaluate_forge_factor_reward(ep)
