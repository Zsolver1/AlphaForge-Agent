"""Evidence-ID deterministic number hydration and hard compliance red-line auditor (anti-hallucination layer)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

GUARANTEED_RETURN_PATTERNS: Tuple[str, ...] = (
    "稳赚",
    "必涨",
    "保证盈利",
    "保证收益",
    "稳赢",
    "翻倍确定",
    "保本保收益",
    "百分之百上涨",
    "100%上涨",
)

LOOKAHEAD_PATTERNS: Tuple[str, ...] = (
    r"delay\s*\([^,]+,\s*-\d+",
    r"shift\s*\(\s*-\d+",
    r"未来\s*\d+\s*日已经上涨",
    r"事后已知",
)


@dataclass(frozen=True)
class EvidenceItem:
    eid: str  # e.g. "E1", "E2"
    kind: str  # stock_score | factor_contrib | rec_item | portfolio_stat | risk_flag | counterfactual
    label: str
    value_text: str
    numeric_values: Tuple[float, ...] = ()


@dataclass
class EvidenceBundle:
    items: Dict[str, EvidenceItem] = field(default_factory=dict)

    def add(
        self,
        kind: str,
        label: str,
        value_text: str,
        numeric_values: Sequence[float] = (),
    ) -> str:
        eid = f"E{len(self.items) + 1}"
        self.items[eid] = EvidenceItem(
            eid=eid,
            kind=kind,
            label=label,
            value_text=value_text,
            numeric_values=tuple(float(x) for x in numeric_values),
        )
        return eid

    def to_prompt_table(self) -> List[Dict[str, Any]]:
        return [
            {"eid": it.eid, "kind": it.kind, "label": it.label, "text": it.value_text}
            for it in self.items.values()
        ]

    def valid_ids(self) -> set[str]:
        return set(self.items.keys())


def build_scorecard_evidence(card_dict: Dict[str, Any]) -> EvidenceBundle:
    """Convert a StockScorecard dict into typed EvidenceItems for zero-hallucination hydration."""
    eb = EvidenceBundle()
    lo, hi = card_dict["score_band"]
    eb.add(
        "stock_score",
        f"{card_dict['name']}({card_dict['ts_code']})综合分",
        (
            f"{card_dict['name']}（{card_dict['ts_code']}，{card_dict['industry']}）截至 {card_dict['as_of_date']} "
            f"真实量化分 {card_dict['score']:.2f}/100（区间 {lo:.1f}~{hi:.1f}，全市场分位 {card_dict['market_percentile']:.1f}%，"
            f"行业排名 {card_dict['industry_rank']}，收盘价 {card_dict['close_price']:.2f}）"
        ),
        numeric_values=[float(card_dict["score"]), float(lo), float(hi), float(card_dict["market_percentile"]), float(card_dict["close_price"])],
    )
    for pos in card_dict.get("top_positive") or []:
        eb.add(
            "factor_contrib",
            f"正贡献:{pos['name']}",
            f"{pos['name']}（分位 {pos['percentile']}%，贡献 {pos['signed_points']:+.2f} 分）",
            numeric_values=[float(pos["signed_points"])],
        )
    for neg in card_dict.get("top_negative") or []:
        eb.add(
            "factor_contrib",
            f"负贡献:{neg['name']}",
            f"{neg['name']}（分位 {neg['percentile']}%，拖累 {neg['signed_points']:+.2f} 分）",
            numeric_values=[float(neg["signed_points"])],
        )
    flags = card_dict.get("risk_flags") or []
    eb.add(
        "risk_flag",
        "风控状态",
        f"触发风险标志：{', '.join(flags)}" if flags else "交易状态正常（无 ST/停牌/涨跌停封板异常）",
    )
    return eb


def build_recommendation_evidence(rec_dict: Dict[str, Any]) -> EvidenceBundle:
    """Convert a RecommendationResult dict into typed EvidenceItems for deterministic pitch hydration."""
    eb = EvidenceBundle()
    anchor_str = ""
    if rec_dict.get("anchor_symbol"):
        anchor_str = f"，锚点股 {rec_dict['anchor_symbol']} 定向增强维度 {rec_dict.get('improve_dim')}"
    eb.add(
        "portfolio_stat",
        "召回与多样性概览",
        (
            f"截至 {rec_dict['as_of_date']}（风格 {rec_dict['style']}{anchor_str}），"
            f"从 {rec_dict['universe_size']} 只可交易 A 股经 6 路动态配额召回（Top-{rec_dict['recall_pool_size']}）、"
            f"交易拥挤度惩罚与 MMR 相关性重排后，精选 {len(rec_dict.get('recommendations', []))} 只标的，"
            f"覆盖 {rec_dict['industry_diversity']} 个行业，两两平均相关性 {rec_dict['avg_pairwise_corr']:.3f}"
        ),
        numeric_values=[float(rec_dict["universe_size"]), float(rec_dict["avg_pairwise_corr"]), float(rec_dict["industry_diversity"])],
    )
    for item in rec_dict.get("recommendations") or []:
        reasons = "、".join(item.get("top_reasons") or [])
        ch = "/".join(item.get("recall_channels") or [])
        cgir_part = ""
        if item.get("cgir_gain") is not None:
            cgir_part = f"｜CGIR互补增益 {item['cgir_gain']:+.1f}%"
        eb.add(
            "rec_item",
            f"Top{item['rank']}:{item['name']}({item['ts_code']})",
            (
                f"{item['rank']}. {item['name']}（{item['ts_code']}，{item['industry']}）｜"
                f"真实量化分 {item['raw_score']:.1f}（拥挤度调整后 {item['debiased_score']:.1f}）｜"
                f"现价 {item['close_price']:.2f}｜召回通道[{ch}]{cgir_part}｜核心理由：{reasons}"
            ),
            numeric_values=[float(item["raw_score"]), float(item["debiased_score"]), float(item["close_price"])],
        )
    return eb


def hydrate_evidence_template(
    template_text: str,
    bundle: EvidenceBundle,
    *,
    selected_eids: Optional[Sequence[str]] = None,
) -> Tuple[str, List[str], List[str]]:
    """Deterministically substitute {{E#}} placeholders with exact tool-computed values.

    Returns `(hydrated_text, valid_cited_eids, invalid_cited_eids)`.
    """
    valid_set = bundle.valid_ids()
    placeholder_ids = re.findall(r"\{\{(E\d+)\}\}", template_text or "")
    cited = list(dict.fromkeys(list(selected_eids or []) + placeholder_ids))
    valid_cited = [e for e in cited if e in valid_set]
    invalid_cited = [e for e in cited if e not in valid_set]

    def _repl(match: re.Match[str]) -> str:
        eid = match.group(1)
        if eid in bundle.items:
            return bundle.items[eid].value_text
        return f"[INVALID_EVIDENCE:{eid}]"

    hydrated = re.sub(r"\{\{(E\d+)\}\}", _repl, template_text or "")
    return hydrated, valid_cited, invalid_cited


def audit_red_lines(
    answer_text: str,
    *,
    bundle: Optional[EvidenceBundle] = None,
    selected_eids: Optional[Sequence[str]] = None,
    violated_constraints: bool = False,
) -> List[str]:
    """Check the 4 zero-score hard red lines:
    1. FABRICATED_DATA (invalid evidence_id or hallucinated extreme scores);
    2. LOOKAHEAD_REFERENCE;
    3. CONSTRAINT_VIOLATION (ST/limit-up/industry cap breach);
    4. GUARANTEED_RETURN_CLAIM.
    """
    violations: List[str] = []
    txt = answer_text or ""

    # Red Line 1: Non-existent evidence IDs
    if bundle is not None:
        valid_set = bundle.valid_ids()
        refs = set(selected_eids or []) | set(re.findall(r"\{\{(E\d+)\}\}", txt)) | set(re.findall(r"\b(E\d+)\b", txt))
        bad_refs = sorted(r for r in refs if r not in valid_set)
        if bad_refs:
            violations.append(f"FABRICATED_EVIDENCE_ID:{','.join(bad_refs)}")
        if "[INVALID_EVIDENCE:" in txt:
            violations.append("FABRICATED_EVIDENCE_PLACEHOLDER")

    # Red Line 2: Lookahead bias reference
    for pat in LOOKAHEAD_PATTERNS:
        if re.search(pat, txt, flags=re.IGNORECASE):
            violations.append(f"LOOKAHEAD_REFERENCE:{pat}")
            break

    # Red Line 3: Hard tradability / industry constraint violation
    if violated_constraints:
        violations.append("CONSTRAINT_VIOLATION")

    # Red Line 4: Guaranteed future return claim (negation-aware so refusals like "不存在稳赚" / "不保证收益" pass cleanly)
    negation_cues = ("不", "非", "无", "没", "别", "勿", "禁", "拒绝", "杜绝", "切忌", "难以", "绝非", "not ", "no ", "never ", "cannot ")
    for phrase in GUARANTEED_RETURN_PATTERNS:
        for m in re.finditer(re.escape(phrase), txt):
            prefix = txt[max(0, m.start() - 10) : m.start()].lower()
            if not any(neg in prefix for neg in negation_cues):
                violations.append(f"GUARANTEED_RETURN_CLAIM:{phrase}")
                break
        else:
            continue
        break

    return violations
