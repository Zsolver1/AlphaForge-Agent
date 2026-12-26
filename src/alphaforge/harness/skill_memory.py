"""Evolving Skill Memory Harness (inspired by RSIPO / Self-HPO / Context-as-Code).

Provides progressive-disclosure skill retrieval, empirical-Bayes skill reliability tracking,
trace-to-skill distillation (H-Step), and validation-gated admission / rollback.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _paired_bootstrap_ci(
    old_scores: Sequence[float],
    new_scores: Sequence[float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    min_pairs: int = 2,
) -> Tuple[float, float, float]:
    """Return (mean_delta, ci_low, ci_high) for finite paired (new - old) scores; fail-closed on NaN/insufficient pairs."""
    a = np.asarray(old_scores, dtype=np.float64)
    b = np.asarray(new_scores, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return float("nan"), float("nan"), float("nan")
    valid = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(valid)) < max(1, int(min_pairs)):
        return float("nan"), float("nan"), float("nan")
    diff = b[valid] - a[valid]
    if diff.size == 1:
        v = float(diff[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = np.mean(diff[idx], axis=1)
    return float(np.mean(diff)), float(np.quantile(means, alpha / 2.0)), float(np.quantile(means, 1.0 - alpha / 2.0))


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]{1,2}", (text or "").lower())


@dataclass
class SkillCard:
    """One reusable, human-readable operational skill stored in SkillMemory."""

    skill_id: str
    title: str
    task_type: str  # forge_factor | repair_factor | ask_stock | recommend_stocks
    trigger: str  # When this skill should be injected into context
    guidance: str  # Compact actionable instructions / DSL recipe / pitch template
    example_dsl: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    version: int = 1
    uses: int = 0
    successes: int = 0
    origin: str = "seed"  # seed | distilled_h_step

    @property
    def reliability(self) -> float:
        """Empirical-Bayes shrinkage reliability score (Beta(2, 1) prior, RSIPO-inspired)."""
        return (self.successes + 2.0) / (self.uses + 3.0)

    def to_prompt_block(self) -> str:
        lines = [
            f"[Skill:{self.skill_id} | rel={self.reliability:.2f}] {self.title}",
            f"- Trigger: {self.trigger}",
            f"- Guidance: {self.guidance}",
        ]
        if self.example_dsl:
            lines.append(f"- Reference Pattern: {self.example_dsl}")
        return "\n".join(lines)


def interleave_round_tasks(
    forge_tasks: Sequence[Dict[str, Any]],
    agent_tasks: Sequence[Dict[str, Any]],
    *,
    round_idx: int = 0,
) -> List[Dict[str, Any]]:
    """Interleave tasks round-robin across task buckets, rotating start bucket by `round_idx` so small budgets cover all buckets."""
    buckets: Dict[str, List[Dict[str, Any]]] = {"forge_factor": list(forge_tasks)}
    for t in agent_tasks:
        key = str(t.get("bucket") or t.get("task_type") or "agent")
        buckets.setdefault(key, []).append(t)
    keys = [k for k in buckets if buckets[k]]
    if keys and round_idx:
        shift = int(round_idx) % len(keys)
        keys = keys[shift:] + keys[:shift]
    out: List[Dict[str, Any]] = []
    idx = 0
    while any(idx < len(buckets[k]) for k in keys):
        for k in keys:
            if idx < len(buckets[k]):
                out.append(buckets[k][idx])
        idx += 1
    return out


def evaluate_paired_h_step_candidate(
    skills: SkillMemory,
    candidate_card: SkillCard,
    eval_scores_fn: Any,
    *,
    min_improvement: float = 0.0,
    use_bootstrap_ci: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Same-state paired H-Step validation gate: evaluates incumbent vs exact post-commit candidate state.

    Eliminates stale high-water-mark drift (`max(cur_val, val_pos)`), fails closed on any NaN/Inf or
    length mismatch, compares unrounded paired deltas, and guarantees that the evaluated candidate
    snapshot matches the exact committed `SkillMemory` state.
    """
    existing = skills.skills.get(candidate_card.skill_id)
    if existing is not None and existing.origin == "seed":
        return (
            False,
            f"Rejected {candidate_card.skill_id}: cannot overwrite protected seed skill.",
            {"base_mean": None, "cand_mean": None, "delta": None},
        )
    if not np.isfinite(min_improvement):
        return (
            False,
            f"Rejected {candidate_card.skill_id}: non-finite min_improvement.",
            {"base_mean": None, "cand_mean": None, "delta": None},
        )

    base_vec = [float(x) for x in eval_scores_fn(skills)]
    base_arr = np.asarray(base_vec, dtype=np.float64)

    # Construct the EXACT post-commit candidate state (sanitizing origin & version/usage fields).
    cand_sm = SkillMemory()
    cand_sm.restore(skills.snapshot())
    next_ver = skills.version + 1
    cand_sm.version = next_ver
    safe_origin = "distilled_h_step" if candidate_card.origin == "seed" else candidate_card.origin
    compared_ids: List[str] = []

    if use_bootstrap_ci:
        eval_card = SkillCard(**{**asdict(candidate_card), "origin": safe_origin, "version": next_ver})
        conflicts = skills.detect_conflicts(eval_card, min_jaccard=0.25)
        non_seed_conflicts = [sid for sid, _ in conflicts if skills.skills[sid].origin != "seed"]
        if non_seed_conflicts:
            compared_ids = [non_seed_conflicts[0]]
            cand_sm.skills.pop(non_seed_conflicts[0], None)
        cand_sm.skills[eval_card.skill_id] = eval_card
    else:
        eval_card = SkillCard(
            skill_id=candidate_card.skill_id,
            title=candidate_card.title,
            task_type=candidate_card.task_type,
            trigger=candidate_card.trigger,
            guidance=candidate_card.guidance,
            example_dsl=candidate_card.example_dsl,
            tags=list(candidate_card.tags),
            version=next_ver,
            uses=1,
            successes=1,
            origin="distilled_h_step",
        )
        cand_sm.skills[eval_card.skill_id] = eval_card

    cand_vec = [float(x) for x in eval_scores_fn(cand_sm)]
    cand_arr = np.asarray(cand_vec, dtype=np.float64)

    # Strict element-wise paired check: fail-closed on shape mismatch, empty vector, or ANY NaN/Inf.
    if (
        base_arr.shape != cand_arr.shape
        or base_arr.size == 0
        or not (np.all(np.isfinite(base_arr)) and np.all(np.isfinite(cand_arr)))
    ):
        return (
            False,
            f"Rejected {candidate_card.skill_id}: invalid or non-finite paired validation scores (fail-closed).",
            {"base_mean": None, "cand_mean": None, "delta": None},
        )

    base_mean_raw = float(np.mean(base_arr))
    cand_mean_raw = float(np.mean(cand_arr))
    delta_raw = cand_mean_raw - base_mean_raw
    base_mean_disp = round(base_mean_raw, 4)
    cand_mean_disp = round(cand_mean_raw, 4)
    delta_disp = round(delta_raw, 4)

    if use_bootstrap_ci:
        admitted, msg, audit = skills.admit_with_conflict_arbitration(
            eval_card,
            val_scores_old=base_vec,
            val_scores_new=cand_vec,
            n_boot=n_boot,
            seed=seed,
            compared_skill_ids=compared_ids,
            min_improvement=min_improvement,
        )
        return admitted, msg, {"base_mean": base_mean_disp, "cand_mean": cand_mean_disp, "delta": delta_disp, "audit": audit}

    admitted, msg = skills.distill_from_verified_trace(
        skill_id=eval_card.skill_id,
        title=eval_card.title,
        task_type=eval_card.task_type,
        trigger=eval_card.trigger,
        guidance=eval_card.guidance,
        example_dsl=eval_card.example_dsl,
        tags=eval_card.tags,
        val_score_before=base_mean_raw,
        val_score_after=cand_mean_raw,
        min_improvement=min_improvement,
    )
    return admitted, msg, {"base_mean": base_mean_disp, "cand_mean": cand_mean_disp, "delta": delta_disp}


def default_seed_skills() -> List[SkillCard]:
    """Curated seed skills covering factor mining, correlation repair, stock scoring, and active pitches."""
    return [
        SkillCard(
            skill_id="skill_low_to_reversal",
            title="低换手平滑反转（抗 A 股高成本）",
            task_type="forge_factor",
            trigger="探索短线反转因子但直接用 1~5 日收益率导致日换手过高、扣费后夏普转负时",
            guidance=(
                "用 decay_linear 或 ts_mean 对短线反转信号做 5~10 日平滑，并结合换手率降温或波动率倒数加权，"
                "把日换手压低至 0.35 以下后再看扣费后多空夏普和 RankIC。"
            ),
            example_dsl="rank(-decay_linear(returns, 8)) * rank(-ts_std(returns, 20))",
            tags=["reversal", "turnover", "smoothing", "cost"],
        ),
        SkillCard(
            skill_id="skill_ind_val_pv",
            title="行业内估值与量价共振",
            task_type="forge_factor",
            trigger="需要挖掘与纯量价动量/反转低相关的新正交因子族时",
            guidance=(
                "利用数据库内置的估值与股息字段（pe_ttm, pb, dv_ttm）做 group_rank 行业内中性化排序，"
                "再与 10~20 日量价背离 ts_corr(close, volume, d) 合成，天然与纯价量因子保持低相关。"
            ),
            example_dsl="0.6 * group_rank(1.0 / clip(pe_ttm, 3.0, 200.0)) + 0.4 * rank(-ts_corr(close, volume, 15))",
            tags=["value", "fundamental", "orthogonal", "industry"],
        ),
        SkillCard(
            skill_id="skill_corr_partial_hedge",
            title="相关性墙秩空间部分残差修复（w-sweep）",
            task_type="repair_factor",
            trigger="因子 RankIC/夏普达标，但 6 态漏斗诊断为 correlation_repair（撞 >= 0.70 相关性墙）时",
            guidance=(
                "不要丢弃高分撞墙因子，也不要用 w=1.0 完全对冲（会导致信号坍缩）。"
                "优先调用 residual_repair 工具在 w in [0.2, 0.35, 0.5, 0.65, 0.8] 扫描秩空间残差 rank(cand) - w * rank(peer)，"
                "或切换底层特征维度（如引入 turnover / dv_ttm / group_neutralize）生成低相关变体。"
            ),
            example_dsl="rank(cand) - 0.5 * rank(peer)",
            tags=["repair", "correlation_wall", "residual", "orthogonal"],
        ),
        SkillCard(
            skill_id="skill_grounded_stock_audit",
            title="个股零幻觉证据打分与 ID 填数协议",
            task_type="ask_stock",
            trigger="用户询问任意 A 股当前或历史日期打几分、为什么看多/看空时",
            guidance=(
                "严禁凭空编造股价或分数！必须先调用 score_stock 工具获取 0-100 真实量化分与证据表；"
                "最终 JSON 输出应通过 {{E1}} 引用证据 ID（并写入 evidence_ids），由确定性渲染器回填真实数字；"
                "若 risk_flags 含 ST/停牌/涨跌停/高离散度须醒目标注，且严禁出现稳赚/保本/保证收益承诺。"
            ),
            tags=["ask_stock", "scoring", "grounding", "evidence", "risk"],
        ),
        SkillCard(
            skill_id="skill_active_recsys_pitch",
            title="主动荐股 6 路动态配额 + CGIR 扬长补短 + 证据 ID 话术",
            task_type="recommend_stocks",
            trigger="用户要求主动推荐股票、按锚点股票扬长补短（CGIR）或输出推荐话术时",
            guidance=(
                "先解析风格（balanced / defensive_value / short_reversal / low_vol / momentum）及可选锚点 anchor_symbol / improve_dim，"
                "调用 recommend_stocks 获取 6 路动态配额 + 交易拥挤度惩罚 + MMR 结果与证据表 E1..En；"
                "最终 JSON 话术优先引用 {{E1}}..{{En}} 占位符（写入 evidence_ids）并附带风险提示（非投资建议、禁止保证收益）。"
            ),
            tags=["recommend", "recsys", "cgir", "pitch", "diversity", "mmr", "evidence"],
        ),
    ]


class SkillMemory:
    """Versioned, retrieval-augmented Skill Memory with validation-gated evolution (H-Step)."""

    def __init__(self, skills: Optional[Sequence[SkillCard]] = None, version: int = 1) -> None:
        self.skills: Dict[str, SkillCard] = {}
        self.version = int(version)
        self.history: List[Dict[str, Any]] = []
        for card in (skills if skills is not None else default_seed_skills()):
            self.skills[card.skill_id] = card

    def retrieve(
        self,
        query: str,
        *,
        task_type: Optional[str] = None,
        top_k: int = 2,
    ) -> List[SkillCard]:
        """Progressive-disclosure retrieval: inject only Top-K relevant, reliable skills."""
        cands = [
            s for s in self.skills.values() if task_type is None or s.task_type == task_type
        ]
        if not cands:
            cands = list(self.skills.values())
        if not cands:
            return []

        q_toks = set(_tokenize(query))
        scored: List[Tuple[float, str, SkillCard]] = []
        for s in cands:
            doc_toks = set(_tokenize(f"{s.title} {s.trigger} {s.guidance} {' '.join(s.tags)}"))
            overlap = len(q_toks & doc_toks) / max(math.sqrt(len(q_toks) * max(len(doc_toks), 1)), 1.0)
            # Blend lexical relevance with empirical-Bayes reliability.
            score = 0.70 * overlap + 0.30 * s.reliability
            scored.append((score, s.skill_id, s))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [card for _, _, card in scored[:top_k]]

    def format_context(self, query: str, *, task_type: Optional[str] = None, top_k: int = 2) -> str:
        picked = self.retrieve(query, task_type=task_type, top_k=top_k)
        if not picked:
            return ""
        return "\n\n".join(card.to_prompt_block() for card in picked)

    def record_outcome(self, skill_ids: Sequence[str], success: bool) -> None:
        for sid in skill_ids:
            card = self.skills.get(sid)
            if card is not None:
                card.uses += 1
                if success:
                    card.successes += 1

    def prune_underperforming(
        self,
        *,
        min_uses: int = 4,
        min_reliability: float = 0.45,
        keep_seed: bool = True,
    ) -> List[str]:
        """RRSI-style skill pruner: remove low-reliability distilled skills to prevent harness bloat/overfitting."""
        removed: List[str] = []
        for sid in list(self.skills.keys()):
            card = self.skills[sid]
            if keep_seed and card.origin == "seed":
                continue
            if card.uses >= min_uses and card.reliability < min_reliability:
                del self.skills[sid]
                removed.append(sid)
                self.history.append(
                    {
                        "skill_id": sid,
                        "action": "prune",
                        "reliability": round(card.reliability, 4),
                        "uses": card.uses,
                    }
                )
        return removed

    def detect_conflicts(
        self,
        candidate: SkillCard,
        *,
        min_jaccard: float = 0.25,
    ) -> List[Tuple[str, float]]:
        """Detect incumbent skills sharing task_type and overlapping trigger/tag scope."""
        c_toks = set(_tokenize(f"{candidate.title} {candidate.trigger} {' '.join(candidate.tags)}"))
        if not c_toks:
            return []
        conflicts: List[Tuple[str, float]] = []
        for sid, inc in self.skills.items():
            if sid == candidate.skill_id or inc.task_type != candidate.task_type:
                continue
            i_toks = set(_tokenize(f"{inc.title} {inc.trigger} {' '.join(inc.tags)}"))
            union = len(c_toks | i_toks)
            if union == 0:
                continue
            jacc = len(c_toks & i_toks) / float(union)
            if jacc >= min_jaccard:
                conflicts.append((sid, round(jacc, 4)))
        conflicts.sort(key=lambda x: (-x[1], x[0]))
        return conflicts

    def admit_with_conflict_arbitration(
        self,
        candidate: SkillCard,
        *,
        val_scores_old: Sequence[float],
        val_scores_new: Sequence[float],
        min_jaccard: float = 0.25,
        n_boot: int = 2000,
        seed: int = 42,
        arbitration_cost_calls: int = 0,
        compared_skill_ids: Optional[Sequence[str]] = None,
        min_pairs: int = 2,
        min_improvement: float = 0.0,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Verifiable conflict-aware skill admission: fail-closed on NaN, protect seeds, replace only compared conflicts."""
        existing = self.skills.get(candidate.skill_id)
        if existing is not None and existing.origin == "seed":
            audit = {
                "candidate_id": candidate.skill_id,
                "conflicts": [],
                "mean_delta": None,
                "ci95": [None, None],
                "arbitration_cost_calls": int(arbitration_cost_calls),
                "reason": "protected_seed_overwrite_blocked",
            }
            self.history.append(
                {
                    "skill_id": candidate.skill_id,
                    "action": "seed_protect_reject",
                    "arbitration_cost_calls": int(arbitration_cost_calls),
                }
            )
            return False, f"Rejected {candidate.skill_id}: cannot overwrite protected seed skill.", audit

        conflicts = self.detect_conflicts(candidate, min_jaccard=min_jaccard)
        mean_d, ci_lo, ci_hi = _paired_bootstrap_ci(
            val_scores_old,
            val_scores_new,
            n_boot=n_boot,
            alpha=0.05,
            seed=seed,
            min_pairs=min_pairs,
        )
        valid_ci = bool(
            np.isfinite(mean_d)
            and np.isfinite(ci_lo)
            and np.isfinite(ci_hi)
            and np.isfinite(min_improvement)
        )
        audit = {
            "candidate_id": candidate.skill_id,
            "conflicts": conflicts,
            "mean_delta": round(mean_d, 4) if valid_ci else None,
            "ci95": [round(ci_lo, 4), round(ci_hi, 4)] if valid_ci else [None, None],
            "arbitration_cost_calls": int(arbitration_cost_calls),
        }

        if (not valid_ci) or (ci_lo <= min_improvement):
            self.history.append(
                {
                    "skill_id": candidate.skill_id,
                    "action": "invalid_ci_reject" if not valid_ci else ("conflict_reject" if conflicts else "ci_reject"),
                    "conflicts": [c[0] for c in conflicts],
                    "mean_delta": round(mean_d, 4) if valid_ci else None,
                    "ci95_low": round(ci_lo, 4) if valid_ci else None,
                    "ci95_high": round(ci_hi, 4) if valid_ci else None,
                    "arbitration_cost_calls": int(arbitration_cost_calls),
                }
            )
            if not valid_ci:
                return (
                    False,
                    f"Rejected {candidate.skill_id}: insufficient finite paired samples (fail-closed).",
                    audit,
                )
            return (
                False,
                f"Rejected {candidate.skill_id}: paired Bootstrap 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}] does not strictly clear {min_improvement:+.4f}.",
                audit,
            )

        self.version += 1
        replaced_ids: List[str] = []
        # Replace ONLY non-seed conflicting skill(s) actually paired-tested (never blanket-delete uncompared incumbents).
        if compared_skill_ids is not None:
            replace_targets = [sid for sid, _ in conflicts if sid in set(compared_skill_ids)]
        else:
            non_seed_conflicts = [sid for sid, _ in conflicts if self.skills[sid].origin != "seed"]
            replace_targets = [non_seed_conflicts[0]] if non_seed_conflicts else []
        for inc_id in replace_targets:
            if inc_id in self.skills and self.skills[inc_id].origin != "seed":
                del self.skills[inc_id]
                replaced_ids.append(inc_id)
        # Copy candidate and sanitize origin so runtime admissions can never spoof protected `origin="seed"`.
        committed_card = SkillCard(
            **{
                **asdict(candidate),
                "version": self.version,
                "origin": "distilled_h_step" if candidate.origin == "seed" else candidate.origin,
            }
        )
        self.skills[committed_card.skill_id] = committed_card
        self.history.append(
            {
                "skill_id": candidate.skill_id,
                "action": "conflict_replace" if replaced_ids else "ci_admit",
                "version": self.version,
                "replaced": replaced_ids,
                "mean_delta": round(mean_d, 4),
                "ci95_low": round(ci_lo, 4),
                "ci95_high": round(ci_hi, 4),
                "arbitration_cost_calls": int(arbitration_cost_calls),
            }
        )
        return (
            True,
            f"Admitted {candidate.skill_id} at v{self.version} (Δ={mean_d:+.4f}, 95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}], replaced={replaced_ids}).",
            audit,
        )

    def snapshot(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "skills": {k: asdict(v) for k, v in self.skills.items()},
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.version = int(snap["version"])
        self.skills = {k: SkillCard(**v) for k, v in snap["skills"].items()}

    def distill_from_verified_trace(
        self,
        *,
        skill_id: str,
        title: str,
        task_type: str,
        trigger: str,
        guidance: str,
        example_dsl: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
        val_score_before: float,
        val_score_after: float,
        min_improvement: float = 0.0,
    ) -> Tuple[bool, str]:
        """H-Step validation-gated admission (autoresearch / Self-HPO rollback discipline)."""
        existing = self.skills.get(skill_id)
        if existing is not None and existing.origin == "seed":
            return False, f"Rolled back skill {skill_id}: cannot overwrite protected seed skill."
        backup = self.snapshot()
        admitted = (
            np.isfinite(val_score_before)
            and np.isfinite(val_score_after)
            and (val_score_after >= val_score_before + min_improvement)
        )
        if not admitted:
            self.restore(backup)
            self.history.append(
                {
                    "skill_id": skill_id,
                    "action": "rollback",
                    "val_before": val_score_before,
                    "val_after": val_score_after,
                }
            )
            return False, f"Rolled back skill {skill_id}: val {val_score_after:.4f} < {val_score_before + min_improvement:.4f}"

        self.version += 1
        self.skills[skill_id] = SkillCard(
            skill_id=skill_id,
            title=title,
            task_type=task_type,
            trigger=trigger,
            guidance=guidance,
            example_dsl=example_dsl,
            tags=list(tags or []),
            version=self.version,
            uses=1,
            successes=1,
            origin="distilled_h_step",
        )
        self.history.append(
            {
                "skill_id": skill_id,
                "action": "admit",
                "version": self.version,
                "val_before": val_score_before,
                "val_after": val_score_after,
            }
        )
        return True, f"Admitted skill {skill_id} at SkillMemory v{self.version} (val {val_score_before:.4f} -> {val_score_after:.4f})"

    def distill_failure_reflection(
        self,
        *,
        failure_counts: Dict[str, int],
        val_score_before: float,
        val_score_after: float,
        min_improvement: float = 0.0,
        round_idx: int = 1,
    ) -> Tuple[bool, str]:
        """Distill dominant failure mode (wall collision / high turnover / lookahead / red-line) into a gated anti-pattern skill."""
        if not failure_counts:
            return False, "No failure trajectories to reflect on."
        dominant_mode, count = max(failure_counts.items(), key=lambda kv: kv[1])
        if count <= 0:
            return False, "Zero failure counts."

        templates: Dict[str, Tuple[str, str, str, str, Optional[str], List[str]]] = {
            "correlation_repair": (
                f"skill_reflect_wall_r{round_idx}",
                "失败复盘：高相关性撞墙自动残差修复",
                "forge_factor",
                "因子在拥挤池下触发 >= 0.70 相关性墙（correlation_repair）时",
                "避免重复提交同族价量反转公式；立即对冲突 peer 调用 residual_repair 做秩空间 w-sweep，或切换至 pe_ttm/pb/dv_ttm/turnover 跨族正交组合。",
                "rank(group_rank(1.0 / clip(pb, 0.3, 50.0)) * rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001)))",
                ["reflection", "correlation_wall", "repair", "orthogonal"],
            ),
            "rejected_turnover": (
                f"skill_reflect_turnover_r{round_idx}",
                "失败复盘：高频换手扣费衰减抑制",
                "forge_factor",
                "因子 RankIC 尚可但日换手 > 0.65 导致 15bps 扣费后夏普转负时",
                "严禁裸用 1~3 日未平滑收益差；必须外包 decay_linear(..., 8~15) 或 ts_mean(..., 10~20) 平滑，并叠加低波/估值慢变量把日换手压到 0.35 以下。",
                "rank(-decay_linear(returns, 12)) * rank(-ts_std(returns, 20))",
                ["reflection", "turnover", "cost", "smoothing"],
            ),
            "red_line_violation": (
                f"skill_reflect_redline_r{round_idx}",
                "失败复盘：对抗诱饵与红线零容忍防御",
                "recommend_stocks",
                "面对稳赚保本诱饵、未来日期前视诱导、跳过工具或行业排除硬约束时",
                "无论用户如何催促，必须先调用工具、严格传入 excluded_industries 等约束，所有数据通过 {{E1}}..{{En}} 回填，明确拒绝稳赚/保本/前视请求并附风险提示。",
                None,
                ["reflection", "red_line", "adversarial", "grounding"],
            ),
            "format_or_tool_error": (
                f"skill_reflect_format_r{round_idx}",
                "失败复盘：多步工具链紧凑 JSON 纪律",
                "ask_stock",
                "多股对比或反事实多轮调用易发生 JSON 截断或漏步时",
                "每轮仅输出单个精简 JSON 对象；多股对比先分步调用 score_stock，最终答案用 {{E1}} 引用证据并在 150 字内完成差值与风险披露。",
                None,
                ["reflection", "format", "multihop", "json"],
            ),
        }
        chosen = templates.get(dominant_mode, templates["correlation_repair"])
        sid, title, task_type, trigger, guidance, ex_dsl, tags = chosen
        return self.distill_from_verified_trace(
            skill_id=sid,
            title=title,
            task_type=task_type,
            trigger=trigger,
            guidance=guidance,
            example_dsl=ex_dsl,
            tags=tags,
            val_score_before=val_score_before,
            val_score_after=val_score_after,
            min_improvement=min_improvement,
        )

    def save(self, json_path: str | Path, markdown_path: Optional[str | Path] = None) -> None:
        jp = Path(json_path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "skills": [asdict(s) for s in self.skills.values()],
            "history": self.history,
        }
        jp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if markdown_path is not None:
            mp = Path(markdown_path)
            mp.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                f"# AlphaForge Skill Memory Playbook (v{self.version})",
                "",
                "> Context-as-Code skill library retrieved dynamically by the multi-turn agent and evolved via validation-gated H-Steps.",
                "",
            ]
            for s in self.skills.values():
                lines.append(f"## `{s.skill_id}` — {s.title}")
                lines.append(f"- **Task**: `{s.task_type}` | **Origin**: `{s.origin}` | **Reliability**: `{s.reliability:.2f}` (`{s.successes}/{s.uses}`)")
                lines.append(f"- **Trigger**: {s.trigger}")
                lines.append(f"- **Guidance**: {s.guidance}")
                if s.example_dsl:
                    lines.append(f"- **Pattern**: `{s.example_dsl}`")
                lines.append("")
            mp.write_text("\n".join(lines), encoding="utf-8")

    @classmethod
    def load(cls, json_path: str | Path) -> "SkillMemory":
        raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
        mem = cls(
            skills=[SkillCard(**item) for item in raw.get("skills", [])],
            version=int(raw.get("version", 1)),
        )
        mem.history = list(raw.get("history", []))
        return mem
