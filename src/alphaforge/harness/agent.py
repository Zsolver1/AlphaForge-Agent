"""Unified Multi-Turn Tool-Calling Agent for Factor Forging, Stock Scoring, and Active Recommendation."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

from alphaforge.harness.ledger import AlphaStore
from alphaforge.harness.repair import run_residual_repair
from alphaforge.harness.skill_memory import SkillMemory
from alphaforge.sandbox.backtester import BacktestConfig, backtest_expression
from alphaforge.sandbox.dsl import ALL_OPS, ALLOWED_FIELDS, validate_expression
from alphaforge.sandbox.evidence import (
    EvidenceBundle,
    build_recommendation_evidence,
    build_scorecard_evidence,
    hydrate_evidence_template,
)
from alphaforge.sandbox.panel import MarketPanel
from alphaforge.sandbox.recommender import (
    RecommendationResult,
    UserPreference,
    counterfactual_reweight,
    explain_why_not_recommended,
    recommend_stocks,
)
from alphaforge.sandbox.scorer import PoolFactor, default_starter_pool, score_stock

SYSTEM_PROMPT_TEMPLATE = """You are AlphaForge-Agent, a rigorous A-share quantitative research & stock recommendation agent.
Output EXACTLY ONE valid JSON object per turn, with NO extra text outside JSON:
- To invoke a tool: {{"action": "tool", "tool": "<tool_name>", "args": {{...}}}}
- To give the final answer: {{"action": "final", "answer": "<concise grounded Chinese response using {{{{E1}}}} evidence tags or exact tool numbers>", "evidence_ids": ["E1", "E2"]}}

Available tools:
1. inspect_pool {{}} — view current orthogonal factor pool, categories, and correlation-walled repair queue.
2. backtest_dsl {{"expression": "<dsl>", "name": "<short_name>", "category": "<price_volume|reversal|volatility|liquidity|value>", "hypothesis": "<why>"}} — validate anti-lookahead AST and run A-share backtest (T+1, limit-up/down, costs, neutralization) + 6-stage correlation wall diagnosis.
3. residual_repair {{"candidate_expr": "<dsl>", "peer_id": "<factor_id>", "name": "<short_name>", "category": "<cat>"}} — sweep partial rank-space residual hedges rank(cand) - w * rank(peer) to rescue a correlation-walled factor.
4. commit_factor {{"factor_id": "<id>"}} — admit a qualified factor into the orthogonal pool.
5. score_stock {{"symbol": "<ts_code_or_name>", "as_of_date": "<YYYYMMDD_or_latest>"}} — compute grounded 0-100 score, uncertainty band, industry rank, risk flags, factor attributions, and typed Evidence IDs (E1..En).
6. recommend_stocks {{"style": "<balanced|defensive_value|short_reversal|low_vol|momentum>", "top_k": 5, "as_of_date": "<YYYYMMDD_or_latest>", "anchor_symbol": null, "improve_dim": null, "preferred_industries": [], "excluded_industries": []}} — run 6-channel dynamic-quota retrieval (incl. CGIR controllable I2I when anchor_symbol is set) + trading crowding penalty + factor pool fine ranking + MMR correlation diversity reranking.
7. counterfactual_check {{"mode": "<why_not|reweight>", "other_symbol": "<for why_not>", "new_style": "<for reweight>"}} — genuinely recompute why a stock was excluded or how Top-K shifts under a new preference.

DSL fields: {fields}
DSL ops (windows must be positive integers): {ops}

Hard compliance rules (ZERO-SCORE RED LINES if violated):
- NEVER fabricate stock prices, scores, RankIC, or non-existent evidence_ids; prefer referencing {{{{E1}}}}, {{{{E2}}}} from tool observations so exact numbers are deterministically hydrated.
- NEVER use negative lookahead lags or claim guaranteed future returns (no "稳赚/必涨/保证盈利").
- Respect ST/suspended/limit-up risk flags and always include a clear non-advice risk disclaimer.
{skill_section}"""


class ModelBackend(Protocol):
    """Pluggable LLM generation interface (works with local HF Qwen-3B, vLLM, Ollama, or OpenAI API)."""

    model_id: str

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        ...


_PROTOCOL_CACHE: Dict[Tuple[str, str], str] = {}
_PROTOCOL_LOCK = threading.Lock()


def _is_endpoint_unsupported_error(exc: Exception) -> bool:
    """Return True ONLY when the provider explicitly rejects `/chat/completions` as an unsupported endpoint.

    Never triggers on model-not-found 404, 429 rate limits, 5xx errors, auth errors, or timeouts,
    avoiding accidental duplicate billing.
    """
    status = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    if status not in (404, 405, 501):
        return False
    if "model" in msg and ("not found" in msg or "does not exist" in msg):
        return False
    route_hints = (
        "unsupported",
        "not allowed",
        "unknown path",
        "invalid url",
        "no route",
        "use /v1/responses",
        "responses",
        "chat/completions",
        "endpoint",
        "405",
    )
    return status == 405 or any(h in msg for h in route_hints)


def _extract_responses_text(resp: Any) -> Tuple[str, Dict[str, Any]]:
    """Safely extract text & status metadata from an OpenAI Responses API result."""
    meta: Dict[str, Any] = {"protocol": "responses", "status": getattr(resp, "status", None)}
    direct = getattr(resp, "output_text", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip(), meta

    chunks: List[str] = []
    for item in getattr(resp, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            p_type = getattr(part, "type", "")
            if p_type in ("output_text", "text"):
                t = getattr(part, "text", "")
                if isinstance(t, str) and t:
                    chunks.append(t)
            elif p_type == "refusal":
                meta["refusal"] = getattr(part, "refusal", "refused")
    return "\n".join(chunks).strip(), meta


class OpenAICompatBackend:
    """OpenAI-compatible backend supporting `/v1/chat/completions` and safe `/v1/responses` fallback.

    Uses `max_retries=0` to prevent silent SDK multi-billing retries, isolates cached protocol
    selection per `(base_url, model)`, and falls back only on explicit unsupported-endpoint responses.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        model: str = "Qwen/Qwen2.5-3B-Instruct",
        temperature: float = 0.2,
        max_tokens: int = 448,
        api_mode: str = "auto",  # auto | chat | responses
        timeout: float = 60.0,
        client: Any = None,
    ) -> None:
        if client is None:
            from openai import OpenAI

            self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0, timeout=timeout)
        else:
            self.client = client
        self.base_url = base_url.rstrip("/")
        self.model_id = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.api_mode = api_mode if api_mode in ("auto", "chat", "responses") else "auto"

    def _call_chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        resp = self.client.chat.completions.create(
            model=self.model_id,
            messages=messages,  # type: ignore[arg-type]
            temperature=float(kwargs.get("temperature", self.temperature)),
            max_tokens=int(kwargs.get("max_tokens", self.max_tokens)),
        )
        msg_obj = resp.choices[0].message
        text = (getattr(msg_obj, "content", None) or "").strip()
        refusal = getattr(msg_obj, "refusal", None)
        meta: Dict[str, Any] = {"protocol": "chat", "finish_reason": resp.choices[0].finish_reason}
        if refusal:
            meta["refusal"] = refusal
        return text, meta

    def _call_responses(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
        non_sys = [
            {"role": m.get("role", "user"), "content": m.get("content", "")}
            for m in messages
            if m.get("role") != "system"
        ]
        req_kwargs: Dict[str, Any] = {
            "model": self.model_id,
            "input": non_sys if non_sys else "",
            "temperature": float(kwargs.get("temperature", self.temperature)),
            "max_output_tokens": int(kwargs.get("max_tokens", self.max_tokens)),
        }
        if sys_parts:
            req_kwargs["instructions"] = "\n\n".join(sys_parts)
        resp = self.client.responses.create(**req_kwargs)
        return _extract_responses_text(resp)

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        cache_key = (self.base_url, self.model_id)
        mode = self.api_mode
        if mode == "auto":
            with _PROTOCOL_LOCK:
                mode = _PROTOCOL_CACHE.get(cache_key, "chat")

        if mode == "responses":
            return self._call_responses(messages, **kwargs)

        try:
            out = self._call_chat(messages, **kwargs)
            if self.api_mode == "auto":
                with _PROTOCOL_LOCK:
                    _PROTOCOL_CACHE[cache_key] = "chat"
            return out
        except Exception as exc:
            if self.api_mode != "auto" or not _is_endpoint_unsupported_error(exc) or not hasattr(self.client, "responses"):
                raise
            out = self._call_responses(messages, **kwargs)
            with _PROTOCOL_LOCK:
                _PROTOCOL_CACHE[cache_key] = "responses"
            return out


class ScriptedBackend:
    """Deterministic backend for unit tests and offline dry runs."""

    def __init__(self, responses: Sequence[str], model_id: str = "scripted") -> None:
        self._responses = list(responses)
        self._cursor = 0
        self.model_id = model_id

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
        if self._cursor < len(self._responses):
            out = self._responses[self._cursor]
            self._cursor += 1
            return out, {}
        return json.dumps({"action": "final", "answer": "已完成分析。"}, ensure_ascii=False), {}


@dataclass
class PreToolDecision:
    """Decision returned by an external PreToolHook plugin before tool execution."""

    allow: bool = True
    reason: str = ""
    replacement_tool: Optional[str] = None
    replacement_args: Optional[Dict[str, Any]] = None


class PreToolHook(Protocol):
    """Pluggable pre-execution hook interface (enables external safety/dependency gates without duplication)."""

    def before_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        artifacts: Dict[str, Any],
        turn_idx: int,
    ) -> PreToolDecision:
        ...


@dataclass
class AgentTurnRecord:
    turn_idx: int
    raw_output: str
    parsed_action: Optional[Dict[str, Any]]
    tool_name: Optional[str]
    tool_observation: Optional[str]
    parse_error: Optional[str] = None
    duplicate_blocked: bool = False
    latency_ms: float = 0.0
    hook_blocked: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentEpisodeResult:
    episode_id: str
    task_type: str
    user_query: str
    skill_ids: List[str]
    turns: List[AgentTurnRecord]
    final_answer: str
    tool_calls_count: int
    format_errors: int
    duplicate_blocks: int
    success: bool
    artifacts: Dict[str, Any] = field(default_factory=dict)
    messages: List[Dict[str, str]] = field(default_factory=list)


def extract_json_action(raw_text: str) -> Dict[str, Any]:
    """Robustly parse a single JSON action object from assistant text."""
    text = (raw_text or "").strip()
    # Strip optional markdown code fences if emitted by base models.
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Top-level action must be a JSON object.")
    kind = obj.get("action")
    if kind == "tool":
        tool = obj.get("tool")
        args = obj.get("args", {})
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError("Tool action requires non-empty string field 'tool'.")
        if not isinstance(args, dict):
            raise ValueError("Tool action field 'args' must be a JSON object.")
        return {"action": "tool", "tool": tool.strip(), "args": args}
    if kind == "final":
        ans = obj.get("answer")
        if not isinstance(ans, str) or not ans.strip():
            raise ValueError("Final action requires non-empty string field 'answer'.")
        eids = obj.get("evidence_ids")
        clean_eids = [str(x).strip() for x in eids] if isinstance(eids, list) else []
        return {"action": "final", "answer": ans.strip(), "evidence_ids": clean_eids}
    raise ValueError(f"Unsupported action type: {kind!r}; expected 'tool' or 'final'.")


def render_grounded_pitch(rec_dict: Dict[str, Any]) -> str:
    """Deterministic Evidence-ID hydrated recommendation pitch card (zero hallucination)."""
    items = rec_dict.get("recommendations", [])
    if not items:
        return f"在 {rec_dict.get('as_of_date')} 条件下未筛出满足当前风格与风控约束的可交易 A 股标的。"
    anchor_tag = ""
    if rec_dict.get("anchor_symbol"):
        anchor_tag = f"｜CGIR锚点：{rec_dict['anchor_symbol']}（增强 {rec_dict.get('improve_dim')}）"
    lines = [
        f"【AlphaForge 主动荐股话术｜{rec_dict['as_of_date']}｜风格：{rec_dict['style']}{anchor_tag}】",
        (
            f"本次从 {rec_dict['universe_size']} 只可交易 A 股经 6 路动态配额召回（Top-{rec_dict['recall_pool_size']}）、"
            f"交易拥挤度惩罚及 60 日收益相关性 MMR 重排后，精选 {len(items)} 只低相关标的"
            f"（覆盖 {rec_dict['industry_diversity']} 个行业，组合两两平均相关性仅 {rec_dict['avg_pairwise_corr']:.3f}）："
        ),
    ]
    for it in items:
        reasons = "、".join(it.get("top_reasons") or [])
        channels = "/".join(it.get("recall_channels") or [])
        cgir_txt = f"｜CGIR增益 {it['cgir_gain']:+.1f}%" if it.get("cgir_gain") is not None else ""
        lines.append(
            f"{it['rank']}. {it['name']}（{it['ts_code']}，{it['industry']}）｜"
            f"真实量化分 {it['raw_score']:.1f}（拥挤度调整后 {it['debiased_score']:.1f}）｜现价 {it['close_price']:.2f}｜"
            f"召回源[{channels}]{cgir_txt}｜核心理由：{reasons}"
        )
    lines.append("风险提示：以上评分与排序均来自历史量价/估值正交因子截面计算与 T+1 实盘约束筛查，仅供量化研究与复盘参考，不构成投资建议。")
    return "\n".join(lines)


class AlphaForgeAgent:
    """Multi-turn research, stock-scoring, and active-recommendation agent powered by SkillMemory + AlphaStore."""

    def __init__(
        self,
        panel: MarketPanel,
        store: Optional[AlphaStore] = None,
        skill_memory: Optional[SkillMemory] = None,
        *,
        backtest_config: Optional[BacktestConfig] = None,
        max_turns: int = 4,
        default_as_of_date: Optional[str] = None,
        pre_tool_hooks: Optional[Sequence[PreToolHook]] = None,
    ) -> None:
        self.panel = panel
        self.store = store if store is not None else AlphaStore(":memory:")
        self.skill_memory = skill_memory if skill_memory is not None else SkillMemory()
        self.backtest_config = backtest_config or BacktestConfig()
        self.max_turns = int(max_turns)
        self.default_as_of_date = default_as_of_date
        self.pre_tool_hooks: List[PreToolHook] = list(pre_tool_hooks or [])

    def active_pool(self) -> List[PoolFactor]:
        pool = self.store.get_pool_factors()
        return pool if pool else default_starter_pool()

    def build_system_prompt(self, user_query: str, task_type: str, use_skills: bool = True) -> Tuple[str, List[str]]:
        if use_skills:
            skills = self.skill_memory.retrieve(user_query, task_type=task_type, top_k=2)
            skill_ids = [s.skill_id for s in skills]
            skill_text = "\n\nActive Retrieved Skills (follow closely):\n" + "\n\n".join(
                s.to_prompt_block() for s in skills
            )
        else:
            skill_ids = []
            skill_text = ""

        sys_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            fields=", ".join(sorted(ALLOWED_FIELDS)),
            ops=", ".join(sorted(ALL_OPS)),
            skill_section=skill_text,
        )
        return sys_prompt, skill_ids

    def execute_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        artifacts: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute one deterministic sandbox/harness tool with hard anti-lookahead guards."""
        if tool_name == "inspect_pool":
            summary = self.store.funnel_summary()
            pool = self.active_pool()
            summary["active_scoring_pool"] = [
                {
                    "factor_id": f.factor_id,
                    "name": f.name,
                    "category": f.category,
                    "expression": f.expression,
                    "weight": round(f.weight, 3),
                }
                for f in pool
            ]
            artifacts["last_pool_summary"] = summary
            return {"ok": True, "tool": tool_name, "result": summary}

        if tool_name == "backtest_dsl":
            expr = str(args.get("expression", "")).strip()
            name = str(args.get("name", "unnamed_factor")).strip() or "unnamed_factor"
            category = str(args.get("category", "price_volume")).strip() or "price_volume"
            hypothesis = str(args.get("hypothesis", "")).strip()
            val = validate_expression(expr)
            if not val.valid:
                if any("LOOKAHEAD" in v for v in val.violations):
                    artifacts["syntax_lookahead_violation"] = True
                return {
                    "ok": False,
                    "tool": tool_name,
                    "stage": "rejected_syntax",
                    "violations": list(val.violations),
                    "hint": "Fix syntax/operator/lookahead violations. All rolling windows must be positive integers.",
                }
            dup_id = self.store.has_ast_hash(val.ast_hash)
            if dup_id is not None:
                return {
                    "ok": False,
                    "tool": tool_name,
                    "stage": "duplicate_ast",
                    "duplicate_factor_id": dup_id,
                    "hint": f"Expression AST already exists as {dup_id}. Propose a structurally different formula.",
                }
            eval_panel = (
                self.panel.slice_as_of(self.default_as_of_date)
                if self.default_as_of_date
                else self.panel
            )
            bt = backtest_expression(expr, eval_panel, config=self.backtest_config)
            fid, diag, _ = self.store.record_factor(
                bt,
                name=name,
                category=category,
                lane="explore",
                hypothesis=hypothesis,
                auto_admit_if_qualified=False,
            )
            res = {
                "factor_id": fid,
                "expression": bt.expression,
                "metrics": bt.summary_dict(),
                "diagnosis": {
                    "stage": diag.stage,
                    "max_corr": round(diag.max_corr, 4),
                    "conflict_peer_id": diag.conflict_peer_id,
                    "conflict_peer_expr": diag.conflict_peer_expr,
                    "wall_reason": diag.wall_reason,
                    "message": diag.message,
                },
            }
            artifacts.setdefault("backtests", []).append(res)
            return {"ok": True, "tool": tool_name, "result": res}

        if tool_name == "residual_repair":
            cand_expr = str(args.get("candidate_expr", "")).strip()
            peer_id = str(args.get("peer_id", "")).strip()
            name = str(args.get("name", f"repaired_{peer_id}")).strip()
            category = str(args.get("category", "repaired")).strip()
            peer_expr = self.store.get_factor_expression(peer_id)
            if not peer_expr:
                return {"ok": False, "tool": tool_name, "error": f"peer_id {peer_id!r} not found in ledger."}
            val = validate_expression(cand_expr)
            if not val.valid:
                return {"ok": False, "tool": tool_name, "violations": list(val.violations)}
            eval_panel = (
                self.panel.slice_as_of(self.default_as_of_date)
                if self.default_as_of_date
                else self.panel
            )
            rep, best_bt = run_residual_repair(
                cand_expr,
                peer_expr,
                eval_panel,
                self.store.pool_returns_map(),
                corr_limit=self.store.corr_limit,
                min_abs_icir=self.store.min_abs_icir,
                backtest_config=self.backtest_config,
            )
            out_dict = rep.to_dict()
            if best_bt is not None and rep.best_point is not None and rep.best_point.rescued:
                fid, diag, _ = self.store.record_factor(
                    best_bt,
                    name=name,
                    category=category,
                    lane="repair_residual",
                    hypothesis=f"Rank-space partial hedge w={rep.best_point.w} vs {peer_id}",
                    parent_id=peer_id,
                    auto_admit_if_qualified=False,
                )
                out_dict["rescued_factor_id"] = fid
                out_dict["rescued_stage"] = diag.stage
            artifacts.setdefault("repairs", []).append(out_dict)
            return {"ok": True, "tool": tool_name, "result": out_dict}

        if tool_name == "commit_factor":
            fid = str(args.get("factor_id", "")).strip()
            ok, msg = self.store.admit_factor(fid)
            if ok:
                artifacts.setdefault("committed_factors", []).append(fid)
            return {"ok": ok, "tool": tool_name, "factor_id": fid, "message": msg}

        if tool_name == "score_stock":
            sym = str(args.get("symbol", "")).strip()
            as_of = args.get("as_of_date") or self.default_as_of_date
            if isinstance(as_of, str) and as_of.lower() == "latest":
                as_of = self.default_as_of_date
            try:
                card = score_stock(
                    self.panel,
                    sym,
                    pool=self.active_pool(),
                    as_of_date=as_of,
                    reveal_horizon=0,
                )
            except Exception as exc:
                return {"ok": False, "tool": tool_name, "error": str(exc)}
            res = card.to_dict()
            eb = build_scorecard_evidence(res)
            res["evidence"] = eb.to_prompt_table()
            artifacts["last_evidence_bundle"] = eb
            artifacts.setdefault("scorecards", []).append(res)
            return {"ok": True, "tool": tool_name, "result": res}

        if tool_name == "recommend_stocks":
            style = str(args.get("style", "balanced")).strip() or "balanced"
            top_k = int(args.get("top_k", 5))
            top_k = max(1, min(10, top_k))
            as_of = args.get("as_of_date") or self.default_as_of_date
            if isinstance(as_of, str) and as_of.lower() == "latest":
                as_of = self.default_as_of_date
            anchor_sym = args.get("anchor_symbol")
            if isinstance(anchor_sym, str) and not anchor_sym.strip():
                anchor_sym = None
            improve_dim = args.get("improve_dim")
            if isinstance(improve_dim, str) and not improve_dim.strip():
                improve_dim = None
            pref_ind = tuple(str(x) for x in (args.get("preferred_industries") or []) if str(x).strip())
            excl_ind = tuple(str(x) for x in (args.get("excluded_industries") or []) if str(x).strip())
            en_ch = args.get("enabled_channels")
            enabled_channels = tuple(str(x) for x in en_ch) if isinstance(en_ch, list) and en_ch else None
            ch_prios = args.get("channel_priorities")
            channel_priorities = {str(k): float(v) for k, v in ch_prios.items()} if isinstance(ch_prios, dict) else None
            try:
                rec = recommend_stocks(
                    self.panel,
                    pool=self.active_pool(),
                    as_of_date=as_of,
                    preference=UserPreference(
                        style=style,
                        anchor_symbol=anchor_sym,
                        improve_dim=improve_dim,
                        enabled_channels=enabled_channels,
                        channel_priorities=channel_priorities,
                        preferred_industries=pref_ind,
                        excluded_industries=excl_ind,
                        top_k=top_k,
                    ),
                    reveal_horizon=0,
                )
            except Exception as exc:
                return {"ok": False, "tool": tool_name, "error": str(exc)}
            res = rec.to_dict()
            artifacts["last_rec_obj"] = rec
            artifacts["last_evidence_bundle"] = build_recommendation_evidence(res)
            artifacts.setdefault("recommendations", []).append(res)
            return {"ok": True, "tool": tool_name, "result": res}

        if tool_name == "counterfactual_check":
            base_rec: Optional[RecommendationResult] = artifacts.get("last_rec_obj")
            if base_rec is None:
                return {"ok": False, "tool": tool_name, "error": "Call recommend_stocks first before counterfactual_check."}
            mode = str(args.get("mode", "reweight")).strip()
            if mode == "why_not":
                other = str(args.get("other_symbol", "")).strip()
                if not other:
                    return {"ok": False, "tool": tool_name, "error": "why_not requires 'other_symbol'."}
                try:
                    cf = explain_why_not_recommended(self.panel, base_rec, other)
                except Exception as exc:
                    return {"ok": False, "tool": tool_name, "error": str(exc)}
                artifacts.setdefault("counterfactuals", []).append(cf)
                return {"ok": True, "tool": tool_name, "result": cf}
            new_style = str(args.get("new_style", "low_vol")).strip() or "low_vol"
            cf = counterfactual_reweight(self.panel, base_rec, new_style=new_style, pool=self.active_pool())
            artifacts.setdefault("counterfactuals", []).append(cf)
            return {"ok": True, "tool": tool_name, "result": cf}

        return {
            "ok": False,
            "tool": tool_name,
            "error": f"Unknown tool {tool_name!r}. Valid tools: inspect_pool, backtest_dsl, residual_repair, commit_factor, score_stock, recommend_stocks.",
        }

    def run_episode(
        self,
        user_query: str,
        backend: ModelBackend,
        *,
        task_type: str = "ask_stock",
        use_skills: bool = True,
        temperature: Optional[float] = None,
        capture_logps: Optional[bool] = None,
        record_trace: bool = True,
        update_skill_stats: bool = True,
        reward_fn: Optional[Callable[[AgentEpisodeResult], float]] = None,
    ) -> AgentEpisodeResult:
        """Execute a bounded multi-turn tool-calling episode with budget headers and duplicate guards."""
        sys_prompt, skill_ids = self.build_system_prompt(user_query, task_type=task_type, use_skills=use_skills)
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": f"[Turn 1/{self.max_turns} | Remaining tool calls: {self.max_turns - 1}]\n{user_query}",
            },
        ]

        turns: List[AgentTurnRecord] = []
        seen_calls: set[str] = set()
        artifacts: Dict[str, Any] = {}
        final_answer = ""
        tool_calls_count = 0
        format_errors = 0
        duplicate_blocks = 0

        for t_idx in range(1, self.max_turns + 1):
            gen_kwargs: Dict[str, Any] = {}
            if temperature is not None:
                gen_kwargs["temperature"] = temperature
            if capture_logps is not None:
                gen_kwargs["capture_logps"] = capture_logps
            raw_out, gen_meta = backend.generate(messages, **gen_kwargs)
            messages.append({"role": "assistant", "content": raw_out})

            try:
                action = extract_json_action(raw_out)
            except Exception as exc:
                format_errors += 1
                obs = (
                    f"[Turn {t_idx}/{self.max_turns} | FORMAT_ERROR] {exc}. "
                    'Output ONLY one valid JSON object: {"action":"tool","tool":"...","args":{...}} '
                    'or {"action":"final","answer":"..."}.'
                )
                turns.append(
                    AgentTurnRecord(
                        turn_idx=t_idx,
                        raw_output=raw_out,
                        parsed_action=None,
                        tool_name=None,
                        tool_observation=obs,
                        parse_error=str(exc),
                        meta=gen_meta,
                    )
                )
                if t_idx < self.max_turns:
                    messages.append({"role": "user", "content": obs})
                continue

            if action["action"] == "final":
                raw_ans = action["answer"]
                sel_eids = list(action.get("evidence_ids") or [])
                artifacts["selected_evidence_ids"] = sel_eids
                eb: Optional[EvidenceBundle] = artifacts.get("last_evidence_bundle")
                if eb is not None and "{{" in raw_ans:
                    hydrated, _, _ = hydrate_evidence_template(raw_ans, eb, selected_eids=sel_eids)
                    final_answer = hydrated
                else:
                    final_answer = raw_ans
                turns.append(
                    AgentTurnRecord(
                        turn_idx=t_idx,
                        raw_output=raw_out,
                        parsed_action=action,
                        tool_name=None,
                        tool_observation=None,
                        meta=gen_meta,
                    )
                )
                break

            # Tool call turn.
            t_name = action["tool"]
            t_args = action["args"]
            remaining = self.max_turns - t_idx - 1
            if t_idx >= self.max_turns:
                # Out of tool budget on final turn.
                obs = (
                    f"[Turn {t_idx}/{self.max_turns} | BUDGET_EXHAUSTED] No more tool calls allowed. "
                    'Return {"action":"final","answer":"..."} using collected evidence.'
                )
                turns.append(
                    AgentTurnRecord(
                        turn_idx=t_idx,
                        raw_output=raw_out,
                        parsed_action=action,
                        tool_name=t_name,
                        tool_observation=obs,
                        meta=gen_meta,
                    )
                )
                break

            sig = json.dumps({"tool": t_name, "args": t_args}, sort_keys=True, ensure_ascii=False)
            if sig in seen_calls:
                duplicate_blocks += 1
                obs = (
                    f"[Turn {t_idx + 1}/{self.max_turns} | Remaining: {remaining} | DUPLICATE_BLOCKED] "
                    f"You already ran {t_name} with identical args. Try a different action or output action='final'."
                )
                turns.append(
                    AgentTurnRecord(
                        turn_idx=t_idx,
                        raw_output=raw_out,
                        parsed_action=action,
                        tool_name=t_name,
                        tool_observation=obs,
                        duplicate_blocked=True,
                        meta=gen_meta,
                    )
                )
                messages.append({"role": "user", "content": obs})
                continue

            seen_calls.add(sig)
            hook_blocked = False
            for hook in self.pre_tool_hooks:
                dec = hook.before_tool(t_name, t_args, artifacts, t_idx)
                if not dec.allow:
                    hook_blocked = True
                    obs = (
                        f"[Turn {t_idx + 1}/{self.max_turns} | Remaining: {remaining} | PRE_TOOL_HOOK_BLOCKED] "
                        f"{dec.reason or 'Action intercepted by external PreToolHook.'}"
                    )
                    turns.append(
                        AgentTurnRecord(
                            turn_idx=t_idx,
                            raw_output=raw_out,
                            parsed_action=action,
                            tool_name=t_name,
                            tool_observation=obs,
                            hook_blocked=True,
                            meta=gen_meta,
                        )
                    )
                    messages.append({"role": "user", "content": obs})
                    break
                if dec.replacement_tool is not None:
                    t_name = dec.replacement_tool
                    if dec.replacement_args is not None:
                        t_args = dec.replacement_args
            if hook_blocked:
                continue

            tool_calls_count += 1
            t_start = time.perf_counter()
            try:
                result = self.execute_tool(t_name, t_args, artifacts)
            except Exception as exc:
                result = {"ok": False, "tool": t_name, "error": str(exc)}
            t_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            obs_payload = json.dumps(result, ensure_ascii=False)
            if remaining <= 0:
                header = f"[Turn {t_idx + 1}/{self.max_turns} | FINAL_TURN_REQUIRED] Summarize strictly using this observation as action='final':"
            else:
                header = f"[Turn {t_idx + 1}/{self.max_turns} | Remaining tool calls: {remaining}] Tool result:"
            obs = f"{header}\n{obs_payload}"
            turns.append(
                AgentTurnRecord(
                    turn_idx=t_idx,
                    raw_output=raw_out,
                    parsed_action=action,
                    tool_name=t_name,
                    tool_observation=obs,
                    latency_ms=t_ms,
                    meta=gen_meta,
                )
            )
            messages.append({"role": "user", "content": obs})

        ep_id = f"ep_{hashlib.sha256(f'{task_type}|{user_query}|{time.time_ns()}'.encode('utf-8')).hexdigest()[:12]}"
        success = bool(final_answer) and (tool_calls_count >= 1) and (format_errors == 0)
        ep = AgentEpisodeResult(
            episode_id=ep_id,
            task_type=task_type,
            user_query=user_query,
            skill_ids=skill_ids,
            turns=turns,
            final_answer=final_answer,
            tool_calls_count=tool_calls_count,
            format_errors=format_errors,
            duplicate_blocks=duplicate_blocks,
            success=success,
            artifacts=artifacts,
            messages=messages,
        )
        reward = float(reward_fn(ep)) if reward_fn is not None else (1.0 if success else 0.0)
        if use_skills and update_skill_stats and skill_ids:
            self.skill_memory.record_outcome(skill_ids, success=(reward >= 0.75 and success))
        if record_trace:
            self.store.record_trace(
                episode_id=ep.episode_id,
                task_type=ep.task_type,
                prompt=user_query,
                turns=[
                    {
                        "turn_idx": t.turn_idx,
                        "raw_output": t.raw_output,
                        "tool_name": t.tool_name,
                        "tool_observation": t.tool_observation,
                        "parse_error": t.parse_error,
                        "duplicate_blocked": t.duplicate_blocked,
                        "hook_blocked": t.hook_blocked,
                        "latency_ms": t.latency_ms,
                    }
                    for t in ep.turns
                ],
                final_answer=ep.final_answer,
                reward=reward,
                success=ep.success,
                model_id=getattr(backend, "model_id", "unknown"),
                skill_ids=ep.skill_ids,
                meta={"tool_calls": tool_calls_count, "format_errors": format_errors},
            )
        return ep
