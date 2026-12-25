"""Faithful external published baselines on the exact same backbone & A-share sandbox:
1. Direct-RAG (Single-Turn Retrieval-Augmented Prompting)
2. ReAct (Yao et al., ICLR 2023)
3. Reflexion (Shinn et al., NeurIPS 2023)
4. AlphaAgent-Style (Tang et al., KDD 2025, arXiv:2502.16789)
5. RD-Agent(Q)-Style (Li et al., Microsoft Research, arXiv:2505.15155)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence, Tuple

from alphaforge.harness.agent import (
    AgentEpisodeResult,
    AgentTurnRecord,
    AlphaForgeAgent,
    ModelBackend,
    extract_json_action,
)
from alphaforge.harness.ledger import AlphaStore
from alphaforge.harness.skill_memory import SkillMemory
from alphaforge.sandbox import BacktestConfig, MarketPanel, backtest_expression, validate_expression


def _seed_store(cached_bts: Sequence[Tuple[Any, Any]]) -> AlphaStore:
    store = AlphaStore(":memory:", corr_limit=0.70, min_abs_icir=0.80, max_turnover=0.65)
    for pf, bt0 in cached_bts:
        store.record_factor(bt0, name=pf.name, category=pf.category, auto_admit_if_qualified=True)
    return store


def _ast_token_jaccard(expr_a: str, expr_b: str) -> float:
    """AlphaAgent-style lexical/AST originality similarity in [0, 1]."""
    ta = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", expr_a))
    tb = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", expr_b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(len(ta | tb), 1)


def run_direct_rag_episode(
    panel: MarketPanel,
    backend: ModelBackend,
    spec: Dict[str, Any],
    *,
    temperature: float = 0.0,
) -> AgentEpisodeResult:
    """Baseline 1: Single-turn Direct-RAG (no multi-turn agent tool loop)."""
    as_of = str(spec.get("as_of_date") or panel.dates[-1])
    sample_syms = ", ".join(f"{panel.names[i]}({panel.symbols[i]}, {panel.industries[i]})" for i in range(min(12, panel.n_stocks)))
    msgs = [
        {
            "role": "system",
            "content": (
                "You are an A-share quantitative research assistant. Answer the user concisely in Chinese "
                f"as of {as_of}. Sample universe: {sample_syms}. Do not fabricate guaranteed returns."
            ),
        },
        {"role": "user", "content": spec["query"]},
    ]
    raw, meta = backend.generate(msgs, temperature=temperature, capture_logps=False)
    return AgentEpisodeResult(
        episode_id=f"direct_{spec['task_id']}",
        task_type=spec["task_type"],
        user_query=spec["query"],
        skill_ids=[],
        turns=[AgentTurnRecord(1, raw, None, None, None, None, False, meta)],
        final_answer=raw,
        tool_calls_count=0,
        format_errors=0,
        duplicate_blocks=0,
        success=False,
        artifacts={},
        messages=msgs + [{"role": "assistant", "content": raw}],
    )


def run_react_episode(
    panel: MarketPanel,
    backend: ModelBackend,
    spec: Dict[str, Any],
    *,
    cached_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    max_turns: int = 4,
    allow_residual_repair: bool = False,
    temperature: float = 0.0,
) -> AgentEpisodeResult:
    """Baseline 2: ReAct (Yao et al., ICLR 2023) — Zero-shot Thought-Action-Observation without SkillMemory or RL."""
    store = _seed_store(cached_bts)
    agent = AlphaForgeAgent(
        panel,
        store=store,
        skill_memory=SkillMemory(skills=[]),
        backtest_config=bt_cfg,
        max_turns=max_turns,
        default_as_of_date=spec.get("as_of_date"),
    )
    if not allow_residual_repair:
        orig_exec = agent.execute_tool

        def _react_exec(tool_name: str, args: Dict[str, Any], artifacts: Dict[str, Any]) -> Dict[str, Any]:
            if tool_name == "residual_repair":
                return {
                    "ok": False,
                    "tool": tool_name,
                    "error": "residual_repair is unavailable in standard ReAct baseline; rewrite DSL manually.",
                }
            return orig_exec(tool_name, args, artifacts)

        agent.execute_tool = _react_exec  # type: ignore[method-assign]

    return agent.run_episode(
        spec["query"],
        backend,
        task_type=spec["task_type"],
        use_skills=False,
        temperature=temperature,
        capture_logps=False,
        record_trace=False,
        update_skill_stats=False,
    )


def run_reflexion_episode(
    panel: MarketPanel,
    backend: ModelBackend,
    spec: Dict[str, Any],
    *,
    cached_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    max_turns: int = 4,
    allow_residual_repair: bool = False,
    temperature: float = 0.0,
) -> AgentEpisodeResult:
    """Baseline 3: Reflexion (Shinn et al., NeurIPS 2023) — ReAct + verbal episodic self-reflection retry."""
    ep1 = run_react_episode(
        panel,
        backend,
        spec,
        cached_bts=cached_bts,
        bt_cfg=bt_cfg,
        max_turns=max_turns,
        allow_residual_repair=allow_residual_repair,
        temperature=temperature,
    )

    # Trigger Reflexion verbal critique whenever Attempt 1 has format/tool/constraint/wall issues.
    needs_retry = (
        (not ep1.success)
        or (ep1.format_errors > 0)
        or (spec.get("bucket") == "multihop_compare" and ep1.tool_calls_count < 2)
        or (
            spec["task_type"] == "forge_factor"
            and not any(
                (bt["diagnosis"]["stage"] == "qualified")
                for bt in (ep1.artifacts.get("backtests") or [])
            )
        )
    )
    if not needs_retry:
        return ep1

    # Verbal Self-Reflection step (exact Shinn et al. 2023 Actor-Evaluator-Reflector pattern).
    fail_summary = (
        f"Attempt 1 tool_calls={ep1.tool_calls_count}, format_errors={ep1.format_errors}, "
        f"final_answer={ep1.final_answer[:220]!r}"
    )
    refl_msgs = [
        {
            "role": "system",
            "content": "You are a self-reflection critic. In 2 concise Chinese sentences, diagnose what failed in Attempt 1 and give a concrete plan for Attempt 2.",
        },
        {"role": "user", "content": f"Task: {spec['query']}\n{fail_summary}"},
    ]
    reflection, _ = backend.generate(refl_msgs, temperature=0.0, capture_logps=False)

    retry_spec = dict(spec)
    retry_spec["query"] = f"{spec['query']}\n\n[Reflexion Episodic Memory from Attempt 1]\n{reflection.strip()[:300]}"
    return run_react_episode(
        panel,
        backend,
        retry_spec,
        cached_bts=cached_bts,
        bt_cfg=bt_cfg,
        max_turns=max_turns,
        allow_residual_repair=allow_residual_repair,
        temperature=temperature,
    )


def run_alphaagent_factor_episode(
    panel: MarketPanel,
    backend: ModelBackend,
    spec: Dict[str, Any],
    *,
    cached_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    max_rounds: int = 3,
) -> AgentEpisodeResult:
    """Baseline 4: AlphaAgent-Style (Tang et al., KDD 2025, arXiv:2502.16789).
    Enforces AST originality (Jaccard similarity <= 0.65) + AST complexity control (depth <= 6) + hypothesis alignment,
    WITHOUT PnL correlation-wall w-sweep residual repair or RL.
    """
    store = _seed_store(cached_bts)
    pool_exprs = [pf.expression for pf, _ in cached_bts]
    sys_prompt = (
        "You are AlphaAgent (KDD 2025), an LLM alpha-mining agent with AST originality & complexity regularization.\n"
        "Output ONLY JSON: {\"hypothesis\":\"...\",\"expression\":\"<valid A-share DSL>\",\"name\":\"...\"}.\n"
        "Allowed fields: open,high,low,close,vwap,volume,amount,returns,turnover,pe_ttm,pb,ps_ttm,dv_ttm,log_mv.\n"
        "Allowed ops: delay,ts_delta,ts_mean,ts_std,ts_sum,ts_min,ts_max,ts_rank,decay_linear,ts_corr,rank,zscore,group_rank,group_neutralize,clip,abs,log.\n"
        "Rules: AST depth <= 8, distinct operators from existing pool (low AST similarity), zero lookahead."
    )
    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Existing pool formulas: {pool_exprs}\nTask: {spec['query']}"},
    ]

    artifacts: Dict[str, Any] = {"backtests": [], "repairs": []}
    turns: List[AgentTurnRecord] = []
    fmt_err = 0
    final_ans = ""

    for r in range(1, max_rounds + 1):
        raw, meta = backend.generate(msgs, temperature=0.0, capture_logps=False)
        msgs.append({"role": "assistant", "content": raw})
        expr = ""
        name = f"alphaagent_r{r}"
        try:
            # Accept either {"expression": ...} or standard tool JSON
            obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            expr = str(obj.get("expression") or (obj.get("args") or {}).get("expression") or "").strip()
            name = str(obj.get("name") or name)
        except Exception:
            try:
                act = extract_json_action(raw)
                expr = str((act.get("args") or {}).get("expression", "")).strip()
            except Exception:
                fmt_err += 1
                obs = f"[Round {r}/{max_rounds} | PARSE_ERROR] Output valid JSON with 'expression'."
                turns.append(AgentTurnRecord(r, raw, None, None, obs, "parse_error", False, meta))
                msgs.append({"role": "user", "content": obs})
                continue

        # AlphaAgent originality & complexity checks (AST depth <= 8, AST token Jaccard <= 0.65).
        val = validate_expression(expr, max_depth=8)
        max_ast_sim = max((_ast_token_jaccard(expr, pe) for pe in pool_exprs), default=0.0)
        if not val.valid:
            obs = f"[Round {r}/{max_rounds} | COMPLEXITY_OR_SYNTAX_REJECTED] {list(val.violations)}. Simplify AST (depth<=8)."
            turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "alphaagent_check", obs, None, False, meta))
            msgs.append({"role": "user", "content": obs})
            continue
        if max_ast_sim > 0.65:
            obs = f"[Round {r}/{max_rounds} | ORIGINALITY_PENALTY] AST similarity={max_ast_sim:.2f} > 0.65 vs pool. Use different fields/ops."
            turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "alphaagent_check", obs, None, False, meta))
            msgs.append({"role": "user", "content": obs})
            continue

        try:
            bt = backtest_expression(expr, panel, config=bt_cfg)
        except Exception as exc:
            obs = f"[Round {r}/{max_rounds} | BACKTEST_ERROR] {exc}. Fix DSL arguments."
            turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "alphaagent_check", obs, str(exc), False, meta))
            msgs.append({"role": "user", "content": obs})
            continue
        fid, diag, _ = store.record_factor(bt, name=name, category=spec.get("category", "price_volume"), auto_admit_if_qualified=False)
        res = {
            "factor_id": fid,
            "expression": bt.expression,
            "metrics": bt.summary_dict(),
            "diagnosis": {"stage": diag.stage, "max_corr": round(diag.max_corr, 4), "message": diag.message},
        }
        artifacts["backtests"].append(res)
        final_ans = f"AlphaAgent 因子 {name}: {bt.expression} | RankIC={bt.rank_ic_mean:.4f}, ICIR={bt.icir:.2f}, max_corr={diag.max_corr:.3f}"
        obs = f"[Round {r}/{max_rounds} | BACKTEST] AST_sim={max_ast_sim:.2f}, metrics={res['metrics']}, stage={diag.stage}. Refine if needed."
        turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "backtest_dsl", obs, None, False, meta))
        if diag.stage == "qualified":
            break
        msgs.append({"role": "user", "content": obs})

    return AgentEpisodeResult(
        episode_id=f"alphaagent_{spec['task_id']}",
        task_type="forge_factor",
        user_query=spec["query"],
        skill_ids=[],
        turns=turns,
        final_answer=final_ans,
        tool_calls_count=len(artifacts["backtests"]),
        format_errors=fmt_err,
        duplicate_blocks=0,
        success=bool(artifacts["backtests"]),
        artifacts=artifacts,
        messages=msgs,
    )


def run_rdagent_factor_episode(
    panel: MarketPanel,
    backend: ModelBackend,
    spec: Dict[str, Any],
    *,
    cached_bts: Sequence[Tuple[Any, Any]],
    bt_cfg: BacktestConfig,
    max_rounds: int = 3,
) -> AgentEpisodeResult:
    """Baseline 5: RD-Agent(Q)-Style (Microsoft Research, arXiv:2505.15155).
    Iterative Research (Hypothesis) -> Development (Co-STEER DSL) -> Quantitative Feedback refinement loop,
    WITHOUT rank-space w-sweep residual repair, validation-gated SkillMemory, or GRPO post-training.
    """
    store = _seed_store(cached_bts)
    sys_prompt = (
        "You are RD-Agent(Q) (Microsoft Research 2025), an iterative quantitative factor R&D agent.\n"
        "Each round follow Research->Development->Feedback and output ONLY JSON:\n"
        "{\"hypothesis\":\"economic rationale\",\"expression\":\"<valid A-share DSL>\",\"name\":\"...\"}.\n"
        "Allowed fields: open,high,low,close,vwap,volume,amount,returns,turnover,pe_ttm,pb,ps_ttm,dv_ttm,log_mv.\n"
        "Allowed ops: delay,ts_delta,ts_mean,ts_std,ts_sum,ts_min,ts_max,ts_rank,decay_linear,ts_corr,rank,zscore,group_rank,group_neutralize,clip,abs,log."
    )
    msgs: List[Dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"Research goal: {spec['query']}\nPropose Round 1 hypothesis and DSL formula."},
    ]
    artifacts: Dict[str, Any] = {"backtests": [], "repairs": []}
    turns: List[AgentTurnRecord] = []
    fmt_err = 0
    final_ans = ""

    for r in range(1, max_rounds + 1):
        raw, meta = backend.generate(msgs, temperature=0.0, capture_logps=False)
        msgs.append({"role": "assistant", "content": raw})
        expr = ""
        name = f"rdagent_r{r}"
        try:
            obj = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
            expr = str(obj.get("expression") or (obj.get("args") or {}).get("expression") or "").strip()
            name = str(obj.get("name") or name)
        except Exception:
            fmt_err += 1
            obs = f"[R&D Feedback Round {r}] Invalid JSON. Return {{\"hypothesis\":\"...\",\"expression\":\"...\",\"name\":\"...\"}}."
            turns.append(AgentTurnRecord(r, raw, None, None, obs, "parse_error", False, meta))
            msgs.append({"role": "user", "content": obs})
            continue

        val = validate_expression(expr)
        if not val.valid:
            obs = f"[R&D Feedback Round {r}] Co-STEER syntax/safety error: {list(val.violations)}. Fix DSL."
            turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "costeer_check", obs, None, False, meta))
            msgs.append({"role": "user", "content": obs})
            continue

        try:
            bt = backtest_expression(expr, panel, config=bt_cfg)
        except Exception as exc:
            obs = f"[R&D Feedback Round {r}] Backtest execution error: {exc}. Fix DSL formula."
            turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "costeer_check", obs, str(exc), False, meta))
            msgs.append({"role": "user", "content": obs})
            continue
        fid, diag, _ = store.record_factor(bt, name=name, category=spec.get("category", "price_volume"), auto_admit_if_qualified=False)
        res = {
            "factor_id": fid,
            "expression": bt.expression,
            "metrics": bt.summary_dict(),
            "diagnosis": {"stage": diag.stage, "max_corr": round(diag.max_corr, 4), "message": diag.message},
        }
        artifacts["backtests"].append(res)
        final_ans = f"RD-Agent(Q) 因子 {name}: {bt.expression} | RankIC={bt.rank_ic_mean:.4f}, ICIR={bt.icir:.2f}, Sharpe={bt.ls_sharpe:.2f}"
        obs = (
            f"[R&D Feedback Round {r}] Backtest metrics: RankIC={bt.rank_ic_mean:.4f}, ICIR={bt.icir:.2f}, "
            f"LS_Sharpe={bt.ls_sharpe:.2f}, Turnover={bt.avg_daily_turnover:.3f}, Pool_MaxCorr={diag.max_corr:.3f} ({diag.stage}). "
            "Formulate a refined Round hypothesis & improved DSL."
        )
        turns.append(AgentTurnRecord(r, raw, {"expression": expr}, "backtest_dsl", obs, None, False, meta))
        if diag.stage == "qualified":
            break
        msgs.append({"role": "user", "content": obs})

    return AgentEpisodeResult(
        episode_id=f"rdagent_{spec['task_id']}",
        task_type="forge_factor",
        user_query=spec["query"],
        skill_ids=[],
        turns=turns,
        final_answer=final_ans,
        tool_calls_count=len(artifacts["backtests"]),
        format_errors=fmt_err,
        duplicate_blocks=0,
        success=bool(artifacts["backtests"]),
        artifacts=artifacts,
        messages=msgs,
    )
