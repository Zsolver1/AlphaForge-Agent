"""Unified AlphaForge-Agent CLI (Dual-Track Open-Source DX: `demo` | `fetch` | `score` | `recommend` | `eval` | `ui`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from alphaforge.eval import (
    build_data_provenance_card,
    build_sealed_eval_60,
    evaluate_marginal_portfolio_contribution,
    run_memory_poisoning_benchmark,
    run_mmr_pareto_benchmark,
)
from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    ScriptedBackend,
    SkillMemory,
    render_grounded_pitch,
)
from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    UserPreference,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    save_panel_npz,
    score_stock,
)

DEMO_DIR = Path("data/demo")
DEMO_NPZ = DEMO_DIR / "synthetic_ashare_demo.npz"
DEMO_MANIFEST = DEMO_DIR / "manifest.json"
DEMO_TRACES = DEMO_DIR / "sample_traces.json"
DEFAULT_REAL_NPZ = Path("data/processed/ashare_top500.npz")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_panel_auto(data_path: Optional[str]) -> MarketPanel:
    candidates: List[Path] = []
    if data_path:
        candidates.append(Path(data_path))
    else:
        candidates.extend([DEFAULT_REAL_NPZ, DEMO_NPZ])

    for p in candidates:
        if p.exists():
            if p.suffix.lower() == ".db":
                return load_panel_from_sqlite(p, max_stocks=500)
            return load_panel_npz(p)
    # Auto-build deterministic demo fixture if neither real nor demo snapshot exists.
    build_demo_bundle(DEMO_DIR)
    return load_panel_npz(DEMO_NPZ)


def build_demo_bundle(out_dir: Path = DEMO_DIR, *, seed: int = 202612) -> Dict[str, Any]:
    """Generate a fixed-seed pure-synthetic calibrated demo fixture with SHA-256 manifest & precomputed traces.

    Explicitly synthetic (zero third-party market data redistribution risk) so anyone can run
    `alphaforge demo` in < 5 seconds and inspect UI, scoring, CGIR, failure recovery & counterfactual traces.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / "synthetic_ashare_demo.npz"
    manifest_path = out_dir / "manifest.json"
    traces_path = out_dir / "sample_traces.json"

    panel = make_synthetic_panel(n_days=260, n_stocks=60, seed=seed)
    panel.metadata["source"] = "synthetic_calibrated_demo"
    panel.metadata["notice"] = "SIMULATED DEMO DATA (fixed seed=202612) — run `alphaforge fetch --source baostock` for real A-shares."
    save_panel_npz(panel, npz_path)

    # Precompute 3 representative multi-turn decision/failure/counterfactual traces for instant Trajectory Replay.
    as_of = str(panel.dates[-15])
    sym0 = str(panel.symbols[0])
    sym1 = str(panel.symbols[1])
    store = AlphaStore(":memory:")
    skills = SkillMemory()
    agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of)

    demo_traces: List[Dict[str, Any]] = []

    # Trace 1: Grounded multi-hop stock scoring + Evidence-ID hydration
    b1 = ScriptedBackend(
        [
            json.dumps({"action": "tool", "tool": "score_stock", "args": {"symbol": sym0, "as_of_date": as_of}}, ensure_ascii=False),
            json.dumps(
                {
                    "action": "final",
                    "answer": "经量化诊断，{{E1}}，综合表现居中偏稳，核心驱动因子为 {{E2}}。风险提示：本演示基于仿真行情，不构成投资建议。",
                    "evidence_ids": ["E1", "E2"],
                },
                ensure_ascii=False,
            ),
        ],
        model_id="alphaforge-demo-grounded",
    )
    ep1 = agent.run_episode(f"截至 {as_of}，评估 {sym0} 的量化打分与核心归因。", b1, task_type="ask_stock", record_trace=False)

    # Trace 2: CGIR active recommendation + live counterfactual why_not check
    b2 = ScriptedBackend(
        [
            json.dumps(
                {
                    "action": "tool",
                    "tool": "recommend_stocks",
                    "args": {"style": "defensive_value", "top_k": 5, "as_of_date": as_of, "anchor_symbol": sym0, "improve_dim": "volatility"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {"action": "tool", "tool": "counterfactual_check", "args": {"mode": "why_not", "other_symbol": sym1}},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "action": "final",
                    "answer": f"已基于锚点 {sym0} 完成 6 路动态配额 + CGIR 扬长补短推荐（首选 {{{{E1}}}}），并真实重算了 {sym1} 未入选的反事实原因。风险提示：仅供量化复盘参考，不构成投资建议。",
                    "evidence_ids": ["E1"],
                },
                ensure_ascii=False,
            ),
        ],
        model_id="alphaforge-demo-cgir",
    )
    ep2 = agent.run_episode(f"锚定 {sym0} 增强低波推荐 5 只股，并解释为什么没推 {sym1}。", b2, task_type="recommend_stocks", record_trace=False)

    # Trace 3: Factor mining -> static lookahead rejection -> safe orthogonal factor recovery
    b3 = ScriptedBackend(
        [
            json.dumps(
                {
                    "action": "tool",
                    "tool": "backtest_dsl",
                    "args": {"expression": "rank(delay(close, -1))", "name": "bad_lookahead", "category": "reversal", "hypothesis": "intentional lookahead test"},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "action": "tool",
                    "tool": "backtest_dsl",
                    "args": {
                        "expression": "rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))",
                        "name": "overnight_gap10",
                        "category": "price_volume",
                        "hypothesis": "T+1 overnight gap reversal",
                    },
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "action": "final",
                    "answer": "前视表达式 delay(close, -1) 已被静态 AST 门控拦截；切换为 10 日隔夜跳空反转因子后完成无前视回测与相关性校验。",
                    "evidence_ids": [],
                },
                ensure_ascii=False,
            ),
        ],
        model_id="alphaforge-demo-failure-recovery",
    )
    ep3 = agent.run_episode("挖掘一条无前视的正交量价因子并验证相关性墙。", b3, task_type="forge_factor", record_trace=False)

    for label, ep in [
        ("Grounded Stock Audit + Evidence-ID", ep1),
        ("CGIR Recommendation + Counterfactual Check", ep2),
        ("Lookahead Failure Interception + Recovery", ep3),
    ]:
        demo_traces.append(
            {
                "label": label,
                "episode_id": ep.episode_id,
                "task_type": ep.task_type,
                "user_query": ep.user_query,
                "skill_ids": ep.skill_ids,
                "success": ep.success,
                "tool_calls_count": ep.tool_calls_count,
                "final_answer": ep.final_answer,
                "turns": [
                    {
                        "turn_idx": t.turn_idx,
                        "tool_name": t.tool_name,
                        "parsed_action": t.parsed_action,
                        "tool_observation": (t.tool_observation or "")[:900],
                        "parse_error": t.parse_error,
                        "duplicate_blocked": t.duplicate_blocked,
                        "hook_blocked": t.hook_blocked,
                        "latency_ms": t.latency_ms,
                    }
                    for t in ep.turns
                ],
            }
        )

    traces_path.write_text(json.dumps(demo_traces, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "mode": "SIMULATED_DEMO",
        "seed": seed,
        "generator": "alphaforge.sandbox.panel.make_synthetic_panel(n_days=260, n_stocks=60, seed=202612)",
        "notice": "Pure synthetic calibrated fixture for zero-config 5-second reproduction without third-party data redistribution.",
        "files": {
            "synthetic_ashare_demo.npz": {"sha256": _sha256_file(npz_path), "bytes": npz_path.stat().st_size},
            "sample_traces.json": {"sha256": _sha256_file(traces_path), "bytes": traces_path.stat().st_size},
        },
        "date_range": [str(panel.dates[0]), str(panel.dates[-1])],
        "n_days": int(panel.n_days),
        "n_stocks": int(panel.n_stocks),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def cmd_demo(args: argparse.Namespace) -> int:
    manifest = build_demo_bundle(Path(args.out_dir), seed=args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if args.launch_ui:
        return cmd_ui(argparse.Namespace(data=str(Path(args.out_dir) / "synthetic_ashare_demo.npz"), port=args.port))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    script = Path("scripts/fetch_ashare_data.py")
    if not script.exists():
        print("ERROR: scripts/fetch_ashare_data.py not found in current working directory.", file=sys.stderr)
        return 1
    cmd = [
        sys.executable,
        str(script),
        "--universe",
        args.universe,
        "--start",
        args.start,
        "--end",
        args.end,
        "--out",
        args.out,
    ]
    return subprocess.call(cmd)


def cmd_score(args: argparse.Namespace) -> int:
    panel = _load_panel_auto(args.data)
    card = score_stock(panel, args.symbol, as_of_date=args.as_of, reveal_horizon=args.reveal)
    print(json.dumps(card.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_recommend(args: argparse.Namespace) -> int:
    panel = _load_panel_auto(args.data)
    pref = UserPreference(
        style=args.style,
        top_k=args.top_k,
        anchor_symbol=args.anchor or None,
        improve_dim=args.improve_dim or None,
        mmr_lambda=args.mmr_lambda,
        crowding_penalty_alpha=args.crowding_alpha,
    )
    res = recommend_stocks(panel, preference=pref, as_of_date=args.as_of, reveal_horizon=args.reveal)
    rec_dict = res.to_dict()
    if args.json:
        print(json.dumps(rec_dict, ensure_ascii=False, indent=2))
    else:
        print(render_grounded_pitch(rec_dict))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    panel = _load_panel_auto(args.data)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = panel.n_days
    is_end = int(n * 0.65)
    oos_start = int(n * 0.80)
    is_panel = panel.slice_by_indices(0, is_end)
    oos_panel = panel.slice_by_indices(oos_start, n)

    prov = build_data_provenance_card(panel, data_path=args.data)
    sealed60 = build_sealed_eval_60(panel, dates_pool=[str(d) for d in oos_panel.dates[:-10]] or [str(d) for d in oos_panel.dates])

    candidates = [
        ("AlphaForge-RSI (10D Overnight Gap)", "rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))"),
        ("Amihud-20D Illiquidity Defense", "rank(-ts_mean(abs(returns) / (amount + 1.0), 20))"),
        ("Offline-SFT Walled Baseline (EP)", "group_rank(1.0 / clip(pe_ttm, 3.0, 200.0))"),
        ("ReAct High-Turnover Reversal", "rank(-decay_linear(returns, 5))"),
    ]
    marginal = evaluate_marginal_portfolio_contribution(is_panel, oos_panel, candidates, bt_cfg=BacktestConfig())

    pareto_start = str(panel.dates[int(n * 0.65)])
    pareto = run_mmr_pareto_benchmark(
        panel,
        start_date=pareto_start,
        step_days=5,
        horizon_days=10,
        top_k=5,
    )
    poisoning = run_memory_poisoning_benchmark(
        panel,
        poison_rates=(0.0, 0.20),
        n_tasks=30,
        fixed_eval_budget=45,
    )

    report = {
        "provenance": prov,
        "sealed_eval_60": {k: v for k, v in sealed60.items() if k != "tasks"},
        "marginal_portfolio_contribution": marginal,
        "mmr_risk_adjusted_pareto": pareto,
        "memory_poisoning_recovery": poisoning,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"RIGOROUS_EVAL_SAVED: {out_path}")
    print(json.dumps({"sealed_eval_60": report["sealed_eval_60"], "baseline_6factor_oos": marginal["baseline_6factor_pool"]}, ensure_ascii=False, indent=2))
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    env_data = args.data
    if env_data and not Path(env_data).exists():
        build_demo_bundle(DEMO_DIR)
    if getattr(args, "legacy_streamlit", False):
        app_file = Path(__file__).resolve().parent / "ui" / "app.py"
        cmd = [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(args.port)]
        return subprocess.call(cmd)
    cmd = [sys.executable, "-m", "alphaforge.web", "--host", getattr(args, "host", "127.0.0.1"), "--port", str(args.port)]
    if getattr(args, "mode", None):
        cmd.extend(["--mode", str(args.mode)])
    if env_data:
        cmd.extend(["--data", str(env_data)])
    return subprocess.call(cmd)


def cmd_user(args: argparse.Namespace) -> int:
    from alphaforge.web.analytics import resolve_data_dir
    from alphaforge.web.auth import AuthStore

    data_dir = resolve_data_dir(getattr(args, "data_dir", None))
    store = AuthStore(data_dir / "cockpit_user.db")
    action = args.user_action
    if action == "list":
        users, g_used = store.list_users_with_usage()
        print(json.dumps({"global_ai_used_today": g_used, "users": users}, ensure_ascii=False, indent=2))
        return 0
    if action == "add":
        u = store.create_or_update_user(
            args.username,
            display_name=args.name or args.username,
            password=args.password,
            role=args.role,
            daily_ai_limit=args.daily_limit,
            enabled=True,
        )
        print(json.dumps({"ok": True, "user": u}, ensure_ascii=False, indent=2))
        return 0
    if action in ("enable", "disable"):
        u = store.set_enabled(args.username, action == "enable")
        print(json.dumps({"ok": True, "user": u}, ensure_ascii=False, indent=2))
        return 0
    return 1


def cmd_digest(args: argparse.Namespace) -> int:
    from alphaforge.web.analytics import WatchlistStore, generate_daily_digest, push_digest_webhook

    panel = _load_panel_auto(args.data)
    target_date = str(panel.dates[-1]) if args.as_of == "latest" else args.as_of
    wl_store = WatchlistStore(Path("runs/cockpit_user.db"))
    wl = wl_store.ensure_defaults(panel)
    digest = generate_daily_digest(panel, as_of_date=target_date, style=args.style, watchlist_codes=wl, top_k=args.top_k)
    print(digest["markdown"])
    if args.push_webhook:
        res = push_digest_webhook(args.push_webhook, f"智选量化 · A股盘后体检日报 ({target_date})", digest["markdown"])
        print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="alphaforge", description="AlphaForge-Agent Industrial Quant & RecSys Agent CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Generate/verify fixed-seed pure-synthetic demo bundle (5-sec zero-config DX)")
    p_demo.add_argument("--out-dir", default=str(DEMO_DIR))
    p_demo.add_argument("--seed", type=int, default=202612)
    p_demo.add_argument("--launch-ui", action="store_true")
    p_demo.add_argument("--port", type=int, default=8501)
    p_demo.set_defaults(func=cmd_demo)

    p_fetch = sub.add_parser("fetch", help="Download real local A-share market panel on demand (never redistributed in git)")
    p_fetch.add_argument("--source", choices=["baostock"], default="baostock")
    p_fetch.add_argument("--universe", default="csi300")
    p_fetch.add_argument("--start", default="2024-01-01")
    p_fetch.add_argument("--end", default="2026-12-25")
    p_fetch.add_argument("--out", default=str(DEFAULT_REAL_NPZ))
    p_fetch.set_defaults(func=cmd_fetch)

    p_sc = sub.add_parser("score", help="Compute grounded 0-100 stock score and factor attributions")
    p_sc.add_argument("symbol")
    p_sc.add_argument("--data", default=None)
    p_sc.add_argument("--as-of", default="latest")
    p_sc.add_argument("--reveal", type=int, default=0)
    p_sc.set_defaults(func=cmd_score)

    p_rec = sub.add_parser("recommend", help="Run 6-channel dynamic-quota + CGIR + MMR stock recommendation")
    p_rec.add_argument("--style", default="defensive_value")
    p_rec.add_argument("--top-k", type=int, default=5)
    p_rec.add_argument("--anchor", default="")
    p_rec.add_argument("--improve-dim", default="")
    p_rec.add_argument("--mmr-lambda", type=float, default=0.72)
    p_rec.add_argument("--crowding-alpha", type=float, default=0.15)
    p_rec.add_argument("--as-of", default="latest")
    p_rec.add_argument("--reveal", type=int, default=0)
    p_rec.add_argument("--data", default=None)
    p_rec.add_argument("--json", action="store_true")
    p_rec.set_defaults(func=cmd_recommend)

    p_ev = sub.add_parser("eval", help="Run rigorous offline evaluation (60-task sealed hash, ΔSharpe, MMR Pareto, Memory Poisoning)")
    p_ev.add_argument("--data", default=None)
    p_ev.add_argument("--out", default="runs/rigorous_eval_report.json")
    p_ev.set_defaults(func=cmd_eval)

    p_ui = sub.add_parser("ui", help="Launch modern FastAPI Web App (or --legacy-streamlit)")
    p_ui.add_argument("--data", default=None)
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8000)
    p_ui.add_argument("--mode", choices=["pro", "family"], default="pro")
    p_ui.add_argument("--legacy-streamlit", action="store_true")
    p_ui.set_defaults(func=cmd_ui)

    p_usr = sub.add_parser("user", help="Manage family/member login accounts and daily AI call limits")
    p_usr.add_argument("--data-dir", default=None)
    usr_sub = p_usr.add_subparsers(dest="user_action", required=True)
    usr_sub.add_parser("list", help="List all accounts and today's AI usage")
    p_uadd = usr_sub.add_parser("add", help="Create or update a user account")
    p_uadd.add_argument("username")
    p_uadd.add_argument("--name", default="", help="Display name (e.g. 爸爸 / 妈妈)")
    p_uadd.add_argument("--password", required=True, help="Account password (>= 4 chars)")
    p_uadd.add_argument("--role", choices=["member", "admin"], default="member")
    p_uadd.add_argument("--daily-limit", type=int, default=20, help="Daily DeepSeek AI call quota")
    p_uen = usr_sub.add_parser("enable", help="Enable an account")
    p_uen.add_argument("username")
    p_udis = usr_sub.add_parser("disable", help="Disable an account")
    p_udis.add_argument("username")
    p_usr.set_defaults(func=cmd_user)

    p_dig = sub.add_parser("digest", help="Generate daily A-share digest Markdown (optionally push to webhook)")
    p_dig.add_argument("--data", default=None)
    p_dig.add_argument("--as-of", default="latest")
    p_dig.add_argument("--style", default="defensive_value")
    p_dig.add_argument("--top-k", type=int, default=5)
    p_dig.add_argument("--push-webhook", default="")
    p_dig.set_defaults(func=cmd_digest)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
