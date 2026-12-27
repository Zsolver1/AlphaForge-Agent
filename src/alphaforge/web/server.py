"""FastAPI REST Server + Zero-Build Static Fintech SPA for AlphaForge-Agent.

Hardened production controls:
- Localhost-only default CORS (`allow_origin_regex`) + optional Bearer auth (`ALPHAFORGE_API_TOKEN`)
- SSRF-safe IP-pinned HTTPS webhook push + Server API Key `base_url` exfiltration lock
- CWD-independent absolute data directory + SQLite WAL + bounded concurrency/timeouts
- Single-source-of-truth Versioned `FactorRegistry` -> `PoolSnapshot` -> Scoring / Picks / Digest
"""

from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    OpenAICompatBackend,
    SkillMemory,
    render_grounded_pitch,
    run_residual_repair,
)
from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    UserPreference,
    backtest_expression,
    counterfactual_reweight,
    explain_why_not_recommended,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
)
from alphaforge.web.analytics import (
    CHANNEL_LABELS,
    DIM_META,
    STRATEGY_PRESETS,
    STYLE_META,
    StockSearchIndex,
    WatchlistStore,
    build_stock_detail,
    compute_market_overview,
    corr_health_label,
    fmt_date,
    generate_daily_digest,
    humanize_reason,
    push_digest_webhook,
    resolve_data_dir,
    safe_float,
    sanitize_json,
)
from alphaforge.web.registry import (
    FactorRegistry,
    FactorValidationError,
    PoolSnapshot,
    RevisionConflictError,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RecommendRequest(BaseModel):
    as_of_date: str
    style: str = "defensive_value"
    top_k: int = Field(default=5, ge=3, le=10)
    crowding_penalty_alpha: float = Field(default=0.15, ge=0.0, le=0.5)
    mmr_lambda: float = Field(default=0.72, ge=0.35, le=1.0)
    anchor_symbol: Optional[str] = None
    improve_dim: Optional[str] = None
    reveal_horizon: int = Field(default=10, ge=0, le=30)


class WhyNotRequest(RecommendRequest):
    other_symbol: str


class ReweightRequest(RecommendRequest):
    new_style: str = "low_vol"


class WatchlistToggleRequest(BaseModel):
    ts_code: str


class WatchlistImportRequest(BaseModel):
    raw_text: str
    mode: str = "merge"


class BacktestRequest(BaseModel):
    expression: str


class RepairRequest(BaseModel):
    expression: str
    peer_expression: str


class FactorPreviewRequest(BaseModel):
    expression: str
    name: str = ""
    category: str = "custom"
    as_of_date: str
    style: str = "defensive_value"
    top_k: int = Field(default=5, ge=3, le=10)
    crowding_penalty_alpha: float = Field(default=0.15, ge=0.0, le=0.5)
    mmr_lambda: float = Field(default=0.72, ge=0.35, le=1.0)
    reveal_horizon: int = Field(default=10, ge=0, le=30)
    selected_code: Optional[str] = None


class FactorAdmitRequest(BaseModel):
    expression: str
    name: str = ""
    category: str = "custom"
    as_of_date: str
    target_status: str = "active"  # active | shadow
    expected_revision: Optional[int] = None


class FactorStatusPatchRequest(BaseModel):
    status: str  # active | shadow | retired | delete
    as_of_date: str
    expected_revision: Optional[int] = None


class FactorRollbackRequest(BaseModel):
    target_revision: int = Field(..., ge=1)
    expected_revision: Optional[int] = None


class DigestRequest(BaseModel):
    as_of_date: str
    style: str = "defensive_value"
    top_k: int = Field(default=5, ge=3, le=10)


class DigestPushRequest(BaseModel):
    digest_id: str
    webhook_url: str
    channel: str = "auto"


class AIAskRequest(BaseModel):
    question: str
    task_type: str = "ask_stock"
    as_of_date: str
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    api_mode: str = "auto"


class AppRuntimeState:
    """Holds loaded MarketPanel, search index, SQLite stores, FactorRegistry & SkillMemory."""

    def __init__(self, data_path: Optional[str] = None, data_dir: Optional[str] = None) -> None:
        self.repo_root = Path(__file__).resolve().parents[3]
        self.data_dir = resolve_data_dir(data_dir)
        self.data_path = self._resolve_data_path(data_path)
        self.panel: MarketPanel = self._load_panel(self.data_path)
        self.search_index = StockSearchIndex(self.panel)
        self.store = AlphaStore(self.data_dir / "cockpit_ledger.db")
        user_db = self.data_dir / "cockpit_user.db"
        self.watchlist_store = WatchlistStore(user_db)
        self.watchlist_store.ensure_defaults(self.panel)
        self.registry = FactorRegistry(user_db)
        self.skills = self._load_skills()
        self.cpu_sem = anyio.Semaphore(3)
        self.ai_sem = anyio.Semaphore(2)

    def _resolve_data_path(self, explicit: Optional[str]) -> str:
        if explicit and Path(explicit).exists():
            return str(Path(explicit).resolve())
        for rel in (
            "data/processed/ashare_top500.npz",
            "data/demo/synthetic_ashare_demo.npz",
            "data/raw/a_share_daily.db",
        ):
            p = self.repo_root / rel
            if p.exists():
                return str(p.resolve())
        return "synthetic"

    @staticmethod
    def _load_panel(path_str: str) -> MarketPanel:
        p = Path(path_str)
        if p.exists() and p.suffix == ".npz":
            return load_panel_npz(p)
        if p.exists() and p.suffix == ".db":
            return load_panel_from_sqlite(p, top_n_liquid=500)
        return make_synthetic_panel(n_days=220, n_stocks=80)

    def _load_skills(self) -> SkillMemory:
        for rel in (
            "runs/alphaforge_qwen35_4b/skill_memory_rsi.json",
            "runs/alphaforge_qwen35_4b/skill_memory.json",
            "playbook/skills.json",
        ):
            p = self.repo_root / rel
            if p.exists():
                return SkillMemory.load(p)
        return SkillMemory()


def _format_rec_payload(rec: Any, panel: MarketPanel, as_of_date: str, snap: PoolSnapshot) -> Dict[str, Any]:
    d_idx = panel.date_index(as_of_date)
    rec_dict = rec.to_dict()
    enriched_items: List[Dict[str, Any]] = []
    for it in rec_dict.get("recommendations") or []:
        code = str(it["ts_code"])
        try:
            s_idx = panel.symbol_index(code)
            pct = safe_float(panel.fields["pct_chg"][d_idx, s_idx])
        except Exception:
            pct = None
        enriched_items.append(
            {
                **it,
                "pct_chg": round(pct, 2) if pct is not None else None,
                "channels_cn": [CHANNEL_LABELS.get(c, c) for c in (it.get("recall_channels") or [])],
                "reasons_cn": [humanize_reason(r) for r in (it.get("top_reasons") or [])],
            }
        )
    audits_cn = [
        {**a, "channel_cn": CHANNEL_LABELS.get(str(a["channel"]), str(a["channel"]))}
        for a in (rec_dict.get("channel_audits") or [])
    ]
    style_key = str(rec_dict.get("style", "balanced"))
    avg_corr = float(rec_dict.get("avg_pairwise_corr", 0.0))
    return sanitize_json(
        {
            **rec_dict,
            "pool_revision": snap.revision,
            "n_builtin_active": snap.n_builtin_active,
            "n_custom_active": snap.n_custom_active,
            "as_of_formatted": fmt_date(as_of_date),
            "style_label": STYLE_META.get(style_key, {}).get("label", style_key),
            "style_desc": STYLE_META.get(style_key, {}).get("desc", ""),
            "corr_health": corr_health_label(avg_corr),
            "improve_dim_short": DIM_META.get(str(rec_dict.get("improve_dim") or "auto"), {}).get("short", "综合短板"),
            "recommendations": enriched_items,
            "channel_audits": audits_cn,
            "grounded_pitch": render_grounded_pitch(rec_dict),
        }
    )


def create_app(
    data_path: Optional[str] = None,
    *,
    data_dir: Optional[str] = None,
    api_token: Optional[str] = None,
) -> FastAPI:
    state = AppRuntimeState(data_path=data_path, data_dir=data_dir)
    expected_token = (api_token if api_token is not None else os.getenv("ALPHAFORGE_API_TOKEN", "")).strip()

    def require_auth(authorization: Optional[str] = Header(default=None)) -> None:
        if not expected_token:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="缺少 Bearer Token 鉴权凭据。")
        provided = authorization[7:].strip()
        if not hmac.compare_digest(provided, expected_token):
            raise HTTPException(status_code=403, detail="鉴权 Token 无效。")

    app = FastAPI(title="AlphaForge-Agent Web API", version="2.1.0")
    extra_origins = [o.strip() for o in os.getenv("ALPHAFORGE_CORS_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=extra_origins,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/api/v1/bootstrap")
    def get_bootstrap() -> Dict[str, Any]:
        panel = state.panel
        dates = [str(d) for d in panel.dates]
        default_as_of = dates[max(0, len(dates) - 16)]
        is_demo = str(panel.metadata.get("source", "")).lower().startswith("synthetic")
        snap = state.registry.active_snapshot()
        return sanitize_json(
            {
                "data_path": state.data_path,
                "is_demo": is_demo,
                "n_stocks": int(panel.n_stocks),
                "n_days": int(panel.n_days),
                "date_min": fmt_date(dates[0]),
                "date_max": fmt_date(dates[-1]),
                "dates": list(reversed(dates)),
                "default_as_of": default_as_of,
                "default_reveal_h": 10,
                "pool_revision": snap.revision,
                "n_builtin_active": snap.n_builtin_active,
                "n_custom_active": snap.n_custom_active,
                "auth_required": bool(expected_token),
                "styles": [{"key": k, **v} for k, v in STYLE_META.items()],
                "dims": [{"key": k, **v} for k, v in DIM_META.items()],
                "strategy_presets": STRATEGY_PRESETS,
                "skills_version": state.skills.version,
                "skills_count": len(state.skills.skills),
                "default_llm": {
                    "base_url": os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
                    "model": os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B"),
                    "has_env_key": bool(os.getenv("OPENAI_API_KEY")),
                },
            }
        )

    @app.get("/api/v1/market/overview")
    def get_market_overview(as_of: Optional[str] = None) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        return compute_market_overview(state.panel, target_date)

    @app.get("/api/v1/stocks/search")
    def search_stocks(
        q: str = "",
        as_of: Optional[str] = None,
        limit: int = Query(default=12, ge=1, le=50),
    ) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[-1])
        return sanitize_json({"items": state.search_index.search(q, state.panel, target_date, limit=limit)})

    @app.get("/api/v1/stocks/{code}/detail")
    def get_stock_detail(
        code: str,
        as_of: Optional[str] = None,
        reveal_h: int = Query(default=10, ge=0, le=30),
        lookback: int = Query(default=90, ge=0, le=600),
    ) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        snap = state.registry.active_snapshot()
        try:
            detail = build_stock_detail(
                state.panel,
                code,
                as_of_date=target_date,
                reveal_horizon=reveal_h,
                lookback=lookback,
                pool=snap.factors,
            )
            wl = set(state.watchlist_store.list_codes())
            detail["in_watchlist"] = detail["quote"]["ts_code"] in wl
            detail["pool_revision"] = snap.revision
            detail["n_builtin_active"] = snap.n_builtin_active
            detail["n_custom_active"] = snap.n_custom_active
            return detail
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"未找到股票或计算失败：{exc}") from exc

    def _enrich_watchlist(as_of_date: str) -> List[Dict[str, Any]]:
        d_idx = state.panel.date_index(as_of_date)
        sym_set = {str(s) for s in state.panel.symbols}
        items: List[Dict[str, Any]] = []
        for code in state.watchlist_store.list_codes():
            if code not in sym_set:
                continue
            idx = state.panel.symbol_index(code)
            items.append(
                {
                    "ts_code": code,
                    "name": str(state.panel.names[idx]),
                    "industry": str(state.panel.industries[idx]),
                    "close": safe_float(state.panel.fields["raw_close"][d_idx, idx]),
                    "pct_chg": safe_float(state.panel.fields["pct_chg"][d_idx, idx]),
                }
            )
        return items

    @app.get("/api/v1/watchlist")
    def get_watchlist(as_of: Optional[str] = None) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        return sanitize_json({"items": _enrich_watchlist(target_date)})

    @app.post("/api/v1/watchlist/toggle", dependencies=[Depends(require_auth)])
    def post_watchlist_toggle(req: WatchlistToggleRequest, as_of: Optional[str] = None) -> Dict[str, Any]:
        resolved = state.search_index.resolve_token(req.ts_code)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"未在当前行情池中找到标的：{req.ts_code}")
        in_wl, _ = state.watchlist_store.toggle_code(resolved)
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        return sanitize_json({"ts_code": resolved, "in_watchlist": in_wl, "items": _enrich_watchlist(target_date)})

    @app.post("/api/v1/watchlist/import", dependencies=[Depends(require_auth)])
    def post_watchlist_import(req: WatchlistImportRequest, as_of: Optional[str] = None) -> Dict[str, Any]:
        parsed = state.search_index.parse_batch(req.raw_text)
        codes = [r["ts_code"] for r in parsed["resolved"]]
        if codes:
            if req.mode == "replace":
                state.watchlist_store.replace_codes(codes)
            else:
                state.watchlist_store.add_codes(codes)
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        return sanitize_json(
            {
                "added_count": len(codes),
                "resolved": parsed["resolved"],
                "unresolved": parsed["unresolved"],
                "items": _enrich_watchlist(target_date),
            }
        )

    @app.delete("/api/v1/watchlist/{code}", dependencies=[Depends(require_auth)])
    def delete_watchlist_item(code: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        state.watchlist_store.remove_code(code)
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        return sanitize_json({"items": _enrich_watchlist(target_date)})

    def _run_rec(req: RecommendRequest, snap: PoolSnapshot) -> Any:
        pref = UserPreference(
            style=req.style,
            anchor_symbol=(req.anchor_symbol or "").strip() or None,
            improve_dim=None if (not req.improve_dim or req.improve_dim == "auto") else req.improve_dim,
            top_k=req.top_k,
            crowding_penalty_alpha=req.crowding_penalty_alpha,
            mmr_lambda=req.mmr_lambda,
        )
        return recommend_stocks(
            state.panel,
            pool=snap.factors,
            as_of_date=req.as_of_date,
            preference=pref,
            reveal_horizon=req.reveal_horizon,
        )

    @app.post("/api/v1/recommendations")
    def post_recommendations(req: RecommendRequest) -> Dict[str, Any]:
        snap = state.registry.active_snapshot()
        try:
            rec = _run_rec(req, snap)
            return _format_rec_payload(rec, state.panel, req.as_of_date, snap)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"智能选股计算失败：{exc}") from exc

    @app.post("/api/v1/counterfactuals/why-not")
    def post_why_not(req: WhyNotRequest) -> Dict[str, Any]:
        snap = state.registry.active_snapshot()
        try:
            rec = _run_rec(req, snap)
            resolved = state.search_index.resolve_token(req.other_symbol) or req.other_symbol
            cf = explain_why_not_recommended(state.panel, rec, resolved)
            cf["pool_revision"] = snap.revision
            return sanitize_json(cf)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"未入选诊断失败：{exc}") from exc

    @app.post("/api/v1/counterfactuals/reweight")
    def post_reweight(req: ReweightRequest) -> Dict[str, Any]:
        snap = state.registry.active_snapshot()
        try:
            rec = _run_rec(req, snap)
            cf = counterfactual_reweight(
                state.panel,
                rec,
                new_style=req.new_style,
                pool=snap.factors,
            )
            cf["new_style_label"] = STYLE_META.get(req.new_style, {}).get("label", req.new_style)
            cf["pool_revision"] = snap.revision
            return sanitize_json(cf)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"假设重算失败：{exc}") from exc

    # ---------------- Versioned Factor Registry & Active Pool Closed Loop ----------------
    @app.get("/api/v1/factors")
    def get_factors() -> Dict[str, Any]:
        return state.registry.list_state()

    @app.post("/api/v1/factors/preview-impact", dependencies=[Depends(require_auth)])
    async def post_factor_preview(req: FactorPreviewRequest) -> Dict[str, Any]:
        def _exec() -> Dict[str, Any]:
            return state.registry.preview_impact(
                state.panel,
                expression=req.expression,
                name=req.name,
                category=req.category,
                as_of_date=req.as_of_date,
                style=req.style,
                top_k=req.top_k,
                crowding_penalty_alpha=req.crowding_penalty_alpha,
                mmr_lambda=req.mmr_lambda,
                reveal_horizon=req.reveal_horizon,
                selected_code=req.selected_code,
            )

        try:
            async with state.cpu_sem:
                with anyio.fail_after(30.0):
                    return await anyio.to_thread.run_sync(_exec)
        except FactorValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="影响预览计算超时，请简化因子公式后重试。") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"影响预览失败：{exc}") from exc

    @app.post("/api/v1/factors/admit", dependencies=[Depends(require_auth)])
    async def post_factor_admit(req: FactorAdmitRequest) -> Dict[str, Any]:
        def _exec() -> Dict[str, Any]:
            return state.registry.admit_factor(
                state.panel,
                expression=req.expression,
                name=req.name,
                category=req.category,
                as_of_date=req.as_of_date,
                target_status=req.target_status,
                expected_revision=req.expected_revision,
            )

        try:
            async with state.cpu_sem:
                with anyio.fail_after(30.0):
                    return await anyio.to_thread.run_sync(_exec)
        except RevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except FactorValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"因子入池失败：{exc}") from exc

    @app.patch("/api/v1/factors/{factor_id}", dependencies=[Depends(require_auth)])
    async def patch_factor_status(factor_id: str, req: FactorStatusPatchRequest) -> Dict[str, Any]:
        def _exec() -> Dict[str, Any]:
            return state.registry.update_factor_status(
                state.panel,
                factor_id,
                new_status=req.status,
                as_of_date=req.as_of_date,
                expected_revision=req.expected_revision,
            )

        try:
            async with state.cpu_sem:
                with anyio.fail_after(30.0):
                    return await anyio.to_thread.run_sync(_exec)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except FactorValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/factors/rollback", dependencies=[Depends(require_auth)])
    def post_factor_rollback(req: FactorRollbackRequest) -> Dict[str, Any]:
        try:
            return state.registry.rollback_to_revision(
                req.target_revision,
                expected_revision=req.expected_revision,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except FactorValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------- Strategy Backtest & Residual Repair ----------------
    @app.post("/api/v1/backtests", dependencies=[Depends(require_auth)])
    async def post_backtest(req: BacktestRequest) -> Dict[str, Any]:
        def _exec() -> Dict[str, Any]:
            bt = backtest_expression(req.expression, state.panel, config=BacktestConfig())
            s = bt.summary_dict()
            eq_ls = np.cumprod(1.0 + bt.ls_daily_returns)
            eq_ex = np.cumprod(1.0 + bt.excess_daily_returns)
            return sanitize_json(
                {
                    "summary": s,
                    "dates": [fmt_date(str(d)) for d in bt.dates],
                    "equity_ls": [round(float(x), 4) for x in eq_ls],
                    "equity_excess": [round(float(x), 4) for x in eq_ex],
                }
            )

        try:
            async with state.cpu_sem:
                with anyio.fail_after(30.0):
                    return await anyio.to_thread.run_sync(_exec)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="策略回测超时，请检查表达式复杂度。") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"策略安全检查拦截或回测失败：{exc}") from exc

    @app.post("/api/v1/backtests/repair", dependencies=[Depends(require_auth)])
    async def post_repair(req: RepairRequest) -> Dict[str, Any]:
        def _exec() -> Dict[str, Any]:
            peer_bt = backtest_expression(req.peer_expression, state.panel, config=BacktestConfig())
            rep, _ = run_residual_repair(
                req.expression,
                req.peer_expression,
                state.panel,
                {"peer": peer_bt.ls_daily_returns},
                backtest_config=BacktestConfig(),
            )
            return sanitize_json(rep.to_dict())

        try:
            async with state.cpu_sem:
                with anyio.fail_after(35.0):
                    return await anyio.to_thread.run_sync(_exec)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="残差去重扫描超时。") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"策略去重优化失败：{exc}") from exc

    @app.get("/api/v1/skills")
    def get_skills() -> Dict[str, Any]:
        task_cn = {
            "forge_factor": "策略研发",
            "repair_factor": "策略去重",
            "ask_stock": "个股体检",
            "recommend_stocks": "智能选股",
        }
        items = [
            {
                "skill_id": s.skill_id,
                "title": s.title,
                "task_type": s.task_type,
                "task_label": task_cn.get(s.task_type, s.task_type),
                "trigger": s.trigger,
                "guidance": s.guidance,
                "example_dsl": s.example_dsl,
                "reliability": round(float(s.reliability), 3),
                "uses": int(s.uses),
                "successes": int(s.successes),
                "origin": s.origin,
                "is_evolved": s.origin != "seed",
            }
            for s in state.skills.skills.values()
        ]
        return sanitize_json({"version": state.skills.version, "items": items})

    @app.get("/api/v1/benchmarks")
    def get_benchmarks() -> Dict[str, Any]:
        out: Dict[str, Any] = {"hard_benchmark": None, "retrieval_6way": None, "rigorous_eval": None}
        hard_path = state.repo_root / "runs/alphaforge_qwen35_4b/hard_benchmark_report.json"
        if hard_path.exists():
            out["hard_benchmark"] = json.loads(hard_path.read_text(encoding="utf-8"))
        for rel in ("runs/retrieval_6way_202612.json", "runs/retrieval_6way_benchmark.json"):
            p = state.repo_root / rel
            if p.exists():
                out["retrieval_6way"] = json.loads(p.read_text(encoding="utf-8"))
                break
        rig_path = state.repo_root / "runs/rigorous_eval_report.json"
        if rig_path.exists():
            out["rigorous_eval"] = json.loads(rig_path.read_text(encoding="utf-8"))
        return sanitize_json(out)

    @app.get("/api/v1/replays")
    def get_replays() -> Dict[str, Any]:
        trace_title_map = {
            "Grounded Stock Audit + Evidence-ID": "案例 1：个股诊股全流程（数据直连，防止编造数字）",
            "CGIR Recommendation + Counterfactual Check": "案例 2：同类升级选股 + 现场回答「为何没选某股」",
            "Lookahead Failure Interception + Recovery": "案例 3：自动拦截「偷看未来数据」违规策略并自我修正",
        }
        tool_cn_map = {
            "score_stock": "调用个股体检打分引擎",
            "recommend_stocks": "调用多路智能选股引擎",
            "counterfactual_check": "现场重算未入选原因",
            "backtest_dsl": "运行策略安全预检与历史回测",
            "residual_repair": "运行策略去重优化",
        }
        traces: List[Dict[str, Any]] = []
        p = state.repo_root / "data/demo/sample_traces.json"
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            for i, tr in enumerate(raw):
                turns = []
                for step_i, t in enumerate(tr.get("turns") or [], start=1):
                    t_name = t.get("tool_name")
                    obs = str(t.get("tool_observation") or "")
                    is_rej = bool(t.get("hook_blocked") or t.get("duplicate_blocked") or ('"ok": false' in obs))
                    turns.append(
                        {
                            **t,
                            "step_num": step_i,
                            "title_cn": f"步骤 {step_i} · {tool_cn_map.get(str(t_name), str(t_name))}"
                            if t_name
                            else f"步骤 {step_i} · 汇总真实数据，生成最终答复",
                            "is_rejected": is_rej,
                        }
                    )
                traces.append(
                    {
                        **tr,
                        "label_cn": trace_title_map.get(str(tr.get("label", "")), f"案例 {i + 1}"),
                        "turns": turns,
                    }
                )
        return sanitize_json({"items": traces})

    @app.post("/api/v1/digests")
    def post_digest(req: DigestRequest) -> Dict[str, Any]:
        wl = state.watchlist_store.list_codes()
        snap = state.registry.active_snapshot()
        digest = generate_daily_digest(
            state.panel,
            as_of_date=req.as_of_date,
            style=req.style,
            watchlist_codes=wl,
            top_k=req.top_k,
            pool=snap.factors,
        )
        digest_id = state.watchlist_store.save_digest(req.as_of_date, req.style, digest["markdown"])
        digest["digest_id"] = digest_id
        digest["pool_revision"] = snap.revision
        return sanitize_json(digest)

    @app.post("/api/v1/digests/push", dependencies=[Depends(require_auth)])
    def post_digest_push(req: DigestPushRequest) -> Dict[str, Any]:
        rec = state.watchlist_store.get_digest(req.digest_id)
        if not rec:
            raise HTTPException(status_code=404, detail="未找到对应的日报内容，请先重新生成。")
        try:
            title = f"智选量化 · A股盘后体检日报 ({fmt_date(rec['as_of_date'])})"
            return sanitize_json(push_digest_webhook(req.webhook_url, title, rec["markdown"], req.channel))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"推送失败：{exc}") from exc

    @app.post("/api/v1/ai/ask", dependencies=[Depends(require_auth)])
    async def post_ai_ask(req: AIAskRequest) -> Dict[str, Any]:
        client_key = req.api_key.strip()
        env_key = os.getenv("OPENAI_API_KEY", "").strip()
        env_base = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1").strip()
        env_model = os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B").strip()

        # Security invariant: when using server-side OPENAI_API_KEY, NEVER allow client to redirect base_url!
        if not client_key:
            if not env_key:
                raise HTTPException(
                    status_code=400,
                    detail="未提供 API Key 且服务端未配置 OPENAI_API_KEY，请在设置面板填入密钥或配置环境变量。",
                )
            if req.base_url.strip() and req.base_url.strip().rstrip("/") != env_base.rstrip("/"):
                raise HTTPException(
                    status_code=400,
                    detail="安全拦截：使用服务端环境变量密钥时禁止客户端自定义 Base URL（防止密钥外泄）。请填写你自己的 Key 或留空 Base URL。",
                )
            effective_key = env_key
            effective_base = env_base
        else:
            effective_key = client_key
            effective_base = req.base_url.strip() or env_base

        effective_model = req.model.strip() or env_model
        snap = state.registry.active_snapshot()

        def _exec() -> Dict[str, Any]:
            backend = OpenAICompatBackend(
                base_url=effective_base,
                api_key=effective_key,
                model=effective_model,
                api_mode=req.api_mode,
            )
            agent = AlphaForgeAgent(
                state.panel,
                store=state.store,
                skill_memory=state.skills,
                default_as_of_date=req.as_of_date,
            )
            # Align agent's active pool with current FactorRegistry snapshot!
            agent.active_pool = lambda: list(snap.factors)  # type: ignore[method-assign]
            ep = agent.run_episode(req.question, backend, task_type=req.task_type, use_skills=True)
            return sanitize_json(
                {
                    "answer": ep.final_answer,
                    "success": ep.success,
                    "tool_calls_count": ep.tool_calls_count,
                    "skill_ids": ep.skill_ids,
                    "pool_revision": snap.revision,
                }
            )

        try:
            async with state.ai_sem:
                with anyio.fail_after(65.0):
                    return await anyio.to_thread.run_sync(_exec)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="模型响应超时，请稍后重试。") from exc
        except Exception as exc:
            # Never echo raw secrets back to clients!
            safe_msg = str(exc).replace(effective_key, "***") if effective_key and effective_key != "EMPTY" else str(exc)
            raise HTTPException(status_code=400, detail=f"模型调用失败：{safe_msg}") from exc

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app
