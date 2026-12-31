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
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple

import anyio
import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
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
    load_panel_compact,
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
    build_family_daily_review,
    build_family_holdings_health,
    build_family_push_briefing,
    build_family_steady_picks,
    build_family_stock_check,
    build_family_stock_compare,
    build_stock_detail,
    compute_market_overview,
    corr_health_label,
    find_same_industry_peers,
    fmt_date,
    generate_daily_digest,
    humanize_reason,
    push_digest_webhook,
    resolve_data_dir,
    safe_float,
    sanitize_json,
)
from alphaforge.web.auth import (
    SESSION_COOKIE_NAME,
    AuthStore,
    LoginLockedError,
    QuotaExceededError,
    resolve_session_secret,
    sign_session,
    verify_session,
)
from alphaforge.web.live_sync import (
    CN_TZ,
    INTRADAY_SOURCE_ROTATION,
    build_updated_panel_from_quotes,
    decide_dual_lane_sync_action,
    expected_latest_trading_weekday,
    fetch_live_quotes_for_codes,
    fetch_major_indices,
    fetch_resilient_batch_quotes,
    fetch_stock_announcements,
    is_cn_trading_session,
    persist_synced_panel,
    read_compact_latest_date,
    resolve_active_synced_panel,
    send_family_daily_push,
)
from alphaforge.web.registry import (
    FactorRegistry,
    FactorValidationError,
    PoolSnapshot,
    RevisionConflictError,
)
from alphaforge.web.swing_desk import (
    CURATED_SWING_ETFS,
    DEFAULT_COMPLEMENTARY_BASKET,
    ETF_BY_CODE,
    SwingDeskStore,
    build_desk_portfolio_summary,
    build_desk_rebalance_diff,
    build_panel_stock_bars,
    check_pre_trade_risk_gate,
    compute_risk_position_size,
    compute_swing_technicals,
    evaluate_swing_playbooks,
    fetch_etf_daily_bars,
    is_etf_code,
    is_t0_asset,
    overlay_live_quote_on_bars,
    run_basket_swing_backtest,
    run_single_swing_backtest,
    search_desk_universe,
)

logger = logging.getLogger(__name__)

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


class LoginRequest(BaseModel):
    username: str
    password: str
    remember_days: int = Field(default=30, ge=1, le=90)


class AdminUserCreateRequest(BaseModel):
    username: str
    display_name: str = ""
    password: Optional[str] = None
    role: str = "member"
    daily_ai_limit: int = Field(default=20, ge=0, le=500)
    enabled: bool = True


class AdminUserPatchRequest(BaseModel):
    display_name: Optional[str] = None
    password: Optional[str] = None
    role: Optional[str] = None
    daily_ai_limit: Optional[int] = Field(default=None, ge=0, le=500)
    enabled: Optional[bool] = None


class FamilyAIAskRequest(BaseModel):
    ts_code: str = Field(..., min_length=1, max_length=24)
    question: str = Field(default="", max_length=240)
    as_of_date: Optional[str] = None


class FamilyHoldingRequest(BaseModel):
    ts_code: str = Field(..., min_length=1, max_length=24)
    cost_price: float = Field(default=0.0, ge=0.0, le=100000.0)
    shares: float = Field(default=0.0, ge=0.0, le=100000000.0)


class AdminPushConfigRequest(BaseModel):
    channel: str = Field(default="", max_length=24)
    target: str = Field(default="", max_length=512)
    enabled: bool = True


class DeskSettingsPatchRequest(BaseModel):
    execution_mode: Optional[str] = None
    kill_switch: Optional[bool] = None
    risk_per_trade_pct: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    max_single_pct: Optional[float] = Field(default=None, ge=5.0, le=50.0)
    max_total_pct: Optional[float] = Field(default=None, ge=10.0, le=100.0)
    max_daily_buy_pct: Optional[float] = Field(default=None, ge=5.0, le=100.0)
    max_daily_orders: Optional[int] = Field(default=None, ge=1, le=100)
    monthly_dd_limit_pct: Optional[float] = Field(default=None, ge=1.0, le=30.0)
    notify_wechat: Optional[bool] = None


class DeskResetRequest(BaseModel):
    initial_cash: float = Field(default=200000.0, ge=10000.0, le=50000000.0)


class DeskPlaybookRequest(BaseModel):
    ts_code: str = Field(..., min_length=1, max_length=24)
    name: str = Field(default="", max_length=64)
    thesis: str = Field(default="", max_length=400)
    invalidation: str = Field(default="", max_length=300)
    active: bool = True
    entry_mode: str = Field(default="pullback", max_length=16)
    entry_low: float = Field(default=0.0, ge=0.0)
    entry_high: float = Field(default=0.0, ge=0.0)
    tranches: int = Field(default=2, ge=1, le=3)
    planned_shares: int = Field(default=0, ge=0, le=10000000)
    stop_loss: float = Field(default=0.0, ge=0.0)
    confirm_close_stop: bool = True
    tp1_price: float = Field(default=0.0, ge=0.0)
    tp1_sell_pct: float = Field(default=50.0, ge=10.0, le=100.0)
    tp2_price: float = Field(default=0.0, ge=0.0)
    trailing_activate_pct: float = Field(default=10.0, ge=0.0, le=100.0)
    trailing_pullback_pct: float = Field(default=4.0, ge=1.0, le=30.0)
    reset_triggers: bool = False


class DeskSizeCalcRequest(BaseModel):
    entry_price: float = Field(..., gt=0.0)
    stop_loss: float = Field(..., gt=0.0)
    tp1_price: Optional[float] = Field(default=None, gt=0.0)
    risk_pct: Optional[float] = Field(default=None, ge=0.2, le=5.0)
    max_single_pct: Optional[float] = Field(default=None, ge=5.0, le=50.0)


class DeskManualOrderRequest(BaseModel):
    ts_code: str = Field(..., min_length=1, max_length=24)
    side: str = Field(..., max_length=8)
    shares: int = Field(..., ge=100, le=10000000)
    limit_price: float = Field(default=0.0, ge=0.0)
    note: str = Field(default="", max_length=200)


class DeskJournalNoteRequest(BaseModel):
    review_note: str = Field(default="", max_length=500)


class DeskExecutorAckRequest(BaseModel):
    order_id: str = Field(..., min_length=4, max_length=64)
    status: str = Field(..., max_length=16)
    filled_price: float = Field(default=0.0, ge=0.0)
    broker_order_id: str = Field(default="", max_length=80)
    broker_note: str = Field(default="", max_length=240)


class DeskAICritiqueRequest(BaseModel):
    ts_code: str = Field(..., min_length=1, max_length=24)
    thesis: str = Field(default="", max_length=400)
    invalidation: str = Field(default="", max_length=300)
    entry_price: float = Field(default=0.0, ge=0.0)
    stop_loss: float = Field(default=0.0, ge=0.0)
    tp1_price: float = Field(default=0.0, ge=0.0)


class DeskBasketItemSpec(BaseModel):
    ts_code: str = Field(..., min_length=1, max_length=24)
    ma_window: int = Field(default=20, ge=5, le=120)
    band_mode: str = Field(default="pct", max_length=12)
    lower_val: float = Field(default=3.0, ge=0.3, le=30.0)
    upper_val: float = Field(default=3.5, ge=0.3, le=40.0)
    stop_loss_pct: float = Field(default=8.0, ge=0.0, le=35.0)
    tranches: int = Field(default=2, ge=1, le=3)
    max_weight_pct: float = Field(default=20.0, ge=5.0, le=100.0)


class DeskBacktestRequest(BaseModel):
    mode: str = Field(default="single", max_length=16)  # single | basket
    ts_code: str = Field(default="512890.SH", max_length=24)
    period: str = Field(default="all", max_length=12)  # 1y | 3y | 5y | all
    initial_cash: float = Field(default=200000.0, ge=10000.0, le=50000000.0)
    rule_type: str = Field(default="ma_channel", max_length=24)  # ma_channel | box_breakout | rsi_oversold
    ma_window: int = Field(default=20, ge=5, le=120)
    band_mode: str = Field(default="pct", max_length=12)  # pct | boll
    lower_val: float = Field(default=3.0, ge=0.3, le=30.0)
    upper_val: float = Field(default=3.5, ge=0.3, le=40.0)
    tranches: int = Field(default=2, ge=1, le=3)
    stop_loss_pct: float = Field(default=8.0, ge=0.0, le=35.0)
    min_hold_days: int = Field(default=2, ge=1, le=30)
    trend_filter_ma120: bool = False
    commission_stock_bps: float = Field(default=1.5, ge=0.1, le=30.0)
    commission_stock_min: float = Field(default=5.0, ge=0.0, le=20.0)
    commission_etf_bps: float = Field(default=0.5, ge=0.05, le=20.0)
    commission_etf_min: float = Field(default=0.5, ge=0.0, le=10.0)
    slippage_bps: float = Field(default=8.0, ge=0.0, le=50.0)
    basket: List[DeskBasketItemSpec] = Field(default_factory=list)


class DeskBacktestQARequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=320)
    backtest_context: Dict[str, Any] = Field(default_factory=dict)


FAMILY_AI_SYSTEM_PROMPT = """你是一位耐心、温和、极端重视本金安全的家庭理财顾问，服务对象是偏向稳健保守的股票小白长辈。
请严格遵守以下规则：
1. 只能引用下方「已核验行情与体检事实」中出现的真实数字，绝对禁止编造任何价格、涨跌幅、市盈率、分红率或预测目标价。
2. 严禁使用晦涩专业黑话（不要提 RankIC、ICIR、夏普、MMR、CGIR、因子权重、DSL 等），全部用像“买菜、存定期、不把鸡蛋放一个篮子”一样的日常大白话解释。
3. 严禁承诺收益或给出确定性买卖指令（绝不说“稳赚”“必涨”“满仓买”），永远优先强调本金安全、不追高、不用生活急钱炒股、不轻信小道消息。
4. 按以下 3 段简洁回复（总字数控制在 220 字以内，方便长辈手机阅读）：
   • 大白话现状：一句话说明这只股目前处于什么保守等级、稳不稳、贵不贵。
   • 重点避坑提醒：点出最需要注意的 1-2 个风险（如回撤太大、近期追高、波动剧烈、分红偏低或亏损等）。
   • 保守参考思路：结合仓位纪律给出温和谨慎的建议（如“先放自选观望”“分批小仓位留意”“高风险建议回避”），并附一句“仅供参考，股市有风险，切勿盲目追高或满仓”。"""


def _resolve_server_deepseek_config() -> Optional[Dict[str, str]]:
    """Resolve server-funded LLM credentials with DeepSeek-first defaults (never sent to browsers)."""
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if ds_key:
        return {
            "provider": "DeepSeek",
            "api_key": ds_key,
            "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip(),
            "model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip(),
            "api_mode": os.getenv("DEEPSEEK_API_MODE", "chat").strip(),
        }
    oa_key = os.getenv("OPENAI_API_KEY", "").strip()
    if oa_key:
        base = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1").strip()
        model = os.getenv("ALPHAFORGE_MODEL", "deepseek-flash").strip()
        provider = "DeepSeek" if "deepseek" in base.lower() or "deepseek" in model.lower() else "云端大模型"
        return {
            "provider": provider,
            "api_key": oa_key,
            "base_url": base,
            "model": model,
            "api_mode": os.getenv("ALPHAFORGE_API_MODE", "auto").strip(),
        }
    return None


class AppRuntimeState:
    """Holds loaded MarketPanel, search index, SQLite stores, FactorRegistry, AuthStore & SkillMemory."""

    def __init__(
        self,
        data_path: Optional[str] = None,
        data_dir: Optional[str] = None,
        *,
        seed_default_watchlist: bool = True,
    ) -> None:
        self.repo_root = Path(__file__).resolve().parents[3]
        self.data_dir = resolve_data_dir(data_dir)
        self._explicit_data_path = data_path
        self._panel_lock = threading.RLock()
        self._sync_lock = threading.Lock()
        self.panels_dir = self.data_dir / "panels"
        self.data_path = self._resolve_data_path(data_path)
        self.panel: MarketPanel = self._load_panel(self.data_path)
        self.search_index = StockSearchIndex(self.panel)
        self.sync_status: Dict[str, Any] = {
            "in_progress": False,
            "auto_sync_enabled": False,
            "intraday_interval_min": 2,
            "rotation_idx": 0,
            "idle_sleep": False,
            "last_user_activity_ts": 0.0,
            "last_sync_at": "",
            "last_trade_date": fmt_date(str(self.panel.dates[-1])),
            "last_matched": 0,
            "last_source": str(self.panel.metadata.get("sync_source", "内置盘面")),
            "last_mode": "",
            "last_action": "",
            "last_error": "",
            "last_attempt_ts": 0.0,
            "last_sync_ts": 0.0,
            "last_error_ts": 0.0,
            "last_persist_slot": "",
            "last_push_date": "",
        }
        self.store = AlphaStore(self.data_dir / "cockpit_ledger.db")
        user_db = self.data_dir / "cockpit_user.db"
        self.watchlist_store = WatchlistStore(user_db)
        if seed_default_watchlist:
            self.watchlist_store.ensure_defaults(self.panel)
        self.registry = FactorRegistry(user_db)
        self.auth_store = AuthStore(user_db)
        self.auth_store.bootstrap_from_env()
        self.swing_store = SwingDeskStore(self.data_dir / "swing_desk.db")
        self.skills = self._load_skills()
        self.cpu_sem = anyio.Semaphore(3)
        self.ai_sem = anyio.Semaphore(2)

    def _resolve_data_path(self, explicit: Optional[str]) -> str:
        synced_dir, synced_date = resolve_active_synced_panel(self.panels_dir)

        if explicit and Path(explicit).exists():
            exp_p = Path(explicit).resolve()
            if exp_p.is_dir() and (exp_p / "meta.json").exists():
                exp_date = read_compact_latest_date(exp_p)
                if synced_dir is not None and synced_date > exp_date:
                    return str(synced_dir)
            return str(exp_p)

        repo_candidate: Optional[Path] = None
        repo_date = ""
        for rel in (
            "data/processed/ashare_all_compact",
            "data/processed/ashare_top500.npz",
            "data/demo/synthetic_ashare_demo.npz",
            "data/raw/a_share_daily.db",
        ):
            p = self.repo_root / rel
            if p.is_dir() and (p / "meta.json").exists():
                repo_candidate = p.resolve()
                repo_date = read_compact_latest_date(p)
                break
            if p.is_file():
                repo_candidate = p.resolve()
                break

        if synced_dir is not None and (repo_candidate is None or synced_date >= repo_date):
            return str(synced_dir)
        if repo_candidate is not None:
            return str(repo_candidate)
        return "synthetic"

    def sync_live_market(
        self,
        *,
        persist: bool = True,
        max_workers: int = 4,
        preferred_source: str = "tencent",
        fetcher: Optional[Callable[[str, float], str]] = None,
        sina_fetcher: Optional[Callable[[str, float], str]] = None,
        eastmoney_fetcher: Optional[Callable[[str, float], str]] = None,
        max_days: int = 320,
    ) -> Dict[str, Any]:
        """3-source round-robin & failover A-share sync (Tencent / EastMoney / Sina).

        Supports zero-disk in-memory hot refresh (`persist=False`) during intraday 2-min ticks
        and durable versioned SSD persistence (`persist=True`) at lunch/close checkpoints.
        """
        if not self._sync_lock.acquire(blocking=False):
            raise RuntimeError("正在联网同步行情中，请几秒后再试。")
        t0 = time.perf_counter()
        self.sync_status["in_progress"] = True
        self.sync_status["last_attempt_ts"] = time.time()
        try:
            with self._panel_lock:
                cur_panel = self.panel
            quotes, source_label = fetch_resilient_batch_quotes(
                cur_panel.symbols,
                max_workers=max_workers,
                preferred_source=preferred_source,
                tencent_fetcher=fetcher,
                sina_fetcher=sina_fetcher,
                eastmoney_fetcher=eastmoney_fetcher,
            )
            if not quotes:
                raise RuntimeError("未能从公开行情源拉取到有效股票数据，请稍后重试。")
            updated, info = build_updated_panel_from_quotes(cur_panel, quotes, source_name=source_label)
            if info["action"] != "up_to_date":
                if persist:
                    keep_days = max(int(os.getenv("ALPHAFORGE_PANEL_MAX_DAYS", str(max_days))), cur_panel.n_days + 5)
                    saved_dir = persist_synced_panel(updated, self.panels_dir, max_days=keep_days)
                    reloaded = load_panel_compact(saved_dir)
                    new_index = StockSearchIndex(reloaded)
                    with self._panel_lock:
                        self.data_path = str(saved_dir)
                        self.panel = reloaded
                        self.search_index = new_index
                else:
                    new_index = StockSearchIndex(updated)
                    with self._panel_lock:
                        self.panel = updated
                        self.search_index = new_index
            elapsed = round(time.perf_counter() - t0, 2)
            now_ts = time.time()
            now_str = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            mode_lbl = "落盘持久化" if persist else "纯内存热更"
            res = {
                "ok": True,
                **info,
                "persist": persist,
                "mode_label": mode_lbl,
                "date_min": fmt_date(str(self.panel.dates[0])),
                "date_max": fmt_date(str(self.panel.dates[-1])),
                "elapsed_sec": elapsed,
                "synced_at": now_str,
            }
            self.sync_status.update(
                {
                    "last_sync_at": now_str,
                    "last_sync_ts": now_ts,
                    "last_trade_date": res["date_max"],
                    "last_matched": int(info.get("matched", 0)),
                    "last_source": source_label,
                    "last_mode": mode_lbl,
                    "last_action": str(info.get("action", "")),
                    "last_error": "",
                    "last_error_ts": 0.0,
                }
            )
            return res
        except Exception as exc:
            self.sync_status["last_error"] = str(exc)
            self.sync_status["last_error_ts"] = time.time()
            raise
        finally:
            self.sync_status["in_progress"] = False
            self._sync_lock.release()

    @staticmethod
    def _load_panel(path_str: str) -> MarketPanel:
        p = Path(path_str)
        if p.is_dir() and (p / "meta.json").exists():
            return load_panel_compact(p)
        if p.exists() and p.suffix == ".npz":
            return load_panel_npz(p)
        if p.exists() and p.suffix == ".db":
            return load_panel_from_sqlite(p, top_n_liquid=500)
        return make_synthetic_panel(n_days=220, n_stocks=80)

    def reload_panel(self, explicit_path: Optional[str] = None) -> Dict[str, Any]:
        """Hot-reload market data snapshot from disk without restarting FastAPI."""
        target = self._resolve_data_path(explicit_path or self._explicit_data_path)
        new_panel = self._load_panel(target)
        new_index = StockSearchIndex(new_panel)
        with self._panel_lock:
            self.data_path = target
            self.panel = new_panel
            self.search_index = new_index
        return {
            "data_path": target,
            "n_stocks": int(new_panel.n_stocks),
            "n_days": int(new_panel.n_days),
            "date_min": fmt_date(str(new_panel.dates[0])),
            "date_max": fmt_date(str(new_panel.dates[-1])),
        }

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
    app_mode: Optional[str] = None,
    require_login: Optional[bool] = None,
    session_secret: Optional[str] = None,
    global_daily_ai_limit: Optional[int] = None,
    ai_cooldown_seconds: Optional[float] = None,
    auto_sync: Optional[bool] = None,
    quote_fetcher: Optional[Callable[[str, float], str]] = None,
    sina_fetcher: Optional[Callable[[str, float], str]] = None,
    eastmoney_fetcher: Optional[Callable[[str, float], str]] = None,
    index_fetcher: Optional[Callable[[str, float], str]] = None,
    ann_fetcher: Optional[Callable[[str, float], str]] = None,
    etf_kline_fetcher: Optional[Callable[[str, float], str]] = None,
    push_sender: Optional[Callable[[str, bytes, Dict[str, str]], Any]] = None,
    family_llm_factory: Optional[Callable[[Dict[str, str]], Any]] = None,
) -> FastAPI:
    expected_token = (api_token if api_token is not None else os.getenv("ALPHAFORGE_API_TOKEN", "")).strip()
    resolved_mode = (app_mode if app_mode is not None else os.getenv("ALPHAFORGE_APP_MODE", "pro")).strip().lower()
    if resolved_mode not in ("pro", "family"):
        resolved_mode = "pro"
    state = AppRuntimeState(
        data_path=data_path,
        data_dir=data_dir,
        seed_default_watchlist=(resolved_mode != "family"),
    )
    enforce_login = (
        bool(require_login)
        if require_login is not None
        else os.getenv("ALPHAFORGE_REQUIRE_LOGIN", "").strip().lower() in ("1", "true", "yes", "on")
    )
    in_pytest = bool(os.getenv("PYTEST_CURRENT_TEST"))
    env_auto = os.getenv("ALPHAFORGE_AUTO_SYNC", "").strip().lower()
    if auto_sync is not None:
        enable_auto_sync = bool(auto_sync)
    elif env_auto in ("1", "true", "yes", "on"):
        enable_auto_sync = True
    elif env_auto in ("0", "false", "no", "off"):
        enable_auto_sync = False
    else:
        enable_auto_sync = (resolved_mode == "family") and not in_pytest
    state.sync_status["auto_sync_enabled"] = enable_auto_sync
    intraday_min = max(0, min(60, int(os.getenv("ALPHAFORGE_INTRADAY_SYNC_MIN", "2"))))
    active_viewer_sec = max(60.0, float(os.getenv("ALPHAFORGE_ACTIVE_VIEWER_SEC", "600")))
    state.sync_status["intraday_interval_min"] = intraday_min
    secret = resolve_session_secret(state.data_dir, explicit=session_secret)
    global_ai_cap = (
        int(global_daily_ai_limit)
        if global_daily_ai_limit is not None
        else int(os.getenv("ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT", "100"))
    )
    cooldown_sec = (
        float(ai_cooldown_seconds)
        if ai_cooldown_seconds is not None
        else float(os.getenv("ALPHAFORGE_AI_COOLDOWN_SEC", "8.0"))
    )

    def get_current_user(request: Request) -> Optional[Dict[str, Any]]:
        cookie_val = request.cookies.get(SESSION_COOKIE_NAME, "")
        sess = verify_session(cookie_val, secret)
        if not sess:
            return None
        user = state.auth_store.get_user_public(sess["username"])
        if not user or not user["enabled"]:
            return None
        if int(sess.get("session_version", 1)) != int(user.get("session_version", 1)):
            return None
        return user

    def _client_ip(request: Request) -> str:
        xff = (request.headers.get("x-forwarded-for") or "").strip()
        if xff:
            return xff.split(",")[0].strip()[:64]
        return (request.client.host if request.client else "")[:64]

    def _storage_info() -> Dict[str, Any]:
        norm = str(state.data_dir).replace("\\", "/").lower()
        if norm.startswith("/mnt/workspace"):
            return {"storage_persistent": True, "storage_label": "云端持久化存储 (/mnt/workspace，重启不丢自选)"}
        if norm.startswith("/tmp/") or "/temp/" in norm or "/tmp" == norm:
            return {"storage_persistent": False, "storage_label": "临时目录 (/tmp，重启仅保留密文账号)"}
        return {"storage_persistent": True, "storage_label": "本地持久化目录（重启不丢数据）"}

    def _staleness_info() -> Dict[str, Any]:
        latest = str(state.panel.dates[-1])
        expected = expected_latest_trading_weekday(datetime.now(CN_TZ))
        return {
            "expected_trade_date": fmt_date(expected),
            "is_stale": bool(latest < expected),
        }

    def require_logged_in(request: Request) -> Dict[str, Any]:
        user = get_current_user(request)
        if not user:
            raise HTTPException(status_code=401, detail="请先登录专属账号后再使用此功能。")
        return user

    def _has_valid_bearer(authorization: Optional[str]) -> bool:
        if not expected_token or not authorization or not authorization.startswith("Bearer "):
            return False
        return hmac.compare_digest(authorization[7:].strip(), expected_token)

    def require_admin(request: Request, authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        if _has_valid_bearer(authorization):
            return {"username": "token_admin", "display_name": "Token Admin", "role": "admin"}
        user = get_current_user(request)
        if not user:
            raise HTTPException(status_code=401, detail="请先使用管理员账号登录。")
        if user["role"] != "admin":
            raise HTTPException(status_code=403, detail="仅管理员可执行此操作。")
        return user

    def require_auth(request: Request, authorization: Optional[str] = Header(default=None)) -> None:
        if expected_token:
            if _has_valid_bearer(authorization):
                return
            user = get_current_user(request)
            if user and user["role"] == "admin":
                return
            if not authorization or not authorization.startswith("Bearer "):
                raise HTTPException(status_code=401, detail="缺少 Bearer Token 鉴权凭据。")
            raise HTTPException(status_code=403, detail="鉴权 Token 无效。")
        if resolved_mode == "family":
            user = get_current_user(request)
            if not user or user["role"] != "admin":
                raise HTTPException(status_code=403, detail="家庭版模式下该专业管理接口仅限管理员使用。")

    stop_auto_sync = threading.Event()
    live_quote_cache: Dict[str, Tuple[float, Dict[str, Any], str]] = {}
    ann_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
    indices_cache: Dict[str, Any] = {"ts": 0.0, "data": []}

    def _resolve_push_config() -> Dict[str, Any]:
        # Prefer admin-saved SQLite config; fallback to env vars
        raw = state.watchlist_store.get_kv("family_push_config", "")
        if raw:
            try:
                cfg = json.loads(raw)
                if isinstance(cfg, dict) and cfg.get("channel") and cfg.get("target"):
                    return {
                        "channel": str(cfg["channel"]),
                        "target": str(cfg["target"]),
                        "enabled": bool(cfg.get("enabled", True)),
                        "source": "admin_panel",
                    }
            except Exception:
                pass
        env_ch = os.getenv("ALPHAFORGE_PUSH_CHANNEL", "").strip().lower()
        env_tgt = os.getenv("ALPHAFORGE_PUSH_TOKEN", "").strip() or os.getenv("ALPHAFORGE_PUSH_WEBHOOK", "").strip()
        if env_ch and env_tgt:
            return {"channel": env_ch, "target": env_tgt, "enabled": True, "source": "env"}
        return {"channel": "", "target": "", "enabled": False, "source": "none"}

    def _collect_all_family_watchlist_codes() -> List[str]:
        users, _ = state.auth_store.list_users_with_usage()
        seen: set = set()
        ordered: List[str] = []
        for u in users:
            for c in state.watchlist_store.list_codes(owner=u["username"]):
                if c not in seen:
                    seen.add(c)
                    ordered.append(c)
        return ordered

    def _send_closing_push_now() -> Dict[str, Any]:
        cfg = _resolve_push_config()
        if not cfg["enabled"] or not cfg["channel"] or not cfg["target"]:
            raise ValueError("尚未配置微信/消息推送通道（请在下方选择 PushPlus 或 Server酱 并填入 Token）。")
        target_date = str(state.panel.dates[-1])
        idx_data = fetch_major_indices(fetcher=index_fetcher) if (index_fetcher is not None or not in_pytest) else []
        wl_codes = _collect_all_family_watchlist_codes()
        title, md = build_family_push_briefing(
            state.panel,
            as_of_date=target_date,
            watchlist_codes=wl_codes,
            indices=idx_data,
        )
        return send_family_daily_push(cfg["channel"], cfg["target"], title, md, sender=push_sender)

    def _get_live_quotes_cached(codes: List[str], *, force: bool = False) -> Tuple[Dict[str, Dict[str, Any]], str]:
        """Fast-lane 8s cached single/watchlist live quote lookup (Tencent 0.06s -> Sina 0.03s)."""
        if not codes:
            return {}, ""
        can_network = (quote_fetcher is not None) or (sina_fetcher is not None) or (not in_pytest)
        if not can_network:
            return {}, ""
        now_cn = datetime.now(CN_TZ)
        if not force and quote_fetcher is None and sina_fetcher is None and not is_cn_trading_session(now_cn):
            return {}, ""

        now_ts = time.time()
        ttl = 3.0 if force else 8.0
        out: Dict[str, Dict[str, Any]] = {}
        missing: List[str] = []
        src_used = ""
        for c in codes:
            cached = live_quote_cache.get(c)
            if cached and (now_ts - cached[0]) < ttl:
                out[c] = cached[1]
                src_used = src_used or cached[2]
            else:
                missing.append(c)

        if missing:
            fetched, src = fetch_live_quotes_for_codes(
                missing,
                timeout=4.0,
                tencent_fetcher=quote_fetcher,
                sina_fetcher=sina_fetcher,
            )
            if fetched:
                src_used = src or src_used
                if len(live_quote_cache) > 600:
                    live_quote_cache.clear()
                for k, v in fetched.items():
                    live_quote_cache[k] = (now_ts, v, src)
                    out[k] = v
        return out, src_used

    def _auto_sync_worker() -> None:
        if stop_auto_sync.wait(15.0):
            return
        while not stop_auto_sync.is_set():
            try:
                now_cn = datetime.now(CN_TZ)
                last_date = str(state.panel.dates[-1])
                action, slot = decide_dual_lane_sync_action(
                    now_cn,
                    last_date,
                    float(state.sync_status.get("last_sync_ts") or 0.0),
                    str(state.sync_status.get("last_persist_slot") or ""),
                    float(state.sync_status.get("last_error_ts") or 0.0),
                    intraday_interval_min=intraday_min,
                    error_backoff_sec=1800.0,
                    last_user_activity_ts=float(state.sync_status.get("last_user_activity_ts") or 0.0),
                    active_user_window_sec=active_viewer_sec,
                )
                state.sync_status["idle_sleep"] = slot == "idle_no_viewer"
                if action in ("memory_sync", "persist_sync"):
                    is_persist = action == "persist_sync"
                    if is_persist:
                        pref_src = "tencent"
                    else:
                        rot_i = int(state.sync_status.get("rotation_idx") or 0)
                        pref_src = INTRADAY_SOURCE_ROTATION[rot_i % len(INTRADAY_SOURCE_ROTATION)]
                        state.sync_status["rotation_idx"] = rot_i + 1
                    res = state.sync_live_market(
                        persist=is_persist,
                        max_workers=4,
                        preferred_source=pref_src,
                        fetcher=quote_fetcher,
                        sina_fetcher=sina_fetcher,
                        eastmoney_fetcher=eastmoney_fetcher,
                    )
                    if is_persist and slot:
                        state.sync_status["last_persist_slot"] = slot
                    logger.info(
                        "Dual-lane auto-sync [%s via %s (pref=%s)]: %s (%s/%s stocks, %.2fs)",
                        res.get("mode_label"),
                        res.get("last_source", res.get("source")),
                        pref_src,
                        res.get("date_max"),
                        res.get("matched"),
                        res.get("n_stocks"),
                        res.get("elapsed_sec", 0.0),
                    )
                    # Trigger daily 15:15 WeChat closing briefing once after official close persist!
                    if slot.endswith("_close"):
                        today_str = now_cn.strftime("%Y%m%d")
                        if state.sync_status.get("last_push_date") != today_str:
                            cfg = _resolve_push_config()
                            if cfg["enabled"] and cfg["channel"] and cfg["target"]:
                                try:
                                    _send_closing_push_now()
                                    state.sync_status["last_push_date"] = today_str
                                    logger.info("Sent daily WeChat closing briefing (%s)", cfg["channel"])
                                except Exception as p_exc:
                                    logger.warning("Daily closing push failed: %s", p_exc)
            except Exception as exc:
                logger.warning("Auto-sync attempt skipped/failed (30-min backoff): %s", exc)
            # Check every 30s so 2-min active-viewer ticks and 11:32 / 15:08 checkpoints stay punctual
            if stop_auto_sync.wait(30.0):
                break

    def _desk_collect_quotes_and_meta(
        codes: Sequence[str], *, force_live: bool = False
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
        """Resolve latest prices + risk-gate metadata (ST, suspended, pct_chg, amount_wan, ex_div_ratio)."""
        uniq = sorted({str(c).strip().upper() for c in codes if c})
        if not uniq:
            return {}, {}
        prices: Dict[str, float] = {}
        meta: Dict[str, Dict[str, Any]] = {}
        d_idx = state.panel.n_days - 1
        prev_idx = max(0, d_idx - 1)
        sym_set = {str(s) for s in state.panel.symbols}
        for c in uniq:
            if c in sym_set:
                si = state.panel.symbol_index(c)
                v = safe_float(state.panel.fields["raw_close"][d_idx, si])
                prev_raw = safe_float(state.panel.fields["raw_close"][prev_idx, si])
                pre_c = safe_float(state.panel.fields["raw_pre_close"][d_idx, si])
                amt_qian = safe_float(state.panel.fields["amount"][d_idx, si])
                if v and v > 0:
                    prices[c] = v
                ex_r = (prev_raw / pre_c) if (prev_raw and pre_c and pre_c > 0) else 1.0
                meta[c] = {
                    "is_st": bool(state.panel.is_st[d_idx, si]),
                    "is_suspended": bool(state.panel.is_suspended[d_idx, si]),
                    "pct_chg": safe_float(state.panel.fields["pct_chg"][d_idx, si]),
                    "daily_amount_wan": (amt_qian / 10.0) if amt_qian is not None else None,
                    "ex_div_ratio": ex_r,
                }
        etf_codes = [c for c in uniq if is_etf_code(c)]
        live_targets = uniq if (force_live or is_cn_trading_session(datetime.now(CN_TZ))) else etf_codes
        if live_targets:
            lq, _ = _get_live_quotes_cached(
                live_targets, force=force_live or bool(etf_codes and not is_cn_trading_session(datetime.now(CN_TZ)))
            )
            for c, q in lq.items():
                v = safe_float(q.get("raw_close"))
                if v and v > 0:
                    prices[c] = v
                m = dict(meta.get(c) or {})
                lq_pre = safe_float(q.get("raw_pre_close"))
                if c in sym_set and lq_pre and lq_pre > 0:
                    panel_last = safe_float(state.panel.fields["raw_close"][d_idx, state.panel.symbol_index(c)])
                    if panel_last and panel_last > 0:
                        m["ex_div_ratio"] = panel_last / lq_pre
                if safe_float(q.get("pct_chg")) is not None:
                    m["pct_chg"] = safe_float(q.get("pct_chg"))
                if safe_float(q.get("amount")) is not None:
                    m["daily_amount_wan"] = float(q["amount"]) / 10.0
                nm = str(q.get("name") or "")
                if "ST" in nm.upper():
                    m["is_st"] = True
                meta[c] = m
        return prices, meta

    def _desk_collect_prices(codes: Sequence[str], *, force_live: bool = False) -> Dict[str, float]:
        prices, _ = _desk_collect_quotes_and_meta(codes, force_live=force_live)
        return prices

    def _desk_notify_triggered_orders(orders: List[Dict[str, Any]]) -> None:
        if not orders:
            return
        d_cfg = state.swing_store.get_settings()
        if not d_cfg["notify_wechat"]:
            return
        p_cfg = _resolve_push_config()
        if not p_cfg["enabled"] or not p_cfg["channel"] or not p_cfg["target"]:
            return
        lines = ["### 📈 波段交易台条件触发提醒", ""]
        for o in orders:
            side_cn = "🟢 买入" if o["side"] == "BUY" else "🔴 卖出"
            st_cn = "待你审批（点链接批准）" if o["status"] == "pending_approval" else (
                "已入 MiniQMT 队列" if o["status"] == "queued_live" else "模拟盘已成交"
            )
            lines.append(
                f"- **{side_cn} {o['name']}（{o['ts_code']}）** `{o['shares']}` 股 @ `{o['limit_price']}` · {st_cn}\n"
                f"  触发原因：{o['reason_text']}"
            )
        lines.append("\n> 请打开管理员波段交易台 `/desk` 核对或一键审批。")
        try:
            send_family_daily_push(
                p_cfg["channel"],
                p_cfg["target"],
                f"波段台触发 {len(orders)} 条条件单",
                "\n".join(lines),
                sender=push_sender,
            )
        except Exception as exc:
            logger.warning("Desk WeChat trigger alert failed: %s", exc)

    def _desk_monitor_worker() -> None:
        """Lightweight 15s intraday monitor ONLY for the admin's active swing playbooks (5-20 codes)."""
        if stop_auto_sync.wait(20.0):
            return
        while not stop_auto_sync.is_set():
            try:
                now_cn = datetime.now(CN_TZ)
                if is_cn_trading_session(now_cn):
                    cfg = state.swing_store.get_settings()
                    pbs = [p for p in state.swing_store.list_playbooks() if p["active"]]
                    if (not cfg["kill_switch"]) and pbs:
                        codes = list({p["ts_code"] for p in pbs} | {pos["ts_code"] for pos in state.swing_store.list_positions()})
                        pmap, qmeta = _desk_collect_quotes_and_meta(codes, force_live=False)
                        td = now_cn.strftime("%Y%m%d")
                        triggered = evaluate_swing_playbooks(
                            state.swing_store, pmap, now_cn=now_cn, trade_date=td, quote_meta=qmeta
                        )
                        if triggered:
                            logger.info("Swing desk triggered %d order(s)", len(triggered))
                            _desk_notify_triggered_orders(triggered)
            except Exception as exc:
                logger.warning("Desk monitor tick skipped: %s", exc)
            if stop_auto_sync.wait(15.0):
                break

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        t: Optional[threading.Thread] = None
        t_desk: Optional[threading.Thread] = None
        if enable_auto_sync:
            t = threading.Thread(target=_auto_sync_worker, name="af-daily-sync", daemon=True)
            t.start()
            t_desk = threading.Thread(target=_desk_monitor_worker, name="af-desk-monitor", daemon=True)
            t_desk.start()
        try:
            yield
        finally:
            stop_auto_sync.set()
            if t is not None and t.is_alive():
                t.join(timeout=1.5)
            if t_desk is not None and t_desk.is_alive():
                t_desk.join(timeout=1.5)

    is_family_mode = resolved_mode == "family"
    app = FastAPI(
        title="AlphaForge-Agent Web API",
        version="2.4.0",
        lifespan=lifespan,
        docs_url=None if is_family_mode else "/docs",
        redoc_url=None if is_family_mode else "/redoc",
        openapi_url=None if is_family_mode else "/openapi.json",
    )
    pro_router = APIRouter()
    extra_origins = [o.strip() for o in os.getenv("ALPHAFORGE_CORS_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=extra_origins,
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.middleware("http")
    async def track_active_viewer(request: Request, call_next: Callable[..., Any]) -> Any:
        path = request.url.path
        if path.startswith("/api/v1/") and path not in ("/api/v1/auth/me", "/api/v1/auth/login", "/api/v1/auth/logout"):
            state.sync_status["last_user_activity_ts"] = time.time()
            state.sync_status["idle_sleep"] = False
        return await call_next(request)

    if enforce_login:
        public_api_paths = {"/api/v1/auth/me", "/api/v1/auth/login", "/api/v1/auth/logout"}

        @app.middleware("http")
        async def enforce_full_site_login(request: Request, call_next: Callable[..., Any]) -> Any:
            path = request.url.path
            if path.startswith("/api/v1/") and path not in public_api_paths and request.method != "OPTIONS":
                if not _has_valid_bearer(request.headers.get("authorization")) and get_current_user(request) is None:
                    return JSONResponse(status_code=401, content={"detail": "请先登录家庭专属账号后再访问。"})
            return await call_next(request)

    @app.get("/healthz")
    def get_healthz() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def get_readyz() -> Response:
        if state.panel is None or state.panel.n_stocks <= 0:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        stale = _staleness_info()
        return JSONResponse(
            status_code=200,
            content={
                "status": "ready",
                "n_stocks": int(state.panel.n_stocks),
                "date_max": fmt_date(str(state.panel.dates[-1])),
                "is_stale": stale["is_stale"],
            },
        )

    @app.get("/api/v1/auth/me")
    def get_auth_me(request: Request) -> Dict[str, Any]:
        user = get_current_user(request)
        ds_cfg = _resolve_server_deepseek_config()
        return sanitize_json(
            {
                "authenticated": user is not None,
                "user": user,
                "ai_configured": ds_cfg is not None,
                "ai_provider": ds_cfg["provider"] if ds_cfg else "",
                "ai_model": ds_cfg["model"] if ds_cfg else "",
                "global_daily_limit": global_ai_cap,
                "app_mode": resolved_mode,
                "require_login": enforce_login,
                "has_users": state.auth_store.has_any_users(),
            }
        )

    @app.post("/api/v1/auth/login")
    def post_auth_login(req: LoginRequest, request: Request, response: Response) -> Dict[str, Any]:
        ip = _client_ip(request)
        try:
            state.auth_store.check_login_locked(req.username, ip)
        except LoginLockedError as exc:
            raise HTTPException(
                status_code=429,
                detail=str(exc),
                headers={"Retry-After": str(exc.retry_after)},
            ) from exc

        user = state.auth_store.authenticate(req.username, req.password)
        if not user:
            fail_cnt, rem = state.auth_store.record_login_failure(req.username, ip, max_attempts=5, lock_seconds=900)
            if rem <= 0:
                raise HTTPException(
                    status_code=429,
                    detail="连续输错 5 次，账号已临时锁定 15 分钟，请稍后再试或联系管理员重置密码。",
                    headers={"Retry-After": "900"},
                )
            raise HTTPException(
                status_code=401,
                detail=f"账号或密码错误，或账号已被停用（连续失败 {fail_cnt}/5 次，剩余 {rem} 次机会）。",
            )

        state.auth_store.clear_login_failures(req.username, ip)
        max_age = int(req.remember_days) * 86400
        token = sign_session(
            user["username"],
            user["role"],
            secret,
            session_version=int(user.get("session_version", 1)),
            max_age_sec=max_age,
        )
        is_https = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            max_age=max_age,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        full_user = state.auth_store.get_user_public(user["username"])
        return sanitize_json({"authenticated": True, "user": full_user})

    @app.post("/api/v1/auth/logout")
    def post_auth_logout(response: Response) -> Dict[str, Any]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.get("/api/v1/admin/users", dependencies=[Depends(require_admin)])
    def get_admin_users() -> Dict[str, Any]:
        users, global_used = state.auth_store.list_users_with_usage()
        stale = _staleness_info()
        stor = _storage_info()
        return sanitize_json(
            {
                "users": users,
                "global_used_today": global_used,
                "global_daily_limit": global_ai_cap,
                "panel_date_max": fmt_date(str(state.panel.dates[-1])),
                "n_stocks": int(state.panel.n_stocks),
                "is_stale": stale["is_stale"],
                "expected_trade_date": stale["expected_trade_date"],
                "is_trading_session": is_cn_trading_session(datetime.now(CN_TZ)),
                "fast_poll_sec": 10,
                "storage_persistent": stor["storage_persistent"],
                "storage_label": stor["storage_label"],
                "sync_status": dict(state.sync_status),
            }
        )

    @app.post("/api/v1/admin/users", dependencies=[Depends(require_admin)])
    def post_admin_user(req: AdminUserCreateRequest) -> Dict[str, Any]:
        try:
            u = state.auth_store.create_or_update_user(
                req.username,
                display_name=req.display_name,
                password=req.password,
                role=req.role,
                daily_ai_limit=req.daily_ai_limit,
                enabled=req.enabled,
            )
            return sanitize_json({"user": u})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/v1/admin/users/{username}", dependencies=[Depends(require_admin)])
    def patch_admin_user(username: str, req: AdminUserPatchRequest) -> Dict[str, Any]:
        existing = state.auth_store.get_user_public(username)
        if not existing:
            raise HTTPException(status_code=404, detail=f"未找到账号：{username}")
        try:
            u = state.auth_store.create_or_update_user(
                username,
                display_name=req.display_name if req.display_name is not None else existing["display_name"],
                password=req.password,
                role=req.role if req.role is not None else existing["role"],
                daily_ai_limit=req.daily_ai_limit if req.daily_ai_limit is not None else existing["daily_ai_limit"],
                enabled=req.enabled if req.enabled is not None else existing["enabled"],
            )
            return sanitize_json({"user": u})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/market/reload", dependencies=[Depends(require_admin)])
    def post_market_reload() -> Dict[str, Any]:
        try:
            info = state.reload_panel()
            return sanitize_json({"ok": True, **info})
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"盘面数据重载失败：{exc}") from exc

    @app.post("/api/v1/market/sync", dependencies=[Depends(require_admin)])
    async def post_market_sync() -> Dict[str, Any]:
        try:
            with anyio.fail_after(45.0):
                res = await anyio.to_thread.run_sync(
                    lambda: state.sync_live_market(
                        persist=True,
                        max_workers=6,
                        fetcher=quote_fetcher,
                        sina_fetcher=sina_fetcher,
                        eastmoney_fetcher=eastmoney_fetcher,
                    )
                )
            return sanitize_json(res)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="联网同步超时，请稍后再试。") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409 if "正在" in str(exc) else 502, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"联网同步行情失败：{exc}") from exc

    @app.get("/api/v1/admin/push", dependencies=[Depends(require_admin)])
    def get_admin_push() -> Dict[str, Any]:
        cfg = _resolve_push_config()
        # Never return raw token back to browser — return masked preview only
        raw_t = cfg["target"]
        masked = (raw_t[:4] + "****" + raw_t[-4:]) if len(raw_t) > 10 else ("****" if raw_t else "")
        return sanitize_json(
            {
                "configured": bool(cfg["channel"] and cfg["target"]),
                "enabled": cfg["enabled"],
                "channel": cfg["channel"],
                "target_masked": masked,
                "source": cfg["source"],
                "last_push_date": state.sync_status.get("last_push_date", ""),
            }
        )

    @app.post("/api/v1/admin/push", dependencies=[Depends(require_admin)])
    def post_admin_push(req: AdminPushConfigRequest) -> Dict[str, Any]:
        ch = (req.channel or "").strip().lower()
        tgt = (req.target or "").strip()
        if not ch:
            state.watchlist_store.set_kv("family_push_config", "")
            return {"ok": True, "configured": False}
        if ch not in ("pushplus", "serverchan", "wecom", "feishu"):
            raise HTTPException(status_code=400, detail="推送通道仅支持 pushplus / serverchan / wecom / feishu。")
        if not tgt:
            existing = _resolve_push_config()
            tgt = existing.get("target", "")
        if not tgt:
            raise HTTPException(status_code=400, detail="请填写推送 Token 或 Webhook 地址。")
        state.watchlist_store.set_kv(
            "family_push_config",
            json.dumps({"channel": ch, "target": tgt, "enabled": bool(req.enabled)}, ensure_ascii=False),
        )
        return {"ok": True, "configured": True, "channel": ch, "enabled": bool(req.enabled)}

    @app.post("/api/v1/admin/push/test", dependencies=[Depends(require_admin)])
    async def post_admin_push_test() -> Dict[str, Any]:
        try:
            res = await anyio.to_thread.run_sync(_send_closing_push_now)
            return sanitize_json(res)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"推送测试失败：{exc}") from exc

    @app.get("/api/v1/bootstrap")
    def get_bootstrap() -> Dict[str, Any]:
        panel = state.panel
        dates = [str(d) for d in panel.dates]
        default_as_of = dates[max(0, len(dates) - 16)]
        is_demo = str(panel.metadata.get("source", "")).lower().startswith("synthetic")
        snap = state.registry.active_snapshot()
        stale = _staleness_info()
        return sanitize_json(
            {
                "data_path": "" if is_family_mode else state.data_path,
                "is_demo": is_demo,
                "n_stocks": int(panel.n_stocks),
                "n_days": int(panel.n_days),
                "date_min": fmt_date(dates[0]),
                "date_max": fmt_date(dates[-1]),
                "is_stale": stale["is_stale"],
                "expected_trade_date": stale["expected_trade_date"],
                "is_trading_session": is_cn_trading_session(datetime.now(CN_TZ)),
                "fast_poll_sec": 10,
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

    @pro_router.get("/api/v1/market/overview")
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

    @pro_router.get("/api/v1/stocks/{code}/detail")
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

    def _enrich_watchlist(
        as_of_date: str,
        *,
        owner: str = "default",
        live_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        d_idx = state.panel.date_index(as_of_date)
        sym_set = {str(s) for s in state.panel.symbols}
        codes = state.watchlist_store.list_codes(owner=owner)
        holdings = state.watchlist_store.list_holdings(owner=owner) if owner != "default" else {}
        items: List[Dict[str, Any]] = []
        for code in codes:
            if code not in sym_set:
                continue
            idx = state.panel.symbol_index(code)
            cl = safe_float(state.panel.fields["raw_close"][d_idx, idx])
            pct = safe_float(state.panel.fields["pct_chg"][d_idx, idx])
            is_live = False
            lq = (live_quotes or {}).get(code)
            if lq and safe_float(lq.get("raw_close")):
                cl = safe_float(lq.get("raw_close"))
                if safe_float(lq.get("pct_chg")) is not None:
                    pct = safe_float(lq.get("pct_chg"))
                is_live = True
            h = holdings.get(code)
            items.append(
                {
                    "ts_code": code,
                    "name": str(state.panel.names[idx]),
                    "industry": str(state.panel.industries[idx]),
                    "close": cl,
                    "pct_chg": round(pct, 2) if pct is not None else None,
                    "is_live": is_live,
                    "holding": h,
                }
            )
        return items

    @app.get("/api/v1/watchlist")
    async def get_watchlist(request: Request, as_of: Optional[str] = None, refresh: int = 0) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        user = get_current_user(request)
        owner = user["username"] if user else "default"
        codes = state.watchlist_store.list_codes(owner=owner)
        live_q: Dict[str, Dict[str, Any]] = {}
        if codes and target_date == str(state.panel.dates[-1]):
            live_q, _ = await anyio.to_thread.run_sync(
                lambda: _get_live_quotes_cached(codes, force=bool(refresh))
            )
        return sanitize_json({"owner": owner, "items": _enrich_watchlist(target_date, owner=owner, live_quotes=live_q)})

    @app.post("/api/v1/family/watchlist/toggle")
    def post_family_watchlist_toggle(
        req: WatchlistToggleRequest,
        request: Request,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        user = require_logged_in(request)
        resolved = state.search_index.resolve_token(req.ts_code)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"未在当前行情池中找到标的：{req.ts_code}")
        owner = user["username"]
        in_wl, _ = state.watchlist_store.toggle_code(resolved, owner=owner, allow_empty=True)
        target_date = as_of or str(state.panel.dates[-1])
        return sanitize_json(
            {"ts_code": resolved, "in_watchlist": in_wl, "items": _enrich_watchlist(target_date, owner=owner)}
        )

    @app.post("/api/v1/family/watchlist/clear")
    def post_family_watchlist_clear(request: Request) -> Dict[str, Any]:
        user = require_logged_in(request)
        state.watchlist_store.clear_owner(owner=user["username"])
        return sanitize_json({"ok": True, "items": []})

    @app.post("/api/v1/family/holdings")
    async def post_family_holding(
        req: FamilyHoldingRequest,
        request: Request,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        user = require_logged_in(request)
        resolved = state.search_index.resolve_token(req.ts_code)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"未在当前行情池中找到标的：{req.ts_code}")
        owner = user["username"]
        if req.shares > 0 and req.cost_price > 0:
            state.watchlist_store.add_codes([resolved], owner=owner)
        holdings = state.watchlist_store.upsert_holding(
            owner=owner,
            ts_code=resolved,
            cost_price=req.cost_price,
            shares=req.shares,
        )
        target_date = as_of or str(state.panel.dates[-1])
        live_q, live_src = await anyio.to_thread.run_sync(lambda: _get_live_quotes_cached(list(holdings.keys())))
        health = build_family_holdings_health(
            state.panel, holdings, as_of_date=target_date, live_quotes=live_q, live_source=live_src
        )
        return sanitize_json({"ok": True, "holdings": holdings, "health": health})

    @app.get("/api/v1/family/holdings/health")
    async def get_family_holdings_health(request: Request, as_of: Optional[str] = None) -> Dict[str, Any]:
        user = require_logged_in(request)
        owner = user["username"]
        holdings = state.watchlist_store.list_holdings(owner=owner)
        target_date = as_of or str(state.panel.dates[-1])
        live_q, live_src = await anyio.to_thread.run_sync(lambda: _get_live_quotes_cached(list(holdings.keys())))
        return build_family_holdings_health(
            state.panel, holdings, as_of_date=target_date, live_quotes=live_q, live_source=live_src
        )

    @app.get("/api/v1/family/compare")
    async def get_family_compare(
        code_a: str,
        code_b: str,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        ra = state.search_index.resolve_token(code_a)
        rb = state.search_index.resolve_token(code_b)
        if not ra or not rb:
            raise HTTPException(status_code=404, detail="未找到要对比的股票，请重新选择。")
        target_date = as_of or str(state.panel.dates[-1])
        live_q, live_src = await anyio.to_thread.run_sync(lambda: _get_live_quotes_cached([ra, rb]))
        return build_family_stock_compare(
            state.panel,
            ra,
            rb,
            as_of_date=target_date,
            live_a=live_q.get(ra),
            live_b=live_q.get(rb),
            live_source=live_src,
        )

    @app.get("/api/v1/family/stocks/{code}/announcements")
    async def get_family_stock_announcements(code: str, limit: int = Query(default=5, ge=1, le=8)) -> Dict[str, Any]:
        resolved = state.search_index.resolve_token(code) or code
        now_ts = time.time()
        cached = ann_cache.get(resolved)
        if cached and (now_ts - cached[0]) < 1800.0:
            items = cached[1][:limit]
        elif ann_fetcher is not None or not in_pytest:
            items = await anyio.to_thread.run_sync(
                lambda: fetch_stock_announcements(resolved, limit=limit, fetcher=ann_fetcher)
            )
            if len(ann_cache) > 500:
                ann_cache.clear()
            ann_cache[resolved] = (now_ts, items)
        else:
            items = []
        risk_cnt = sum(1 for it in items if it.get("level") == "risk")
        return sanitize_json({"ts_code": resolved, "risk_count": risk_cnt, "items": items})

    @app.get("/api/v1/family/stocks/{code}")
    async def get_family_stock_check(
        code: str,
        request: Request,
        as_of: Optional[str] = None,
        lookback: int = Query(default=60, ge=10, le=260),
        refresh: int = Query(default=0, ge=0, le=1),
    ) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[-1])
        resolved = state.search_index.resolve_token(code) or code
        live_q: Optional[Dict[str, Any]] = None
        live_src = ""
        if target_date == str(state.panel.dates[-1]):
            lq_map, live_src = await anyio.to_thread.run_sync(
                lambda: _get_live_quotes_cached([resolved], force=bool(refresh))
            )
            live_q = lq_map.get(resolved)
        try:
            res = build_family_stock_check(
                state.panel,
                resolved,
                as_of_date=target_date,
                lookback=lookback,
                live_quote=live_q,
                live_source=live_src,
            )
            user = get_current_user(request)
            owner = user["username"] if user else "default"
            wl = set(state.watchlist_store.list_codes(owner=owner))
            res["in_watchlist"] = res["quote"]["ts_code"] in wl
            res["peers"] = find_same_industry_peers(state.panel, res["quote"]["ts_code"], as_of_date=target_date, limit=4)
            return res
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"未找到该股票：{exc}") from exc

    @app.get("/api/v1/family/picks")
    def get_family_picks(
        as_of: Optional[str] = None,
        mode: str = Query(default="defensive_value"),
        top_k: int = Query(default=5, ge=3, le=10),
    ) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[-1])
        clean_mode = mode if mode in ("defensive_value", "low_vol") else "defensive_value"
        return build_family_steady_picks(state.panel, as_of_date=target_date, mode=clean_mode, top_k=top_k)

    @app.get("/api/v1/family/daily-review")
    async def get_family_daily_review(as_of: Optional[str] = None) -> Dict[str, Any]:
        target_date = as_of or str(state.panel.dates[-1])
        idx_data: List[Dict[str, Any]] = []
        should_fetch_idx = (index_fetcher is not None) or (not in_pytest)
        if should_fetch_idx:
            now_ts = time.time()
            idx_ttl = 10.0 if is_cn_trading_session(datetime.now(CN_TZ)) else 600.0
            if now_ts - float(indices_cache["ts"]) > idx_ttl or not indices_cache["data"]:
                fetched = await anyio.to_thread.run_sync(lambda: fetch_major_indices(fetcher=index_fetcher))
                if fetched:
                    indices_cache["ts"] = now_ts
                    indices_cache["data"] = fetched
            idx_data = list(indices_cache["data"])
        return build_family_daily_review(state.panel, as_of_date=target_date, indices=idx_data)

    @app.post("/api/v1/family/ai/ask")
    async def post_family_ai_ask(
        req: FamilyAIAskRequest,
        request: Request,
    ) -> Dict[str, Any]:
        user = require_logged_in(request)
        cfg = _resolve_server_deepseek_config()
        if not cfg:
            raise HTTPException(
                status_code=503,
                detail="管理员暂未在服务端配置 DeepSeek API 密钥，基础体检与红绿灯功能可继续免费使用。",
            )
        target_date = req.as_of_date or str(state.panel.dates[-1])
        try:
            detail = build_family_stock_check(
                state.panel,
                req.ts_code,
                as_of_date=target_date,
                lookback=30,
            )
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"未找到该股票：{exc}") from exc

        q = detail["quote"]
        h = detail["health"]
        clean_q = (req.question or "").strip() or f"请用大白话讲讲{q['name']}现在处于什么位置、主要有什么风险？"

        try:
            usage_id, used_today, daily_limit = state.auth_store.consume_ai_quota(
                user["username"],
                global_daily_limit=global_ai_cap,
                cooldown_seconds=cooldown_sec,
                ts_code=str(q["ts_code"]),
                question_preview=clean_q,
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except QuotaExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

        rule_lines = [
            f"- {r['name']}（权重{r['weight']}%）：{r['status_label']}（得分 {r.get('points', '--')}/{r['weight']}，{r['observed']}；{r['note']}）"
            for r in (detail.get("rules") or [])
        ]
        pros_txt = "；".join(f"{p['title']}（{p['note']}）" for p in (h.get("pros") or [])) or "整体均衡"
        cons_txt = "；".join(f"{c['title']}（{c['note']}）" for c in (h.get("cons") or [])) or "暂无明显硬伤"
        risk_txt = "、".join(rf["label"] for rf in (h.get("risk_flags") or [])) or "无硬风控红线"
        facts = (
            f"股票：{q['name']}（{q['ts_code']}，{q['industry']}行业）\n"
            f"数据日期：{q['as_of_formatted']}\n"
            f"最新收盘价：{q['close']} 元，当日涨跌：{q['pct_chg']}%\n"
            f"市盈率 PE：{q['pe_ttm']}，市净率 PB：{q['pb']}，隐含 ROE：{q.get('implied_roe')}%\n"
            f"股息率：{q['dv_ttm']}%，隐含分红支付率：{q.get('payout_ratio')}%，换手率：{q['turnover']}%\n"
            f"近120日下行波动率：{q.get('downside_vol')}%，120日最大回撤：{q.get('max_dd_120')}%，下行Beta：{q.get('downside_beta')}，索提诺比率：{q.get('sortino_120')}\n"
            f"两层五维保守评分：{h['score']}/100（等级：{h['grade_label']}；{h['verdict']}）\n"
            f"偏保守仓位纪律：{h.get('position_cap', '')}；操作建议：{h.get('action_guide', '')}\n"
            f"硬风控门禁标识：{risk_txt}\n"
            f"主要优点：{pros_txt}\n"
            f"主要风险与短板：{cons_txt}\n"
            f"五大正交维度细分：\n" + "\n".join(rule_lines)
        )
        messages = [
            {"role": "system", "content": FAMILY_AI_SYSTEM_PROMPT},
            {"role": "user", "content": f"【已核验行情与体检事实】\n{facts}\n\n【家人提问】\n{clean_q}"},
        ]

        def _exec() -> str:
            if family_llm_factory is not None:
                backend = family_llm_factory(cfg)
            else:
                backend = OpenAICompatBackend(
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    api_mode=cfg["api_mode"],
                    temperature=0.2,
                    max_tokens=600,
                    timeout=45.0,
                )
            text, _ = backend.generate(messages, temperature=0.2, max_tokens=600)
            return text

        try:
            async with state.ai_sem:
                with anyio.fail_after(50.0):
                    answer = await anyio.to_thread.run_sync(_exec)
        except TimeoutError as exc:
            state.auth_store.refund_ai_quota(usage_id)
            raise HTTPException(status_code=504, detail="AI 顾问响应超时，未扣除本次额度，请稍后再试。") from exc
        except Exception as exc:
            state.auth_store.refund_ai_quota(usage_id)
            safe_msg = str(exc).replace(cfg["api_key"], "***") if cfg["api_key"] else str(exc)
            raise HTTPException(status_code=502, detail=f"AI 顾问暂时繁忙（未扣次）：{safe_msg}") from exc

        return sanitize_json(
            {
                "answer": answer or "暂未收到有效回答，请稍后再试。",
                "provider": cfg["provider"],
                "ts_code": q["ts_code"],
                "as_of_formatted": q["as_of_formatted"],
                "used_today": used_today,
                "daily_limit": daily_limit,
                "remaining_today": max(0, daily_limit - used_today),
            }
        )

    @pro_router.post("/api/v1/watchlist/toggle", dependencies=[Depends(require_auth)])
    def post_watchlist_toggle(req: WatchlistToggleRequest, as_of: Optional[str] = None) -> Dict[str, Any]:
        resolved = state.search_index.resolve_token(req.ts_code)
        if not resolved:
            raise HTTPException(status_code=404, detail=f"未在当前行情池中找到标的：{req.ts_code}")
        in_wl, _ = state.watchlist_store.toggle_code(resolved)
        target_date = as_of or str(state.panel.dates[max(0, state.panel.n_days - 16)])
        return sanitize_json({"ts_code": resolved, "in_watchlist": in_wl, "items": _enrich_watchlist(target_date)})

    @pro_router.post("/api/v1/watchlist/import", dependencies=[Depends(require_auth)])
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

    @pro_router.delete("/api/v1/watchlist/{code}", dependencies=[Depends(require_auth)])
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

    @pro_router.post("/api/v1/recommendations")
    def post_recommendations(req: RecommendRequest) -> Dict[str, Any]:
        snap = state.registry.active_snapshot()
        try:
            rec = _run_rec(req, snap)
            return _format_rec_payload(rec, state.panel, req.as_of_date, snap)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"智能选股计算失败：{exc}") from exc

    @pro_router.post("/api/v1/counterfactuals/why-not")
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

    @pro_router.post("/api/v1/counterfactuals/reweight")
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
    @pro_router.get("/api/v1/factors")
    def get_factors() -> Dict[str, Any]:
        return state.registry.list_state()

    @pro_router.post("/api/v1/factors/preview-impact", dependencies=[Depends(require_auth)])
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

    @pro_router.post("/api/v1/factors/admit", dependencies=[Depends(require_auth)])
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

    @pro_router.patch("/api/v1/factors/{factor_id}", dependencies=[Depends(require_auth)])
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

    @pro_router.post("/api/v1/factors/rollback", dependencies=[Depends(require_auth)])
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
    @pro_router.post("/api/v1/backtests", dependencies=[Depends(require_auth)])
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

    @pro_router.post("/api/v1/backtests/repair", dependencies=[Depends(require_auth)])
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

    @pro_router.get("/api/v1/skills")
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

    @pro_router.get("/api/v1/benchmarks")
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

    @pro_router.get("/api/v1/replays")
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

    @pro_router.post("/api/v1/digests")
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

    @pro_router.post("/api/v1/digests/push", dependencies=[Depends(require_auth)])
    def post_digest_push(req: DigestPushRequest) -> Dict[str, Any]:
        rec = state.watchlist_store.get_digest(req.digest_id)
        if not rec:
            raise HTTPException(status_code=404, detail="未找到对应的日报内容，请先重新生成。")
        try:
            title = f"智选量化 · A股盘后体检日报 ({fmt_date(rec['as_of_date'])})"
            return sanitize_json(push_digest_webhook(req.webhook_url, title, rec["markdown"], req.channel))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"推送失败：{exc}") from exc

    @pro_router.post("/api/v1/ai/ask", dependencies=[Depends(require_auth)])
    async def post_ai_ask(req: AIAskRequest) -> Dict[str, Any]:
        client_key = req.api_key.strip()
        env_key = os.getenv("OPENAI_API_KEY", "").strip()
        env_base = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1").strip()
        env_model = os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B").strip()

        # Security invariant: when using server-side OPENAI_API_KEY / DEEPSEEK_API_KEY, NEVER allow client to redirect base_url!
        if not client_key:
            ds_fallback = _resolve_server_deepseek_config()
            if not env_key and ds_fallback:
                env_key = ds_fallback["api_key"]
                env_base = ds_fallback["base_url"]
                env_model = ds_fallback["model"]
            if not env_key:
                raise HTTPException(
                    status_code=400,
                    detail="未提供 API Key 且服务端未配置 OPENAI_API_KEY / DEEPSEEK_API_KEY，请在设置面板填入密钥或配置环境变量。",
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

    if not is_family_mode:
        app.include_router(pro_router)

    # ---------- Admin-Only Low-Frequency Discretionary Swing Desk APIs ----------
    desk_router = APIRouter(prefix="/api/v1/desk", dependencies=[Depends(require_admin)])

    def _resolve_desk_asset_meta(raw_code: str) -> Tuple[str, str, str, str]:
        up = (raw_code or "").strip().upper()
        if up in ETF_BY_CODE:
            m = ETF_BY_CODE[up]
            return m["ts_code"], m["name"], "etf", m["category"]
        # Match bare 6-digit ETF code like 510300
        for e in CURATED_SWING_ETFS:
            if e["ts_code"].startswith(f"{up}."):
                return e["ts_code"], e["name"], "etf", e["category"]
        resolved = state.search_index.resolve_token(raw_code)
        if resolved:
            idx = state.panel.symbol_index(resolved)
            return resolved, str(state.panel.names[idx]), "stock", str(state.panel.industries[idx])
        raise HTTPException(status_code=404, detail=f"未在 A 股池或 30 只主流 ETF 中找到标的：{raw_code}")

    @desk_router.get("/overview")
    async def get_desk_overview() -> Dict[str, Any]:
        td = str(state.panel.dates[-1])
        pbs = state.swing_store.list_playbooks()
        poss = state.swing_store.list_positions(td)
        codes = list({p["ts_code"] for p in pbs} | {pos["ts_code"] for pos in poss})
        pmap = await anyio.to_thread.run_sync(lambda: _desk_collect_prices(codes, force_live=False))
        summary = build_desk_portfolio_summary(state.swing_store, pmap, trade_date=td)
        pos_by_code = {p["ts_code"]: p for p in summary["positions"]}
        enriched_pbs: List[Dict[str, Any]] = []
        for pb in pbs:
            c = pb["ts_code"]
            px = pmap.get(c)
            pos = pos_by_code.get(c)
            enriched_pbs.append(
                {
                    **pb,
                    "current_price": round(px, 3 if pb["asset_type"] == "etf" else 2) if px else None,
                    "position": pos,
                }
            )
        p_cfg = _resolve_push_config()
        return sanitize_json(
            {
                **summary,
                "playbooks": enriched_pbs,
                "etf_catalog": list(CURATED_SWING_ETFS),
                "default_basket": list(DEFAULT_COMPLEMENTARY_BASKET),
                "as_of_date": fmt_date(td),
                "panel_date_min": fmt_date(str(state.panel.dates[0])),
                "panel_n_days": int(state.panel.n_days),
                "is_trading_session": is_cn_trading_session(datetime.now(CN_TZ)),
                "push_configured": bool(p_cfg["enabled"] and p_cfg["channel"] and p_cfg["target"]),
                "ai_configured": _resolve_server_deepseek_config() is not None,
            }
        )

    @desk_router.get("/search")
    def get_desk_search(q: str = "", limit: int = Query(default=14, ge=1, le=40)) -> Dict[str, Any]:
        td = str(state.panel.dates[-1])
        items = search_desk_universe(q, state.panel, state.search_index, as_of_date=td, limit=limit)
        return sanitize_json({"items": items})

    @desk_router.get("/asset/{code}")
    async def get_desk_asset(
        code: str,
        count: int = Query(default=140, ge=30, le=260),
        refresh: int = Query(default=0, ge=0, le=1),
    ) -> Dict[str, Any]:
        ts_code, name, asset_type, category = _resolve_desk_asset_meta(code)
        td = str(state.panel.dates[-1])
        decimals = 3 if asset_type == "etf" else 2
        if asset_type == "etf":
            bars = await anyio.to_thread.run_sync(
                lambda: fetch_etf_daily_bars(ts_code, count=count, fetcher=etf_kline_fetcher)
            )
        else:
            bars = build_panel_stock_bars(state.panel, ts_code, as_of_date=td, count=count)

        lq_map, live_src = await anyio.to_thread.run_sync(
            lambda: _get_live_quotes_cached([ts_code], force=bool(refresh) or (asset_type == "etf" and not bars))
        )
        lq = lq_map.get(ts_code)
        if lq:
            bars = overlay_live_quote_on_bars(bars, lq, decimals=decimals)
            fresh_nm = str(lq.get("name") or "").strip()
            if fresh_nm:
                name = fresh_nm

        tech = compute_swing_technicals(bars, decimals=decimals)
        pb = state.swing_store.get_playbook(ts_code)
        pos = state.swing_store.get_position(ts_code, td)
        sym_orders = [o for o in state.swing_store.list_orders(limit=100) if o["ts_code"] == ts_code][:20]
        return sanitize_json(
            {
                "asset": {
                    "ts_code": ts_code,
                    "name": name,
                    "asset_type": asset_type,
                    "category": category,
                    "is_t0": bool(ETF_BY_CODE.get(ts_code, {}).get("is_t0")),
                    "is_live": bool(lq),
                    "live_source": live_src,
                    "quote_time": str((lq or {}).get("quote_time") or ""),
                    "decimals": decimals,
                },
                "technicals": tech,
                "playbook": pb,
                "position": pos,
                "orders": sym_orders,
            }
        )

    @desk_router.post("/size-calc")
    async def post_desk_size_calc(req: DeskSizeCalcRequest) -> Dict[str, Any]:
        td = str(state.panel.dates[-1])
        poss = state.swing_store.list_positions(td)
        pmap = await anyio.to_thread.run_sync(
            lambda: _desk_collect_prices([p["ts_code"] for p in poss], force_live=False)
        )
        summary = build_desk_portfolio_summary(state.swing_store, pmap, trade_date=td)
        cfg = summary["settings"]
        return compute_risk_position_size(
            equity=float(summary["kpis"]["total_equity"]),
            risk_pct=req.risk_pct if req.risk_pct is not None else float(cfg["risk_per_trade_pct"]),
            entry_price=req.entry_price,
            stop_loss=req.stop_loss,
            tp1_price=req.tp1_price,
            max_single_pct=req.max_single_pct if req.max_single_pct is not None else float(cfg["max_single_pct"]),
            available_cash=float(cfg["cash"]),
        )

    @desk_router.patch("/settings")
    def patch_desk_settings(req: DeskSettingsPatchRequest) -> Dict[str, Any]:
        patch = {k: v for k, v in req.model_dump().items() if v is not None}
        try:
            return sanitize_json({"ok": True, "settings": state.swing_store.update_settings(patch)})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @desk_router.post("/reset")
    def post_desk_reset(req: DeskResetRequest) -> Dict[str, Any]:
        return sanitize_json({"ok": True, "settings": state.swing_store.reset_paper_account(req.initial_cash)})

    @desk_router.post("/playbooks")
    def post_desk_playbook(req: DeskPlaybookRequest) -> Dict[str, Any]:
        ts_code, name, asset_type, category = _resolve_desk_asset_meta(req.ts_code)
        payload = req.model_dump()
        payload["ts_code"] = ts_code
        payload["name"] = req.name.strip() or name
        payload["asset_type"] = asset_type
        payload["category"] = category
        pb = state.swing_store.upsert_playbook(payload)
        return sanitize_json({"ok": True, "playbook": pb})

    @desk_router.delete("/playbooks/{code}")
    def delete_desk_playbook(code: str) -> Dict[str, Any]:
        deleted = state.swing_store.delete_playbook(code)
        return sanitize_json({"ok": True, "deleted": deleted})

    @desk_router.post("/evaluate")
    async def post_desk_evaluate(use_live: int = Query(default=1, ge=0, le=1)) -> Dict[str, Any]:
        pbs = [p for p in state.swing_store.list_playbooks() if p["active"]]
        poss = state.swing_store.list_positions()
        codes = list({p["ts_code"] for p in pbs} | {pos["ts_code"] for pos in poss})
        pmap, qmeta = await anyio.to_thread.run_sync(
            lambda: _desk_collect_quotes_and_meta(codes, force_live=bool(use_live))
        )
        now_cn = datetime.now(CN_TZ)
        td = str(state.panel.dates[-1])
        triggered = evaluate_swing_playbooks(
            state.swing_store, pmap, now_cn=now_cn, trade_date=td, quote_meta=qmeta
        )
        if triggered:
            await anyio.to_thread.run_sync(lambda: _desk_notify_triggered_orders(triggered))
        return sanitize_json({"ok": True, "scanned": len(pbs), "triggered_count": len(triggered), "triggered": triggered})

    @desk_router.get("/rebalance-preview")
    async def get_desk_rebalance_preview() -> Dict[str, Any]:
        td = str(state.panel.dates[-1])
        poss = state.swing_store.list_positions(td)
        pmap = await anyio.to_thread.run_sync(
            lambda: _desk_collect_prices([p["ts_code"] for p in poss], force_live=False)
        )
        return build_desk_rebalance_diff(state.swing_store, state.panel, pmap, as_of_date=td)

    @desk_router.post("/orders/manual")
    async def post_desk_manual_order(req: DeskManualOrderRequest) -> Dict[str, Any]:
        ts_code, name, asset_type, _ = _resolve_desk_asset_meta(req.ts_code)
        cfg = state.swing_store.get_settings()
        side_u = req.side.strip().upper()
        td = str(state.panel.dates[-1])
        all_pos = state.swing_store.list_positions(td)
        codes_need = list({ts_code} | {p["ts_code"] for p in all_pos})
        pmap, qmeta_map = await anyio.to_thread.run_sync(
            lambda: _desk_collect_quotes_and_meta(codes_need, force_live=True)
        )
        ref_px = safe_float(pmap.get(ts_code))
        px = req.limit_price if req.limit_price > 0 else float(ref_px or 0.0)
        if px <= 0:
            raise HTTPException(status_code=400, detail="未获取到有效价格，请手动填入委托限价。")
        mv_tot = sum(p["shares"] * float(pmap.get(p["ts_code"]) or p["avg_cost"]) for p in all_pos)
        cur_pos = next((p for p in all_pos if p["ts_code"] == ts_code), None)
        cur_mv = (cur_pos["shares"] * float(ref_px or px)) if cur_pos else 0.0
        qm = qmeta_map.get(ts_code) or {}
        gate_err = check_pre_trade_risk_gate(
            state.swing_store,
            ts_code=ts_code,
            name=name,
            asset_type=asset_type,
            side=side_u,
            shares=req.shares,
            limit_price=px,
            ref_price=ref_px,
            trade_date=td,
            total_equity=float(cfg["cash"]) + mv_tot,
            current_pos_mv=cur_mv,
            is_st=bool(qm.get("is_st", False)),
            is_suspended=bool(qm.get("is_suspended", False)),
            pct_chg=safe_float(qm.get("pct_chg")),
            daily_amount_wan=safe_float(qm.get("daily_amount_wan")),
        )
        if gate_err is not None:
            raise HTTPException(status_code=400, detail=gate_err)

        exec_mode = "miniqmt" if cfg["execution_mode"] == "miniqmt" else "paper"
        try:
            order = state.swing_store.create_order(
                ts_code=ts_code,
                name=name,
                asset_type=asset_type,
                side=side_u,
                shares=req.shares,
                limit_price=px,
                trigger_price=px,
                reason_code="MANUAL",
                reason_text=req.note.strip() or ("主观手动买入" if side_u == "BUY" else "主观手动卖出"),
                execution_mode=exec_mode,
                trade_date=td,
            )
            return sanitize_json({"ok": True, "order": order})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @desk_router.post("/orders/{order_id}/approve")
    async def post_desk_approve_order(order_id: str) -> Dict[str, Any]:
        existing = state.swing_store.get_order(order_id)
        if not existing:
            raise HTTPException(status_code=404, detail="未找到该订单。")
        pmap = await anyio.to_thread.run_sync(lambda: _desk_collect_prices([existing["ts_code"]], force_live=True))
        td = str(state.panel.dates[-1])
        try:
            updated = state.swing_store.approve_order(
                order_id,
                live_price=pmap.get(existing["ts_code"]),
                trade_date=td,
            )
            return sanitize_json({"ok": True, "order": updated})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @desk_router.post("/orders/{order_id}/reject")
    def post_desk_reject_order(order_id: str) -> Dict[str, Any]:
        try:
            updated = state.swing_store.reject_order(order_id)
            return sanitize_json({"ok": True, "order": updated})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @desk_router.patch("/journal/{journal_id}")
    def patch_desk_journal_note(journal_id: int, req: DeskJournalNoteRequest) -> Dict[str, Any]:
        ok = state.swing_store.update_journal_note(journal_id, req.review_note)
        if not ok:
            raise HTTPException(status_code=404, detail="未找到对应复盘记录。")
        return {"ok": True}

    @desk_router.post("/backtest")
    async def post_desk_backtest(req: DeskBacktestRequest) -> Dict[str, Any]:
        """Strict real-trading A-share / ETF 7-year swing backtest (single asset OR complementary basket)."""
        td = str(state.panel.dates[-1])
        mode = (req.mode or "single").strip().lower()
        etf_cache_p = state.repo_root / "data" / "processed" / "etf_kline_7y.json"

        def _load_bars_for_code(raw_code: str) -> Tuple[str, str, str, List[Dict[str, Any]]]:
            tc, nm, atype, _ = _resolve_desk_asset_meta(raw_code)
            if atype == "etf":
                b = fetch_etf_daily_bars(tc, count=2000, fetcher=etf_kline_fetcher, etf_cache_path=etf_cache_p)
            else:
                b = build_panel_stock_bars(state.panel, tc, as_of_date=td, count=2000)
            return tc, nm, atype, b

        if mode == "basket":
            raw_specs = [s.model_dump() for s in req.basket] if req.basket else list(DEFAULT_COMPLEMENTARY_BASKET)
            if len(raw_specs) > 15:
                raise HTTPException(status_code=400, detail="单次组合回测最多支持 15 只标的。")

            def _run_basket() -> Dict[str, Any]:
                resolved_specs: List[Dict[str, Any]] = []
                bars_map: Dict[str, List[Dict[str, Any]]] = {}
                for sp in raw_specs:
                    try:
                        tc, nm, atype, b = _load_bars_for_code(str(sp["ts_code"]))
                        if len(b) >= 40:
                            resolved_specs.append({**sp, "ts_code": tc, "name": nm, "asset_type": atype})
                            bars_map[tc] = b
                    except Exception:
                        continue
                return run_basket_swing_backtest(
                    resolved_specs,
                    bars_map,
                    period=req.period,
                    initial_cash=req.initial_cash,
                    commission_stock_bps=req.commission_stock_bps,
                    commission_stock_min=req.commission_stock_min,
                    commission_etf_bps=req.commission_etf_bps,
                    commission_etf_min=req.commission_etf_min,
                    slippage_bps=req.slippage_bps,
                )

            try:
                async with state.cpu_sem:
                    with anyio.fail_after(35.0):
                        return await anyio.to_thread.run_sync(_run_basket)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        def _run_single() -> Dict[str, Any]:
            tc, nm, atype, b = _load_bars_for_code(req.ts_code)
            return run_single_swing_backtest(
                b,
                ts_code=tc,
                name=nm,
                asset_type=atype,
                is_t0=is_t0_asset(tc),
                period=req.period,
                initial_cash=req.initial_cash,
                rule_type=req.rule_type,
                ma_window=req.ma_window,
                band_mode=req.band_mode,
                lower_val=req.lower_val,
                upper_val=req.upper_val,
                tranches=req.tranches,
                stop_loss_pct=req.stop_loss_pct,
                min_hold_days=req.min_hold_days,
                trend_filter_ma120=req.trend_filter_ma120,
                commission_stock_bps=req.commission_stock_bps,
                commission_stock_min=req.commission_stock_min,
                commission_etf_bps=req.commission_etf_bps,
                commission_etf_min=req.commission_etf_min,
                slippage_bps=req.slippage_bps,
            )

        try:
            async with state.cpu_sem:
                with anyio.fail_after(25.0):
                    return await anyio.to_thread.run_sync(_run_single)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @desk_router.post("/ai/backtest-qa")
    async def post_desk_ai_backtest_qa(req: DeskBacktestQARequest) -> Dict[str, Any]:
        """DeepSeek grounded Q&A explaining backtest results, fee drag, drawdowns & tuning ideas."""
        cfg = _resolve_server_deepseek_config()
        if not cfg:
            raise HTTPException(status_code=503, detail="服务端尚未配置 DeepSeek API 密钥。")
        ctx_obj = dict(req.backtest_context or {})
        # Keep prompt concise and 100% factual (summary + fee_breakdown + per_asset + worst 5 trades)
        trades = ctx_obj.get("trades") or []
        sells = [t for t in trades if isinstance(t, dict) and t.get("side") == "SELL"]
        worst_5 = sorted(sells, key=lambda x: float(x.get("net_pnl", 0.0)))[:5]
        best_3 = sorted(sells, key=lambda x: float(x.get("net_pnl", 0.0)), reverse=True)[:3]
        compact_ctx = {
            "mode": ctx_obj.get("mode"),
            "ts_code": ctx_obj.get("ts_code"),
            "name": ctx_obj.get("name"),
            "period": f"{ctx_obj.get('period_start')} ~ {ctx_obj.get('period_end')} ({ctx_obj.get('n_bars')} bars)",
            "rule_summary": ctx_obj.get("rule_summary"),
            "fee_schedule": ctx_obj.get("fee_schedule_text"),
            "summary": ctx_obj.get("summary"),
            "fee_breakdown": ctx_obj.get("fee_breakdown"),
            "per_asset": (ctx_obj.get("per_asset") or [])[:12],
            "worst_5_closed_trades": worst_5,
            "best_3_closed_trades": best_3,
        }
        sys_p = (
            "你是一位资深、严谨、说大白话的 A 股波段量化研究员（只做归因分析与规则调优建议，绝不替用户下单）。\n"
            "严格要求：\n"
            "1. 只能引用下方回测真实统计、费用明细和成交记录中的数字，禁止编造任何未出现的数据；\n"
            "2. 重点对比「严扣费净收益 vs 毛收益 vs 一直拿着不动(Buy&Hold)」，坦诚指出这套上下轨规则合不合理、是不是被手续费/滑点或趋势单边行情吃掉了收益；\n"
            "3. 给出 2-3 条具体可落地的参数调整或选池建议（如调中轨周期、上下限宽窄、加趋势过滤或换低相关互补 ETF），控制在 350 字以内，条理清晰。"
        )

        def _call() -> str:
            if family_llm_factory is not None:
                client = family_llm_factory(cfg)
            else:
                client = OpenAICompatBackend(
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    api_mode="chat",
                    timeout=40.0,
                )
            resp = client.chat(
                [
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": f"【真实回测结果】\n{json.dumps(compact_ctx, ensure_ascii=False)}\n\n【我的问题】\n{req.question}",
                    },
                ],
                temperature=0.25,
                max_tokens=700,
            )
            return str(resp.get("content") or "").strip()

        try:
            async with state.ai_sem:
                with anyio.fail_after(45.0):
                    ans = await anyio.to_thread.run_sync(_call)
            return sanitize_json({"answer": ans or "暂无回复。", "provider": cfg["provider"]})
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="DeepSeek 响应超时，请稍后再试。") from exc
        except Exception as exc:
            safe_msg = str(exc).replace(cfg["api_key"], "***")
            raise HTTPException(status_code=502, detail=f"DeepSeek 调用失败：{safe_msg}") from exc

    @desk_router.post("/ai/critique")
    async def post_desk_ai_critique(req: DeskAICritiqueRequest) -> Dict[str, Any]:
        """Advisory-only devil's advocate review of the user's swing thesis (NEVER triggers orders)."""
        cfg = _resolve_server_deepseek_config()
        if not cfg:
            raise HTTPException(status_code=503, detail="服务端未配置 DeepSeek API 密钥。")
        ts_code, name, asset_type, category = _resolve_desk_asset_meta(req.ts_code)
        td = str(state.panel.dates[-1])
        bars = (
            await anyio.to_thread.run_sync(lambda: fetch_etf_daily_bars(ts_code, count=120, fetcher=etf_kline_fetcher))
            if asset_type == "etf"
            else build_panel_stock_bars(state.panel, ts_code, as_of_date=td, count=120)
        )
        tech = compute_swing_technicals(bars, decimals=3 if asset_type == "etf" else 2)
        facts = (
            f"标的：{name}（{ts_code}，{category}，{'ETF' if asset_type == 'etf' else 'A股'}）\n"
            f"最新价：{tech.get('latest_price')}，趋势：{tech.get('trend_tag')}，MA20：{tech.get('ma20')}，MA60：{tech.get('ma60')}\n"
            f"ATR14：{tech.get('atr14')}（{tech.get('atr14_pct')}%），RSI14：{tech.get('rsi14')}，20日支撑/压力：{tech.get('support_20')}/{tech.get('resistance_20')}\n"
            f"用户计划买点：{req.entry_price or '未填'}，硬止损：{req.stop_loss or '未填'}，止盈目标1：{req.tp1_price or '未填'}\n"
            f"用户主观逻辑：{req.thesis or '未填写'}\n"
            f"用户失效条件：{req.invalidation or '未填写'}"
        )
        sys_p = (
            "你是一位严格、客观的量化风控审稿人（只负责反方挑刺，绝不替用户下达买卖指令）。"
            "请基于给定真实行情与用户的波段剧本，用简洁 3 点（共 220 字以内）指出：\n"
            "1. 逻辑盲点：这套主观判断最容易被市场证伪的 1-2 个地方；\n"
            "2. 剧本结构体检：止损是否离 ATR 波动太近容易被洗出，或盈亏比是否划算；\n"
            "3. 纪律建议：一句话提醒执行时最该防备的情绪坑（如追高、扛单、重仓）。"
        )

        def _call() -> str:
            if family_llm_factory is not None:
                client = family_llm_factory(cfg)
            else:
                client = OpenAICompatBackend(
                    base_url=cfg["base_url"],
                    api_key=cfg["api_key"],
                    model=cfg["model"],
                    api_mode="chat",
                    timeout=35.0,
                )
            resp = client.chat(
                [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"【标的数据与剧本】\n{facts}\n\n请做反方风控挑刺。"},
                ],
                temperature=0.2,
                max_tokens=500,
            )
            return str(resp.get("content") or "").strip()

        try:
            async with state.ai_sem:
                with anyio.fail_after(40.0):
                    answer = await anyio.to_thread.run_sync(_call)
            return sanitize_json({"answer": answer or "暂无建议。", "provider": cfg["provider"]})
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="风控挑刺响应超时，请稍后再试。") from exc
        except Exception as exc:
            safe_msg = str(exc).replace(cfg["api_key"], "***")
            raise HTTPException(status_code=502, detail=f"AI 调用失败：{safe_msg}") from exc

    @desk_router.get("/executor/pending")
    def get_desk_executor_pending() -> Dict[str, Any]:
        """MiniQMT Windows executor polls this endpoint for approved/queued live orders."""
        cfg = state.swing_store.get_settings()
        if cfg["kill_switch"]:
            return sanitize_json({"kill_switch": True, "orders": []})
        return sanitize_json({"kill_switch": False, "orders": state.swing_store.list_orders(status="queued_live", limit=30)})

    @desk_router.post("/executor/ack")
    def post_desk_executor_ack(req: DeskExecutorAckRequest) -> Dict[str, Any]:
        """MiniQMT Windows executor reports fill/failure status back to the ledger."""
        try:
            order = state.swing_store.ack_live_executor_order(
                order_id=req.order_id,
                status=req.status,
                filled_price=req.filled_price,
                broker_order_id=req.broker_order_id,
                broker_note=req.broker_note,
                trade_date=str(state.panel.dates[-1]),
            )
            return sanitize_json({"ok": True, "order": order})
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    app.include_router(desk_router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    _no_cache_headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
    }

    @app.get("/")
    def serve_index() -> FileResponse:
        if resolved_mode == "family" and (STATIC_DIR / "family.html").exists():
            return FileResponse(STATIC_DIR / "family.html", headers=_no_cache_headers)
        return FileResponse(STATIC_DIR / "index.html", headers=_no_cache_headers)

    @app.get("/family")
    @app.get("/family/")
    def serve_family() -> FileResponse:
        return FileResponse(STATIC_DIR / "family.html", headers=_no_cache_headers)

    @app.get("/desk", response_model=None)
    @app.get("/desk/", response_model=None)
    def serve_swing_desk(request: Request) -> Response:
        user = get_current_user(request)
        if not user:
            return RedirectResponse(url="/", status_code=302, headers=_no_cache_headers)
        if user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="仅限管理员访问低频主观波段交易台。")
        return FileResponse(STATIC_DIR / "desk.html", headers=_no_cache_headers)

    return app
