"""Deterministic web-layer quantitative analytics, discipline checklist, pinyin search, watchlist store & daily digest.

Strictly enforces immutable `as_of_date` slicing (zero temporal leakage) and wraps existing
`alphaforge.sandbox` / `alphaforge.harness` primitives without duplicating core scoring math.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import sqlite3
import ssl
import warnings
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from alphaforge.sandbox import (
    MarketPanel,
    UserPreference,
    recommend_stocks,
    score_stock,
)
from alphaforge.sandbox.scorer import PoolFactor

try:
    from pypinyin import Style as _PinyinStyle
    from pypinyin import lazy_pinyin as _lazy_pinyin
except Exception:  # pragma: no cover - optional dependency graceful fallback
    _lazy_pinyin = None
    _PinyinStyle = None

STYLE_META: Dict[str, Dict[str, str]] = {
    "defensive_value": {
        "label": "稳健红利",
        "short": "稳健红利",
        "desc": "侧重估值便宜、分红高、走势平稳的蓝筹防御股",
    },
    "balanced": {
        "label": "均衡优选",
        "short": "均衡优选",
        "desc": "兼顾估值性价比、走势稳定性与筹码健康度",
    },
    "low_vol": {
        "label": "低波防守",
        "short": "低波防守",
        "desc": "优先挑选波动小、回撤更可控的抗震型股票",
    },
    "short_reversal": {
        "label": "超跌反弹",
        "short": "超跌反弹",
        "desc": "寻找回调充分、筹码降温、短线有修复空间的标的",
    },
    "momentum": {
        "label": "趋势强势",
        "short": "趋势强势",
        "desc": "关注量价配合健康、资金关注度稳步回升的趋势股",
    },
}

DIM_META: Dict[str, Dict[str, str]] = {
    "auto": {"label": "自动补齐最弱短板", "short": "综合短板"},
    "volatility": {"label": "走势更稳健（降低波动）", "short": "走势稳定性"},
    "value": {"label": "估值更划算（低PE/高股息）", "short": "估值性价比"},
    "liquidity": {"label": "交易更冷静（避免过热换手）", "short": "筹码冷静度"},
    "price_volume": {"label": "量价配合更健康", "short": "量价健康度"},
    "reversal": {"label": "短线超跌弹性更好", "short": "短线弹性"},
}

CHANNEL_LABELS: Dict[str, str] = {
    "ch_factor_composite": "综合优选",
    "ch_style_value": "低估红利",
    "ch_style_reversal": "超跌修复",
    "ch_style_lowvol": "低波防守",
    "ch_style_pv_liq": "量价健康",
    "ch_cgir_i2i": "同类升级",
}

RISK_FLAG_LABELS: Dict[str, Tuple[str, str]] = {
    "ST_RISK_STOCK": ("ST 风险警示", "存在退市或经营风险警示，请谨慎对待"),
    "SUSPENDED": ("今日停牌", "当日停牌，暂时无法正常买卖"),
    "LIMIT_UP_UNBUYABLE": ("涨停难买", "当日封涨停板，实盘较难成交买入"),
    "LIMIT_DOWN_UNSELLABLE": ("跌停难卖", "当日封跌停板，实盘卖出流动性不足"),
    "NEW_LISTING_UNDER_60D": ("次新股", "上市未满 60 个交易日，历史走势样本较短"),
    "HIGH_FACTOR_DISPERSION": ("指标分歧偏大", "不同维度指标意见不一，建议结合细分亮点与短板综合看"),
    "LOW_FACTOR_COVERAGE": ("部分指标缺失", "部分财务或量价字段缺失，评分可信度略降"),
}

FACTOR_DISPLAY_NAME: Dict[str, str] = {
    "5日缩量短线反转": "短线超跌弹性",
    "20日低波动防御": "近20日走势稳健",
    "10日量价背离": "量价配合健康",
    "换手率降温": "筹码冷静度",
    "估值性价比(EP)": "市盈率估值划算",
    "股息率防御": "高股息分红护城河",
}

FACTOR_PLAIN_EXPLAIN: Dict[str, Tuple[str, str]] = {
    "5日缩量短线反转": ("近 5 日适度回调，短线具备一定反弹空间", "近 5 日短期涨幅偏大，追高回调压力增加"),
    "20日低波动防御": ("近 20 日股价走势平稳，抗震能力优于同行", "近 20 日股价上下震荡偏剧烈，波动偏高"),
    "10日量价背离": ("近期量价结构克制健康，未出现盲目放量虚涨", "近期量价配合度偏弱，资金分歧加大"),
    "换手率降温": ("近期换手趋于冷静，筹码锁定度较好", "近期换手率偏高，短线博弈偏拥挤"),
    "估值性价比(EP)": ("市盈率在同行业中相对便宜，具备估值安全垫", "市盈率相对行业偏贵，估值性价比偏弱"),
    "股息率防御": ("股息分红水平在同行业中靠前，防守属性强", "股息分红水平相对偏低，红利保护较弱"),
}

STRATEGY_PRESETS: List[Dict[str, str]] = [
    {
        "id": "smooth_rev_lowvol",
        "title": "平滑超跌 + 低波动",
        "tagline": "挑近期温和回调且走势稳健的个股，减少频繁换手成本",
        "expr": "rank(-decay_linear(returns, 8)) * rank(-ts_std(returns, 20))",
        "peer": "rank(-ts_delta(close, 5) / delay(close, 5))",
    },
    {
        "id": "value_pv",
        "title": "行业低估值 + 量价健康",
        "tagline": "在每个行业里选市盈率更便宜、量价不虚高的性价比标的",
        "expr": "0.6 * group_rank(1.0 / clip(pe_ttm, 3.0, 200.0)) + 0.4 * rank(-ts_corr(close, volume, 15))",
        "peer": "group_rank(1.0 / clip(pe_ttm, 3.0, 200.0))",
    },
    {
        "id": "overnight_gap",
        "title": "10日隔夜跳空温和反转",
        "tagline": "回避盲目追高开盘，用 10 日平滑捕捉隔夜情绪回归",
        "expr": "rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))",
        "peer": "rank(-ts_delta(close, 5) / delay(close, 5))",
    },
    {
        "id": "turnover_cool",
        "title": "筹码冷静 + 高股息防守",
        "tagline": "筛选近期换手降温、不再过度炒作且分红稳定的稳健股",
        "expr": "0.5 * rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001)) + 0.5 * group_rank(dv_ttm)",
        "peer": "group_rank(dv_ttm)",
    },
]

PREFERRED_DEFAULT_WATCHLIST: Tuple[str, ...] = (
    "600519.SH",
    "000001.SZ",
    "300750.SZ",
    "601318.SH",
    "600036.SH",
    "000858.SZ",
    "000333.SZ",
)


def fmt_date(d: str) -> str:
    s = str(d)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}" if len(s) == 8 else s


def safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def sanitize_json(obj: Any) -> Any:
    """Recursively normalize NumPy scalars/arrays and NaN/Inf into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(x) for x in obj]
    return str(obj)


def display_factor_name(raw_name: str) -> str:
    return FACTOR_DISPLAY_NAME.get(raw_name, raw_name)


def plain_factor_note(raw_name: str, signed_pts: float) -> str:
    if raw_name in FACTOR_PLAIN_EXPLAIN:
        pos_txt, neg_txt = FACTOR_PLAIN_EXPLAIN[raw_name]
        return pos_txt if signed_pts >= 0 else neg_txt
    return "当前处于同行业偏优水平" if signed_pts >= 0 else "当前相对同行业偏弱"


def humanize_reason(reason: str) -> str:
    m = re.match(r"^(.*?)\(分位\s*([0-9.]+)%\)$", reason.strip())
    if m:
        friendly = display_factor_name(m.group(1).strip())
        top_pct = max(1, int(round(100.0 - float(m.group(2)))))
        return f"{friendly}（前{top_pct}%）"
    for raw_k, friendly_v in FACTOR_DISPLAY_NAME.items():
        if raw_k in reason:
            reason = reason.replace(raw_k, friendly_v)
    return reason


def score_grade(score: float) -> Tuple[str, str]:
    if score >= 75:
        return "综合强势", "strong"
    if score >= 60:
        return "偏强关注", "good"
    if score >= 45:
        return "中性均衡", "neutral"
    return "偏弱谨慎", "weak"


def corr_health_label(avg_corr: float) -> str:
    if avg_corr <= 0.22:
        return "分散优秀"
    if avg_corr <= 0.35:
        return "分散良好"
    return "偏集中"


# ---------------------------------------------------------------------------
# Pinyin & Alias Search Index
# ---------------------------------------------------------------------------


def _pinyin_tokens(text: str) -> Tuple[str, str]:
    cleaned = re.sub(r"\s+", "", str(text or ""))
    if not cleaned or _lazy_pinyin is None or _PinyinStyle is None:
        return cleaned.lower(), cleaned.lower()
    try:
        full = "".join(_lazy_pinyin(cleaned)).lower()
        initials = "".join(_lazy_pinyin(cleaned, style=_PinyinStyle.FIRST_LETTER)).lower()
        return full, initials
    except Exception:
        return cleaned.lower(), cleaned.lower()


class StockSearchIndex:
    """Precomputed in-memory index supporting code, Chinese name, full pinyin, initials & industry."""

    def __init__(self, panel: MarketPanel) -> None:
        self.entries: List[Dict[str, Any]] = []
        self._by_code: Dict[str, Dict[str, Any]] = {}
        self._by_bare: Dict[str, Dict[str, Any]] = {}
        self._by_name: Dict[str, Dict[str, Any]] = {}

        for i in range(panel.n_stocks):
            code = str(panel.symbols[i])
            bare = code.split(".")[0]
            name = str(panel.names[i])
            ind = str(panel.industries[i])
            py_full, py_init = _pinyin_tokens(name)
            ind_full, ind_init = _pinyin_tokens(ind)
            row = {
                "idx": i,
                "ts_code": code,
                "bare_code": bare,
                "name": name,
                "industry": ind,
                "py_full": py_full,
                "py_init": py_init,
                "ind_full": ind_full,
                "ind_init": ind_init,
            }
            self.entries.append(row)
            self._by_code[code.upper()] = row
            self._by_bare[bare.upper()] = row
            self._by_name[name.upper()] = row

    def resolve_token(self, token: str) -> Optional[str]:
        t = token.strip().upper()
        if not t:
            return None
        if t in self._by_code:
            return self._by_code[t]["ts_code"]
        if t in self._by_bare:
            return self._by_bare[t]["ts_code"]
        if t in self._by_name:
            return self._by_name[t]["ts_code"]
        # Match 6-digit code embedded in string
        m = re.search(r"\b(\d{6})\b", t)
        if m and m.group(1) in self._by_bare:
            return self._by_bare[m.group(1)]["ts_code"]
        return None

    def search(self, query: str, panel: MarketPanel, as_of_date: str, limit: int = 12) -> List[Dict[str, Any]]:
        q = (query or "").strip().lower()
        d_idx = panel.date_index(as_of_date)
        scored: List[Tuple[int, Dict[str, Any]]] = []
        for row in self.entries:
            if not q:
                rank = 10
            else:
                code_l = row["ts_code"].lower()
                bare_l = row["bare_code"].lower()
                name_l = row["name"].lower()
                ind_l = row["industry"].lower()
                if q == bare_l or q == code_l or q == name_l:
                    rank = 0
                elif bare_l.startswith(q) or code_l.startswith(q) or name_l.startswith(q):
                    rank = 1
                elif row["py_init"].startswith(q):
                    rank = 2
                elif row["py_full"].startswith(q):
                    rank = 3
                elif q in name_l or q in code_l:
                    rank = 4
                elif q in row["py_init"] or q in row["py_full"]:
                    rank = 5
                elif q in ind_l or q in row["ind_init"] or q in row["ind_full"]:
                    rank = 6
                else:
                    continue
            scored.append((rank, row))
        scored.sort(key=lambda x: (x[0], x[1]["ts_code"]))
        out: List[Dict[str, Any]] = []
        for _, row in scored[:limit]:
            idx = row["idx"]
            out.append(
                {
                    "ts_code": row["ts_code"],
                    "name": row["name"],
                    "industry": row["industry"],
                    "py_init": row["py_init"],
                    "close": safe_float(panel.fields["raw_close"][d_idx, idx]),
                    "pct_chg": safe_float(panel.fields["pct_chg"][d_idx, idx]),
                }
            )
        return out

    def parse_batch(self, raw_text: str) -> Dict[str, Any]:
        tokens = [t.strip() for t in re.split(r"[\n,;，；\t\s]+", raw_text or "") if t.strip()]
        resolved: List[Dict[str, str]] = []
        seen: set = set()
        unresolved: List[str] = []
        for tok in tokens:
            code = self.resolve_token(tok)
            if code:
                if code not in seen:
                    seen.add(code)
                    info = self._by_code[code.upper()]
                    resolved.append(
                        {"ts_code": code, "name": info["name"], "industry": info["industry"]}
                    )
            else:
                # Ignore obvious CSV header tokens like "代码"/"股票"
                if tok not in {"代码", "股票", "股票代码", "名称", "symbol", "ts_code", "code"}:
                    unresolved.append(tok)
        return {"resolved": resolved, "unresolved": unresolved}


# ---------------------------------------------------------------------------
# Persistent SQLite Watchlist Store
# ---------------------------------------------------------------------------


def resolve_data_dir(explicit: Optional[str] = None) -> Path:
    """Resolve an absolute, CWD-independent runtime data directory for SQLite stores."""
    env_dir = explicit or os.getenv("ALPHAFORGE_DATA_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
    else:
        # <repo_root>/runs derived from package location (never shifts when CWD changes)
        p = (Path(__file__).resolve().parents[3] / "runs").resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


class WatchlistStore:
    """Lightweight SQLite store for user watchlist and daily digest history (WAL + per-call connections)."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    ts_code TEXT PRIMARY KEY,
                    sort_order INTEGER NOT NULL,
                    added_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_watchlist (
                    owner TEXT NOT NULL,
                    ts_code TEXT NOT NULL,
                    sort_order INTEGER NOT NULL,
                    added_at TEXT NOT NULL,
                    PRIMARY KEY (owner, ts_code)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS digest_history (
                    digest_id TEXT PRIMARY KEY,
                    as_of_date TEXT NOT NULL,
                    style TEXT NOT NULL,
                    markdown TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_holdings (
                    owner TEXT NOT NULL,
                    ts_code TEXT NOT NULL,
                    cost_price REAL NOT NULL DEFAULT 0,
                    shares REAL NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (owner, ts_code)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_kv (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def ensure_defaults(self, panel: MarketPanel, *, owner: str = "default") -> List[str]:
        sym_set = {str(s) for s in panel.symbols}
        existing = [c for c in self.list_codes(owner=owner) if c in sym_set]
        if existing:
            return existing
        defaults = [s for s in PREFERRED_DEFAULT_WATCHLIST if s in sym_set][:6]
        if not defaults:
            defaults = [str(s) for s in panel.symbols[:6]]
        self.replace_codes(defaults, owner=owner)
        return defaults

    def list_codes(self, *, owner: str = "default") -> List[str]:
        with closing(self._connect()) as conn:
            if owner == "default":
                rows = conn.execute("SELECT ts_code FROM watchlist ORDER BY sort_order ASC, added_at ASC").fetchall()
            else:
                rows = conn.execute(
                    "SELECT ts_code FROM user_watchlist WHERE owner = ? ORDER BY sort_order ASC, added_at ASC",
                    (owner,),
                ).fetchall()
        return [str(r[0]) for r in rows]

    def replace_codes(self, codes: Sequence[str], *, owner: str = "default") -> List[str]:
        now = datetime.now(timezone.utc).isoformat()
        dedup: List[str] = []
        seen: set = set()
        for c in codes:
            if c not in seen:
                seen.add(c)
                dedup.append(c)
        with closing(self._connect()) as conn:
            if owner == "default":
                conn.execute("DELETE FROM watchlist")
                for idx, c in enumerate(dedup):
                    conn.execute(
                        "INSERT INTO watchlist (ts_code, sort_order, added_at) VALUES (?, ?, ?)",
                        (c, idx, now),
                    )
            else:
                conn.execute("DELETE FROM user_watchlist WHERE owner = ?", (owner,))
                for idx, c in enumerate(dedup):
                    conn.execute(
                        "INSERT INTO user_watchlist (owner, ts_code, sort_order, added_at) VALUES (?, ?, ?, ?)",
                        (owner, c, idx, now),
                    )
            conn.commit()
        return dedup

    def add_codes(self, codes: Sequence[str], *, owner: str = "default") -> List[str]:
        cur = self.list_codes(owner=owner)
        seen = set(cur)
        merged = list(cur)
        for c in codes:
            if c not in seen:
                seen.add(c)
                merged.append(c)
        return self.replace_codes(merged[:40], owner=owner)

    def remove_code(self, ts_code: str, *, owner: str = "default") -> List[str]:
        cur = [c for c in self.list_codes(owner=owner) if c != ts_code]
        return self.replace_codes(cur, owner=owner)

    def clear_owner(self, *, owner: str = "default") -> List[str]:
        return self.replace_codes([], owner=owner)

    def toggle_code(
        self, ts_code: str, *, owner: str = "default", allow_empty: bool = False
    ) -> Tuple[bool, List[str]]:
        cur = self.list_codes(owner=owner)
        if ts_code in cur:
            if allow_empty or owner != "default" or len(cur) > 1:
                cur.remove(ts_code)
                return False, self.replace_codes(cur, owner=owner)
            return True, cur
        return True, self.replace_codes([ts_code] + cur[:39], owner=owner)

    def list_holdings(self, *, owner: str) -> Dict[str, Dict[str, float]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT ts_code, cost_price, shares FROM user_holdings WHERE owner = ? AND shares > 0",
                (owner,),
            ).fetchall()
        return {str(r[0]): {"cost_price": float(r[1]), "shares": float(r[2])} for r in rows}

    def upsert_holding(self, *, owner: str, ts_code: str, cost_price: float, shares: float) -> Dict[str, Dict[str, float]]:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            if shares <= 0 or cost_price <= 0:
                conn.execute("DELETE FROM user_holdings WHERE owner = ? AND ts_code = ?", (owner, ts_code))
            else:
                conn.execute(
                    """
                    INSERT INTO user_holdings (owner, ts_code, cost_price, shares, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(owner, ts_code) DO UPDATE SET
                        cost_price = excluded.cost_price,
                        shares = excluded.shares,
                        updated_at = excluded.updated_at
                    """,
                    (owner, ts_code, float(cost_price), float(shares), now),
                )
            conn.commit()
        return self.list_holdings(owner=owner)

    def get_kv(self, key: str, default: str = "") -> str:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT v FROM app_kv WHERE k = ?", (key,)).fetchone()
        return str(row[0]) if row else default

    def set_kv(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO app_kv (k, v, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(k) DO UPDATE SET v = excluded.v, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )
            conn.commit()

    def save_digest(self, as_of_date: str, style: str, markdown: str) -> str:
        digest_id = hashlib.sha256(f"{as_of_date}:{style}:{markdown}".encode("utf-8")).hexdigest()[:12]
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO digest_history (digest_id, as_of_date, style, markdown, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (digest_id, as_of_date, style, markdown, now),
            )
            conn.commit()
        return digest_id

    def get_digest(self, digest_id: str) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT digest_id, as_of_date, style, markdown, created_at FROM digest_history WHERE digest_id = ?",
                (digest_id,),
            ).fetchone()
        if not row:
            return None
        return {
            "digest_id": row[0],
            "as_of_date": row[1],
            "style": row[2],
            "markdown": row[3],
            "created_at": row[4],
        }


# ---------------------------------------------------------------------------
# Deterministic 6-Item Quantitative Discipline Checklist (Zero Lookahead)
# ---------------------------------------------------------------------------


def compute_discipline_checklist(
    panel: MarketPanel,
    ts_code: str,
    as_of_date: str,
) -> List[Dict[str, Any]]:
    """Compute 6 transparent, configurable discipline indicators strictly up to `as_of_date`.

    Returns `pass | warn | fail | unknown` with observed value, threshold, and plain Chinese note.
    Never silently penalizes missing data (`unknown`).
    """
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_date)
    # Strictly slice <= d_idx so zero future bar ever enters any check!
    close_arr = panel.fields["raw_close"][: d_idx + 1, s_idx]
    ret_arr = panel.fields["returns"][: d_idx + 1, s_idx]
    turn_arr = panel.fields["turnover"][: d_idx + 1, s_idx]

    cl = safe_float(close_arr[-1])
    ma5 = safe_float(np.nanmean(close_arr[-5:])) if close_arr.size >= 5 else None
    ma10 = safe_float(np.nanmean(close_arr[-10:])) if close_arr.size >= 10 else None
    ma20 = safe_float(np.nanmean(close_arr[-20:])) if close_arr.size >= 20 else None

    items: List[Dict[str, Any]] = []

    # 1. MA Trend Alignment (Close >= MA5 >= MA10 >= MA20)
    if cl is None or ma5 is None or ma10 is None or ma20 is None:
        items.append(
            {
                "id": "trend_ma",
                "name": "均线趋势排列",
                "status": "unknown",
                "status_label": "样本不足",
                "observed": "--",
                "threshold": "收盘 ≥ MA5 ≥ MA10 ≥ MA20",
                "note": "历史交易日不足 20 天，暂无法判断均线排列",
                "as_of": as_of_date,
            }
        )
    elif cl >= ma5 >= ma10 >= ma20:
        items.append(
            {
                "id": "trend_ma",
                "name": "均线趋势排列",
                "status": "pass",
                "status_label": "多头排列",
                "observed": f"MA5 {ma5:.2f} > MA20 {ma20:.2f}",
                "threshold": "收盘 ≥ MA5 ≥ MA10 ≥ MA20",
                "note": "短中长期均线呈多头向上排列，趋势结构偏强",
                "as_of": as_of_date,
            }
        )
    elif cl >= ma20:
        items.append(
            {
                "id": "trend_ma",
                "name": "均线趋势排列",
                "status": "warn",
                "status_label": "震荡整理",
                "observed": f"站上20日线 ({ma20:.2f})",
                "threshold": "收盘 ≥ MA5 ≥ MA10 ≥ MA20",
                "note": "股价在 20 日均线上方运行，但短期均线尚未完全理顺",
                "as_of": as_of_date,
            }
        )
    else:
        items.append(
            {
                "id": "trend_ma",
                "name": "均线趋势排列",
                "status": "fail",
                "status_label": "均线承压",
                "observed": f"低于20日线 ({ma20:.2f})",
                "threshold": "收盘 ≥ MA5 ≥ MA10 ≥ MA20",
                "note": "当前股价位于 20 日均线下方，右侧趋势偏弱",
                "as_of": as_of_date,
            }
        )

    # 2. MA5 Bias Anti-Chasing Check (0% ~ 5% ideal; >5% overextended)
    if cl is None or ma5 is None or ma5 <= 0:
        items.append(
            {
                "id": "bias_ma5",
                "name": "防追高乖离率",
                "status": "unknown",
                "status_label": "数据缺失",
                "observed": "--",
                "threshold": "0% ~ +5.0%",
                "note": "缺少 5 日均线数据",
                "as_of": as_of_date,
            }
        )
    else:
        bias5 = (cl / ma5 - 1.0) * 100.0
        if 0.0 <= bias5 <= 5.0:
            st_k, st_l, note = "pass", "位置健康", "股价紧贴 5 日均线上方，不处于短线追高区间"
        elif bias5 > 5.0:
            st_k, st_l, note = "fail", "偏高防追高", "高于 5 日均线超过 5%，短线追高容易遇回踩"
        elif bias5 >= -4.0:
            st_k, st_l, note = "warn", "温和回踩", "小幅低于 5 日均线，可观察是否企稳"
        else:
            st_k, st_l, note = "warn", "短线偏离大", "低于 5 日均线较多，关注短线情绪修复与止跌信号"
        items.append(
            {
                "id": "bias_ma5",
                "name": "防追高乖离率",
                "status": st_k,
                "status_label": st_l,
                "observed": f"{bias5:+.2f}%",
                "threshold": "0% ~ +5.0%",
                "note": note,
                "as_of": as_of_date,
            }
        )

    # 3. 20D Annualized Volatility <= 35%
    valid_ret = ret_arr[-20:][np.isfinite(ret_arr[-20:])]
    if valid_ret.size < 10:
        items.append(
            {
                "id": "vol_20d",
                "name": "20日波动稳定",
                "status": "unknown",
                "status_label": "样本不足",
                "observed": "--",
                "threshold": "年化波动 ≤ 35%",
                "note": "有效交易日不足 10 天",
                "as_of": as_of_date,
            }
        )
    else:
        ann_vol = float(np.std(valid_ret, ddof=1) * math.sqrt(252.0) * 100.0)
        if ann_vol <= 35.0:
            st_k, st_l, note = "pass", "波动稳健", "近 20 个交易日走势相对平稳，抗震性较好"
        elif ann_vol <= 50.0:
            st_k, st_l, note = "warn", "波动中等", "波动幅度适中，注意控制仓位节奏"
        else:
            st_k, st_l, note = "fail", "高波警惕", "近 20 日波动剧烈，短期净值回撤风险偏高"
        items.append(
            {
                "id": "vol_20d",
                "name": "20日波动稳定",
                "status": st_k,
                "status_label": st_l,
                "observed": f"年化 {ann_vol:.1f}%",
                "threshold": "年化波动 ≤ 35%",
                "note": note,
                "as_of": as_of_date,
            }
        )

    # 4. Industry Valuation Position (positive PE <= industry median)
    ind = str(panel.industries[s_idx])
    pe_val = safe_float(panel.fields["pe_ttm"][d_idx, s_idx])
    ind_mask = panel.industries == ind
    ind_pes = panel.fields["pe_ttm"][d_idx, ind_mask]
    pos_ind_pes = ind_pes[np.isfinite(ind_pes) & (ind_pes > 0)]
    ind_med_pe = safe_float(np.median(pos_ind_pes)) if pos_ind_pes.size > 0 else None

    if pe_val is None:
        items.append(
            {
                "id": "ind_valuation",
                "name": "行业估值位置",
                "status": "unknown",
                "status_label": "数据缺失",
                "observed": "--",
                "threshold": "正 PE ≤ 行业中位",
                "note": "暂缺市盈率快照数据，不作扣分处理",
                "as_of": as_of_date,
            }
        )
    elif pe_val <= 0:
        items.append(
            {
                "id": "ind_valuation",
                "name": "行业估值位置",
                "status": "fail",
                "status_label": "当前亏损",
                "observed": f"PE {pe_val:.1f} (亏损)",
                "threshold": "正 PE ≤ 行业中位",
                "note": "滚动净利润为负，缺少传统市盈率估值保护",
                "as_of": as_of_date,
            }
        )
    elif ind_med_pe is not None and pe_val <= ind_med_pe:
        items.append(
            {
                "id": "ind_valuation",
                "name": "行业估值位置",
                "status": "pass",
                "status_label": "估值划算",
                "observed": f"PE {pe_val:.1f} (行业中位 {ind_med_pe:.1f})",
                "threshold": "正 PE ≤ 行业中位",
                "note": f"市盈率低于「{ind}」行业中位数，具备性价比优势",
                "as_of": as_of_date,
            }
        )
    else:
        med_txt = f"{ind_med_pe:.1f}" if ind_med_pe is not None else "--"
        items.append(
            {
                "id": "ind_valuation",
                "name": "行业估值位置",
                "status": "warn",
                "status_label": "估值偏高",
                "observed": f"PE {pe_val:.1f} (行业中位 {med_txt})",
                "threshold": "正 PE ≤ 行业中位",
                "note": f"市盈率高于「{ind}」行业中位数，需依赖更高盈利增速消化",
                "as_of": as_of_date,
            }
        )

    # 5. Turnover Cooling (today turnover < prior 5D average)
    t_today = safe_float(turn_arr[-1])
    prev5 = turn_arr[-6:-1] if turn_arr.size >= 6 else turn_arr[:-1]
    prev5_valid = prev5[np.isfinite(prev5)]
    t_prev = safe_float(np.mean(prev5_valid)) if prev5_valid.size >= 3 else None

    if t_today is None or t_prev is None or t_prev <= 0:
        items.append(
            {
                "id": "turnover_cool",
                "name": "筹码换手冷静",
                "status": "unknown",
                "status_label": "数据缺失",
                "observed": "--",
                "threshold": "当日换手 < 近5日均换手",
                "note": "换手率历史窗口不足",
                "as_of": as_of_date,
            }
        )
    else:
        ratio = t_today / t_prev
        if ratio < 1.0:
            st_k, st_l, note = "pass", "筹码冷静", "当日换手低于近 5 日均值，未出现过度拥挤博弈"
        elif ratio <= 1.5:
            st_k, st_l, note = "warn", "温和放量", "成交活跃度小幅升温，关注资金承接力度"
        else:
            st_k, st_l, note = "fail", "换手过热", "换手率明显放大（>1.5倍均值），短线分歧与拥挤度升高"
        items.append(
            {
                "id": "turnover_cool",
                "name": "筹码换手冷静",
                "status": st_k,
                "status_label": st_l,
                "observed": f"{t_today:.2f}% ({ratio:.2f}x 均量)",
                "threshold": "当日换手 < 近5日均值",
                "note": note,
                "as_of": as_of_date,
            }
        )

    # 6. Tradability & A-share Hard Guardrails
    hard_blocks: List[str] = []
    if bool(panel.is_st[s_idx]):
        hard_blocks.append("ST风险股")
    if bool(panel.is_suspended[d_idx, s_idx]):
        hard_blocks.append("当日停牌")
    if bool(panel.is_limit_up[d_idx, s_idx]):
        hard_blocks.append("涨停难买")
    if bool(panel.is_limit_down[d_idx, s_idx]):
        hard_blocks.append("跌停难卖")
    if bool(panel.is_new_listing[d_idx, s_idx]):
        hard_blocks.append("上市不满60日")

    if not hard_blocks:
        items.append(
            {
                "id": "tradability",
                "name": "实盘交易安全",
                "status": "pass",
                "status_label": "正常可买",
                "observed": "无 ST / 停牌 / 涨跌停",
                "threshold": "满足 A 股实盘可成交条件",
                "note": "未触发 ST、停牌、涨跌停一字板或次新股风控拦截",
                "as_of": as_of_date,
            }
        )
    else:
        items.append(
            {
                "id": "tradability",
                "name": "实盘交易安全",
                "status": "fail",
                "status_label": "风控拦截",
                "observed": " · ".join(hard_blocks),
                "threshold": "满足 A 股实盘可成交条件",
                "note": "触发实盘交易限制或特殊风险标记，系统选股时会自动过滤",
                "as_of": as_of_date,
            }
        )

    return items


# ---------------------------------------------------------------------------
# Market Breadth & Sector Movers (Zero Lookahead)
# ---------------------------------------------------------------------------


def compute_market_overview(panel: MarketPanel, as_of_date: str) -> Dict[str, Any]:
    d_idx = panel.date_index(as_of_date)
    pct = panel.fields["pct_chg"][d_idx]
    valid_mask = np.isfinite(pct)
    valid_pct = pct[valid_mask]
    n_up = int(np.sum(valid_pct > 0.01))
    n_down = int(np.sum(valid_pct < -0.01))
    n_flat = int(valid_pct.size - n_up - n_down)
    n_limit_up = int(np.sum(panel.is_limit_up[d_idx]))
    n_limit_down = int(np.sum(panel.is_limit_down[d_idx]))
    med_pct = safe_float(np.median(valid_pct)) if valid_pct.size else 0.0
    mean_pct = safe_float(np.mean(valid_pct)) if valid_pct.size else 0.0

    # Group by industry (require >= 2 stocks in industry for reliable sector movers)
    sector_map: Dict[str, List[int]] = {}
    for i in range(panel.n_stocks):
        if valid_mask[i]:
            ind = str(panel.industries[i])
            sector_map.setdefault(ind, []).append(i)

    sector_rows: List[Dict[str, Any]] = []
    for ind, idxs in sector_map.items():
        if len(idxs) < 2:
            continue
        vals = np.array([float(pct[i]) for i in idxs], dtype=np.float64)
        avg_c = float(np.mean(vals))
        up_cnt = int(np.sum(vals > 0.01))
        best_i = idxs[int(np.argmax(vals))]
        worst_i = idxs[int(np.argmin(vals))]
        sector_rows.append(
            {
                "industry": ind,
                "count": len(idxs),
                "up_count": up_cnt,
                "avg_pct": round(avg_c, 2),
                "leader_code": str(panel.symbols[best_i]),
                "leader_name": str(panel.names[best_i]),
                "leader_pct": round(float(pct[best_i]), 2),
                "laggard_code": str(panel.symbols[worst_i]),
                "laggard_name": str(panel.names[worst_i]),
                "laggard_pct": round(float(pct[worst_i]), 2),
            }
        )

    sector_rows.sort(key=lambda r: -r["avg_pct"])
    top_sectors = sector_rows[:5]
    bottom_sectors = list(reversed(sector_rows[-5:])) if len(sector_rows) >= 5 else list(reversed(sector_rows))

    return sanitize_json(
        {
            "as_of_date": as_of_date,
            "as_of_formatted": fmt_date(as_of_date),
            "n_stocks": int(panel.n_stocks),
            "n_up": n_up,
            "n_flat": n_flat,
            "n_down": n_down,
            "n_limit_up": n_limit_up,
            "n_limit_down": n_limit_down,
            "median_pct": round(med_pct or 0.0, 2),
            "mean_pct": round(mean_pct or 0.0, 2),
            "top_sectors": top_sectors,
            "bottom_sectors": bottom_sectors,
        }
    )


# ---------------------------------------------------------------------------
# Complete Stock Detail Bundle (Quote + Bars + Scorecard + Checklist)
# ---------------------------------------------------------------------------


def build_stock_detail(
    panel: MarketPanel,
    ts_code: str,
    *,
    as_of_date: str,
    reveal_horizon: int = 10,
    lookback: int = 90,
    pool: Optional[Sequence[PoolFactor]] = None,
) -> Dict[str, Any]:
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_date)
    canonical_code = str(panel.symbols[s_idx])

    card = score_stock(
        panel,
        canonical_code,
        pool=pool,
        as_of_date=as_of_date,
        reveal_horizon=reveal_horizon,
    )
    checklist = compute_discipline_checklist(panel, canonical_code, as_of_date)

    # Quote snapshot strictly on d_idx
    raw_open = safe_float(panel.fields["raw_open"][d_idx, s_idx])
    raw_high = safe_float(panel.fields["raw_high"][d_idx, s_idx])
    raw_low = safe_float(panel.fields["raw_low"][d_idx, s_idx])
    raw_close = safe_float(panel.fields["raw_close"][d_idx, s_idx])
    raw_pre = safe_float(panel.fields["raw_pre_close"][d_idx, s_idx])
    pct_chg = safe_float(card.pct_chg)
    delta_px = (raw_close - raw_pre) if (raw_close is not None and raw_pre is not None) else None

    quote = {
        "ts_code": canonical_code,
        "name": card.name,
        "industry": card.industry,
        "as_of_date": as_of_date,
        "as_of_formatted": fmt_date(as_of_date),
        "open": raw_open,
        "high": raw_high,
        "low": raw_low,
        "close": raw_close,
        "pre_close": raw_pre,
        "change": round(delta_px, 3) if delta_px is not None else None,
        "pct_chg": round(pct_chg, 2) if pct_chg is not None else None,
        "volume": safe_float(panel.fields["volume"][d_idx, s_idx]),
        "amount_k": safe_float(panel.fields["amount"][d_idx, s_idx]),
        "turnover": safe_float(panel.fields["turnover"][d_idx, s_idx]),
        "pe_ttm": safe_float(panel.fields["pe_ttm"][d_idx, s_idx]),
        "pb": safe_float(panel.fields["pb"][d_idx, s_idx]),
        "dv_ttm": safe_float(panel.fields["dv_ttm"][d_idx, s_idx]),
        "total_mv_wan": safe_float(panel.fields["total_mv"][d_idx, s_idx]),
        "circ_mv_wan": safe_float(panel.fields["circ_mv"][d_idx, s_idx]),
    }

    # OHLCV + MA5/MA10/MA20 bars strictly up to d_idx (for Lightweight Charts)
    full_cl = panel.fields["raw_close"][: d_idx + 1, s_idx]
    cl_series = pd.Series(full_cl)
    ma5_all = cl_series.rolling(5, min_periods=1).mean().to_numpy()
    ma10_all = cl_series.rolling(10, min_periods=1).mean().to_numpy()
    ma20_all = cl_series.rolling(20, min_periods=1).mean().to_numpy()

    s0 = 0 if lookback <= 0 else max(0, d_idx - lookback + 1)
    bars: List[Dict[str, Any]] = []
    for t in range(s0, d_idx + 1):
        o = safe_float(panel.fields["raw_open"][t, s_idx])
        h = safe_float(panel.fields["raw_high"][t, s_idx])
        lo_v = safe_float(panel.fields["raw_low"][t, s_idx])
        c = safe_float(panel.fields["raw_close"][t, s_idx])
        v = safe_float(panel.fields["volume"][t, s_idx])
        if o is None or h is None or lo_v is None or c is None:
            continue
        bars.append(
            {
                "time": fmt_date(str(panel.dates[t])),
                "open": round(o, 3),
                "high": round(h, 3),
                "low": round(lo_v, 3),
                "close": round(c, 3),
                "volume": round(v or 0.0, 1),
                "ma5": round(float(ma5_all[t]), 3) if np.isfinite(ma5_all[t]) else None,
                "ma10": round(float(ma10_all[t]), 3) if np.isfinite(ma10_all[t]) else None,
                "ma20": round(float(ma20_all[t]), 3) if np.isfinite(ma20_all[t]) else None,
            }
        )

    grade_lbl, grade_code = score_grade(card.score)
    lo_b, hi_b = card.score_band
    contribs = [
        {
            "factor_id": c.factor_id,
            "raw_name": c.name,
            "display_name": display_factor_name(c.name),
            "category": c.category,
            "category_short": DIM_META.get(c.category, {}).get("short", c.category),
            "percentile": round(c.percentile * 100.0, 1) if c.percentile is not None else None,
            "signed_points": round(c.signed_points, 2),
            "plain_note": plain_factor_note(c.name, c.signed_points),
        }
        for c in card.contributions
    ]
    weak_dim = min(card.contributions, key=lambda c: c.signed_points).category if card.contributions else "volatility"
    risk_badges = [
        {
            "code": rf,
            "label": RISK_FLAG_LABELS.get(rf, (rf, rf))[0],
            "tip": RISK_FLAG_LABELS.get(rf, (rf, rf))[1],
        }
        for rf in card.risk_flags
    ]

    tm_dict = None
    if card.time_machine is not None:
        tm = card.time_machine
        tm_dict = {
            "entry_date": fmt_date(tm.entry_date),
            "exit_date": fmt_date(tm.exit_date),
            "horizon_days": tm.horizon_days,
            "stock_return_pct": round(tm.stock_return * 100.0, 2),
            "market_return_pct": round(tm.market_return * 100.0, 2),
            "industry_return_pct": round(tm.industry_return * 100.0, 2),
            "excess_vs_market_pct": round(tm.excess_vs_market * 100.0, 2),
            "excess_vs_industry_pct": round(tm.excess_vs_industry * 100.0, 2),
        }

    return sanitize_json(
        {
            "quote": quote,
            "bars": bars,
            "checklist": checklist,
            "diagnosis": {
                "score": round(card.score, 1),
                "score_band": [lo_b, hi_b],
                "uncertainty": round(card.uncertainty, 1),
                "grade_label": grade_lbl,
                "grade_code": grade_code,
                "market_percentile": round(card.market_percentile, 1),
                "market_top_pct": round(max(0.1, 100.0 - card.market_percentile), 1),
                "industry_rank": card.industry_rank,
                "industry_total": card.industry_total,
                "n_factors_active": card.n_factors_active,
                "n_factors_total": card.n_factors_total,
                "risk_flags": risk_badges,
                "weak_dim": weak_dim,
                "weak_dim_short": DIM_META.get(weak_dim, {}).get("short", weak_dim),
                "contributions": contribs,
                "time_machine": tm_dict,
            },
        }
    )


# ---------------------------------------------------------------------------
# Daily Digest Generator & Safe Webhook Push
# ---------------------------------------------------------------------------


def generate_daily_digest(
    panel: MarketPanel,
    *,
    as_of_date: str,
    style: str,
    watchlist_codes: Sequence[str],
    top_k: int = 5,
    pool: Optional[Sequence[PoolFactor]] = None,
) -> Dict[str, Any]:
    overview = compute_market_overview(panel, as_of_date)
    rec = recommend_stocks(
        panel,
        pool=pool,
        as_of_date=as_of_date,
        preference=UserPreference(style=style, top_k=top_k),
        reveal_horizon=0,
    )
    style_lbl = STYLE_META.get(style, {}).get("label", style)
    lines: List[str] = [
        f"# 📈 智选量化 · A股盘后体检日报（{fmt_date(as_of_date)}）",
        "",
        "## 1. 大盘情绪与板块轮动",
        f"- **盘面涨跌**：上涨 **{overview['n_up']}** 家 ｜ 平盘 {overview['n_flat']} 家 ｜ 下跌 **{overview['n_down']}** 家（涨停 {overview['n_limit_up']} / 跌停 {overview['n_limit_down']}）",
        f"- **市场中位涨跌**：`{overview['median_pct']:+.2f}%`",
    ]
    if overview["top_sectors"]:
        top_s = "、".join(f"{s['industry']}({s['avg_pct']:+.2f}%)" for s in overview["top_sectors"][:3])
        bot_s = "、".join(f"{s['industry']}({s['avg_pct']:+.2f}%)" for s in overview["bottom_sectors"][:3])
        lines.append(f"- **领涨行业**：{top_s}")
        lines.append(f"- **领跌行业**：{bot_s}")

    lines.extend(["", "## 2. 我的自选股量化体检"])
    for code in list(watchlist_codes)[:10]:
        try:
            card = score_stock(panel, code, pool=pool, as_of_date=as_of_date, reveal_horizon=0)
            checks = compute_discipline_checklist(panel, card.ts_code, as_of_date)
            pass_cnt = sum(1 for c in checks if c["status"] == "pass")
            fail_names = [c["name"] for c in checks if c["status"] == "fail"]
            g_lbl, _ = score_grade(card.score)
            pct_s = f"{card.pct_chg:+.2f}%" if card.pct_chg is not None else "--"
            warn_s = f" ｜ ⚠ 注意：{'、'.join(fail_names)}" if fail_names else ""
            lines.append(
                f"- **{card.name}（{card.ts_code}）**：现价 ¥{card.close_price:.2f}（{pct_s}）｜ 体检 **{card.score:.1f}分（{g_lbl}）** ｜ 纪律通过 {pass_cnt}/6{warn_s}"
            )
        except Exception:
            continue

    lines.extend(["", f"## 3. 今日「{style_lbl}」智选 Top {len(rec.recommendations)}"])
    lines.append(
        f"> 覆盖 {rec.industry_diversity} 个行业 · 走势相关性 {rec.avg_pairwise_corr:.2f}（{corr_health_label(rec.avg_pairwise_corr)}）· 已自动过滤 ST/停牌/涨停"
    )
    for item in rec.recommendations:
        rs = "、".join(humanize_reason(r) for r in item.top_reasons[:2]) or "综合指标领先"
        lines.append(
            f"{item.rank}. **{item.name}（{item.ts_code}，{item.industry}）** — ¥{item.close_price:.2f} ｜ 匹配分 **{item.debiased_score:.1f}** ｜ 亮点：{rs}"
        )

    lines.extend(
        [
            "",
            "---",
            "*风险提示：以上评分、纪律检查与榜单均基于截至当日的历史行情与量化规则自动计算，不含未来数据，仅供复盘学习参考，不构成任何投资建议。*",
        ]
    )
    md = "\n".join(lines)
    return {
        "as_of_date": as_of_date,
        "style": style,
        "style_label": style_lbl,
        "markdown": md,
        "plain_text": re.sub(r"[#*`>]", "", md),
    }


DEFAULT_ALLOWED_WEBHOOK_HOSTS = frozenset(
    {
        "open.feishu.cn",
        "open.larksuite.com",
        "qyapi.weixin.qq.com",
        "oapi.dingtalk.com",
        "hooks.slack.com",
        "discord.com",
    }
)


def _is_public_global_ip(ip_str: str) -> bool:
    ip_obj = ipaddress.ip_address(ip_str)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def validate_and_resolve_webhook(webhook_url: str) -> Tuple[str, str, str, List[str]]:
    """Strictly validate webhook URL and resolve all DNS A/AAAA records to global public IPs.

    Prevents SSRF, private/loopback probing, non-443 port scanning, and DNS rebinding.
    Returns `(hostname, path_with_query, channel, verified_ips)`.
    """
    raw = (webhook_url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise ValueError("出于安全要求，Webhook 仅允许使用 https:// 协议。")
    if parsed.username or parsed.password:
        raise ValueError("Webhook URL 不允许包含嵌入凭据。")
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValueError("Webhook URL 缺少合法主机名。")
    port = parsed.port or 443
    if port != 443:
        raise ValueError("Webhook 仅允许连接标准 443 HTTPS 端口。")

    extra_env = os.getenv("ALPHAFORGE_ALLOW_CUSTOM_WEBHOOK_HOSTS", "")
    extra_hosts = {h.strip().lower().rstrip(".") for h in extra_env.split(",") if h.strip()}
    allowed_hosts = DEFAULT_ALLOWED_WEBHOOK_HOSTS | extra_hosts
    if hostname not in allowed_hosts:
        raise ValueError(
            f"目标域名「{hostname}」不在默认安全 Webhook 白名单内（支持飞书/企微/钉钉/Slack/Discord；"
            "如需自定义域名请设置服务端环境变量 ALPHAFORGE_ALLOW_CUSTOM_WEBHOOK_HOSTS）。"
        )

    try:
        infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"无法解析目标域名 {hostname}：{exc}") from exc

    verified_ips: List[str] = []
    for info in infos:
        ip_str = str(info[4][0])
        if not _is_public_global_ip(ip_str):
            raise ValueError(f"安全拦截：域名 {hostname} 解析到非公网保留地址，已拒绝推送。")
        if ip_str not in verified_ips:
            verified_ips.append(ip_str)
    if not verified_ips:
        raise ValueError(f"域名 {hostname} 未返回可用公网地址。")

    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    if hostname.endswith(("feishu.cn", "larksuite.com")):
        ch = "feishu"
    elif hostname == "qyapi.weixin.qq.com":
        ch = "wecom"
    else:
        ch = "generic"
    return hostname, path, ch, verified_ips


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned directly to a pre-verified IP while enforcing TLS/SNI for the original hostname."""

    def __init__(self, pinned_ip: str, sni_hostname: str, *, timeout: float = 10.0) -> None:
        ctx = ssl.create_default_context()
        super().__init__(host=sni_hostname, port=443, timeout=timeout, context=ctx)
        self._pinned_ip = pinned_ip
        self._sni_hostname = sni_hostname

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._pinned_ip, 443), self.timeout)
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self._sni_hostname)


def push_digest_webhook(webhook_url: str, title: str, markdown: str, channel: str = "auto") -> Dict[str, Any]:
    """Push digest payload via SSRF-safe, IP-pinned HTTPS connection (no proxy, no 3xx redirect, 8KB response cap)."""
    hostname, path, detected_ch, verified_ips = validate_and_resolve_webhook(webhook_url)
    ch = detected_ch if channel.lower() == "auto" else channel.lower()

    if ch == "feishu":
        payload: Dict[str, Any] = {
            "msg_type": "interactive",
            "card": {
                "header": {"title": {"tag": "plain_text", "content": title}, "template": "blue"},
                "elements": [{"tag": "markdown", "content": markdown[:3800]}],
            },
        }
    elif ch == "wecom":
        payload = {"msgtype": "markdown", "markdown": {"content": markdown[:3800]}}
    else:
        payload = {"title": title, "content": markdown}

    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = _PinnedHTTPSConnection(verified_ips[0], hostname, timeout=10.0)
    try:
        conn.request(
            "POST",
            path,
            body=body_bytes,
            headers={
                "Host": hostname,
                "Content-Type": "application/json; charset=utf-8",
                "User-Agent": "AlphaForge-Agent/2.0",
            },
        )
        resp = conn.getresponse()
        if 300 <= resp.status < 400:
            raise ValueError(f"安全拦截：Webhook 目标返回重定向 ({resp.status})，已禁止自动跳转。")
        raw_resp = resp.read(8192).decode("utf-8", errors="replace")
        return {
            "ok": 200 <= resp.status < 300,
            "status": resp.status,
            "channel": ch,
            "response": raw_resp[:400],
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Version 2: Conservative Common-Sense Family Health Check & Steady Picks
# ---------------------------------------------------------------------------


_MKT_RET_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def _lin_score(val: float, low_val: float, high_val: float, *, higher_is_better: bool = True) -> float:
    """Smooth continuous linear score in [0, 100] with zero cliff jumps."""
    if high_val == low_val:
        return 50.0
    if higher_is_better:
        return _clamp01((val - low_val) / (high_val - low_val)) * 100.0
    return _clamp01((high_val - val) / (high_val - low_val)) * 100.0


def _weighted_avg(pairs: Sequence[Tuple[Optional[float], float]]) -> Optional[float]:
    num = 0.0
    den = 0.0
    for val, w in pairs:
        if val is not None and math.isfinite(val):
            num += float(val) * float(w)
            den += float(w)
    return (num / den) if den > 0 else None


def _market_equal_returns(panel: MarketPanel, d_idx: int) -> np.ndarray:
    """Cached equal-weight market daily return series up to `d_idx` (strictly causal)."""
    key = (id(panel), d_idx)
    cached = _MKT_RET_CACHE.get(key)
    if cached is not None:
        return cached
    w_start = max(0, d_idx - 129)
    sub = np.asarray(panel.fields["returns"][w_start : d_idx + 1, :], dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mkt = np.nanmean(sub, axis=1)
    if len(_MKT_RET_CACHE) >= 8:
        _MKT_RET_CACHE.clear()
    _MKT_RET_CACHE[key] = mkt
    return mkt


def _conservative_tier_info(score: float, hard_cap_triggered: bool) -> Dict[str, str]:
    """Map continuous score (0-100) to the 5 conservative action & position discipline tiers."""
    if score >= 85.0 and not hard_cap_triggered:
        return {
            "tier_code": "core",
            "grade_label": "核心底仓级",
            "grade_code": "good",
            "position_cap": "单股上限 10%–15% · 同行业合计 ≤ 25%",
            "action_guide": "可纳入长期核心观察池；若未明显偏离 20 日均线，可分 2–3 批逢回调建仓，以吃股息和稳健复利为主，每季度复查一次。",
        }
    if score >= 75.0 and not hard_cap_triggered:
        return {
            "tier_code": "preferred",
            "grade_label": "稳健优选级",
            "grade_code": "good",
            "position_cap": "单股上限 8%–10% · 优先跨行业分散",
            "action_guide": "适合作为稳健组合的补充观察标的；不追涨，耐心等股价回踩 20/60 日均线或估值分位回落后再小步介入。",
        }
    if score >= 60.0:
        return {
            "tier_code": "watch",
            "grade_label": "谨慎观察级",
            "grade_code": "warn",
            "position_cap": "未持仓先放自选 · 试探仓位 ≤ 3%–5%",
            "action_guide": "优缺并存，多看少动不急买：若扣分在估值/追高，等回调消化后再看；若扣分在趋势偏弱，等站稳 20/60 日均线企稳再考虑。",
        }
    if score >= 45.0:
        return {
            "tier_code": "caution",
            "grade_label": "防守警示级",
            "grade_code": "caution",
            "position_cap": "建议仓位 0%（空仓观望）· 已持仓严控回撤",
            "action_guide": "触发了明显短板或硬风控封顶，保守资金原则上不新开仓；已持仓盈利建议逢高分批降仓，套牢切忌盲目补仓摊薄。",
        }
    return {
        "tier_code": "avoid",
        "grade_label": "红线回避级",
        "grade_code": "bad",
        "position_cap": "严禁建仓（0% 仓位）",
        "action_guide": "触碰退市/亏损/流动性枯竭或多重高危红线，直接回避、不碰、不抄底、不博反弹，守住本金安全第一位。",
    }


def build_family_stock_check(
    panel: MarketPanel,
    ts_code: str,
    *,
    as_of_date: str,
    lookback: int = 60,
    live_quote: Optional[Dict[str, Any]] = None,
    live_source: str = "",
) -> Dict[str, Any]:
    """Two-Layer Five-Dimension conservative scientific scoring engine (0-100, strictly <= as_of_date).

    Layer 1 (Hard Risk Caps): ST/suspended (<=40), loss-making (<=48), illiquid (<3000万, <=52),
      chasing/speculative turnover (<=55), unsustainable payout (>100%) or deep 120D MaxDD (<-30%, <=58),
      limit/new listing (<=60).
    Layer 2 (5 Orthogonal Continuous Dimensions, smooth linear/percentile scoring — zero cliff jumps):
      1. Downside Risk & Resilience (30%): 120D downside volatility, 120D MaxDD, downside Beta
      2. Earnings Quality & Moat (25%): Implied ROE (PB/PE), 120D ROE stability, cap & liquidity
      3. Cash Dividend & Sustainability (20%): DV_TTM yield + Implied Payout Ratio (DV*PE)
      4. Dual-Anchor Valuation Margin (15%): Within-industry EP/BP percentile + own 1Y PE percentile
      5. Trend Discipline & Anti-Knife (10%): MA60/MA120 structure, 120D Sortino ratio, MA20 bias
    """
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_date)
    code = str(panel.symbols[s_idx])
    name = str(panel.names[s_idx])
    industry = str(panel.industries[s_idx])

    raw_close_arr = np.asarray(panel.fields["raw_close"][: d_idx + 1, s_idx], dtype=np.float64).copy()
    adj_close_arr = np.asarray(panel.fields["close"][: d_idx + 1, s_idx], dtype=np.float64).copy()
    ret_arr = np.asarray(panel.fields["returns"][: d_idx + 1, s_idx], dtype=np.float64).copy()
    turn_arr = np.asarray(panel.fields["turnover"][: d_idx + 1, s_idx], dtype=np.float64).copy()
    amt_arr = np.asarray(panel.fields["amount"][: d_idx + 1, s_idx], dtype=np.float64).copy()  # 千元
    pe_hist = np.asarray(panel.fields["pe_ttm"][: d_idx + 1, s_idx], dtype=np.float64).copy()
    pb_hist = np.asarray(panel.fields["pb"][: d_idx + 1, s_idx], dtype=np.float64).copy()

    cl = safe_float(raw_close_arr[-1])
    adj_cl = safe_float(adj_close_arr[-1])
    pre_cl = safe_float(panel.fields["raw_pre_close"][d_idx, s_idx])
    pct_chg = safe_float(panel.fields["pct_chg"][d_idx, s_idx])
    pe_val = safe_float(pe_hist[-1])
    pb_val = safe_float(pb_hist[-1])
    dv_val = safe_float(panel.fields["dv_ttm"][d_idx, s_idx])
    tot_mv_wan = safe_float(panel.fields["total_mv"][d_idx, s_idx])
    t_today = safe_float(turn_arr[-1])

    # Optional zero-copy 30s live-quote overlay for single-stock fast lane (only when viewing latest bar)
    effective_date = str(panel.dates[d_idx])
    quote_time = ""
    is_live_overlay = False
    live_bar_override: Optional[Dict[str, Any]] = None
    if live_quote and d_idx == panel.n_days - 1:
        lq_close = safe_float(live_quote.get("raw_close"))
        lq_date = str(live_quote.get("trade_date") or "")
        if lq_close is not None and lq_close > 0 and (not lq_date or lq_date >= effective_date):
            prev_base = cl if (cl is not None and cl > 0) else lq_close
            price_ratio = lq_close / prev_base
            lq_pre = safe_float(live_quote.get("raw_pre_close")) or pre_cl or lq_close
            lq_open = safe_float(live_quote.get("raw_open")) or lq_close
            lq_high = safe_float(live_quote.get("raw_high")) or max(lq_open, lq_close)
            lq_low = safe_float(live_quote.get("raw_low")) or min(lq_open, lq_close)
            lq_pct = safe_float(live_quote.get("pct_chg"))
            if lq_pct is None and lq_pre and lq_pre > 0:
                lq_pct = (lq_close / lq_pre - 1.0) * 100.0
            lq_ret = (lq_pct / 100.0) if lq_pct is not None else 0.0
            lq_turn = safe_float(live_quote.get("turnover"))
            lq_amt = safe_float(live_quote.get("amount"))
            lq_pe = safe_float(live_quote.get("pe_ttm"))
            lq_pb = safe_float(live_quote.get("pb"))
            lq_mv = safe_float(live_quote.get("total_mv"))
            adj_scale = (adj_cl / prev_base) if (adj_cl is not None and prev_base > 0) else 1.0
            lq_adj_close = lq_close * adj_scale

            if lq_date and lq_date > effective_date:
                raw_close_arr = np.append(raw_close_arr, lq_close)
                adj_close_arr = np.append(adj_close_arr, lq_adj_close)
                ret_arr = np.append(ret_arr, lq_ret)
                turn_arr = np.append(turn_arr, lq_turn if lq_turn is not None else (t_today or np.nan))
                amt_arr = np.append(amt_arr, lq_amt if lq_amt is not None else np.nan)
                pe_hist = np.append(pe_hist, lq_pe if lq_pe is not None else ((pe_val * price_ratio) if pe_val else np.nan))
                pb_hist = np.append(pb_hist, lq_pb if lq_pb is not None else ((pb_val * price_ratio) if pb_val else np.nan))
                effective_date = lq_date
            else:
                raw_close_arr[-1] = lq_close
                adj_close_arr[-1] = lq_adj_close
                ret_arr[-1] = lq_ret
                if lq_turn is not None:
                    turn_arr[-1] = lq_turn
                if lq_amt is not None:
                    amt_arr[-1] = lq_amt
                if lq_pe is not None:
                    pe_hist[-1] = lq_pe
                if lq_pb is not None:
                    pb_hist[-1] = lq_pb

            cl = lq_close
            adj_cl = lq_adj_close
            pre_cl = lq_pre
            pct_chg = lq_pct
            if lq_turn is not None:
                t_today = lq_turn
            if lq_pe is not None:
                pe_val = lq_pe
            elif pe_val is not None:
                pe_val = pe_val * price_ratio
            if lq_pb is not None:
                pb_val = lq_pb
            elif pb_val is not None:
                pb_val = pb_val * price_ratio
            if lq_mv is not None and lq_mv > 0:
                tot_mv_wan = lq_mv
            elif tot_mv_wan is not None:
                tot_mv_wan = tot_mv_wan * price_ratio
            if dv_val is not None and dv_val > 0 and price_ratio > 0:
                dv_val = dv_val / price_ratio
            fresh_nm = str(live_quote.get("name") or "").strip()
            if fresh_nm:
                name = fresh_nm
            quote_time = str(live_quote.get("quote_time") or "")
            is_live_overlay = True
            live_bar_override = {
                "time": fmt_date(effective_date),
                "open": round(lq_open, 2),
                "high": round(lq_high, 2),
                "low": round(lq_low, 2),
                "close": round(lq_close, 2),
            }

    change = (cl - pre_cl) if (cl is not None and pre_cl is not None) else None
    tot_mv_yi = (tot_mv_wan / 1e4) if (tot_mv_wan is not None and tot_mv_wan > 0) else None

    # Derived scientific fundamentals (0 external APIs required!)
    implied_roe: Optional[float] = None
    if pe_val is not None and pb_val is not None and pe_val > 0 and pb_val > 0:
        implied_roe = (pb_val / pe_val) * 100.0
    elif pe_val is not None and pe_val <= 0:
        implied_roe = -1.0  # loss-making sentinel

    payout_ratio: Optional[float] = None
    if pe_val is not None and dv_val is not None and pe_val > 0 and dv_val > 0:
        payout_ratio = dv_val * pe_val  # dv is in %, so dv * pe is payout %

    # Trailing moving averages (adj_close for trend/bias/MDD so ex-dividend never creates fake drops)
    ma5_raw = safe_float(np.nanmean(raw_close_arr[-5:])) if raw_close_arr.size >= 5 else None
    ma20_raw = safe_float(np.nanmean(raw_close_arr[-20:])) if raw_close_arr.size >= 20 else None
    ma60_raw = safe_float(np.nanmean(raw_close_arr[-60:])) if raw_close_arr.size >= 60 else None
    ma5_adj = safe_float(np.nanmean(adj_close_arr[-5:])) if adj_close_arr.size >= 5 else None
    ma20_adj = safe_float(np.nanmean(adj_close_arr[-20:])) if adj_close_arr.size >= 20 else None
    ma60_adj = safe_float(np.nanmean(adj_close_arr[-60:])) if adj_close_arr.size >= 60 else None
    ma120_adj = safe_float(np.nanmean(adj_close_arr[-120:])) if adj_close_arr.size >= 120 else None

    bias5 = ((adj_cl / ma5_adj) - 1.0) * 100.0 if (adj_cl and ma5_adj and ma5_adj > 0) else None
    bias20 = ((adj_cl / ma20_adj) - 1.0) * 100.0 if (adj_cl and ma20_adj and ma20_adj > 0) else None
    ret20 = (
        ((adj_cl / float(adj_close_arr[-21])) - 1.0) * 100.0
        if (adj_close_arr.size >= 21 and adj_cl and np.isfinite(adj_close_arr[-21]) and adj_close_arr[-21] > 0)
        else None
    )

    # 20D avg daily turnover amount (亿元 = 千元 / 1e5)
    amt20 = amt_arr[-20:][np.isfinite(amt_arr[-20:]) & (amt_arr[-20:] > 0)]
    avg_amt20_yi = float(np.mean(amt20) / 1e5) if amt20.size >= 5 else None

    # 120D Downside Risk metrics (downside volatility, MaxDD, downside Beta, Sortino)
    win = min(120, ret_arr.size)
    ret_w = ret_arr[-win:]
    valid_r = ret_w[np.isfinite(ret_w)]
    downside_vol: Optional[float] = None
    sortino_120: Optional[float] = None
    if valid_r.size >= 15:
        neg_part = np.minimum(valid_r, 0.0)
        dvol_ann = float(math.sqrt(float(np.mean(neg_part * neg_part))) * math.sqrt(252.0) * 100.0)
        downside_vol = dvol_ann
        ann_ret = float(np.mean(valid_r)) * 252.0 * 100.0
        sortino_120 = (ann_ret / max(dvol_ann, 4.0)) if dvol_ann >= 0 else None

    adj_w = adj_close_arr[-win:]
    adj_valid = adj_w[np.isfinite(adj_w) & (adj_w > 0)]
    max_dd_120: Optional[float] = None
    if adj_valid.size >= 15:
        running_peak = np.maximum.accumulate(adj_valid)
        dd_series = (adj_valid / running_peak - 1.0) * 100.0
        max_dd_120 = float(np.min(dd_series))

    downside_beta: Optional[float] = None
    mkt_ret_w = _market_equal_returns(panel, d_idx)
    m_len = min(win, mkt_ret_w.size, ret_w.size)
    if m_len >= 20:
        sr = ret_w[-m_len:]
        mr = mkt_ret_w[-m_len:]
        dm = np.isfinite(sr) & np.isfinite(mr) & (mr < -1e-4)
        if int(np.sum(dm)) >= 12:
            mr_d = mr[dm]
            sr_d = sr[dm]
            var_m = float(np.var(mr_d, ddof=1))
            if var_m > 1e-10:
                cov_sm = float(np.cov(sr_d, mr_d, ddof=1)[0, 1])
                downside_beta = max(-0.5, min(3.0, cov_sm / var_m))

    # =========================================================================
    # LAYER 1: Conservative Hard Risk-Control Gates (One-Vote Ceiling)
    # =========================================================================
    hard_cap = 100.0
    hard_caps: List[Dict[str, Any]] = []
    risk_flags: List[Dict[str, str]] = []
    pros: List[Dict[str, str]] = []
    cons: List[Dict[str, str]] = []

    def _apply_cap(cap_val: float, code_tag: str, label: str, tip: str) -> None:
        nonlocal hard_cap
        hard_cap = min(hard_cap, cap_val)
        hard_caps.append({"code": code_tag, "label": label, "cap": cap_val, "tip": tip})
        risk_flags.append({"code": code_tag, "label": f"{label} (≤{int(cap_val)}分)", "tip": tip})
        cons.append({"title": label, "note": tip})

    is_st = bool(panel.is_st[s_idx])
    is_susp = bool(panel.is_suspended[d_idx, s_idx])
    is_lu = bool(panel.is_limit_up[d_idx, s_idx])
    is_ld = bool(panel.is_limit_down[d_idx, s_idx])
    is_new = bool(panel.is_new_listing[d_idx, s_idx])

    if is_st or is_susp:
        lbl = "ST 退市风险警示" if is_st else "当日停牌"
        _apply_cap(40.0, "SAFETY", lbl, "存在退市风险警示或停牌限制，保守资金直接回避。")
    elif is_lu or is_ld or is_new:
        lbl = "涨停难买" if is_lu else ("跌停难卖" if is_ld else "次新股(<60天)")
        _apply_cap(60.0, "LIMIT", lbl, "涨跌停或上市不足 60 天，短期波动失真，不宜急于追入。")

    if pe_val is not None and pe_val <= 0:
        _apply_cap(48.0, "LOSS", "近一年亏损", f"市盈率 {pe_val:.1f}（净利润为负），缺少盈利安全垫，保守资金回避亏损股。")

    # Only enforce 3000万 liquidity gate when market has real turnover scale (skip tiny synthetic panels)
    has_real_amt_scale = bool(
        np.nanmedian(panel.fields["amount"][d_idx, :][panel.fields["amount"][d_idx, :] > 0]) > 5000.0
        if np.any(panel.fields["amount"][d_idx, :] > 0)
        else False
    )
    if has_real_amt_scale and avg_amt20_yi is not None and avg_amt20_yi < 0.30:
        _apply_cap(
            52.0,
            "ILLIQUID",
            "流动性枯竭",
            f"近 20 日日均成交仅 {avg_amt20_yi * 1e4:.0f} 万元（< 3,000 万），大额买卖容易滑点或卖不掉。",
        )

    if (ret20 is not None and ret20 > 25.0 and bias5 is not None and bias5 > 5.0) or (
        t_today is not None and t_today > 12.0
    ):
        reason_p = (
            f"单日换手率高达 {t_today:.1f}%"
            if (t_today is not None and t_today > 12.0)
            else f"近 20 日大涨 {ret20:+.1f}% 且偏离 5 日线 {bias5:+.1f}%"
        )
        _apply_cap(55.0, "OVERHEAT", "短期追高/过热", f"{reason_p}，博弈过热，容易买在阶段高点。")

    if payout_ratio is not None and payout_ratio > 100.0:
        _apply_cap(
            58.0,
            "PAYOUT",
            "假高股息风险",
            f"隐含分红支付率 {payout_ratio:.0f}%（>100%），分红超过当期利润，可持续性存疑。",
        )

    if max_dd_120 is not None and max_dd_120 < -30.0:
        _apply_cap(
            58.0,
            "MAXDD",
            "近半年深回撤",
            f"近 120 个交易日最大回撤达 {max_dd_120:.1f}%（深于 -30%），抗跌能力较弱。",
        )

    # =========================================================================
    # LAYER 2: Five Orthogonal Continuous Dimensions (Total 100 pts)
    # =========================================================================
    rules: List[Dict[str, Any]] = []

    def _dim_status(score_100: Optional[float]) -> Tuple[str, str]:
        if score_100 is None:
            return "unknown", "样本不足"
        if score_100 >= 75.0:
            return "pass", "优秀"
        if score_100 >= 55.0:
            return "warn", "中等"
        return "fail", "偏弱"

    # --- Dimension 1 (30%): Downside Risk & Resilience ---
    s_dvol = _lin_score(downside_vol, 10.0, 36.0, higher_is_better=False) if downside_vol is not None else None
    s_mdd = _lin_score(abs(max_dd_120), 8.0, 35.0, higher_is_better=False) if max_dd_120 is not None else None
    s_dbeta = _lin_score(downside_beta, 0.45, 1.50, higher_is_better=False) if downside_beta is not None else None
    dim1 = _weighted_avg([(s_dvol, 0.45), (s_mdd, 0.35), (s_dbeta, 0.20)])
    d1_st, d1_lbl = _dim_status(dim1)
    d1_parts = []
    if downside_vol is not None:
        d1_parts.append(f"下行波动 {downside_vol:.1f}%")
    if max_dd_120 is not None:
        d1_parts.append(f"120日回撤 {max_dd_120:.1f}%")
    if downside_beta is not None:
        d1_parts.append(f"下行Beta {downside_beta:.2f}")
    d1_obs = " · ".join(d1_parts) or "--"
    if dim1 is not None and dim1 >= 75.0:
        d1_note = "下跌日波动克制、历史回撤小且大盘下跌时抗跌，具备典型的保守底仓基因。"
        pros.append({"title": "抗跌防回撤能力强", "note": d1_obs + "，拿在手里不易坐过山车。"})
    elif dim1 is not None and dim1 >= 55.0:
        d1_note = "抗跌表现中等，有一定震荡起伏，适合控制仓位分批观察。"
    else:
        d1_note = "下行波动或历史回撤偏大，遇大盘调整时容易放大亏损。"
        if not any(c["code"] == "MAXDD" for c in hard_caps):
            cons.append({"title": "下行波动偏大", "note": d1_obs + "，抗跌性弱于稳健蓝筹。"})
    rules.append(
        {
            "id": "downside_risk",
            "name": "下行风控与抗跌性",
            "weight": 30,
            "score_100": round(dim1, 1) if dim1 is not None else None,
            "points": round(dim1 * 0.30, 1) if dim1 is not None else None,
            "status": d1_st,
            "status_label": d1_lbl,
            "observed": d1_obs,
            "note": d1_note,
        }
    )

    # --- Dimension 2 (25%): Earnings Quality & Moat (Implied ROE + Stability + Cap/Liquidity) ---
    ind_mask = panel.industries == industry
    use_mask = ind_mask if int(np.sum(ind_mask)) >= 5 else np.ones(panel.n_stocks, dtype=bool)
    peer_pe = np.asarray(panel.fields["pe_ttm"][d_idx, use_mask], dtype=np.float64)
    peer_pb = np.asarray(panel.fields["pb"][d_idx, use_mask], dtype=np.float64)
    valid_peer_roe_m = np.isfinite(peer_pe) & np.isfinite(peer_pb) & (peer_pe > 0) & (peer_pb > 0)
    peer_roes = (peer_pb[valid_peer_roe_m] / peer_pe[valid_peer_roe_m]) * 100.0

    s_roe: Optional[float] = None
    if pe_val is not None and pe_val <= 0:
        s_roe = 0.0
    elif implied_roe is not None and implied_roe > 0:
        # Piecewise absolute ROE quality: 0%->0, 8%->55, 20%+->100
        if implied_roe <= 8.0:
            abs_roe_s = _clamp01(implied_roe / 8.0) * 55.0
        else:
            abs_roe_s = 55.0 + _clamp01((implied_roe - 8.0) / 12.0) * 45.0
        if peer_roes.size >= 5:
            ind_roe_pct = float(np.mean(peer_roes <= implied_roe)) * 100.0
            s_roe = 0.65 * abs_roe_s + 0.35 * ind_roe_pct
        else:
            s_roe = abs_roe_s

    # 120D ROE stability
    s_roe_stab: Optional[float] = None
    if pe_val is not None and pe_val <= 0:
        s_roe_stab = 0.0
    else:
        pe_w = pe_hist[-win:]
        pb_w = pb_hist[-win:]
        vm = np.isfinite(pe_w) & np.isfinite(pb_w) & (pe_w > 0) & (pb_w > 0)
        if int(np.sum(vm)) >= 20:
            roe_series = (pb_w[vm] / pe_w[vm]) * 100.0
            roe_std = float(np.std(roe_series, ddof=1))
            s_roe_stab = 20.0 + _lin_score(roe_std, 0.8, 6.0, higher_is_better=False) * 0.80

    s_cap = (
        _lin_score(math.log10(max(tot_mv_yi, 10.0)), 1.3, 3.3, higher_is_better=True)
        if tot_mv_yi is not None
        else None
    )
    s_liq = (
        _lin_score(math.log10(max(avg_amt20_yi, 0.1)), -0.52, 0.85, higher_is_better=True)
        if (avg_amt20_yi is not None and has_real_amt_scale)
        else None
    )
    s_size_liq = _weighted_avg([(s_cap, 0.6), (s_liq, 0.4)])
    dim2 = _weighted_avg([(s_roe, 0.50), (s_roe_stab, 0.20), (s_size_liq, 0.30)])
    d2_st, d2_lbl = _dim_status(dim2)
    d2_parts = []
    if implied_roe is not None and implied_roe > 0:
        d2_parts.append(f"隐含ROE {implied_roe:.1f}%")
    elif pe_val is not None and pe_val <= 0:
        d2_parts.append("当前亏损")
    if tot_mv_yi is not None:
        d2_parts.append(f"市值 {tot_mv_yi:.0f}亿")
    if avg_amt20_yi is not None and has_real_amt_scale:
        d2_parts.append(f"日均成交 {avg_amt20_yi:.2f}亿")
    d2_obs = " · ".join(d2_parts) or "--"
    if dim2 is not None and dim2 >= 75.0:
        d2_note = "盈利能力扎实且稳定，大盘底盘与成交流动性良好，有效远离“便宜烂公司”。"
        pros.append({"title": "盈利质量与护城河扎实", "note": d2_obs + "，基本面底盘稳固。"})
    elif dim2 is not None and dim2 >= 55.0:
        d2_note = "盈利质量与公司体量尚可，但护城河略逊于一线龙头白马。"
    else:
        d2_note = "盈利回报偏低、波动大或体量流动性偏小，易落入低估值价值陷阱。"
        if not any(c["code"] in ("LOSS", "ILLIQUID") for c in hard_caps):
            cons.append({"title": "盈利质量或底盘偏弱", "note": d2_obs + "。"})
    rules.append(
        {
            "id": "quality_moat",
            "name": "盈利质量与护城河",
            "weight": 25,
            "score_100": round(dim2, 1) if dim2 is not None else None,
            "points": round(dim2 * 0.25, 1) if dim2 is not None else None,
            "status": d2_st,
            "status_label": d2_lbl,
            "observed": d2_obs,
            "note": d2_note,
        }
    )

    # --- Dimension 3 (20%): Cash Dividend & Sustainability ---
    s_dv: Optional[float] = None
    if dv_val is not None:
        if dv_val <= 0:
            s_dv = 10.0
        elif dv_val <= 1.5:
            s_dv = 10.0 + (dv_val / 1.5) * 35.0
        elif dv_val <= 3.0:
            s_dv = 45.0 + ((dv_val - 1.5) / 1.5) * 33.0
        else:
            s_dv = 78.0 + _clamp01((dv_val - 3.0) / 2.0) * 22.0

    s_payout: Optional[float] = None
    if pe_val is not None and pe_val <= 0:
        s_payout = 0.0
    elif payout_ratio is not None:
        if 20.0 <= payout_ratio <= 75.0:
            s_payout = 100.0
        elif payout_ratio < 20.0:
            s_payout = 40.0 + (payout_ratio / 20.0) * 60.0
        elif payout_ratio <= 90.0:
            s_payout = 100.0 - ((payout_ratio - 75.0) / 15.0) * 30.0
        elif payout_ratio <= 110.0:
            s_payout = 70.0 - ((payout_ratio - 90.0) / 20.0) * 50.0
        else:
            s_payout = 10.0
    elif dv_val is not None and dv_val <= 0:
        s_payout = 20.0

    dim3 = _weighted_avg([(s_dv, 0.65), (s_payout, 0.35)])
    d3_st, d3_lbl = _dim_status(dim3)
    d3_parts = []
    if dv_val is not None:
        d3_parts.append(f"股息率 {dv_val:.2f}%")
    if payout_ratio is not None:
        d3_parts.append(f"隐含支付率 {payout_ratio:.0f}%")
    d3_obs = " · ".join(d3_parts) or "暂无分红数据"
    if dim3 is not None and dim3 >= 75.0:
        d3_note = "现金分红丰厚且支付率处于 20%–75% 健康区间，能跑赢国债形成持续现金流保护。"
        pros.append({"title": "现金分红健康可持续", "note": d3_obs + "，具备红利防守垫。"})
    elif dim3 is not None and dim3 >= 55.0:
        d3_note = "有一定分红回报或留存利润稳健，但红利保护力度一般。"
    else:
        d3_note = "现金分红偏低或支付率异常，缺少高股息提供的下行安全垫。"
        if not any(c["code"] == "PAYOUT" for c in hard_caps):
            cons.append({"title": "股息防守垫较薄", "note": d3_obs + "。"})
    rules.append(
        {
            "id": "dividend_sustain",
            "name": "现金分红与可持续性",
            "weight": 20,
            "score_100": round(dim3, 1) if dim3 is not None else None,
            "points": round(dim3 * 0.20, 1) if dim3 is not None else None,
            "status": d3_st,
            "status_label": d3_lbl,
            "observed": d3_obs,
            "note": d3_note,
        }
    )

    # --- Dimension 4 (15%): Dual-Anchor Valuation Margin (Industry-Neutral + Self 1Y History) ---
    ind_val_score: Optional[float] = None
    self_pe_cheap: Optional[float] = None
    ind_ep_pct: Optional[float] = None
    if pe_val is not None and pe_val <= 0:
        ind_val_score = 0.0
        self_pe_cheap = 0.0
    else:
        pos_peer_pe = peer_pe[np.isfinite(peer_pe) & (peer_pe > 0)]
        pos_peer_pb = peer_pb[np.isfinite(peer_pb) & (peer_pb > 0)]
        ep_s: Optional[float] = None
        bp_s: Optional[float] = None
        if pe_val is not None and pe_val > 0 and pos_peer_pe.size >= 5:
            # Higher EP (= lower PE) -> higher percentile score
            ep_s = float(np.mean(pos_peer_pe >= pe_val)) * 100.0
            ind_ep_pct = ep_s
        if pb_val is not None and pb_val > 0 and pos_peer_pb.size >= 5:
            bp_s = float(np.mean(pos_peer_pb >= pb_val)) * 100.0
        raw_ind_val = _weighted_avg([(ep_s, 0.65), (bp_s, 0.35)])
        if raw_ind_val is not None:
            # Guard against "cheapest inside an overpriced bubble sector" when absolute PE > 45
            if pe_val is not None and pe_val > 45.0:
                abs_damp = _lin_score(pe_val, 45.0, 90.0, higher_is_better=False) / 100.0
                ind_val_score = raw_ind_val * (0.35 + 0.65 * abs_damp)
            else:
                ind_val_score = raw_ind_val
        elif pe_val is not None and pe_val > 0:
            ind_val_score = _lin_score(pe_val, 8.0, 45.0, higher_is_better=False)

        pe_1y = pe_hist[-min(250, pe_hist.size) :]
        pos_1y = pe_1y[np.isfinite(pe_1y) & (pe_1y > 0)]
        if pe_val is not None and pe_val > 0 and pos_1y.size >= 20:
            # Share of own 1Y history where PE was >= current PE (higher = closer to 1Y cheap trough)
            self_pe_cheap = float(np.mean(pos_1y >= pe_val)) * 100.0

    dim4 = _weighted_avg([(ind_val_score, 0.55), (self_pe_cheap, 0.45)])
    d4_st, d4_lbl = _dim_status(dim4)
    d4_parts = []
    if pe_val is not None:
        d4_parts.append(f"PE {pe_val:.1f}倍" if pe_val > 0 else "PE 亏损")
    if ind_ep_pct is not None:
        d4_parts.append(f"比同行便宜胜过 {ind_ep_pct:.0f}% 同业")
    if self_pe_cheap is not None:
        d4_parts.append(f"处于近1年低位 {100.0 - self_pe_cheap:.0f}% 分位")
    d4_obs = " · ".join(d4_parts) or "--"
    if dim4 is not None and dim4 >= 75.0:
        d4_note = f"在「{industry}」行业内性价比突出，且处于自身近一年偏低估值区间，安全边际较好。"
        pros.append({"title": "行业与自身双锚估值划算", "note": d4_obs + "。"})
    elif dim4 is not None and dim4 >= 55.0:
        d4_note = "估值处于行业和自身历史中枢附近，不贵但也不算极端捡便宜，宜耐心等回调。"
    else:
        d4_note = "相对同行或自身近一年历史都偏贵，安全边际偏薄，忌急于追买。"
        if not any(c["code"] == "LOSS" for c in hard_caps):
            cons.append({"title": "估值安全边际偏薄", "note": d4_obs + "。"})
    rules.append(
        {
            "id": "dual_valuation",
            "name": "双锚估值安全边际",
            "weight": 15,
            "score_100": round(dim4, 1) if dim4 is not None else None,
            "points": round(dim4 * 0.15, 1) if dim4 is not None else None,
            "status": d4_st,
            "status_label": d4_lbl,
            "observed": d4_obs,
            "note": d4_note,
        }
    )

    # --- Dimension 5 (10%): Trend Discipline & Anti-Falling-Knife ---
    s_trend: Optional[float] = None
    if adj_cl is not None and ma60_adj is not None and ma60_adj > 0:
        if ma120_adj is not None and ma120_adj > 0:
            if adj_cl >= ma60_adj and ma60_adj >= ma120_adj:
                s_trend = 95.0
            elif adj_cl >= ma60_adj:
                s_trend = 80.0
            elif adj_cl >= ma120_adj:
                s_trend = 60.0
            else:
                below_pct = max(0.0, (1.0 - adj_cl / ma60_adj) * 100.0)
                s_trend = 40.0 - _clamp01(below_pct / 15.0) * 30.0
        else:
            s_trend = 82.0 if adj_cl >= ma60_adj else 42.0

    s_sortino = (
        5.0 + _lin_score(sortino_120, -0.8, 1.5, higher_is_better=True) * 0.95
        if sortino_120 is not None
        else None
    )

    s_bias20: Optional[float] = None
    if bias20 is not None:
        if -3.0 <= bias20 <= 4.0:
            s_bias20 = 100.0
        elif bias20 > 4.0:
            s_bias20 = 15.0 + _lin_score(bias20, 4.0, 14.0, higher_is_better=False) * 0.85
        else:
            s_bias20 = 20.0 + _lin_score(abs(bias20), 3.0, 14.0, higher_is_better=False) * 0.80

    dim5 = _weighted_avg([(s_trend, 0.35), (s_sortino, 0.35), (s_bias20, 0.30)])
    d5_st, d5_lbl = _dim_status(dim5)
    d5_parts = []
    if adj_cl is not None and ma60_adj is not None:
        d5_parts.append("站上60日线" if adj_cl >= ma60_adj else "低于60日线")
    if sortino_120 is not None:
        d5_parts.append(f"索提诺 {sortino_120:.2f}")
    if bias20 is not None:
        d5_parts.append(f"20日乖离 {bias20:+.1f}%")
    d5_obs = " · ".join(d5_parts) or "--"
    if dim5 is not None and dim5 >= 75.0:
        d5_note = "中长期趋势稳健向上且贴近均线运行，既不追暴涨也未落入阴跌通道。"
        pros.append({"title": "趋势温和、未追高", "note": d5_obs + "。"})
    elif dim5 is not None and dim5 >= 55.0:
        d5_note = "趋势处于横盘震荡或轻度偏离均线，建议耐心等回踩企稳信号。"
    else:
        d5_note = "处于中长期阴跌通道或短期乖离过大，切勿追高或左侧盲目接飞刀。"
        if not any(c["code"] == "OVERHEAT" for c in hard_caps):
            cons.append({"title": "趋势偏弱或乖离偏大", "note": d5_obs + "。"})
    rules.append(
        {
            "id": "trend_discipline",
            "name": "趋势纪律与防接飞刀",
            "weight": 10,
            "score_100": round(dim5, 1) if dim5 is not None else None,
            "points": round(dim5 * 0.10, 1) if dim5 is not None else None,
            "status": d5_st,
            "status_label": d5_lbl,
            "observed": d5_obs,
            "note": d5_note,
        }
    )

    # Combine 5 continuous dimensions + enforce Layer-1 hard risk cap
    dim_pairs = [(r["score_100"], float(r["weight"])) for r in rules]
    raw_score = _weighted_avg(dim_pairs)
    if raw_score is None:
        raw_score = 50.0
    cap_triggered = hard_cap < 100.0 and raw_score > hard_cap
    final_score = round(min(raw_score, hard_cap), 1)

    pass_cnt = sum(1 for r in rules if r["status"] == "pass")
    fail_cnt = sum(1 for r in rules if r["status"] == "fail")
    tier = _conservative_tier_info(final_score, hard_cap_triggered=bool(hard_caps))

    if hard_caps:
        cap_names = "、".join(c["label"] for c in hard_caps[:2])
        verdict = f"{tier['grade_label']}（触发硬风控封顶 ≤{int(hard_cap)}分：{cap_names}；原始五维 {raw_score:.1f} 分）。"
    else:
        verdict = f"{tier['grade_label']}（{pass_cnt}/5 维优秀，无硬风控红线；综合连续评分 {final_score:.1f}/100）。"

    # K-line bars strictly <= d_idx
    start_idx = max(0, d_idx - lookback + 1) if lookback > 0 else 0
    bars: List[Dict[str, Any]] = []
    for t in range(start_idx, d_idx + 1):
        o = safe_float(panel.fields["raw_open"][t, s_idx])
        h = safe_float(panel.fields["raw_high"][t, s_idx])
        lo = safe_float(panel.fields["raw_low"][t, s_idx])
        c = safe_float(panel.fields["raw_close"][t, s_idx])
        if o is None or h is None or lo is None or c is None:
            continue
        m5_t = safe_float(np.nanmean(raw_close_arr[max(0, t - 4) : t + 1])) if t >= 4 else None
        m20_t = safe_float(np.nanmean(raw_close_arr[max(0, t - 19) : t + 1])) if t >= 19 else None
        bars.append(
            {
                "time": fmt_date(str(panel.dates[t])),
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(lo, 2),
                "close": round(c, 2),
                "ma5": round(m5_t, 2) if m5_t is not None else None,
                "ma20": round(m20_t, 2) if m20_t is not None else None,
            }
        )

    if live_bar_override is not None:
        live_bar_override["ma5"] = round(ma5_raw, 2) if ma5_raw is not None else None
        live_bar_override["ma20"] = round(ma20_raw, 2) if ma20_raw is not None else None
        if bars and bars[-1]["time"] == live_bar_override["time"]:
            bars[-1] = live_bar_override
        else:
            bars.append(live_bar_override)

    return sanitize_json(
        {
            "quote": {
                "ts_code": code,
                "name": name,
                "industry": industry,
                "as_of_date": effective_date,
                "as_of_formatted": fmt_date(effective_date),
                "quote_time": quote_time,
                "is_live": is_live_overlay,
                "quote_source": live_source if is_live_overlay else "",
                "close": cl,
                "change": round(change, 2) if change is not None else None,
                "pct_chg": round(pct_chg, 2) if pct_chg is not None else None,
                "turnover": round(t_today, 2) if t_today is not None else None,
                "pe_ttm": round(pe_val, 2) if pe_val is not None else None,
                "pb": round(pb_val, 2) if pb_val is not None else None,
                "dv_ttm": round(dv_val, 2) if dv_val is not None else None,
                "total_mv_wan": round(tot_mv_wan, 1) if tot_mv_wan is not None else None,
                "ma5": round(ma5_raw, 2) if ma5_raw is not None else None,
                "ma20": round(ma20_raw, 2) if ma20_raw is not None else None,
                "ma60": round(ma60_raw, 2) if ma60_raw is not None else None,
                "implied_roe": round(implied_roe, 1) if (implied_roe is not None and implied_roe > 0) else None,
                "payout_ratio": round(payout_ratio, 1) if payout_ratio is not None else None,
                "downside_vol": round(downside_vol, 1) if downside_vol is not None else None,
                "max_dd_120": round(max_dd_120, 1) if max_dd_120 is not None else None,
                "downside_beta": round(downside_beta, 2) if downside_beta is not None else None,
                "sortino_120": round(sortino_120, 2) if sortino_120 is not None else None,
                "avg_amt20_yi": round(avg_amt20_yi, 2) if avg_amt20_yi is not None else None,
            },
            "health": {
                "score": final_score,
                "raw_score": round(raw_score, 1),
                "hard_cap": round(hard_cap, 1),
                "cap_triggered": cap_triggered,
                "tier_code": tier["tier_code"],
                "grade_label": tier["grade_label"],
                "grade_code": tier["grade_code"],
                "position_cap": tier["position_cap"],
                "action_guide": tier["action_guide"],
                "verdict": verdict,
                "pass_count": pass_cnt,
                "fail_count": fail_cnt,
                "hard_caps": hard_caps,
                "risk_flags": risk_flags,
                "pros": pros[:3],
                "cons": cons[:3],
            },
            "rules": rules,
            "bars": bars,
        }
    )


def build_family_steady_picks(
    panel: MarketPanel,
    *,
    as_of_date: str,
    mode: str = "defensive_value",
    top_k: int = 5,
) -> Dict[str, Any]:
    """Conservative, scientific steady reference list (Robeco/QMJ/Dividend-LowVol aligned, <= as_of_date).

    Vectorized pre-filter removes ST/suspended/limits/loss-making/low-ROE/unsustainable-payout/
    illiquid/overheated/deep-drawdown stocks, then ranks top candidates with the exact Two-Layer
    Five-Dimension score and enforces max 1 stock per industry.
    """
    d_idx = panel.date_index(as_of_date)
    n = panel.n_stocks
    win = min(120, d_idx + 1)
    adj_c = np.asarray(panel.fields["close"][: d_idx + 1, :], dtype=np.float64)
    rets = np.asarray(panel.fields["returns"][max(0, d_idx - win + 1) : d_idx + 1, :], dtype=np.float64)
    pe = np.asarray(panel.fields["pe_ttm"][d_idx, :], dtype=np.float64)
    pb = np.asarray(panel.fields["pb"][d_idx, :], dtype=np.float64)
    dv = np.asarray(panel.fields["dv_ttm"][d_idx, :], dtype=np.float64)
    mv_wan = np.asarray(panel.fields["total_mv"][d_idx, :], dtype=np.float64)
    amt_k = np.asarray(panel.fields["amount"][max(0, d_idx - 19) : d_idx + 1, :], dtype=np.float64)
    turn = np.asarray(panel.fields["turnover"][d_idx, :], dtype=np.float64)
    pct = np.asarray(panel.fields["pct_chg"][d_idx, :], dtype=np.float64)
    raw_cl = np.asarray(panel.fields["raw_close"][d_idx, :], dtype=np.float64)

    cl_adj = adj_c[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ma5 = np.nanmean(adj_c[-5:], axis=0) if adj_c.shape[0] >= 5 else cl_adj
        ma60 = np.nanmean(adj_c[-60:], axis=0) if adj_c.shape[0] >= 60 else cl_adj
        bias5 = (cl_adj / ma5 - 1.0) * 100.0
        ret20 = ((cl_adj / adj_c[-21]) - 1.0) * 100.0 if adj_c.shape[0] >= 21 else np.zeros(n)
        neg_r = np.where(np.isfinite(rets), np.minimum(rets, 0.0), np.nan)
        dvol = np.sqrt(np.nanmean(neg_r * neg_r, axis=0)) * math.sqrt(252.0) * 100.0
        adj_w = adj_c[-win:, :]
        peaks = np.fmax.accumulate(adj_w, axis=0)
        mdd = np.nanmin((adj_w / peaks - 1.0) * 100.0, axis=0)
        roe = np.where((pe > 0) & (pb > 0), (pb / pe) * 100.0, np.nan)
        payout = np.where((pe > 0) & (dv > 0), dv * pe, 0.0)
        avg_amt20_yi = np.nanmean(amt_k, axis=0) / 1e5

    has_mv_data = bool(np.sum(np.isfinite(mv_wan) & (mv_wan > 0)) > max(5, int(n * 0.2)))
    has_real_amt = bool(np.nanmedian(avg_amt20_yi[np.isfinite(avg_amt20_yi) & (avg_amt20_yi > 0)]) > 0.05) if np.any(avg_amt20_yi > 0) else False
    mv_yi = mv_wan / 1e4

    # Fast vectorized pre-ranking to narrow 5,502 stocks to top ~45 clean candidates
    pre_cands: List[Tuple[float, int]] = []
    for s_idx in range(n):
        if not bool(panel.tradable_buy[d_idx, s_idx]) or not bool(panel.tradable_sell[d_idx, s_idx]):
            continue
        c_val = safe_float(raw_cl[s_idx])
        pe_v = safe_float(pe[s_idx])
        dv_v = safe_float(dv[s_idx]) or 0.0
        dvol_v = safe_float(dvol[s_idx])
        mdd_v = safe_float(mdd[s_idx])
        roe_v = safe_float(roe[s_idx])
        pay_v = safe_float(payout[s_idx]) or 0.0
        b5_v = safe_float(bias5[s_idx])
        r20_v = safe_float(ret20[s_idx])
        t_v = safe_float(turn[s_idx])
        mv_v = safe_float(mv_yi[s_idx])
        amt_v = safe_float(avg_amt20_yi[s_idx])
        m60_v = safe_float(ma60[s_idx])

        if c_val is None or c_val <= 3.0:
            continue
        if pe_v is None or pe_v <= 0.0 or pe_v > 38.0:
            continue
        if dvol_v is None or dvol_v > 24.0:
            continue
        if mdd_v is not None and mdd_v < -28.0:
            continue
        if roe_v is not None and roe_v < 7.0:
            continue
        if pay_v > 95.0:
            continue
        if b5_v is None or b5_v > 4.5 or b5_v < -5.0:
            continue
        if r20_v is not None and (r20_v > 18.0 or r20_v < -12.0):
            continue
        if t_v is not None and t_v > 8.0:
            continue
        if has_mv_data and (mv_v is None or mv_v < 100.0):
            continue
        if has_real_amt and (amt_v is None or amt_v < 0.30):
            continue

        s_dvol = _lin_score(dvol_v, 10.0, 26.0, higher_is_better=False)
        s_roe = _lin_score(roe_v or 10.0, 6.0, 22.0, higher_is_better=True)
        s_dv = _lin_score(dv_v, 0.0, 5.0, higher_is_better=True)
        s_pe = _lin_score(pe_v, 6.0, 35.0, higher_is_better=False)
        trend_b = 5.0 if (m60_v is not None and cl_adj[s_idx] >= m60_v) else 0.0
        if mode == "low_vol":
            quick = 0.45 * s_dvol + 0.25 * s_roe + 0.15 * s_dv + 0.15 * s_pe + trend_b
        else:
            quick = 0.35 * s_dv + 0.28 * s_roe + 0.20 * s_dvol + 0.17 * s_pe + trend_b
        pre_cands.append((quick, s_idx))

    pre_cands.sort(key=lambda x: x[0], reverse=True)

    # Compute exact Two-Layer Five-Dimension score on top 45 pre-screened stocks for 100% score consistency!
    scored_full: List[Tuple[float, int, Dict[str, Any]]] = []
    for _q, s_idx in pre_cands[:45]:
        chk = build_family_stock_check(panel, str(panel.symbols[s_idx]), as_of_date=as_of_date, lookback=20)
        h = chk["health"]
        rules_map = {r["id"]: (r.get("score_100") or 50.0) for r in chk["rules"]}
        if mode == "low_vol":
            rank_key = float(h["score"]) * 0.7 + rules_map.get("downside_risk", 50.0) * 0.3
        else:
            rank_key = float(h["score"]) * 0.7 + rules_map.get("dividend_sustain", 50.0) * 0.2 + rules_map.get("quality_moat", 50.0) * 0.1
        scored_full.append((rank_key, s_idx, chk))

    scored_full.sort(key=lambda x: x[0], reverse=True)

    # Industry diversification: max 1 stock per industry
    chosen: List[Dict[str, Any]] = []
    seen_ind: set = set()
    for _rk, s_idx, chk in scored_full:
        ind = str(panel.industries[s_idx])
        if ind in seen_ind and len(scored_full) > top_k * 2:
            continue
        seen_ind.add(ind)
        q = chk["quote"]
        h = chk["health"]
        reasons: List[str] = []
        if q.get("implied_roe"):
            reasons.append(f"隐含ROE {q['implied_roe']:.1f}%")
        if q.get("dv_ttm") and q["dv_ttm"] >= 1.5:
            reasons.append(f"股息 {q['dv_ttm']:.2f}%")
        if q.get("max_dd_120") is not None:
            reasons.append(f"120日回撤 {q['max_dd_120']:.1f}%")
        if q.get("downside_vol") is not None and len(reasons) < 3:
            reasons.append(f"下行波动 {q['downside_vol']:.1f}%")
        chosen.append(
            {
                "rank": len(chosen) + 1,
                "ts_code": str(panel.symbols[s_idx]),
                "name": str(panel.names[s_idx]),
                "industry": ind,
                "close_price": safe_float(raw_cl[s_idx]),
                "pct_chg": round(float(pct[s_idx]), 2) if np.isfinite(pct[s_idx]) else None,
                "health_score": h["score"],
                "grade_label": h["grade_label"],
                "reasons": reasons[:3],
            }
        )
        if len(chosen) >= top_k:
            break

    return sanitize_json(
        {
            "mode": mode,
            "mode_label": "低波防守（抗跌低回撤）" if mode == "low_vol" else "稳健红利（高质量分红）",
            "as_of_date": str(panel.dates[d_idx]),
            "as_of_formatted": fmt_date(str(panel.dates[d_idx])),
            "rules_summary": "按「两层五维」保守模型筛选：过滤亏损/低ROE/假高股息/深回撤/追高及小盘，按行业分散",
            "items": chosen,
        }
    )


def build_family_daily_review(
    panel: MarketPanel,
    *,
    as_of_date: str,
    indices: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a plain-Chinese, all-market previous-trading-day A-share review for family investors."""
    d_idx = panel.date_index(as_of_date)
    date_str = str(panel.dates[d_idx])
    date_fmt = fmt_date(date_str)
    n = panel.n_stocks

    pct = np.asarray(panel.fields["pct_chg"][d_idx, :], dtype=np.float64)
    amt_k = np.asarray(panel.fields["amount"][d_idx, :], dtype=np.float64)  # 千元
    mv_wan = np.asarray(panel.fields["total_mv"][d_idx, :], dtype=np.float64)  # 万元
    is_susp = np.asarray(panel.is_suspended[d_idx, :], dtype=bool)
    is_lu = np.asarray(panel.is_limit_up[d_idx, :], dtype=bool)
    is_ld = np.asarray(panel.is_limit_down[d_idx, :], dtype=bool)

    active = (~is_susp) & np.isfinite(pct)
    active_pct = pct[active]
    active_cnt = int(active_pct.size)

    advancers = int(np.sum(active_pct > 0.005))
    decliners = int(np.sum(active_pct < -0.005))
    unchanged = max(0, active_cnt - advancers - decliners)
    up_ratio = (advancers / active_cnt * 100.0) if active_cnt > 0 else 50.0
    down_ratio = (decliners / active_cnt * 100.0) if active_cnt > 0 else 50.0
    flat_ratio = max(0.0, 100.0 - up_ratio - down_ratio)

    median_pct = float(np.median(active_pct)) if active_cnt > 0 else 0.0
    mean_pct = float(np.mean(active_pct)) if active_cnt > 0 else 0.0
    limit_up_cnt = int(np.sum(is_lu & (~is_susp)))
    limit_down_cnt = int(np.sum(is_ld & (~is_susp)))

    # Market total turnover (千元 -> 亿元, / 1e5)
    valid_amt = amt_k[np.isfinite(amt_k) & (amt_k > 0)]
    total_amt_yi = float(np.sum(valid_amt) / 1e5) if valid_amt.size > 0 else None
    prev_amt_yi: Optional[float] = None
    amt_delta_pct: Optional[float] = None
    if d_idx > 0 and total_amt_yi is not None and total_amt_yi > 0:
        prev_amt = np.asarray(panel.fields["amount"][d_idx - 1, :], dtype=np.float64)
        pv = prev_amt[np.isfinite(prev_amt) & (prev_amt > 0)]
        if pv.size > 0:
            prev_amt_yi = float(np.sum(pv) / 1e5)
            if prev_amt_yi > 1.0:
                amt_delta_pct = (total_amt_yi / prev_amt_yi - 1.0) * 100.0

    if total_amt_yi is None:
        amt_text = "--"
    elif total_amt_yi >= 10000.0:
        amt_text = f"{total_amt_yi / 10000.0:.2f} 万亿"
    else:
        amt_text = f"{total_amt_yi:.0f} 亿"

    if amt_delta_pct is None:
        vol_trend_label = "量能平稳"
    elif amt_delta_pct >= 12.0:
        vol_trend_label = f"明显放量 ({amt_delta_pct:+.1f}%)"
    elif amt_delta_pct >= 3.0:
        vol_trend_label = f"温和放量 ({amt_delta_pct:+.1f}%)"
    elif amt_delta_pct <= -12.0:
        vol_trend_label = f"明显缩量 ({amt_delta_pct:+.1f}%)"
    elif amt_delta_pct <= -3.0:
        vol_trend_label = f"小幅缩量 ({amt_delta_pct:+.1f}%)"
    else:
        vol_trend_label = f"与前日持平 ({amt_delta_pct:+.1f}%)"

    # Large-cap (>= 500亿) vs Small-cap (< 100亿) style contrast
    mv_yi = mv_wan / 1e4
    large_mask = active & np.isfinite(mv_yi) & (mv_yi >= 500.0)
    small_mask = active & np.isfinite(mv_yi) & (mv_yi > 0) & (mv_yi < 100.0)
    large_med = float(np.median(pct[large_mask])) if int(np.sum(large_mask)) >= 5 else None
    small_med = float(np.median(pct[small_mask])) if int(np.sum(small_mask)) >= 5 else None
    if large_med is not None and small_med is not None:
        diff_ls = large_med - small_med
        if diff_ls >= 0.45:
            style_summary = f"大盘蓝筹偏强（大盘中位 {large_med:+.2f}% vs 中小盘 {small_med:+.2f}%），权重股护盘明显。"
        elif diff_ls <= -0.45:
            style_summary = f"中小盘更活跃（中小盘中位 {small_med:+.2f}% vs 大盘 {large_med:+.2f}%），个股赚钱效应偏向中小市值。"
        else:
            style_summary = f"大小盘走势同步（大盘中位 {large_med:+.2f}%，中小盘 {small_med:+.2f}%），整体节奏较均衡。"
    else:
        style_summary = f"全市场个股涨跌幅中位数为 {median_pct:+.2f}%。"

    # Sector (industry) leaderboard — filter out tiny/blank buckets when enough real sectors exist
    ind_buckets: Dict[str, List[int]] = {}
    for i in range(n):
        if not active[i]:
            continue
        ind = str(panel.industries[i] or "").strip()
        if not ind or ind in ("未知", "其他", "综合", "--", "nan", "None"):
            continue
        ind_buckets.setdefault(ind, []).append(i)

    min_bucket = 3 if len(ind_buckets) >= 10 else 1
    sector_rows: List[Dict[str, Any]] = []
    for ind, idxs in ind_buckets.items():
        if len(idxs) < min_bucket:
            continue
        arr = np.array([pct[i] for i in idxs], dtype=np.float64)
        med = float(np.median(arr))
        up_c = int(np.sum(arr > 0.005))
        # Leader stock inside this sector
        best_i = max(idxs, key=lambda idx: float(pct[idx]))
        sector_rows.append(
            {
                "industry": ind,
                "median_pct": round(med, 2),
                "up_count": up_c,
                "total_count": len(idxs),
                "up_ratio": round(up_c / len(idxs) * 100.0, 1),
                "leader_code": str(panel.symbols[best_i]),
                "leader_name": str(panel.names[best_i]),
                "leader_pct": round(float(pct[best_i]), 2),
            }
        )
    sector_rows.sort(key=lambda r: r["median_pct"], reverse=True)
    top_sectors = sector_rows[:5]
    bottom_sectors = list(reversed(sector_rows[-5:])) if len(sector_rows) > 5 else list(reversed(sector_rows))

    # Plain-Chinese market mood classification & family advice
    if up_ratio >= 72.0 and median_pct >= 0.8:
        mood_code, mood_label = "hot", "普涨活跃"
        headline = f"全市场 {advancers} 只上涨（占比 {up_ratio:.0f}%），赚钱效应较强，情绪明显回暖。"
        family_tip = "市场普涨时容易心热追高，稳健家庭资金记住「买跌不买涨」，已有盈利仓位可从容观察。"
    elif up_ratio >= 56.0 and median_pct >= 0.15:
        mood_code, mood_label = "warm", "偏暖修复"
        headline = f"多数个股收红（上涨 {advancers} 家 vs 下跌 {decliners} 家），整体走势偏暖温和。"
        family_tip = "温和回暖行情适合对照「查股体检」挑估值合理、位置不高的稳健标的，忌盲目追涨热点。"
    elif up_ratio <= 28.0 and median_pct <= -0.8:
        mood_code, mood_label = "cold", "普跌降温"
        headline = f"全市场 {decliners} 只下跌（占比 {down_ratio:.0f}%），市场情绪偏冷，注意控制回撤。"
        family_tip = "普跌日切忌急着抄底接飞刀，先管住手多看少动，等走势企稳、红灯减少再做打算。"
    elif up_ratio <= 44.0 and median_pct <= -0.15:
        mood_code, mood_label = "cool", "偏弱回调"
        headline = f"跌多涨少（下跌 {decliners} 家 vs 上涨 {advancers} 家），盘面偏弱整理。"
        family_tip = "弱势震荡期优先防守，避开高估值和高换手题材股，控制好单只股票的仓位比例。"
    else:
        mood_code, mood_label = "neutral", "震荡分化"
        headline = f"涨跌大致各半（涨 {advancers} 家 / 跌 {decliners} 家），属于典型板块轮动震荡市。"
        family_tip = "分化行情最怕来回追热点两头挨打，拿稳基本面扎实的低波标的，少做频繁买卖。"

    top_names = "、".join(s["industry"] for s in top_sectors[:3])
    bot_names = "、".join(s["industry"] for s in bottom_sectors[:3])
    bullets = [
        f"涨跌体感：全市场有效交易 {active_cnt} 只，上涨 {advancers} 只、下跌 {decliners} 只，中位涨跌 {median_pct:+.2f}%（涨停 {limit_up_cnt} 家 / 跌停 {limit_down_cnt} 家）。",
        f"资金与风格：两市估算总成交 {amt_text}，{vol_trend_label}；{style_summary}",
    ]
    if top_names and bot_names:
        bullets.append(f"板块冷暖：领涨集中在「{top_names}」；相对偏弱的是「{bot_names}」。")

    # Only show live benchmark indices if their trade_date matches the panel OR they are fresh
    clean_indices: List[Dict[str, Any]] = []
    indices_date_fmt = ""
    if indices:
        idx_dates = [str(x.get("trade_date") or "") for x in indices if x.get("trade_date")]
        idx_dt = idx_dates[0] if idx_dates else ""
        if not idx_dt or idx_dt == date_str or d_idx == panel.n_days - 1:
            clean_indices = indices
            indices_date_fmt = fmt_date(idx_dt) if idx_dt else date_fmt

    # Market Valuation & Sentiment Thermometer (0-100 degrees: PE median history + breadth + turnover)
    pe_today_all = np.asarray(panel.fields["pe_ttm"][d_idx, :], dtype=np.float64)
    pos_pe_today = pe_today_all[active & np.isfinite(pe_today_all) & (pe_today_all > 0) & (pe_today_all < 300.0)]
    pe_median = float(np.median(pos_pe_today)) if pos_pe_today.size >= 10 else None
    pe_hist_pct: Optional[float] = None
    if pe_median is not None:
        step = max(1, (d_idx + 1) // 45)
        hist_meds: List[float] = []
        for t in range(0, d_idx + 1, step):
            col = np.asarray(panel.fields["pe_ttm"][t, :], dtype=np.float64)
            vp = col[np.isfinite(col) & (col > 0) & (col < 300.0)]
            if vp.size >= 10:
                hist_meds.append(float(np.median(vp)))
        if hist_meds:
            pe_hist_pct = float(np.mean(np.array(hist_meds) <= pe_median)) * 100.0
    # Absolute PE anchor (20x -> 25°, 35x -> 65°, 50x+ -> 95°) blended with history percentile & breadth
    pe_abs_temp = _lin_score(pe_median, 15.0, 50.0, higher_is_better=True) if pe_median is not None else 50.0
    vol_temp = _lin_score(amt_delta_pct, -25.0, 35.0, higher_is_better=True) if amt_delta_pct is not None else 50.0
    thermo_val = _weighted_avg(
        [(pe_hist_pct, 0.35), (pe_abs_temp, 0.25), (up_ratio, 0.25), (vol_temp, 0.15)]
    )
    thermo_score = round(thermo_val if thermo_val is not None else 50.0, 1)
    if thermo_score <= 25.0:
        t_code, t_lbl = "cold", "冰点偏冷"
        t_adv = "市场整体处于偏冷低位，优质红利与核心底仓股可耐心分批观察，切忌恐慌割肉。"
    elif thermo_score <= 45.0:
        t_code, t_lbl = "cool", "温和偏冷"
        t_adv = "整体估值与情绪不高，可从容持有稳健底仓，逢回调留意高分红蓝筹。"
    elif thermo_score <= 65.0:
        t_code, t_lbl = "neutral", "常温均衡"
        t_adv = "大盘温度适中不冷不热，按个股两层五维打分精选，不追高、不急躁。"
    elif thermo_score <= 80.0:
        t_code, t_lbl = "warm", "偏热升温"
        t_adv = "市场情绪和估值有所升温，控制新开仓节奏，盈利较丰厚的标的注意设好止盈保护。"
    else:
        t_code, t_lbl = "hot", "过热警示"
        t_adv = "市场进入过热区间，保守资金务必严控总仓位、坚决不追涨题材股，落袋为安优先。"

    return sanitize_json(
        {
            "as_of_date": date_str,
            "as_of_formatted": date_fmt,
            "mood_code": mood_code,
            "mood_label": mood_label,
            "headline": headline,
            "family_tip": family_tip,
            "bullets": bullets,
            "thermometer": {
                "score": thermo_score,
                "level_code": t_code,
                "label": t_lbl,
                "pe_median": round(pe_median, 1) if pe_median is not None else None,
                "pe_hist_pct": round(pe_hist_pct, 0) if pe_hist_pct is not None else None,
                "position_advice": t_adv,
            },
            "indices": clean_indices,
            "indices_date_formatted": indices_date_fmt,
            "breadth": {
                "active_count": active_cnt,
                "advancers": advancers,
                "decliners": decliners,
                "unchanged": unchanged,
                "up_ratio": round(up_ratio, 1),
                "down_ratio": round(down_ratio, 1),
                "flat_ratio": round(flat_ratio, 1),
                "median_pct": round(median_pct, 2),
                "mean_pct": round(mean_pct, 2),
                "limit_up": limit_up_cnt,
                "limit_down": limit_down_cnt,
            },
            "turnover": {
                "total_amount_yi": round(total_amt_yi, 1) if total_amt_yi is not None else None,
                "amount_text": amt_text,
                "delta_pct": round(amt_delta_pct, 1) if amt_delta_pct is not None else None,
                "trend_label": vol_trend_label,
            },
            "style": {
                "large_cap_median_pct": round(large_med, 2) if large_med is not None else None,
                "small_cap_median_pct": round(small_med, 2) if small_med is not None else None,
                "summary": style_summary,
            },
            "top_sectors": top_sectors,
            "bottom_sectors": bottom_sectors,
        }
    )


def build_family_stock_compare(
    panel: MarketPanel,
    code_a: str,
    code_b: str,
    *,
    as_of_date: str,
    live_a: Optional[Dict[str, Any]] = None,
    live_b: Optional[Dict[str, Any]] = None,
    live_source: str = "",
) -> Dict[str, Any]:
    """Side-by-side conservative PK comparison between two stocks ('Buy A or Buy B?')."""
    chk_a = build_family_stock_check(panel, code_a, as_of_date=as_of_date, lookback=20, live_quote=live_a, live_source=live_source)
    chk_b = build_family_stock_check(panel, code_b, as_of_date=as_of_date, lookback=20, live_quote=live_b, live_source=live_source)
    qa, ha = chk_a["quote"], chk_a["health"]
    qb, hb = chk_b["quote"], chk_b["health"]
    ra_map = {r["id"]: r for r in chk_a["rules"]}
    rb_map = {r["id"]: r for r in chk_b["rules"]}

    def _cmp_row(
        label: str,
        va: Optional[float],
        vb: Optional[float],
        fmt: Callable[[float], str],
        *,
        higher_is_better: bool = True,
        tie_eps: float = 0.2,
    ) -> Dict[str, Any]:
        ta = fmt(va) if (va is not None and math.isfinite(va)) else "--"
        tb = fmt(vb) if (vb is not None and math.isfinite(vb)) else "--"
        winner = "tie"
        if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
            diff = va - vb
            if abs(diff) > tie_eps:
                winner = ("a" if diff > 0 else "b") if higher_is_better else ("a" if diff < 0 else "b")
        elif va is not None and math.isfinite(va):
            winner = "a"
        elif vb is not None and math.isfinite(vb):
            winner = "b"
        return {"label": label, "a_text": ta, "b_text": tb, "winner": winner}

    rows: List[Dict[str, Any]] = [
        _cmp_row("两层五维总分", ha["score"], hb["score"], lambda x: f"{x:.1f}分", higher_is_better=True, tie_eps=1.0),
        _cmp_row(
            "下行风控抗跌 (30分)",
            ra_map["downside_risk"].get("points"),
            rb_map["downside_risk"].get("points"),
            lambda x: f"{x:.1f}",
            higher_is_better=True,
            tie_eps=0.5,
        ),
        _cmp_row(
            "盈利质量护城河 (25分)",
            ra_map["quality_moat"].get("points"),
            rb_map["quality_moat"].get("points"),
            lambda x: f"{x:.1f}",
            higher_is_better=True,
            tie_eps=0.5,
        ),
        _cmp_row(
            "现金分红持续 (20分)",
            ra_map["dividend_sustain"].get("points"),
            rb_map["dividend_sustain"].get("points"),
            lambda x: f"{x:.1f}",
            higher_is_better=True,
            tie_eps=0.5,
        ),
        _cmp_row("隐含 ROE", qa.get("implied_roe"), qb.get("implied_roe"), lambda x: f"{x:.1f}%", higher_is_better=True, tie_eps=0.5),
        _cmp_row("股息率", qa.get("dv_ttm"), qb.get("dv_ttm"), lambda x: f"{x:.2f}%", higher_is_better=True, tie_eps=0.15),
        _cmp_row(
            "120日最大回撤",
            abs(qa["max_dd_120"]) if qa.get("max_dd_120") is not None else None,
            abs(qb["max_dd_120"]) if qb.get("max_dd_120") is not None else None,
            lambda x: f"-{x:.1f}%",
            higher_is_better=False,
            tie_eps=0.8,
        ),
        _cmp_row("120日下行波动", qa.get("downside_vol"), qb.get("downside_vol"), lambda x: f"{x:.1f}%", higher_is_better=False, tie_eps=0.6),
        _cmp_row(
            "市盈率 PE",
            qa["pe_ttm"] if (qa.get("pe_ttm") and qa["pe_ttm"] > 0) else None,
            qb["pe_ttm"] if (qb.get("pe_ttm") and qb["pe_ttm"] > 0) else None,
            lambda x: f"{x:.1f}倍",
            higher_is_better=False,
            tie_eps=0.8,
        ),
        _cmp_row(
            "总市值",
            (qa["total_mv_wan"] / 1e4) if qa.get("total_mv_wan") else None,
            (qb["total_mv_wan"] / 1e4) if qb.get("total_mv_wan") else None,
            lambda x: f"{x:.0f}亿",
            higher_is_better=True,
            tie_eps=20.0,
        ),
    ]

    a_wins = sum(1 for r in rows if r["winner"] == "a")
    b_wins = sum(1 for r in rows if r["winner"] == "b")
    diff_score = float(ha["score"]) - float(hb["score"])
    if float(ha["score"]) < 60.0 and float(hb["score"]) < 60.0:
        overall = "none"
        summary = (
            f"⚠️ 偏保守提醒：【{qa['name']}】（{ha['score']:.1f}分·{ha['grade_label']}）与【{qb['name']}】（{hb['score']:.1f}分·{hb['grade_label']}）"
            "目前均未达到 60 分稳健门槛，存在明显波动/回撤或红线隐患，建议两只都先不碰、继续观望！"
        )
    elif abs(diff_score) < 2.0:
        overall = "tie"
        summary = (
            f"【{qa['name']}】（{ha['score']:.1f}分·{ha['grade_label']}）与【{qb['name']}】（{hb['score']:.1f}分·{hb['grade_label']}）"
            f"稳健水平非常接近（细分胜项 {a_wins} vs {b_wins}），可结合您已有持仓行业分散度来挑。"
        )
    elif diff_score > 0:
        overall = "a"
        a_edges = [r["label"] for r in rows[1:8] if r["winner"] == "a"][:3]
        edge_txt = "、".join(a_edges) if a_edges else "综合稳健度"
        summary = (
            f"从偏保守视角，【{qa['name']}】整体更占优（{ha['score']:.1f} 分 vs {hb['score']:.1f} 分，{ha['grade_label']}），"
            f"主要胜在：{edge_txt}。"
        )
    else:
        overall = "b"
        b_edges = [r["label"] for r in rows[1:8] if r["winner"] == "b"][:3]
        edge_txt = "、".join(b_edges) if b_edges else "综合稳健度"
        summary = (
            f"从偏保守视角，【{qb['name']}】整体更占优（{hb['score']:.1f} 分 vs {ha['score']:.1f} 分，{hb['grade_label']}），"
            f"主要胜在：{edge_txt}。"
        )

    return sanitize_json(
        {
            "a": {"quote": qa, "health": ha},
            "b": {"quote": qb, "health": hb},
            "rows": rows,
            "a_wins": a_wins,
            "b_wins": b_wins,
            "overall_winner": overall,
            "summary": summary,
        }
    )


def find_same_industry_peers(panel: MarketPanel, ts_code: str, *, as_of_date: str, limit: int = 4) -> List[Dict[str, str]]:
    """Suggest large-cap peers in the same industry for 1-tap PK comparison."""
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_date)
    ind = str(panel.industries[s_idx])
    mv = np.asarray(panel.fields["total_mv"][d_idx, :], dtype=np.float64)
    cands: List[Tuple[float, int]] = []
    for i in range(panel.n_stocks):
        if i == s_idx or str(panel.industries[i]) != ind or bool(panel.is_st[i]):
            continue
        m_val = float(mv[i]) if np.isfinite(mv[i]) else 0.0
        cands.append((m_val, i))
    cands.sort(key=lambda x: x[0], reverse=True)
    return [{"ts_code": str(panel.symbols[i]), "name": str(panel.names[i])} for _, i in cands[:limit]]


def build_family_holdings_health(
    panel: MarketPanel,
    holdings: Dict[str, Dict[str, float]],
    *,
    as_of_date: str,
    live_quotes: Optional[Dict[str, Dict[str, Any]]] = None,
    live_source: str = "",
) -> Dict[str, Any]:
    """Compute personal portfolio P&L and 3 conservative family risk redlines (<=15% stock, <=25% sector, no <=59 score)."""
    sym_set = {str(s) for s in panel.symbols}
    items: List[Dict[str, Any]] = []
    total_mv = 0.0
    total_cost = 0.0
    ind_mv: Dict[str, float] = {}

    for code, h in holdings.items():
        if code not in sym_set:
            continue
        shares = float(h.get("shares") or 0.0)
        cost_p = float(h.get("cost_price") or 0.0)
        if shares <= 0 or cost_p <= 0:
            continue
        lq = (live_quotes or {}).get(code)
        chk = build_family_stock_check(panel, code, as_of_date=as_of_date, lookback=10, live_quote=lq, live_source=live_source)
        q, health = chk["quote"], chk["health"]
        price = float(q["close"] or 0.0)
        mv_rmb = price * shares
        cost_rmb = cost_p * shares
        pnl_rmb = mv_rmb - cost_rmb
        pnl_pct = (pnl_rmb / cost_rmb * 100.0) if cost_rmb > 0 else 0.0
        total_mv += mv_rmb
        total_cost += cost_rmb
        ind = str(q["industry"])
        ind_mv[ind] = ind_mv.get(ind, 0.0) + mv_rmb
        items.append(
            {
                "ts_code": code,
                "name": q["name"],
                "industry": ind,
                "shares": shares,
                "cost_price": round(cost_p, 2),
                "close": round(price, 2),
                "market_value": round(mv_rmb, 2),
                "pnl_rmb": round(pnl_rmb, 2),
                "pnl_pct": round(pnl_pct, 2),
                "score": health["score"],
                "grade_label": health["grade_label"],
                "grade_code": health["grade_code"],
            }
        )

    for it in items:
        it["weight_pct"] = round((it["market_value"] / total_mv * 100.0), 1) if total_mv > 0 else 0.0
    items.sort(key=lambda x: x["market_value"], reverse=True)

    sector_weights = sorted(
        [
            {"industry": ind, "weight_pct": round((v / total_mv * 100.0), 1) if total_mv > 0 else 0.0}
            for ind, v in ind_mv.items()
        ],
        key=lambda x: x["weight_pct"],
        reverse=True,
    )

    over_stock = [it for it in items if it["weight_pct"] > 15.0 and len(items) >= 2]
    over_sector = [s for s in sector_weights if s["weight_pct"] > 25.0 and len(items) >= 2]
    risky = [it for it in items if float(it["score"]) < 60.0]

    checks = [
        {
            "id": "single_stock_cap",
            "name": "单股仓位 ≤ 15%",
            "status": "fail" if over_stock else ("warn" if len(items) == 1 else "pass"),
            "note": (
                "以下单股偏重：" + "、".join(f"{x['name']}({x['weight_pct']}%)" for x in over_stock[:3])
                if over_stock
                else ("目前仅录入了 1 只持仓，建议记录全部持仓以核对分散度。" if len(items) == 1 else "单股仓位分布均衡，未超过 15% 红线。")
            ),
        },
        {
            "id": "single_industry_cap",
            "name": "单行业合计 ≤ 25%",
            "status": "fail" if over_sector else ("warn" if len(items) == 1 else "pass"),
            "note": (
                "行业偏集中：" + "、".join(f"{x['industry']}({x['weight_pct']}%)" for x in over_sector[:3])
                if over_sector
                else ("仅 1 只持仓，暂无法评估跨行业分散。" if len(items) == 1 else "行业分散健康，未出现单一板块押注过重。")
            ),
        },
        {
            "id": "risky_holdings",
            "name": "持仓无高危红灯股 (≥60分)",
            "status": "fail" if risky else "pass",
            "note": (
                "发现防守警示/红线股：" + "、".join(f"{x['name']}({x['score']}分)" for x in risky[:3]) + "，请点开查看风险。"
                if risky
                else "当前所有持仓体检分均 ≥ 60 分，未触发高危踩雷预警。"
            ),
        },
    ]

    total_pnl = total_mv - total_cost
    total_pnl_pct = (total_pnl / total_cost * 100.0) if total_cost > 0 else 0.0
    return sanitize_json(
        {
            "has_holdings": len(items) > 0,
            "count": len(items),
            "total_market_value": round(total_mv, 2),
            "total_cost": round(total_cost, 2),
            "total_pnl_rmb": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "items": items,
            "sector_weights": sector_weights[:6],
            "checks": checks,
        }
    )


def build_family_push_briefing(
    panel: MarketPanel,
    *,
    as_of_date: str,
    watchlist_codes: Sequence[str],
    indices: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, str]:
    """Build concise WeChat daily closing briefing `(title, markdown_body)` for 15:15 push."""
    rev = build_family_daily_review(panel, as_of_date=as_of_date, indices=indices)
    th = rev["thermometer"]
    b = rev["breadth"]
    title = f"家享诊股收盘简报 ({rev['as_of_formatted']}) · {rev['mood_label']} {th['score']}°"

    lines = [
        f"### 📈 A股收盘简报 · {rev['as_of_formatted']}",
        f"**市场温度**：{th['score']}°（{th['label']}）｜**大盘定调**：{rev['mood_label']}",
        f"**涨跌统计**：🔴 涨 {b['advancers']} 家 / 🟢 跌 {b['decliners']} 家（中位 {b['median_pct']:+.2f}%），成交 {rev['turnover']['amount_text']}（{rev['turnover']['trend_label']}）",
    ]
    if rev.get("indices"):
        idx_str = " ｜ ".join(f"{x['name']} {x['close']:.2f}({x['pct_chg']:+.2f}%)" for x in rev["indices"][:3])
        lines.append(f"**主要指数**：{idx_str}")
    top_sec = "、".join(f"{s['industry']}({s['median_pct']:+.2f}%)" for s in (rev.get("top_sectors") or [])[:3])
    if top_sec:
        lines.append(f"**领涨板块**：{top_sec}")

    sym_set = {str(s) for s in panel.symbols}
    wl_lines: List[str] = []
    for code in list(watchlist_codes)[:12]:
        if code not in sym_set:
            continue
        chk = build_family_stock_check(panel, code, as_of_date=as_of_date, lookback=10)
        q, h = chk["quote"], chk["health"]
        dot = "🔴" if float(h["score"]) < 60 else ("🟡" if float(h["score"]) < 75 else "🟢")
        warn_tag = f" ⚠️{h['hard_caps'][0]['label']}" if h.get("hard_caps") else ""
        wl_lines.append(f"- {dot} **{q['name']}** {q['close']:.2f}（{q['pct_chg']:+.2f}%）｜{h['score']:.0f}分 {h['grade_label']}{warn_tag}")

    if wl_lines:
        lines.append("")
        lines.append("### ⭐ 家庭关注自选体检")
        lines.extend(wl_lines)

    lines.append("")
    lines.append(f"> 💡 **稳健提醒**：{th['position_advice']}")
    lines.append("> *仅供参考，股市有风险，切勿盲目追高或满仓。*")
    return title, "\n".join(lines)
