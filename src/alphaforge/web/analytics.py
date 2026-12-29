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
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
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


def build_family_stock_check(
    panel: MarketPanel,
    ts_code: str,
    *,
    as_of_date: str,
    lookback: int = 60,
) -> Dict[str, Any]:
    """Build a conservative, common-sense 6-rule health check for ordinary family investors.

    Strictly causal (`<= as_of_date`). Avoids counterintuitive short-term quant quirks
    (e.g., never rewards catching a plunging knife or penalizes calm steady blue chips).
    Hard safety caps prevent ST/suspended/loss-making/chasing stocks from scoring high.
    """
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_date)
    code = str(panel.symbols[s_idx])
    name = str(panel.names[s_idx])
    industry = str(panel.industries[s_idx])

    close_arr = np.asarray(panel.fields["raw_close"][: d_idx + 1, s_idx], dtype=np.float64)
    ret_arr = np.asarray(panel.fields["returns"][: d_idx + 1, s_idx], dtype=np.float64)
    turn_arr = np.asarray(panel.fields["turnover"][: d_idx + 1, s_idx], dtype=np.float64)

    cl = safe_float(close_arr[-1])
    pre_cl = safe_float(panel.fields["raw_pre_close"][d_idx, s_idx])
    pct_chg = safe_float(panel.fields["pct_chg"][d_idx, s_idx])
    change = (cl - pre_cl) if (cl is not None and pre_cl is not None) else None
    pe_val = safe_float(panel.fields["pe_ttm"][d_idx, s_idx])
    pb_val = safe_float(panel.fields["pb"][d_idx, s_idx])
    dv_val = safe_float(panel.fields["dv_ttm"][d_idx, s_idx])
    tot_mv_wan = safe_float(panel.fields["total_mv"][d_idx, s_idx])
    tot_mv_yi = (tot_mv_wan / 1e4) if (tot_mv_wan is not None and tot_mv_wan > 0) else None
    t_today = safe_float(turn_arr[-1])

    ma5 = safe_float(np.nanmean(close_arr[-5:])) if close_arr.size >= 5 else None
    ma20 = safe_float(np.nanmean(close_arr[-20:])) if close_arr.size >= 20 else None
    ma60 = safe_float(np.nanmean(close_arr[-60:])) if close_arr.size >= 60 else None

    # Industry median positive PE (strictly on as_of_date)
    ind_mask = panel.industries == industry
    ind_pes = np.asarray(panel.fields["pe_ttm"][d_idx, ind_mask], dtype=np.float64)
    pos_ind_pes = ind_pes[np.isfinite(ind_pes) & (ind_pes > 0)]
    ind_med_pe = safe_float(np.median(pos_ind_pes)) if pos_ind_pes.size > 0 else None

    rules: List[Dict[str, Any]] = []
    risk_flags: List[Dict[str, str]] = []
    pros: List[Dict[str, str]] = []
    cons: List[Dict[str, str]] = []

    hard_cap = 100.0

    # Rule 1 (20 pts): Trading & Delisting Safety (ST / Suspended / Limit / New listing)
    is_st = bool(panel.is_st[s_idx])
    is_susp = bool(panel.is_suspended[d_idx, s_idx])
    is_lu = bool(panel.is_limit_up[d_idx, s_idx])
    is_ld = bool(panel.is_limit_down[d_idx, s_idx])
    is_new = bool(panel.is_new_listing[d_idx, s_idx])

    if is_st or is_susp:
        st_k, st_l = "fail", "红线警惕"
        obs = "ST 警示股" if is_st else "当日停牌"
        note = "存在退市/风险警示或停牌限制，稳健家庭建议直接回避。"
        hard_cap = min(hard_cap, 45.0)
        risk_flags.append({"code": "SAFETY", "label": obs, "tip": note})
        cons.append({"title": "交易安全红线", "note": note})
    elif is_lu or is_ld or is_new:
        st_k, st_l = "warn", "留意限制"
        obs = "涨停难买" if is_lu else ("跌停难卖" if is_ld else "上市不足60天次新股")
        note = "当日涨跌停或次新股阶段波动较大，不宜急于追进。"
        hard_cap = min(hard_cap, 65.0)
        risk_flags.append({"code": "LIMIT", "label": obs, "tip": note})
        cons.append({"title": obs, "note": note})
    else:
        st_k, st_l = "pass", "交易安全"
        obs = "无 ST / 停牌 / 涨跌停"
        note = "属于正常可交易状态，未触发风险警示或板位限制。"
        pros.append({"title": "无异常交易风险", "note": "非 ST、未停牌、无极端涨跌停限制。"})
    rules.append({"id": "safety", "name": "交易与退市安全", "weight": 20, "status": st_k, "status_label": st_l, "observed": obs, "note": note})

    # Rule 2 (20 pts): Anti-Chasing Position (MA5 bias + 20D surge)
    bias5 = ((cl / ma5) - 1.0) * 100.0 if (cl is not None and ma5 is not None and ma5 > 0) else None
    ret20 = None
    if close_arr.size >= 21 and np.isfinite(close_arr[-21]) and close_arr[-21] > 0 and cl is not None:
        ret20 = (cl / float(close_arr[-21]) - 1.0) * 100.0
    if bias5 is None:
        st_k, st_l, obs, note = "unknown", "样本不足", "--", "历史交易日偏少，暂无法评估追高风险。"
    elif bias5 > 5.0 or (ret20 is not None and ret20 > 20.0):
        st_k, st_l = "fail", "警惕追高"
        obs = f"偏离5日线 {bias5:+.1f}%" + (f" · 近20日 {ret20:+.1f}%" if ret20 is not None else "")
        note = "短期涨得较快，偏离均线较多，此时追买容易买在短期高点被套。"
        hard_cap = min(hard_cap, 59.0)
        cons.append({"title": "短期涨幅偏大，防追高", "note": note})
    elif bias5 < -6.0 or (ret20 is not None and ret20 < -15.0):
        st_k, st_l = "warn", "回调较深"
        obs = f"偏离5日线 {bias5:+.1f}%" + (f" · 近20日 {ret20:+.1f}%" if ret20 is not None else "")
        note = "近期跌幅偏大，不要急着抄底接飞刀，建议等企稳后再观察。"
        cons.append({"title": "近期回调偏深，切勿急着抄底", "note": note})
    else:
        st_k, st_l = "pass", "位置温和"
        obs = f"偏离5日线 {bias5:+.1f}%" + (f" · 近20日 {ret20:+.1f}%" if ret20 is not None else "")
        note = "股价紧贴均线温和运行，既没有疯狂追高，也没有急跌失控。"
        pros.append({"title": "价格位置温和", "note": "未出现短期暴涨追高，位置相对克制。"})
    rules.append({"id": "no_chase", "name": "位置防追高", "weight": 20, "status": st_k, "status_label": st_l, "observed": obs, "note": note})

    # Rule 3 (20 pts): 20D Volatility Stability
    valid_ret = ret_arr[-20:][np.isfinite(ret_arr[-20:])]
    ann_vol = float(np.std(valid_ret, ddof=1) * math.sqrt(252.0) * 100.0) if valid_ret.size >= 10 else None
    if ann_vol is None:
        st_k, st_l, obs, note = "unknown", "样本不足", "--", "近期有效交易日不足 10 天。"
    elif ann_vol <= 30.0:
        st_k, st_l = "pass", "走势平稳"
        obs = f"近20日年化波动 {ann_vol:.1f}%"
        note = "日常上下波动较克制，拿在手里不容易坐过山车。"
        pros.append({"title": "走势平稳抗震", "note": f"近 20 日年化波动仅 {ann_vol:.1f}%，波动较为温和。"})
    elif ann_vol <= 45.0:
        st_k, st_l = "warn", "波动中等"
        obs = f"近20日年化波动 {ann_vol:.1f}%"
        note = "有一定起伏波动，如果关注建议小仓位分批，不要一次重仓。"
    else:
        st_k, st_l = "fail", "大起大落"
        obs = f"近20日年化波动 {ann_vol:.1f}%"
        note = "近期股价剧烈震荡，短期回撤风险较大，不适合求稳的家庭资金。"
        hard_cap = min(hard_cap, 62.0)
        cons.append({"title": "近期波动剧烈", "note": f"近 20 日年化波动达 {ann_vol:.1f}%，短期起伏偏大。"})
    rules.append({"id": "stability", "name": "走势平稳度", "weight": 20, "status": st_k, "status_label": st_l, "observed": obs, "note": note})

    # Rule 4 (20 pts): Profitability & Valuation Cushion
    if pe_val is None:
        st_k, st_l, obs, note = "unknown", "暂缺数据", "--", "暂缺市盈率数据，本项按中性处理。"
    elif pe_val <= 0:
        st_k, st_l = "fail", "当前亏损"
        obs = f"市盈率 PE {pe_val:.1f}（亏损）"
        note = "公司近一年净利润为负，缺少盈利安全垫，稳健投资建议回避亏损股。"
        hard_cap = min(hard_cap, 55.0)
        risk_flags.append({"code": "LOSS", "label": "近一年亏损", "tip": note})
        cons.append({"title": "当前处于亏损状态", "note": note})
    elif pe_val > 60.0:
        st_k, st_l = "fail", "估值偏贵"
        obs = f"市盈率 PE {pe_val:.1f} 倍" + (f"（行业中位 {ind_med_pe:.1f}）" if ind_med_pe else "")
        note = "市盈率超过 60 倍，价格透支了较多未来预期，一旦业绩不及预期跌幅可能较大。"
        hard_cap = min(hard_cap, 62.0)
        cons.append({"title": "估值偏贵", "note": f"当前市盈率 {pe_val:.1f} 倍，处于偏贵区间。"})
    elif (ind_med_pe is not None and pe_val <= ind_med_pe) or pe_val <= 25.0:
        st_k, st_l = "pass", "估值实在"
        obs = f"PE {pe_val:.1f} 倍" + (f"（行业中位 {ind_med_pe:.1f}）" if ind_med_pe else "")
        note = f"盈利正常且市盈率在「{industry}」行业中处于合理偏低位置，安全垫较好。"
        pros.append({"title": "有盈利、估值实在", "note": f"当前市盈率 {pe_val:.1f} 倍，具备基本面估值支撑。"})
    else:
        st_k, st_l = "warn", "估值略高"
        obs = f"PE {pe_val:.1f} 倍" + (f"（行业中位 {ind_med_pe:.1f}）" if ind_med_pe else "")
        note = "虽然盈利正常，但市盈率高于同行业中位数，性价比一般，不必急着追买。"
        cons.append({"title": "估值略高于同行", "note": obs})
    rules.append({"id": "valuation", "name": "盈利与估值安全垫", "weight": 20, "status": st_k, "status_label": st_l, "observed": obs, "note": note})

    # Rule 5 (10 pts): Dividend & Blue-Chip Size Cushion
    if dv_val is None and tot_mv_yi is None:
        st_k, st_l, obs, note = "unknown", "暂缺数据", "--", "暂缺分红与市值快照。"
    elif (dv_val is not None and dv_val >= 2.5) or (tot_mv_yi is not None and tot_mv_yi >= 500.0):
        st_k, st_l = "pass", "大盘/分红打底"
        parts = []
        if dv_val is not None and dv_val > 0:
            parts.append(f"股息率 {dv_val:.2f}%")
        if tot_mv_yi is not None:
            parts.append(f"总市值 {tot_mv_yi:.0f}亿")
        obs = " · ".join(parts) or "大盘蓝筹"
        note = "具备较高分红或大市值行业龙头底盘，整体抗风险能力较强。"
        pros.append({"title": "分红或大盘底盘扎实", "note": obs + "，抗风险属性较好。"})
    elif tot_mv_yi is not None and tot_mv_yi < 50.0:
        st_k, st_l = "warn", "偏小盘股"
        obs = f"总市值 {tot_mv_yi:.1f}亿" + (f" · 股息 {dv_val:.2f}%" if dv_val is not None else "")
        note = "属于偏小盘股，抗风险能力弱于行业龙头，波动往往更大。"
        cons.append({"title": "市值偏小", "note": note})
    else:
        st_k, st_l = "warn", "分红一般"
        obs = (f"股息率 {dv_val:.2f}%" if dv_val is not None else "分红偏低") + (
            f" · 总市值 {tot_mv_yi:.0f}亿" if tot_mv_yi is not None else ""
        )
        note = "市值适中，但现金分红回报不算高，防御保护略弱于高股息蓝筹。"
    rules.append({"id": "dividend_cap", "name": "分红与大盘护城河", "weight": 10, "status": st_k, "status_label": st_l, "observed": obs, "note": note})

    # Rule 6 (10 pts): Trend & Speculative Turnover Guard
    prev5 = turn_arr[-6:-1] if turn_arr.size >= 6 else turn_arr[:-1]
    prev5_valid = prev5[np.isfinite(prev5)]
    t_prev = safe_float(np.mean(prev5_valid)) if prev5_valid.size >= 3 else None
    t_ratio = (t_today / t_prev) if (t_today is not None and t_prev is not None and t_prev > 0) else None

    if t_today is not None and (t_today > 12.0 or (t_ratio is not None and t_ratio > 2.5)):
        st_k, st_l = "fail", "短线过热"
        obs = f"换手率 {t_today:.2f}%" + (f"（近5日均值 {t_ratio:.1f} 倍）" if t_ratio else "")
        note = "短期换手暴增、博弈过热，容易出现冲高回落，切勿盲目接盘。"
        hard_cap = min(hard_cap, 60.0)
        cons.append({"title": "短线换手过热", "note": note})
    elif cl is not None and ma20 is not None and cl >= ma20:
        st_k, st_l = "pass", "趋势与筹码健康"
        obs = f"站上20日线 ({ma20:.2f})" + (f" · 换手 {t_today:.2f}%" if t_today is not None else "")
        note = "价格稳在 20 日均线上方且换手温和，筹码结构较为健康。"
        pros.append({"title": "均线与成交温和健康", "note": obs})
    elif cl is not None and ma20 is not None:
        st_k, st_l = "warn", "趋势偏弱"
        obs = f"低于20日线 ({ma20:.2f})" + (f" · 换手 {t_today:.2f}%" if t_today is not None else "")
        note = "当前股价位于 20 日均线下方，处于偏弱整理阶段，建议多看少动。"
    else:
        st_k, st_l, obs, note = "unknown", "样本不足", "--", "历史均线与换手样本不足。"
    rules.append({"id": "chips_trend", "name": "趋势与筹码冷静度", "weight": 10, "status": st_k, "status_label": st_l, "observed": obs, "note": note})

    # Transparent weighted health score (0-100) with safety cap
    earned = 0.0
    total_w = 0.0
    for r in rules:
        w = float(r["weight"])
        if r["status"] == "unknown":
            continue
        total_w += w
        if r["status"] == "pass":
            earned += w
        elif r["status"] == "warn":
            earned += 0.55 * w
    raw_score = (earned / total_w * 100.0) if total_w > 0 else 50.0
    final_score = round(min(raw_score, hard_cap), 1)

    pass_cnt = sum(1 for r in rules if r["status"] == "pass")
    fail_cnt = sum(1 for r in rules if r["status"] == "fail")
    if final_score >= 75.0 and fail_cnt == 0:
        grade_label, grade_code = "综合较稳健", "good"
        verdict = f"综合较稳健（{pass_cnt}/6 项绿灯通过，未见追高或交易红灯），可结合自身仓位耐心观察。"
    elif final_score >= 55.0 and fail_cnt <= 1:
        grade_label, grade_code = "谨慎观察", "warn"
        verdict = (
            f"谨慎观察（有 {fail_cnt} 项红灯需特别留意，请先看下方避坑提醒，不急着买）。"
            if fail_cnt > 0
            else f"谨慎观察（{pass_cnt}/6 项绿灯通过，优缺点并存，建议对照下方说明权衡）。"
        )
    else:
        grade_label, grade_code = "风险偏高", "bad"
        verdict = f"风险偏高（发现 {fail_cnt} 项红灯警示，存在亏损/高估/波动过大或追高风险，稳健资金建议回避）。"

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
        m5_t = safe_float(np.nanmean(close_arr[max(0, t - 4) : t + 1])) if t >= 4 else None
        m20_t = safe_float(np.nanmean(close_arr[max(0, t - 19) : t + 1])) if t >= 19 else None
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

    return sanitize_json(
        {
            "quote": {
                "ts_code": code,
                "name": name,
                "industry": industry,
                "as_of_date": str(panel.dates[d_idx]),
                "as_of_formatted": fmt_date(str(panel.dates[d_idx])),
                "close": cl,
                "change": round(change, 2) if change is not None else None,
                "pct_chg": round(pct_chg, 2) if pct_chg is not None else None,
                "turnover": round(t_today, 2) if t_today is not None else None,
                "pe_ttm": round(pe_val, 2) if pe_val is not None else None,
                "pb": round(pb_val, 2) if pb_val is not None else None,
                "dv_ttm": round(dv_val, 2) if dv_val is not None else None,
                "total_mv_wan": round(tot_mv_wan, 1) if tot_mv_wan is not None else None,
                "ma20": round(ma20, 2) if ma20 is not None else None,
                "ma60": round(ma60, 2) if ma60 is not None else None,
            },
            "health": {
                "score": final_score,
                "grade_label": grade_label,
                "grade_code": grade_code,
                "verdict": verdict,
                "pass_count": pass_cnt,
                "fail_count": fail_cnt,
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
    """Conservative, common-sense steady reference list for family investors (strictly <= as_of_date).

    Hard filters exclude ST, suspended, limit-up/down, new listings, loss-making stocks,
    overvalued stocks (PE > 35), tiny caps (< 100亿 when MV exists), high volatility (> 38%),
    chasing spikes (bias5 > 4.5% or ret20 > 18%), and speculative turnover (> 8%),
    and enforces max 1 stock per industry in the final list.
    """
    d_idx = panel.date_index(as_of_date)
    n = panel.n_stocks
    raw_c = np.asarray(panel.fields["raw_close"][: d_idx + 1, :], dtype=np.float64)
    rets = np.asarray(panel.fields["returns"][max(0, d_idx - 19) : d_idx + 1, :], dtype=np.float64)
    pe = np.asarray(panel.fields["pe_ttm"][d_idx, :], dtype=np.float64)
    dv = np.asarray(panel.fields["dv_ttm"][d_idx, :], dtype=np.float64)
    mv_wan = np.asarray(panel.fields["total_mv"][d_idx, :], dtype=np.float64)
    turn = np.asarray(panel.fields["turnover"][d_idx, :], dtype=np.float64)
    pct = np.asarray(panel.fields["pct_chg"][d_idx, :], dtype=np.float64)

    cl = raw_c[-1]
    ma5 = np.nanmean(raw_c[-5:], axis=0) if raw_c.shape[0] >= 5 else cl
    ma20 = np.nanmean(raw_c[-20:], axis=0) if raw_c.shape[0] >= 20 else cl
    with np.errstate(divide="ignore", invalid="ignore"):
        bias5 = (cl / ma5 - 1.0) * 100.0
        ret20 = ((cl / raw_c[-21]) - 1.0) * 100.0 if raw_c.shape[0] >= 21 else np.zeros(n)
        ann_vol = np.nanstd(rets, axis=0, ddof=1) * math.sqrt(252.0) * 100.0 if rets.shape[0] >= 10 else np.full(n, 25.0)

    has_mv_data = bool(np.sum(np.isfinite(mv_wan) & (mv_wan > 0)) > max(5, int(n * 0.2)))
    mv_yi = mv_wan / 1e4

    candidates: List[Tuple[float, int, List[str]]] = []
    for s_idx in range(n):
        if not bool(panel.tradable_buy[d_idx, s_idx]) or not bool(panel.tradable_sell[d_idx, s_idx]):
            continue
        c_val = safe_float(cl[s_idx])
        pe_v = safe_float(pe[s_idx])
        vol_v = safe_float(ann_vol[s_idx])
        b5_v = safe_float(bias5[s_idx])
        r20_v = safe_float(ret20[s_idx])
        t_v = safe_float(turn[s_idx])
        dv_v = safe_float(dv[s_idx]) or 0.0
        mv_v = safe_float(mv_yi[s_idx])
        m20_v = safe_float(ma20[s_idx])

        # Hard common-sense safety gates for parents: no losses, no pricey bubbles, no small speculative spikes
        if c_val is None or c_val <= 3.0:
            continue
        if pe_v is None or pe_v <= 0.0 or pe_v > 35.0:
            continue
        if vol_v is None or vol_v > 38.0:
            continue
        if b5_v is None or b5_v > 4.5 or b5_v < -5.0:
            continue
        if r20_v is not None and (r20_v > 18.0 or r20_v < -12.0):
            continue
        if t_v is not None and t_v > 8.0:
            continue
        if has_mv_data and (mv_v is None or mv_v < 100.0):
            continue

        # Simple, transparent, interpretable ranking score (higher = steadier / better value)
        val_score = max(0.0, (35.0 - pe_v) / 35.0) * 35.0
        div_score = min(dv_v, 7.0) / 7.0 * 30.0
        vol_score = max(0.0, (38.0 - vol_v) / 38.0) * 30.0
        size_score = min(math.log10(max(mv_v or 100.0, 100.0)) - 2.0, 2.0) * 8.0 if has_mv_data else 5.0
        trend_bonus = 6.0 if (m20_v is not None and c_val >= m20_v) else 0.0

        if mode == "low_vol":
            rank_score = vol_score * 1.6 + val_score * 0.7 + div_score * 0.5 + size_score + trend_bonus
        else:
            rank_score = div_score * 1.4 + val_score * 1.2 + vol_score * 0.8 + size_score + trend_bonus

        reasons: List[str] = []
        if dv_v >= 2.5:
            reasons.append(f"股息率 {dv_v:.2f}%")
        reasons.append(f"市盈率 {pe_v:.1f} 倍")
        reasons.append(f"年化波动 {vol_v:.1f}%")
        if mv_v is not None and mv_v >= 300.0:
            reasons.append(f"大盘蓝筹 {mv_v:.0f}亿")
        candidates.append((rank_score, s_idx, reasons[:3]))

    candidates.sort(key=lambda x: x[0], reverse=True)

    # Industry diversification: at most 1 stock per industry in Top-K so parents never pile into one sector!
    chosen: List[Dict[str, Any]] = []
    seen_ind: set = set()
    for _score, s_idx, reasons in candidates:
        ind = str(panel.industries[s_idx])
        if ind in seen_ind and len(candidates) > top_k * 2:
            continue
        seen_ind.add(ind)
        chk = build_family_stock_check(panel, str(panel.symbols[s_idx]), as_of_date=as_of_date, lookback=20)
        chosen.append(
            {
                "rank": len(chosen) + 1,
                "ts_code": str(panel.symbols[s_idx]),
                "name": str(panel.names[s_idx]),
                "industry": ind,
                "close_price": safe_float(cl[s_idx]),
                "pct_chg": round(float(pct[s_idx]), 2) if np.isfinite(pct[s_idx]) else None,
                "health_score": chk["health"]["score"],
                "grade_label": chk["health"]["grade_label"],
                "reasons": reasons,
            }
        )
        if len(chosen) >= top_k:
            break

    return sanitize_json(
        {
            "mode": mode,
            "mode_label": "低波防守（走势平稳）" if mode == "low_vol" else "稳健红利（低估分红）",
            "as_of_date": str(panel.dates[d_idx]),
            "as_of_formatted": fmt_date(str(panel.dates[d_idx])),
            "rules_summary": "已自动过滤 ST/停牌/亏损/高估(PE>35)/高波动(>38%)/追高及小盘股，并按行业分散",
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

    return sanitize_json(
        {
            "as_of_date": date_str,
            "as_of_formatted": date_fmt,
            "mood_code": mood_code,
            "mood_label": mood_label,
            "headline": headline,
            "family_tip": family_tip,
            "bullets": bullets,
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
