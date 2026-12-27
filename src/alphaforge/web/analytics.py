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

    def ensure_defaults(self, panel: MarketPanel) -> List[str]:
        sym_set = {str(s) for s in panel.symbols}
        existing = [c for c in self.list_codes() if c in sym_set]
        if existing:
            return existing
        defaults = [s for s in PREFERRED_DEFAULT_WATCHLIST if s in sym_set][:6]
        if not defaults:
            defaults = [str(s) for s in panel.symbols[:6]]
        self.replace_codes(defaults)
        return defaults

    def list_codes(self) -> List[str]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT ts_code FROM watchlist ORDER BY sort_order ASC, added_at ASC").fetchall()
        return [str(r[0]) for r in rows]

    def replace_codes(self, codes: Sequence[str]) -> List[str]:
        now = datetime.now(timezone.utc).isoformat()
        dedup: List[str] = []
        seen: set = set()
        for c in codes:
            if c not in seen:
                seen.add(c)
                dedup.append(c)
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM watchlist")
            for idx, c in enumerate(dedup):
                conn.execute(
                    "INSERT INTO watchlist (ts_code, sort_order, added_at) VALUES (?, ?, ?)",
                    (c, idx, now),
                )
            conn.commit()
        return dedup

    def add_codes(self, codes: Sequence[str]) -> List[str]:
        cur = self.list_codes()
        seen = set(cur)
        merged = list(cur)
        for c in codes:
            if c not in seen:
                seen.add(c)
                merged.append(c)
        return self.replace_codes(merged[:40])

    def remove_code(self, ts_code: str) -> List[str]:
        cur = [c for c in self.list_codes() if c != ts_code]
        return self.replace_codes(cur)

    def toggle_code(self, ts_code: str) -> Tuple[bool, List[str]]:
        cur = self.list_codes()
        if ts_code in cur:
            if len(cur) > 1:
                cur.remove(ts_code)
                return False, self.replace_codes(cur)
            return True, cur
        return True, self.replace_codes([ts_code] + cur[:39])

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
