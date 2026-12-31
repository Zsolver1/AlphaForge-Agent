"""Admin-only Low-Frequency Discretionary Swing Trading Desk Engine.

Design principles:
- Completely isolated SQLite storage (`swing_desk.db`), zero shared state with family accounts.
- Covers all 5,502 A-shares in the loaded MarketPanel PLUS 30 curated high-liquidity A-share / QDII ETFs.
- Supports 3 pluggable execution modes:
    * `approval` (default): trigger creates a pending order + optional WeChat push -> 1-tap human approve/reject
    * `paper`: automatic A-share T+1 paper broker simulation (real commission, stamp duty & slippage)
    * `miniqmt`: approved/triggered orders enter a deterministic idempotent queue for Windows `xtquant`
- Deterministic rules ONLY trigger orders — LLM is strictly advisory (e.g., thesis devil's-advocate critique).
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import urllib.request
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from alphaforge.sandbox import MarketPanel
from alphaforge.web.analytics import StockSearchIndex, fmt_date, safe_float, sanitize_json
from alphaforge.web.live_sync import CN_TZ, ts_code_to_tencent

# 30 high-liquidity broad-based, dividend, sector & cross-border swing ETFs
CURATED_SWING_ETFS: Tuple[Dict[str, Any], ...] = (
    # Broad-based (7)
    {"ts_code": "510300.SH", "name": "沪深300ETF", "category": "宽基指数", "pinyin": "hs300etf", "is_t0": False},
    {"ts_code": "510500.SH", "name": "中证500ETF", "category": "宽基指数", "pinyin": "zz500etf", "is_t0": False},
    {"ts_code": "512100.SH", "name": "中证1000ETF", "category": "宽基指数", "pinyin": "zz1000etf", "is_t0": False},
    {"ts_code": "510050.SH", "name": "上证50ETF", "category": "宽基指数", "pinyin": "sz50etf", "is_t0": False},
    {"ts_code": "159915.SZ", "name": "创业板ETF", "category": "宽基指数", "pinyin": "cybetf", "is_t0": False},
    {"ts_code": "588000.SH", "name": "科创50ETF", "category": "宽基指数", "pinyin": "kc50etf", "is_t0": False},
    {"ts_code": "563300.SH", "name": "中证2000ETF", "category": "宽基指数", "pinyin": "zz2000etf", "is_t0": False},
    # Dividend & Defensive (4)
    {"ts_code": "510880.SH", "name": "红利ETF", "category": "红利防守", "pinyin": "hletf", "is_t0": False},
    {"ts_code": "512890.SH", "name": "红利低波ETF", "category": "红利防守", "pinyin": "hldbetf", "is_t0": False},
    {"ts_code": "515080.SH", "name": "中证红利ETF", "category": "红利防守", "pinyin": "zzhletf", "is_t0": False},
    {"ts_code": "159545.SZ", "name": "恒生红利低波ETF", "category": "红利防守", "pinyin": "hshldbetf", "is_t0": True},
    # Tech & Growth (6)
    {"ts_code": "512480.SH", "name": "半导体ETF", "category": "科技成长", "pinyin": "bdtetf", "is_t0": False},
    {"ts_code": "159995.SZ", "name": "芯片ETF", "category": "科技成长", "pinyin": "xpetf", "is_t0": False},
    {"ts_code": "515000.SH", "name": "科技ETF", "category": "科技成长", "pinyin": "kjetf", "is_t0": False},
    {"ts_code": "515880.SH", "name": "通信ETF", "category": "科技成长", "pinyin": "txetf", "is_t0": False},
    {"ts_code": "159819.SZ", "name": "人工智能ETF", "category": "科技成长", "pinyin": "rgznetf", "is_t0": False},
    {"ts_code": "512720.SH", "name": "计算机ETF", "category": "科技成长", "pinyin": "jsjetf", "is_t0": False},
    # Cyclical, Gold & Defense (5)
    {"ts_code": "518880.SH", "name": "黄金ETF", "category": "黄金周期", "pinyin": "hjetf", "is_t0": True},
    {"ts_code": "512400.SH", "name": "有色金属ETF", "category": "黄金周期", "pinyin": "ysjsetf", "is_t0": False},
    {"ts_code": "515220.SH", "name": "煤炭ETF", "category": "黄金周期", "pinyin": "mtetf", "is_t0": False},
    {"ts_code": "159611.SZ", "name": "电力ETF", "category": "黄金周期", "pinyin": "dletf", "is_t0": False},
    {"ts_code": "512660.SH", "name": "军工ETF", "category": "黄金周期", "pinyin": "jgetf", "is_t0": False},
    # Consumer, Healthcare & Finance (5)
    {"ts_code": "159928.SZ", "name": "消费ETF", "category": "消费医药金融", "pinyin": "xfetf", "is_t0": False},
    {"ts_code": "512690.SH", "name": "酒ETF", "category": "消费医药金融", "pinyin": "jetf", "is_t0": False},
    {"ts_code": "512010.SH", "name": "医药ETF", "category": "消费医药金融", "pinyin": "yyetf", "is_t0": False},
    {"ts_code": "512880.SH", "name": "证券ETF", "category": "消费医药金融", "pinyin": "zqetf", "is_t0": False},
    {"ts_code": "512800.SH", "name": "银行ETF", "category": "消费医药金融", "pinyin": "yhetf", "is_t0": False},
    # Cross-border QDII (3, T+0)
    {"ts_code": "513180.SH", "name": "恒生科技ETF", "category": "跨境T+0", "pinyin": "hskjetf", "is_t0": True},
    {"ts_code": "513050.SH", "name": "中概互联网ETF", "category": "跨境T+0", "pinyin": "zghlwetf", "is_t0": True},
    {"ts_code": "513100.SH", "name": "纳指ETF", "category": "跨境T+0", "pinyin": "nzetf", "is_t0": True},
)

ETF_BY_CODE: Dict[str, Dict[str, Any]] = {e["ts_code"]: dict(e) for e in CURATED_SWING_ETFS}
ETF_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param={qcode},day,,,{count},qfq"

_etf_bar_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
_etf_cache_lock = threading.Lock()
_etf_disk_cache: Optional[Dict[str, List[Dict[str, Any]]]] = None
_etf_disk_mtime: float = 0.0


def calculate_ashare_trade_costs(
    *,
    asset_type: str,
    side: str,
    price: float,
    shares: int,
    apply_slippage: bool = True,
    commission_stock_bps: float = 1.5,
    commission_stock_min: float = 5.0,
    commission_etf_bps: float = 0.5,
    commission_etf_min: float = 0.5,
    transfer_fee_bps: float = 0.1,
    stamp_duty_sell_bps: float = 5.0,
    slippage_stock_bps: float = 8.0,
    slippage_etf_bps: float = 5.0,
) -> Dict[str, float]:
    """Exact 2025-2026 China A-share statutory trade cost breakdown.

    - A-share stocks:
      * Broker commission (both sides): default 0.015% (万1.5), minimum ¥5.00 per order
      * CSDC transfer fee (过户费, both sides): 0.001% (万0.1)
      * Stamp duty (印花税, SELL ONLY): 0.05% (千0.5)
      * Realistic slippage rounded to ¥0.01 tick
    - On-exchange ETFs:
      * Broker commission (both sides): default 0.005% (万0.5), minimum ¥0.50
      * Transfer fee: ¥0 (exempt)
      * Stamp duty: ¥0 (exempt)
      * Realistic slippage rounded to ¥0.001 tick
    """
    is_etf = asset_type == "etf"
    side_u = side.upper()
    dec = 3 if is_etf else 2
    tick = 0.001 if is_etf else 0.01

    slip_bps = (slippage_etf_bps if is_etf else slippage_stock_bps) if apply_slippage else 0.0
    raw_exec = price * (1.0 + slip_bps / 10000.0 if side_u == "BUY" else 1.0 - slip_bps / 10000.0)
    exec_price = max(tick, round(round(raw_exec / tick) * tick, dec))
    notional = exec_price * shares
    slippage_rmb = round(abs(exec_price - price) * shares, 2)

    if is_etf:
        commission = round(max(commission_etf_min, notional * (commission_etf_bps / 10000.0)), 2)
        transfer_fee = 0.0
        stamp_duty = 0.0
    else:
        commission = round(max(commission_stock_min, notional * (commission_stock_bps / 10000.0)), 2)
        transfer_fee = round(notional * (transfer_fee_bps / 10000.0), 2)
        stamp_duty = round(notional * (stamp_duty_sell_bps / 10000.0), 2) if side_u == "SELL" else 0.0

    total_fees = round(commission + transfer_fee + stamp_duty, 2)
    return {
        "exec_price": exec_price,
        "notional": round(notional, 2),
        "commission": commission,
        "transfer_fee": transfer_fee,
        "stamp_duty": stamp_duty,
        "slippage": slippage_rmb,
        "total_fees": total_fees,
    }


def _load_etf_disk_cache(cache_path: Optional[Path] = None) -> Dict[str, List[Dict[str, Any]]]:
    global _etf_disk_cache, _etf_disk_mtime
    cands = [cache_path] if cache_path else [
        Path(__file__).resolve().parents[3] / "data" / "processed" / "etf_kline_7y.json",
    ]
    for p in cands:
        if p and p.is_file():
            mt = p.stat().st_mtime
            if _etf_disk_cache is not None and mt == _etf_disk_mtime:
                return _etf_disk_cache
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    _etf_disk_cache = loaded
                    _etf_disk_mtime = mt
                    return loaded
            except Exception:
                return {}
    return {}


def is_etf_code(ts_code: str) -> bool:
    return (ts_code or "").strip().upper() in ETF_BY_CODE


def is_t0_asset(ts_code: str) -> bool:
    meta = ETF_BY_CODE.get((ts_code or "").strip().upper())
    return bool(meta and meta.get("is_t0"))


def round_lot_shares(raw_shares: float) -> int:
    """Round shares down to standard A-share 100-share board lots."""
    if not math.isfinite(raw_shares) or raw_shares < 100:
        return 0
    return int(raw_shares // 100) * 100


def _direct_get_utf8(url: str, timeout: float = 8.0) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "*/*",
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_tencent_fqkline(raw_text: str, qcode: str) -> List[Dict[str, Any]]:
    """Parse `proxy.finance.qq.com` qfq daily K-line JSON into OHLCV bar dicts."""
    payload = json.loads(raw_text or "{}")
    node = (payload.get("data") or {}).get(qcode) or {}
    rows = node.get("qfqday") or node.get("day") or []
    bars: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, list) or len(r) < 5:
            continue
        dt = str(r[0]).strip()
        op = safe_float(r[1])
        cl = safe_float(r[2])
        hi = safe_float(r[3])
        lo = safe_float(r[4])
        vol = safe_float(r[5]) if len(r) > 5 else 0.0
        if not dt or cl is None or cl <= 0:
            continue
        bars.append(
            {
                "time": dt,
                "open": round(op if op and op > 0 else cl, 3),
                "high": round(hi if hi and hi > 0 else cl, 3),
                "low": round(lo if lo and lo > 0 else cl, 3),
                "close": round(cl, 3),
                "volume": float(vol or 0.0),
            }
        )
    return bars


def fetch_etf_daily_bars(
    ts_code: str,
    *,
    count: int = 160,
    timeout: float = 8.0,
    ttl_sec: float = 600.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
    etf_cache_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Fetch qfq daily K-line history for an ETF (disk 7Y cache -> memory cache -> Tencent multi-window)."""
    code = (ts_code or "").strip().upper()
    qcode = ts_code_to_tencent(code)
    if not qcode:
        return []
    if fetcher is None:
        disk_map = _load_etf_disk_cache(etf_cache_path)
        if code in disk_map and len(disk_map[code]) >= min(count, 60):
            return [dict(b) for b in disk_map[code][-count:]]
        now_ts = time.time()
        with _etf_cache_lock:
            cached = _etf_bar_cache.get(code)
            if cached and (now_ts - cached[0]) < ttl_sec and len(cached[1]) >= min(count, 60):
                return [dict(b) for b in cached[1][-count:]]
    fn = fetcher or _direct_get_utf8
    if count > 640 and fetcher is None:
        # Stitch multi-year windows (2020..today) when full 7Y disk cache not yet built
        by_dt: Dict[str, Dict[str, Any]] = {}
        end_iso = datetime.now(CN_TZ).strftime("%Y-%m-%d")
        for ws, we in [("2020-01-01", "2021-12-31"), ("2022-01-01", "2023-12-31"), ("2024-01-01", end_iso)]:
            u = f"https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get?param={qcode},day,{ws},{we},640,qfq"
            try:
                for b in parse_tencent_fqkline(fn(u, timeout), qcode):
                    by_dt[b["time"]] = b
            except Exception:
                continue
        bars = [by_dt[k] for k in sorted(by_dt)]
    else:
        url = ETF_KLINE_URL.format(qcode=qcode, count=min(640, max(count, 160)))
        bars = parse_tencent_fqkline(fn(url, timeout), qcode)
    if bars and fetcher is None:
        with _etf_cache_lock:
            if len(_etf_bar_cache) > 80:
                _etf_bar_cache.clear()
            _etf_bar_cache[code] = (time.time(), bars)
    return [dict(b) for b in bars[-count:]]


def build_panel_stock_bars(
    panel: MarketPanel,
    ts_code: str,
    *,
    as_of_date: str,
    count: int = 160,
) -> List[Dict[str, Any]]:
    """Extract OHLCV daily bars (qfq adjusted when `adjusted=True`) from MarketPanel up to `as_of_date`."""
    d_idx = panel.date_index(as_of_date)
    s_idx = panel.symbol_index(ts_code)
    start = max(0, d_idx - count + 1)
    af_a = panel.fields["adj_factor"][start : d_idx + 1, s_idx]
    af_end = safe_float(af_a[-1]) if len(af_a) else 1.0
    if not af_end or af_end <= 0:
        af_end = 1.0
    op_a = panel.fields["raw_open"][start : d_idx + 1, s_idx]
    hi_a = panel.fields["raw_high"][start : d_idx + 1, s_idx]
    lo_a = panel.fields["raw_low"][start : d_idx + 1, s_idx]
    cl_a = panel.fields["raw_close"][start : d_idx + 1, s_idx]
    vol_a = panel.fields["volume"][start : d_idx + 1, s_idx]
    lim_up_a = panel.is_limit_up[start : d_idx + 1, s_idx]
    lim_dn_a = panel.is_limit_down[start : d_idx + 1, s_idx]
    susp_a = panel.is_suspended[start : d_idx + 1, s_idx]
    dates_a = panel.dates[start : d_idx + 1]
    bars: List[Dict[str, Any]] = []
    for i in range(len(dates_a)):
        cl = safe_float(cl_a[i])
        if cl is None or cl <= 0:
            continue
        af_i = safe_float(af_a[i]) or af_end
        qfq = (af_i / af_end) if (af_i > 0 and af_end > 0) else 1.0
        op = (safe_float(op_a[i]) or cl) * qfq
        hi = (safe_float(hi_a[i]) or max(op / qfq, cl)) * qfq
        lo = (safe_float(lo_a[i]) or min(op / qfq, cl)) * qfq
        cl_q = cl * qfq
        vol = safe_float(vol_a[i]) or 0.0
        bars.append(
            {
                "time": fmt_date(str(dates_a[i])),
                "open": round(op, 2),
                "high": round(hi, 2),
                "low": round(lo, 2),
                "close": round(cl_q, 2),
                "volume": float(vol),
                "is_limit_up": bool(lim_up_a[i]),
                "is_limit_down": bool(lim_dn_a[i]),
                "is_suspended": bool(susp_a[i]),
            }
        )
    return bars


def overlay_live_quote_on_bars(
    bars: List[Dict[str, Any]],
    live_quote: Optional[Dict[str, Any]],
    *,
    decimals: int = 2,
) -> List[Dict[str, Any]]:
    """Overlay today's live quote onto the bar series without mutating the caller's list."""
    out = [dict(b) for b in bars]
    if not live_quote:
        return out
    lq_close = safe_float(live_quote.get("raw_close"))
    if lq_close is None or lq_close <= 0:
        return out
    lq_open = safe_float(live_quote.get("raw_open")) or lq_close
    lq_high = safe_float(live_quote.get("raw_high")) or max(lq_open, lq_close)
    lq_low = safe_float(live_quote.get("raw_low")) or min(lq_open, lq_close)
    lq_vol = safe_float(live_quote.get("volume")) or 0.0
    dt_raw = str(live_quote.get("trade_date") or "").strip()
    dt_fmt = fmt_date(dt_raw) if len(dt_raw) == 8 else (out[-1]["time"] if out else datetime.now(CN_TZ).strftime("%Y-%m-%d"))
    new_bar = {
        "time": dt_fmt,
        "open": round(lq_open, decimals),
        "high": round(lq_high, decimals),
        "low": round(lq_low, decimals),
        "close": round(lq_close, decimals),
        "volume": float(lq_vol),
    }
    if out and out[-1]["time"] == dt_fmt:
        out[-1] = new_bar
    elif not out or dt_fmt > out[-1]["time"]:
        out.append(new_bar)
    return out


def compute_swing_technicals(bars: List[Dict[str, Any]], *, decimals: int = 2) -> Dict[str, Any]:
    """Compute swing indicators (MA5/20/60, ATR14, RSI14, 20D/60D box levels, trend tag & suggested playbook)."""
    if not bars:
        return {
            "bars": [],
            "latest_price": None,
            "pct_chg": None,
            "ma5": None,
            "ma20": None,
            "ma60": None,
            "atr14": None,
            "atr14_pct": None,
            "rsi14": None,
            "support_20": None,
            "resistance_20": None,
            "support_60": None,
            "resistance_60": None,
            "dist_ma20_pct": None,
            "vol_ratio_5": None,
            "trend_tag": "暂无数据",
            "suggested_plan": {},
        }

    closes = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    highs = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    lows = np.array([float(b["low"]) for b in bars], dtype=np.float64)
    vols = np.array([float(b.get("volume") or 0.0) for b in bars], dtype=np.float64)
    n = len(closes)

    def _sma(arr: np.ndarray, w: int) -> np.ndarray:
        out = np.full(len(arr), np.nan, dtype=np.float64)
        if len(arr) >= w:
            cs = np.cumsum(np.insert(arr, 0, 0.0))
            out[w - 1 :] = (cs[w:] - cs[:-w]) / float(w)
        return out

    ma5_a = _sma(closes, 5)
    ma20_a = _sma(closes, 20)
    ma60_a = _sma(closes, 60)

    # ATR-14
    tr = np.zeros(n, dtype=np.float64)
    tr[0] = highs[0] - lows[0]
    if n > 1:
        prev_c = closes[:-1]
        tr[1:] = np.maximum(highs[1:] - lows[1:], np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)))
    atr14 = float(np.mean(tr[-14:])) if n >= 2 else float(tr[-1])
    last_c = float(closes[-1])
    prev_c_val = float(closes[-2]) if n >= 2 else last_c
    pct_chg = ((last_c / prev_c_val - 1.0) * 100.0) if prev_c_val > 0 else 0.0
    atr_pct = (atr14 / last_c * 100.0) if last_c > 0 else 0.0

    # RSI-14
    rsi14: Optional[float] = None
    if n >= 15:
        diff = np.diff(closes[-15:])
        gains = np.where(diff > 0, diff, 0.0)
        losses = np.where(diff < 0, -diff, 0.0)
        avg_g = float(np.mean(gains))
        avg_l = float(np.mean(losses))
        if avg_l <= 1e-12:
            rsi14 = 100.0 if avg_g > 0 else 50.0
        else:
            rs = avg_g / avg_l
            rsi14 = round(100.0 - 100.0 / (1.0 + rs), 1)

    sup20 = float(np.min(lows[-20:])) if n >= 1 else last_c
    res20 = float(np.max(highs[-20:])) if n >= 1 else last_c
    sup60 = float(np.min(lows[-60:])) if n >= 1 else last_c
    res60 = float(np.max(highs[-60:])) if n >= 1 else last_c

    ma5_v = safe_float(ma5_a[-1])
    ma20_v = safe_float(ma20_a[-1])
    ma60_v = safe_float(ma60_a[-1])
    dist_ma20 = ((last_c / ma20_v - 1.0) * 100.0) if (ma20_v and ma20_v > 0) else None
    vol_ratio: Optional[float] = None
    if n >= 6:
        avg5_v = float(np.mean(vols[-6:-1]))
        if avg5_v > 0:
            vol_ratio = round(float(vols[-1] / avg5_v), 2)

    if ma20_v and ma60_v:
        if last_c >= ma20_v >= ma60_v:
            trend_tag = "多头波段趋势"
        elif last_c < ma20_v and last_c < ma60_v:
            trend_tag = "弱势回调区间"
        else:
            trend_tag = "均线震荡箱体"
    else:
        trend_tag = "箱体观察期"

    enriched_bars: List[Dict[str, Any]] = []
    for i, b in enumerate(bars):
        enriched_bars.append(
            {
                **b,
                "ma5": round(float(ma5_a[i]), decimals) if np.isfinite(ma5_a[i]) else None,
                "ma20": round(float(ma20_a[i]), decimals) if np.isfinite(ma20_a[i]) else None,
                "ma60": round(float(ma60_a[i]), decimals) if np.isfinite(ma60_a[i]) else None,
            }
        )

    # Sensible conservative swing defaults (entry near pullback/MA20, stop = max(entry - 2*ATR, sup20*0.985))
    entry_hi = round(min(last_c, ma20_v * 1.01) if ma20_v else last_c * 0.99, decimals)
    entry_lo = round(max(sup20 * 0.995, entry_hi - max(atr14, last_c * 0.025)), decimals)
    if entry_lo >= entry_hi:
        entry_lo = round(entry_hi * 0.97, decimals)
    stop_cand = min(entry_lo - 1.5 * atr14, sup20 * 0.985)
    stop_floor = entry_hi * 0.90
    stop_loss = round(max(stop_floor, min(entry_hi * 0.95, stop_cand)), decimals)
    tp1 = round(max(res20, entry_hi * 1.08), decimals)
    tp2 = round(max(res60 * 1.03, entry_hi * 1.16), decimals)

    return sanitize_json(
        {
            "bars": enriched_bars,
            "latest_price": round(last_c, decimals),
            "pct_chg": round(pct_chg, 2),
            "ma5": round(ma5_v, decimals) if ma5_v else None,
            "ma20": round(ma20_v, decimals) if ma20_v else None,
            "ma60": round(ma60_v, decimals) if ma60_v else None,
            "atr14": round(atr14, decimals),
            "atr14_pct": round(atr_pct, 2),
            "rsi14": rsi14,
            "support_20": round(sup20, decimals),
            "resistance_20": round(res20, decimals),
            "support_60": round(sup60, decimals),
            "resistance_60": round(res60, decimals),
            "dist_ma20_pct": round(dist_ma20, 2) if dist_ma20 is not None else None,
            "vol_ratio_5": vol_ratio,
            "trend_tag": trend_tag,
            "suggested_plan": {
                "entry_low": entry_lo,
                "entry_high": entry_hi,
                "stop_loss": stop_loss,
                "tp1_price": tp1,
                "tp2_price": tp2,
                "trailing_activate_pct": 10.0,
                "trailing_pullback_pct": 4.0,
            },
        }
    )


def compute_risk_position_size(
    *,
    equity: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
    tp1_price: Optional[float] = None,
    max_single_pct: float = 20.0,
    available_cash: Optional[float] = None,
) -> Dict[str, Any]:
    """R-multiple '以损定仓' position sizer with 100-share board lots & single-stock cap."""
    if equity <= 0 or entry_price <= 0 or stop_loss <= 0 or stop_loss >= entry_price:
        return sanitize_json(
            {
                "valid": False,
                "message": "止损价必须严格低于计划买入价，才能按「以损定仓」计算仓位。",
                "recommended_shares": 0,
                "planned_amount": 0.0,
                "position_pct": 0.0,
                "max_loss_rmb": 0.0,
                "risk_reward_tp1": None,
            }
        )
    risk_budget = equity * max(0.2, min(5.0, risk_pct)) / 100.0
    risk_per_share = entry_price - stop_loss
    by_risk = round_lot_shares(risk_budget / risk_per_share)
    max_notional = equity * max(5.0, min(50.0, max_single_pct)) / 100.0
    by_cap = round_lot_shares(max_notional / entry_price)
    capped_by_single = by_risk > by_cap
    shares = min(by_risk, by_cap)
    capped_by_cash = False
    if available_cash is not None and available_cash >= 0:
        by_cash = round_lot_shares(available_cash * 0.998 / entry_price)
        if shares > by_cash:
            shares = by_cash
            capped_by_cash = True
    amt = shares * entry_price
    pos_pct = (amt / equity * 100.0) if equity > 0 else 0.0
    max_loss = shares * risk_per_share
    rr_tp1: Optional[float] = None
    if tp1_price is not None and tp1_price > entry_price:
        rr_tp1 = round((tp1_price - entry_price) / risk_per_share, 2)
    stop_dist_pct = (risk_per_share / entry_price) * 100.0

    note_parts = [f"止损距离 -{stop_dist_pct:.1f}%"]
    if capped_by_single:
        note_parts.append(f"已触发单票上限 {max_single_pct:.0f}% 封顶")
    if capped_by_cash:
        note_parts.append("受当前可用现金限制")
    if rr_tp1 is not None and rr_tp1 < 1.5:
        note_parts.append(f"盈亏比 {rr_tp1}:1 偏低，建议等更佳买点")
    elif rr_tp1 is not None:
        note_parts.append(f"第一目标盈亏比 {rr_tp1}:1")

    return sanitize_json(
        {
            "valid": True,
            "recommended_shares": int(shares),
            "planned_amount": round(amt, 2),
            "position_pct": round(pos_pct, 1),
            "max_loss_rmb": round(max_loss, 2),
            "stop_dist_pct": round(stop_dist_pct, 2),
            "risk_reward_tp1": rr_tp1,
            "capped_by_single_limit": capped_by_single,
            "capped_by_cash": capped_by_cash,
            "message": " · ".join(note_parts),
        }
    )


def search_desk_universe(
    query: str,
    panel: MarketPanel,
    search_index: StockSearchIndex,
    *,
    as_of_date: str,
    limit: int = 14,
) -> List[Dict[str, Any]]:
    """Unified search over the 30 curated swing ETFs AND all 5,502 A-shares."""
    q = (query or "").strip().lower()
    results: List[Dict[str, Any]] = []
    seen: set = set()

    # 1. Curated ETF matches first when query mentions 'etf' or matches ETF code/name/category/pinyin
    for e in CURATED_SWING_ETFS:
        code_l = e["ts_code"].lower()
        name_l = e["name"].lower()
        cat_l = e["category"].lower()
        py_l = e["pinyin"].lower()
        matched = (
            (not q)
            or (q == "etf")
            or (q in code_l)
            or (q in name_l)
            or (q in cat_l)
            or (q in py_l)
        )
        if matched:
            results.append(
                {
                    "ts_code": e["ts_code"],
                    "name": e["name"],
                    "industry": f"ETF · {e['category']}",
                    "asset_type": "etf",
                    "is_t0": bool(e["is_t0"]),
                }
            )
            seen.add(e["ts_code"])
            if len(results) >= (limit if q == "etf" else min(limit, 8)):
                break

    # 2. A-share stock matches from MarketPanel
    if q != "etf" and len(results) < limit:
        for row in search_index.search(query, panel, as_of_date, limit=limit):
            c = str(row["ts_code"])
            if c in seen:
                continue
            results.append(
                {
                    "ts_code": c,
                    "name": str(row["name"]),
                    "industry": str(row.get("industry") or "A股"),
                    "asset_type": "stock",
                    "is_t0": False,
                    "close": row.get("close"),
                    "pct_chg": row.get("pct_chg"),
                }
            )
            seen.add(c)
            if len(results) >= limit:
                break

    return results[:limit]


class SwingDeskStore:
    """Thread-safe isolated SQLite ledger for the admin-only discretionary swing desk."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS desk_settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    execution_mode TEXT NOT NULL DEFAULT 'approval',
                    kill_switch INTEGER NOT NULL DEFAULT 0,
                    initial_cash REAL NOT NULL DEFAULT 200000.0,
                    cash REAL NOT NULL DEFAULT 200000.0,
                    risk_per_trade_pct REAL NOT NULL DEFAULT 1.5,
                    max_single_pct REAL NOT NULL DEFAULT 20.0,
                    max_total_pct REAL NOT NULL DEFAULT 75.0,
                    max_daily_buy_pct REAL NOT NULL DEFAULT 25.0,
                    max_daily_orders INTEGER NOT NULL DEFAULT 15,
                    monthly_dd_limit_pct REAL NOT NULL DEFAULT 5.0,
                    peak_equity REAL NOT NULL DEFAULT 200000.0,
                    notify_wechat INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS desk_playbooks (
                    ts_code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    asset_type TEXT NOT NULL DEFAULT 'stock',
                    category TEXT NOT NULL DEFAULT '',
                    thesis TEXT NOT NULL DEFAULT '',
                    invalidation TEXT NOT NULL DEFAULT '',
                    active INTEGER NOT NULL DEFAULT 1,
                    entry_mode TEXT NOT NULL DEFAULT 'pullback',
                    entry_low REAL NOT NULL DEFAULT 0.0,
                    entry_high REAL NOT NULL DEFAULT 0.0,
                    tranches INTEGER NOT NULL DEFAULT 2,
                    tranches_filled INTEGER NOT NULL DEFAULT 0,
                    planned_shares INTEGER NOT NULL DEFAULT 0,
                    stop_loss REAL NOT NULL DEFAULT 0.0,
                    confirm_close_stop INTEGER NOT NULL DEFAULT 1,
                    tp1_price REAL NOT NULL DEFAULT 0.0,
                    tp1_sell_pct REAL NOT NULL DEFAULT 50.0,
                    tp1_hit INTEGER NOT NULL DEFAULT 0,
                    tp2_price REAL NOT NULL DEFAULT 0.0,
                    trailing_activate_pct REAL NOT NULL DEFAULT 10.0,
                    trailing_pullback_pct REAL NOT NULL DEFAULT 4.0,
                    peak_price_since_entry REAL NOT NULL DEFAULT 0.0,
                    last_trigger_date TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS desk_positions (
                    ts_code TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    asset_type TEXT NOT NULL DEFAULT 'stock',
                    shares INTEGER NOT NULL DEFAULT 0,
                    available_shares INTEGER NOT NULL DEFAULT 0,
                    locked_date TEXT NOT NULL DEFAULT '',
                    avg_cost REAL NOT NULL DEFAULT 0.0,
                    peak_price REAL NOT NULL DEFAULT 0.0,
                    opened_at TEXT NOT NULL,
                    thesis_snapshot TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS desk_orders (
                    order_id TEXT PRIMARY KEY,
                    ts_code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    asset_type TEXT NOT NULL DEFAULT 'stock',
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    trigger_price REAL NOT NULL,
                    reason_code TEXT NOT NULL,
                    reason_text TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    filled_price REAL NOT NULL DEFAULT 0.0,
                    commission REAL NOT NULL DEFAULT 0.0,
                    transfer_fee REAL NOT NULL DEFAULT 0.0,
                    stamp_duty REAL NOT NULL DEFAULT 0.0,
                    realized_pnl REAL NOT NULL DEFAULT 0.0,
                    realized_pnl_pct REAL NOT NULL DEFAULT 0.0,
                    broker_order_id TEXT NOT NULL DEFAULT '',
                    broker_note TEXT NOT NULL DEFAULT '',
                    trade_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS desk_journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    order_id TEXT NOT NULL,
                    ts_code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    shares INTEGER NOT NULL,
                    realized_pnl REAL NOT NULL,
                    realized_pnl_pct REAL NOT NULL,
                    peak_price REAL NOT NULL DEFAULT 0.0,
                    mfe_pct REAL NOT NULL DEFAULT 0.0,
                    reason_code TEXT NOT NULL,
                    thesis TEXT NOT NULL DEFAULT '',
                    review_note TEXT NOT NULL DEFAULT '',
                    closed_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS desk_equity_curve (
                    trade_date TEXT PRIMARY KEY,
                    total_equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    market_value REAL NOT NULL,
                    drawdown_pct REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            conn.execute(
                "INSERT OR IGNORE INTO desk_settings (id, updated_at) VALUES (1, ?)",
                (now_s,),
            )
            # Safe schema migration for existing DBs
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(desk_settings)").fetchall()}
            if "max_daily_buy_pct" not in cols:
                conn.execute("ALTER TABLE desk_settings ADD COLUMN max_daily_buy_pct REAL NOT NULL DEFAULT 25.0")
            if "max_daily_orders" not in cols:
                conn.execute("ALTER TABLE desk_settings ADD COLUMN max_daily_orders INTEGER NOT NULL DEFAULT 15")
            ord_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(desk_orders)").fetchall()}
            if "transfer_fee" not in ord_cols:
                conn.execute("ALTER TABLE desk_orders ADD COLUMN transfer_fee REAL NOT NULL DEFAULT 0.0")
            conn.commit()

    # ---------- Settings & Risk Switch ----------
    def get_settings(self) -> Dict[str, Any]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM desk_settings WHERE id = 1").fetchone()
            assert row is not None
            return {
                "execution_mode": str(row["execution_mode"]),
                "kill_switch": bool(row["kill_switch"]),
                "initial_cash": round(float(row["initial_cash"]), 2),
                "cash": round(float(row["cash"]), 2),
                "risk_per_trade_pct": round(float(row["risk_per_trade_pct"]), 2),
                "max_single_pct": round(float(row["max_single_pct"]), 1),
                "max_total_pct": round(float(row["max_total_pct"]), 1),
                "max_daily_buy_pct": round(float(row["max_daily_buy_pct"]), 1),
                "max_daily_orders": int(row["max_daily_orders"]),
                "monthly_dd_limit_pct": round(float(row["monthly_dd_limit_pct"]), 1),
                "peak_equity": round(float(row["peak_equity"]), 2),
                "notify_wechat": bool(row["notify_wechat"]),
                "updated_at": str(row["updated_at"]),
            }

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, closing(self._connect()) as conn:
            cur = self.get_settings()
            mode = str(patch.get("execution_mode", cur["execution_mode"])).strip().lower()
            if mode not in ("approval", "paper", "miniqmt"):
                raise ValueError("执行模式仅支持 approval / paper / miniqmt。")
            kill = 1 if bool(patch.get("kill_switch", cur["kill_switch"])) else 0
            risk_pct = max(0.2, min(5.0, float(patch.get("risk_per_trade_pct", cur["risk_per_trade_pct"]))))
            max_single = max(5.0, min(50.0, float(patch.get("max_single_pct", cur["max_single_pct"]))))
            max_total = max(10.0, min(100.0, float(patch.get("max_total_pct", cur["max_total_pct"]))))
            max_day_buy = max(5.0, min(100.0, float(patch.get("max_daily_buy_pct", cur["max_daily_buy_pct"]))))
            max_day_ord = max(1, min(100, int(patch.get("max_daily_orders", cur["max_daily_orders"]))))
            dd_lim = max(1.0, min(30.0, float(patch.get("monthly_dd_limit_pct", cur["monthly_dd_limit_pct"]))))
            notify = 1 if bool(patch.get("notify_wechat", cur["notify_wechat"])) else 0
            conn.execute(
                """
                UPDATE desk_settings
                SET execution_mode=?, kill_switch=?, risk_per_trade_pct=?, max_single_pct=?,
                    max_total_pct=?, max_daily_buy_pct=?, max_daily_orders=?,
                    monthly_dd_limit_pct=?, notify_wechat=?, updated_at=?
                WHERE id = 1
                """,
                (mode, kill, risk_pct, max_single, max_total, max_day_buy, max_day_ord, dd_lim, notify, now_s),
            )
            conn.commit()
        return self.get_settings()

    def get_daily_order_stats(self, trade_date: str) -> Tuple[int, float]:
        """Return `(non-rejected order count, cumulative BUY notional)` for `trade_date`."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT COUNT(*),
                       COALESCE(SUM(CASE WHEN side = 'BUY' THEN shares * limit_price ELSE 0 END), 0)
                FROM desk_orders
                WHERE trade_date = ? AND status NOT IN ('rejected', 'cancelled', 'failed')
                """,
                (trade_date,),
            ).fetchone()
            return int(row[0]), float(row[1])

    def reset_paper_account(self, initial_cash: float = 200000.0) -> Dict[str, Any]:
        cap = max(10000.0, min(50000000.0, float(initial_cash)))
        now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, closing(self._connect()) as conn:
            conn.execute("DELETE FROM desk_positions")
            conn.execute("DELETE FROM desk_orders")
            conn.execute("DELETE FROM desk_journal")
            conn.execute("DELETE FROM desk_equity_curve")
            conn.execute(
                "UPDATE desk_playbooks SET tranches_filled=0, tp1_hit=0, peak_price_since_entry=0.0, last_trigger_date=''"
            )
            conn.execute(
                "UPDATE desk_settings SET initial_cash=?, cash=?, peak_equity=?, kill_switch=0, updated_at=? WHERE id=1",
                (cap, cap, cap, now_s),
            )
            conn.commit()
        return self.get_settings()

    # ---------- Playbooks (Swing Watchlist & Rules) ----------
    def list_playbooks(self) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM desk_playbooks ORDER BY active DESC, updated_at DESC").fetchall()
            return [self._row_to_playbook(r) for r in rows]

    def get_playbook(self, ts_code: str) -> Optional[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM desk_playbooks WHERE ts_code = ?", (ts_code.upper(),)).fetchone()
            return self._row_to_playbook(row) if row else None

    @staticmethod
    def _row_to_playbook(r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "ts_code": str(r["ts_code"]),
            "name": str(r["name"]),
            "asset_type": str(r["asset_type"]),
            "category": str(r["category"]),
            "thesis": str(r["thesis"]),
            "invalidation": str(r["invalidation"]),
            "active": bool(r["active"]),
            "entry_mode": str(r["entry_mode"]),
            "entry_low": round(float(r["entry_low"]), 3),
            "entry_high": round(float(r["entry_high"]), 3),
            "tranches": int(r["tranches"]),
            "tranches_filled": int(r["tranches_filled"]),
            "planned_shares": int(r["planned_shares"]),
            "stop_loss": round(float(r["stop_loss"]), 3),
            "confirm_close_stop": bool(r["confirm_close_stop"]),
            "tp1_price": round(float(r["tp1_price"]), 3),
            "tp1_sell_pct": round(float(r["tp1_sell_pct"]), 1),
            "tp1_hit": bool(r["tp1_hit"]),
            "tp2_price": round(float(r["tp2_price"]), 3),
            "trailing_activate_pct": round(float(r["trailing_activate_pct"]), 1),
            "trailing_pullback_pct": round(float(r["trailing_pullback_pct"]), 1),
            "peak_price_since_entry": round(float(r["peak_price_since_entry"]), 3),
            "last_trigger_date": str(r["last_trigger_date"]),
            "updated_at": str(r["updated_at"]),
        }

    def upsert_playbook(self, data: Dict[str, Any]) -> Dict[str, Any]:
        code = str(data["ts_code"]).strip().upper()
        name = str(data.get("name") or code).strip()
        asset_type = "etf" if is_etf_code(code) else str(data.get("asset_type") or "stock")
        category = str(data.get("category") or (ETF_BY_CODE[code]["category"] if code in ETF_BY_CODE else ""))
        entry_mode = str(data.get("entry_mode") or "pullback").strip().lower()
        if entry_mode not in ("pullback", "breakout"):
            entry_mode = "pullback"
        entry_low = max(0.0, float(data.get("entry_low") or 0.0))
        entry_high = max(0.0, float(data.get("entry_high") or 0.0))
        if entry_low > 0 and entry_high > 0 and entry_low > entry_high:
            entry_low, entry_high = entry_high, entry_low
        tranches = max(1, min(3, int(data.get("tranches") or 2)))
        planned = round_lot_shares(float(data.get("planned_shares") or 0))
        stop_loss = max(0.0, float(data.get("stop_loss") or 0.0))
        tp1 = max(0.0, float(data.get("tp1_price") or 0.0))
        tp1_pct = max(10.0, min(100.0, float(data.get("tp1_sell_pct") or 50.0)))
        tp2 = max(0.0, float(data.get("tp2_price") or 0.0))
        tr_act = max(0.0, min(100.0, float(data.get("trailing_activate_pct") or 10.0)))
        tr_pb = max(1.0, min(30.0, float(data.get("trailing_pullback_pct") or 4.0)))
        now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")

        with self._lock, closing(self._connect()) as conn:
            existing = conn.execute("SELECT tranches_filled, tp1_hit, peak_price_since_entry, last_trigger_date FROM desk_playbooks WHERE ts_code=?", (code,)).fetchone()
            t_filled = int(existing["tranches_filled"]) if existing else 0
            tp1_hit = int(existing["tp1_hit"]) if existing else 0
            peak_p = float(existing["peak_price_since_entry"]) if existing else 0.0
            last_td = str(existing["last_trigger_date"]) if existing else ""
            if bool(data.get("reset_triggers")):
                t_filled, tp1_hit, last_td = 0, 0, ""
            conn.execute(
                """
                INSERT INTO desk_playbooks (
                    ts_code, name, asset_type, category, thesis, invalidation, active,
                    entry_mode, entry_low, entry_high, tranches, tranches_filled, planned_shares,
                    stop_loss, confirm_close_stop, tp1_price, tp1_sell_pct, tp1_hit, tp2_price,
                    trailing_activate_pct, trailing_pullback_pct, peak_price_since_entry,
                    last_trigger_date, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ts_code) DO UPDATE SET
                    name=excluded.name, asset_type=excluded.asset_type, category=excluded.category,
                    thesis=excluded.thesis, invalidation=excluded.invalidation, active=excluded.active,
                    entry_mode=excluded.entry_mode, entry_low=excluded.entry_low, entry_high=excluded.entry_high,
                    tranches=excluded.tranches, tranches_filled=excluded.tranches_filled,
                    planned_shares=excluded.planned_shares, stop_loss=excluded.stop_loss,
                    confirm_close_stop=excluded.confirm_close_stop, tp1_price=excluded.tp1_price,
                    tp1_sell_pct=excluded.tp1_sell_pct, tp1_hit=excluded.tp1_hit, tp2_price=excluded.tp2_price,
                    trailing_activate_pct=excluded.trailing_activate_pct,
                    trailing_pullback_pct=excluded.trailing_pullback_pct,
                    peak_price_since_entry=excluded.peak_price_since_entry,
                    last_trigger_date=excluded.last_trigger_date, updated_at=excluded.updated_at
                """,
                (
                    code,
                    name,
                    asset_type,
                    category,
                    str(data.get("thesis") or "").strip()[:400],
                    str(data.get("invalidation") or "").strip()[:300],
                    1 if bool(data.get("active", True)) else 0,
                    entry_mode,
                    entry_low,
                    entry_high,
                    tranches,
                    t_filled,
                    planned,
                    stop_loss,
                    1 if bool(data.get("confirm_close_stop", True)) else 0,
                    tp1,
                    tp1_pct,
                    tp1_hit,
                    tp2,
                    tr_act,
                    tr_pb,
                    peak_p,
                    last_td,
                    now_s,
                ),
            )
            conn.commit()
        pb = self.get_playbook(code)
        assert pb is not None
        return pb

    def delete_playbook(self, ts_code: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM desk_playbooks WHERE ts_code = ?", (ts_code.upper(),))
            conn.commit()
            return cur.rowcount > 0

    # ---------- Positions & T+1 Rollover ----------
    def unlock_t1_positions(self, current_trade_date: str) -> None:
        """Unlock A-share T+1 positions whenever trading day advances past `locked_date`."""
        if not current_trade_date:
            return
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                UPDATE desk_positions
                SET available_shares = shares, locked_date = ''
                WHERE locked_date != '' AND locked_date < ?
                """,
                (current_trade_date,),
            )
            conn.commit()

    def list_positions(self, current_trade_date: str = "") -> List[Dict[str, Any]]:
        if current_trade_date:
            self.unlock_t1_positions(current_trade_date)
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM desk_positions WHERE shares > 0 ORDER BY opened_at DESC").fetchall()
            return [
                {
                    "ts_code": str(r["ts_code"]),
                    "name": str(r["name"]),
                    "asset_type": str(r["asset_type"]),
                    "shares": int(r["shares"]),
                    "available_shares": int(r["available_shares"]),
                    "locked_shares": max(0, int(r["shares"]) - int(r["available_shares"])),
                    "locked_date": str(r["locked_date"]),
                    "avg_cost": round(float(r["avg_cost"]), 3),
                    "peak_price": round(float(r["peak_price"]), 3),
                    "opened_at": str(r["opened_at"]),
                    "thesis_snapshot": str(r["thesis_snapshot"]),
                }
                for r in rows
            ]

    def get_position(self, ts_code: str, current_trade_date: str = "") -> Optional[Dict[str, Any]]:
        if current_trade_date:
            self.unlock_t1_positions(current_trade_date)
        with self._lock, closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM desk_positions WHERE ts_code = ? AND shares > 0", (ts_code.upper(),)).fetchone()
            if not r:
                return None
            return {
                "ts_code": str(r["ts_code"]),
                "name": str(r["name"]),
                "asset_type": str(r["asset_type"]),
                "shares": int(r["shares"]),
                "available_shares": int(r["available_shares"]),
                "locked_shares": max(0, int(r["shares"]) - int(r["available_shares"])),
                "locked_date": str(r["locked_date"]),
                "avg_cost": round(float(r["avg_cost"]), 3),
                "peak_price": round(float(r["peak_price"]), 3),
                "opened_at": str(r["opened_at"]),
                "thesis_snapshot": str(r["thesis_snapshot"]),
            }

    # ---------- Orders & Execution ----------
    def list_orders(self, *, status: Optional[str] = None, limit: int = 80) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM desk_orders WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM desk_orders ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def has_open_order(self, ts_code: str, side: str, reason_code: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT 1 FROM desk_orders
                WHERE ts_code = ? AND side = ? AND reason_code = ?
                  AND status IN ('pending_approval', 'queued_live')
                LIMIT 1
                """,
                (ts_code.upper(), side.upper(), reason_code),
            ).fetchone()
            return row is not None

    def create_order(
        self,
        *,
        ts_code: str,
        name: str,
        asset_type: str,
        side: str,
        shares: int,
        limit_price: float,
        trigger_price: float,
        reason_code: str,
        reason_text: str,
        execution_mode: str,
        trade_date: str,
    ) -> Dict[str, Any]:
        side_u = side.upper()
        if side_u not in ("BUY", "SELL"):
            raise ValueError("订单方向必须是 BUY 或 SELL。")
        lot_shares = round_lot_shares(shares) if side_u == "BUY" else int(shares)
        if lot_shares <= 0:
            raise ValueError("委托股数必须大于 0（买入需 100 股整数倍）。")
        if limit_price <= 0:
            raise ValueError("委托限价必须大于 0。")
        order_id = f"SW{datetime.now(CN_TZ).strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8].upper()}"
        now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        init_status = "pending_approval" if execution_mode == "approval" else (
            "queued_live" if execution_mode == "miniqmt" else "pending_paper"
        )
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO desk_orders (
                    order_id, ts_code, name, asset_type, side, shares, limit_price, trigger_price,
                    reason_code, reason_text, execution_mode, status, trade_date, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    ts_code.upper(),
                    name,
                    asset_type,
                    side_u,
                    lot_shares,
                    round(float(limit_price), 3),
                    round(float(trigger_price), 3),
                    reason_code,
                    reason_text[:300],
                    execution_mode,
                    init_status,
                    trade_date,
                    now_s,
                    now_s,
                ),
            )
            conn.commit()
        if execution_mode == "paper":
            return self.execute_paper_order(order_id, fill_price=limit_price, trade_date=trade_date)
        return self.get_order(order_id)  # type: ignore[return-value]

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            r = conn.execute("SELECT * FROM desk_orders WHERE order_id = ?", (order_id,)).fetchone()
            return dict(r) if r else None

    def approve_order(self, order_id: str, *, live_price: Optional[float] = None, trade_date: str = "") -> Dict[str, Any]:
        """Human 1-tap approve: either fills in paper broker OR promotes to MiniQMT live queue."""
        order = self.get_order(order_id)
        if not order:
            raise ValueError("未找到该待审批订单。")
        if order["status"] != "pending_approval":
            raise ValueError(f"该订单当前状态为 {order['status']}，不可重复审批。")
        cfg = self.get_settings()
        if cfg["kill_switch"] and order["side"] == "BUY":
            raise ValueError("全局风控急停总闸已开启，禁止执行新买入指令（请先关闭急停或仅执行卖出）。")
        td = trade_date or order["trade_date"] or datetime.now(CN_TZ).strftime("%Y%m%d")
        if cfg["execution_mode"] == "miniqmt":
            now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            with self._lock, closing(self._connect()) as conn:
                conn.execute(
                    "UPDATE desk_orders SET status='queued_live', execution_mode='miniqmt', updated_at=? WHERE order_id=?",
                    (now_s, order_id),
                )
                conn.commit()
            return self.get_order(order_id)  # type: ignore[return-value]
        px = live_price if (live_price and live_price > 0) else float(order["limit_price"])
        return self.execute_paper_order(order_id, fill_price=px, trade_date=td)

    def reject_order(self, order_id: str, note: str = "人工忽略该触发信号") -> Dict[str, Any]:
        now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE desk_orders SET status='rejected', broker_note=?, updated_at=? WHERE order_id=? AND status IN ('pending_approval', 'queued_live')",
                (note[:200], now_s, order_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise ValueError("该订单不存在或已处理完成。")
        return self.get_order(order_id)  # type: ignore[return-value]

    def execute_paper_order(
        self,
        order_id: str,
        *,
        fill_price: float,
        trade_date: str,
        apply_slippage: bool = True,
        broker_order_id: str = "",
        broker_note: str = "",
    ) -> Dict[str, Any]:
        """Atomically fill an order with realistic A-share fees, T+1 locking & journal logging."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM desk_orders WHERE order_id = ?", (order_id,)).fetchone()
            if not row:
                raise ValueError("订单不存在。")
            if row["status"] == "filled":
                return dict(row)

            code = str(row["ts_code"])
            name = str(row["name"])
            asset_type = str(row["asset_type"])
            side = str(row["side"]).upper()
            shares = int(row["shares"])
            is_etf = asset_type == "etf" or is_etf_code(code)
            t0 = is_t0_asset(code)
            now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            self.unlock_t1_positions(trade_date)

            costs = calculate_ashare_trade_costs(
                asset_type="etf" if is_etf else "stock",
                side=side,
                price=fill_price,
                shares=shares,
                apply_slippage=apply_slippage,
            )
            exec_px = costs["exec_price"]
            notional = costs["notional"]
            comm = costs["commission"]
            transfer_fee = costs["transfer_fee"]
            stamp = costs["stamp_duty"]

            cfg_row = conn.execute("SELECT cash FROM desk_settings WHERE id = 1").fetchone()
            cash = float(cfg_row["cash"])
            pos_row = conn.execute("SELECT * FROM desk_positions WHERE ts_code = ?", (code,)).fetchone()
            pb_row = conn.execute("SELECT thesis FROM desk_playbooks WHERE ts_code = ?", (code,)).fetchone()
            thesis_txt = str(pb_row["thesis"]) if pb_row else ""

            realized_pnl = 0.0
            realized_pnl_pct = 0.0

            if side == "BUY":
                total_cost = notional + comm + transfer_fee
                if total_cost > cash + 1e-6:
                    conn.execute(
                        "UPDATE desk_orders SET status='failed', broker_note=?, updated_at=? WHERE order_id=?",
                        (f"可用资金不足（需 ¥{total_cost:,.2f}，可用 ¥{cash:,.2f}）", now_s, order_id),
                    )
                    conn.commit()
                    raise ValueError(f"可用资金不足：需要 ¥{total_cost:,.2f}，当前仅剩 ¥{cash:,.2f}。")
                new_cash = round(cash - total_cost, 2)
                conn.execute("UPDATE desk_settings SET cash=?, updated_at=? WHERE id=1", (new_cash, now_s))

                if pos_row and int(pos_row["shares"]) > 0:
                    old_sh = int(pos_row["shares"])
                    old_avail = int(pos_row["available_shares"])
                    old_cost = float(pos_row["avg_cost"])
                    new_sh = old_sh + shares
                    new_cost = ((old_sh * old_cost) + total_cost) / new_sh
                    new_avail = (old_avail + shares) if t0 else old_avail
                    new_peak = max(float(pos_row["peak_price"]), exec_px)
                    conn.execute(
                        """
                        UPDATE desk_positions
                        SET shares=?, available_shares=?, locked_date=?, avg_cost=?, peak_price=?
                        WHERE ts_code=?
                        """,
                        (new_sh, new_avail, "" if t0 else trade_date, round(new_cost, 4), new_peak, code),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO desk_positions (
                            ts_code, name, asset_type, shares, available_shares, locked_date,
                            avg_cost, peak_price, opened_at, thesis_snapshot
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(ts_code) DO UPDATE SET
                            name=excluded.name, shares=excluded.shares, available_shares=excluded.available_shares,
                            locked_date=excluded.locked_date, avg_cost=excluded.avg_cost,
                            peak_price=excluded.peak_price, opened_at=excluded.opened_at,
                            thesis_snapshot=excluded.thesis_snapshot
                        """,
                        (
                            code,
                            name,
                            asset_type,
                            shares,
                            shares if t0 else 0,
                            "" if t0 else trade_date,
                            round(total_cost / shares, 4),
                            exec_px,
                            now_s,
                            thesis_txt,
                        ),
                    )
                # Advance playbook tranche counter
                if row["reason_code"] == "ENTRY_TRANCHE":
                    conn.execute(
                        """
                        UPDATE desk_playbooks
                        SET tranches_filled = MIN(tranches, tranches_filled + 1),
                            peak_price_since_entry = MAX(peak_price_since_entry, ?),
                            last_trigger_date = ?, updated_at = ?
                        WHERE ts_code = ?
                        """,
                        (exec_px, trade_date, now_s, code),
                    )
            else:
                # SELL with strict T+1 check
                if not pos_row or int(pos_row["shares"]) <= 0:
                    raise ValueError(f"当前未持有 {code}，无法卖出。")
                avail = int(pos_row["available_shares"])
                if shares > avail:
                    raise ValueError(f"触发 A 股 T+1 限制：{code} 当前可卖 {avail} 股（其余为今日新买冻结），无法卖出 {shares} 股。")
                old_sh = int(pos_row["shares"])
                avg_cost = float(pos_row["avg_cost"])
                peak_p = max(float(pos_row["peak_price"]), exec_px)
                proceeds = notional - comm - transfer_fee - stamp
                realized_pnl = round(proceeds - (avg_cost * shares), 2)
                realized_pnl_pct = round((realized_pnl / (avg_cost * shares)) * 100.0, 2) if avg_cost > 0 else 0.0
                mfe_pct = round(((peak_p / avg_cost) - 1.0) * 100.0, 2) if avg_cost > 0 else 0.0

                new_cash = round(cash + proceeds, 2)
                conn.execute("UPDATE desk_settings SET cash=?, updated_at=? WHERE id=1", (new_cash, now_s))

                rem_sh = old_sh - shares
                rem_avail = max(0, avail - shares)
                if rem_sh <= 0:
                    conn.execute("DELETE FROM desk_positions WHERE ts_code=?", (code,))
                    conn.execute(
                        "UPDATE desk_playbooks SET tranches_filled=0, tp1_hit=0, peak_price_since_entry=0.0, last_trigger_date=?, updated_at=? WHERE ts_code=?",
                        (trade_date, now_s, code),
                    )
                else:
                    conn.execute(
                        "UPDATE desk_positions SET shares=?, available_shares=? WHERE ts_code=?",
                        (rem_sh, rem_avail, code),
                    )
                    if row["reason_code"] == "TAKE_PROFIT_1":
                        conn.execute(
                            "UPDATE desk_playbooks SET tp1_hit=1, last_trigger_date=?, updated_at=? WHERE ts_code=?",
                            (trade_date, now_s, code),
                        )

                # Write automatic swing review journal entry!
                conn.execute(
                    """
                    INSERT INTO desk_journal (
                        order_id, ts_code, name, entry_price, exit_price, shares,
                        realized_pnl, realized_pnl_pct, peak_price, mfe_pct,
                        reason_code, thesis, review_note, closed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
                    """,
                    (
                        order_id,
                        code,
                        name,
                        round(avg_cost, 3),
                        exec_px,
                        shares,
                        realized_pnl,
                        realized_pnl_pct,
                        round(peak_p, 3),
                        mfe_pct,
                        str(row["reason_code"]),
                        str(pos_row["thesis_snapshot"] or thesis_txt),
                        now_s,
                    ),
                )

            conn.execute(
                """
                UPDATE desk_orders
                SET status='filled', filled_price=?, commission=?, transfer_fee=?, stamp_duty=?,
                    realized_pnl=?, realized_pnl_pct=?, broker_order_id=?, broker_note=?, updated_at=?
                WHERE order_id=?
                """,
                (
                    exec_px,
                    comm,
                    transfer_fee,
                    stamp,
                    realized_pnl,
                    realized_pnl_pct,
                    broker_order_id or f"PAPER-{order_id[-8:]}",
                    broker_note or "模拟撮合已成交",
                    now_s,
                    order_id,
                ),
            )
            conn.commit()
        return self.get_order(order_id)  # type: ignore[return-value]

    def ack_live_executor_order(
        self,
        *,
        order_id: str,
        status: str,
        filled_price: float = 0.0,
        broker_order_id: str = "",
        broker_note: str = "",
        trade_date: str = "",
    ) -> Dict[str, Any]:
        """MiniQMT Windows executor callback: reconcile real broker fill or failure."""
        st = (status or "").strip().lower()
        if st == "filled":
            if filled_price <= 0:
                o = self.get_order(order_id)
                filled_price = float(o["limit_price"]) if o else 0.0
            td = trade_date or datetime.now(CN_TZ).strftime("%Y%m%d")
            return self.execute_paper_order(
                order_id,
                fill_price=filled_price,
                trade_date=td,
                apply_slippage=False,
                broker_order_id=broker_order_id,
                broker_note=broker_note or "MiniQMT 实盘已成交回报",
            )
        if st in ("failed", "cancelled"):
            now_s = datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")
            with self._lock, closing(self._connect()) as conn:
                conn.execute(
                    "UPDATE desk_orders SET status=?, broker_order_id=?, broker_note=?, updated_at=? WHERE order_id=?",
                    (st, broker_order_id, broker_note[:240], now_s, order_id),
                )
                conn.commit()
            o = self.get_order(order_id)
            if not o:
                raise ValueError("订单不存在。")
            return o
        raise ValueError("回执状态仅支持 filled / failed / cancelled。")

    # ---------- Journal & Equity Curve ----------
    def list_journal(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM desk_journal ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def update_journal_note(self, journal_id: int, note: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("UPDATE desk_journal SET review_note=? WHERE id=?", (note.strip()[:500], journal_id))
            conn.commit()
            return cur.rowcount > 0

    def record_equity_snapshot(self, trade_date: str, total_equity: float, cash: float, market_value: float) -> float:
        """Record daily equity snapshot & return current drawdown % from peak."""
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute("SELECT peak_equity FROM desk_settings WHERE id = 1").fetchone()
            peak = max(float(row["peak_equity"]), float(total_equity))
            dd_pct = round(((peak - total_equity) / peak) * 100.0, 2) if peak > 0 else 0.0
            if peak > float(row["peak_equity"]):
                conn.execute("UPDATE desk_settings SET peak_equity=? WHERE id=1", (round(peak, 2),))
            conn.execute(
                """
                INSERT INTO desk_equity_curve (trade_date, total_equity, cash, market_value, drawdown_pct)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(trade_date) DO UPDATE SET
                    total_equity=excluded.total_equity, cash=excluded.cash,
                    market_value=excluded.market_value, drawdown_pct=excluded.drawdown_pct
                """,
                (trade_date, round(total_equity, 2), round(cash, 2), round(market_value, 2), dd_pct),
            )
            conn.commit()
            return dd_pct

    def get_equity_curve(self, limit: int = 120) -> List[Dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM desk_equity_curve ORDER BY trade_date ASC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_position_peaks(self, price_map: Dict[str, float]) -> None:
        if not price_map:
            return
        with self._lock, closing(self._connect()) as conn:
            for code, px in price_map.items():
                if px > 0:
                    conn.execute(
                        "UPDATE desk_positions SET peak_price = MAX(peak_price, ?) WHERE ts_code = ?",
                        (px, code),
                    )
                    conn.execute(
                        "UPDATE desk_playbooks SET peak_price_since_entry = MAX(peak_price_since_entry, ?) WHERE ts_code = ?",
                        (px, code),
                    )
            conn.commit()


def check_pre_trade_risk_gate(
    store: SwingDeskStore,
    *,
    ts_code: str,
    name: str,
    asset_type: str,
    side: str,
    shares: int,
    limit_price: float,
    ref_price: Optional[float],
    trade_date: str,
    total_equity: float,
    current_pos_mv: float = 0.0,
    is_st: bool = False,
    is_suspended: bool = False,
    pct_chg: Optional[float] = None,
    daily_amount_wan: Optional[float] = None,
) -> Optional[str]:
    """Layer-4 Independent Pre-Trade Risk Gate (decoupled from all strategies & manual inputs).

    Returns `None` if order passes every hard risk rule, or a clear Chinese rejection reason string.
    """
    cfg = store.get_settings()
    side_u = side.upper()
    if cfg["kill_switch"] and side_u == "BUY":
        return "硬风控拦截：全局急停总闸（Kill Switch）已开启，禁止新建买单。"
    if limit_price <= 0 or shares <= 0:
        return "硬风控拦截：委托价格与股数必须大于 0。"
    if side_u == "BUY" and shares % 100 != 0:
        return "硬风控拦截：A 股买入股数必须为 100 股整数倍。"

    # 1. Fat-finger price deviation guard (±2% around live reference price)
    if ref_price is not None and ref_price > 0:
        dev_pct = abs(limit_price / ref_price - 1.0) * 100.0
        if dev_pct > 2.05:
            return f"硬风控拦截（防乌龙指）：限价 {limit_price} 偏离现价 {ref_price} 达 {dev_pct:.1f}%（上限 ±2%）。"

    # 2. Daily order count & daily cumulative BUY cap (prevents runaway loop bugs!)
    day_cnt, day_buy_rmb = store.get_daily_order_stats(trade_date)
    if day_cnt >= cfg["max_daily_orders"]:
        return f"硬风控拦截：今日委托笔数已达上限（{day_cnt}/{cfg['max_daily_orders']} 笔），防止异常循环刷单。"

    if side_u == "BUY":
        if is_st or "ST" in (name or "").upper():
            return f"硬风控拦截：严禁买入 ST / 退市警示标的（{name}）。"
        if is_suspended:
            return f"硬风控拦截：标的 {name} 当前停牌，禁止报单。"
        if pct_chg is not None and pct_chg >= 8.0 and asset_type != "etf":
            return f"硬风控拦截：当日涨幅已达 +{pct_chg:.1f}%（≥ +8% 接近涨停），禁止追高报单。"
        if asset_type != "etf" and daily_amount_wan is not None and daily_amount_wan < 3000.0:
            return f"硬风控拦截：日成交额仅 {daily_amount_wan:.0f} 万元（< 3,000 万流动性红线），禁止买入。"

        order_notional = shares * limit_price
        if total_equity > 0:
            single_after_pct = ((current_pos_mv + order_notional) / total_equity) * 100.0
            if single_after_pct > cfg["max_single_pct"] + 0.5:
                return f"硬风控拦截：买入后单标仓位将达 {single_after_pct:.1f}%，超过上限 {cfg['max_single_pct']:.0f}%。"
            day_buy_after_pct = ((day_buy_rmb + order_notional) / total_equity) * 100.0
            if day_buy_after_pct > cfg["max_daily_buy_pct"] + 0.5:
                return f"硬风控拦截：单日累计买入将占总资金 {day_buy_after_pct:.1f}%，超过单日上限 {cfg['max_daily_buy_pct']:.0f}%。"

    return None


def evaluate_swing_playbooks(
    store: SwingDeskStore,
    price_map: Dict[str, float],
    *,
    now_cn: datetime,
    trade_date: str,
    quote_meta: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate all active swing playbooks against current prices and emit triggered orders.

    Strictly enforces:
    - Global Kill Switch & Monthly drawdown circuit breaker
    - Layer-4 Pre-Trade Risk Gate (ST/near-limit-up/liquidity/fat-finger/daily-buy-cap/daily-order-count)
    - Ex-dividend / split stop-loss protection (avoids false stops on dividend ex-dates!)
    - A-share T+1 available_shares lock & 100-share board lots
    - Optional 14:50 close-confirmation stop-loss to avoid intraday washouts
    """
    cfg = store.get_settings()
    if cfg["kill_switch"]:
        return []

    store.unlock_t1_positions(trade_date)
    store.update_position_peaks(price_map)

    positions = {p["ts_code"]: p for p in store.list_positions(trade_date)}
    mv_total = sum(p["shares"] * price_map.get(code, p["avg_cost"]) for code, p in positions.items())
    equity = cfg["cash"] + mv_total
    dd_pct = store.record_equity_snapshot(trade_date, equity, cfg["cash"], mv_total)
    dd_halted_buys = dd_pct >= cfg["monthly_dd_limit_pct"]
    pos_ratio_pct = (mv_total / equity * 100.0) if equity > 0 else 0.0

    dt = now_cn.astimezone(CN_TZ)
    hm = (dt.hour, dt.minute)
    emitted: List[Dict[str, Any]] = []
    meta_map = quote_meta or {}

    for pb in store.list_playbooks():
        if not pb["active"]:
            continue
        code = pb["ts_code"]
        px = safe_float(price_map.get(code))
        if px is None or px <= 0:
            continue
        qmeta = meta_map.get(code) or {}
        pos = positions.get(code)
        mode = cfg["execution_mode"]

        # ---------- 1. Protective EXIT checks first (always allowed even if drawdown halted buys) ----------
        if pos and pos["available_shares"] > 0:
            avail = int(pos["available_shares"])
            avg_cost = float(pos["avg_cost"])
            peak_p = max(float(pos["peak_price"]), float(pb["peak_price_since_entry"]), px)

            # 1a. Hard Stop-Loss (with 14:50 close-confirmation + EX-DIVIDEND/SPLIT FALSE-STOP GUARD!)
            sl = float(pb["stop_loss"])
            if sl > 0 and px <= sl:
                # Ex-dividend/split guard: if exchange pre_close dropped sharply below raw stop (ex-rights gap)
                # while actual adjusted daily pct_chg is calm (> -3%), do NOT falsely liquidate on ex-dividend day!
                ex_div_ratio = float(qmeta.get("ex_div_ratio") or 1.0)
                day_pct = safe_float(qmeta.get("pct_chg"))
                is_false_exdiv_stop = (ex_div_ratio > 1.015) and (day_pct is not None and day_pct > -3.0)
                stop_time_ok = (not pb["confirm_close_stop"]) or (hm >= (14, 50))
                if (not is_false_exdiv_stop) and stop_time_ok and not store.has_open_order(code, "SELL", "STOP_LOSS"):
                    lim_px = round(px * 0.995, 3 if pb["asset_type"] == "etf" else 2)
                    gate_err = check_pre_trade_risk_gate(
                        store,
                        ts_code=code,
                        name=pb["name"],
                        asset_type=pb["asset_type"],
                        side="SELL",
                        shares=avail,
                        limit_price=lim_px,
                        ref_price=px,
                        trade_date=trade_date,
                        total_equity=equity,
                    )
                    if gate_err is None:
                        o = store.create_order(
                            ts_code=code,
                            name=pb["name"],
                            asset_type=pb["asset_type"],
                            side="SELL",
                            shares=avail,
                            limit_price=lim_px,
                            trigger_price=px,
                            reason_code="STOP_LOSS",
                            reason_text=f"现价 {px} 跌破硬止损位 {sl}" + ("（尾盘14:50确认有效）" if pb["confirm_close_stop"] else ""),
                            execution_mode=mode,
                            trade_date=trade_date,
                        )
                        emitted.append(o)
                    continue

            # 1b. Trailing Stop (移动止盈：盈利达标后从高点回撤锁定波段利润)
            act_pct = float(pb["trailing_activate_pct"])
            pb_pct = float(pb["trailing_pullback_pct"])
            if act_pct > 0 and pb_pct > 0 and avg_cost > 0:
                peak_gain_pct = ((peak_p / avg_cost) - 1.0) * 100.0
                trail_line = peak_p * (1.0 - pb_pct / 100.0)
                if peak_gain_pct >= act_pct and px <= trail_line and not store.has_open_order(code, "SELL", "TRAILING_STOP"):
                    o = store.create_order(
                        ts_code=code,
                        name=pb["name"],
                        asset_type=pb["asset_type"],
                        side="SELL",
                        shares=avail,
                        limit_price=round(px * 0.997, 3 if pb["asset_type"] == "etf" else 2),
                        trigger_price=px,
                        reason_code="TRAILING_STOP",
                        reason_text=f"波段最高浮盈 +{peak_gain_pct:.1f}%，现价 {px} 自高点 {peak_p:.3g} 回撤超 {pb_pct:.1f}%，触发移动止盈",
                        execution_mode=mode,
                        trade_date=trade_date,
                    )
                    emitted.append(o)
                    continue

            # 1c. Take-Profit 2 (Full exit at upper wave target)
            tp2 = float(pb["tp2_price"])
            if tp2 > 0 and px >= tp2 and not store.has_open_order(code, "SELL", "TAKE_PROFIT_2"):
                o = store.create_order(
                    ts_code=code,
                    name=pb["name"],
                    asset_type=pb["asset_type"],
                    side="SELL",
                    shares=avail,
                    limit_price=round(px * 0.998, 3 if pb["asset_type"] == "etf" else 2),
                    trigger_price=px,
                    reason_code="TAKE_PROFIT_2",
                    reason_text=f"现价 {px} 抵达波段第二目标位 {tp2}，触发止盈离场",
                    execution_mode=mode,
                    trade_date=trade_date,
                )
                emitted.append(o)
                continue

            # 1d. Take-Profit 1 (Partial scale-out)
            tp1 = float(pb["tp1_price"])
            if tp1 > 0 and (not pb["tp1_hit"]) and px >= tp1 and not store.has_open_order(code, "SELL", "TAKE_PROFIT_1"):
                sell_sh = round_lot_shares(avail * (float(pb["tp1_sell_pct"]) / 100.0))
                if sell_sh <= 0:
                    sell_sh = avail
                o = store.create_order(
                    ts_code=code,
                    name=pb["name"],
                    asset_type=pb["asset_type"],
                    side="SELL",
                    shares=min(avail, sell_sh),
                    limit_price=round(px * 0.998, 3 if pb["asset_type"] == "etf" else 2),
                    trigger_price=px,
                    reason_code="TAKE_PROFIT_1",
                    reason_text=f"现价 {px} 抵达第一止盈目标 {tp1}，分批落袋 {pb['tp1_sell_pct']:.0f}%",
                    execution_mode=mode,
                    trade_date=trade_date,
                )
                emitted.append(o)
                continue

        # ---------- 2. Staged ENTRY checks (blocked if drawdown circuit breaker or total cap hit) ----------
        if dd_halted_buys or pos_ratio_pct >= cfg["max_total_pct"]:
            continue
        if pb["tranches_filled"] >= pb["tranches"]:
            continue
        if pb["last_trigger_date"] == trade_date:
            continue
        if store.has_open_order(code, "BUY", "ENTRY_TRANCHE"):
            continue

        e_lo, e_hi = float(pb["entry_low"]), float(pb["entry_high"])
        entry_hit = False
        reason_desc = ""
        if pb["entry_mode"] == "breakout":
            trig = e_hi if e_hi > 0 else e_lo
            if trig > 0 and px >= trig and px <= trig * 1.04:
                entry_hit = True
                reason_desc = f"现价 {px} 放量突破设定右侧买点 {trig}（第 {pb['tranches_filled'] + 1}/{pb['tranches']} 批）"
        else:
            if e_lo > 0 and e_hi > 0 and e_lo <= px <= e_hi:
                entry_hit = True
                reason_desc = f"现价 {px} 回踩进入低吸区间 [{e_lo}, {e_hi}]（第 {pb['tranches_filled'] + 1}/{pb['tranches']} 批）"
            elif e_hi > 0 and e_lo <= 0 and px <= e_hi:
                entry_hit = True
                reason_desc = f"现价 {px} 触及目标买点 ≤ {e_hi}（第 {pb['tranches_filled'] + 1}/{pb['tranches']} 批）"

        if not entry_hit:
            continue

        # Compute tranche share size respecting single-stock cap & cash
        planned_total = int(pb["planned_shares"])
        if planned_total <= 0 and pb["stop_loss"] > 0 and pb["stop_loss"] < px:
            sized = compute_risk_position_size(
                equity=equity,
                risk_pct=cfg["risk_per_trade_pct"],
                entry_price=px,
                stop_loss=pb["stop_loss"],
                max_single_pct=cfg["max_single_pct"],
                available_cash=cfg["cash"],
            )
            planned_total = int(sized["recommended_shares"])
        per_tranche = round_lot_shares(planned_total / max(1, int(pb["tranches"])))
        if per_tranche <= 0 and planned_total >= 100:
            per_tranche = 100
        # Enforce single-stock exposure cap
        cur_mv = (pos["shares"] * px) if pos else 0.0
        rem_single_budget = max(0.0, equity * (cfg["max_single_pct"] / 100.0) - cur_mv)
        max_by_single = round_lot_shares(rem_single_budget / px)
        max_by_cash = round_lot_shares((cfg["cash"] * 0.995) / px)
        buy_shares = min(per_tranche, max_by_single, max_by_cash)
        if buy_shares < 100:
            continue

        lim_px = round(px * 1.003, 3 if pb["asset_type"] == "etf" else 2)
        gate_err = check_pre_trade_risk_gate(
            store,
            ts_code=code,
            name=pb["name"],
            asset_type=pb["asset_type"],
            side="BUY",
            shares=buy_shares,
            limit_price=lim_px,
            ref_price=px,
            trade_date=trade_date,
            total_equity=equity,
            current_pos_mv=cur_mv,
            is_st=bool(qmeta.get("is_st", False)),
            is_suspended=bool(qmeta.get("is_suspended", False)),
            pct_chg=safe_float(qmeta.get("pct_chg")),
            daily_amount_wan=safe_float(qmeta.get("daily_amount_wan")),
        )
        if gate_err is not None:
            continue

        o = store.create_order(
            ts_code=code,
            name=pb["name"],
            asset_type=pb["asset_type"],
            side="BUY",
            shares=buy_shares,
            limit_price=lim_px,
            trigger_price=px,
            reason_code="ENTRY_TRANCHE",
            reason_text=reason_desc,
            execution_mode=mode,
            trade_date=trade_date,
        )
        emitted.append(o)

    return emitted


def build_desk_rebalance_diff(
    store: SwingDeskStore,
    panel: MarketPanel,
    price_map: Dict[str, float],
    *,
    as_of_date: str,
) -> Dict[str, Any]:
    """Layer-3 Portfolio Buffer-Zone & Sector Concentration Rebalance Diff (100-share lots)."""
    from alphaforge.web.analytics import build_family_stock_check

    summary = build_desk_portfolio_summary(store, price_map, trade_date=as_of_date)
    cfg = summary["settings"]
    equity = float(summary["kpis"]["total_equity"])
    positions = summary["positions"]
    sym_set = {str(s) for s in panel.symbols}

    sector_weights: Dict[str, float] = {}
    actions: List[Dict[str, Any]] = []
    warnings_list: List[str] = []

    for p in positions:
        code = p["ts_code"]
        is_etf = p["asset_type"] == "etf" or is_etf_code(code)
        sector = ETF_BY_CODE[code]["category"] if code in ETF_BY_CODE else (
            str(panel.industries[panel.symbol_index(code)]) if code in sym_set else "其他"
        )
        w = float(p["weight_pct"])
        sector_weights[sector] = round(sector_weights.get(sector, 0.0) + w, 1)

        # 1. Single-stock overweight trim diff
        if w > cfg["max_single_pct"] + 1.0 and p["current_price"] > 0:
            excess_val = (w - cfg["max_single_pct"]) / 100.0 * equity
            trim_sh = round_lot_shares(excess_val / p["current_price"])
            if trim_sh >= 100:
                actions.append(
                    {
                        "ts_code": code,
                        "name": p["name"],
                        "action": "TRIM",
                        "shares": min(trim_sh, int(p["available_shares"]) or trim_sh),
                        "reason": f"单票占比 {w:.1f}% 超过上限 {cfg['max_single_pct']:.0f}%，建议逢高减仓回归纪律。",
                    }
                )

        # 2. Buffer-Zone conservative quality check (hold if >= 60, review/exit if < 60 or redline!)
        if (not is_etf) and code in sym_set:
            try:
                chk = build_family_stock_check(panel, code, as_of_date=as_of_date, lookback=30)
                sc = float(chk["health"]["score"])
                if sc < 60.0:
                    actions.append(
                        {
                            "ts_code": code,
                            "name": p["name"],
                            "action": "REVIEW_EXIT",
                            "shares": int(p["available_shares"] or p["shares"]),
                            "reason": f"保守体检分已跌破 60 分缓冲区（现 {sc:.1f} 分 · {chk['health']['grade_label']}），建议核查逻辑或逢反弹减仓。",
                        }
                    )
            except Exception:
                pass

    # 3. Industry concentration check (<= 25% redline)
    for sec, sw in sorted(sector_weights.items(), key=lambda x: x[1], reverse=True):
        if sw > 25.0:
            warnings_list.append(f"行业/类别「{sec}」合计占比 {sw:.1f}%，超过 25% 分散红线，建议勿再同方向加仓。")
    if summary["kpis"]["position_ratio_pct"] > cfg["max_total_pct"]:
        warnings_list.append(
            f"当前总仓位 {summary['kpis']['position_ratio_pct']:.1f}% 高于设定上限 {cfg['max_total_pct']:.0f}%，暂停新增开仓。"
        )
    if summary["kpis"]["dd_halted_buys"]:
        warnings_list.append(
            f"当前回撤 -{summary['kpis']['drawdown_pct']:.2f}% 已触及月度熔断线 -{cfg['monthly_dd_limit_pct']:.1f}%，自动冻结开新仓。"
        )

    return sanitize_json(
        {
            "as_of_date": fmt_date(as_of_date),
            "total_equity": equity,
            "position_ratio_pct": summary["kpis"]["position_ratio_pct"],
            "sector_weights": [{"sector": k, "weight_pct": v} for k, v in sorted(sector_weights.items(), key=lambda x: x[1], reverse=True)],
            "warnings": warnings_list,
            "actions": actions,
            "is_healthy": (not warnings_list) and (not actions),
        }
    )


def build_desk_portfolio_summary(
    store: SwingDeskStore,
    price_map: Dict[str, float],
    *,
    trade_date: str,
) -> Dict[str, Any]:
    """Assemble live portfolio KPIs, positions, drawdown circuit breaker status, journal stats & curve."""
    cfg = store.get_settings()
    positions = store.list_positions(trade_date)
    enriched_pos: List[Dict[str, Any]] = []
    mv_total = 0.0
    unrealized_total = 0.0

    for p in positions:
        code = p["ts_code"]
        px = safe_float(price_map.get(code)) or float(p["avg_cost"])
        mv = px * p["shares"]
        cost_val = float(p["avg_cost"]) * p["shares"]
        pnl = mv - cost_val
        pnl_pct = (pnl / cost_val * 100.0) if cost_val > 0 else 0.0
        mv_total += mv
        unrealized_total += pnl
        enriched_pos.append(
            {
                **p,
                "current_price": round(px, 3 if p["asset_type"] == "etf" else 2),
                "market_value": round(mv, 2),
                "unrealized_pnl": round(pnl, 2),
                "unrealized_pnl_pct": round(pnl_pct, 2),
                "weight_pct": 0.0,  # filled below
            }
        )

    total_equity = round(cfg["cash"] + mv_total, 2)
    for ep in enriched_pos:
        ep["weight_pct"] = round((ep["market_value"] / total_equity * 100.0), 1) if total_equity > 0 else 0.0

    dd_pct = store.record_equity_snapshot(trade_date, total_equity, cfg["cash"], mv_total)
    total_ret_pct = round(((total_equity / cfg["initial_cash"]) - 1.0) * 100.0, 2) if cfg["initial_cash"] > 0 else 0.0
    pos_ratio_pct = round((mv_total / total_equity * 100.0), 1) if total_equity > 0 else 0.0

    journal = store.list_journal(limit=60)
    wins = [j for j in journal if float(j["realized_pnl"]) > 0]
    losses = [j for j in journal if float(j["realized_pnl"]) < 0]
    win_rate = round(len(wins) / len(journal) * 100.0, 1) if journal else None
    avg_win = float(np.mean([float(j["realized_pnl"]) for j in wins])) if wins else 0.0
    avg_loss = abs(float(np.mean([float(j["realized_pnl"]) for j in losses]))) if losses else 0.0
    profit_loss_ratio = round(avg_win / avg_loss, 2) if (avg_win > 0 and avg_loss > 0) else None
    realized_total = round(sum(float(j["realized_pnl"]) for j in journal), 2)

    pending_orders = store.list_orders(status="pending_approval", limit=30)
    queued_live = store.list_orders(status="queued_live", limit=30)

    return sanitize_json(
        {
            "settings": cfg,
            "kpis": {
                "total_equity": total_equity,
                "cash": cfg["cash"],
                "market_value": round(mv_total, 2),
                "position_ratio_pct": pos_ratio_pct,
                "total_return_pct": total_ret_pct,
                "unrealized_pnl": round(unrealized_total, 2),
                "realized_pnl": realized_total,
                "drawdown_pct": dd_pct,
                "dd_halted_buys": dd_pct >= cfg["monthly_dd_limit_pct"],
                "pending_approval_count": len(pending_orders),
                "queued_live_count": len(queued_live),
                "closed_trades": len(journal),
                "win_rate_pct": win_rate,
                "profit_loss_ratio": profit_loss_ratio,
            },
            "positions": enriched_pos,
            "pending_orders": pending_orders,
            "queued_live_orders": queued_live,
            "recent_orders": store.list_orders(limit=40),
            "journal": journal,
            "equity_curve": store.get_equity_curve(limit=120),
        }
    )


# ---------- 7-Year Strict A-Share Channel / Swing Historical Backtester (Single & Complementary Basket) ----------

DEFAULT_COMPLEMENTARY_BASKET: Tuple[Dict[str, Any], ...] = (
    {"ts_code": "512890.SH", "ma_window": 20, "band_mode": "pct", "lower_val": 2.5, "upper_val": 3.0, "stop_loss_pct": 8.0, "max_weight_pct": 20.0},
    {"ts_code": "518880.SH", "ma_window": 20, "band_mode": "pct", "lower_val": 3.0, "upper_val": 4.0, "stop_loss_pct": 8.0, "max_weight_pct": 18.0},
    {"ts_code": "510300.SH", "ma_window": 20, "band_mode": "pct", "lower_val": 3.5, "upper_val": 4.0, "stop_loss_pct": 9.0, "max_weight_pct": 18.0},
    {"ts_code": "159611.SZ", "ma_window": 20, "band_mode": "pct", "lower_val": 3.0, "upper_val": 3.5, "stop_loss_pct": 8.0, "max_weight_pct": 15.0},
    {"ts_code": "512800.SH", "ma_window": 20, "band_mode": "pct", "lower_val": 2.5, "upper_val": 3.5, "stop_loss_pct": 8.0, "max_weight_pct": 15.0},
    {"ts_code": "513100.SH", "ma_window": 30, "band_mode": "pct", "lower_val": 4.0, "upper_val": 5.0, "stop_loss_pct": 10.0, "max_weight_pct": 14.0},
)


def _infer_bar_limit_flags(bars: List[Dict[str, Any]], ts_code: str, asset_type: str) -> List[Dict[str, Any]]:
    """Fill `is_limit_up`, `is_limit_down`, `is_suspended` when bars come from raw/qfq K-line feeds."""
    code = ts_code.upper()
    lim = 0.198 if (code.startswith(("300", "301", "688", "689")) or asset_type == "etf" and code.startswith(("588", "159915"))) else (
        0.298 if code.endswith(".BJ") else 0.098
    )
    out: List[Dict[str, Any]] = []
    prev_c = 0.0
    for b in bars:
        nb = dict(b)
        cl = float(nb["close"])
        op = float(nb["open"])
        hi = float(nb["high"])
        lo = float(nb["low"])
        vol = float(nb.get("volume") or 0.0)
        if "is_suspended" not in nb:
            nb["is_suspended"] = (vol <= 0.0) or (cl <= 0.0)
        if "is_limit_up" not in nb:
            one_word_up = prev_c > 0 and (op / prev_c - 1.0) >= lim and abs(hi - lo) <= max(1e-6, cl * 0.002)
            nb["is_limit_up"] = bool(one_word_up)
        if "is_limit_down" not in nb:
            one_word_dn = prev_c > 0 and (op / prev_c - 1.0) <= -lim and abs(hi - lo) <= max(1e-6, cl * 0.002)
            nb["is_limit_down"] = bool(one_word_dn)
        out.append(nb)
        if cl > 0:
            prev_c = cl
    return out


def _filter_bars_by_period(bars: List[Dict[str, Any]], period: str) -> List[Dict[str, Any]]:
    p = (period or "all").strip().lower()
    if p == "1y":
        return bars[-250:]
    if p == "3y":
        return bars[-750:]
    if p == "5y":
        return bars[-1250:]
    return bars


def _compute_channel_arrays(
    closes: np.ndarray,
    *,
    ma_window: int,
    band_mode: str,
    lower_val: float,
    upper_val: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(closes)
    w = max(5, min(120, int(ma_window)))
    mid = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    upper = np.full(n, np.nan, dtype=np.float64)
    if n < w:
        return mid, lower, upper
    for i in range(w - 1, n):
        win = closes[i - w + 1 : i + 1]
        m = float(np.mean(win))
        mid[i] = m
        if band_mode == "boll":
            sd = float(np.std(win, ddof=0))
            lower[i] = m - lower_val * sd
            upper[i] = m + upper_val * sd
        else:
            lower[i] = m * (1.0 - lower_val / 100.0)
            upper[i] = m * (1.0 + upper_val / 100.0)
    return mid, lower, upper


def _compute_equity_metrics(
    initial_cash: float,
    eq_series: np.ndarray,
    trades: List[Dict[str, Any]],
    n_days: int,
) -> Dict[str, Any]:
    if eq_series.size == 0 or initial_cash <= 0:
        return {
            "final_equity": initial_cash,
            "net_return_pct": 0.0,
            "ann_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "win_rate_pct": None,
            "profit_loss_ratio": None,
            "trades_per_week": 0.0,
            "avg_hold_days": 0.0,
        }
    final_eq = float(eq_series[-1])
    net_ret = (final_eq / initial_cash - 1.0) * 100.0
    years = max(n_days / 242.0, 0.1)
    ann_ret = ((final_eq / initial_cash) ** (1.0 / years) - 1.0) * 100.0 if final_eq > 0 else -100.0
    peaks = np.maximum.accumulate(eq_series)
    dds = np.where(peaks > 0, (peaks - eq_series) / peaks * 100.0, 0.0)
    max_dd = float(np.max(dds)) if dds.size else 0.0

    daily_ret = np.diff(eq_series) / np.where(eq_series[:-1] > 0, eq_series[:-1], 1.0) if eq_series.size > 1 else np.array([])
    sd = float(np.std(daily_ret, ddof=1)) if daily_ret.size > 2 else 0.0
    sharpe = float(np.mean(daily_ret) / sd * math.sqrt(242.0)) if sd > 1e-12 else 0.0

    closed = [t for t in trades if t.get("side") == "SELL"]
    wins = [t for t in closed if float(t.get("net_pnl", 0.0)) > 0]
    losses = [t for t in closed if float(t.get("net_pnl", 0.0)) < 0]
    win_rate = round(len(wins) / len(closed) * 100.0, 1) if closed else None
    avg_w = float(np.mean([float(t["net_pnl"]) for t in wins])) if wins else 0.0
    avg_l = abs(float(np.mean([float(t["net_pnl"]) for t in losses]))) if losses else 0.0
    plr = round(avg_w / avg_l, 2) if (avg_w > 0 and avg_l > 0) else None
    weeks = max(n_days / 5.0, 1.0)
    tpw = round(len(trades) / weeks, 2)
    avg_hold = round(float(np.mean([int(t.get("hold_days", 0)) for t in closed])), 1) if closed else 0.0

    return {
        "final_equity": round(final_eq, 2),
        "net_return_pct": round(net_ret, 2),
        "ann_return_pct": round(ann_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "win_rate_pct": win_rate,
        "profit_loss_ratio": plr,
        "trades_per_week": tpw,
        "avg_hold_days": avg_hold,
    }


def run_single_swing_backtest(
    bars: List[Dict[str, Any]],
    *,
    ts_code: str,
    name: str,
    asset_type: str = "etf",
    is_t0: bool = False,
    period: str = "all",
    initial_cash: float = 200000.0,
    rule_type: str = "ma_channel",
    ma_window: int = 20,
    band_mode: str = "pct",
    lower_val: float = 3.0,
    upper_val: float = 3.5,
    tranches: int = 2,
    stop_loss_pct: float = 8.0,
    min_hold_days: int = 2,
    trend_filter_ma120: bool = False,
    commission_stock_bps: float = 1.5,
    commission_stock_min: float = 5.0,
    commission_etf_bps: float = 0.5,
    commission_etf_min: float = 0.5,
    slippage_bps: float = 8.0,
) -> Dict[str, Any]:
    """Strict real-trading A-share / ETF single-asset swing backtester (zero lookahead).

    Signal evaluated strictly at bar `t` close -> order executed at bar `t+1` open.
    Enforces T+1 lock (except T+0 Gold/QDII ETFs), 100-share board lots, limit-up/down & suspension
    blocks, and exact 2025-2026 statutory fees (commission w/ ¥5 min, transfer fee, sell stamp duty, slippage).
    """
    all_bars = _infer_bar_limit_flags(bars, ts_code, asset_type)
    if len(all_bars) < max(30, ma_window + 5):
        raise ValueError(f"历史 K 线不足（当前 {len(all_bars)} 根），无法完成回测。")

    # Keep warmup bars prior to requested period so MA20/MA120 are valid on day 0 of period!
    sub = _filter_bars_by_period(all_bars, period)
    start_time = sub[0]["time"]
    start_idx = next((i for i, b in enumerate(all_bars) if b["time"] == start_time), 0)
    dec = 3 if asset_type == "etf" else 2

    closes = np.array([float(b["close"]) for b in all_bars], dtype=np.float64)
    highs = np.array([float(b["high"]) for b in all_bars], dtype=np.float64)
    vols = np.array([float(b.get("volume") or 0.0) for b in all_bars], dtype=np.float64)
    mid_a, low_a, up_a = _compute_channel_arrays(
        closes, ma_window=ma_window, band_mode=band_mode, lower_val=lower_val, upper_val=upper_val
    )
    ma120_a = np.full(len(closes), np.nan, dtype=np.float64)
    if len(closes) >= 120:
        cs = np.cumsum(np.insert(closes, 0, 0.0))
        ma120_a[119:] = (cs[120:] - cs[:-120]) / 120.0

    # Precompute RSI-14 for rsi_oversold option
    rsi_a = np.full(len(closes), np.nan, dtype=np.float64)
    if len(closes) >= 16:
        diffs = np.diff(closes)
        for i in range(14, len(closes)):
            seg = diffs[i - 14 : i]
            ag = float(np.mean(np.where(seg > 0, seg, 0.0)))
            al = float(np.mean(np.where(seg < 0, -seg, 0.0)))
            rsi_a[i] = 100.0 if al <= 1e-12 else (100.0 - 100.0 / (1.0 + ag / al))

    def _sim(with_costs: bool) -> Dict[str, Any]:
        cash = float(initial_cash)
        shares = 0
        avg_cost = 0.0
        tranches_used = 0
        buy_bar_idx = -999
        blocked_buys = 0
        blocked_sells = 0
        tot_comm = 0.0
        tot_trans = 0.0
        tot_stamp = 0.0
        tot_slip = 0.0
        trades: List[Dict[str, Any]] = []
        eq_pts: List[Dict[str, Any]] = []

        pending_action: Optional[Tuple[str, str]] = None  # ("BUY"|"SELL", reason)
        bh_start_px = float(all_bars[start_idx]["open"]) or float(all_bars[start_idx]["close"])
        eq_arr_list: List[float] = []
        peak_eq = float(initial_cash)

        for i in range(start_idx, len(all_bars)):
            b = all_bars[i]
            dt = b["time"]
            op = float(b["open"])
            cl = float(b["close"])
            is_susp = bool(b.get("is_suspended"))
            is_lu = bool(b.get("is_limit_up"))
            is_ld = bool(b.get("is_limit_down"))

            # 1. Execute signal generated at yesterday's close strictly at TODAY's open!
            if pending_action is not None:
                act_side, act_reason = pending_action
                pending_action = None
                if act_side == "BUY":
                    if is_susp or is_lu or op <= 0:
                        blocked_buys += 1
                    else:
                        rem_tr = max(1, tranches - tranches_used)
                        alloc_cash = cash / rem_tr
                        est_sh = round_lot_shares((alloc_cash * 0.995) / op)
                        if est_sh >= 100:
                            c_info = (
                                calculate_ashare_trade_costs(
                                    asset_type=asset_type,
                                    side="BUY",
                                    price=op,
                                    shares=est_sh,
                                    apply_slippage=True,
                                    commission_stock_bps=commission_stock_bps,
                                    commission_stock_min=commission_stock_min,
                                    commission_etf_bps=commission_etf_bps,
                                    commission_etf_min=commission_etf_min,
                                    slippage_stock_bps=slippage_bps,
                                    slippage_etf_bps=min(slippage_bps, 5.0),
                                )
                                if with_costs
                                else {
                                    "exec_price": op,
                                    "notional": op * est_sh,
                                    "commission": 0.0,
                                    "transfer_fee": 0.0,
                                    "stamp_duty": 0.0,
                                    "slippage": 0.0,
                                    "total_fees": 0.0,
                                }
                            )
                            need = c_info["notional"] + c_info["total_fees"]
                            if need <= cash + 1e-6:
                                cash -= need
                                new_sh = shares + est_sh
                                avg_cost = ((shares * avg_cost) + need) / new_sh
                                shares = new_sh
                                tranches_used += 1
                                buy_bar_idx = i
                                tot_comm += c_info["commission"]
                                tot_trans += c_info["transfer_fee"]
                                tot_slip += c_info["slippage"]
                                trades.append(
                                    {
                                        "date": dt,
                                        "side": "BUY",
                                        "shares": est_sh,
                                        "price": c_info["exec_price"],
                                        "commission": c_info["commission"],
                                        "transfer_fee": c_info["transfer_fee"],
                                        "stamp_duty": 0.0,
                                        "slippage": c_info["slippage"],
                                        "net_pnl": 0.0,
                                        "net_pnl_pct": 0.0,
                                        "hold_days": 0,
                                        "reason": act_reason,
                                    }
                                )
                elif act_side == "SELL" and shares > 0:
                    can_sell_t1 = is_t0 or (i > buy_bar_idx)
                    if is_susp or is_ld or op <= 0 or not can_sell_t1:
                        blocked_sells += 1
                        pending_action = (act_side, act_reason)  # Retry next tradable bar!
                    else:
                        c_info = (
                            calculate_ashare_trade_costs(
                                asset_type=asset_type,
                                side="SELL",
                                price=op,
                                shares=shares,
                                apply_slippage=True,
                                commission_stock_bps=commission_stock_bps,
                                commission_stock_min=commission_stock_min,
                                commission_etf_bps=commission_etf_bps,
                                commission_etf_min=commission_etf_min,
                                slippage_stock_bps=slippage_bps,
                                slippage_etf_bps=min(slippage_bps, 5.0),
                            )
                            if with_costs
                            else {
                                "exec_price": op,
                                "notional": op * shares,
                                "commission": 0.0,
                                "transfer_fee": 0.0,
                                "stamp_duty": 0.0,
                                "slippage": 0.0,
                                "total_fees": 0.0,
                            }
                        )
                        proceeds = c_info["notional"] - c_info["total_fees"]
                        pnl = round(proceeds - avg_cost * shares, 2)
                        pnl_pct = round(pnl / (avg_cost * shares) * 100.0, 2) if avg_cost > 0 else 0.0
                        cash += proceeds
                        tot_comm += c_info["commission"]
                        tot_trans += c_info["transfer_fee"]
                        tot_stamp += c_info["stamp_duty"]
                        tot_slip += c_info["slippage"]
                        trades.append(
                            {
                                "date": dt,
                                "side": "SELL",
                                "shares": shares,
                                "price": c_info["exec_price"],
                                "commission": c_info["commission"],
                                "transfer_fee": c_info["transfer_fee"],
                                "stamp_duty": c_info["stamp_duty"],
                                "slippage": c_info["slippage"],
                                "net_pnl": pnl,
                                "net_pnl_pct": pnl_pct,
                                "hold_days": max(1, i - buy_bar_idx),
                                "reason": act_reason,
                            }
                        )
                        shares = 0
                        avg_cost = 0.0
                        tranches_used = 0

            # 2. Mark-to-market equity at today's close
            cur_eq = cash + shares * cl
            peak_eq = max(peak_eq, cur_eq)
            dd_now = ((peak_eq - cur_eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
            bh_eq = initial_cash * (cl / bh_start_px) if bh_start_px > 0 else initial_cash
            eq_arr_list.append(cur_eq)
            eq_pts.append(
                {
                    "time": dt,
                    "net_equity": round(cur_eq, 2),
                    "buy_hold_equity": round(bh_eq, 2),
                    "drawdown_pct": round(dd_now, 2),
                }
            )

            # 3. Evaluate rule at TODAY's close -> schedules execution for TOMORROW's open (zero lookahead!)
            if i >= len(all_bars) - 1 or pending_action is not None:
                continue
            mid_v, lo_v, up_v = mid_a[i], low_a[i], up_a[i]
            held_days = i - buy_bar_idx
            trend_ok = (not trend_filter_ma120) or (not np.isfinite(ma120_a[i])) or (cl >= ma120_a[i] * 0.98)

            # Exit signals first
            if shares > 0:
                if stop_loss_pct > 0 and avg_cost > 0 and cl <= avg_cost * (1.0 - stop_loss_pct / 100.0):
                    pending_action = ("SELL", f"收盘跌破硬止损 -{stop_loss_pct:.1f}%")
                elif held_days >= max(1, min_hold_days):
                    if rule_type == "ma_channel" and np.isfinite(up_v) and cl >= up_v:
                        pending_action = ("SELL", f"超涨突破上限线 {round(float(up_v), dec)}")
                    elif rule_type == "rsi_oversold" and np.isfinite(rsi_a[i]) and rsi_a[i] >= 68.0:
                        pending_action = ("SELL", f"RSI14={rsi_a[i]:.1f} 超买落袋")
                    elif rule_type == "box_breakout" and np.isfinite(mid_v) and cl < mid_v * 0.985:
                        pending_action = ("SELL", f"跌破 MA{ma_window} 趋势离场")

            # Entry signals (staged up to `tranches`)
            if pending_action is None and tranches_used < tranches and trend_ok and (i - buy_bar_idx) >= 2:
                if rule_type == "ma_channel" and np.isfinite(lo_v) and cl <= lo_v:
                    pending_action = ("BUY", f"超跌穿破下限线 {round(float(lo_v), dec)}（第{tranches_used + 1}/{tranches}批）")
                elif rule_type == "box_breakout" and i >= 21:
                    prev_hi20 = float(np.max(highs[i - 20 : i]))
                    avg_v5 = float(np.mean(vols[i - 5 : i])) if i >= 5 else 0.0
                    if cl > prev_hi20 and (avg_v5 <= 0 or vols[i] >= avg_v5 * 1.15):
                        pending_action = ("BUY", f"放量突破20日箱体 {round(prev_hi20, dec)}")
                elif rule_type == "rsi_oversold" and np.isfinite(rsi_a[i]) and rsi_a[i] <= 32.0:
                    pending_action = ("BUY", f"RSI14={rsi_a[i]:.1f} 超跌低吸")

        return {
            "eq_arr": np.array(eq_arr_list, dtype=np.float64),
            "eq_pts": eq_pts,
            "trades": trades,
            "blocked_buys": blocked_buys,
            "blocked_sells": blocked_sells,
            "fees": {
                "commission": round(tot_comm, 2),
                "transfer_fee": round(tot_trans, 2),
                "stamp_duty": round(tot_stamp, 2),
                "slippage": round(tot_slip, 2),
                "total_fees": round(tot_comm + tot_trans + tot_stamp + tot_slip, 2),
            },
        }

    net_res = _sim(with_costs=True)
    gross_res = _sim(with_costs=False)
    n_eval = len(net_res["eq_pts"])
    metrics = _compute_equity_metrics(initial_cash, net_res["eq_arr"], net_res["trades"], n_eval)
    gross_final = float(gross_res["eq_arr"][-1]) if gross_res["eq_arr"].size else initial_cash
    gross_ret = round((gross_final / initial_cash - 1.0) * 100.0, 2)
    bh_final = float(net_res["eq_pts"][-1]["buy_hold_equity"]) if net_res["eq_pts"] else initial_cash
    bh_ret = round((bh_final / initial_cash - 1.0) * 100.0, 2)
    fee_drag = round(gross_ret - metrics["net_return_pct"], 2)

    # Channel overlay aligned to displayed period (for plotting Red/Blue/Green envelope right on K-line!)
    channel_overlay: List[Dict[str, Any]] = []
    for i in range(start_idx, len(all_bars)):
        channel_overlay.append(
            {
                "time": all_bars[i]["time"],
                "open": all_bars[i]["open"],
                "high": all_bars[i]["high"],
                "low": all_bars[i]["low"],
                "close": all_bars[i]["close"],
                "mid": round(float(mid_a[i]), dec) if np.isfinite(mid_a[i]) else None,
                "lower": round(float(low_a[i]), dec) if np.isfinite(low_a[i]) else None,
                "upper": round(float(up_a[i]), dec) if np.isfinite(up_a[i]) else None,
            }
        )

    fee_desc = (
        f"ETF实盘标准：双边佣金万{commission_etf_bps:g}(最低¥{commission_etf_min:g}) + 免印花税 + 免过户费 + 滑点{min(slippage_bps, 5.0)/100:.2f}% + {'T+0' if is_t0 else 'T+1'} + 100股整手 + 涨跌停拦截"
        if asset_type == "etf"
        else f"A股实盘标准：双边佣金万{commission_stock_bps:g}(最低¥{commission_stock_min:g}) + 双边过户费万0.1 + 卖出印花税千0.5 + 滑点{slippage_bps/100:.2f}% + T+1 + 100股整手 + 涨跌停拦截"
    )

    return sanitize_json(
        {
            "mode": "single",
            "ts_code": ts_code,
            "name": name,
            "asset_type": asset_type,
            "is_t0": is_t0,
            "decimals": dec,
            "period_start": all_bars[start_idx]["time"],
            "period_end": all_bars[-1]["time"],
            "n_bars": n_eval,
            "rule_summary": f"{rule_type} · MA{ma_window} ({'布林±σ' if band_mode == 'boll' else '均线±%'}) 下限-{lower_val:g} / 上限+{upper_val:g} · 分{tranches}批 · 硬止损{stop_loss_pct:g}%",
            "fee_schedule_text": fee_desc,
            "summary": {
                **metrics,
                "initial_cash": round(initial_cash, 2),
                "gross_return_pct": gross_ret,
                "buy_hold_return_pct": bh_ret,
                "fee_drag_pct": fee_drag,
                "trade_count": len(net_res["trades"]),
                "blocked_buys": net_res["blocked_buys"],
                "blocked_sells": net_res["blocked_sells"],
            },
            "fee_breakdown": {**net_res["fees"], "fee_drag_pct": fee_drag},
            "equity_curve": net_res["eq_pts"],
            "channel_overlay": channel_overlay[-360:],  # Last ~1.5Y dense candles for fast mobile rendering
            "trades": net_res["trades"][-120:],
        }
    )


def run_basket_swing_backtest(
    asset_specs: List[Dict[str, Any]],
    bars_by_code: Dict[str, List[Dict[str, Any]]],
    *,
    period: str = "all",
    initial_cash: float = 200000.0,
    commission_stock_bps: float = 1.5,
    commission_stock_min: float = 5.0,
    commission_etf_bps: float = 0.5,
    commission_etf_min: float = 0.5,
    slippage_bps: float = 8.0,
) -> Dict[str, Any]:
    """Multi-asset complementary pool ('一票一策') strict A-share shared-capital 7-year backtester."""
    valid_specs = [s for s in asset_specs if len(bars_by_code.get(s["ts_code"], [])) >= 40]
    if not valid_specs:
        raise ValueError("票池中没有足够历史 K 线的标的，无法执行组合回测。")

    # Prepare per-asset date-indexed maps + precomputed channel levels
    all_dates_set = set()
    prepared: Dict[str, Dict[str, Any]] = {}
    for sp in valid_specs:
        code = sp["ts_code"]
        atype = sp.get("asset_type", "etf" if is_etf_code(code) else "stock")
        inferred = _infer_bar_limit_flags(bars_by_code[code], code, atype)
        closes = np.array([float(b["close"]) for b in inferred], dtype=np.float64)
        ma_w = int(sp.get("ma_window", 20))
        b_mode = str(sp.get("band_mode", "pct"))
        lo_v = float(sp.get("lower_val", 3.0))
        up_v = float(sp.get("upper_val", 3.5))
        mid_a, low_a, up_a = _compute_channel_arrays(closes, ma_window=ma_w, band_mode=b_mode, lower_val=lo_v, upper_val=up_v)
        by_dt: Dict[str, Dict[str, Any]] = {}
        for idx, b in enumerate(inferred):
            dt = b["time"]
            all_dates_set.add(dt)
            by_dt[dt] = {
                **b,
                "mid": float(mid_a[idx]) if np.isfinite(mid_a[idx]) else None,
                "lower": float(low_a[idx]) if np.isfinite(low_a[idx]) else None,
                "upper": float(up_a[idx]) if np.isfinite(up_a[idx]) else None,
            }
        prepared[code] = {
            **sp,
            "asset_type": atype,
            "is_t0": is_t0_asset(code),
            "by_dt": by_dt,
            "max_weight_pct": float(sp.get("max_weight_pct", min(25.0, 100.0 / max(1, len(valid_specs)) * 1.2))),
            "stop_loss_pct": float(sp.get("stop_loss_pct", 8.0)),
            "tranches": max(1, min(3, int(sp.get("tranches", 2)))),
        }

    full_dates = sorted(all_dates_set)
    period_dates = _filter_bars_by_period([{"time": d} for d in full_dates], period)
    eval_dates = [x["time"] for x in period_dates]
    if len(eval_dates) < 20:
        raise ValueError("回测有效交易日不足 20 天。")

    def _sim_basket(with_costs: bool) -> Dict[str, Any]:
        cash = float(initial_cash)
        pos: Dict[str, Dict[str, Any]] = {}
        pending: Dict[str, Tuple[str, str]] = {}
        last_px: Dict[str, float] = {}
        per_stats: Dict[str, Dict[str, Any]] = {
            c: {"trades": 0, "wins": 0, "sells": 0, "realized_pnl": 0.0, "fees": 0.0, "hold_days": []}
            for c in prepared
        }
        tot_comm = tot_trans = tot_stamp = tot_slip = 0.0
        blocked_buys = blocked_sells = 0
        trades: List[Dict[str, Any]] = []
        eq_pts: List[Dict[str, Any]] = []
        eq_vals: List[float] = []
        peak_eq = float(initial_cash)

        # Equal-weight Buy & Hold benchmark reference
        bh_base: Dict[str, float] = {}
        for c, info in prepared.items():
            for d in eval_dates:
                if d in info["by_dt"]:
                    bh_base[c] = float(info["by_dt"][d]["close"])
                    break

        for day_i, dt in enumerate(eval_dates):
            # 1. Execute queued signals strictly at today's open (sells first to free cash!)
            for side_phase in ("SELL", "BUY"):
                for code, (act_side, act_reason) in list(pending.items()):
                    if act_side != side_phase:
                        continue
                    info = prepared[code]
                    bar = info["by_dt"].get(dt)
                    if not bar:
                        continue
                    op = float(bar["open"])
                    is_susp = bool(bar.get("is_suspended"))
                    del pending[code]

                    if act_side == "SELL":
                        p_st = pos.get(code)
                        if not p_st or p_st["shares"] <= 0:
                            continue
                        can_sell = info["is_t0"] or (day_i > p_st["buy_day_i"])
                        if is_susp or bool(bar.get("is_limit_down")) or op <= 0 or not can_sell:
                            blocked_sells += 1
                            pending[code] = (act_side, act_reason)
                            continue
                        sh = p_st["shares"]
                        c_info = (
                            calculate_ashare_trade_costs(
                                asset_type=info["asset_type"],
                                side="SELL",
                                price=op,
                                shares=sh,
                                apply_slippage=True,
                                commission_stock_bps=commission_stock_bps,
                                commission_stock_min=commission_stock_min,
                                commission_etf_bps=commission_etf_bps,
                                commission_etf_min=commission_etf_min,
                                slippage_stock_bps=slippage_bps,
                                slippage_etf_bps=min(slippage_bps, 5.0),
                            )
                            if with_costs
                            else {"exec_price": op, "notional": op * sh, "commission": 0.0, "transfer_fee": 0.0, "stamp_duty": 0.0, "slippage": 0.0, "total_fees": 0.0}
                        )
                        proceeds = c_info["notional"] - c_info["total_fees"]
                        pnl = round(proceeds - p_st["avg_cost"] * sh, 2)
                        pnl_pct = round(pnl / (p_st["avg_cost"] * sh) * 100.0, 2) if p_st["avg_cost"] > 0 else 0.0
                        hd = max(1, day_i - p_st["buy_day_i"])
                        cash += proceeds
                        tot_comm += c_info["commission"]
                        tot_trans += c_info["transfer_fee"]
                        tot_stamp += c_info["stamp_duty"]
                        tot_slip += c_info["slippage"]
                        ps = per_stats[code]
                        ps["trades"] += 1
                        ps["sells"] += 1
                        if pnl > 0:
                            ps["wins"] += 1
                        ps["realized_pnl"] += pnl
                        ps["fees"] += c_info["total_fees"] + c_info["slippage"]
                        ps["hold_days"].append(hd)
                        trades.append(
                            {
                                "date": dt,
                                "ts_code": code,
                                "name": info.get("name", code),
                                "side": "SELL",
                                "shares": sh,
                                "price": c_info["exec_price"],
                                "commission": c_info["commission"],
                                "transfer_fee": c_info["transfer_fee"],
                                "stamp_duty": c_info["stamp_duty"],
                                "slippage": c_info["slippage"],
                                "net_pnl": pnl,
                                "net_pnl_pct": pnl_pct,
                                "hold_days": hd,
                                "reason": act_reason,
                            }
                        )
                        del pos[code]
                    else:
                        if is_susp or bool(bar.get("is_limit_up")) or op <= 0:
                            blocked_buys += 1
                            continue
                        cur_eq = cash + sum(v["shares"] * last_px.get(k, v["avg_cost"]) for k, v in pos.items())
                        cur_mv = (pos[code]["shares"] * op) if code in pos else 0.0
                        tr_used = pos[code]["tranches_used"] if code in pos else 0
                        rem_tr = max(1, info["tranches"] - tr_used)
                        max_budget = max(0.0, cur_eq * (info["max_weight_pct"] / 100.0) - cur_mv)
                        tranche_cash = min(cash * 0.995, max_budget / rem_tr)
                        buy_sh = round_lot_shares(tranche_cash / op)
                        if buy_sh < 100:
                            continue
                        c_info = (
                            calculate_ashare_trade_costs(
                                asset_type=info["asset_type"],
                                side="BUY",
                                price=op,
                                shares=buy_sh,
                                apply_slippage=True,
                                commission_stock_bps=commission_stock_bps,
                                commission_stock_min=commission_stock_min,
                                commission_etf_bps=commission_etf_bps,
                                commission_etf_min=commission_etf_min,
                                slippage_stock_bps=slippage_bps,
                                slippage_etf_bps=min(slippage_bps, 5.0),
                            )
                            if with_costs
                            else {"exec_price": op, "notional": op * buy_sh, "commission": 0.0, "transfer_fee": 0.0, "stamp_duty": 0.0, "slippage": 0.0, "total_fees": 0.0}
                        )
                        need = c_info["notional"] + c_info["total_fees"]
                        if need > cash + 1e-6:
                            continue
                        cash -= need
                        if code in pos:
                            old_sh = pos[code]["shares"]
                            new_sh = old_sh + buy_sh
                            pos[code]["avg_cost"] = ((old_sh * pos[code]["avg_cost"]) + need) / new_sh
                            pos[code]["shares"] = new_sh
                            pos[code]["tranches_used"] += 1
                            pos[code]["buy_day_i"] = day_i
                        else:
                            pos[code] = {"shares": buy_sh, "avg_cost": need / buy_sh, "tranches_used": 1, "buy_day_i": day_i}
                        tot_comm += c_info["commission"]
                        tot_trans += c_info["transfer_fee"]
                        tot_slip += c_info["slippage"]
                        per_stats[code]["trades"] += 1
                        per_stats[code]["fees"] += c_info["total_fees"] + c_info["slippage"]
                        trades.append(
                            {
                                "date": dt,
                                "ts_code": code,
                                "name": info.get("name", code),
                                "side": "BUY",
                                "shares": buy_sh,
                                "price": c_info["exec_price"],
                                "commission": c_info["commission"],
                                "transfer_fee": c_info["transfer_fee"],
                                "stamp_duty": 0.0,
                                "slippage": c_info["slippage"],
                                "net_pnl": 0.0,
                                "net_pnl_pct": 0.0,
                                "hold_days": 0,
                                "reason": act_reason,
                            }
                        )

            # 2. Mark-to-market & evaluate close signals for tomorrow
            for code, info in prepared.items():
                bar = info["by_dt"].get(dt)
                if bar:
                    last_px[code] = float(bar["close"])
            mv = sum(v["shares"] * last_px.get(k, v["avg_cost"]) for k, v in pos.items())
            eq = cash + mv
            peak_eq = max(peak_eq, eq)
            dd = ((peak_eq - eq) / peak_eq * 100.0) if peak_eq > 0 else 0.0
            bh_ratios = [last_px[c] / bh_base[c] for c in bh_base if c in last_px and bh_base[c] > 0]
            bh_eq = initial_cash * (float(np.mean(bh_ratios)) if bh_ratios else 1.0)
            eq_vals.append(eq)
            eq_pts.append({"time": dt, "net_equity": round(eq, 2), "buy_hold_equity": round(bh_eq, 2), "drawdown_pct": round(dd, 2)})

            if day_i >= len(eval_dates) - 1:
                continue
            for code, info in prepared.items():
                if code in pending:
                    continue
                bar = info["by_dt"].get(dt)
                if not bar:
                    continue
                cl = float(bar["close"])
                lo_v = bar.get("lower")
                up_v = bar.get("upper")
                p_st = pos.get(code)
                if p_st and p_st["shares"] > 0:
                    sl_p = info["stop_loss_pct"]
                    if sl_p > 0 and cl <= p_st["avg_cost"] * (1.0 - sl_p / 100.0):
                        pending[code] = ("SELL", f"收盘跌破止损 -{sl_p:.1f}%")
                    elif up_v is not None and (day_i - p_st["buy_day_i"]) >= 2 and cl >= up_v:
                        pending[code] = ("SELL", f"超涨破上限 {up_v:.3g}")
                if code not in pending and lo_v is not None and cl <= lo_v:
                    tr_used = p_st["tranches_used"] if p_st else 0
                    last_bi = p_st["buy_day_i"] if p_st else -999
                    if tr_used < info["tranches"] and (day_i - last_bi) >= 3:
                        pending[code] = ("BUY", f"超跌破下限 {lo_v:.3g}（第{tr_used + 1}/{info['tranches']}批）")

        return {
            "eq_arr": np.array(eq_vals, dtype=np.float64),
            "eq_pts": eq_pts,
            "trades": trades,
            "per_stats": per_stats,
            "blocked_buys": blocked_buys,
            "blocked_sells": blocked_sells,
            "fees": {
                "commission": round(tot_comm, 2),
                "transfer_fee": round(tot_trans, 2),
                "stamp_duty": round(tot_stamp, 2),
                "slippage": round(tot_slip, 2),
                "total_fees": round(tot_comm + tot_trans + tot_stamp + tot_slip, 2),
            },
        }

    net_res = _sim_basket(with_costs=True)
    gross_res = _sim_basket(with_costs=False)
    n_eval = len(net_res["eq_pts"])
    metrics = _compute_equity_metrics(initial_cash, net_res["eq_arr"], net_res["trades"], n_eval)
    gross_final = float(gross_res["eq_arr"][-1]) if gross_res["eq_arr"].size else initial_cash
    gross_ret = round((gross_final / initial_cash - 1.0) * 100.0, 2)
    bh_final = float(net_res["eq_pts"][-1]["buy_hold_equity"]) if net_res["eq_pts"] else initial_cash
    bh_ret = round((bh_final / initial_cash - 1.0) * 100.0, 2)
    fee_drag = round(gross_ret - metrics["net_return_pct"], 2)

    per_asset_rows: List[Dict[str, Any]] = []
    for code, info in prepared.items():
        st = net_res["per_stats"][code]
        wr = round(st["wins"] / st["sells"] * 100.0, 1) if st["sells"] > 0 else None
        ah = round(float(np.mean(st["hold_days"])), 1) if st["hold_days"] else 0.0
        per_asset_rows.append(
            {
                "ts_code": code,
                "name": info.get("name", code),
                "asset_type": info["asset_type"],
                "rule_text": f"MA{info.get('ma_window', 20)} (-{info.get('lower_val', 3.0):g} / +{info.get('upper_val', 3.5):g})",
                "trade_count": st["trades"],
                "win_rate_pct": wr,
                "realized_pnl": round(st["realized_pnl"], 2),
                "fees_paid": round(st["fees"], 2),
                "avg_hold_days": ah,
            }
        )

    return sanitize_json(
        {
            "mode": "basket",
            "n_assets": len(prepared),
            "period_start": eval_dates[0],
            "period_end": eval_dates[-1],
            "n_bars": n_eval,
            "fee_schedule_text": (
                f"组合严格实盘扣费：股票双边佣金万{commission_stock_bps:g}(最低¥{commission_stock_min:g})+双边过户费万0.1+卖出印花税千0.5；"
                f"ETF双边佣金万{commission_etf_bps:g}(最低¥{commission_etf_min:g})免印花税免过户费；含滑点、T+1、100股整手与涨跌停拦截"
            ),
            "summary": {
                **metrics,
                "initial_cash": round(initial_cash, 2),
                "gross_return_pct": gross_ret,
                "buy_hold_return_pct": bh_ret,
                "fee_drag_pct": fee_drag,
                "trade_count": len(net_res["trades"]),
                "blocked_buys": net_res["blocked_buys"],
                "blocked_sells": net_res["blocked_sells"],
            },
            "fee_breakdown": {**net_res["fees"], "fee_drag_pct": fee_drag},
            "per_asset": per_asset_rows,
            "equity_curve": net_res["eq_pts"],
            "trades": net_res["trades"][-120:],
        }
    )

