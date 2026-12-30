"""Zero-dependency live A-share closing-price sync & Beijing-time 15:15 auto-sync scheduler.

Uses Tencent Finance public batch quote API (`https://qt.gtimg.cn/q=...`) via Python stdlib `urllib`
so cloud containers (ModelScope Studio, Docker, Render) require ZERO extra pip packages and are not
blocked by datacenter WAFs. Supports:
- ~2-4s batch sync of all 5,500+ A-shares (SH / SZ / BJ) with exact unit normalization
- Automatic exchange trade-date detection (majority vote across active stocks — never fakes weekends)
- Smart append (new trading day) vs in-place update (same-day intraday -> post-close refresh)
- Versioned persistent storage under `<data_dir>/panels/` + `ACTIVE_PANEL.txt` (Windows mmap-safe +
  survives ModelScope Studio restarts when `/mnt/workspace` is writable)
"""

from __future__ import annotations

import json
import shutil
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from alphaforge.sandbox.panel import (
    COMPACT_CORE_FIELDS,
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    save_panel_compact,
)

CN_TZ = timezone(timedelta(hours=8))
TENCENT_URL_PREFIX = "https://qt.gtimg.cn/q="
SINA_URL_PREFIX = "https://hq.sinajs.cn/list="
EASTMONEY_CLIST_URL = (
    "https://push2.eastmoney.com/api/qt/clist/get"
    "?pn={pn}&pz={pz}&po=1&np=1&fltt=2&invt=2&fid=f12"
    "&fs=m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048"
    "&fields=f2,f3,f5,f6,f8,f9,f12,f14,f15,f16,f17,f18,f20,f21,f23"
)
ACTIVE_POINTER_NAME = "ACTIVE_PANEL.txt"


def ts_code_to_tencent(ts_code: str) -> Optional[str]:
    """Convert `600519.SH` / `000001.SZ` / `920000.BJ` to Tencent prefix format `sh600519`."""
    raw = (ts_code or "").strip().upper()
    if "." not in raw:
        return None
    num, exch = raw.split(".", 1)
    if len(num) != 6 or not num.isdigit():
        return None
    if exch in ("SH", "SZ", "BJ"):
        return f"{exch.lower()}{num}"
    return None


def _safe_float(val: str) -> float:
    try:
        s = (val or "").strip()
        if not s:
            return float("nan")
        f = float(s)
        return f if np.isfinite(f) else float("nan")
    except ValueError:
        return float("nan")


def parse_tencent_quotes(raw_text: str) -> Dict[str, Dict[str, Any]]:
    """Parse GBK-decoded Tencent `qt.gtimg.cn` batch payload into normalized per-stock quotes."""
    out: Dict[str, Dict[str, Any]] = {}
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line or '="' not in line or "~" not in line:
            continue
        lhs, rhs = line.split('="', 1)
        payload = rhs.rsplit('"', 1)[0]
        parts = payload.split("~")
        if len(parts) < 47:
            continue

        # lhs looks like: v_sh600519
        var_code = lhs.split("v_", 1)[-1].strip().lower()
        if len(var_code) < 8:
            continue
        exch = var_code[:2].upper()
        num = var_code[2:8]
        if exch not in ("SH", "SZ", "BJ") or not num.isdigit():
            continue
        ts_code = f"{num}.{exch}"

        close_v = _safe_float(parts[3])
        pre_v = _safe_float(parts[4])
        open_v = _safe_float(parts[5])
        if not np.isfinite(close_v) or close_v <= 0:
            continue

        dt_raw = (parts[30] or "").strip()
        trade_date = dt_raw[:8] if len(dt_raw) >= 8 and dt_raw[:8].isdigit() else ""
        quote_time = f"{dt_raw[8:10]}:{dt_raw[10:12]}" if len(dt_raw) >= 12 and dt_raw[8:12].isdigit() else ""

        vol_hand = _safe_float(parts[6])
        pct_v = _safe_float(parts[32])
        high_v = _safe_float(parts[33])
        low_v = _safe_float(parts[34])
        amt_wan = _safe_float(parts[37])  # Tencent unit: 万元 -> panel unit: 千元 (x10)
        turn_v = _safe_float(parts[38])
        pe_dyn = _safe_float(parts[39])
        pe_ttm = _safe_float(parts[53]) if len(parts) > 53 else float("nan")
        circ_yi = _safe_float(parts[44])  # Tencent unit: 亿元 -> panel unit: 万元 (x10000)
        tot_yi = _safe_float(parts[45])
        pb_v = _safe_float(parts[46])

        # Fallbacks when intraday / halted stocks omit high/low/open
        if not np.isfinite(open_v) or open_v <= 0:
            open_v = close_v
        if not np.isfinite(high_v) or high_v <= 0:
            high_v = max(open_v, close_v)
        if not np.isfinite(low_v) or low_v <= 0:
            low_v = min(open_v, close_v)

        out[ts_code] = {
            "name": (parts[1] or "").strip(),
            "trade_date": trade_date,
            "quote_time": quote_time,
            "raw_open": open_v,
            "raw_high": high_v,
            "raw_low": low_v,
            "raw_close": close_v,
            "raw_pre_close": pre_v if (np.isfinite(pre_v) and pre_v > 0) else close_v,
            "volume": vol_hand if (np.isfinite(vol_hand) and vol_hand >= 0) else 0.0,
            "amount": amt_wan * 10.0 if np.isfinite(amt_wan) else float("nan"),
            "pct_chg": pct_v,
            "turnover": turn_v,
            "pe_ttm": pe_ttm if np.isfinite(pe_ttm) else pe_dyn,
            "pb": pb_v,
            "circ_mv": circ_yi * 10000.0 if (np.isfinite(circ_yi) and circ_yi > 0) else float("nan"),
            "total_mv": tot_yi * 10000.0 if (np.isfinite(tot_yi) and tot_yi > 0) else float("nan"),
        }
    return out


def _default_direct_fetch(
    url: str,
    timeout: float = 10.0,
    *,
    referer: str = "https://gu.qq.com/",
    encoding: str = "gbk",
) -> str:
    """Direct HTTP GET bypassing local VPN proxies so domestic quote APIs connect fast & reliably."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": referer,
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode(encoding, errors="replace")


def parse_sina_quotes(raw_text: str) -> Dict[str, Dict[str, Any]]:
    """Parse Sina Finance `hq.sinajs.cn` GBK payload into normalized per-stock quotes."""
    out: Dict[str, Dict[str, Any]] = {}
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line or '="' not in line:
            continue
        lhs, rhs = line.split('="', 1)
        payload = rhs.rsplit('"', 1)[0]
        parts = payload.split(",")
        if len(parts) < 32:
            continue
        var_code = lhs.split("hq_str_", 1)[-1].strip().lower()
        if len(var_code) < 8:
            continue
        exch = var_code[:2].upper()
        num = var_code[2:8]
        if exch not in ("SH", "SZ", "BJ") or not num.isdigit():
            continue
        ts_code = f"{num}.{exch}"

        open_v = _safe_float(parts[1])
        pre_v = _safe_float(parts[2])
        close_v = _safe_float(parts[3])
        high_v = _safe_float(parts[4])
        low_v = _safe_float(parts[5])
        if not np.isfinite(close_v) or close_v <= 0:
            continue
        if not np.isfinite(open_v) or open_v <= 0:
            open_v = close_v
        if not np.isfinite(high_v) or high_v <= 0:
            high_v = max(open_v, close_v)
        if not np.isfinite(low_v) or low_v <= 0:
            low_v = min(open_v, close_v)
        if not np.isfinite(pre_v) or pre_v <= 0:
            pre_v = close_v

        vol_shares = _safe_float(parts[8])
        amt_rmb = _safe_float(parts[9])
        pct_v = ((close_v / pre_v) - 1.0) * 100.0 if pre_v > 0 else 0.0
        trade_date = (parts[30] or "").replace("-", "").strip()
        if len(trade_date) != 8 or not trade_date.isdigit():
            trade_date = ""
        quote_time = (parts[31] or "").strip()[:5]

        out[ts_code] = {
            "name": (parts[0] or "").strip(),
            "trade_date": trade_date,
            "quote_time": quote_time,
            "raw_open": open_v,
            "raw_high": high_v,
            "raw_low": low_v,
            "raw_close": close_v,
            "raw_pre_close": pre_v,
            "volume": (vol_shares / 100.0) if (np.isfinite(vol_shares) and vol_shares >= 0) else 0.0,
            "amount": (amt_rmb / 1000.0) if np.isfinite(amt_rmb) else float("nan"),
            "pct_chg": pct_v,
            "turnover": float("nan"),
            "pe_ttm": float("nan"),
            "pb": float("nan"),
            "circ_mv": float("nan"),
            "total_mv": float("nan"),
        }
    return out


def fetch_sina_batch_quotes(
    symbols: Sequence[str],
    *,
    batch_size: int = 80,
    max_workers: int = 4,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fast Sina Finance fallback quote batch fetcher (0.03s per batch)."""
    q_codes = [c for s in symbols if (c := ts_code_to_tencent(str(s))) is not None]
    if not q_codes:
        return {}
    batches = [q_codes[i : i + batch_size] for i in range(0, len(q_codes), batch_size)]

    def _sina_get(url: str, to: float) -> str:
        if fetcher is not None:
            return fetcher(url, to)
        return _default_direct_fetch(url, to, referer="https://finance.sina.com.cn/", encoding="gbk")

    merged: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    def _one(codes: List[str]) -> Dict[str, Dict[str, Any]]:
        return parse_sina_quotes(_sina_get(SINA_URL_PREFIX + ",".join(codes), timeout))

    if len(batches) == 1 or max_workers <= 1:
        for b in batches:
            merged.update(_one(b))
        return merged

    with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as ex:
        futs = [ex.submit(_one, b) for b in batches]
        for fut in as_completed(futs):
            try:
                merged.update(fut.result())
            except Exception as exc:
                errors.append(str(exc))
    if not merged and errors:
        raise RuntimeError(f"新浪行情接口请求失败：{errors[0]}")
    return merged


def _em_code_to_ts(raw_code: str) -> Optional[str]:
    num = (raw_code or "").strip()
    if len(num) != 6 or not num.isdigit():
        return None
    if num.startswith(("6", "900")):
        return f"{num}.SH"
    if num.startswith(("0", "2", "3")):
        return f"{num}.SZ"
    if num.startswith(("4", "8", "92")):
        return f"{num}.BJ"
    return None


def parse_eastmoney_clist(raw_text: str, *, trade_date: str = "", quote_time: str = "") -> Dict[str, Dict[str, Any]]:
    """Parse EastMoney push2 `clist/get` JSON page into normalized per-stock quotes."""
    payload = json.loads(raw_text or "{}")
    diff = ((payload.get("data") or {}).get("diff")) or []
    if not isinstance(diff, list):
        return {}
    now_cn = datetime.now(CN_TZ)
    eff_date = trade_date or expected_latest_trading_weekday(now_cn)
    eff_time = quote_time or now_cn.strftime("%H:%M")

    def _nf(val: Any) -> float:
        if val is None or val == "-":
            return float("nan")
        try:
            f = float(val)
            return f if np.isfinite(f) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    out: Dict[str, Dict[str, Any]] = {}
    for row in diff:
        if not isinstance(row, dict):
            continue
        ts_code = _em_code_to_ts(str(row.get("f12", "")))
        if not ts_code:
            continue
        close_v = _nf(row.get("f2"))
        if not np.isfinite(close_v) or close_v <= 0:
            continue
        pre_v = _nf(row.get("f18"))
        open_v = _nf(row.get("f17"))
        high_v = _nf(row.get("f15"))
        low_v = _nf(row.get("f16"))
        if not np.isfinite(open_v) or open_v <= 0:
            open_v = close_v
        if not np.isfinite(high_v) or high_v <= 0:
            high_v = max(open_v, close_v)
        if not np.isfinite(low_v) or low_v <= 0:
            low_v = min(open_v, close_v)
        if not np.isfinite(pre_v) or pre_v <= 0:
            pre_v = close_v
        amt_rmb = _nf(row.get("f6"))
        tot_rmb = _nf(row.get("f20"))
        circ_rmb = _nf(row.get("f21"))
        out[ts_code] = {
            "name": str(row.get("f14") or "").strip(),
            "trade_date": eff_date,
            "quote_time": eff_time,
            "raw_open": open_v,
            "raw_high": high_v,
            "raw_low": low_v,
            "raw_close": close_v,
            "raw_pre_close": pre_v,
            "volume": _nf(row.get("f5")) if np.isfinite(_nf(row.get("f5"))) else 0.0,
            "amount": (amt_rmb / 1000.0) if np.isfinite(amt_rmb) else float("nan"),
            "pct_chg": _nf(row.get("f3")),
            "turnover": _nf(row.get("f8")),
            "pe_ttm": _nf(row.get("f9")),
            "pb": _nf(row.get("f23")),
            "total_mv": (tot_rmb / 10000.0) if (np.isfinite(tot_rmb) and tot_rmb > 0) else float("nan"),
            "circ_mv": (circ_rmb / 10000.0) if (np.isfinite(circ_rmb) and circ_rmb > 0) else float("nan"),
        }
    return out


def fetch_eastmoney_all_quotes(
    *,
    page_size: int = 200,
    max_workers: int = 4,
    timeout: float = 8.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Full-market EastMoney push2 fallback fetcher (includes PE, PB, turnover & market cap)."""

    def _em_get(url: str, to: float) -> str:
        if fetcher is not None:
            return fetcher(url, to)
        return _default_direct_fetch(url, to, referer="https://quote.eastmoney.com/", encoding="utf-8")

    # Fetch page 1 first to discover total stock count
    first_raw = _em_get(EASTMONEY_CLIST_URL.format(pn=1, pz=page_size), timeout)
    first_json = json.loads(first_raw or "{}")
    total = int(((first_json.get("data") or {}).get("total")) or 0)
    merged = parse_eastmoney_clist(first_raw)
    if total <= page_size:
        return merged

    n_pages = min(40, (total + page_size - 1) // page_size)
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, n_pages - 1))) as ex:
        futs = [
            ex.submit(lambda p=pn: parse_eastmoney_clist(_em_get(EASTMONEY_CLIST_URL.format(pn=p, pz=page_size), timeout)))
            for pn in range(2, n_pages + 1)
        ]
        for fut in as_completed(futs):
            try:
                merged.update(fut.result())
            except Exception:
                continue
    return merged


INTRADAY_SOURCE_ROTATION: Tuple[str, ...] = ("tencent", "eastmoney", "sina")


def fetch_resilient_batch_quotes(
    symbols: Sequence[str],
    *,
    max_workers: int = 4,
    timeout: float = 8.0,
    preferred_source: str = "tencent",
    tencent_fetcher: Optional[Callable[[str, float], str]] = None,
    sina_fetcher: Optional[Callable[[str, float], str]] = None,
    eastmoney_fetcher: Optional[Callable[[str, float], str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """3-source round-robin & automatic failover batch quote fetcher (Tencent / EastMoney / Sina)."""
    n = len(symbols)
    min_ok = max(1, min(3, n)) if n < 50 else max(10, int(n * 0.15))
    errs: List[str] = []

    pref = (preferred_source or "tencent").strip().lower()
    if pref == "eastmoney":
        order = ("eastmoney", "tencent", "sina")
    elif pref == "sina":
        order = ("sina", "tencent", "eastmoney")
    else:
        order = ("tencent", "eastmoney", "sina")

    sym_set = {str(s) for s in symbols}
    for src in order:
        if src == "tencent":
            try:
                q = fetch_tencent_batch_quotes(
                    symbols, max_workers=max_workers, timeout=timeout, fetcher=tencent_fetcher
                )
                if len(q) >= min_ok:
                    return q, "腾讯行情"
                errs.append(f"腾讯返回数量不足({len(q)}/{n})")
            except Exception as exc:
                errs.append(f"腾讯:{exc}")
        elif src == "eastmoney":
            if n < 50 and eastmoney_fetcher is None:
                continue
            try:
                q_em = fetch_eastmoney_all_quotes(
                    max_workers=max_workers, timeout=timeout, fetcher=eastmoney_fetcher
                )
                matched_em = {k: v for k, v in q_em.items() if k in sym_set}
                if len(matched_em) >= min_ok:
                    return matched_em, "东方财富"
                errs.append(f"东财匹配不足({len(matched_em)}/{n})")
            except Exception as exc:
                errs.append(f"东财:{exc}")
        elif src == "sina":
            try:
                q_sina = fetch_sina_batch_quotes(
                    symbols, max_workers=max_workers, timeout=timeout, fetcher=sina_fetcher
                )
                if len(q_sina) >= min_ok:
                    return q_sina, "新浪行情"
                errs.append(f"新浪返回不足({len(q_sina)}/{n})")
            except Exception as exc:
                errs.append(f"新浪:{exc}")

    raise RuntimeError("三源行情接口均暂不可用：" + "；".join(errs))


def fetch_live_quotes_for_codes(
    symbols: Sequence[str],
    *,
    timeout: float = 4.0,
    tencent_fetcher: Optional[Callable[[str, float], str]] = None,
    sina_fetcher: Optional[Callable[[str, float], str]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """Fast-lane single-stock / watchlist live quote fetcher (Tencent 0.06s -> Sina 0.03s failover)."""
    if not symbols:
        return {}, ""
    try:
        q = fetch_tencent_batch_quotes(symbols, max_workers=1, timeout=timeout, fetcher=tencent_fetcher)
        if q:
            return q, "腾讯实时"
    except Exception:
        pass
    try:
        q2 = fetch_sina_batch_quotes(symbols, max_workers=1, timeout=timeout, fetcher=sina_fetcher)
        if q2:
            return q2, "新浪实时"
    except Exception:
        pass
    return {}, ""


def fetch_tencent_batch_quotes(
    symbols: Sequence[str],
    *,
    batch_size: int = 80,
    max_workers: int = 8,
    timeout: float = 10.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Fetch latest A-share snapshots for all panel symbols concurrently (~2-4s for 5,500 stocks)."""
    q_codes = [c for s in symbols if (c := ts_code_to_tencent(str(s))) is not None]
    if not q_codes:
        return {}
    batches = [q_codes[i : i + batch_size] for i in range(0, len(q_codes), batch_size)]
    fn = fetcher or _default_direct_fetch

    merged: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []

    def _fetch_one(codes: List[str]) -> Dict[str, Dict[str, Any]]:
        url = TENCENT_URL_PREFIX + ",".join(codes)
        text = fn(url, timeout)
        return parse_tencent_quotes(text)

    if len(batches) == 1 or max_workers <= 1:
        for b in batches:
            merged.update(_fetch_one(b))
        return merged

    with ThreadPoolExecutor(max_workers=min(max_workers, len(batches))) as ex:
        futs = [ex.submit(_fetch_one, b) for b in batches]
        for fut in as_completed(futs):
            try:
                merged.update(fut.result())
            except Exception as exc:
                errors.append(str(exc))

    if not merged and errors:
        raise RuntimeError(f"腾讯行情接口请求失败：{errors[0]}")
    return merged


def _infer_market_trade_date(quotes: Dict[str, Dict[str, Any]]) -> str:
    """Infer official exchange trade date by majority vote across active non-zero-volume stocks."""
    active_dates = Counter(
        q["trade_date"]
        for q in quotes.values()
        if q.get("trade_date") and float(q.get("volume", 0.0) or 0.0) > 0
    )
    if active_dates:
        return active_dates.most_common(1)[0][0]
    all_dates = Counter(q["trade_date"] for q in quotes.values() if q.get("trade_date"))
    if all_dates:
        return all_dates.most_common(1)[0][0]
    return ""


def build_updated_panel_from_quotes(
    old: MarketPanel,
    quotes: Dict[str, Dict[str, Any]],
    *,
    source_name: str = "腾讯行情",
) -> Tuple[MarketPanel, Dict[str, Any]]:
    """Build an updated MarketPanel from live quotes (append new trading day or refresh same day)."""
    trade_date = _infer_market_trade_date(quotes)
    if not trade_date:
        raise RuntimeError("未从行情接口识别到有效交易日期，已放弃写入。")

    last_date = str(old.dates[-1])
    if trade_date < last_date:
        return old, {
            "action": "up_to_date",
            "trade_date": last_date,
            "matched": 0,
            "n_stocks": int(old.n_stocks),
            "source": source_name,
            "message": f"当前盘面 ({last_date}) 已不落后于最新交易日 ({trade_date})，无需覆盖。",
        }

    same_day = trade_date == last_date
    t_old, n = old.n_days, old.n_stocks
    t_new = t_old if same_day else t_old + 1
    write_row = t_old - 1 if same_day else t_old
    prev_row = max(0, write_row - 1)

    new_dates = old.dates.copy() if same_day else np.concatenate([old.dates, np.array([trade_date], dtype=object)])
    new_names = np.array([str(x) for x in old.names], dtype=object)

    ext: Dict[str, np.ndarray] = {}
    for k in COMPACT_CORE_FIELDS:
        arr = np.full((t_new, n), np.nan, dtype=np.float32)
        if k in old.fields:
            arr[:t_old] = np.asarray(old.fields[k], dtype=np.float32)
        ext[k] = arr

    sym_to_idx = {str(s): i for i, s in enumerate(old.symbols)}
    matched = 0

    for code, q in quotes.items():
        j = sym_to_idx.get(code)
        if j is None:
            continue
        # Only update rows matching the active market trade_date (suspended stocks keep prior/NaN cleanly)
        q_dt = str(q.get("trade_date") or "")
        if q_dt and q_dt != trade_date and float(q.get("volume", 0.0) or 0.0) <= 0:
            continue

        close_v = float(q["raw_close"])
        pre_v = float(q["raw_pre_close"])
        if not np.isfinite(close_v) or close_v <= 0:
            continue

        prev_close = float(ext["raw_close"][prev_row, j])
        cur_af = float(ext["adj_factor"][prev_row, j])
        if not np.isfinite(cur_af) or cur_af <= 0:
            cur_af = 1.0
        if not same_day and np.isfinite(prev_close) and prev_close > 0 and np.isfinite(pre_v) and pre_v > 0:
            ratio = prev_close / pre_v
            if abs(ratio - 1.0) > 1e-3 and 0.25 < ratio < 4.0:
                cur_af *= ratio

        ext["raw_open"][write_row, j] = float(q["raw_open"])
        ext["raw_high"][write_row, j] = float(q["raw_high"])
        ext["raw_low"][write_row, j] = float(q["raw_low"])
        ext["raw_close"][write_row, j] = close_v
        ext["raw_pre_close"][write_row, j] = pre_v
        ext["adj_factor"][write_row, j] = cur_af
        ext["volume"][write_row, j] = float(q["volume"])
        ext["amount"][write_row, j] = float(q["amount"])
        ext["pct_chg"][write_row, j] = float(q["pct_chg"])
        # Preserve / scale slow-changing valuation fields gracefully when fallback source omits them (e.g. Sina)
        price_ratio = (close_v / prev_close) if (np.isfinite(prev_close) and prev_close > 0) else 1.0
        for fld, scale_by_price in (
            ("turnover", False),
            ("pe_ttm", True),
            ("pb", True),
            ("total_mv", True),
            ("circ_mv", True),
        ):
            qv = float(q.get(fld, float("nan")))
            if np.isfinite(qv):
                ext[fld][write_row, j] = qv
            else:
                pv = float(ext[fld][prev_row, j])
                if np.isfinite(pv):
                    ext[fld][write_row, j] = (pv * price_ratio) if scale_by_price else pv

        last_dv = float(ext["dv_ttm"][prev_row, j])
        if np.isfinite(last_dv) and last_dv > 0 and np.isfinite(prev_close) and prev_close > 0:
            ext["dv_ttm"][write_row, j] = last_dv * (prev_close / close_v)

        fresh_name = str(q.get("name") or "").strip()
        if fresh_name:
            new_names[j] = fresh_name
        matched += 1

    min_required = max(1, min(5, n)) if n < 50 else max(5, int(n * 0.1))
    if matched < min_required:
        raise RuntimeError(f"仅匹配到 {matched}/{n} 只股票，放弃写入以防污染盘面。")

    ext["open"] = ext["raw_open"] * ext["adj_factor"]
    ext["high"] = ext["raw_high"] * ext["adj_factor"]
    ext["low"] = ext["raw_low"] * ext["adj_factor"]
    ext["close"] = ext["raw_close"] * ext["adj_factor"]
    _compute_derived_fields(ext)

    masks = _build_tradability_masks(
        dates=new_dates,
        symbols=old.symbols,
        names=new_names,
        list_dates=old.list_dates,
        raw_open=ext["raw_open"],
        raw_high=ext["raw_high"],
        raw_low=ext["raw_low"],
        raw_close=ext["raw_close"],
        raw_pre_close=ext["raw_pre_close"],
        vol=ext["volume"],
    )

    updated = MarketPanel(
        dates=new_dates,
        symbols=old.symbols,
        names=new_names,
        industries=old.industries,
        list_dates=old.list_dates,
        fields=ext,
        tradable_buy=masks["tradable_buy"],
        tradable_sell=masks["tradable_sell"],
        is_suspended=masks["is_suspended"],
        is_st=masks["is_st"],
        is_limit_up=masks["is_limit_up"],
        is_limit_down=masks["is_limit_down"],
        is_new_listing=masks["is_new_listing"],
        metadata={
            **dict(old.metadata),
            "last_sync": trade_date,
            "sync_source": source_name,
            "last_sync_ts": datetime.now(CN_TZ).isoformat(),
        },
    )
    action = "updated" if same_day else "appended"
    return updated, {
        "action": action,
        "trade_date": trade_date,
        "matched": matched,
        "n_stocks": int(updated.n_stocks),
        "n_days": int(updated.n_days),
        "source": source_name,
    }


def read_compact_latest_date(panel_dir: Path) -> str:
    """Read latest YYYYMMDD date from a compact panel directory's `meta.json` cheaply."""
    meta_path = panel_dir / "meta.json"
    if not meta_path.is_file():
        return ""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dates = meta.get("dates") or []
        return str(dates[-1]) if dates else ""
    except Exception:
        return ""


def resolve_active_synced_panel(panels_root: Path) -> Tuple[Optional[Path], str]:
    """Return `(panel_dir, latest_date)` if a valid synced compact panel exists in `panels_root`."""
    ptr = panels_root / ACTIVE_POINTER_NAME
    if not ptr.is_file():
        return None, ""
    try:
        name = ptr.read_text(encoding="utf-8").strip()
        if not name or "/" in name or "\\" in name or ".." in name:
            return None, ""
        cand = panels_root / name
        if cand.is_dir() and (cand / "meta.json").is_file():
            return cand.resolve(), read_compact_latest_date(cand)
    except OSError:
        return None, ""
    return None, ""


def persist_synced_panel(panel: MarketPanel, panels_root: Path, *, max_days: int = 320) -> Path:
    """Save compact panel into a versioned directory (mmap-safe on Windows & persistent on Linux)."""
    panels_root.mkdir(parents=True, exist_ok=True)
    last_date = str(panel.dates[-1])
    tag = f"compact_{last_date}_{int(time.time() * 1000)}"
    target_dir = panels_root / tag
    save_panel_compact(panel, target_dir, max_days=max_days)

    ptr = panels_root / ACTIVE_POINTER_NAME
    tmp_ptr = panels_root / f".{ACTIVE_POINTER_NAME}.tmp"
    tmp_ptr.write_text(tag, encoding="utf-8")
    tmp_ptr.replace(ptr)

    # Best-effort prune old panel versions (keep active + 1 previous so open mmaps don't break)
    dirs = sorted(
        [p for p in panels_root.iterdir() if p.is_dir() and p.name.startswith("compact_")],
        key=lambda p: p.name,
        reverse=True,
    )
    for old_dir in dirs[2:]:
        shutil.rmtree(old_dir, ignore_errors=True)
    return target_dir.resolve()


def expected_latest_trading_weekday(now_cn: datetime) -> str:
    """Compute the latest YYYYMMDD weekday whose A-share close (15:15 CN) should already exist."""
    dt = now_cn.astimezone(CN_TZ)
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    if wd == 5:  # Saturday -> Friday
        target = dt - timedelta(days=1)
    elif wd == 6:  # Sunday -> Friday
        target = dt - timedelta(days=2)
    elif (dt.hour, dt.minute) >= (15, 15):
        target = dt
    else:
        # Before 15:15 on a weekday -> previous weekday
        back = 3 if wd == 0 else 1
        target = dt - timedelta(days=back)
    return target.strftime("%Y%m%d")


def is_cn_trading_session(now_cn: datetime) -> bool:
    """True during A-share weekday live trading windows (09:25-11:35, 12:58-15:08 CN time)."""
    dt = now_cn.astimezone(CN_TZ)
    if dt.weekday() >= 5:
        return False
    hm = (dt.hour, dt.minute)
    return ((9, 25) <= hm <= (11, 35)) or ((12, 58) <= hm <= (15, 8))


def decide_dual_lane_sync_action(
    now_cn: datetime,
    last_panel_date: str,
    last_sync_ts: float,
    last_persist_slot: str,
    last_error_ts: float,
    *,
    intraday_interval_min: int = 2,
    error_backoff_sec: float = 1800.0,
    last_user_activity_ts: Optional[float] = None,
    active_user_window_sec: float = 600.0,
) -> Tuple[str, str]:
    """Dual-lane background scheduler decision (strictly Beijing Time).

    Returns `(action, slot_key)` where `action` is:
      - `"persist_sync"`: write compact panel to SSD (at 11:32 lunch close, 15:08 close, or catch-up)
      - `"memory_sync"`: zero-disk in-memory hot refresh every `intraday_interval_min` min when active viewers exist
      - `"none"`: idle / outside trading hours / no active viewer (`slot == "idle_no_viewer"`) / error backoff
    """
    dt = now_cn.astimezone(CN_TZ)
    now_ts = dt.timestamp()
    if last_error_ts > 0 and (now_ts - last_error_ts) < error_backoff_sec:
        return "none", ""

    today = dt.strftime("%Y%m%d")
    hm = (dt.hour, dt.minute)

    # 1. Catch-up persist whenever disk panel lags latest completed trading weekday
    expected = expected_latest_trading_weekday(dt)
    if (last_panel_date or "") < expected:
        slot = f"{expected}_catchup"
        if last_persist_slot != slot or (now_ts - last_sync_ts) >= 7200.0:
            return "persist_sync", slot

    if dt.weekday() >= 5:
        return "none", ""

    # 2. Scheduled persistent checkpoints: 11:32 lunch close & 15:08 official daily close (always run!)
    if hm >= (15, 8):
        slot = f"{today}_close"
        if last_persist_slot != slot:
            return "persist_sync", slot
        return "none", ""

    if (11, 32) <= hm < (12, 58):
        slot = f"{today}_lunch"
        if last_persist_slot != slot:
            return "persist_sync", slot
        return "none", ""

    # 3. Intraday pure-memory hot refresh (zero SSD wear!) every `intraday_interval_min` minutes,
    #    ONLY while at least one family member actively viewed the app within `active_user_window_sec`.
    in_active_window = ((9, 30) <= hm < (11, 32)) or ((13, 0) <= hm < (15, 8))
    if intraday_interval_min > 0 and in_active_window:
        if last_user_activity_ts is not None and active_user_window_sec > 0:
            if last_user_activity_ts <= 0 or (now_ts - last_user_activity_ts) > active_user_window_sec:
                return "none", "idle_no_viewer"
        if last_sync_ts <= 0 or (now_ts - last_sync_ts) >= (intraday_interval_min * 60.0):
            return "memory_sync", f"{today}_intraday"

    return "none", ""


def should_auto_sync_now(
    now_cn: datetime,
    last_panel_date: str,
    last_attempt_ts: float,
    *,
    cooldown_sec: float = 7200.0,
) -> bool:
    """Decide whether background scheduler should fetch latest closing quotes right now."""
    expected = expected_latest_trading_weekday(now_cn)
    if (last_panel_date or "") >= expected:
        return False
    now_ts = now_cn.timestamp()
    if last_attempt_ts > 0 and (now_ts - last_attempt_ts) < cooldown_sec:
        return False
    return True


MAJOR_INDEX_SPECS: Tuple[Tuple[str, str], ...] = (
    ("sh000001", "上证指数"),
    ("sz399001", "深证成指"),
    ("sz399006", "创业板指"),
    ("sh000300", "沪深300"),
)


def parse_major_indices(raw_text: str) -> List[Dict[str, Any]]:
    """Parse Tencent `qt.gtimg.cn` response for major A-share benchmark indices."""
    by_code: Dict[str, Dict[str, Any]] = {}
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line or '="' not in line or "~" not in line:
            continue
        lhs, rhs = line.split('="', 1)
        var_code = lhs.split("v_", 1)[-1].strip().lower()
        parts = rhs.rsplit('"', 1)[0].split("~")
        if len(parts) < 38:
            continue
        close_v = _safe_float(parts[3])
        if not np.isfinite(close_v) or close_v <= 0:
            continue
        chg_v = _safe_float(parts[31])
        pct_v = _safe_float(parts[32])
        amt_wan = _safe_float(parts[37])
        dt_raw = (parts[30] or "").strip()
        trade_date = dt_raw[:8] if len(dt_raw) >= 8 and dt_raw[:8].isdigit() else ""
        quote_time = f"{dt_raw[8:10]}:{dt_raw[10:12]}" if len(dt_raw) >= 12 and dt_raw[8:12].isdigit() else ""
        by_code[var_code] = {
            "code": var_code,
            "name": (parts[1] or "").strip(),
            "close": round(float(close_v), 2),
            "change": round(float(chg_v), 2) if np.isfinite(chg_v) else None,
            "pct_chg": round(float(pct_v), 2) if np.isfinite(pct_v) else None,
            "amount_yi": round(float(amt_wan) / 1e4, 1) if np.isfinite(amt_wan) else None,
            "trade_date": trade_date,
            "quote_time": quote_time,
        }

    ordered: List[Dict[str, Any]] = []
    for code, fallback_name in MAJOR_INDEX_SPECS:
        item = by_code.get(code)
        if item:
            if not item["name"]:
                item["name"] = fallback_name
            ordered.append(item)
    return ordered


def fetch_major_indices(
    *,
    timeout: float = 5.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> List[Dict[str, Any]]:
    """Fetch major A-share indices (SH/SZ/CYB/HS300) cleanly with silent empty fallback."""
    url = TENCENT_URL_PREFIX + ",".join(c for c, _ in MAJOR_INDEX_SPECS)
    fn = fetcher or _default_direct_fetch
    try:
        return parse_major_indices(fn(url, timeout))
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Free Stock Announcements & Risk-Keyword Radar (EastMoney Public Notice API)
# ---------------------------------------------------------------------------

EASTMONEY_ANN_URL = (
    "https://np-anotice-stock.eastmoney.com/api/security/ann"
    "?sr=-1&page_size={limit}&page_index=1&ann_type=A&stock_list={num}&f_node=0&s_node=0"
)

ANN_RISK_KEYWORDS: Tuple[str, ...] = (
    "减持",
    "预亏",
    "首亏",
    "续亏",
    "预减",
    "亏损",
    "问询",
    "关注函",
    "警示函",
    "立案",
    "处罚",
    "退市",
    "风险警示",
    "质押",
    "冻结",
    "轮候冻结",
    "诉讼",
    "仲裁",
    "违规",
    "商誉减值",
    "逾期",
    "违约",
)

ANN_GOOD_KEYWORDS: Tuple[str, ...] = (
    "分红",
    "权益分派",
    "利润分配",
    "回购",
    "增持",
    "预增",
    "扭亏",
    "中标",
)


def classify_announcement_title(title: str) -> Dict[str, Any]:
    """Tag an A-share announcement title with conservative risk/positive radar signals."""
    t = str(title or "")
    risk_hits = [kw for kw in ANN_RISK_KEYWORDS if kw in t]
    if risk_hits:
        return {"level": "risk", "tag": f"排雷警示({risk_hits[0]})", "keywords": risk_hits[:3]}
    good_hits = [kw for kw in ANN_GOOD_KEYWORDS if kw in t]
    if good_hits:
        return {"level": "good", "tag": f"偏利好({good_hits[0]})", "keywords": good_hits[:2]}
    return {"level": "info", "tag": "常规公告", "keywords": []}


def parse_eastmoney_announcements(raw_text: str, *, bare_code: str = "") -> List[Dict[str, Any]]:
    payload = json.loads(raw_text or "{}")
    rows = ((payload.get("data") or {}).get("list")) or []
    if not isinstance(rows, list):
        return []
    out: List[Dict[str, Any]] = []
    for it in rows:
        if not isinstance(it, dict):
            continue
        title = str(it.get("title") or "").strip()
        if not title:
            continue
        # Clean redundant "贵州茅台:" prefix when repeated
        if ":" in title and len(title.split(":", 1)[0]) <= 10:
            title = title.split(":", 1)[1].strip()
        date_s = str(it.get("notice_date") or "")[:10]
        art_code = str(it.get("art_code") or "").strip()
        cls = classify_announcement_title(title)
        detail_url = (
            f"https://data.eastmoney.com/notices/detail/{bare_code}/{art_code}.html"
            if (bare_code and art_code)
            else ""
        )
        out.append(
            {
                "date": date_s,
                "title": title,
                "level": cls["level"],
                "tag": cls["tag"],
                "keywords": cls["keywords"],
                "url": detail_url,
            }
        )
    return out


def fetch_stock_announcements(
    ts_code: str,
    *,
    limit: int = 5,
    timeout: float = 5.0,
    fetcher: Optional[Callable[[str, float], str]] = None,
) -> List[Dict[str, Any]]:
    """Fetch recent A-share official announcements with risk-keyword radar (silent empty fallback)."""
    bare = (ts_code or "").split(".")[0].strip()
    if len(bare) != 6 or not bare.isdigit():
        return []
    url = EASTMONEY_ANN_URL.format(limit=max(1, min(10, int(limit))), num=bare)
    try:
        if fetcher is not None:
            raw = fetcher(url, timeout)
        else:
            raw = _default_direct_fetch(url, timeout, referer="https://data.eastmoney.com/", encoding="utf-8")
        return parse_eastmoney_announcements(raw, bare_code=bare)
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Family Daily Closing Briefing Push (PushPlus / ServerChan / WeCom / Feishu)
# ---------------------------------------------------------------------------


def send_family_daily_push(
    channel: str,
    target: str,
    title: str,
    markdown_body: str,
    *,
    sender: Optional[Callable[[str, bytes, Dict[str, str]], Tuple[int, str]]] = None,
) -> Dict[str, Any]:
    """Send daily closing summary to parents' WeChat (PushPlus / ServerChan) or WeCom/Feishu."""
    ch = (channel or "").strip().lower()
    tgt = (target or "").strip()
    if not ch or not tgt:
        raise ValueError("未配置推送通道或 Token/Webhook。")

    def _http_post(url: str, data: bytes, headers: Dict[str, str]) -> Tuple[int, str]:
        if sender is not None:
            return sender(url, data, headers)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with opener.open(req, timeout=12.0) as resp:
            return int(resp.status), resp.read(512).decode("utf-8", errors="replace")

    if ch == "pushplus":
        url = "https://www.pushplus.plus/send"
        body = json.dumps(
            {"token": tgt, "title": title, "content": markdown_body, "template": "markdown"},
            ensure_ascii=False,
        ).encode("utf-8")
        status, resp_txt = _http_post(url, body, {"Content-Type": "application/json; charset=utf-8"})
        ok = 200 <= status < 300 and ('"code":200' in resp_txt.replace(" ", "") or status == 200)
        return {"ok": ok, "channel": "pushplus", "http_status": status, "message": "PushPlus 微信推送已发送" if ok else resp_txt[:120]}

    if ch == "serverchan":
        if not tgt.startswith("SCT") and len(tgt) < 10:
            raise ValueError("Server酱 SendKey 格式不正确。")
        url = f"https://sctapi.ftqq.com/{tgt}.send"
        body = json.dumps({"title": title, "desp": markdown_body}, ensure_ascii=False).encode("utf-8")
        status, resp_txt = _http_post(url, body, {"Content-Type": "application/json; charset=utf-8"})
        ok = 200 <= status < 300
        return {"ok": ok, "channel": "serverchan", "http_status": status, "message": "Server酱 微信推送已发送" if ok else resp_txt[:120]}

    if ch in ("wecom", "feishu", "dingtalk"):
        from alphaforge.web.analytics import push_digest_webhook

        return push_digest_webhook(tgt, title, markdown_body, channel=ch)

    raise ValueError(f"不支持的推送通道：{channel}（支持 pushplus / serverchan / wecom / feishu）")
