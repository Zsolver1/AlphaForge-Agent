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


def _default_direct_fetch(url: str, timeout: float = 10.0) -> str:
    """Direct HTTP GET bypassing local VPN proxies so domestic quote APIs connect fast & reliably."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://gu.qq.com/",
        },
    )
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read()
    return raw.decode("gbk", errors="replace")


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
        ext["turnover"][write_row, j] = float(q["turnover"])
        ext["pe_ttm"][write_row, j] = float(q["pe_ttm"])
        ext["pb"][write_row, j] = float(q["pb"])
        ext["total_mv"][write_row, j] = float(q["total_mv"])
        ext["circ_mv"][write_row, j] = float(q["circ_mv"])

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
        by_code[var_code] = {
            "code": var_code,
            "name": (parts[1] or "").strip(),
            "close": round(float(close_v), 2),
            "change": round(float(chg_v), 2) if np.isfinite(chg_v) else None,
            "pct_chg": round(float(pct_v), 2) if np.isfinite(pct_v) else None,
            "amount_yi": round(float(amt_wan) / 1e4, 1) if np.isfinite(amt_wan) else None,
            "trade_date": trade_date,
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
