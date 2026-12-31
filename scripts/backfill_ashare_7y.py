"""Backfill full A-share MarketPanel (5,502 stocks) + 30 Swing ETFs back to 2020-01-01 (7 years).

Designed for the isolated Quant Dev server (`111.230.128.99`) with low peak RAM:
- Prepends 2020-01-02 .. <existing_start> in front of the existing compact float32+mmap panel.
- Uses Tencent Finance `newkline` (3 non-overlapping 640-bar windows) with Keep-Alive connection pooling.
- Reconstructs exact backward `adj_factor` across ex-dividend / bonus-share events (`fh_sh`, `sg_sh`, `zz_sh`),
  preserving exact continuity with the existing 2025-12-04..2026-12-31 panel and scaling slow valuation fields
  smoothly when historical fundamentals are unavailable.
- Writes each float32 field directly into a versioned compact directory under `runs/panels/` and atomically
  updates `ACTIVE_PANEL.txt`, keeping peak memory well under ~1.2 GB.
- Also pre-caches full 7-year qfq daily bars for all 30 curated swing ETFs into `data/processed/etf_kline_7y.json`.

Usage:
    python scripts/backfill_ashare_7y.py --panel-dir /opt/alphaforge-quant/runs/panels/<active> \
        --out-panels-root /opt/alphaforge-quant/runs/panels --start-date 2020-01-01 --workers 24
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from alphaforge.sandbox.panel import (  # noqa: E402
    COMPACT_CORE_FIELDS,
    _build_tradability_masks,
    load_panel_compact,
)
from alphaforge.web.live_sync import (  # noqa: E402
    ACTIVE_POINTER_NAME,
    resolve_active_synced_panel,
    ts_code_to_tencent,
)
from alphaforge.web.swing_desk import CURATED_SWING_ETFS  # noqa: E402

NEWKLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newkline/newkline"
QFQ_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"


def _safe_float(val: Any) -> float:
    try:
        if val is None or val == "":
            return float("nan")
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _parse_div_info(div_obj: Any) -> Tuple[float, float]:
    if not isinstance(div_obj, dict) or not div_obj:
        return 0.0, 0.0
    fh = _safe_float(div_obj.get("fh_sh"))
    sg = _safe_float(div_obj.get("sg_sh"))
    zz = _safe_float(div_obj.get("zz_sh"))
    cash = fh / 10.0 if np.isfinite(fh) and fh > 0 else 0.0
    shares = ((sg if np.isfinite(sg) and sg > 0 else 0.0) + (zz if np.isfinite(zz) and zz > 0 else 0.0)) / 10.0
    return cash, shares


def _build_session(pool_size: int) -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://gu.qq.com/",
            "Accept": "*/*",
        }
    )
    return sess


def _date_windows(start_iso: str, end_iso: str) -> List[Tuple[str, str]]:
    """Split a multi-year span into <= 2-year windows (~500 trading days each, well under QQ's 640-bar cap)."""
    y0 = int(start_iso[:4])
    y1 = int(end_iso[:4])
    wins: List[Tuple[str, str]] = []
    cur = y0
    while cur <= y1:
        w_start = start_iso if cur == y0 else f"{cur}-01-01"
        nxt = min(y1, cur + 1)
        w_end = end_iso if nxt == y1 else f"{nxt}-12-31"
        wins.append((w_start, w_end))
        cur = nxt + 1
    return wins


def _fetch_stock_multi_window(
    sess: requests.Session,
    ts_code: str,
    windows: List[Tuple[str, str]],
) -> Tuple[str, List[List[Any]]]:
    qcode = ts_code_to_tencent(ts_code)
    if not qcode:
        return ts_code, []
    by_date: Dict[str, List[Any]] = {}
    for w_s, w_e in windows:
        url = f"{NEWKLINE_URL}?param={qcode},day,{w_s},{w_e},640"
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    inner = (data.get("data") or {}).get(qcode) or {}
                    rows = inner.get("day") or []
                    if isinstance(rows, list):
                        for row in rows:
                            if isinstance(row, list) and len(row) >= 6:
                                d = str(row[0]).replace("-", "")
                                if len(d) == 8 and d.isdigit():
                                    by_date[d] = row
                    break
            except Exception:
                if attempt < 2:
                    time.sleep(0.2 * (attempt + 1))
    ordered = [by_date[d] for d in sorted(by_date)]
    return ts_code, ordered


def _fetch_etf_qfq_7y(
    sess: requests.Session,
    ts_code: str,
    windows: List[Tuple[str, str]],
) -> Tuple[str, List[Dict[str, Any]]]:
    qcode = ts_code_to_tencent(ts_code)
    if not qcode:
        return ts_code, []
    by_date: Dict[str, Dict[str, Any]] = {}
    for w_s, w_e in windows:
        url = f"{QFQ_URL}?param={qcode},day,{w_s},{w_e},640,qfq"
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=10)
                if r.status_code == 200:
                    data = r.json()
                    inner = (data.get("data") or {}).get(qcode) or {}
                    rows = inner.get("qfqday") or inner.get("day") or []
                    for row in rows:
                        if isinstance(row, list) and len(row) >= 5:
                            dt = str(row[0]).strip()
                            op = _safe_float(row[1])
                            cl = _safe_float(row[2])
                            hi = _safe_float(row[3])
                            lo = _safe_float(row[4])
                            vol = _safe_float(row[5]) if len(row) > 5 else 0.0
                            if dt and np.isfinite(cl) and cl > 0:
                                by_date[dt] = {
                                    "time": dt,
                                    "open": round(op if np.isfinite(op) and op > 0 else cl, 3),
                                    "high": round(hi if np.isfinite(hi) and hi > 0 else cl, 3),
                                    "low": round(lo if np.isfinite(lo) and lo > 0 else cl, 3),
                                    "close": round(cl, 3),
                                    "volume": float(vol if np.isfinite(vol) else 0.0),
                                }
                    break
            except Exception:
                if attempt < 2:
                    time.sleep(0.2 * (attempt + 1))
    return ts_code, [by_date[k] for k in sorted(by_date)]


def backfill_7y(
    panel_dir: Path,
    out_panels_root: Path,
    etf_cache_path: Path,
    *,
    start_iso: str = "2020-01-01",
    workers: int = 24,
) -> Path:
    t_all = time.perf_counter()
    old = load_panel_compact(panel_dir)
    first_old_date = str(old.dates[0])
    last_old_date = str(old.dates[-1])
    first_old_iso = f"{first_old_date[:4]}-{first_old_date[4:6]}-{first_old_date[6:8]}"
    last_old_iso = f"{last_old_date[:4]}-{last_old_date[4:6]}-{last_old_date[6:8]}"
    symbols = [str(s) for s in old.symbols]
    n_stocks = len(symbols)
    print(f"[Init] Existing panel: {n_stocks} stocks, {old.n_days} days ({first_old_date}..{last_old_date})", flush=True)

    # 1. Pre-cache 7-year qfq bars for all 30 curated swing ETFs
    etf_wins = _date_windows(start_iso, last_old_iso)
    sess = _build_session(pool_size=max(32, workers + 8))
    etf_map: Dict[str, List[Dict[str, Any]]] = {}
    t_etf = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_etf_qfq_7y, sess, e["ts_code"], etf_wins) for e in CURATED_SWING_ETFS]
        for fut in as_completed(futs):
            code, bars = fut.result()
            if bars:
                etf_map[code] = bars
    etf_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_etf = etf_cache_path.with_suffix(".json.tmp")
    tmp_etf.write_text(json.dumps(etf_map, ensure_ascii=False), encoding="utf-8")
    tmp_etf.replace(etf_cache_path)
    min_etf_len = min((len(v) for v in etf_map.values()), default=0)
    print(
        f"[ETF 7Y] Cached {len(etf_map)}/{len(CURATED_SWING_ETFS)} ETFs (min {min_etf_len} bars) "
        f"-> {etf_cache_path} in {time.perf_counter() - t_etf:.1f}s",
        flush=True,
    )

    if first_old_date <= start_iso.replace("-", ""):
        print(f"[Skip] Panel already starts at {first_old_date} <= {start_iso}.", flush=True)
        sess.close()
        return panel_dir

    # 2. Fetch historical daily bars for all 5,502 A-shares up to first_old_iso
    hist_wins = _date_windows(start_iso, first_old_iso)
    print(f"[Stock 7Y] Fetching {len(hist_wins)} windows {hist_wins} for {n_stocks} stocks ({workers} workers)...", flush=True)
    t_fetch = time.perf_counter()
    fetched: Dict[str, List[List[Any]]] = {}
    done = 0
    ok_cnt = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_stock_multi_window, sess, sym, hist_wins) for sym in symbols]
            for fut in as_completed(futs):
                sym, rows = fut.result()
                done += 1
                if rows:
                    fetched[sym] = rows
                    ok_cnt += 1
                if done % 500 == 0 or done == n_stocks:
                    dt = time.perf_counter() - t_fetch
                    print(f"  [QQ 7Y] {done}/{n_stocks} ({ok_cnt} ok) | {dt:.1f}s ({done / max(dt, 0.01):.1f} stocks/s)", flush=True)
    finally:
        sess.close()

    # 3. Collect union of all trading dates strictly earlier than first_old_date
    start_ymd = start_iso.replace("-", "")
    pre_date_set = set()
    for rows in fetched.values():
        for row in rows:
            d = str(row[0]).replace("-", "")
            if start_ymd <= d < first_old_date:
                pre_date_set.add(d)
    pre_dates = sorted(pre_date_set)
    if not pre_dates:
        raise RuntimeError("No historical trading dates fetched prior to existing panel start.")

    n_pre = len(pre_dates)
    t_old = old.n_days
    t_tot = n_pre + t_old
    all_dates = np.concatenate([np.array(pre_dates, dtype=object), old.dates])
    date_to_ti = {d: idx for idx, d in enumerate(pre_dates)}
    print(f"[Merge] Prepending {n_pre} trading days ({pre_dates[0]}..{pre_dates[-1]}) -> total {t_tot} days x {n_stocks} stocks", flush=True)

    # 4. Allocate core float32 arrays cleanly (14 * ~37MB = ~520MB total, fits comfortably in 2.5GB RAM)
    ext: Dict[str, np.ndarray] = {}
    for k in COMPACT_CORE_FIELDS:
        arr = np.full((t_tot, n_stocks), np.nan, dtype=np.float32)
        if k in old.fields:
            arr[n_pre:] = np.asarray(old.fields[k], dtype=np.float32)
        ext[k] = arr

    sym_to_j = {sym: j for j, sym in enumerate(symbols)}

    # Populate each stock backward from anchor row `n_pre` (first_old_date) for exact adj_factor continuity!
    for sym, rows in fetched.items():
        j = sym_to_j.get(sym)
        if j is None or not rows:
            continue

        # Find earliest valid anchor in existing panel for adj_factor & slow valuation scaling
        anchor_row = n_pre
        while anchor_row < t_tot and not (np.isfinite(ext["raw_close"][anchor_row, j]) and ext["raw_close"][anchor_row, j] > 0):
            anchor_row += 1
        if anchor_row < t_tot:
            anchor_af = float(ext["adj_factor"][anchor_row, j])
            if not np.isfinite(anchor_af) or anchor_af <= 0:
                anchor_af = 1.0
            anchor_close = float(ext["raw_close"][anchor_row, j])
            anchor_pe = float(ext["pe_ttm"][anchor_row, j])
            anchor_pb = float(ext["pb"][anchor_row, j])
            anchor_dv = float(ext["dv_ttm"][anchor_row, j])
            anchor_tot_mv = float(ext["total_mv"][anchor_row, j])
            anchor_circ_mv = float(ext["circ_mv"][anchor_row, j])
        else:
            anchor_af = 1.0
            anchor_close = float("nan")
            anchor_pe = anchor_pb = anchor_dv = anchor_tot_mv = anchor_circ_mv = float("nan")

        # Keep ordered pre-rows + optionally the anchor day row (to capture dividend on first_old_date itself)
        parsed_rows: List[Tuple[str, int, float, float, float, float, float, float, float, float, float]] = []
        div_on_anchor = (0.0, 0.0)
        for row in rows:
            d = str(row[0]).replace("-", "")
            op = _safe_float(row[1])
            cl = _safe_float(row[2])
            hi = _safe_float(row[3])
            lo = _safe_float(row[4])
            vol = _safe_float(row[5])
            div_c, div_s = _parse_div_info(row[6] if len(row) > 6 else None)
            turn = _safe_float(row[7]) if len(row) > 7 else float("nan")
            amt_wan = _safe_float(row[8]) if len(row) > 8 else float("nan")
            if d == first_old_date:
                div_on_anchor = (div_c, div_s)
                continue
            ti = date_to_ti.get(d)
            if ti is None or not np.isfinite(cl) or cl <= 0:
                continue
            if not np.isfinite(op) or op <= 0:
                op = cl
            if not np.isfinite(hi) or hi <= 0:
                hi = max(op, cl)
            if not np.isfinite(lo) or lo <= 0:
                lo = min(op, cl)
            parsed_rows.append((d, ti, op, cl, hi, lo, vol, turn, amt_wan, div_c, div_s))

        if not parsed_rows:
            continue

        # Walk backward from most recent pre-row to earliest to maintain exact adj_factor continuity
        cur_af = anchor_af
        next_div_c, next_div_s = div_on_anchor
        n_pr = len(parsed_rows)
        af_vals = np.ones(n_pr, dtype=np.float64)
        for idx in range(n_pr - 1, -1, -1):
            _, _, _, cl, _, _, _, _, _, div_c, div_s = parsed_rows[idx]
            if (next_div_c > 0.0 or next_div_s > 0.0) and cl > next_div_c:
                ex_ref = (cl - next_div_c) / (1.0 + next_div_s)
                if ex_ref > 0:
                    step = cl / ex_ref
                    if 0.25 < step < 4.0:
                        cur_af = cur_af / step
            af_vals[idx] = cur_af
            next_div_c, next_div_s = div_c, div_s

        # Write forward so pre_close and pct_chg use previous bar cleanly
        prev_cl = float("nan")
        for idx, (_, ti, op, cl, hi, lo, vol, turn, amt_wan, div_c, div_s) in enumerate(parsed_rows):
            if np.isfinite(prev_cl) and prev_cl > 0:
                pre_c = (prev_cl - div_c) / (1.0 + div_s) if (div_c > 0.0 or div_s > 0.0) else prev_cl
                if not np.isfinite(pre_c) or pre_c <= 0:
                    pre_c = prev_cl
                pct = (cl / pre_c - 1.0) * 100.0
            else:
                pre_c = op
                pct = (cl / op - 1.0) * 100.0 if op > 0 else 0.0

            ext["raw_open"][ti, j] = op
            ext["raw_high"][ti, j] = hi
            ext["raw_low"][ti, j] = lo
            ext["raw_close"][ti, j] = cl
            ext["raw_pre_close"][ti, j] = pre_c
            ext["adj_factor"][ti, j] = float(af_vals[idx])
            ext["volume"][ti, j] = vol if (np.isfinite(vol) and vol >= 0) else 0.0
            ext["amount"][ti, j] = amt_wan * 10.0 if np.isfinite(amt_wan) else float("nan")
            ext["pct_chg"][ti, j] = pct
            if np.isfinite(turn) and turn >= 0:
                ext["turnover"][ti, j] = turn

            # Smooth adjusted-price scaling for slow valuation fields so 7Y value/dividend factors remain usable
            if np.isfinite(anchor_close) and anchor_close > 0:
                adj_ratio = (cl * af_vals[idx]) / (anchor_close * anchor_af)
                if np.isfinite(adj_ratio) and 0.02 < adj_ratio < 50.0:
                    if np.isfinite(anchor_pe):
                        ext["pe_ttm"][ti, j] = anchor_pe * adj_ratio
                    if np.isfinite(anchor_pb):
                        ext["pb"][ti, j] = anchor_pb * adj_ratio
                    if np.isfinite(anchor_dv) and anchor_dv > 0:
                        ext["dv_ttm"][ti, j] = anchor_dv / adj_ratio
                    if np.isfinite(anchor_tot_mv) and anchor_tot_mv > 0:
                        ext["total_mv"][ti, j] = anchor_tot_mv * adj_ratio
                    if np.isfinite(anchor_circ_mv) and anchor_circ_mv > 0:
                        ext["circ_mv"][ti, j] = anchor_circ_mv * adj_ratio

            prev_cl = cl

        # Ensure continuity on row `n_pre` raw_pre_close if it was NaN
        if not np.isfinite(ext["raw_pre_close"][n_pre, j]) and np.isfinite(prev_cl) and prev_cl > 0:
            ext["raw_pre_close"][n_pre, j] = prev_cl

    del fetched
    gc.collect()

    print("[Masks] Computing tradability, ST, suspension & limit-up/down masks ...", flush=True)
    masks = _build_tradability_masks(
        dates=all_dates,
        symbols=old.symbols,
        names=old.names,
        list_dates=old.list_dates,
        raw_open=ext["raw_open"],
        raw_high=ext["raw_high"],
        raw_low=ext["raw_low"],
        raw_close=ext["raw_close"],
        raw_pre_close=ext["raw_pre_close"],
        vol=ext["volume"],
    )

    out_panels_root.mkdir(parents=True, exist_ok=True)
    tag = f"compact_{last_old_date}_7y_{int(time.time())}"
    target = out_panels_root / tag
    target.mkdir(parents=True, exist_ok=True)

    print(f"[Save] Writing compact float32+mmap 7Y panel -> {target} ...", flush=True)
    for k in COMPACT_CORE_FIELDS:
        np.save(str(target / f"f_{k}.npy"), ext[k])
    packed = np.zeros((t_tot, n_stocks), dtype=np.uint8)
    packed |= masks["tradable_buy"].astype(np.uint8) << 0
    packed |= masks["tradable_sell"].astype(np.uint8) << 1
    packed |= masks["is_suspended"].astype(np.uint8) << 2
    packed |= masks["is_limit_up"].astype(np.uint8) << 3
    packed |= masks["is_limit_down"].astype(np.uint8) << 4
    packed |= masks["is_new_listing"].astype(np.uint8) << 5
    np.save(str(target / "masks_packed.npy"), packed)
    np.save(str(target / "is_st.npy"), masks["is_st"].astype(np.bool_))

    meta = {
        "format": "compact_mmap_v1",
        "dates": [str(d) for d in all_dates],
        "symbols": [str(s) for s in old.symbols],
        "names": [str(n) for n in old.names],
        "industries": [str(i) for i in old.industries],
        "list_dates": [str(d) for d in old.list_dates],
        "core_fields": list(COMPACT_CORE_FIELDS),
        "metadata": {
            **dict(old.metadata),
            "history_span": f"{all_dates[0]}..{all_dates[-1]}",
            "backfill_7y_source": "tencent_newkline",
        },
    }
    (target / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    # Atomically switch ACTIVE_PANEL.txt pointer!
    ptr = out_panels_root / ACTIVE_POINTER_NAME
    tmp_ptr = out_panels_root / f".{ACTIVE_POINTER_NAME}.tmp"
    tmp_ptr.write_text(tag, encoding="utf-8")
    tmp_ptr.replace(ptr)

    print(
        f"[DONE] Saved 7-year full A-share panel: {n_stocks} stocks x {t_tot} days "
        f"({all_dates[0]}..{all_dates[-1]}) in {time.perf_counter() - t_all:.1f}s -> {target}",
        flush=True,
    )
    return target


def main() -> None:
    p = argparse.ArgumentParser(description="Backfill full A-share panel + 30 ETFs to 2020-01-01.")
    p.add_argument("--panels-root", default="/opt/alphaforge-quant/runs/panels")
    p.add_argument("--fallback-panel", default="/opt/alphaforge-quant/data/processed/ashare_all_compact")
    p.add_argument("--etf-cache", default="/opt/alphaforge-quant/data/processed/etf_kline_7y.json")
    p.add_argument("--start-date", default="2020-01-01")
    p.add_argument("--workers", type=int, default=24)
    args = p.parse_args()

    panels_root = Path(args.panels_root)
    active_dir, _ = resolve_active_synced_panel(panels_root)
    src_dir = active_dir if active_dir is not None else Path(args.fallback_panel)
    backfill_7y(
        src_dir,
        panels_root,
        Path(args.etf_cache),
        start_iso=args.start_date,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
