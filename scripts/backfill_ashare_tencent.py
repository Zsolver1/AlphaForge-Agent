"""Fast, zero-blacklist historical daily K-line backfill for all 5,502 A-shares via Tencent Finance.

Fills any missing trading-day gap (e.g., 2026-04-14 .. 2026-12-29) across SH, SZ, and BJ stocks
using Tencent's `newkline` API (with HTTP Keep-Alive pooling) + `qt.gtimg.cn` latest valuation anchor.

Features:
- Exact daily OHLCV, volume (手), amount (千元), turnover (%) across SH / SZ / BJ
- Exact ex-dividend & bonus-share adjustment factor continuity (`fh_sh`, `zz_sh`, `sg_sh`)
- Smooth fundamental denominator interpolation between historical snapshot & live Tencent PE/PB/MV
- Atomic staging save into compact float32+mmap format (`data/processed/ashare_all_compact`)

Usage:
    python scripts/backfill_ashare_tencent.py --panel-dir data/processed/ashare_all_compact --max-days 260
"""

from __future__ import annotations

import argparse
import pickle
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from alphaforge.sandbox.panel import (  # noqa: E402
    COMPACT_CORE_FIELDS,
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    load_panel_compact,
    save_panel_compact,
)
from alphaforge.web.live_sync import (  # noqa: E402
    fetch_tencent_batch_quotes,
    ts_code_to_tencent,
)

CN_TZ = timezone(timedelta(hours=8))
NEWKLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newkline/newkline"


def _safe_float(val: Any) -> float:
    try:
        if val is None or val == "":
            return float("nan")
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _build_session(pool_size: int) -> requests.Session:
    sess = requests.Session()
    sess.trust_env = False  # Bypass local VPN proxy for blazing direct China CDN speed
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=0)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    sess.headers.update(
        {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Referer": "https://gu.qq.com/",
        }
    )
    return sess


def _fetch_stock_kline(
    sess: requests.Session,
    ts_code: str,
    start_iso: str,
    end_iso: str,
    limit: int,
) -> Tuple[str, List[List[Any]]]:
    qcode = ts_code_to_tencent(ts_code)
    if not qcode:
        return ts_code, []
    url = f"{NEWKLINE_URL}?param={qcode},day,{start_iso},{end_iso},{limit}"
    for attempt in range(3):
        try:
            r = sess.get(url, timeout=10)
            if r.status_code == 200:
                data = r.json()
                inner = (data.get("data") or {}).get(qcode) or {}
                rows = inner.get("day") or []
                if isinstance(rows, list):
                    return ts_code, rows
        except Exception:
            pass
        if attempt < 2:
            time.sleep(0.25 * (attempt + 1))
    return ts_code, []


def _parse_div_info(div_obj: Any) -> Tuple[float, float]:
    """Return (cash_div_per_share, bonus_shares_per_share) from Tencent dividend dict."""
    if not isinstance(div_obj, dict) or not div_obj:
        return 0.0, 0.0
    fh = _safe_float(div_obj.get("fh_sh"))
    sg = _safe_float(div_obj.get("sg_sh"))
    zz = _safe_float(div_obj.get("zz_sh"))
    cash = fh / 10.0 if np.isfinite(fh) and fh > 0 else 0.0
    shares = ((sg if np.isfinite(sg) and sg > 0 else 0.0) + (zz if np.isfinite(zz) and zz > 0 else 0.0)) / 10.0
    return cash, shares


def backfill_compact_panel(
    panel_dir: Path,
    *,
    out_dir: Optional[Path] = None,
    end_iso: str = "",
    max_days: int = 260,
    workers: int = 28,
    cache_pkl: Optional[Path] = None,
) -> Path:
    target_dir = out_dir or panel_dir
    old = load_panel_compact(panel_dir)
    # Materialize mmap arrays into RAM so replacing `panel_dir` works cleanly on Windows
    old.fields = {k: np.array(v, copy=True) for k, v in old.fields.items()}
    last_old_date = str(old.dates[-1])
    start_iso = f"{last_old_date[:4]}-{last_old_date[4:6]}-{last_old_date[6:8]}"
    end_date_iso = end_iso or (datetime.now(CN_TZ) + timedelta(days=1)).strftime("%Y-%m-%d")
    symbols = [str(s) for s in old.symbols]
    n_stocks = len(symbols)

    # Estimate trading days needed (+ buffer)
    t_span = max(30, min(640, int((datetime.strptime(end_date_iso, "%Y-%m-%d") - datetime.strptime(start_iso, "%Y-%m-%d")).days * 0.85) + 40))

    fetched: Dict[str, List[List[Any]]] = {}
    if cache_pkl is not None and cache_pkl.is_file():
        with cache_pkl.open("rb") as f:
            fetched = pickle.load(f)
        print(f"[Cache] Loaded {len(fetched)} stocks from {cache_pkl}", flush=True)
    else:
        t0 = time.perf_counter()
        sess = _build_session(pool_size=max(32, workers + 8))
        done = 0
        ok_cnt = 0
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_fetch_stock_kline, sess, sym, start_iso, end_date_iso, t_span) for sym in symbols]
                for fut in as_completed(futs):
                    sym, rows = fut.result()
                    done += 1
                    if rows:
                        fetched[sym] = rows
                        ok_cnt += 1
                    if done % 500 == 0 or done == n_stocks:
                        dt = time.perf_counter() - t0
                        rate = done / max(dt, 0.01)
                        print(f"[QQ K-Line] {done}/{n_stocks} ({ok_cnt} ok) | {dt:.1f}s ({rate:.1f} stocks/s)", flush=True)
        finally:
            sess.close()
        if cache_pkl is not None:
            cache_pkl.parent.mkdir(parents=True, exist_ok=True)
            with cache_pkl.open("wb") as f:
                pickle.dump(fetched, f)

    print("[QQ Spot] Fetching exact latest valuations (PE-TTM, PB, MV, names) for all stocks ...", flush=True)
    t_spot = time.perf_counter()
    spot_quotes = fetch_tencent_batch_quotes(symbols, batch_size=80, max_workers=12)
    print(f"[QQ Spot] Matched {len(spot_quotes)}/{n_stocks} stocks in {time.perf_counter() - t_spot:.2f}s", flush=True)

    # Collect sorted union of all new trading dates > last_old_date
    new_date_set = set()
    for rows in fetched.values():
        for row in rows:
            if len(row) >= 6:
                d = str(row[0]).replace("-", "")
                if len(d) == 8 and d.isdigit() and d > last_old_date:
                    new_date_set.add(d)
    new_dates = sorted(new_date_set)
    if not new_dates:
        print(f"No new trading dates after {last_old_date}. Nothing to extend.", flush=True)
        return target_dir

    print(
        f"[Merge] Extending {old.n_days} days ({old.dates[0]}..{last_old_date}) + "
        f"{len(new_dates)} new trading days ({new_dates[0]}..{new_dates[-1]})",
        flush=True,
    )

    t_old = old.n_days
    n_new = len(new_dates)
    t_tot = t_old + n_new
    all_dates = np.concatenate([old.dates, np.array(new_dates, dtype=object)])
    new_names = np.array([str(x) for x in old.names], dtype=object)
    date_to_ti = {d: t_old + k for k, d in enumerate(new_dates)}

    ext: Dict[str, np.ndarray] = {}
    for k in COMPACT_CORE_FIELDS:
        arr = np.full((t_tot, n_stocks), np.nan, dtype=np.float32)
        if k in old.fields:
            arr[:t_old] = np.asarray(old.fields[k], dtype=np.float32)
        ext[k] = arr

    updated_stocks = 0
    for j, sym in enumerate(symbols):
        rows = fetched.get(sym)
        q_end = spot_quotes.get(sym)
        if q_end and q_end.get("name"):
            new_names[j] = str(q_end["name"])
        if not rows:
            continue

        # Baseline fundamentals at t_old - 1
        old_close = float(ext["raw_close"][t_old - 1, j])
        old_af = float(ext["adj_factor"][t_old - 1, j])
        if not np.isfinite(old_af) or old_af <= 0:
            old_af = 1.0
        old_pe = float(ext["pe_ttm"][t_old - 1, j])
        old_pb = float(ext["pb"][t_old - 1, j])
        old_tot = float(ext["total_mv"][t_old - 1, j])
        old_circ = float(ext["circ_mv"][t_old - 1, j])
        old_dv = float(ext["dv_ttm"][t_old - 1, j])

        # Slow-moving per-share denominators at start (t_old - 1)
        eps0 = (old_close / old_pe) if (np.isfinite(old_close) and old_close > 0 and np.isfinite(old_pe) and abs(old_pe) > 1e-4) else float("nan")
        bvps0 = (old_close / old_pb) if (np.isfinite(old_close) and old_close > 0 and np.isfinite(old_pb) and old_pb > 1e-4) else float("nan")
        sh_tot0 = (old_tot / old_close) if (np.isfinite(old_tot) and old_tot > 0 and np.isfinite(old_close) and old_close > 0) else float("nan")
        sh_circ0 = (old_circ / old_close) if (np.isfinite(old_circ) and old_circ > 0 and np.isfinite(old_close) and old_close > 0) else float("nan")
        dps0 = (old_close * old_dv / 100.0) if (np.isfinite(old_dv) and old_dv >= 0 and np.isfinite(old_close) and old_close > 0) else float("nan")

        # Endpoint denominators from live Tencent spot quote
        end_close = float(q_end["raw_close"]) if q_end else float("nan")
        end_pe = float(q_end["pe_ttm"]) if q_end else float("nan")
        end_pb = float(q_end["pb"]) if q_end else float("nan")
        end_tot = float(q_end["total_mv"]) if q_end else float("nan")
        end_circ = float(q_end["circ_mv"]) if q_end else float("nan")

        eps1 = (end_close / end_pe) if (np.isfinite(end_close) and end_close > 0 and np.isfinite(end_pe) and abs(end_pe) > 1e-4) else eps0
        bvps1 = (end_close / end_pb) if (np.isfinite(end_close) and end_close > 0 and np.isfinite(end_pb) and end_pb > 1e-4) else bvps0
        sh_tot1 = (end_tot / end_close) if (np.isfinite(end_tot) and end_tot > 0 and np.isfinite(end_close) and end_close > 0) else sh_tot0
        sh_circ1 = (end_circ / end_close) if (np.isfinite(end_circ) and end_circ > 0 and np.isfinite(end_close) and end_close > 0) else sh_circ0

        # Track cumulative cash dividends paid during backfill window for realistic DV_TTM
        div_cash_sum = 0.0
        for row in rows:
            if len(row) >= 7:
                d_str = str(row[0]).replace("-", "")
                if d_str > last_old_date:
                    c_div, _ = _parse_div_info(row[6])
                    div_cash_sum += c_div
        dps1 = max(div_cash_sum, dps0 if np.isfinite(dps0) else 0.0) if (div_cash_sum > 0 or np.isfinite(dps0)) else float("nan")

        prev_close = old_close
        cur_af = old_af
        matched_days = 0

        for row in rows:
            if len(row) < 6:
                continue
            d_str = str(row[0]).replace("-", "")
            c_v = _safe_float(row[2])
            if d_str <= last_old_date:
                if np.isfinite(c_v) and c_v > 0:
                    prev_close = c_v
                continue
            ti = date_to_ti.get(d_str)
            if ti is None or not np.isfinite(c_v) or c_v <= 0:
                continue

            o_v = _safe_float(row[1])
            h_v = _safe_float(row[3])
            lo_v = _safe_float(row[4])
            vol_v = _safe_float(row[5])
            div_obj = row[6] if len(row) > 6 else None
            turn_v = _safe_float(row[7]) if len(row) > 7 else float("nan")
            amt_wan = _safe_float(row[8]) if len(row) > 8 else float("nan")

            # Exact ex-dividend / split adjustment
            cash_div, bonus_sh = _parse_div_info(div_obj)
            if np.isfinite(prev_close) and prev_close > 0:
                if cash_div > 0 or bonus_sh > 0:
                    ex_pre = max(0.01, (prev_close - cash_div) / (1.0 + bonus_sh))
                    ratio = prev_close / ex_pre
                    if 0.25 < ratio < 4.0:
                        cur_af *= ratio
                    pre_v = ex_pre
                else:
                    pre_v = prev_close
            else:
                pre_v = o_v if (np.isfinite(o_v) and o_v > 0) else c_v

            pct_v = ((c_v / pre_v) - 1.0) * 100.0 if (np.isfinite(pre_v) and pre_v > 0) else float("nan")
            ext["raw_open"][ti, j] = o_v if (np.isfinite(o_v) and o_v > 0) else c_v
            ext["raw_high"][ti, j] = h_v if (np.isfinite(h_v) and h_v > 0) else c_v
            ext["raw_low"][ti, j] = lo_v if (np.isfinite(lo_v) and lo_v > 0) else c_v
            ext["raw_close"][ti, j] = c_v
            ext["raw_pre_close"][ti, j] = pre_v
            ext["adj_factor"][ti, j] = cur_af
            ext["volume"][ti, j] = vol_v if (np.isfinite(vol_v) and vol_v >= 0) else 0.0
            ext["amount"][ti, j] = amt_wan * 10.0 if np.isfinite(amt_wan) else float("nan")
            ext["pct_chg"][ti, j] = pct_v
            ext["turnover"][ti, j] = turn_v

            # Smoothly interpolate slow-moving fundamental denominators between start and live spot
            alpha = (ti - t_old + 1) / float(n_new)
            if np.isfinite(eps0) and np.isfinite(eps1):
                eps_t = eps0 * (1.0 - alpha) + eps1 * alpha
            else:
                eps_t = eps1 if np.isfinite(eps1) else eps0
            if np.isfinite(eps_t) and abs(eps_t) > 1e-5:
                ext["pe_ttm"][ti, j] = c_v / eps_t

            if np.isfinite(bvps0) and np.isfinite(bvps1):
                bvps_t = bvps0 * (1.0 - alpha) + bvps1 * alpha
            else:
                bvps_t = bvps1 if np.isfinite(bvps1) else bvps0
            if np.isfinite(bvps_t) and bvps_t > 1e-5:
                ext["pb"][ti, j] = c_v / bvps_t

            if np.isfinite(sh_tot0) and np.isfinite(sh_tot1):
                sh_t = sh_tot0 * (1.0 - alpha) + sh_tot1 * alpha
            else:
                sh_t = sh_tot1 if np.isfinite(sh_tot1) else sh_tot0
            if np.isfinite(sh_t) and sh_t > 0:
                ext["total_mv"][ti, j] = c_v * sh_t

            if np.isfinite(sh_circ0) and np.isfinite(sh_circ1):
                sh_c = sh_circ0 * (1.0 - alpha) + sh_circ1 * alpha
            else:
                sh_c = sh_circ1 if np.isfinite(sh_circ1) else sh_circ0
            if np.isfinite(sh_c) and sh_c > 0:
                ext["circ_mv"][ti, j] = c_v * sh_c

            if np.isfinite(dps0) and np.isfinite(dps1):
                dps_t = dps0 * (1.0 - alpha) + dps1 * alpha
            else:
                dps_t = dps1 if np.isfinite(dps1) else dps0
            if np.isfinite(dps_t) and dps_t >= 0 and c_v > 0:
                ext["dv_ttm"][ti, j] = (dps_t / c_v) * 100.0

            prev_close = c_v
            matched_days += 1

        # Pin exact live Tencent spot values on the very last day if dates match
        if q_end and str(q_end.get("trade_date") or "") == new_dates[-1]:
            last_ti = t_tot - 1
            for fld in ("pe_ttm", "pb", "total_mv", "circ_mv", "turnover", "pct_chg"):
                v = float(q_end.get(fld, float("nan")))
                if np.isfinite(v):
                    ext[fld][last_ti, j] = v
        if matched_days > 0:
            updated_stocks += 1

    print(f"[Merge] Updated historical K-lines for {updated_stocks}/{n_stocks} stocks.", flush=True)

    ext["open"] = ext["raw_open"] * ext["adj_factor"]
    ext["high"] = ext["raw_high"] * ext["adj_factor"]
    ext["low"] = ext["raw_low"] * ext["adj_factor"]
    ext["close"] = ext["raw_close"] * ext["adj_factor"]
    _compute_derived_fields(ext)

    masks = _build_tradability_masks(
        dates=all_dates,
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
        dates=all_dates,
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
            "last_sync": str(all_dates[-1]),
            "sync_source": "tencent_newkline_backfill",
            "backfill_ts": datetime.now(CN_TZ).isoformat(),
        },
    )

    staging = target_dir.parent / f".{target_dir.name}_staging"
    backup = target_dir.parent / f".{target_dir.name}_prev"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    save_panel_compact(updated, staging, max_days=max_days)

    try:
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        if target_dir.exists():
            target_dir.rename(backup)
        staging.rename(target_dir)
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        final_dir = target_dir
    except PermissionError:
        print(
            f"[Warn] {target_dir} is locked by a running local server; saved ready-to-swap panel at {staging}",
            flush=True,
        )
        final_dir = staging

    size_mb = sum(p.stat().st_size for p in final_dir.rglob("*") if p.is_file()) / 1048576
    kept = min(updated.n_days, max_days) if max_days > 0 else updated.n_days
    print(
        f"[Done] Saved continuous compact panel -> {final_dir} "
        f"({updated.n_stocks} stocks, {kept} days up to {updated.dates[-1]}, {size_mb:.1f} MB)",
        flush=True,
    )
    return final_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill missing A-share daily K-lines via Tencent newkline API.")
    parser.add_argument("--panel-dir", default="data/processed/ashare_all_compact")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--end-date", default="")
    parser.add_argument("--max-days", type=int, default=260)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--cache-pkl", default="runs/.tencent_backfill_cache.pkl")
    args = parser.parse_args()
    backfill_compact_panel(
        Path(args.panel_dir),
        out_dir=Path(args.out_dir) if args.out_dir else None,
        end_iso=args.end_date,
        max_days=args.max_days,
        workers=args.workers,
        cache_pkl=Path(args.cache_pkl) if args.cache_pkl else None,
    )


if __name__ == "__main__":
    main()
