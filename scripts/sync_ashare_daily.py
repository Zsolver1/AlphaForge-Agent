"""Compact float32+mmap full A-share exporter & free daily incremental sync (AkShare 1-shot + hot reload).

Usage examples:
  # 1) Export ALL 5,500+ A-shares from local SQLite into ultra-low-RAM compact mmap directory (~30-60 MB RAM)
  python scripts/sync_ashare_daily.py --export-from-db data/raw/a_share_daily.db --out-dir data/processed/ashare_all_compact --days 320

  # 2) Convert an existing .npz snapshot into compact mmap format
  python scripts/sync_ashare_daily.py --from-npz data/processed/ashare_top500.npz --out-dir data/processed/ashare_compact --days 320

  # 3) Free daily post-close incremental sync (1 request via AkShare for all 5,300+ stocks, ~3s) + optional live reload
  python scripts/sync_ashare_daily.py --sync-today --panel-dir data/processed/ashare_all_compact --reload-url http://127.0.0.1:8000/api/v1/market/reload
"""

from __future__ import annotations

import argparse
import os
import shutil
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict

import numpy as np

from alphaforge.sandbox.panel import (
    COMPACT_CORE_FIELDS,
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    load_panel_compact,
    load_panel_from_sqlite,
    load_panel_npz,
    normalize_ts_code,
    save_panel_compact,
)

CN_TZ = timezone(timedelta(hours=8))


def _dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024)


def export_from_db(db_path: Path, out_dir: Path, *, max_days: int = 320, top_n: int = 0) -> Path:
    panel = load_panel_from_sqlite(db_path, top_n_liquid=top_n if top_n > 0 else None)
    saved = save_panel_compact(panel, out_dir, max_days=max_days)
    print(
        f"Exported compact mmap panel -> {saved} "
        f"({panel.n_stocks} stocks, {min(panel.n_days, max_days) if max_days > 0 else panel.n_days} days, "
        f"disk {_dir_size_mb(saved):.1f} MB)"
    )
    return saved


def convert_from_npz(npz_path: Path, out_dir: Path, *, max_days: int = 320) -> Path:
    panel = load_panel_npz(npz_path)
    saved = save_panel_compact(panel, out_dir, max_days=max_days)
    print(
        f"Converted compact mmap panel -> {saved} "
        f"({panel.n_stocks} stocks, {min(panel.n_days, max_days) if max_days > 0 else panel.n_days} days, "
        f"disk {_dir_size_mb(saved):.1f} MB)"
    )
    return saved


def sync_today_via_akshare(panel_dir: Path, *, trade_date: str = "", max_days: int = 320) -> Path:
    """Append today's full A-share market snapshot in one free AkShare HTTP call (~3s)."""
    try:
        import akshare as ak
    except ImportError as exc:
        raise ImportError("请先安装免费行情依赖：pip install -e '.[data]'") from exc

    old = load_panel_compact(panel_dir)
    today_str = (trade_date or datetime.now(CN_TZ).strftime("%Y%m%d")).replace("-", "")
    if today_str <= str(old.dates[-1]):
        print(f"Panel already up to date ({old.dates[-1]} >= {today_str}). Nothing to append.")
        return panel_dir

    spot = ak.stock_zh_a_spot_em()
    if spot is None or spot.empty:
        raise RuntimeError("AkShare 返回空行情表，请稍后重试（建议交易日 15:10 后执行）。")

    sym_to_idx = {str(s): i for i, s in enumerate(old.symbols)}
    t_old, n = old.n_days, old.n_stocks
    t_new = t_old + 1
    new_dates = np.concatenate([old.dates, np.array([today_str], dtype=object)])

    ext: Dict[str, np.ndarray] = {}
    for k in COMPACT_CORE_FIELDS:
        arr = np.full((t_new, n), np.nan, dtype=np.float32)
        if k in old.fields:
            arr[:t_old] = np.asarray(old.fields[k], dtype=np.float32)
        ext[k] = arr

    def _num(val: object) -> float:
        try:
            f = float(val)  # type: ignore[arg-type]
            return f if np.isfinite(f) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    matched = 0
    for row in spot.to_dict(orient="records"):
        code = normalize_ts_code(str(row.get("代码", "")))
        j = sym_to_idx.get(code)
        if j is None:
            continue
        close_v = _num(row.get("最新价"))
        pre_v = _num(row.get("昨收"))
        if not np.isfinite(close_v) or close_v <= 0:
            continue

        prev_close = float(ext["raw_close"][t_old - 1, j])
        cur_af = float(ext["adj_factor"][t_old - 1, j])
        if not np.isfinite(cur_af) or cur_af <= 0:
            cur_af = 1.0
        if np.isfinite(prev_close) and prev_close > 0 and np.isfinite(pre_v) and pre_v > 0:
            ratio = prev_close / pre_v
            if abs(ratio - 1.0) > 1e-3 and 0.25 < ratio < 4.0:
                cur_af *= ratio

        ext["raw_open"][t_old, j] = _num(row.get("今开"))
        ext["raw_high"][t_old, j] = _num(row.get("最高"))
        ext["raw_low"][t_old, j] = _num(row.get("最低"))
        ext["raw_close"][t_old, j] = close_v
        ext["raw_pre_close"][t_old, j] = pre_v
        ext["adj_factor"][t_old, j] = cur_af
        ext["volume"][t_old, j] = _num(row.get("成交量"))
        amt_rmb = _num(row.get("成交额"))
        ext["amount"][t_old, j] = amt_rmb / 1000.0 if np.isfinite(amt_rmb) else float("nan")
        ext["pct_chg"][t_old, j] = _num(row.get("涨跌幅"))
        ext["turnover"][t_old, j] = _num(row.get("换手率"))
        ext["pe_ttm"][t_old, j] = _num(row.get("市盈率-动态"))
        ext["pb"][t_old, j] = _num(row.get("市净率"))
        tot_mv = _num(row.get("总市值"))
        circ_mv = _num(row.get("流通市值"))
        ext["total_mv"][t_old, j] = tot_mv / 10000.0 if np.isfinite(tot_mv) else float("nan")
        ext["circ_mv"][t_old, j] = circ_mv / 10000.0 if np.isfinite(circ_mv) else float("nan")

        last_dv = float(ext["dv_ttm"][t_old - 1, j])
        if np.isfinite(last_dv) and np.isfinite(prev_close) and prev_close > 0:
            ext["dv_ttm"][t_old, j] = last_dv * (prev_close / close_v)
        matched += 1

    if matched < max(5, int(n * 0.1)):
        raise RuntimeError(f"今日仅匹配到 {matched}/{n} 只股票，放弃写入以防污染面板。")

    ext["open"] = ext["raw_open"] * ext["adj_factor"]
    ext["high"] = ext["raw_high"] * ext["adj_factor"]
    ext["low"] = ext["raw_low"] * ext["adj_factor"]
    ext["close"] = ext["raw_close"] * ext["adj_factor"]
    _compute_derived_fields(ext)

    masks = _build_tradability_masks(
        dates=new_dates,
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
    updated = MarketPanel(
        dates=new_dates,
        symbols=old.symbols,
        names=old.names,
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
        metadata={**dict(old.metadata), "last_sync": today_str, "sync_source": "akshare_spot_em"},
    )

    tmp_dir = panel_dir.parent / f".{panel_dir.name}_staging"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    save_panel_compact(updated, tmp_dir, max_days=max_days)

    backup_dir = panel_dir.parent / f".{panel_dir.name}_prev"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    if panel_dir.exists():
        panel_dir.rename(backup_dir)
    tmp_dir.rename(panel_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    print(f"Synced {today_str} ({matched}/{n} stocks updated) -> {panel_dir} ({_dir_size_mb(panel_dir):.1f} MB)")
    return panel_dir


def trigger_reload(url: str, token: str) -> None:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=b"{}", headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        print(f"Hot reload response ({resp.status}): {resp.read(512).decode('utf-8', errors='replace')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact mmap A-share panel and sync latest daily close.")
    parser.add_argument("--export-from-db", default="", help="Export full A-share SQLite DB into compact mmap dir")
    parser.add_argument("--from-npz", default="", help="Convert .npz panel into compact mmap dir")
    parser.add_argument("--sync-today", action="store_true", help="Append today's full A-share close via AkShare")
    parser.add_argument("--panel-dir", "--out-dir", dest="out_dir", default="data/processed/ashare_all_compact")
    parser.add_argument("--days", type=int, default=320, help="Keep latest N trading days to minimize RAM/disk")
    parser.add_argument("--top-n", type=int, default=0, help="Optional liquidity cap (0 = all A-shares)")
    parser.add_argument("--trade-date", default="", help="Optional override YYYYMMDD for --sync-today")
    parser.add_argument("--reload-url", default="", help="Optional POST /api/v1/market/reload URL")
    parser.add_argument("--api-token", default=os.getenv("ALPHAFORGE_API_TOKEN", ""))
    args = parser.parse_args()

    out = Path(args.out_dir)
    if args.export_from_db:
        export_from_db(Path(args.export_from_db), out, max_days=args.days, top_n=args.top_n)
    elif args.from_npz:
        convert_from_npz(Path(args.from_npz), out, max_days=args.days)
    elif args.sync_today:
        sync_today_via_akshare(out, trade_date=args.trade_date, max_days=args.days)
    else:
        parser.error("Specify one of --export-from-db, --from-npz, or --sync-today.")

    if args.reload_url:
        trigger_reload(args.reload_url, args.api_token)


if __name__ == "__main__":
    main()
