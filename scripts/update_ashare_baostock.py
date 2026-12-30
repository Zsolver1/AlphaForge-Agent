"""Incrementally extend an existing A-share MarketPanel (.npz or compact mmap dir) via free BaoStock + Tencent top-off."""

from __future__ import annotations

import argparse
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.panel import (
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    load_panel_compact,
    load_panel_npz,
    save_panel_compact,
    save_panel_npz,
)
from alphaforge.web.live_sync import build_updated_panel_from_quotes, fetch_tencent_batch_quotes


def _ts_to_bs(ts_code: str) -> str:
    code, exch = ts_code.split(".")
    return f"{exch.lower()}.{code}"


def _safe_float(val: str) -> float:
    if not val:
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def _fetch_chunk_worker(args: Tuple[List[str], str, str, int]) -> Dict[str, pd.DataFrame]:
    """Run in a dedicated subprocess so each worker holds its own BaoStock TCP session."""
    chunk, start_iso, end_date, worker_id = args
    import baostock as bs

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock worker {worker_id} login failed: {lg.error_msg}")

    out: Dict[str, pd.DataFrame] = {}
    t0 = time.perf_counter()
    try:
        for i, ts_code in enumerate(chunk, start=1):
            bs_code = _ts_to_bs(ts_code)
            if bs_code.startswith("bj."):
                continue
            rows: List[List[str]] = []
            fields_hdr: List[str] = []
            for attempt in range(2):
                try:
                    rs = bs.query_history_k_data_plus(
                        bs_code,
                        "date,open,high,low,close,preclose,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM,isST",
                        start_date=start_iso,
                        end_date=end_date,
                        frequency="d",
                        adjustflag="3",
                    )
                    if rs.error_code != "0":
                        raise RuntimeError(rs.error_msg)
                    fields_hdr = list(rs.fields)
                    rows = []
                    while rs.error_code == "0" and rs.next():
                        rows.append(rs.get_row_data())
                    break
                except Exception:
                    if attempt == 0:
                        try:
                            bs.logout()
                        except Exception:
                            pass
                        time.sleep(0.4)
                        bs.login()
            if rows:
                df = pd.DataFrame(rows, columns=fields_hdr)
                df["trade_date"] = df["date"].str.replace("-", "", regex=False)
                for col in (
                    "open",
                    "high",
                    "low",
                    "close",
                    "preclose",
                    "volume",
                    "amount",
                    "turn",
                    "pctChg",
                    "peTTM",
                    "pbMRQ",
                    "psTTM",
                ):
                    df[col] = df[col].map(_safe_float)
                out[ts_code] = df
            if i % 100 == 0 or i == len(chunk):
                print(
                    f"[BaoStock w{worker_id}] {i}/{len(chunk)} ({len(out)} ok) in {time.perf_counter() - t0:.1f}s",
                    flush=True,
                )
    finally:
        bs.logout()
    return out


def _split_chunks(items: Sequence[str], n_chunks: int) -> List[List[str]]:
    n_c = max(1, min(int(n_chunks), len(items)))
    return [list(items[i::n_c]) for i in range(n_c)]


def _load_any_panel(in_path: Path) -> MarketPanel:
    if in_path.is_dir() and (in_path / "meta.json").is_file():
        loaded = load_panel_compact(in_path)
        # Materialize mmap arrays into RAM so replacing `in_path` on Windows does not hit file locks
        loaded.fields = {k: np.array(v, copy=True) for k, v in loaded.fields.items()}
        return loaded
    return load_panel_npz(in_path)


def _save_any_panel(panel: MarketPanel, out_path: Path, *, max_days: int = 260) -> None:
    if out_path.suffix.lower() == ".npz":
        save_panel_npz(panel, out_path)
        return
    staging = out_path.parent / f".{out_path.name}_staging"
    backup = out_path.parent / f".{out_path.name}_prev"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    save_panel_compact(panel, staging, max_days=max_days)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)
    if out_path.exists():
        out_path.rename(backup)
    staging.rename(out_path)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def extend_panel_via_baostock(
    in_path: Path,
    out_path: Path,
    end_date: str,
    *,
    workers: int = 6,
    max_stocks: int = 0,
    max_days: int = 260,
    top_off_tencent: bool = False,
    cache_pkl: Optional[Path] = None,
) -> MarketPanel:
    old = _load_any_panel(in_path)
    last_old_date = str(old.dates[-1])
    last_iso = f"{last_old_date[:4]}-{last_old_date[4:6]}-{last_old_date[6:8]}"
    start_iso = (pd.Timestamp(last_iso) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")

    n_stocks = old.n_stocks if max_stocks <= 0 else min(old.n_stocks, max_stocks)
    symbols = [str(s) for s in old.symbols[:n_stocks]]

    fetched: Dict[str, pd.DataFrame] = {}
    if cache_pkl is not None and cache_pkl.exists():
        with cache_pkl.open("rb") as f:
            fetched = pickle.load(f)
        print(f"[BaoStock] Loaded {len(fetched)} cached stocks from {cache_pkl}", flush=True)
    else:
        t0 = time.perf_counter()
        chunks = _split_chunks(symbols, workers)
        if len(chunks) == 1:
            fetched = _fetch_chunk_worker((chunks[0], start_iso, end_date, 0))
        else:
            with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
                parts = list(
                    ex.map(
                        _fetch_chunk_worker,
                        [(c, start_iso, end_date, wid) for wid, c in enumerate(chunks)],
                    )
                )
            for part in parts:
                fetched.update(part)
        print(
            f"[BaoStock] Total fetched {len(fetched)}/{len(symbols)} stocks in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        if cache_pkl is not None:
            cache_pkl.parent.mkdir(parents=True, exist_ok=True)
            with cache_pkl.open("wb") as f:
                pickle.dump(fetched, f)

    new_date_set = set()
    for df in fetched.values():
        for d in df["trade_date"].tolist():
            if d > last_old_date:
                new_date_set.add(d)
    new_dates = sorted(new_date_set)
    if not new_dates:
        print(f"No new trading dates after {last_old_date} up to {end_date}.", flush=True)
        return old

    print(
        f"Extending panel: {old.n_days} days ({old.dates[0]}..{last_old_date}) + {len(new_dates)} new days "
        f"({new_dates[0]}..{new_dates[-1]}) = {old.n_days + len(new_dates)} trading days.",
        flush=True,
    )

    all_dates = np.concatenate([old.dates, np.array(new_dates, dtype=object)])
    t_old = old.n_days
    t_tot = t_old + len(new_dates)
    date_to_new_idx = {d: t_old + k for k, d in enumerate(new_dates)}

    keep_fields = [
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "raw_pre_close",
        "adj_factor",
        "volume",
        "amount",
        "pct_chg",
        "turnover",
        "turnover_free",
        "volume_ratio",
        "pe_ttm",
        "pb",
        "ps_ttm",
        "dv_ttm",
        "total_mv",
        "circ_mv",
    ]
    ext: Dict[str, np.ndarray] = {}
    for k in keep_fields:
        arr = np.full((t_tot, n_stocks), np.nan, dtype=np.float64)
        if k in old.fields:
            arr[:t_old] = old.fields[k][:, :n_stocks]
        ext[k] = arr

    for j, ts_code in enumerate(symbols):
        df = fetched.get(ts_code)
        if df is None or df.empty:
            continue

        last_af = float(ext["adj_factor"][t_old - 1, j])
        if not np.isfinite(last_af) or last_af <= 0.0:
            last_af = 1.0
        last_dv = float(ext["dv_ttm"][t_old - 1, j])
        last_circ = float(ext["circ_mv"][t_old - 1, j])
        last_tot = float(ext["total_mv"][t_old - 1, j])
        last_close_old = float(ext["raw_close"][t_old - 1, j])
        tot_to_circ = (
            last_tot / last_circ
            if (np.isfinite(last_tot) and np.isfinite(last_circ) and last_circ > 0.0)
            else 1.0
        )

        df = df.sort_values("trade_date").reset_index(drop=True)
        prev_raw_close = last_close_old
        cur_af = last_af

        for row in df.itertuples(index=False):
            d = str(row.trade_date)
            if d <= last_old_date:
                if np.isfinite(row.close) and row.close > 0.0:
                    prev_raw_close = float(row.close)
                continue
            ti = date_to_new_idx.get(d)
            if ti is None:
                continue

            # Exact ex-dividend/split continuity: on ex-date, raw_close_prev / preclose > 1 scales HFQ adj_factor.
            if (
                np.isfinite(prev_raw_close)
                and prev_raw_close > 0.0
                and np.isfinite(row.preclose)
                and row.preclose > 0.0
            ):
                ratio = prev_raw_close / float(row.preclose)
                if abs(ratio - 1.0) > 1e-3 and 0.25 < ratio < 4.0:
                    cur_af = cur_af * ratio

            ext["raw_open"][ti, j] = row.open
            ext["raw_high"][ti, j] = row.high
            ext["raw_low"][ti, j] = row.low
            ext["raw_close"][ti, j] = row.close
            ext["raw_pre_close"][ti, j] = row.preclose
            ext["adj_factor"][ti, j] = cur_af
            ext["volume"][ti, j] = row.volume / 100.0 if np.isfinite(row.volume) else np.nan
            ext["amount"][ti, j] = row.amount / 1000.0 if np.isfinite(row.amount) else np.nan
            ext["pct_chg"][ti, j] = row.pctChg
            ext["turnover"][ti, j] = row.turn
            ext["turnover_free"][ti, j] = row.turn
            ext["pe_ttm"][ti, j] = row.peTTM
            ext["pb"][ti, j] = row.pbMRQ
            ext["ps_ttm"][ti, j] = row.psTTM

            # Derive circ_mv in 10,000 RMB (matching Tushare daily_basic) cleanly from amount / (turn/100) / 10000.
            if np.isfinite(row.amount) and row.amount > 0.0 and np.isfinite(row.turn) and row.turn > 1e-4:
                est_circ_wan = (float(row.amount) / (float(row.turn) / 100.0)) / 10000.0
                ext["circ_mv"][ti, j] = est_circ_wan
                ext["total_mv"][ti, j] = est_circ_wan * tot_to_circ
                last_circ = est_circ_wan
            elif (
                np.isfinite(last_circ)
                and np.isfinite(row.close)
                and np.isfinite(prev_raw_close)
                and prev_raw_close > 0.0
            ):
                est_circ_wan = last_circ * (float(row.close) / prev_raw_close)
                ext["circ_mv"][ti, j] = est_circ_wan
                ext["total_mv"][ti, j] = est_circ_wan * tot_to_circ
                last_circ = est_circ_wan

            if (
                np.isfinite(last_dv)
                and np.isfinite(row.close)
                and np.isfinite(prev_raw_close)
                and prev_raw_close > 0.0
            ):
                last_dv = last_dv * (prev_raw_close / float(row.close))
                ext["dv_ttm"][ti, j] = last_dv

            if np.isfinite(row.close) and row.close > 0.0:
                prev_raw_close = float(row.close)

    af_clean = np.where(np.isfinite(ext["adj_factor"]) & (ext["adj_factor"] > 0.0), ext["adj_factor"], 1.0)
    ext["adj_factor"] = af_clean
    ext["open"] = ext["raw_open"] * af_clean
    ext["high"] = ext["raw_high"] * af_clean
    ext["low"] = ext["raw_low"] * af_clean
    ext["close"] = ext["raw_close"] * af_clean
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_vwap = np.where(
            (ext["volume"] > 0.0) & (ext["amount"] > 0.0),
            ext["amount"] * 10.0 / ext["volume"],
            ext["raw_close"],
        )
    ext["vwap"] = raw_vwap * af_clean

    _compute_derived_fields(ext)
    masks = _build_tradability_masks(
        dates=all_dates,
        symbols=old.symbols[:n_stocks],
        names=old.names[:n_stocks],
        list_dates=old.list_dates[:n_stocks],
        raw_open=ext["raw_open"],
        raw_high=ext["raw_high"],
        raw_low=ext["raw_low"],
        raw_close=ext["raw_close"],
        raw_pre_close=ext["raw_pre_close"],
        vol=ext["volume"],
    )

    meta = dict(old.metadata)
    meta["extended_via"] = "baostock"
    meta["end_date"] = str(all_dates[-1])

    updated = MarketPanel(
        dates=all_dates,
        symbols=old.symbols[:n_stocks],
        names=old.names[:n_stocks],
        industries=old.industries[:n_stocks],
        list_dates=old.list_dates[:n_stocks],
        fields=ext,
        tradable_buy=masks["tradable_buy"],
        tradable_sell=masks["tradable_sell"],
        is_suspended=masks["is_suspended"],
        is_st=masks["is_st"],
        is_limit_up=masks["is_limit_up"],
        is_limit_down=masks["is_limit_down"],
        is_new_listing=masks["is_new_listing"],
        metadata=meta,
    )
    if top_off_tencent:
        print("[Tencent] Topping off latest market close, names & BJ stocks ...", flush=True)
        quotes = fetch_tencent_batch_quotes(updated.symbols)
        if quotes:
            updated, info = build_updated_panel_from_quotes(updated, quotes, source_name="baostock+tencent")
            print(f"[Tencent] Top-off done: {info}", flush=True)

    _save_any_panel(updated, out_path, max_days=max_days)
    kept_days = min(updated.n_days, max_days) if (max_days > 0 and out_path.suffix.lower() != ".npz") else updated.n_days
    print(
        f"Saved extended MarketPanel -> {out_path} (kept {kept_days} days, latest {updated.dates[-1]}, "
        f"{updated.n_stocks} stocks)",
        flush=True,
    )
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update A-share MarketPanel (.npz or compact dir) via BaoStock.")
    parser.add_argument("--in-path", "--in-npz", dest="in_path", default="data/processed/ashare_top500.npz")
    parser.add_argument("--out-path", "--out-npz", dest="out_path", default="data/processed/ashare_top500.npz")
    parser.add_argument("--end-date", default="2026-12-30")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--max-days", type=int, default=260, help="Retention window when saving compact mmap dir")
    parser.add_argument("--top-off-tencent", action="store_true", help="Top off latest day + BJ quotes via Tencent")
    parser.add_argument("--cache-pkl", default="")
    args = parser.parse_args()
    cache_p = Path(args.cache_pkl) if args.cache_pkl else None
    extend_panel_via_baostock(
        Path(args.in_path),
        Path(args.out_path),
        end_date=args.end_date,
        workers=args.workers,
        max_stocks=args.max_stocks,
        max_days=args.max_days,
        top_off_tencent=bool(args.top_off_tencent),
        cache_pkl=cache_p,
    )


if __name__ == "__main__":
    main()
