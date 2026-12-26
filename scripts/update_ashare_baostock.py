"""Incrementally extend an existing A-share MarketPanel (.npz) to the latest trading date via free BaoStock."""

from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.panel import (
    PANEL_SCHEMA_VERSION,
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    compute_causal_adj_factor,
    compute_causal_dv_ttm,
    load_panel_npz,
    save_panel_npz,
)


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
            rs = bs.query_history_k_data_plus(
                bs_code,
                "date,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,isST",
                start_date=start_iso,
                end_date=end_date,
                frequency="d",
                adjustflag="3",
            )
            rows: List[List[str]] = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rows:
                df = pd.DataFrame(rows, columns=rs.fields)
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
                    "tradestatus",
                    "pctChg",
                    "peTTM",
                    "pbMRQ",
                    "psTTM",
                    "isST",
                ):
                    if col in df.columns:
                        df[col] = df[col].map(_safe_float)
                out[ts_code] = df
            if i % 50 == 0 or i == len(chunk):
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


def _fetch_dividends_via_baostock(
    symbols: Sequence[str],
    start_year: int,
    end_year: int,
) -> Tuple[Dict[str, List[Tuple[str, float, float]]], int]:
    """Fetch corporate-action dividend/split events for incremental extension using the shared fetcher."""
    import sys

    import baostock as bs

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from fetch_ashare_data import fetch_baostock_dividend_events

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock dividend login failed: {lg.error_msg}")
    try:
        bs_codes = [_ts_to_bs(s) for s in symbols if not _ts_to_bs(s).startswith("bj.")]
        return fetch_baostock_dividend_events(bs, bs_codes, start_year, end_year)
    finally:
        bs.logout()


def extend_panel_via_baostock(
    in_npz: Path,
    out_npz: Path,
    end_date: str,
    *,
    workers: int = 4,
    max_stocks: int = 0,
    cache_pkl: Optional[Path] = None,
    dividend_records: Optional[Dict[str, List[Tuple[object, ...]]]] = None,
    fetch_dividends: bool = True,
    allow_legacy_v1: bool = False,
) -> MarketPanel:
    old = load_panel_npz(in_npz)
    is_legacy_v1 = old.metadata.get("panel_schema_version") == "1"
    if is_legacy_v1 and not allow_legacy_v1:
        raise ValueError(
            "Refusing to silently extend legacy schema v1 snapshot (whose raw_* prices may be HFQ). "
            "Rebuild cleanly via `scripts/fetch_ashare_data.py`, or pass allow_legacy_v1=True explicitly."
        )
    if max_stocks > 0 and max_stocks < old.n_stocks and in_npz.resolve() == out_npz.resolve():
        raise ValueError(
            f"Refusing to overwrite {in_npz} in-place while --max-stocks={max_stocks} truncates "
            f"{old.n_stocks} stocks; pass a separate --out-npz path."
        )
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

    if dividend_records is None and fetch_dividends and cache_pkl is None:
        start_yr = int(str(old.dates[-1])[:4])
        end_yr = int(end_date[:4])
        dividend_records, div_failed = _fetch_dividends_via_baostock(symbols, start_yr, end_yr)
        print(
            f"[BaoStock] incremental dividend events: {len(dividend_records)}/{len(symbols)} ok, "
            f"{div_failed} failed (marked NaN).",
            flush=True,
        )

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

    t_new = len(new_dates)
    new_is_st_daily = np.zeros((t_new, n_stocks), dtype=bool)
    new_trade_status = np.ones((t_new, n_stocks), dtype=bool)

    for j, ts_code in enumerate(symbols):
        df = fetched.get(ts_code)
        if df is None or df.empty:
            continue

        df = df.sort_values("trade_date").reset_index(drop=True)
        for row in df.itertuples(index=False):
            d = str(row.trade_date)
            if d <= last_old_date:
                continue
            ti = date_to_new_idx.get(d)
            if ti is None:
                continue
            new_idx = ti - t_old

            ext["raw_open"][ti, j] = row.open
            ext["raw_high"][ti, j] = row.high
            ext["raw_low"][ti, j] = row.low
            ext["raw_close"][ti, j] = row.close
            ext["raw_pre_close"][ti, j] = row.preclose
            ext["volume"][ti, j] = row.volume / 100.0 if np.isfinite(row.volume) else np.nan
            ext["amount"][ti, j] = row.amount / 1000.0 if np.isfinite(row.amount) else np.nan
            ext["pct_chg"][ti, j] = row.pctChg
            ext["turnover"][ti, j] = row.turn
            ext["turnover_free"][ti, j] = row.turn
            ext["pe_ttm"][ti, j] = row.peTTM
            ext["pb"][ti, j] = row.pbMRQ
            ext["ps_ttm"][ti, j] = row.psTTM
            if hasattr(row, "isST") and np.isfinite(row.isST):
                new_is_st_daily[new_idx, j] = bool(row.isST > 0.5)
            if hasattr(row, "tradestatus") and np.isfinite(row.tradestatus):
                new_trade_status[new_idx, j] = bool(row.tradestatus > 0.5)

    # Reuse single-source-of-truth causal HFQ adj_factor builder on the extended segment ONLY (history frozen!).
    ext_af_new = compute_causal_adj_factor(
        ext["raw_close"][t_old:],
        ext["raw_pre_close"][t_old:],
        init_adj_factor=ext["adj_factor"][t_old - 1],
        init_prev_close=ext["raw_close"][t_old - 1],
        dates=all_dates[t_old:],
    )
    ext["adj_factor"][t_old:] = ext_af_new
    af_clean = np.where(np.isfinite(ext["adj_factor"]) & (ext["adj_factor"] > 0.0), ext["adj_factor"], 1.0)
    ext["adj_factor"] = af_clean
    for price_k, raw_k in (("open", "raw_open"), ("high", "raw_high"), ("low", "raw_low"), ("close", "raw_close")):
        arr_p = ext[raw_k] * af_clean
        if price_k in old.fields:
            arr_p[:t_old] = old.fields[price_k][:, :n_stocks]
        ext[price_k] = arr_p
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_vwap = np.where(
            (ext["volume"] > 0.0) & (ext["amount"] > 0.0),
            ext["amount"] * 10.0 / ext["volume"],
            ext["raw_close"],
        )
    vwap_arr = raw_vwap * af_clean
    if "vwap" in old.fields:
        vwap_arr[:t_old] = old.fields["vwap"][:, :n_stocks]
    ext["vwap"] = vwap_arr

    # Compute dv_ttm on the new segment strictly from corporate-action events; leave NaN if events unavailable.
    if dividend_records is not None:
        dv_new = compute_causal_dv_ttm(all_dates[t_old:], old.symbols[:n_stocks], ext["raw_close"][t_old:], dividend_records)
        ext["dv_ttm"][t_old:] = dv_new

    # Shared _compute_derived_fields causally fills returns, 5-day volume_ratio, circ_mv, total_mv (if prior ratio known), and log_mv.
    _compute_derived_fields(ext)

    # Freeze historical masks bit-for-bit; compute masks ONLY for the appended dates to prevent float32 or ST drift!
    new_masks = _build_tradability_masks(
        dates=all_dates[t_old:],
        symbols=old.symbols[:n_stocks],
        names=old.names[:n_stocks],
        list_dates=old.list_dates[:n_stocks],
        raw_open=ext["raw_open"][t_old:],
        raw_high=ext["raw_high"][t_old:],
        raw_low=ext["raw_low"][t_old:],
        raw_close=ext["raw_close"][t_old:],
        raw_pre_close=ext["raw_pre_close"][t_old:],
        vol=ext["volume"][t_old:],
        is_st_daily=new_is_st_daily,
        trade_status=new_trade_status,
    )
    old_st_daily = (
        old.is_st_daily[:, :n_stocks]
        if old.is_st_daily is not None
        else np.broadcast_to(old.is_st[:n_stocks][None, :], (t_old, n_stocks)).copy()
    )
    old_open_tradable = (
        old.open_tradable[:, :n_stocks]
        if old.open_tradable is not None
        else (~old.is_suspended[:, :n_stocks]).copy()
    )
    masks = {
        "tradable_buy": np.concatenate([old.tradable_buy[:, :n_stocks], new_masks["tradable_buy"]], axis=0),
        "tradable_sell": np.concatenate([old.tradable_sell[:, :n_stocks], new_masks["tradable_sell"]], axis=0),
        "is_suspended": np.concatenate([old.is_suspended[:, :n_stocks], new_masks["is_suspended"]], axis=0),
        "is_limit_up": np.concatenate([old.is_limit_up[:, :n_stocks], new_masks["is_limit_up"]], axis=0),
        "is_limit_down": np.concatenate([old.is_limit_down[:, :n_stocks], new_masks["is_limit_down"]], axis=0),
        "is_new_listing": np.concatenate([old.is_new_listing[:, :n_stocks], new_masks["is_new_listing"]], axis=0),
        "is_st_daily": np.concatenate([old_st_daily, new_masks["is_st_daily"]], axis=0),
        "open_tradable": np.concatenate([old_open_tradable, new_masks["open_tradable"]], axis=0),
        "is_st": new_masks["is_st"],
    }

    meta = dict(old.metadata)
    meta["extended_via"] = "baostock"
    meta["end_date"] = str(all_dates[-1])
    if is_legacy_v1:
        meta["panel_schema_version"] = "1+2_mixed"
        meta["price_adjustment_policy"] = "mixed_legacy_v1_plus_v2"
    else:
        meta["panel_schema_version"] = PANEL_SCHEMA_VERSION
        meta["tradability_policy"] = "open_auction_v2"
        meta["price_adjustment_policy"] = "causal_hfq_v2"
    if dividend_records is not None:
        meta["dividend_policy"] = "causal_ttm_events"
    else:
        meta["dividend_policy"] = "not_fetched_on_extension"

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
        is_st_daily=masks["is_st_daily"],
        open_tradable=masks["open_tradable"],
    )
    save_panel_npz(updated, out_npz)
    print(
        f"Saved extended MarketPanel -> {out_npz} ({updated.n_days} days: {updated.dates[0]}..{updated.dates[-1]}, "
        f"{updated.n_stocks} stocks)",
        flush=True,
    )
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="Incrementally update ashare_top500.npz via free BaoStock.")
    parser.add_argument("--in-npz", default="data/processed/ashare_top500.npz")
    parser.add_argument("--out-npz", default="data/processed/ashare_top500.npz")
    parser.add_argument("--end-date", default="2026-12-25")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-stocks", type=int, default=0)
    parser.add_argument("--cache-pkl", default="")
    parser.add_argument(
        "--dividends",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch corporate-action dividend/split events for appended dates (use --no-dividends to skip).",
    )
    parser.add_argument(
        "--allow-legacy-v1",
        action="store_true",
        help="Explicitly allow extending a legacy schema v1 snapshot (marks price_adjustment_policy as mixed).",
    )
    args = parser.parse_args()
    cache_p = Path(args.cache_pkl) if args.cache_pkl else None
    extend_panel_via_baostock(
        Path(args.in_npz),
        Path(args.out_npz),
        end_date=args.end_date,
        workers=args.workers,
        max_stocks=args.max_stocks,
        cache_pkl=cache_p,
        fetch_dividends=bool(args.dividends),
        allow_legacy_v1=bool(args.allow_legacy_v1),
    )


if __name__ == "__main__":
    main()
