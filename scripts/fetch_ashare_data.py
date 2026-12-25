"""Free, zero-token A-share CSI300/CSI500 daily data fetcher (BaoStock -> fast .npz MarketPanel snapshot)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from alphaforge.sandbox.panel import (
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    save_panel_npz,
)


def fetch_baostock_universe(universe: str, start_date: str, end_date: str, out_npz: Path, limit: int = 0) -> Path:
    try:
        import baostock as bs
    except ImportError as exc:
        raise ImportError("Install data extras first: pip install -e '.[data]'") from exc

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"BaoStock login failed: {lg.error_msg}")

    try:
        rs = bs.query_hs300_stocks() if universe == "csi300" else bs.query_zz500_stocks()
        codes: List[str] = []
        names_map = {}
        while rs.error_code == "0" and rs.next():
            row = rs.get_row_data()
            bs_code, name = row[1], row[2]
            codes.append(bs_code)
            names_map[bs_code] = name
        if limit > 0:
            codes = codes[:limit]

        # Fetch industry tags
        ind_map = {}
        rs_ind = bs.query_stock_industry()
        while rs_ind.error_code == "0" and rs_ind.next():
            r = rs_ind.get_row_data()
            ind_map[r[1]] = r[3] or "Unknown"

        frames = []
        for i, bs_code in enumerate(codes, start=1):
            r_k = bs.query_history_k_data_plus(
                bs_code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="1",  # Backward-adjusted (HFQ), zero lookahead!
            )
            rows = []
            while r_k.error_code == "0" and r_k.next():
                rows.append(r_k.get_row_data())
            if rows:
                df_i = pd.DataFrame(rows, columns=r_k.fields)
                frames.append(df_i)
            if i % 50 == 0 or i == len(codes):
                print(f"[BaoStock] fetched {i}/{len(codes)} stocks...", flush=True)
    finally:
        bs.logout()

    if not frames:
        raise RuntimeError("No A-share daily data returned from BaoStock.")

    df = pd.concat(frames, ignore_index=True)
    df["trade_date"] = df["date"].str.replace("-", "", regex=False)
    df["ts_code"] = df["code"].apply(lambda c: f"{c.split('.')[1]}.{c.split('.')[0].upper()}")

    dates = np.sort(df["trade_date"].unique())
    sym_arr = np.sort(df["ts_code"].unique())
    t_len, n_stocks = len(dates), len(sym_arr)
    d_map = {d: i for i, d in enumerate(dates)}
    s_map = {s: i for i, s in enumerate(sym_arr)}
    ti = df["trade_date"].map(d_map).to_numpy(dtype=np.int64)
    si = df["ts_code"].map(s_map).to_numpy(dtype=np.int64)

    def _piv(col: str) -> np.ndarray:
        m = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
        m[ti, si] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return m

    adj_open = _piv("open")
    adj_high = _piv("high")
    adj_low = _piv("low")
    adj_close = _piv("close")
    pre_close = _piv("preclose")
    vol = _piv("volume") / 100.0  # Convert shares -> lots
    amount = _piv("amount") / 1000.0  # Convert RMB -> thousand RMB
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = np.where((vol > 0.0) & (amount > 0.0), amount * 10.0 / vol, adj_close)

    fields = {
        "open": adj_open,
        "high": adj_high,
        "low": adj_low,
        "close": adj_close,
        "vwap": vwap,
        "raw_open": adj_open,
        "raw_high": adj_high,
        "raw_low": adj_low,
        "raw_close": adj_close,
        "raw_pre_close": pre_close,
        "volume": vol,
        "amount": amount,
        "adj_factor": np.ones((t_len, n_stocks), dtype=np.float64),
        "pct_chg": _piv("pctChg"),
        "turnover": _piv("turn"),
        "turnover_free": _piv("turn"),
        "volume_ratio": np.full((t_len, n_stocks), np.nan),
        "pe_ttm": _piv("peTTM"),
        "pb": _piv("pbMRQ"),
        "ps_ttm": _piv("psTTM"),
        "dv_ttm": np.full((t_len, n_stocks), np.nan),
        "total_mv": np.full((t_len, n_stocks), np.nan),
        "circ_mv": np.full((t_len, n_stocks), np.nan),
    }
    _compute_derived_fields(fields)

    bs_lookup = {f"{k.split('.')[1]}.{k.split('.')[0].upper()}": k for k in codes}
    names = np.array([names_map.get(bs_lookup.get(s, ""), s) for s in sym_arr], dtype=object)
    industries = np.array([ind_map.get(bs_lookup.get(s, ""), "Unknown") for s in sym_arr], dtype=object)
    list_dates = np.array(["20150101"] * n_stocks, dtype=object)

    masks = _build_tradability_masks(
        dates=dates,
        symbols=sym_arr,
        names=names,
        list_dates=list_dates,
        raw_open=adj_open,
        raw_high=adj_high,
        raw_low=adj_low,
        raw_close=adj_close,
        raw_pre_close=pre_close,
        vol=vol,
    )
    panel = MarketPanel(
        dates=dates,
        symbols=sym_arr,
        names=names,
        industries=industries,
        list_dates=list_dates,
        fields=fields,
        tradable_buy=masks["tradable_buy"],
        tradable_sell=masks["tradable_sell"],
        is_suspended=masks["is_suspended"],
        is_st=masks["is_st"],
        is_limit_up=masks["is_limit_up"],
        is_limit_down=masks["is_limit_down"],
        is_new_listing=masks["is_new_listing"],
        metadata={"source": f"baostock:{universe}", "start": start_date, "end": end_date},
    )
    return save_panel_npz(panel, out_npz)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download free A-share CSI300/CSI500 data via BaoStock.")
    parser.add_argument("--universe", choices=["csi300", "csi500"], default="csi300")
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2026-04-13")
    parser.add_argument("--out", default="data/processed/ashare_csi300.npz")
    parser.add_argument("--limit", type=int, default=0, help="Optional stock cap for quick smoke download.")
    args = parser.parse_args()
    saved = fetch_baostock_universe(args.universe, args.start, args.end, Path(args.out), limit=args.limit)
    print(f"Saved snapshot: {saved}")


if __name__ == "__main__":
    main()
