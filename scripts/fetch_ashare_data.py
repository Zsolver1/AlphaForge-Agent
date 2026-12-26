"""Free, zero-token A-share CSI300/CSI500 daily data fetcher (BaoStock -> fast .npz MarketPanel snapshot)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.panel import (
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    compute_causal_adj_factor,
    save_panel_npz,
)


def _bs_to_ts(bs_code: str) -> str:
    exch, code = bs_code.split(".")
    return f"{code}.{exch.upper()}"


def _normalize_ipo_date(raw_date: str) -> str:
    clean = (raw_date or "").strip().replace("-", "").replace("/", "")
    if len(clean) == 8 and clean.isdigit():
        return clean
    return "19900101"


def _compute_causal_dv_ttm(
    dates: np.ndarray,
    symbols: np.ndarray,
    raw_close: np.ndarray,
    adj_factor: np.ndarray,
    dividend_records: Optional[Mapping[str, Sequence[Tuple[str, float]]]],
) -> np.ndarray:
    """Compute strictly causal trailing-12-month cash dividend yield (%) from ex-dividend records.

    For each day `t`, only ex-dividend events with `date[t] - 365d < ex_date <= date[t]` are summed,
    split-adjusted causally via `adj_factor[pre_ex] / adj_factor[t]` and divided by `raw_close[t]`.
    """
    t_len, n_stocks = raw_close.shape
    dv_ttm = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
    if not dividend_records or t_len == 0:
        return dv_ttm

    date_dt = pd.to_datetime(dates, format="%Y%m%d", errors="coerce").to_numpy(dtype="datetime64[D]")
    for j, sym in enumerate(symbols):
        recs = dividend_records.get(str(sym))
        if recs is None:
            continue
        valid_close = np.isfinite(raw_close[:, j]) & (raw_close[:, j] > 0.0)
        ttm_div = np.zeros(t_len, dtype=np.float64)
        for ex_str, cash_ps in recs:
            if not np.isfinite(cash_ps) or cash_ps <= 0.0:
                continue
            ex_clean = ex_str.strip().replace("-", "").replace("/", "")
            if len(ex_clean) != 8 or not ex_clean.isdigit():
                continue
            ex_dt = pd.to_datetime(ex_clean, format="%Y%m%d", errors="coerce")
            if pd.isna(ex_dt):
                continue
            ex_day = np.datetime64(ex_dt.date(), "D")
            k = int(np.searchsorted(dates, ex_clean, side="left"))
            if k >= t_len:
                continue
            pre_ex_af = float(adj_factor[k - 1, j]) if k > 0 else float(adj_factor[0, j])
            if not np.isfinite(pre_ex_af) or pre_ex_af <= 0.0:
                pre_ex_af = 1.0
            delta_days = (date_dt - ex_day).astype("timedelta64[D]").astype(np.int64)
            in_win = (delta_days >= 0) & (delta_days < 365)
            if np.any(in_win):
                with np.errstate(divide="ignore", invalid="ignore"):
                    scale = np.where(adj_factor[in_win, j] > 0.0, pre_ex_af / adj_factor[in_win, j], 1.0)
                ttm_div[in_win] += float(cash_ps) * scale

        with np.errstate(divide="ignore", invalid="ignore"):
            dv_ttm[:, j] = np.where(valid_close, (ttm_div / raw_close[:, j]) * 100.0, np.nan)
    return dv_ttm


def build_panel_from_baostock_frames(
    frames: Sequence[pd.DataFrame],
    *,
    codes: Sequence[str],
    names_map: Mapping[str, str],
    ind_map: Mapping[str, str],
    ipo_map: Optional[Mapping[str, str]] = None,
    dividend_records: Optional[Mapping[str, Sequence[Tuple[str, float]]]] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> MarketPanel:
    """Assemble a PIT zero-lookahead MarketPanel from unadjusted BaoStock daily DataFrames."""
    if not frames:
        raise RuntimeError("No A-share daily data returned from BaoStock.")

    df = pd.concat(frames, ignore_index=True)
    df["trade_date"] = df["date"].astype(str).str.replace("-", "", regex=False)
    df["ts_code"] = df["code"].astype(str).apply(_bs_to_ts)

    dates = np.sort(df["trade_date"].unique())
    sym_arr = np.sort(df["ts_code"].unique())
    t_len, n_stocks = len(dates), len(sym_arr)
    d_map = {d: i for i, d in enumerate(dates)}
    s_map = {s: i for i, s in enumerate(sym_arr)}
    ti = df["trade_date"].map(d_map).to_numpy(dtype=np.int64)
    si = df["ts_code"].map(s_map).to_numpy(dtype=np.int64)

    def _piv(col: str) -> np.ndarray:
        m = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
        if col in df.columns:
            m[ti, si] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        return m

    raw_open = _piv("open")
    raw_high = _piv("high")
    raw_low = _piv("low")
    raw_close = _piv("close")
    raw_pre_close = _piv("preclose")
    vol = _piv("volume") / 100.0  # Convert shares -> lots (100 shares)
    amount = _piv("amount") / 1000.0  # Convert RMB -> thousand RMB

    # Strictly causal HFQ adjustment factor derived from unadjusted close vs exchange preclose.
    adj_factor = compute_causal_adj_factor(raw_close, raw_pre_close)
    adj_open = raw_open * adj_factor
    adj_high = raw_high * adj_factor
    adj_low = raw_low * adj_factor
    adj_close = raw_close * adj_factor

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_vwap = np.where((vol > 0.0) & (amount > 0.0), amount * 10.0 / vol, raw_close)
    adj_vwap = raw_vwap * adj_factor

    dv_ttm = _compute_causal_dv_ttm(dates, sym_arr, raw_close, adj_factor, dividend_records)

    fields: Dict[str, np.ndarray] = {
        "open": adj_open,
        "high": adj_high,
        "low": adj_low,
        "close": adj_close,
        "vwap": adj_vwap,
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "raw_pre_close": raw_pre_close,
        "volume": vol,
        "amount": amount,
        "adj_factor": adj_factor,
        "pct_chg": _piv("pctChg"),
        "turnover": _piv("turn"),
        "turnover_free": _piv("turn"),
        "volume_ratio": np.full((t_len, n_stocks), np.nan, dtype=np.float64),
        "pe_ttm": _piv("peTTM"),
        "pb": _piv("pbMRQ"),
        "ps_ttm": _piv("psTTM"),
        "dv_ttm": dv_ttm,
        "total_mv": np.full((t_len, n_stocks), np.nan, dtype=np.float64),
        "circ_mv": np.full((t_len, n_stocks), np.nan, dtype=np.float64),
    }
    # Causally fills returns, 5-day volume_ratio, circ_mv/total_mv (from vol/amount & turnover), and log_mv.
    _compute_derived_fields(fields)

    bs_lookup = {_bs_to_ts(k): k for k in codes}
    names = np.array([names_map.get(bs_lookup.get(s, ""), s) for s in sym_arr], dtype=object)
    industries = np.array([ind_map.get(bs_lookup.get(s, ""), "Unknown") for s in sym_arr], dtype=object)
    ipo_lookup = ipo_map or {}
    list_dates = np.array(
        [_normalize_ipo_date(ipo_lookup.get(bs_lookup.get(s, ""), ipo_lookup.get(str(s), ""))) for s in sym_arr],
        dtype=object,
    )

    masks = _build_tradability_masks(
        dates=dates,
        symbols=sym_arr,
        names=names,
        list_dates=list_dates,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        raw_pre_close=raw_pre_close,
        vol=vol,
    )
    return MarketPanel(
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
        metadata=dict(metadata or {}),
    )


def fetch_baostock_universe(
    universe: str,
    start_date: str,
    end_date: str,
    out_npz: Path,
    limit: int = 0,
    fetch_dividends: bool = True,
) -> Path:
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
        names_map: Dict[str, str] = {}
        while rs.error_code == "0" and rs.next():
            row = rs.get_row_data()
            bs_code, name = row[1], row[2]
            codes.append(bs_code)
            names_map[bs_code] = name
        if limit > 0:
            codes = codes[:limit]

        # Fetch industry tags
        ind_map: Dict[str, str] = {}
        rs_ind = bs.query_stock_industry()
        while rs_ind.error_code == "0" and rs_ind.next():
            r = rs_ind.get_row_data()
            ind_map[r[1]] = r[3] or "Unknown"

        # Fetch real IPO dates (single bulk call) to activate <60d new-listing filter accurately.
        ipo_map: Dict[str, str] = {}
        rs_basic = bs.query_stock_basic()
        if rs_basic.error_code == "0":
            code_col = rs_basic.fields.index("code") if "code" in rs_basic.fields else 0
            name_col = rs_basic.fields.index("code_name") if "code_name" in rs_basic.fields else 1
            ipo_col = rs_basic.fields.index("ipoDate") if "ipoDate" in rs_basic.fields else 2
            while rs_basic.next():
                r = rs_basic.get_row_data()
                if len(r) > ipo_col and r[code_col]:
                    if r[ipo_col]:
                        ipo_map[r[code_col]] = r[ipo_col]
                    if r[code_col] not in names_map and len(r) > name_col and r[name_col]:
                        names_map[r[code_col]] = r[name_col]

        start_year = int(start_date[:4])
        end_year = int(end_date[:4])
        dividend_records: Optional[Dict[str, List[Tuple[str, float]]]] = {} if fetch_dividends else None

        frames: List[pd.DataFrame] = []
        for i, bs_code in enumerate(codes, start=1):
            r_k = bs.query_history_k_data_plus(
                bs_code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg,peTTM,pbMRQ,psTTM,isST",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag="3",  # Unadjusted raw trading prices for exact limit masks + causal HFQ build
            )
            rows = []
            while r_k.error_code == "0" and r_k.next():
                rows.append(r_k.get_row_data())
            if rows:
                df_i = pd.DataFrame(rows, columns=r_k.fields)
                frames.append(df_i)

            if dividend_records is not None:
                ts_code = _bs_to_ts(bs_code)
                recs: List[Tuple[str, float]] = []
                for yr in range(start_year - 1, end_year + 1):
                    r_d = bs.query_dividend_data(code=bs_code, year=str(yr), yearType="operate")
                    if r_d.error_code != "0":
                        continue
                    op_idx = r_d.fields.index("dividOperateDate") if "dividOperateDate" in r_d.fields else -1
                    cash_idx = (
                        r_d.fields.index("dividCashPsBeforeTax")
                        if "dividCashPsBeforeTax" in r_d.fields
                        else -1
                    )
                    if op_idx < 0 or cash_idx < 0:
                        continue
                    while r_d.next():
                        dr = r_d.get_row_data()
                        if len(dr) > max(op_idx, cash_idx) and dr[op_idx] and dr[cash_idx]:
                            try:
                                cash_val = float(dr[cash_idx])
                            except ValueError:
                                continue
                            if cash_val > 0.0:
                                recs.append((dr[op_idx], cash_val))
                dividend_records[ts_code] = recs

            if i % 50 == 0 or i == len(codes):
                print(f"[BaoStock] fetched {i}/{len(codes)} stocks...", flush=True)
    finally:
        bs.logout()

    panel = build_panel_from_baostock_frames(
        frames,
        codes=codes,
        names_map=names_map,
        ind_map=ind_map,
        ipo_map=ipo_map,
        dividend_records=dividend_records,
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
    parser.add_argument(
        "--with-dividends",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch BaoStock cash dividend history to populate causal dv_ttm (use --no-with-dividends to skip).",
    )
    args = parser.parse_args()
    saved = fetch_baostock_universe(
        args.universe,
        args.start,
        args.end,
        Path(args.out),
        limit=args.limit,
        fetch_dividends=bool(args.with_dividends),
    )
    print(f"Saved snapshot: {saved}")


if __name__ == "__main__":
    main()
