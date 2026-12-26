"""Free, zero-token A-share CSI300/CSI500 daily data fetcher (BaoStock -> fast .npz MarketPanel snapshot)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from alphaforge.sandbox.panel import (
    PANEL_SCHEMA_VERSION,
    MarketPanel,
    _build_tradability_masks,
    _compute_derived_fields,
    compute_causal_adj_factor,
    compute_causal_dv_ttm,
    save_panel_npz,
)


def _bs_to_ts(bs_code: str) -> str:
    exch, code = bs_code.split(".")
    return f"{code}.{exch.upper()}"


def _normalize_ipo_date(raw_date: str) -> str:
    clean = (raw_date or "").strip().replace("-", "").replace("/", "")
    if len(clean) == 8 and clean.isdigit():
        return clean
    return ""


def _parse_float_or_zero(val: str) -> float:
    text = (val or "").strip()
    if not text:
        return 0.0
    try:
        v = float(text)
        return v if np.isfinite(v) else 0.0
    except ValueError:
        return 0.0


def fetch_baostock_dividend_events(
    bs_module: object,
    bs_codes: Sequence[str],
    start_year: int,
    end_year: int,
) -> Tuple[Dict[str, List[Tuple[str, float, float]]], int]:
    """Fetch cash dividend & stock split events from BaoStock using an already-logged-in session.

    Returns `(records_by_ts_code, failed_stock_count)`. Stocks with any query error are omitted
    from the returned dict so downstream `compute_causal_dv_ttm` keeps them as `NaN` (unknown).
    """
    dividend_records: Dict[str, List[Tuple[str, float, float]]] = {}
    failed_stocks = 0
    for bs_code in bs_codes:
        if bs_code.startswith("bj."):
            continue
        ts_code = _bs_to_ts(bs_code)
        recs: List[Tuple[str, float, float]] = []
        had_error = False
        for yr in range(start_year - 1, end_year + 1):
            r_d = bs_module.query_dividend_data(code=bs_code, year=str(yr), yearType="operate")
            if r_d.error_code != "0":
                had_error = True
                break
            fields_d = list(r_d.fields)
            op_idx = fields_d.index("dividOperateDate") if "dividOperateDate" in fields_d else -1
            cash_idx = fields_d.index("dividCashPsBeforeTax") if "dividCashPsBeforeTax" in fields_d else -1
            stk_idx = fields_d.index("dividStocksPs") if "dividStocksPs" in fields_d else -1
            res_idx = fields_d.index("dividReserveToStockPs") if "dividReserveToStockPs" in fields_d else -1
            if op_idx < 0 or cash_idx < 0:
                had_error = True
                break
            while r_d.next():
                dr = r_d.get_row_data()
                if len(dr) <= max(op_idx, cash_idx) or not dr[op_idx]:
                    continue
                cash_val = _parse_float_or_zero(dr[cash_idx])
                stk_ps = _parse_float_or_zero(dr[stk_idx]) if stk_idx >= 0 and len(dr) > stk_idx else 0.0
                res_ps = _parse_float_or_zero(dr[res_idx]) if res_idx >= 0 and len(dr) > res_idx else 0.0
                share_mult = 1.0 + max(0.0, stk_ps) + max(0.0, res_ps)
                if cash_val > 0.0 or share_mult > 1.0:
                    recs.append((dr[op_idx], cash_val, share_mult))
        if had_error:
            failed_stocks += 1
        else:
            dividend_records[ts_code] = recs
    return dividend_records, failed_stocks


def build_panel_from_baostock_frames(
    frames: Sequence[pd.DataFrame],
    *,
    codes: Sequence[str],
    names_map: Mapping[str, str],
    ind_map: Mapping[str, str],
    ipo_map: Optional[Mapping[str, str]] = None,
    dividend_records: Optional[Mapping[str, Sequence[Tuple[object, ...]]]] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> MarketPanel:
    """Assemble a causal MarketPanel from unadjusted BaoStock daily DataFrames.

    Note: When built from `query_hs300_stocks()` / `query_zz500_stocks()` without historical constituent
    dates, `metadata["universe_policy"]` is tagged as `static_latest_constituents` (fixed-constituent sample).
    """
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

    is_st_daily: Optional[np.ndarray] = None
    if "isST" in df.columns:
        st_mat = _piv("isST")
        is_st_daily = np.isfinite(st_mat) & (st_mat > 0.5)

    trade_status: Optional[np.ndarray] = None
    if "tradestatus" in df.columns:
        ts_mat = _piv("tradestatus")
        trade_status = np.isfinite(ts_mat) & (ts_mat > 0.5)

    # Strictly causal HFQ adjustment factor derived from consecutive unadjusted close vs exchange preclose.
    adj_factor = compute_causal_adj_factor(raw_close, raw_pre_close, dates=dates)
    adj_open = raw_open * adj_factor
    adj_high = raw_high * adj_factor
    adj_low = raw_low * adj_factor
    adj_close = raw_close * adj_factor

    with np.errstate(divide="ignore", invalid="ignore"):
        raw_vwap = np.where((vol > 0.0) & (amount > 0.0), amount * 10.0 / vol, raw_close)
    adj_vwap = raw_vwap * adj_factor

    dv_ttm = compute_causal_dv_ttm(dates, sym_arr, raw_close, dividend_records)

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
        # total_mv remains NaN because BaoStock daily bars do not include total share count;
        # circ_mv is causally derived from volume*raw_close/turnover to activate log_mv cap neutralization.
        "total_mv": np.full((t_len, n_stocks), np.nan, dtype=np.float64),
        "circ_mv": np.full((t_len, n_stocks), np.nan, dtype=np.float64),
    }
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
        is_st_daily=is_st_daily,
        trade_status=trade_status,
    )
    ipo_missing = int(sum(1 for d in list_dates if not str(d).strip()))
    meta = {
        "panel_schema_version": PANEL_SCHEMA_VERSION,
        "tradability_policy": "open_auction_v2",
        "price_adjustment_policy": "causal_hfq_v2",
        "dividend_policy": "causal_ttm_events" if dividend_records is not None else "disabled",
        "universe_policy": "static_latest_constituents",
        "ipo_missing_count": str(ipo_missing),
    }
    if metadata:
        meta.update(metadata)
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
        metadata=meta,
        is_st_daily=masks["is_st_daily"],
        open_tradable=masks["open_tradable"],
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
        dividend_records: Optional[Dict[str, List[Tuple[str, float, float]]]] = None
        div_failed_stocks = 0

        frames: List[pd.DataFrame] = []
        for i, bs_code in enumerate(codes, start=1):
            r_k = bs.query_history_k_data_plus(
                bs_code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,tradestatus,pctChg,peTTM,pbMRQ,psTTM,isST",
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

            if i % 50 == 0 or i == len(codes):
                print(f"[BaoStock] fetched {i}/{len(codes)} stocks...", flush=True)

        if fetch_dividends:
            dividend_records, div_failed_stocks = fetch_baostock_dividend_events(bs, codes, start_year, end_year)
    finally:
        bs.logout()

    if fetch_dividends:
        print(
            f"[BaoStock] dividend events coverage: {len(dividend_records or {})}/{len(codes)} ok, "
            f"{div_failed_stocks} failed (marked NaN).",
            flush=True,
        )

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
        "--dividends",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch BaoStock corporate-action dividend/split history for causal dv_ttm (use --no-dividends to skip).",
    )
    args = parser.parse_args()
    saved = fetch_baostock_universe(
        args.universe,
        args.start,
        args.end,
        Path(args.out),
        limit=args.limit,
        fetch_dividends=bool(args.dividends),
    )
    print(f"Saved snapshot: {saved}")


if __name__ == "__main__":
    main()
