"""Aligned [T, N] A-share market panel with strict anti-lookahead slicing and tradability masks."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PANEL_SCHEMA_VERSION = "2"


def normalize_ts_code(code: str) -> str:
    """Normalize A-share ticker strings like '000001' or '600519.sh' into 'XXXXXX.SH/SZ/BJ'."""
    clean = code.strip().upper()
    if not clean:
        return ""
    if "." in clean:
        parts = clean.split(".")
        if len(parts) == 2 and len(parts[0]) == 6 and parts[1] in {"SH", "SZ", "BJ"}:
            return f"{parts[0]}.{parts[1]}"
    if len(clean) == 6 and clean.isdigit():
        if clean.startswith(("6", "9")):
            return f"{clean}.SH"
        if clean.startswith(("4", "8", "92")):
            return f"{clean}.BJ"
        return f"{clean}.SZ"
    return clean


def normalize_trade_date(date_str: str) -> str:
    """Normalize YYYY-MM-DD or YYYYMMDD into YYYYMMDD."""
    clean = date_str.strip().replace("-", "").replace("/", "")
    if len(clean) != 8 or not clean.isdigit():
        raise ValueError(f"Expected YYYYMMDD or YYYY-MM-DD date string, got: {date_str!r}")
    return clean


MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE = "20260706"


def board_limit_pct(ts_code: str, is_st: bool, trade_date: Optional[str] = None) -> float:
    """Return A-share daily price limit fraction based on listing board, ST status, and effective rule date.

    SSE/SZSE revised risk-warning rules raise Main Board ST daily limits from 5% to 10% effective 2026-07-06.
    """
    code = ts_code.split(".")[0]
    if code.startswith(("688", "689", "300", "301")):
        return 0.20
    if ts_code.endswith(".BJ") or code.startswith(("8", "4", "92")):
        return 0.30
    if is_st:
        if trade_date is not None and normalize_trade_date(trade_date) >= MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE:
            return 0.10
        return 0.05
    return 0.10


@dataclass
class MarketPanel:
    """Vectorized [T, N] A-share market panel with zero-lookahead slicing and tradability masks.

    Price fields (`open`, `high`, `low`, `close`, `vwap`) are backward-adjusted (`raw * adj_factor`),
    which depends ONLY on corporate actions up to day `t` and never leaks future adjustment ratios.
    Raw prices (`raw_open`, `raw_high`, `raw_low`, `raw_close`, `raw_pre_close`) are preserved
    separately for exact A-share limit-up/limit-down detection.
    """

    dates: np.ndarray  # shape (T,), dtype str ('YYYYMMDD'), strictly ascending
    symbols: np.ndarray  # shape (N,), dtype str ('000001.SZ')
    names: np.ndarray  # shape (N,), dtype str
    industries: np.ndarray  # shape (N,), dtype str
    list_dates: np.ndarray  # shape (N,), dtype str ('YYYYMMDD')
    fields: Dict[str, np.ndarray]  # field_name -> float64 array of shape (T, N)
    tradable_buy: np.ndarray  # shape (T, N), bool
    tradable_sell: np.ndarray  # shape (T, N), bool
    is_suspended: np.ndarray  # shape (T, N), bool
    is_st: np.ndarray  # shape (N,), bool
    is_limit_up: np.ndarray  # shape (T, N), bool
    is_limit_down: np.ndarray  # shape (T, N), bool
    is_new_listing: np.ndarray  # shape (T, N), bool
    metadata: Dict[str, str] = field(default_factory=dict)
    is_st_daily: Optional[np.ndarray] = None  # optional shape (T, N), bool for point-in-time ST
    open_tradable: Optional[np.ndarray] = None  # optional shape (T, N), bool for 09:30 open availability

    @property
    def n_days(self) -> int:
        return int(len(self.dates))

    @property
    def n_stocks(self) -> int:
        return int(len(self.symbols))

    def symbol_index(self, query: str) -> int:
        """Resolve a stock by exact ts_code, 6-digit code, or exact Chinese name."""
        norm = normalize_ts_code(query)
        matches = np.where(self.symbols == norm)[0]
        if len(matches) > 0:
            return int(matches[0])
        q_strip = query.strip()
        name_matches = np.where(self.names == q_strip)[0]
        if len(name_matches) > 0:
            return int(name_matches[0])
        partial = [i for i, nm in enumerate(self.names) if q_strip and q_strip in str(nm)]
        if len(partial) == 1:
            return partial[0]
        raise KeyError(f"Stock {query!r} not found in MarketPanel (n_stocks={self.n_stocks}).")

    def date_index(self, as_of_date: Optional[str] = None) -> int:
        """Return index of the latest trading date <= as_of_date (or last date if None)."""
        if self.n_days == 0:
            raise ValueError("MarketPanel has zero trading days.")
        if as_of_date is None or as_of_date.strip().lower() == "latest":
            return self.n_days - 1
        target = normalize_trade_date(as_of_date)
        idx = int(np.searchsorted(self.dates, target, side="right")) - 1
        if idx < 0:
            raise ValueError(
                f"as_of_date={target} precedes earliest available date {self.dates[0]}."
            )
        return idx

    def slice_as_of(self, as_of_date: Optional[str]) -> "MarketPanel":
        """Physically truncate all arrays to dates <= as_of_date (Time-Machine isolation)."""
        end_idx = self.date_index(as_of_date) + 1
        return self.slice_by_indices(0, end_idx)

    def slice_date_range(
        self, start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> "MarketPanel":
        """Slice panel to inclusive [start_date, end_date] range."""
        start_idx = 0
        if start_date is not None:
            s_norm = normalize_trade_date(start_date)
            start_idx = int(np.searchsorted(self.dates, s_norm, side="left"))
        end_idx = self.n_days
        if end_date is not None:
            end_idx = self.date_index(end_date) + 1
        if start_idx >= end_idx:
            raise ValueError(
                f"Empty date slice [{start_date}, {end_date}] on range [{self.dates[0]}, {self.dates[-1]}]."
            )
        return self.slice_by_indices(start_idx, end_idx)

    def slice_by_indices(self, start_idx: int, end_idx: int) -> "MarketPanel":
        sliced_st_daily = (
            self.is_st_daily[start_idx:end_idx].copy() if self.is_st_daily is not None else None
        )
        sliced_open_tradable = (
            self.open_tradable[start_idx:end_idx].copy() if self.open_tradable is not None else None
        )
        # Recompute 1D is_st view at slice end so future ST status never leaks into historical slices.
        if sliced_st_daily is not None and sliced_st_daily.shape[0] > 0:
            sliced_is_st = sliced_st_daily[-1].copy()
        else:
            sliced_is_st = self.is_st.copy()
        return MarketPanel(
            dates=self.dates[start_idx:end_idx].copy(),
            symbols=self.symbols.copy(),
            names=self.names.copy(),
            industries=self.industries.copy(),
            list_dates=self.list_dates.copy(),
            fields={k: v[start_idx:end_idx].copy() for k, v in self.fields.items()},
            tradable_buy=self.tradable_buy[start_idx:end_idx].copy(),
            tradable_sell=self.tradable_sell[start_idx:end_idx].copy(),
            is_suspended=self.is_suspended[start_idx:end_idx].copy(),
            is_st=sliced_is_st,
            is_limit_up=self.is_limit_up[start_idx:end_idx].copy(),
            is_limit_down=self.is_limit_down[start_idx:end_idx].copy(),
            is_new_listing=self.is_new_listing[start_idx:end_idx].copy(),
            metadata=dict(self.metadata),
            is_st_daily=sliced_st_daily,
            open_tradable=sliced_open_tradable,
        )


def _build_tradability_masks(
    dates: np.ndarray,
    symbols: np.ndarray,
    names: np.ndarray,
    list_dates: np.ndarray,
    raw_open: np.ndarray,
    raw_high: np.ndarray,
    raw_low: np.ndarray,
    raw_close: np.ndarray,
    raw_pre_close: np.ndarray,
    vol: np.ndarray,
    min_listing_days: int = 60,
    is_st_daily: Optional[np.ndarray] = None,
    trade_status: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    t_len, n_stocks = raw_close.shape
    is_st_static = np.array(
        [("ST" in str(nm).upper()) or ("退" in str(nm)) for nm in names],
        dtype=bool,
    )
    if is_st_daily is not None:
        # Use genuine daily ST matrix strictly per date so future ST never leaks backward into past dates.
        is_st_mat = np.asarray(is_st_daily, dtype=bool).copy()
        is_st = is_st_mat[-1].copy() if t_len > 0 else is_st_static.copy()
    else:
        is_st_mat = np.broadcast_to(is_st_static[None, :], (t_len, n_stocks)).copy()
        is_st = is_st_static

    # End-of-day suspension / invalid-bar indicator.
    is_suspended = (
        np.isnan(raw_close)
        | np.isnan(raw_open)
        | np.isnan(vol)
        | (vol <= 0.0)
        | (raw_close <= 0.0)
        | (raw_open <= 0.0)
    )
    if trade_status is not None:
        ts_open = np.asarray(trade_status, dtype=bool)
        is_suspended = is_suspended | (~ts_open)
        # Strictly causal 09:30 open availability: uses pre-market trade_status + raw_open only (never raw_close/vol).
        open_unavailable = (~ts_open) | np.isnan(raw_open) | (raw_open <= 0.0)
    else:
        # Daily-bar fallback without explicit pre-market tradestatus: still never reads 15:00 raw_close.
        open_unavailable = np.isnan(raw_open) | (raw_open <= 0.0) | np.isnan(vol) | (vol <= 0.0)

    # Approximate calendar-day age check without lookahead.
    # For unknown/blank IPO dates, fail closed during the stock's first `min_listing_days` observed calendar days.
    date_dt = pd.to_datetime(dates, format="%Y%m%d", errors="coerce").to_numpy(dtype="datetime64[D]")
    list_dt = pd.to_datetime(list_dates, format="%Y%m%d", errors="coerce").to_numpy(dtype="datetime64[D]")
    is_new_listing = np.zeros((t_len, n_stocks), dtype=bool)
    valid_list = ~np.isnat(list_dt)
    if np.any(valid_list):
        age_days = (date_dt[:, None] - list_dt[None, valid_list]).astype("timedelta64[D]").astype(np.int64)
        is_new_listing[:, valid_list] = age_days < int(min_listing_days)
    missing_list = ~valid_list
    if np.any(missing_list) and t_len > 0:
        for j in np.where(missing_list)[0]:
            obs_idx = np.where(np.isfinite(raw_open[:, j]) & (raw_open[:, j] > 0.0))[0]
            if obs_idx.size > 0 and not np.isnat(date_dt[obs_idx[0]]):
                age_j = (date_dt - date_dt[obs_idx[0]]).astype("timedelta64[D]").astype(np.int64)
                is_new_listing[:, j] = age_j < int(min_listing_days)

    # Compute per-(t, i) board limit pct using point-in-time daily ST status and effective rule date.
    base_limits = np.array(
        [board_limit_pct(str(sym), False) for sym in symbols],
        dtype=np.float64,
    )[None, :]
    st_limits_pre = np.array(
        [board_limit_pct(str(sym), True, trade_date="20250101") for sym in symbols],
        dtype=np.float64,
    )[None, :]
    st_limits_post = np.array(
        [board_limit_pct(str(sym), True, trade_date=MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE) for sym in symbols],
        dtype=np.float64,
    )[None, :]
    is_post_st_rule = (np.asarray(dates, dtype=str) >= MAIN_BOARD_ST_10PCT_EFFECTIVE_DATE)[:, None]
    st_limits = np.where(is_post_st_rule, st_limits_post, st_limits_pre)
    limits = np.where(is_st_mat, st_limits, base_limits)

    valid_pre = np.isfinite(raw_pre_close) & (raw_pre_close > 0.0)
    # Exact 0.01 RMB exchange half-up tick rounding for A-share limit prices (also supports unrounded synthetic floats).
    exact_up = np.where(valid_pre, raw_pre_close * (1.0 + limits), np.nan)
    exact_down = np.where(valid_pre, raw_pre_close * (1.0 - limits), np.nan)
    tick_up = np.where(valid_pre, np.floor(exact_up * 100.0 + 0.5 + 1e-9) / 100.0, np.nan)
    tick_down = np.where(valid_pre, np.floor(exact_down * 100.0 + 0.5 + 1e-9) / 100.0, np.nan)
    thresh_up = np.minimum(tick_up, exact_up) - 1e-4
    thresh_down = np.maximum(tick_down, exact_down) + 1e-4

    # Strictly causal 09:30 call-auction limit checks: depend ONLY on execution-day raw_open vs raw_pre_close.
    # Never use 15:00 raw_close to retroactively block a 09:30 open order (eliminates intraday lookahead bias).
    open_limit_up = valid_pre & np.isfinite(raw_open) & (raw_open >= thresh_up)
    open_limit_down = valid_pre & np.isfinite(raw_open) & (raw_open <= thresh_down)

    # Full-day close/open limit flags preserved for end-of-day risk badges (e.g. scorer as_of_date close).
    close_limit_up = (
        valid_pre & np.isfinite(raw_close) & (raw_close >= thresh_up) & (raw_close >= raw_high - 1e-6)
    )
    close_limit_down = (
        valid_pre & np.isfinite(raw_close) & (raw_close <= thresh_down) & (raw_close <= raw_low + 1e-6)
    )
    is_limit_up = close_limit_up | open_limit_up
    is_limit_down = close_limit_down | open_limit_down

    tradable_buy = (~open_unavailable) & (~is_st_mat) & (~is_new_listing) & (~open_limit_up)
    tradable_sell = (~open_unavailable) & (~open_limit_down)

    return {
        "is_st": is_st,
        "is_st_daily": is_st_mat,
        "open_tradable": ~open_unavailable,
        "is_suspended": is_suspended,
        "is_new_listing": is_new_listing,
        "is_limit_up": is_limit_up,
        "is_limit_down": is_limit_down,
        "tradable_buy": tradable_buy,
        "tradable_sell": tradable_sell,
    }


def compute_causal_adj_factor(
    raw_close: np.ndarray,
    raw_pre_close: np.ndarray,
    *,
    init_adj_factor: Optional[np.ndarray] = None,
    init_prev_close: Optional[np.ndarray] = None,
    dates: Optional[np.ndarray] = None,
    max_calendar_gap_days: int = 14,
) -> np.ndarray:
    """Build strictly causal backward-adjusted (HFQ) factor from consecutive unadjusted close vs pre_close.

    On consecutive trading bars, `raw_close[t-1] / raw_pre_close[t]` captures the exact ex-dividend/split
    adjustment ratio using only information available at day t open (zero lookahead). Missing bars or
    multi-week market-wide date gaps (> `max_calendar_gap_days`) break the previous-close chain so data
    gaps are never misclassified as corporate actions.
    """
    t_len, n_stocks = raw_close.shape
    out = np.ones((t_len, n_stocks), dtype=np.float64)
    if t_len == 0:
        return out

    date_dt: Optional[np.ndarray] = None
    if dates is not None and len(dates) == t_len:
        date_dt = pd.to_datetime(dates, format="%Y%m%d", errors="coerce").to_numpy(dtype="datetime64[D]")

    cur_af = (
        np.where(np.isfinite(init_adj_factor) & (init_adj_factor > 0.0), init_adj_factor, 1.0).astype(
            np.float64, copy=True
        )
        if init_adj_factor is not None
        else np.ones(n_stocks, dtype=np.float64)
    )
    prev_close = (
        np.where(np.isfinite(init_prev_close) & (init_prev_close > 0.0), init_prev_close, np.nan).astype(
            np.float64, copy=True
        )
        if init_prev_close is not None
        else np.full(n_stocks, np.nan, dtype=np.float64)
    )

    for t in range(t_len):
        if date_dt is not None and t > 0 and not np.isnat(date_dt[t]) and not np.isnat(date_dt[t - 1]):
            gap_days = int((date_dt[t] - date_dt[t - 1]).astype("timedelta64[D]").astype(np.int64))
            if gap_days > int(max_calendar_gap_days):
                prev_close = np.full(n_stocks, np.nan, dtype=np.float64)
        pre_t = raw_pre_close[t]
        valid = np.isfinite(prev_close) & (prev_close > 0.0) & np.isfinite(pre_t) & (pre_t > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(valid, prev_close / pre_t, 1.0)
        is_ex = valid & (np.abs(ratio - 1.0) > 1e-4) & (ratio > 0.1) & (ratio < 10.0)
        cur_af = np.where(is_ex, cur_af * ratio, cur_af)
        out[t] = cur_af
        close_t = raw_close[t]
        has_close = np.isfinite(close_t) & (close_t > 0.0)
        # Missing bar resets prev_close to NaN so data gaps cannot trigger spurious adjustments on later days.
        prev_close = np.where(has_close, close_t, np.nan)

    return out


def compute_causal_dv_ttm(
    dates: np.ndarray,
    symbols: np.ndarray,
    raw_close: np.ndarray,
    dividend_records: Optional[Mapping[str, Sequence[Tuple[object, ...]]]],
) -> np.ndarray:
    """Compute strictly causal trailing-12-month cash dividend yield (%) from corporate action events.

    Each event record is `(ex_date, cash_ps)` or `(ex_date, cash_ps, share_mult)`, where:
      - `cash_ps`: pre-tax cash dividend per pre-ex share (RMB),
      - `share_mult`: `1.0 + stock_dividend_ps + reserve_to_stock_ps` (share count multiplier >= 1.0).

    Share multipliers are tracked strictly along the chronological event timeline (window-invariant even
    for events occurring before `dates[0]`), so pure cash dividends are never shrunk by price `adj_factor`
    while stock splits / bonus shares accurately scale prior per-share dividends via `pre_share / share_cum[t]`.
    Stocks omitted from `dividend_records` (or mapped to `None`) remain `NaN` (unknown).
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

        parsed: List[Tuple[str, np.datetime64, float, float]] = []
        for rec in recs:
            if len(rec) < 2:
                continue
            ex_str = str(rec[0]).strip().replace("-", "").replace("/", "")
            if len(ex_str) != 8 or not ex_str.isdigit():
                continue
            ex_dt = pd.to_datetime(ex_str, format="%Y%m%d", errors="coerce")
            if pd.isna(ex_dt):
                continue
            try:
                cash_ps = float(rec[1])
                share_mult = float(rec[2]) if len(rec) >= 3 and rec[2] is not None else 1.0
            except (TypeError, ValueError):
                continue
            if not np.isfinite(cash_ps) or cash_ps < 0.0:
                cash_ps = 0.0
            if not np.isfinite(share_mult) or share_mult <= 0.0:
                share_mult = 1.0
            parsed.append((ex_str, np.datetime64(ex_dt.date(), "D"), cash_ps, share_mult))

        # Track cumulative share multiplier along the full event timeline (window-invariant for pre-panel events).
        sorted_events = sorted(parsed, key=lambda x: x[0])
        running_share = 1.0
        share_cum = np.ones(t_len, dtype=np.float64)
        events_with_pre: List[Tuple[np.datetime64, float, float]] = []
        for _ex_str, ex_day, cash_ps, sm in sorted_events:
            pre_share = running_share
            if sm != 1.0:
                running_share *= sm
                share_cum = np.where(date_dt >= ex_day, share_cum * sm, share_cum)
            if cash_ps > 0.0:
                events_with_pre.append((ex_day, cash_ps, pre_share))

        ttm_div = np.zeros(t_len, dtype=np.float64)
        for ex_day, cash_ps, pre_share in events_with_pre:
            delta_days = (date_dt - ex_day).astype("timedelta64[D]").astype(np.int64)
            in_win = (delta_days >= 0) & (delta_days < 365)
            if np.any(in_win):
                with np.errstate(divide="ignore", invalid="ignore"):
                    scale = np.where(share_cum[in_win] > 0.0, pre_share / share_cum[in_win], 1.0)
                ttm_div[in_win] += cash_ps * scale

        with np.errstate(divide="ignore", invalid="ignore"):
            dv_ttm[:, j] = np.where(valid_close, (ttm_div / raw_close[:, j]) * 100.0, np.nan)
    return dv_ttm


def compute_causal_volume_ratio(volume: np.ndarray, window: int = 5) -> np.ndarray:
    """Compute strictly causal A-share volume ratio: volume[t] / mean(prior `window` active trading days)."""
    t_len, n_stocks = volume.shape
    out = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
    w = max(1, int(window))
    for j in range(n_stocks):
        col = volume[:, j]
        hist: List[float] = []
        for t in range(t_len):
            v = float(col[t])
            if np.isfinite(v) and v > 0.0:
                if hist:
                    denom = float(np.mean(hist[-w:]))
                    if denom > 0.0:
                        out[t, j] = v / denom
                hist.append(v)
    return out


def estimate_causal_circ_mv(
    raw_close: np.ndarray,
    volume: np.ndarray,
    amount: np.ndarray,
    turnover: np.ndarray,
) -> np.ndarray:
    """Causally derive circulating market cap (in 10,000 RMB / 万元) from volume/amount & turnover (%).

    Panel units: `volume` in lots (100 shares), `amount` in thousand RMB (千元), `turnover` in %.
    Exact identity: float_shares = (volume * 100) / (turnover / 100), so
    circ_mv (10,000 RMB) = float_shares * raw_close / 10000 = (volume * raw_close) / turnover.
    Falls back to `(amount * 10.0) / turnover` when raw_close/volume is missing, and causally
    forward-fills across suspended/zero-turnover days using price ratios (zero lookahead).
    """
    t_len, n_stocks = raw_close.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        valid_turn = np.isfinite(turnover) & (turnover > 1e-4)
        from_vol = np.where(
            valid_turn & np.isfinite(volume) & (volume > 0.0) & np.isfinite(raw_close) & (raw_close > 0.0),
            (volume * raw_close) / turnover,
            np.nan,
        )
        from_amt = np.where(
            valid_turn & np.isfinite(amount) & (amount > 0.0),
            (amount * 10.0) / turnover,
            np.nan,
        )
    est = np.where(np.isfinite(from_vol) & (from_vol > 0.0), from_vol, from_amt)

    # Causal forward-fill on suspended / zero-turnover days scaled by raw_close change.
    out = est.copy()
    last_mv = np.full(n_stocks, np.nan, dtype=np.float64)
    last_close = np.full(n_stocks, np.nan, dtype=np.float64)
    for t in range(t_len):
        cur_mv = out[t]
        cur_c = raw_close[t]
        has_mv = np.isfinite(cur_mv) & (cur_mv > 0.0)
        has_c = np.isfinite(cur_c) & (cur_c > 0.0)
        need_fill = (~has_mv) & np.isfinite(last_mv) & (last_mv > 0.0)
        if np.any(need_fill):
            can_scale = need_fill & has_c & np.isfinite(last_close) & (last_close > 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                filled = np.where(can_scale, last_mv * (cur_c / last_close), last_mv)
            out[t] = np.where(need_fill, filled, cur_mv)
            cur_mv = out[t]
            has_mv = np.isfinite(cur_mv) & (cur_mv > 0.0)
        last_mv = np.where(has_mv, cur_mv, last_mv)
        last_close = np.where(has_c, cur_c, last_close)
    return out


def _compute_derived_fields(fields: Dict[str, np.ndarray]) -> None:
    close = fields["close"]
    prev_close = np.vstack([np.full((1, close.shape[1]), np.nan), close[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        fields["returns"] = np.where(prev_close > 0.0, close / prev_close - 1.0, np.nan)

    # Causally backfill missing/non-positive 5-day volume_ratio using unified validity mask (zero lookahead).
    vol = fields.get("volume")
    if vol is not None:
        vr_existing = fields.get("volume_ratio")
        valid_vr = None if vr_existing is None else (np.isfinite(vr_existing) & (vr_existing > 0.0))
        if valid_vr is None or not np.all(valid_vr):
            vr_est = compute_causal_volume_ratio(vol, window=5)
            fields["volume_ratio"] = vr_est if valid_vr is None else np.where(valid_vr, vr_existing, vr_est)

    # Causally backfill missing/non-positive circ_mv using unified validity mask so future NaNs never alter past values.
    raw_close = fields.get("raw_close", close)
    amount = fields.get("amount")
    turnover = fields.get("turnover")
    if turnover is None:
        turnover = fields.get("turnover_free")

    circ_mv = fields.get("circ_mv")
    valid_circ = None if circ_mv is None else (np.isfinite(circ_mv) & (circ_mv > 0.0))
    if (
        (valid_circ is None or not np.all(valid_circ))
        and vol is not None
        and amount is not None
        and turnover is not None
    ):
        circ_est = estimate_causal_circ_mv(raw_close, vol, amount, turnover)
        circ_mv = circ_est if valid_circ is None else np.where(valid_circ, circ_mv, circ_est)
        fields["circ_mv"] = circ_mv

    if circ_mv is not None:
        total_mv = fields.get("total_mv")
        if total_mv is not None:
            # Only fill gaps in total_mv when an earlier causal total_mv / circ_mv ratio was actually observed;
            # never fabricate total_mv by silently copying circ_mv when total share count is unavailable.
            valid_tot = np.isfinite(total_mv) & (total_mv > 0.0)
            if np.any(valid_tot) and not np.all(valid_tot):
                t_len, n_stocks = circ_mv.shape
                filled_tot = total_mv.copy()
                last_ratio = np.full(n_stocks, np.nan, dtype=np.float64)
                for t in range(t_len):
                    c_t = circ_mv[t]
                    tot_t = filled_tot[t]
                    c_ok = np.isfinite(c_t) & (c_t > 0.0)
                    tot_ok = np.isfinite(tot_t) & (tot_t > 0.0)
                    both = tot_ok & c_ok
                    with np.errstate(divide="ignore", invalid="ignore"):
                        last_ratio = np.where(both, tot_t / c_t, last_ratio)
                    can_fill = (~tot_ok) & c_ok & np.isfinite(last_ratio) & (last_ratio > 0.0)
                    if np.any(can_fill):
                        filled_tot[t] = np.where(can_fill, c_t * last_ratio, tot_t)
                fields["total_mv"] = filled_tot

        with np.errstate(divide="ignore", invalid="ignore"):
            fields["log_mv"] = np.where(np.isfinite(circ_mv) & (circ_mv > 0.0), np.log(circ_mv), np.nan)
    else:
        fields["log_mv"] = np.full_like(close, np.nan)


def load_panel_from_sqlite(
    db_path: str | Path,
    *,
    table: str = "a_share_daily_all",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    symbols: Optional[Sequence[str]] = None,
    top_n_liquid: Optional[int] = None,
    min_listing_days: int = 60,
    as_of_date: Optional[str] = None,
) -> MarketPanel:
    """Load an aligned A-share MarketPanel from a local Tushare/BaoStock SQLite database.

    When `as_of_date` is supplied, caps `end_date` to `as_of_date` BEFORE top-N liquidity selection
    so future trading activity cannot contaminate historical universe membership.
    """
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite market database not found: {path}")

    eff_end = end_date
    if as_of_date is not None:
        as_of_norm = normalize_trade_date(as_of_date)
        eff_end = min(normalize_trade_date(eff_end), as_of_norm) if eff_end else as_of_norm

    with sqlite3.connect(str(path)) as conn:
        available_cols = {
            r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        desired_cols = [
            "ts_code",
            "trade_date",
            "open",
            "high",
            "low",
            "close",
            "pre_close",
            "pct_chg",
            "vol",
            "amount",
            "adj_factor",
            "turnover_rate",
            "turnover_rate_f",
            "volume_ratio",
            "pe_ttm",
            "pb",
            "ps_ttm",
            "dv_ttm",
            "total_mv",
            "circ_mv",
        ]
        select_cols = [c for c in desired_cols if c in available_cols]

        clauses: List[str] = []
        params: List[object] = []
        if start_date:
            clauses.append("trade_date >= ?")
            params.append(normalize_trade_date(start_date))
        if eff_end:
            clauses.append("trade_date <= ?")
            params.append(normalize_trade_date(eff_end))

        selected_symbols: Optional[List[str]] = None
        if symbols:
            selected_symbols = sorted({normalize_ts_code(s) for s in symbols if s.strip()})
        elif top_n_liquid is not None and top_n_liquid > 0:
            # Select top-N liquid stocks using median daily amount within the requested range.
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            liq_sql = (
                f"SELECT ts_code, AVG(COALESCE(amount, 0.0)) AS avg_amt, COUNT(*) AS cnt "
                f"FROM {table} {where_sql} "
                f"GROUP BY ts_code ORDER BY avg_amt DESC LIMIT ?"
            )
            rows = conn.execute(liq_sql, [*params, int(top_n_liquid)]).fetchall()
            selected_symbols = sorted(str(r[0]) for r in rows)

        if selected_symbols is not None:
            placeholders = ",".join("?" for _ in selected_symbols)
            clauses.append(f"ts_code IN ({placeholders})")
            params.extend(selected_symbols)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {', '.join(select_cols)} FROM {table} {where_sql} ORDER BY trade_date, ts_code"
        df = pd.read_sql_query(sql, conn, params=params)

        if df.empty:
            raise ValueError(f"No rows returned from {path} with filters {clauses}.")

        has_universe = (
            conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='stock_universe'"
            ).fetchone()[0]
            > 0
        )
        uni_df = (
            pd.read_sql_query(
                "SELECT ts_code, name, industry, list_date FROM stock_universe",
                conn,
            )
            if has_universe
            else pd.DataFrame(columns=["ts_code", "name", "industry", "list_date"])
        )

    df["trade_date"] = df["trade_date"].astype(str)
    df["ts_code"] = df["ts_code"].astype(str)

    dates = np.sort(df["trade_date"].unique())
    sym_arr = np.sort(df["ts_code"].unique())
    t_len, n_stocks = len(dates), len(sym_arr)

    date_map = {d: i for i, d in enumerate(dates)}
    sym_map = {s: i for i, s in enumerate(sym_arr)}
    t_idx = df["trade_date"].map(date_map).to_numpy(dtype=np.int64)
    s_idx = df["ts_code"].map(sym_map).to_numpy(dtype=np.int64)

    def _pivot_col(col_name: str, default: float = np.nan) -> np.ndarray:
        mat = np.full((t_len, n_stocks), default, dtype=np.float64)
        if col_name in df.columns:
            vals = pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=np.float64)
            mat[t_idx, s_idx] = vals
        return mat

    raw_open = _pivot_col("open")
    raw_high = _pivot_col("high")
    raw_low = _pivot_col("low")
    raw_close = _pivot_col("close")
    raw_pre_close = _pivot_col("pre_close")
    vol = _pivot_col("vol")
    amount = _pivot_col("amount")
    adj_factor = _pivot_col("adj_factor", default=1.0)
    adj_factor = np.where(np.isfinite(adj_factor) & (adj_factor > 0.0), adj_factor, 1.0)

    # Zero-lookahead backward-adjusted (HFQ) prices: raw_price * adj_factor[t]
    adj_open = raw_open * adj_factor
    adj_high = raw_high * adj_factor
    adj_low = raw_low * adj_factor
    adj_close = raw_close * adj_factor
    # Tushare convention: vol is in lots (100 shares), amount is in thousand RMB -> raw_vwap = amount * 10 / vol
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_vwap = np.where((vol > 0.0) & (amount > 0.0), amount * 10.0 / vol, raw_close)
    adj_vwap = raw_vwap * adj_factor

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
        "pct_chg": _pivot_col("pct_chg"),
        "turnover": _pivot_col("turnover_rate"),
        "turnover_free": _pivot_col("turnover_rate_f"),
        "volume_ratio": _pivot_col("volume_ratio"),
        "pe_ttm": _pivot_col("pe_ttm"),
        "pb": _pivot_col("pb"),
        "ps_ttm": _pivot_col("ps_ttm"),
        "dv_ttm": _pivot_col("dv_ttm"),
        "total_mv": _pivot_col("total_mv"),
        "circ_mv": _pivot_col("circ_mv"),
    }
    _compute_derived_fields(fields)

    uni_map = uni_df.drop_duplicates(subset=["ts_code"]).set_index("ts_code")
    names = np.array(
        [
            str(uni_map.at[s, "name"]) if s in uni_map.index and pd.notna(uni_map.at[s, "name"]) else s
            for s in sym_arr
        ],
        dtype=object,
    )
    industries = np.array(
        [
            str(uni_map.at[s, "industry"])
            if s in uni_map.index and pd.notna(uni_map.at[s, "industry"]) and str(uni_map.at[s, "industry"]).strip()
            else "Unknown"
            for s in sym_arr
        ],
        dtype=object,
    )
    list_dates = np.array(
        [
            str(uni_map.at[s, "list_date"])
            if s in uni_map.index and pd.notna(uni_map.at[s, "list_date"])
            else "19900101"
            for s in sym_arr
        ],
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
        min_listing_days=min_listing_days,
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
        metadata={
            "source": str(path),
            "table": table,
            "has_daily_st": False,
            "pit_disclosures": {
                "universe_selection": (
                    f"top_{top_n_liquid}_liquid_capped_at_{eff_end}"
                    if (top_n_liquid and eff_end)
                    else ("top_n_liquid_full_loaded_window" if top_n_liquid else "explicit_symbols")
                ),
                "st_status": "static_name_fallback_without_daily_st_history",
            },
        },
        is_st_daily=masks["is_st_daily"],
        open_tradable=masks["open_tradable"],
    )


def make_synthetic_panel(
    *,
    n_days: int = 240,
    n_stocks: int = 60,
    seed: int = 42,
    plant_reversal_signal: bool = True,
) -> MarketPanel:
    """Create a deterministic synthetic A-share panel (including ST, suspensions, and limit moves) for fast tests."""
    rng = np.random.default_rng(seed)
    dates_dt = pd.bdate_range("2024-01-02", periods=n_days)
    dates = np.array([d.strftime("%Y%m%d") for d in dates_dt], dtype=object)

    symbols = np.array(
        [
            f"{600000 + i:06d}.SH" if i % 2 == 0 else f"{1 + i:06d}.SZ"
            for i in range(n_stocks)
        ],
        dtype=object,
    )
    industries_pool = ["银行", "白酒", "半导体", "医药", "新能源", "化工"]
    industries = np.array([industries_pool[i % len(industries_pool)] for i in range(n_stocks)], dtype=object)
    names = np.array(
        [f"*ST测试{i}" if i == n_stocks - 1 else f"测试股{i:02d}" for i in range(n_stocks)],
        dtype=object,
    )
    list_dates = np.array(
        ["20240601" if i == n_stocks - 2 else "20150101" for i in range(n_stocks)],
        dtype=object,
    )

    # Generate realistic correlated returns with an optional short-term mean-reversion signal.
    market_ret = rng.normal(0.0003, 0.011, size=(n_days, 1))
    idio = rng.normal(0.0, 0.018, size=(n_days, n_stocks))
    rets = np.zeros((n_days, n_stocks), dtype=np.float64)
    rets[0] = market_ret[0] + idio[0]
    for t in range(1, n_days):
        rev = -0.18 * rets[t - 1] if plant_reversal_signal else 0.0
        rets[t] = np.clip(market_ret[t] + idio[t] + rev, -0.098, 0.098)

    # Plant explicit limit-up and limit-down days on stock 0 and stock 1 for unit tests.
    if n_days > 40 and n_stocks >= 4:
        rets[25, 0] = 0.100
        rets[30, 1] = -0.100

    raw_close = np.zeros((n_days, n_stocks), dtype=np.float64)
    raw_close[0] = rng.uniform(8.0, 80.0, size=n_stocks)
    for t in range(1, n_days):
        raw_close[t] = raw_close[t - 1] * (1.0 + rets[t])

    raw_pre_close = np.vstack([raw_close[0:1] / (1.0 + rets[0:1]), raw_close[:-1]])
    raw_open = raw_pre_close * (1.0 + rng.normal(0.0, 0.004, size=(n_days, n_stocks)))
    # Ensure planted limit-up/down bars look like real limit boards.
    if n_days > 40 and n_stocks >= 4:
        raw_open[25, 0] = raw_close[25, 0]
        raw_open[30, 1] = raw_close[30, 1]

    raw_high = np.maximum(raw_open, raw_close) * (1.0 + np.abs(rng.normal(0.0, 0.008, size=(n_days, n_stocks))))
    raw_low = np.minimum(raw_open, raw_close) * (1.0 - np.abs(rng.normal(0.0, 0.008, size=(n_days, n_stocks))))
    if n_days > 40 and n_stocks >= 4:
        raw_high[25, 0] = raw_close[25, 0]
        raw_low[30, 1] = raw_close[30, 1]

    vol = rng.uniform(5e4, 8e5, size=(n_days, n_stocks))
    # Plant a 3-day suspension on stock 2.
    if n_days > 40 and n_stocks >= 4:
        vol[20:23, 2] = 0.0

    amount = vol * raw_close / 10.0
    adj_factor = np.ones((n_days, n_stocks), dtype=np.float64)
    circ_mv = rng.lognormal(mean=14.0, sigma=1.1, size=(1, n_stocks)) * (raw_close / raw_close[0:1])
    turnover = rng.uniform(0.3, 6.0, size=(n_days, n_stocks))
    pe_ttm = rng.uniform(6.0, 45.0, size=(n_days, n_stocks))
    pb = rng.uniform(0.6, 8.0, size=(n_days, n_stocks))
    ps_ttm = rng.uniform(0.8, 12.0, size=(n_days, n_stocks))
    dv_ttm = rng.uniform(0.0, 6.0, size=(n_days, n_stocks))

    fields: Dict[str, np.ndarray] = {
        "open": raw_open.copy(),
        "high": raw_high.copy(),
        "low": raw_low.copy(),
        "close": raw_close.copy(),
        "vwap": raw_close.copy(),
        "raw_open": raw_open,
        "raw_high": raw_high,
        "raw_low": raw_low,
        "raw_close": raw_close,
        "raw_pre_close": raw_pre_close,
        "volume": vol,
        "amount": amount,
        "adj_factor": adj_factor,
        "pct_chg": rets * 100.0,
        "turnover": turnover,
        "turnover_free": turnover * 1.2,
        "volume_ratio": rng.uniform(0.5, 2.5, size=(n_days, n_stocks)),
        "pe_ttm": pe_ttm,
        "pb": pb,
        "ps_ttm": ps_ttm,
        "dv_ttm": dv_ttm,
        "total_mv": circ_mv * 1.15,
        "circ_mv": circ_mv,
    }
    _compute_derived_fields(fields)

    masks = _build_tradability_masks(
        dates=dates,
        symbols=symbols,
        names=names,
        list_dates=list_dates,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        raw_pre_close=raw_pre_close,
        vol=vol,
        min_listing_days=60,
    )

    return MarketPanel(
        dates=dates,
        symbols=symbols,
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
        metadata={"source": "synthetic", "seed": str(seed)},
        is_st_daily=masks["is_st_daily"],
        open_tradable=masks["open_tradable"],
    )


def save_panel_npz(panel: MarketPanel, path: str | Path) -> Path:
    """Persist a MarketPanel to a fast compressed .npz snapshot (loads in ~0.1s) with schema metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(panel.metadata)
    meta.setdefault("panel_schema_version", PANEL_SCHEMA_VERSION)
    meta.setdefault("tradability_policy", "open_auction_v2")
    meta.setdefault("price_adjustment_policy", "causal_hfq_v2")
    payload: Dict[str, np.ndarray] = {
        "__dates__": np.asarray(panel.dates, dtype=str),
        "__symbols__": np.asarray(panel.symbols, dtype=str),
        "__names__": np.asarray(panel.names, dtype=str),
        "__industries__": np.asarray(panel.industries, dtype=str),
        "__list_dates__": np.asarray(panel.list_dates, dtype=str),
        "__tradable_buy__": panel.tradable_buy.astype(bool),
        "__tradable_sell__": panel.tradable_sell.astype(bool),
        "__is_suspended__": panel.is_suspended.astype(bool),
        "__is_st__": panel.is_st.astype(bool),
        "__is_limit_up__": panel.is_limit_up.astype(bool),
        "__is_limit_down__": panel.is_limit_down.astype(bool),
        "__is_new_listing__": panel.is_new_listing.astype(bool),
        "__metadata_json__": np.asarray(json.dumps(meta, ensure_ascii=False, sort_keys=True), dtype=str),
    }
    if panel.is_st_daily is not None:
        payload["__is_st_daily__"] = panel.is_st_daily.astype(bool)
    if panel.open_tradable is not None:
        payload["__open_tradable__"] = panel.open_tradable.astype(bool)
    for k, arr in panel.fields.items():
        payload[f"field__{k}"] = arr.astype(np.float32)
    np.savez_compressed(str(out_path), **payload)
    return out_path


def load_panel_npz(path: str | Path) -> MarketPanel:
    """Load a MarketPanel saved with `save_panel_npz`, preserving schema metadata and flagging legacy v1 snapshots."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"MarketPanel snapshot not found: {in_path}")
    with np.load(str(in_path), allow_pickle=False) as data:
        fields = {
            k[len("field__") :]: data[k].astype(np.float64)
            for k in data.files
            if k.startswith("field__")
        }
        if "__metadata_json__" in data.files:
            try:
                loaded_meta = json.loads(str(data["__metadata_json__"].item()))
                meta = {str(k): str(v) for k, v in loaded_meta.items()}
            except (ValueError, TypeError):
                meta = {}
        else:
            meta = {
                "panel_schema_version": "1",
                "legacy_snapshot_warning": (
                    "Snapshot predates schema v2 (causal HFQ & open-auction masks); "
                    "rebuild via scripts/fetch_ashare_data.py."
                ),
            }
        meta.setdefault("source", str(in_path))
        meta["path"] = str(in_path)
        meta["format"] = "npz"
        return MarketPanel(
            dates=data["__dates__"].astype(object),
            symbols=data["__symbols__"].astype(object),
            names=data["__names__"].astype(object),
            industries=data["__industries__"].astype(object),
            list_dates=data["__list_dates__"].astype(object),
            fields=fields,
            tradable_buy=data["__tradable_buy__"].astype(bool),
            tradable_sell=data["__tradable_sell__"].astype(bool),
            is_suspended=data["__is_suspended__"].astype(bool),
            is_st=data["__is_st__"].astype(bool),
            is_limit_up=data["__is_limit_up__"].astype(bool),
            is_limit_down=data["__is_limit_down__"].astype(bool),
            is_new_listing=data["__is_new_listing__"].astype(bool),
            metadata=meta,
            is_st_daily=data["__is_st_daily__"].astype(bool) if "__is_st_daily__" in data.files else None,
            open_tradable=data["__open_tradable__"].astype(bool) if "__open_tradable__" in data.files else None,
        )


def available_fields(panel: MarketPanel) -> Iterable[str]:
    return sorted(panel.fields.keys())
