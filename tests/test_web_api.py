"""Tests for FastAPI web analytics, 6-item zero-lookahead discipline checklist, pinyin search & REST API."""

from __future__ import annotations

import json
from pathlib import Path

from alphaforge.sandbox import make_synthetic_panel
from alphaforge.web.analytics import (
    StockSearchIndex,
    WatchlistStore,
    build_stock_detail,
    compute_discipline_checklist,
    compute_market_overview,
    generate_daily_digest,
    sanitize_json,
)


def test_discipline_checklist_zero_lookahead() -> None:
    panel = make_synthetic_panel(n_days=90, n_stocks=24, seed=42)
    sym = str(panel.symbols[0])
    as_of = str(panel.dates[60])

    c_before = compute_discipline_checklist(panel, sym, as_of)
    assert len(c_before) == 6
    assert all(item["status"] in {"pass", "warn", "fail", "unknown"} for item in c_before)

    # Perturb future bars strictly AFTER as_of — checklist must remain bit-identical!
    panel_future = make_synthetic_panel(n_days=90, n_stocks=24, seed=42)
    panel_future.fields["raw_close"][61:, :] *= 5.0
    panel_future.fields["returns"][61:, :] = 0.20
    panel_future.fields["turnover"][61:, :] *= 10.0

    c_after = compute_discipline_checklist(panel_future, sym, as_of)
    assert c_before == c_after


def test_market_overview_search_watchlist_and_digest(tmp_path: Path) -> None:
    panel = make_synthetic_panel(n_days=80, n_stocks=20, seed=7)
    as_of = str(panel.dates[65])

    ov = compute_market_overview(panel, as_of)
    assert ov["n_up"] + ov["n_flat"] + ov["n_down"] == panel.n_stocks
    assert "top_sectors" in ov and "bottom_sectors" in ov

    idx = StockSearchIndex(panel)
    sym0 = str(panel.symbols[0])
    hits = idx.search(sym0.split(".")[0], panel, as_of)
    assert hits and hits[0]["ts_code"] == sym0

    parsed = idx.parse_batch(f"{sym0}, {panel.names[1]}, UNKNOWN_999999")
    assert len(parsed["resolved"]) == 2
    assert parsed["unresolved"] == ["UNKNOWN_999999"]

    wl = WatchlistStore(tmp_path / "user.db")
    defaults = wl.ensure_defaults(panel)
    assert len(defaults) >= 3
    wl.add_codes([sym0, str(panel.symbols[1])])
    assert sym0 in wl.list_codes()

    detail = build_stock_detail(panel, sym0, as_of_date=as_of, reveal_horizon=5, lookback=30)
    # Strict JSON serializability (no NaN/Inf or NumPy scalars)
    encoded = json.dumps(sanitize_json(detail), allow_nan=False)
    assert sym0 in encoded

    digest = generate_daily_digest(panel, as_of_date=as_of, style="defensive_value", watchlist_codes=wl.list_codes())
    assert "智选量化" in digest["markdown"]
    assert "风险提示" in digest["markdown"]
