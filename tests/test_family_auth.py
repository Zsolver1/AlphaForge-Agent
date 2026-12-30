"""Tests for Version 2 Parents Mobile Edition (/family), DeepSeek Quota/Auth & Compact mmap Panel."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from fastapi.testclient import TestClient

from alphaforge.sandbox import (
    load_panel_compact,
    make_synthetic_panel,
    save_panel_compact,
)
from alphaforge.sandbox.panel import load_panel_npz, save_panel_npz
from alphaforge.web.analytics import build_family_steady_picks, build_family_stock_check
from alphaforge.web.auth import AuthStore, hash_password, verify_password
from alphaforge.web.server import create_app


def _make_panel_file(tmp_path: Path, *, seed: int = 42, n_days: int = 100, n_stocks: int = 24) -> Path:
    panel = make_synthetic_panel(n_days=n_days, n_stocks=n_stocks, seed=seed)
    npz_path = tmp_path / "family_panel.npz"
    save_panel_npz(panel, npz_path)
    return npz_path


# ---------------------------------------------------------------------------
# 1. Compact float32 + mmap Storage Parity & Anti-Lookahead
# ---------------------------------------------------------------------------


def test_compact_mmap_panel_roundtrip_and_zero_lookahead(tmp_path: Path) -> None:
    panel = make_synthetic_panel(n_days=90, n_stocks=30, seed=55)
    compact_dir = save_panel_compact(panel, tmp_path / "compact_panel", max_days=80)
    assert (compact_dir / "meta.json").exists()
    assert (compact_dir / "masks_packed.npy").exists()

    loaded = load_panel_compact(compact_dir)
    assert loaded.n_days == 80
    assert loaded.n_stocks == 30
    assert np.allclose(loaded.fields["close"], panel.fields["close"][-80:], rtol=1e-4, equal_nan=True)
    assert np.array_equal(loaded.tradable_buy, panel.tradable_buy[-80:])
    assert np.array_equal(loaded.is_st, panel.is_st)

    # Family stock check runs identically and strictly <= as_of_date (Two-Layer Five-Dimension)
    sym = str(loaded.symbols[0])
    as_of = str(loaded.dates[60])
    res_compact = build_family_stock_check(loaded, sym, as_of_date=as_of, lookback=30)
    assert len(res_compact["rules"]) == 5
    assert sum(int(r["weight"]) for r in res_compact["rules"]) == 100
    assert 0.0 <= res_compact["health"]["score"] <= 100.0
    assert res_compact["health"]["position_cap"]
    assert res_compact["health"]["action_guide"]

    # Perturb future bars after as_of on a fresh panel copy: family check MUST stay bit-identical!
    p_a = make_synthetic_panel(n_days=90, n_stocks=24, seed=77)
    p_b = make_synthetic_panel(n_days=90, n_stocks=24, seed=77)
    p_b.fields["raw_close"][61:, :] *= 8.0
    p_b.fields["close"][61:, :] *= 8.0
    p_b.fields["returns"][61:, :] = 0.25
    assert build_family_stock_check(p_a, str(p_a.symbols[0]), as_of_date=str(p_a.dates[60])) == build_family_stock_check(
        p_b, str(p_b.symbols[0]), as_of_date=str(p_b.dates[60])
    )


# ---------------------------------------------------------------------------
# 2. Conservative Two-Layer Five-Dimension Scientific Rules & Steady Picks
# ---------------------------------------------------------------------------


def test_family_conservative_rules_cap_st_loss_chasing_and_diversify_picks() -> None:
    panel = make_synthetic_panel(n_days=90, n_stocks=24, seed=13)
    d_idx = 70
    as_of = str(panel.dates[d_idx])

    # Last stock is planted *ST in make_synthetic_panel -> MUST trigger SAFETY cap <= 40!
    st_code = str(panel.symbols[-1])
    st_chk = build_family_stock_check(panel, st_code, as_of_date=as_of)
    assert st_chk["health"]["score"] <= 40.0
    assert st_chk["health"]["tier_code"] == "avoid"
    assert any(c["code"] == "SAFETY" for c in st_chk["health"]["hard_caps"])

    # Force stock 3 to be loss-making (PE = -12) -> MUST trigger LOSS cap <= 48!
    panel.fields["pe_ttm"][d_idx, 3] = -12.0
    loss_chk = build_family_stock_check(panel, str(panel.symbols[3]), as_of_date=as_of)
    assert loss_chk["health"]["score"] <= 48.0
    assert any(c["code"] == "LOSS" for c in loss_chk["health"]["hard_caps"])

    # Force stock 4 to surge +30% over 20D & +15% above MA5 -> MUST trigger OVERHEAT cap <= 55!
    panel.fields["raw_close"][d_idx, 4] = panel.fields["raw_close"][d_idx - 20, 4] * 1.32
    panel.fields["close"][d_idx, 4] = panel.fields["close"][d_idx - 20, 4] * 1.32
    chase_chk = build_family_stock_check(panel, str(panel.symbols[4]), as_of_date=as_of)
    assert chase_chk["health"]["score"] <= 55.0
    assert any(c["code"] == "OVERHEAT" for c in chase_chk["health"]["hard_caps"])

    # Force stock 5 to have unsustainable >100% payout ratio (PE=25, DV=5% -> 125%) -> cap <= 58!
    panel.fields["pe_ttm"][d_idx, 5] = 25.0
    panel.fields["dv_ttm"][d_idx, 5] = 5.0
    pay_chk = build_family_stock_check(panel, str(panel.symbols[5]), as_of_date=as_of)
    assert pay_chk["health"]["score"] <= 58.0
    assert any(c["code"] == "PAYOUT" for c in pay_chk["health"]["hard_caps"])

    # Steady picks MUST exclude ST, loss-making stock 3, chasing stock 4, and fake-high-yield stock 5
    picks = build_family_steady_picks(panel, as_of_date=as_of, mode="defensive_value", top_k=5)
    picked_codes = {it["ts_code"] for it in picks["items"]}
    assert st_code not in picked_codes
    assert str(panel.symbols[3]) not in picked_codes
    assert str(panel.symbols[4]) not in picked_codes
    assert str(panel.symbols[5]) not in picked_codes


# ---------------------------------------------------------------------------
# 3. Family Auth, DeepSeek Quota/Cooldown/Refund, Watchlist Isolation & Roles
# ---------------------------------------------------------------------------


def test_family_auth_deepseek_quota_cooldown_refund_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = hash_password("pass1234")
    assert verify_password("pass1234", h) is True
    assert verify_password("wrong", h) is False

    npz_path = _make_panel_file(tmp_path, seed=21)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-secret-xyz")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps(
            [
                {"username": "admin", "name": "管理员", "password": "adminpass", "role": "admin", "daily_limit": 50},
                {"username": "mama", "name": "妈妈", "password": "mamapass", "role": "member", "daily_limit": 2},
                {"username": "baba", "name": "爸爸", "password": "babapass", "role": "member", "daily_limit": 2},
            ]
        ),
    )

    fail_next = {"flag": False}
    captured_cfgs: List[Dict[str, str]] = []

    class _MockDeepSeekBackend:
        def __init__(self, cfg: Dict[str, str]) -> None:
            captured_cfgs.append(cfg)

        def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> Tuple[str, Dict[str, Any]]:
            if fail_next["flag"]:
                fail_next["flag"] = False
                raise RuntimeError("Upstream error with sk-deepseek-secret-xyz")
            return "• 现状小结：走势平稳，估值合理。\n• 风险提醒：留意大盘波动。\n• 稳健建议：仅供参考，切勿追高。", {"protocol": "chat"}

    app = create_app(
        data_path=str(npz_path),
        data_dir=str(tmp_path / "family_data"),
        api_token="",
        app_mode="family",
        session_secret="unit-test-secret-key-at-least-32-chars",
        global_daily_ai_limit=3,
        ai_cooldown_seconds=0.0,
        family_llm_factory=_MockDeepSeekBackend,
    )
    client = TestClient(app)

    # 1. Mode family serves family.html (with iOS & Android PWA tags) on both `/` and `/family`
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "家享诊股" in r_home.text
    assert "apple-touch-icon" in r_home.text
    assert "family-manifest.json" in r_home.text
    assert client.get("/family").status_code == 200
    manifest_res = client.get("/static/family-manifest.json")
    assert manifest_res.status_code == 200
    assert manifest_res.json()["display"] == "standalone"
    assert client.get("/static/icons/icon-180.png").status_code == 200
    assert client.get("/static/icons/icon-192.png").status_code == 200

    # 2. Anonymous user can inspect basic stock health & picks (Mode B!), with NO pre-populated watchlist stocks
    boot = client.get("/api/v1/bootstrap").json()
    as_of = boot["dates"][0]
    wl_pub = client.get(f"/api/v1/watchlist?as_of={as_of}").json()["items"]
    assert wl_pub == []
    search_items = client.get(f"/api/v1/stocks/search?q=&as_of={as_of}&limit=4").json()["items"]
    code0 = search_items[0]["ts_code"]
    code1 = search_items[1]["ts_code"]
    assert client.get(f"/api/v1/family/stocks/{code0}?as_of={as_of}").status_code == 200
    assert client.get(f"/api/v1/family/picks?as_of={as_of}").status_code == 200

    assert client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "能买吗"}).status_code == 401
    assert client.post("/api/v1/family/watchlist/toggle", json={"ts_code": code0}).status_code == 401
    # Pro routes and OpenAPI docs are NOT registered at all in family mode -> 404!
    assert client.post("/api/v1/backtests", json={"expression": "rank(-returns)"}).status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/api/v1/admin/users").status_code == 401

    # 3. Mama logs in -> receives HttpOnly session cookie, can use server-funded DeepSeek up to 2/day
    login_m = client.post("/api/v1/auth/login", json={"username": "mama", "password": "mamapass"})
    assert login_m.status_code == 200
    assert login_m.json()["user"]["username"] == "mama"
    assert "af_session=" in login_m.headers.get("set-cookie", "")

    # Member cannot access admin endpoints
    assert client.get("/api/v1/admin/users").status_code == 403
    assert client.post("/api/v1/market/reload").status_code == 403

    # Upstream failure refunds quota & redacts DeepSeek key!
    fail_next["flag"] = True
    r_err = client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "风险大吗", "as_of_date": as_of})
    assert r_err.status_code == 502
    assert "sk-deepseek-secret-xyz" not in r_err.json()["detail"]
    me_after_err = client.get("/api/v1/auth/me").json()
    assert me_after_err["user"]["ai_used_today"] == 0

    # Two successful calls consume mama's 2/2 daily quota
    r1 = client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "贵不贵", "as_of_date": as_of})
    assert r1.status_code == 200
    assert r1.json()["used_today"] == 1 and r1.json()["remaining_today"] == 1
    assert captured_cfgs[-1]["provider"] == "DeepSeek"

    r2 = client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "稳不稳", "as_of_date": as_of})
    assert r2.status_code == 200
    assert r2.json()["used_today"] == 2 and r2.json()["remaining_today"] == 0

    # 3rd call hits mama's personal daily limit -> HTTP 429!
    r3 = client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "再问一次", "as_of_date": as_of})
    assert r3.status_code == 429

    # Mama starts with an empty personal watchlist, adds code1, then can remove it back to empty
    assert client.get(f"/api/v1/watchlist?as_of={as_of}").json()["items"] == []
    t_m_add = client.post(f"/api/v1/family/watchlist/toggle?as_of={as_of}", json={"ts_code": code1})
    assert t_m_add.status_code == 200
    assert [x["ts_code"] for x in t_m_add.json()["items"]] == [code1]

    # 4. Baba logs in -> isolated watchlist is STILL empty, and global daily cap (3) stops baba after 1 call!
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"username": "baba", "password": "babapass"}).status_code == 200
    wl_b = client.get(f"/api/v1/watchlist?as_of={as_of}").json()["items"]
    assert wl_b == []

    # Verify mama can remove her last watchlist stock cleanly without defaults respawning
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"username": "mama", "password": "mamapass"}).status_code == 200
    t_m_rm = client.post(f"/api/v1/family/watchlist/toggle?as_of={as_of}", json={"ts_code": code1})
    assert t_m_rm.status_code == 200
    assert t_m_rm.json()["items"] == []
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"username": "baba", "password": "babapass"}).status_code == 200

    rb1 = client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "看看", "as_of_date": as_of})
    assert rb1.status_code == 200  # Global usage = 3/3 now!
    rb2 = client.post("/api/v1/family/ai/ask", json={"ts_code": code0, "question": "再看看", "as_of_date": as_of})
    assert rb2.status_code == 429
    assert "总额度" in rb2.json()["detail"]

    # 5. Admin logs in -> can view users, create account, disable baba, and hot-reload market panel
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"username": "admin", "password": "adminpass"}).status_code == 200
    adm_list = client.get("/api/v1/admin/users")
    assert adm_list.status_code == 200
    assert adm_list.json()["global_used_today"] == 3
    assert client.patch("/api/v1/admin/users/baba", json={"enabled": False}).status_code == 200
    assert client.post("/api/v1/market/reload").status_code == 200

    # Disabled baba can no longer log in
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"username": "baba", "password": "babapass"}).status_code == 401


def test_cooldown_prevents_double_tap_quota_drain(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "cool.db")
    store.create_or_update_user("mama", display_name="妈妈", password="pass", daily_ai_limit=10)
    store.consume_ai_quota("mama", cooldown_seconds=10.0)
    with pytest.raises(Exception, match="稍等"):
        store.consume_ai_quota("mama", cooldown_seconds=10.0)


def test_require_login_locks_entire_api_until_authenticated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npz_path = _make_panel_file(tmp_path, seed=29)
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps([{"username": "member_demo", "name": "家人", "password": "strongpw123", "role": "member", "daily_limit": 20}]),
    )
    app = create_app(
        data_path=str(npz_path),
        data_dir=str(tmp_path / "locked_data"),
        api_token="",
        app_mode="family",
        require_login=True,
        session_secret="locked-gate-test-secret-key-32-chars",
    )
    client = TestClient(app)

    me_before = client.get("/api/v1/auth/me")
    assert me_before.status_code == 200
    assert me_before.json()["require_login"] is True
    assert me_before.json()["authenticated"] is False

    # Every non-auth API endpoint MUST return 401 before login!
    for path in ("/api/v1/bootstrap", "/api/v1/stocks/search?q=", "/api/v1/family/picks", "/api/v1/watchlist"):
        assert client.get(path).status_code == 401, f"Expected 401 on {path} before login"

    # After logging in as member_demo, all family endpoints succeed
    assert client.post("/api/v1/auth/login", json={"username": "member_demo", "password": "strongpw123"}).status_code == 200
    assert client.get("/api/v1/bootstrap").status_code == 200
    assert client.get("/api/v1/family/picks").status_code == 200
    assert client.get("/api/v1/watchlist").status_code == 200

    # After logout, locked again!
    assert client.post("/api/v1/auth/logout").status_code == 200
    assert client.get("/api/v1/bootstrap").status_code == 401


def test_export_and_bootstrap_password_hash_preserves_login(tmp_path: Path) -> None:
    src_store = AuthStore(tmp_path / "src.db")
    src_store.create_or_update_user("alice", display_name="Alice", password="secret-password", role="member", daily_ai_limit=15)
    exported = src_store.export_bootstrap_users()
    assert len(exported) == 1
    assert exported[0]["password_hash"].startswith("pbkdf2_sha256$")
    assert "secret-password" not in json.dumps(exported)

    dst_store = AuthStore(tmp_path / "dst.db")
    assert dst_store.bootstrap_from_env(json.dumps(exported)) == 1
    assert dst_store.authenticate("alice", "secret-password") is not None
    assert dst_store.authenticate("alice", "wrong-password") is None


def test_live_sync_append_inplace_persist_and_admin_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime

    from alphaforge.web.live_sync import (
        CN_TZ,
        expected_latest_trading_weekday,
        should_auto_sync_now,
    )

    # 1. Verify Beijing-time 15:15 trading-weekday auto-sync scheduling logic
    mon_before = datetime(2026, 12, 28, 14, 30, tzinfo=CN_TZ)
    assert expected_latest_trading_weekday(mon_before) == "20261225"  # Friday
    mon_after = datetime(2026, 12, 28, 15, 20, tzinfo=CN_TZ)
    assert expected_latest_trading_weekday(mon_after) == "20261228"
    sun = datetime(2026, 12, 27, 10, 0, tzinfo=CN_TZ)
    assert expected_latest_trading_weekday(sun) == "20261225"
    assert should_auto_sync_now(mon_after, "20261225", 0.0) is True
    assert should_auto_sync_now(mon_after, "20261228", 0.0) is False
    assert should_auto_sync_now(mon_after, "20261225", mon_after.timestamp() - 60.0) is False

    # 2. Verify live sync append, same-day in-place refresh, admin guard & restart persistence
    npz_path = _make_panel_file(tmp_path, seed=37)
    data_dir = tmp_path / "sync_run_dir"
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps([
            {"username": "admin", "name": "管理员", "password": "adminpass", "role": "admin", "daily_limit": 50},
            {"username": "member1", "name": "家人", "password": "memberpass", "role": "member", "daily_limit": 20},
        ]),
    )

    # Read actual symbol codes from the synthetic panel so mocked Tencent quotes match them
    base_panel = load_panel_npz(npz_path)
    sample_syms = [str(s) for s in base_panel.symbols]
    next_date = "20270104"
    phase = {"close": 88.88, "dt": f"{next_date}150000"}

    def _fake_tencent_fetch(_url: str, _timeout: float) -> str:
        lines = []
        for sym in sample_syms:
            num, exch = sym.split(".")
            qcode = f"{exch.lower()}{num}"
            f = [""] * 55
            f[1] = f"测试{num}"
            f[2] = num
            f[3] = f"{phase['close']:.2f}"
            f[4] = "87.00"
            f[5] = "87.50"
            f[6] = "12345"
            f[30] = phase["dt"]
            f[32] = "2.16"
            f[33] = "89.50"
            f[34] = "86.80"
            f[37] = "108500"
            f[38] = "1.25"
            f[39] = "18.50"
            f[44] = "500.00"
            f[45] = "520.00"
            f[46] = "2.10"
            f[53] = "17.80"
            lines.append(f'v_{qcode}="' + "~".join(f) + '";')
        return "\n".join(lines)

    app = create_app(
        data_path=str(npz_path),
        data_dir=str(data_dir),
        api_token="",
        app_mode="family",
        auto_sync=False,
        quote_fetcher=_fake_tencent_fetch,
        session_secret="live-sync-test-secret-key-32-chars",
    )
    client = TestClient(app)

    # Non-admin member cannot call /api/v1/market/sync
    assert client.post("/api/v1/auth/login", json={"username": "member1", "password": "memberpass"}).status_code == 200
    assert client.post("/api/v1/market/sync").status_code == 403

    # Admin syncs new trading day -> appended!
    client.post("/api/v1/auth/logout")
    assert client.post("/api/v1/auth/login", json={"username": "admin", "password": "adminpass"}).status_code == 200
    r1 = client.post("/api/v1/market/sync")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["action"] == "appended"
    assert b1["date_max"] == "2027-01-04"
    assert b1["matched"] == len(sample_syms)

    # Second sync on the SAME trading day refreshes price in-place without adding a duplicate row!
    n_days_after_append = b1["n_days"]
    phase["close"] = 91.23
    r2 = client.post("/api/v1/market/sync")
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["action"] == "updated"
    assert b2["n_days"] == n_days_after_append
    stk = client.get(f"/api/v1/family/stocks/{sample_syms[0]}?as_of={next_date}").json()
    assert abs(stk["quote"]["close"] - 91.23) < 0.02

    # Admin users endpoint reports live sync status
    adm = client.get("/api/v1/admin/users").json()
    assert adm["panel_date_max"] == "2027-01-04"
    assert adm["sync_status"]["last_matched"] == len(sample_syms)

    # Restart persistence: a new AppRuntimeState pointing to the same data_dir picks up the synced panel!
    app2 = create_app(
        data_path=None,
        data_dir=str(data_dir),
        api_token="",
        app_mode="family",
        auto_sync=False,
        session_secret="live-sync-test-secret-key-32-chars",
    )
    c2 = TestClient(app2)
    assert c2.get("/api/v1/bootstrap").json()["date_max"] == "2027-01-04"

    # Even when an older explicit compact baseline (e.g. private dataset) is passed, newer synced panel wins!
    older_baseline = save_panel_compact(base_panel, tmp_path / "older_private_baseline")
    app3 = create_app(
        data_path=str(older_baseline),
        data_dir=str(data_dir),
        api_token="",
        app_mode="family",
        auto_sync=False,
        session_secret="live-sync-test-secret-key-32-chars",
    )
    assert TestClient(app3).get("/api/v1/bootstrap").json()["date_max"] == "2027-01-04"


def test_family_daily_review_endpoint_and_index_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npz_path = _make_panel_file(tmp_path, seed=55, n_stocks=30)
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps([{"username": "u1", "name": "家人", "password": "pass1234", "role": "member", "daily_limit": 20}]),
    )

    def _fake_indices(_url: str, _timeout: float) -> str:
        def _row(code: str, name: str, close: str, chg: str, pct: str) -> str:
            f = [""] * 40
            f[1] = name
            f[2] = code[2:]
            f[3] = close
            f[30] = "20261229150000"
            f[31] = chg
            f[32] = pct
            f[37] = "50000000"
            return f'v_{code}="' + "~".join(f) + '";'

        return "\n".join([
            _row("sh000001", "上证指数", "3562.50", "8.83", "0.25"),
            _row("sz399001", "深证成指", "10317.81", "42.93", "0.42"),
            _row("sz399006", "创业板指", "2199.48", "5.08", "0.23"),
            _row("sh000300", "沪深300", "3912.01", "12.05", "0.31"),
        ])

    app = create_app(
        data_path=str(npz_path),
        data_dir=str(tmp_path / "review_dir"),
        api_token="",
        app_mode="family",
        require_login=True,
        auto_sync=False,
        index_fetcher=_fake_indices,
        session_secret="review-test-secret-key-32-characters",
    )
    client = TestClient(app)

    # Blocked before login under require_login=True
    assert client.get("/api/v1/family/daily-review").status_code == 401

    assert client.post("/api/v1/auth/login", json={"username": "u1", "password": "pass1234"}).status_code == 200
    res = client.get("/api/v1/family/daily-review")
    assert res.status_code == 200
    body = res.json()
    assert body["mood_code"] in ("hot", "warm", "neutral", "cool", "cold")
    assert len(body["bullets"]) >= 2
    assert body["family_tip"]
    assert body["breadth"]["active_count"] > 0
    assert len(body["indices"]) == 4
    assert body["indices"][0]["name"] == "上证指数"
    assert len(body["top_sectors"]) >= 1
    assert len(body["bottom_sectors"]) >= 1


def test_security_lockout_session_invalidation_hidden_docs_and_healthz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npz_path = _make_panel_file(tmp_path, seed=61)
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps([
            {"username": "admin", "name": "管理员", "password": "adminpass", "role": "admin", "daily_limit": 50},
            {"username": "alice", "name": "家人", "password": "oldpass123", "role": "member", "daily_limit": 20},
        ]),
    )
    app = create_app(
        data_path=str(npz_path),
        data_dir=str(tmp_path / "sec_dir"),
        api_token="",
        app_mode="family",
        require_login=True,
        auto_sync=False,
        session_secret="sec-hardening-test-secret-key-32-chars",
    )
    c_alice = TestClient(app)
    c_admin = TestClient(app)

    # 1. Health endpoints stay reachable without login and leak zero paths/secrets
    hz = c_alice.get("/healthz")
    assert hz.status_code == 200 and hz.json() == {"status": "ok"}
    rz = c_alice.get("/readyz")
    assert rz.status_code == 200
    assert rz.json()["status"] == "ready"
    assert "data_path" not in rz.json()

    # 2. Docs are completely hidden in family mode (404 even before login); /api/v1/* returns 401 before login
    for hidden_doc in ("/docs", "/redoc", "/openapi.json"):
        assert c_alice.get(hidden_doc).status_code == 404

    # 3. Alice logs in cleanly -> old session cookie is active, and Pro routes are STILL 404 (not registered!)
    assert c_alice.post("/api/v1/auth/login", json={"username": "alice", "password": "oldpass123"}).status_code == 200
    assert c_alice.get("/api/v1/auth/me").json()["authenticated"] is True
    for hidden_pro in ("/api/v1/factors", "/api/v1/market/overview", "/api/v1/skills"):
        assert c_alice.get(hidden_pro).status_code == 404
    # Input > 240 chars rejected cleanly by Pydantic
    r_long = c_alice.post("/api/v1/family/ai/ask", json={"ts_code": "000001.SZ", "question": "问" * 245})
    assert r_long.status_code == 422

    # Bootstrap hides server filesystem path and exposes staleness fields
    boot = c_alice.get("/api/v1/bootstrap").json()
    assert boot["data_path"] == ""
    assert "is_stale" in boot and "expected_trade_date" in boot

    # 4. Admin logs in, checks storage status, and changes Alice's password -> Alice's OLD cookie dies immediately!
    assert c_admin.post("/api/v1/auth/login", json={"username": "admin", "password": "adminpass"}).status_code == 200
    adm_info = c_admin.get("/api/v1/admin/users").json()
    assert "storage_persistent" in adm_info and adm_info["storage_label"]
    assert c_admin.patch("/api/v1/admin/users/alice", json={"password": "newpass456"}).status_code == 200

    # Alice's pre-reset Cookie MUST now be invalidated immediately!
    assert c_alice.get("/api/v1/auth/me").json()["authenticated"] is False
    assert c_alice.get("/api/v1/bootstrap").status_code == 401

    # 5. 5 consecutive wrong password attempts lock Alice out (HTTP 429) even with the correct password!
    c_attacker = TestClient(app)
    for i in range(4):
        r = c_attacker.post("/api/v1/auth/login", json={"username": "alice", "password": f"bad{i}"})
        assert r.status_code == 401
    r5 = c_attacker.post("/api/v1/auth/login", json={"username": "alice", "password": "bad4"})
    assert r5.status_code == 429
    # Even the valid password is blocked during lockout!
    assert c_attacker.post("/api/v1/auth/login", json={"username": "alice", "password": "newpass456"}).status_code == 429

    # Admin resetting password clears lockout immediately so Alice can log in again!
    assert c_admin.patch("/api/v1/admin/users/alice", json={"password": "freshpass789"}).status_code == 200
    assert c_alice.post("/api/v1/auth/login", json={"username": "alice", "password": "freshpass789"}).status_code == 200


def test_dual_lane_failover_pk_holdings_announcements_and_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime

    from alphaforge.web.live_sync import (
        CN_TZ,
        classify_announcement_title,
        decide_dual_lane_sync_action,
        fetch_resilient_batch_quotes,
    )

    # 1. Dual-lane scheduler: 2-min active-viewer memory sync, idle sleep when no viewer, 11:32/15:08 persist, backoff
    t_mid = datetime(2026, 12, 30, 10, 15, tzinfo=CN_TZ)
    act, _ = decide_dual_lane_sync_action(t_mid, "20261229", 0.0, "", 0.0, intraday_interval_min=2)
    assert act == "memory_sync"
    # Active-viewer gate: no viewer in last 10 min -> idle_no_viewer (0 requests!)
    act_idle, slot_idle = decide_dual_lane_sync_action(
        t_mid,
        "20261229",
        0.0,
        "",
        0.0,
        intraday_interval_min=2,
        last_user_activity_ts=t_mid.timestamp() - 900.0,
        active_user_window_sec=600.0,
    )
    assert act_idle == "none" and slot_idle == "idle_no_viewer"
    # Active viewer 3 min ago -> wakes up memory_sync immediately
    act_wake, _ = decide_dual_lane_sync_action(
        t_mid,
        "20261229",
        0.0,
        "",
        0.0,
        intraday_interval_min=2,
        last_user_activity_ts=t_mid.timestamp() - 180.0,
        active_user_window_sec=600.0,
    )
    assert act_wake == "memory_sync"
    # Within 2 min of last sync -> none
    act_cool, _ = decide_dual_lane_sync_action(t_mid, "20261229", t_mid.timestamp() - 60.0, "", 0.0, intraday_interval_min=2)
    assert act_cool == "none"
    # During 30-min error backoff -> none
    act_bo, _ = decide_dual_lane_sync_action(t_mid, "20261229", 0.0, "", t_mid.timestamp() - 60.0, intraday_interval_min=2)
    assert act_bo == "none"
    # 11:35 lunch -> persist_sync once (even when no active viewer!)
    t_lunch = datetime(2026, 12, 30, 11, 35, tzinfo=CN_TZ)
    act_l, slot_l = decide_dual_lane_sync_action(
        t_lunch, "20261229", 0.0, "", 0.0, last_user_activity_ts=0.0, active_user_window_sec=600.0
    )
    assert act_l == "persist_sync" and slot_l == "20261230_lunch"
    # 15:10 close -> persist_sync once (even when no active viewer!), then night silent
    t_cls = datetime(2026, 12, 30, 15, 10, tzinfo=CN_TZ)
    act_c, slot_c = decide_dual_lane_sync_action(
        t_cls, "20261230", 0.0, "", 0.0, last_user_activity_ts=0.0, active_user_window_sec=600.0
    )
    assert act_c == "persist_sync" and slot_c == "20261230_close"
    act_night, _ = decide_dual_lane_sync_action(t_cls, "20261230", t_cls.timestamp(), "20261230_close", 0.0)
    assert act_night == "none"

    # 2. 3-source failover + round-robin preferred_source rotation
    def _broken_tencent(_u: str, _t: float) -> str:
        raise RuntimeError("simulated tencent 403")

    def _ok_sina(_u: str, _t: float) -> str:
        cols = ["测试股", "10.0", "10.0", "10.5", "10.6", "9.9", "10.5", "10.5", "500000", "5200000"] + ["0"] * 20 + ["2026-12-30", "14:55:00", "00"]
        return 'var hq_str_sh600519="' + ",".join(cols) + '";'

    def _ok_em(_u: str, _t: float) -> str:
        return json.dumps({
            "data": {
                "total": 1,
                "diff": [{"f12": "600519", "f14": "贵州茅台", "f2": 10.8, "f3": 2.0, "f5": 1000, "f6": 1080000, "f8": 0.5, "f9": 20.0, "f15": 11.0, "f16": 10.4, "f17": 10.5, "f18": 10.6, "f20": 1e11, "f21": 1e11, "f23": 5.0}],
            }
        })

    q_map, src_lbl = fetch_resilient_batch_quotes(
        ["600519.SH"],
        tencent_fetcher=_broken_tencent,
        eastmoney_fetcher=_broken_tencent,
        sina_fetcher=_ok_sina,
    )
    assert src_lbl == "新浪行情"
    assert abs(q_map["600519.SH"]["raw_close"] - 10.5) < 1e-6

    q_em_rot, src_em = fetch_resilient_batch_quotes(
        ["600519.SH"],
        preferred_source="eastmoney",
        tencent_fetcher=_broken_tencent,
        eastmoney_fetcher=_ok_em,
        sina_fetcher=_ok_sina,
    )
    assert src_em == "东方财富"
    assert abs(q_em_rot["600519.SH"]["raw_close"] - 10.8) < 1e-6

    # 3. Announcement keyword radar
    assert classify_announcement_title("关于控股股东减持股份的预披露公告")["level"] == "risk"
    assert classify_announcement_title("2026年中期权益分派实施公告")["level"] == "good"
    assert classify_announcement_title("第五届董事会决议公告")["level"] == "info"

    # 4. End-to-end APIs: 30s live overlay, PK compare, thermometer, holdings health, announcements & push test
    npz_path = _make_panel_file(tmp_path, seed=73, n_stocks=24)
    base_p = load_panel_npz(npz_path)
    s0, s1 = str(base_p.symbols[0]), str(base_p.symbols[1])
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps([
            {"username": "admin", "name": "管理员", "password": "adminpass", "role": "admin", "daily_limit": 50},
            {"username": "mom", "name": "妈妈", "password": "mompass", "role": "member", "daily_limit": 20},
        ]),
    )

    def _mock_live(url: str, _t: float) -> str:
        lines = []
        for sym, px in [(s0, "66.66"), (s1, "33.33")]:
            num, exch = sym.split(".")
            qc = f"{exch.lower()}{num}"
            f = [""] * 55
            f[1], f[2], f[3], f[4], f[5], f[6] = f"实时{num}", num, px, "65.00", "65.50", "8800"
            f[30], f[32], f[33], f[34], f[37], f[38], f[39], f[44], f[45], f[46], f[53] = (
                "20270105145800", "2.55", "67.00", "65.00", "55000", "0.85", "16.0", "400", "420", "1.9", "15.5"
            )
            lines.append(f'v_{qc}="' + "~".join(f) + '";')
        return "\n".join(lines)

    def _mock_ann(_url: str, _t: float) -> str:
        return json.dumps({
            "data": {
                "list": [
                    {"notice_date": "2026-12-28 00:00:00", "title": "某公司:股东减持计划公告", "art_code": "AN123"},
                    {"notice_date": "2026-12-10 00:00:00", "title": "某公司:中期权益分派公告", "art_code": "AN124"},
                ]
            }
        })

    pushed: List[Tuple[str, bytes]] = []

    def _mock_push(url: str, data: bytes, _hdr: Dict[str, str]) -> Tuple[int, str]:
        pushed.append((url, data))
        return 200, '{"code":200,"msg":"ok"}'

    app = create_app(
        data_path=str(npz_path),
        data_dir=str(tmp_path / "full_suite_dir"),
        api_token="",
        app_mode="family",
        require_login=True,
        auto_sync=False,
        quote_fetcher=_mock_live,
        ann_fetcher=_mock_ann,
        push_sender=_mock_push,
        session_secret="full-feature-test-secret-key-32-chars",
    )
    c_mom = TestClient(app)
    c_adm = TestClient(app)

    assert c_mom.post("/api/v1/auth/login", json={"username": "mom", "password": "mompass"}).status_code == 200
    # 30s live overlay on single stock
    st_res = c_mom.get(f"/api/v1/family/stocks/{s0}?refresh=1").json()
    assert st_res["quote"]["is_live"] is True
    assert abs(st_res["quote"]["close"] - 66.66) < 0.02
    assert st_res["quote"]["quote_time"] == "14:58"

    # Announcements radar
    ann_res = c_mom.get(f"/api/v1/family/stocks/{s0}/announcements").json()
    assert ann_res["risk_count"] == 1
    assert ann_res["items"][0]["level"] == "risk"
    assert ann_res["items"][1]["level"] == "good"

    # Two-stock PK compare
    cmp_res = c_mom.get(f"/api/v1/family/compare?code_a={s0}&code_b={s1}").json()
    assert len(cmp_res["rows"]) >= 8 and cmp_res["summary"]

    # Market thermometer in daily review
    rev_res = c_mom.get("/api/v1/family/daily-review").json()
    assert 0.0 <= rev_res["thermometer"]["score"] <= 100.0
    assert rev_res["thermometer"]["position_advice"]

    # Personal holdings & 3 family risk redlines
    h_res = c_mom.post("/api/v1/family/holdings", json={"ts_code": s0, "cost_price": 60.0, "shares": 1000}).json()
    assert h_res["health"]["has_holdings"] is True
    assert len(h_res["health"]["checks"]) == 3

    # Admin configures & tests PushPlus WeChat daily closing briefing
    assert c_adm.post("/api/v1/auth/login", json={"username": "admin", "password": "adminpass"}).status_code == 200
    assert c_adm.post("/api/v1/admin/push", json={"channel": "pushplus", "target": "test_pp_token_12345", "enabled": True}).status_code == 200
    pt = c_adm.post("/api/v1/admin/push/test")
    assert pt.status_code == 200 and pt.json()["ok"] is True
    assert len(pushed) == 1 and "pushplus" in pushed[0][0]
