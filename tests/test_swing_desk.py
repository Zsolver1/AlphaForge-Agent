"""Tests for the Admin-Only Low-Frequency Discretionary Swing Trading Desk (/desk & /api/v1/desk/*)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from alphaforge.sandbox import make_synthetic_panel
from alphaforge.sandbox.panel import save_panel_npz
from alphaforge.web.live_sync import CN_TZ
from alphaforge.web.server import create_app
from alphaforge.web.swing_desk import SwingDeskStore, evaluate_swing_playbooks


def _make_panel_file(tmp_path: Path, *, seed: int = 88, n_stocks: int = 24) -> Path:
    panel = make_synthetic_panel(n_days=90, n_stocks=n_stocks, seed=seed)
    p = tmp_path / "desk_panel.npz"
    save_panel_npz(panel, p)
    return p


def _fake_etf_kline(url: str, _timeout: float) -> str:
    # Extract qcode like sh512890
    qcode = url.split("param=", 1)[1].split(",", 1)[0]
    rows = []
    px = 1.200
    for i in range(60):
        day_n = i + 1
        m = 10 + (day_n // 28)
        d = (day_n % 28) + 1
        dt = f"2026-{m:02d}-{d:02d}"
        op = round(px, 3)
        cl = round(px * (1.0 + (0.004 if i % 3 != 0 else -0.003)), 3)
        hi = round(max(op, cl) * 1.008, 3)
        lo = round(min(op, cl) * 0.992, 3)
        rows.append([dt, str(op), str(cl), str(hi), str(lo), "1500000"])
        px = cl
    return json.dumps({"code": 0, "data": {qcode: {"qfqday": rows}}})


def test_swing_desk_admin_isolation_etfs_playbooks_t1_and_miniqmt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    npz_path = _make_panel_file(tmp_path)
    monkeypatch.setenv(
        "ALPHAFORGE_BOOTSTRAP_USERS",
        json.dumps([
            {"username": "admin", "name": "管理员", "password": "adminpass", "role": "admin", "daily_limit": 50},
            {"username": "mama", "name": "妈妈", "password": "mamapass", "role": "member", "daily_limit": 20},
        ]),
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-fake-desk-key")

    pushed_alerts: List[Dict[str, Any]] = []

    def _fake_push(url: str, body: bytes, headers: Dict[str, str]) -> tuple[int, str]:
        pushed_alerts.append({"url": url, "body": body.decode("utf-8", errors="replace")})
        return 200, '{"code":200,"msg":"ok"}'

    class _FakeLLM:
        def chat(self, messages: List[Dict[str, str]], **_kwargs: Any) -> Dict[str, str]:
            return {"content": "1. 逻辑盲点：若放量跌破60日线需认错。\n2. 止损合理。\n3. 勿重仓追高。"}

    def _fake_tencent(url: str, _timeout: float) -> str:
        # Return live price 1.250 for sh512890 and 10.00 for first stock 000001.SZ
        lines = []
        if "sh512890" in url:
            f = [""] * 54
            f[1] = "红利低波ETF"
            f[2] = "512890"
            f[3] = "1.250"
            f[4] = "1.240"
            f[5] = "1.242"
            f[6] = "500000"
            f[30] = "20261230145500"
            f[32] = "0.81"
            f[33] = "1.260"
            f[34] = "1.238"
            f[37] = "62500"
            lines.append('v_sh512890="' + "~".join(f) + '";')
        return "\n".join(lines)

    data_dir = tmp_path / "desk_run_dir"
    app = create_app(
        data_path=str(npz_path),
        data_dir=str(data_dir),
        api_token="desk-executor-secret-token",
        app_mode="family",
        require_login=True,
        auto_sync=False,
        quote_fetcher=_fake_tencent,
        etf_kline_fetcher=_fake_etf_kline,
        push_sender=_fake_push,
        family_llm_factory=lambda _cfg: _FakeLLM(),
        session_secret="swing-desk-test-secret-key-32-chars",
    )

    c_anon = TestClient(app)
    c_parent = TestClient(app)
    c_admin = TestClient(app)

    # 1. Hard admin isolation: anonymous & parent CANNOT access /desk OR /api/v1/desk/*
    r_anon_page = c_anon.get("/desk", follow_redirects=False)
    assert r_anon_page.status_code == 302 and r_anon_page.headers["location"] == "/"
    assert c_anon.get("/api/v1/desk/overview").status_code == 401

    assert c_parent.post("/api/v1/auth/login", json={"username": "mama", "password": "mamapass"}).status_code == 200
    assert c_parent.get("/desk", follow_redirects=False).status_code == 403
    assert c_parent.get("/api/v1/desk/overview").status_code == 403
    assert c_parent.post("/api/v1/desk/playbooks", json={"ts_code": "512890.SH"}).status_code == 403

    # 2. Admin logs in -> /desk 200 (no-store) & isolated swing_desk.db created cleanly
    assert c_admin.post("/api/v1/auth/login", json={"username": "admin", "password": "adminpass"}).status_code == 200
    r_desk_html = c_admin.get("/desk")
    assert r_desk_html.status_code == 200
    assert "no-store" in r_desk_html.headers.get("cache-control", "")
    assert "desk.js?v=" in r_desk_html.text
    assert (data_dir / "swing_desk.db").is_file()

    # Configure WeChat push via admin API so trigger alerts can be verified too
    assert c_admin.post(
        "/api/v1/admin/push",
        json={"channel": "pushplus", "target": "test-token-123456", "enabled": True},
    ).status_code == 200

    # 3. Unified search covers 30 curated ETFs + A-shares
    sr_etf = c_admin.get("/api/v1/desk/search?q=etf").json()["items"]
    assert any(it["ts_code"] == "512890.SH" and it["asset_type"] == "etf" for it in sr_etf)

    # 4. Asset detail for ETF parses Tencent qfq bars + computes technicals & suggested plan
    etf_det = c_admin.get("/api/v1/desk/asset/512890.SH").json()
    assert etf_det["asset"]["asset_type"] == "etf"
    assert len(etf_det["technicals"]["bars"]) >= 50
    assert etf_det["technicals"]["atr14"] > 0
    assert etf_det["technicals"]["suggested_plan"]["stop_loss"] > 0

    # 5. R-Multiple "以损定仓" position sizer (100-share lots + single-stock cap)
    sz = c_admin.post(
        "/api/v1/desk/size-calc",
        json={"entry_price": 1.25, "stop_loss": 1.15, "tp1_price": 1.45, "risk_pct": 1.5, "max_single_pct": 20.0},
    ).json()
    assert sz["valid"] is True
    assert sz["recommended_shares"] % 100 == 0 and sz["recommended_shares"] > 0
    assert sz["risk_reward_tp1"] == 2.0

    # 6. Create playbook in default 'approval' mode -> evaluate triggers 1 pending order + WeChat push!
    pb_res = c_admin.post(
        "/api/v1/desk/playbooks",
        json={
            "ts_code": "512890.SH",
            "thesis": "红利低波回踩支撑位，吃分红波段",
            "invalidation": "有效跌破60日线",
            "active": True,
            "entry_mode": "pullback",
            "entry_low": 1.20,
            "entry_high": 1.28,
            "tranches": 2,
            "planned_shares": 10000,
            "stop_loss": 1.15,
            "confirm_close_stop": True,
            "tp1_price": 1.40,
            "tp1_sell_pct": 50,
            "tp2_price": 1.55,
            "trailing_activate_pct": 10.0,
            "trailing_pullback_pct": 4.0,
        },
    )
    assert pb_res.status_code == 200

    ev1 = c_admin.post("/api/v1/desk/evaluate?use_live=1").json()
    assert ev1["triggered_count"] == 1
    pend_order = ev1["triggered"][0]
    assert pend_order["status"] == "pending_approval"
    assert pend_order["side"] == "BUY" and pend_order["shares"] == 5000
    assert len(pushed_alerts) == 1 and "红利低波ETF" in pushed_alerts[0]["body"]

    # Re-evaluating must NOT create a duplicate pending order!
    ev2 = c_admin.post("/api/v1/desk/evaluate?use_live=1").json()
    assert ev2["triggered_count"] == 0

    # 7. Approve order -> fills in paper broker with 0 stamp duty (ETF) & T+1 lock!
    app_r = c_admin.post(f"/api/v1/desk/orders/{pend_order['order_id']}/approve")
    assert app_r.status_code == 200
    filled_buy = app_r.json()["order"]
    assert filled_buy["status"] == "filled" and filled_buy["stamp_duty"] == 0.0

    # Same-day sell MUST be blocked by A-share T+1 rule (use 1.26 within ±2% fat-finger band)!
    same_day_sell = c_admin.post(
        "/api/v1/desk/orders/manual",
        json={"ts_code": "512890.SH", "side": "SELL", "shares": 1000, "limit_price": 1.26},
    )
    assert same_day_sell.status_code == 400 and "T+1" in same_day_sell.json()["detail"]

    # 8. Unit test direct evaluator: unlock T+1 on next day, verify:
    #    (a) 10:30 below stop loss -> anti-washout blocks;
    #    (b) 14:52 ex-dividend gap (ex_div_ratio=1.10, actual pct_chg=-0.5%) -> EX-DIVIDEND FALSE-STOP GUARD blocks!
    #    (c) 14:52 genuine drop below 1.15 -> triggers STOP_LOSS & logs journal!
    store = SwingDeskStore(data_dir / "swing_desk.db")
    t_morning = datetime(2026, 12, 31, 10, 30, tzinfo=CN_TZ)
    assert evaluate_swing_playbooks(store, {"512890.SH": 1.10}, now_cn=t_morning, trade_date="20261231") == []

    store.update_settings({"execution_mode": "paper"})
    t_close = datetime(2026, 12, 31, 14, 52, tzinfo=CN_TZ)
    exdiv_guard = evaluate_swing_playbooks(
        store,
        {"512890.SH": 1.10},
        now_cn=t_close,
        trade_date="20261231",
        quote_meta={"512890.SH": {"ex_div_ratio": 1.12, "pct_chg": -0.4}},
    )
    assert exdiv_guard == []

    stop_orders = evaluate_swing_playbooks(
        store,
        {"512890.SH": 1.10},
        now_cn=t_close,
        trade_date="20261231",
        quote_meta={"512890.SH": {"ex_div_ratio": 1.0, "pct_chg": -5.5}},
    )
    assert len(stop_orders) == 1
    assert stop_orders[0]["reason_code"] == "STOP_LOSS" and stop_orders[0]["status"] == "filled"
    jrn = store.list_journal()
    assert len(jrn) == 1 and jrn[0]["realized_pnl"] < 0 and jrn[0]["ts_code"] == "512890.SH"

    # 8b. Independent Pre-Trade Risk Gate: fat-finger (±2%) & rebalance preview!
    fat_finger = c_admin.post(
        "/api/v1/desk/orders/manual",
        json={"ts_code": "512890.SH", "side": "BUY", "shares": 1000, "limit_price": 1.45},
    )
    assert fat_finger.status_code == 400 and "防乌龙指" in fat_finger.json()["detail"]

    reb = c_admin.get("/api/v1/desk/rebalance-preview")
    assert reb.status_code == 200 and "sector_weights" in reb.json() and "actions" in reb.json()

    # 9. Kill Switch blocks BUY; MiniQMT queue + Bearer executor pending/ack roundtrip
    assert c_admin.patch("/api/v1/desk/settings", json={"kill_switch": True}).status_code == 200
    assert c_admin.post(
        "/api/v1/desk/orders/manual",
        json={"ts_code": "512890.SH", "side": "BUY", "shares": 1000, "limit_price": 1.25},
    ).status_code == 400

    assert c_admin.patch("/api/v1/desk/settings", json={"kill_switch": False, "execution_mode": "miniqmt"}).status_code == 200
    q_ord = c_admin.post(
        "/api/v1/desk/orders/manual",
        json={"ts_code": "512890.SH", "side": "BUY", "shares": 1000, "limit_price": 1.25},
    ).json()["order"]
    assert q_ord["status"] == "queued_live"

    # Windows executor uses Bearer token (no cookie needed!)
    hdr = {"Authorization": "Bearer desk-executor-secret-token"}
    pend_exec = c_anon.get("/api/v1/desk/executor/pending", headers=hdr).json()
    assert len(pend_exec["orders"]) == 1 and pend_exec["orders"][0]["order_id"] == q_ord["order_id"]

    ack = c_anon.post(
        "/api/v1/desk/executor/ack",
        headers=hdr,
        json={"order_id": q_ord["order_id"], "status": "filled", "filled_price": 1.251, "broker_order_id": "QMT998"},
    )
    assert ack.status_code == 200 and ack.json()["order"]["status"] == "filled"

    # 10. Advisory-only AI devil's advocate critique
    crit = c_admin.post(
        "/api/v1/desk/ai/critique",
        json={"ts_code": "512890.SH", "thesis": "红利波段", "entry_price": 1.25, "stop_loss": 1.15},
    )
    assert crit.status_code == 200 and "逻辑盲点" in crit.json()["answer"]

    # 11. Exact 2025-2026 A-share statutory fees + single MA-channel backtest + complementary basket backtest + DeepSeek QA
    from alphaforge.web.swing_desk import calculate_ashare_trade_costs

    stk_buy = calculate_ashare_trade_costs(asset_type="stock", side="BUY", price=10.0, shares=500, apply_slippage=False)
    assert stk_buy["commission"] == 5.0  # ¥5 minimum enforced on ¥5,000 order!
    assert stk_buy["transfer_fee"] == 0.05  # 万0.1 = 0.001% of 5000
    assert stk_buy["stamp_duty"] == 0.0  # Buy has 0 stamp duty

    stk_sell = calculate_ashare_trade_costs(asset_type="stock", side="SELL", price=10.0, shares=10000, apply_slippage=False)
    assert stk_sell["commission"] == 15.0  # 万1.5 of 100,000
    assert stk_sell["transfer_fee"] == 1.0  # 万0.1 of 100,000
    assert stk_sell["stamp_duty"] == 50.0  # 千0.5 sell stamp duty

    etf_sell = calculate_ashare_trade_costs(asset_type="etf", side="SELL", price=1.25, shares=10000, apply_slippage=False)
    assert etf_sell["stamp_duty"] == 0.0 and etf_sell["transfer_fee"] == 0.0  # ETF exempt!

    bt_single = c_admin.post(
        "/api/v1/desk/backtest",
        json={
            "mode": "single",
            "ts_code": "512890.SH",
            "period": "all",
            "rule_type": "ma_channel",
            "ma_window": 10,
            "band_mode": "pct",
            "lower_val": 0.5,
            "upper_val": 0.8,
            "stop_loss_pct": 8.0,
        },
    )
    assert bt_single.status_code == 200
    bt_s = bt_single.json()
    assert bt_s["mode"] == "single" and "fee_breakdown" in bt_s and len(bt_s["channel_overlay"]) >= 40

    bt_basket = c_admin.post(
        "/api/v1/desk/backtest",
        json={
            "mode": "basket",
            "period": "all",
            "basket": [
                {"ts_code": "512890.SH", "ma_window": 10, "lower_val": 0.6, "upper_val": 1.0, "max_weight_pct": 50},
                {"ts_code": "510300.SH", "ma_window": 10, "lower_val": 0.6, "upper_val": 1.0, "max_weight_pct": 50},
            ],
        },
    )
    assert bt_basket.status_code == 200
    bt_b = bt_basket.json()
    assert bt_b["mode"] == "basket" and len(bt_b["per_asset"]) == 2

    qa = c_admin.post(
        "/api/v1/desk/ai/backtest-qa",
        json={"question": "这套上下轨规则合不合理？", "backtest_context": bt_s},
    )
    assert qa.status_code == 200 and qa.json()["answer"]

    # Verify parent's watchlist was never polluted by desk operations
    assert c_parent.get("/api/v1/watchlist").json()["items"] == []
