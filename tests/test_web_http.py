"""End-to-end HTTP, Security Hardening, LLM Protocol Fallback & Closed-Loop Parity Tests."""

from __future__ import annotations

import socket
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from alphaforge.harness.agent import _PROTOCOL_CACHE, OpenAICompatBackend
from alphaforge.sandbox import make_synthetic_panel
from alphaforge.sandbox.panel import save_panel_npz
from alphaforge.web.analytics import push_digest_webhook, validate_and_resolve_webhook
from alphaforge.web.registry import FactorRegistry
from alphaforge.web.server import create_app


def _make_panel_file(tmp_path: Path, *, seed: int = 42, n_days: int = 100, n_stocks: int = 24) -> Path:
    panel = make_synthetic_panel(n_days=n_days, n_stocks=n_stocks, seed=seed)
    npz_path = tmp_path / "test_panel.npz"
    save_panel_npz(panel, npz_path)
    return npz_path


# ---------------------------------------------------------------------------
# 1. Closed-Loop Parity, Optimistic Locking & Lifecycle Tests
# ---------------------------------------------------------------------------


def test_closed_loop_preview_admit_rollback_exact_parity(tmp_path: Path) -> None:
    npz_path = _make_panel_file(tmp_path, seed=19, n_days=110, n_stocks=26)
    data_dir = tmp_path / "runtime"
    app = create_app(data_path=str(npz_path), data_dir=str(data_dir), api_token="")
    client = TestClient(app)

    boot = client.get("/api/v1/bootstrap")
    assert boot.status_code == 200
    boot_data = boot.json()
    assert boot_data["pool_revision"] == 1
    assert boot_data["n_builtin_active"] == 6
    assert boot_data["n_custom_active"] == 0
    as_of = boot_data["default_as_of"]

    # Pick a stock from watchlist
    wl = client.get(f"/api/v1/watchlist?as_of={as_of}").json()["items"]
    assert len(wl) >= 3
    selected_code = wl[0]["ts_code"]

    rec_payload = {
        "as_of_date": as_of,
        "style": "defensive_value",
        "top_k": 5,
        "crowding_penalty_alpha": 0.15,
        "mmr_lambda": 0.72,
        "reveal_horizon": 5,
    }
    rec_before = client.post("/api/v1/recommendations", json=rec_payload)
    assert rec_before.status_code == 200
    rec_before_data = rec_before.json()
    assert rec_before_data["pool_revision"] == 1

    # Candidate factor orthogonal to starter pool (intraday range / close smoothing)
    cand_expr = "rank(-ts_mean((high - low) / (close + 0.0001), 7))"
    prev_res = client.post(
        "/api/v1/factors/preview-impact",
        json={
            "expression": cand_expr,
            "name": "7日振幅收窄",
            "category": "price_volume",
            "selected_code": selected_code,
            **rec_payload,
        },
    )
    assert prev_res.status_code == 200, prev_res.text
    prev = prev_res.json()
    assert prev["pool_revision"] == 1
    assert prev["evaluation"]["eligible_for_active"] is True
    assert prev["evaluation"]["max_abs_corr"] < 0.70

    # Before parity check
    before_codes = [(r["rank"], r["ts_code"], round(r["debiased_score"], 2)) for r in rec_before_data["recommendations"]]
    prev_before_codes = [(r["rank"], r["ts_code"], round(r["debiased_score"], 2)) for r in prev["before_recommendations"]]
    assert before_codes == prev_before_codes

    # Stale revision -> HTTP 409 Conflict
    stale_admit = client.post(
        "/api/v1/factors/admit",
        json={
            "expression": cand_expr,
            "name": "7日振幅收窄",
            "category": "price_volume",
            "as_of_date": as_of,
            "target_status": "active",
            "expected_revision": 99,
        },
    )
    assert stale_admit.status_code == 409

    # Formal admission with matching expected_revision=1
    admit = client.post(
        "/api/v1/factors/admit",
        json={
            "expression": cand_expr,
            "name": "7日振幅收窄",
            "category": "price_volume",
            "as_of_date": as_of,
            "target_status": "active",
            "expected_revision": 1,
        },
    )
    assert admit.status_code == 200, admit.text
    admit_data = admit.json()
    assert admit_data["pool_revision"] == 2
    assert admit_data["n_custom_active"] == 1

    # Gold-standard exact parity: live recommendations MUST equal preview after_recommendations!
    rec_after = client.post("/api/v1/recommendations", json=rec_payload).json()
    assert rec_after["pool_revision"] == 2
    after_codes = [(r["rank"], r["ts_code"], round(r["debiased_score"], 2)) for r in rec_after["recommendations"]]
    prev_after_codes = [(r["rank"], r["ts_code"], round(r["debiased_score"], 2)) for r in prev["after_recommendations"]]
    assert after_codes == prev_after_codes

    # Stock detail score MUST match preview selected_stock_delta score_after!
    detail_after = client.get(f"/api/v1/stocks/{selected_code}/detail?as_of={as_of}&reveal_h=0&lookback=30").json()
    assert detail_after["pool_revision"] == 2
    assert detail_after["diagnosis"]["score"] == prev["selected_stock_delta"]["score_after"]

    # Rollback to v1 -> produces v3 and restores exact before recommendations!
    rb = client.post(
        "/api/v1/factors/rollback",
        json={"target_revision": 1, "expected_revision": 2},
    )
    assert rb.status_code == 200, rb.text
    assert rb.json()["pool_revision"] == 3
    assert rb.json()["n_custom_active"] == 0

    rec_restored = client.post("/api/v1/recommendations", json=rec_payload).json()
    assert rec_restored["pool_revision"] == 3
    restored_codes = [(r["rank"], r["ts_code"], round(r["debiased_score"], 2)) for r in rec_restored["recommendations"]]
    assert restored_codes == before_codes


def test_registry_idempotency_last_factor_guard_and_patch_revalidation(tmp_path: Path) -> None:
    npz_path = _make_panel_file(tmp_path, seed=11, n_days=100, n_stocks=22)
    data_dir = tmp_path / "runtime"
    app = create_app(data_path=str(npz_path), data_dir=str(data_dir), api_token="")
    client = TestClient(app)
    as_of = client.get("/api/v1/bootstrap").json()["default_as_of"]

    # 1. Admit a duplicate of a built-in factor as shadow (allowed), then try PATCH->active (MUST fail 0.70 wall!)
    factors_v1 = client.get("/api/v1/factors").json()
    builtin0 = factors_v1["factors"][0]
    shadow_res = client.post(
        "/api/v1/factors/admit",
        json={
            "expression": builtin0["expression"],
            "name": "重复拷贝测试",
            "category": builtin0["category"],
            "as_of_date": as_of,
            "target_status": "shadow",
            "expected_revision": 1,
        },
    )
    assert shadow_res.status_code == 200
    shadow_fid = shadow_res.json()["admitted_factor_id"]
    cur_rev = shadow_res.json()["pool_revision"]

    # Trying to activate duplicate shadow factor via PATCH MUST be rejected (no bypass!)
    act_fail = client.patch(
        f"/api/v1/factors/{shadow_fid}",
        json={"status": "active", "as_of_date": as_of, "expected_revision": cur_rev},
    )
    assert act_fail.status_code == 400
    assert "0.70" in act_fail.json()["detail"]

    # 2. Cannot disable the last remaining active factor
    active_ids = [f["factor_id"] for f in client.get("/api/v1/factors").json()["factors"] if f["status"] == "active"]
    for fid in active_ids[:-1]:
        r = client.patch(f"/api/v1/factors/{fid}", json={"status": "retired", "as_of_date": as_of})
        assert r.status_code == 200
    last_fail = client.patch(f"/api/v1/factors/{active_ids[-1]}", json={"status": "retired", "as_of_date": as_of})
    assert last_fail.status_code == 400
    assert "至少必须保留 1 个" in last_fail.json()["detail"]

    # 3. Re-instantiating FactorRegistry on the same DB MUST preserve user state idempotently
    reg2 = FactorRegistry(data_dir / "cockpit_user.db")
    snap2 = reg2.active_snapshot()
    assert len(snap2.factors) == 1
    assert snap2.factors[0].factor_id == active_ids[-1]


def test_factor_evaluation_and_preview_zero_lookahead(tmp_path: Path) -> None:
    panel_a = make_synthetic_panel(n_days=95, n_stocks=24, seed=23)
    panel_b = make_synthetic_panel(n_days=95, n_stocks=24, seed=23)
    as_of_idx = 70
    as_of = str(panel_a.dates[as_of_idx])

    # Heavily corrupt ALL bars strictly AFTER as_of_idx
    panel_b.fields["close"][as_of_idx + 1 :, :] *= 9.0
    panel_b.fields["raw_close"][as_of_idx + 1 :, :] *= 9.0
    panel_b.fields["open"][as_of_idx + 1 :, :] *= 9.0
    panel_b.fields["high"][as_of_idx + 1 :, :] *= 9.0
    panel_b.fields["low"][as_of_idx + 1 :, :] *= 9.0
    panel_b.fields["returns"][as_of_idx + 1 :, :] = 0.15

    reg = FactorRegistry(tmp_path / "causal.db")
    expr = "rank(-ts_mean((high - low) / (close + 0.0001), 5))"
    ev_a = reg.evaluate_candidate(panel_a, expr, as_of_date=as_of)
    ev_b = reg.evaluate_candidate(panel_b, expr, as_of_date=as_of)
    assert ev_a == ev_b

    prev_a = reg.preview_impact(panel_a, expression=expr, name="T", category="custom", as_of_date=as_of, reveal_horizon=0)
    prev_b = reg.preview_impact(panel_b, expression=expr, name="T", category="custom", as_of_date=as_of, reveal_horizon=0)
    assert prev_a["after_recommendations"] == prev_b["after_recommendations"]


# ---------------------------------------------------------------------------
# 2. Core HTTP Routes, CORS, Bearer Auth & Key Exfiltration Guard Tests
# ---------------------------------------------------------------------------


def test_core_http_endpoints_and_security_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    npz_path = _make_panel_file(tmp_path, seed=31, n_days=90, n_stocks=20)
    app = create_app(data_path=str(npz_path), data_dir=str(tmp_path / "sec"), api_token="top-secret-token")
    client = TestClient(app)

    # Read-only bootstrap works without auth
    boot = client.get("/api/v1/bootstrap")
    assert boot.status_code == 200
    assert boot.json()["auth_required"] is True
    as_of = boot.json()["default_as_of"]

    # CORS: localhost allowed, untrusted origin NOT reflected
    ok_cors = client.get("/api/v1/bootstrap", headers={"Origin": "http://127.0.0.1:8000"})
    assert ok_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
    bad_cors = client.get("/api/v1/bootstrap", headers={"Origin": "https://evil.example.com"})
    assert bad_cors.headers.get("access-control-allow-origin") is None

    # Auth enforcement on mutating endpoints: missing -> 401, wrong -> 403, valid -> 200
    r_401 = client.post("/api/v1/backtests", json={"expression": "rank(-returns)"})
    assert r_401.status_code == 401
    r_403 = client.post(
        "/api/v1/backtests",
        json={"expression": "rank(-returns)"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert r_403.status_code == 403
    auth_hdr = {"Authorization": "Bearer top-secret-token"}
    r_200 = client.post("/api/v1/backtests", json={"expression": "rank(-returns)"}, headers=auth_hdr)
    assert r_200.status_code == 200
    assert "summary" in r_200.json()

    rep_200 = client.post(
        "/api/v1/backtests/repair",
        json={"expression": "rank(-returns)", "peer_expression": "rank(-ts_delta(close, 5) / delay(close, 5))"},
        headers=auth_hdr,
    )
    assert rep_200.status_code == 200
    sweep = rep_200.json()["sweep"]
    assert len(sweep) >= 3
    for row in sweep:
        assert row["turnover"] is not None and row["max_corr_to_pool"] is not None and row["expression"]

    # Market overview, search, detail, counterfactuals, digests, skills, replays
    assert client.get(f"/api/v1/market/overview?as_of={as_of}").status_code == 200
    search = client.get(f"/api/v1/stocks/search?q=&as_of={as_of}&limit=5").json()["items"]
    assert len(search) == 5
    code0 = search[0]["ts_code"]
    assert client.get(f"/api/v1/stocks/{code0}/detail?as_of={as_of}").status_code == 200
    assert client.post(
        "/api/v1/counterfactuals/why-not",
        json={"as_of_date": as_of, "style": "balanced", "other_symbol": code0},
    ).status_code == 200
    assert client.post(
        "/api/v1/counterfactuals/reweight",
        json={"as_of_date": as_of, "style": "balanced", "new_style": "low_vol"},
    ).status_code == 200
    dig = client.post("/api/v1/digests", json={"as_of_date": as_of, "style": "defensive_value"})
    assert dig.status_code == 200
    assert "digest_id" in dig.json()
    assert client.get("/api/v1/skills").status_code == 200
    assert client.get("/api/v1/replays").status_code == 200

    # Server API key exfiltration guard: blank api_key + custom base_url MUST be rejected!
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-live-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://trusted.internal.example/v1")
    exfil = client.post(
        "/api/v1/ai/ask",
        json={
            "question": "分析一下",
            "as_of_date": as_of,
            "base_url": "https://attacker.example/v1",
            "api_key": "",
        },
        headers=auth_hdr,
    )
    assert exfil.status_code == 400
    assert "安全拦截" in exfil.json()["detail"]
    assert "sk-server-live-secret" not in exfil.json()["detail"]


# ---------------------------------------------------------------------------
# 3. Webhook SSRF Hardening Tests
# ---------------------------------------------------------------------------


def test_webhook_ssrf_blocks_scheme_port_private_ip_untrusted_host_and_redirects() -> None:
    bad_urls = [
        "http://open.feishu.cn/open-apis/bot/v2/hook/abc",  # non-HTTPS
        "https://open.feishu.cn:8443/open-apis/bot/v2/hook/abc",  # non-443 port
        "https://user:pass@open.feishu.cn/open-apis/bot/v2/hook/abc",  # embedded creds
        "https://127.0.0.1/hook",  # loopback IP
        "https://169.254.169.254/latest/meta-data/",  # cloud metadata IP
        "https://evil-attacker.example.com/hook",  # non-allowlisted domain
    ]
    for url in bad_urls:
        with pytest.raises(ValueError):
            validate_and_resolve_webhook(url)

    # DNS rebinding to private RFC1918 IP MUST be rejected even on allowlisted domain!
    fake_private_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.8", 443))]
    with patch("alphaforge.web.analytics.socket.getaddrinfo", return_value=fake_private_dns):
        with pytest.raises(ValueError, match="内网|回环|保留地址"):
            validate_and_resolve_webhook("https://open.feishu.cn/open-apis/bot/v2/hook/test")

    # 3xx redirect MUST NOT be followed and MUST fail loudly
    fake_public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]

    class _FakeRedirectConn:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def request(self, *args: Any, **kwargs: Any) -> None:
            return None

        def getresponse(self) -> Any:
            return SimpleNamespace(status=302, read=lambda n=-1: b"redirect")

        def close(self) -> None:
            return None

    with patch("alphaforge.web.analytics.socket.getaddrinfo", return_value=fake_public_dns), patch(
        "alphaforge.web.analytics._PinnedHTTPSConnection", _FakeRedirectConn
    ):
        with pytest.raises(ValueError, match="重定向"):
            push_digest_webhook("https://open.feishu.cn/open-apis/bot/v2/hook/test", "Title", "Body")


# ---------------------------------------------------------------------------
# 4. OpenAICompatBackend Safe `/v1/responses` Fallback & Caching Tests
# ---------------------------------------------------------------------------


class _FakeAPIError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def test_openai_compat_safe_responses_fallback_and_cache() -> None:
    _PROTOCOL_CACHE.clear()
    calls: List[str] = []

    class _FakeClient:
        def __init__(self, chat_exc: Exception) -> None:
            self._chat_exc = chat_exc
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
            self.responses = SimpleNamespace(create=self._resp_create)

        def _chat_create(self, **kwargs: Any) -> Any:
            calls.append("chat")
            raise self._chat_exc

        def _resp_create(self, **kwargs: Any) -> Any:
            calls.append("responses")
            return SimpleNamespace(output_text='{"action":"final","answer":"ok"}', status="completed")

    # 1. Explicit 405 Method Not Allowed -> falls back once and caches `responses`
    client_405 = _FakeClient(_FakeAPIError(405, "Method Not Allowed: use /v1/responses"))
    b1 = OpenAICompatBackend(base_url="https://codex-relay.test/v1", model="gpt-5-codex", client=client_405)
    txt1, meta1 = b1.generate([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    assert txt1 == '{"action":"final","answer":"ok"}'
    assert meta1["protocol"] == "responses"
    assert calls == ["chat", "responses"]

    # Second call with same (base_url, model) goes straight to responses (NO duplicate chat call!)
    txt2, _ = b1.generate([{"role": "user", "content": "second"}])
    assert txt2 == '{"action":"final","answer":"ok"}'
    assert calls == ["chat", "responses", "responses"]

    # 2. Model-not-found 404, 429 rate-limit, and 500 MUST NOT fall back!
    for code, msg in [
        (404, "The model 'gpt-unknown' does not exist"),
        (429, "Rate limit exceeded"),
        (500, "Internal server error"),
    ]:
        calls.clear()
        client_err = _FakeClient(_FakeAPIError(code, msg))
        b_err = OpenAICompatBackend(base_url=f"https://relay-{code}.test/v1", model="m1", client=client_err)
        with pytest.raises(_FakeAPIError):
            b_err.generate([{"role": "user", "content": "test"}])
        assert calls == ["chat"], f"Status {code} should NEVER trigger fallback!"

    # 3. Explicit api_mode="responses" bypasses chat entirely
    calls.clear()
    client_direct = _FakeClient(_FakeAPIError(500, "should not be called"))
    b_resp = OpenAICompatBackend(
        base_url="https://direct-resp.test/v1",
        model="m2",
        api_mode="responses",
        client=client_direct,
    )
    txt_r, _ = b_resp.generate([{"role": "user", "content": "hello"}])
    assert txt_r == '{"action":"final","answer":"ok"}'
    assert calls == ["responses"]
