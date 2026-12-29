# Changelog

All notable changes to **AlphaForge-Agent** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Version 2 Mobile-First Parents Edition (`/family` & `ALPHAFORGE_APP_MODE=family`)**:
  - Elder-friendly mobile-first UI (`family.html`/`family.css`/`family.js`) with large-font toggle, circular health score ring, 6 transparent conservative rules (hard safety caps for ST/suspended/loss-making/chasing/speculative turnover), industry-diversified blue-chip steady picks (`/api/v1/family/picks`), WeChat summary copy, and 3-tab mobile bottom navigation.
  - Server-funded DeepSeek AI advisor (`/api/v1/family/ai/ask`) with PBKDF2-SHA256 SQLite accounts (`src/alphaforge/web/auth.py`), `HttpOnly` signed 30-day session cookies, per-user daily quota + global daily cap + anti-double-tap cooldown + automatic quota refund on upstream failure, isolated per-user watchlists, admin account drawer, and `alphaforge user` CLI.
- **Compact `float32 + mmap` Full A-Share Engine & Deployment Kit**:
  - `save_panel_compact` / `load_panel_compact` (5,502 A-shares × 250 days in 80.3 MB disk, loads in 147 ms via memory-mapped zero-copy reads) + `POST /api/v1/market/reload` hot reload.
  - Free daily A-share incremental sync script (`scripts/sync_ashare_daily.py`), Hugging Face Spaces / Render ready `Dockerfile`, and [Family Deployment Guide](docs/DEPLOY_FAMILY.md).
- Bilingual English homepage ([README_EN.md](README_EN.md)) & pure Chinese homepage ([README_CN.md](README_CN.md)) with top-level language switcher.
- Community & contribution hygiene: [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), structured GitHub YAML Issue Forms (bug / feature / data & backtest discrepancy), and PR checklist template.

## [0.2.0] - 2026-12-27

### Added
- **Versioned Active Factor Pool Closed Loop (`FactorRegistry`)** (`src/alphaforge/web/registry.py`):
  - SQLite-backed factor lifecycle (`active` / `shadow` / `retired` / delete custom) with idempotent built-in 6-factor seeding and immutable `pool_revisions` snapshots.
  - Strictly causal (`<= as_of_date`) candidate evaluation with unified AST safety, coverage (≥ 75%), and `max(|corr|) < 0.70` wall enforced on both admission and `PATCH` re-activation.
  - Exact Before/After Impact Preview (`POST /api/v1/factors/preview-impact`) matching live Top-K picks & stock score 100% identically upon admission (`POST /api/v1/factors/admit`), with optimistic concurrency (`HTTP 409`) and 1-click revision rollback (`POST /api/v1/factors/rollback`).
  - Live Web UI integration: clickable Active Pool revision badges on Tab 1, Before/After Impact Preview card, Active Factor Pool table & rollback controls on Tab 2, plus one-click repaired-expression application.
- **Production Security, Reliability & Protocol Compatibility**:
  - IP-pinned HTTPS:443 SSRF-hardened webhook delivery blocking private/loopback/link-local IPs, embedded credentials, env proxies, and 3xx redirects.
  - Localhost-only default CORS, optional `ALPHAFORGE_API_TOKEN` Bearer auth (mandatory when binding non-localhost `--host`), server-key `base_url` exfiltration lock on `/api/v1/ai/ask`, and `sessionStorage`-only browser secret storage.
  - SQLite WAL mode + `busy_timeout=5000` + CWD-independent `ALPHAFORGE_DATA_DIR` resolution + `anyio` concurrency/timeout guards.
  - Safe `/v1/responses` protocol fallback & per-`(base_url, model)` caching in `OpenAICompatBackend` with `max_retries=0` (compatible with Codex / CC Switch relays without duplicate billing on 429/5xx/model-404).
- **CI & Documentation Upgrade**:
  - Comprehensive FastAPI HTTP, security, `/v1/responses`, and closed-loop parity test suite (`tests/test_web_http.py`, 28/28 tests passing in CI with `.[dev,ui]`).
  - Concise redesigned homepage, deterministic `factor-loop.svg` & updated `architecture_v2.jpg`, animated `hero.gif`, and split documentation (`docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/CONFIGURATION.md`, `ROADMAP.md`, `SECURITY.md`).

### Fixed
- Included missing `turnover`, `max_corr_to_pool`, `expression`, and `qualified` fields in `ResidualRepairReport.to_dict()` sweep rows so the Web UI deduplication table renders clean values without `NaN`.
- Removed background CSS transitions that could freeze button/card surfaces when toggling Dark Mode in Chromium webviews.

## [0.1.0] - 2026-12-26

### Added
- Zero-`eval` AST Factor DSL with anti-lookahead positive-window validation and A-share realistic backtester (T+1, board-aware limit-up/down blocking, asymmetric transaction fees, industry/market-cap neutralization).
- 6-channel dynamic-quota + CGIR controllable upgrade + crowding-penalty + MMR diversity stock recommendation engine and live counterfactual engine (`why_not` / `reweight`).
- Deterministic `Evidence-ID {{E#}}` hydration, verifiable persistent `SkillMemory` (conflict adjudication + Bootstrap CI gating), Action-Only SFT + online GRPO RL loop, and FastMCP server.
- Modern 3-column zero-build FastAPI Web App (TradingView Lightweight Charts, 6-item quantitative discipline checklist, pinyin search + SQLite watchlist, sector rotation bar, Light/Dark themes, daily Markdown digest).
- Dual-track CLI (`alphaforge demo | fetch | score | recommend | digest | eval | ui`) with 5-second zero-copyright synthetic demo bundle and OOS evaluation suite.
