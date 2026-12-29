<div align="center">

# AlphaForge-Agent

**An A-share quantitative research agent where newly validated factors directly drive live stock picks.**

Backtest a new factor, preview its exact before/after impact on stock scores and Top-K rankings, promote it to the versioned active pool, and roll back in one click anytime.

<p>
  <a href="https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml"><img src="https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.9%2B-2563EB?style=flat" alt="Python 3.9+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-059669?style=flat" alt="MIT License"></a>
  <a href="src/alphaforge/harness/mcp_server.py"><img src="https://img.shields.io/badge/MCP-FastMCP-6366F1?style=flat" alt="FastMCP"></a>
</p>

<p>
  <a href="README.md">Bilingual</a> · <b>English</b> · <a href="README_CN.md">简体中文</a>
  &nbsp;|&nbsp;
  <a href="#quickstart">Quickstart</a> ·
  <a href="#factor-research-closed-loop">Closed Loop</a> ·
  <a href="#comparison">Comparison</a> ·
  <a href="#cli--fastmcp">CLI &amp; MCP</a> ·
  <a href="#benchmarks--verification">Benchmarks</a> ·
  <a href="#documentation">Docs</a>
</p>

<img src="docs/assets/hero.gif" alt="AlphaForge-Agent product tour: 3-column workspace, counterfactual diagnosis, and factor impact preview" width="100%" />

</div>

---

## Why AlphaForge-Agent

- **Closed-Loop Factor Governance**: Candidate expressions pass a zero-`eval` anti-lookahead AST check, realistic A-share backtesting (T+1, board-aware limit-up/down blocking, asymmetric fees), and a `0.70` correlation wall — then show an exact **Before vs. After Top-K & stock-score impact preview** before versioned admission and 1-click rollback.
- **Grounded Evidence & Live Counterfactuals**: Every scoring, 6-item discipline check, CGIR upgrade pick, and counterfactual recomputation (*Why #1? / Why not stock X? / What if low-vol?*) is causally truncated to `<= as_of_date`, with deterministic `{{E#}}` number hydration to avoid fabricated figures.
- **Zero API Lock-In & 5-Second Offline Demo**: Full stock scoring, multi-channel picks, factor backtesting, active-pool rollback, and daily digests work with zero LLM keys. Optionally connect local Qwen/Ollama or any OpenAI-compatible API (including safe `/v1/responses` fallback) and FastMCP.

---

## Quickstart

Launch the complete 3-column Web App in 5 seconds using the built-in calibrated synthetic market bundle (no API key or external download required):

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[ui]"

# Generate the fixed-seed synthetic demo bundle and start the Web UI (http://127.0.0.1:8000)
alphaforge demo --launch-ui --port 8000
```

For on-demand real A-share data fetching (`baostock` / `akshare`), LLM `/v1/responses` configuration, Feishu/WeCom SSRF-safe webhooks, and remote Bearer auth, see the [Configuration Guide](docs/CONFIGURATION.md).

---

## Factor Research Closed Loop

Standalone backtest scripts stop at an equity curve, while generic LLM stock chatbots cannot validate or promote new signals. AlphaForge-Agent unifies research and live ranking through a versioned **`FactorRegistry`**:

<img src="docs/assets/factor-loop.svg" alt="Factor Research to Live Selection Closed Loop" width="100%" />

1. **Exact Preview-to-Admit Parity**: `POST /api/v1/factors/preview-impact` shares the exact deterministic weight mapping and recommender engine as production picks — the previewed `After` Top-K matches live recommendations after admission.
2. **Unified Admission & Re-Activation Gate**: Both new factor admission and `PATCH` re-activation enforce AST validation, coverage (≥ 75%), and `max(|corr|) < 0.70`, with optimistic locking (`HTTP 409`) against stale previews.
3. **Immutable Snapshots & 1-Click Rollback**: Every pool mutation records an immutable `pool_revisions` snapshot so you can revert to any prior revision and restore previous rankings instantly.

<img src="docs/assets/impact-preview.png" alt="Before vs After Factor Impact Preview and Active Pool Rollback" width="100%" />

---

## Comparison

| Project / Approach | Causal / Anti-Lookahead Control | Backtest & Deduplication | Pre-Admission Ranking Preview | Versioned Pool & Rollback | Interactive Web UI | MCP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AlphaForge-Agent** | `<= as_of_date` + AST gate | T+1 / Limits + `0.70` wall | **Yes (exact parity)** | **Yes (1-click)** | 3-column SPA | FastMCP |
| `daily_stock_analysis` | Live quotes & news | — | — | — | Digest / Web | — |
| `Qlib` | Quant data pipeline | Full factor & ML framework | — | — | — | — |
| `RD-Agent` | Automated R&D pipeline | Automated factor/model iteration | — | — | Experiment UI | — |
| Generic LLM Stock Bots | Prompt / external search | — | — | — | Chat UI | Partial |

<sub>Based on public project scope; capabilities outside a project's focus are marked <code>—</code>. AlphaForge-Agent focuses on a lightweight, reproducible loop from factor validation to live ranking governance.</sub>

---

## CLI & FastMCP

Every deterministic tool is accessible via CLI or the built-in FastMCP server:

```bash
# 1) Grounded stock audit truncated to a target trading date
alphaforge score 600519.SH --as-of latest

# 2) Controllable CGIR upgrade picks & daily Markdown digest
alphaforge recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility
alphaforge digest --style defensive_value --as-of latest

# 3) Run the FastMCP server to expose all deterministic quant tools to external agents
pip install -e ".[mcp]" && python -m alphaforge.harness.mcp_server
```

<details>
<summary>Sample real output from <code>alphaforge score 600519.SH --as-of latest</code></summary>

```json
{
  "ts_code": "600519.SH",
  "name": "贵州茅台",
  "as_of_date": "20261225",
  "close_price": 1531.49,
  "score": 56.2,
  "score_band": [44.2, 68.2],
  "industry_rank": "1/4",
  "n_factors_active": 6,
  "top_positive": [
    {"name": "5日缩量短线反转", "percentile": 72.5, "signed_points": 4.17},
    {"name": "10日量价背离", "percentile": 67.7, "signed_points": 3.27}
  ],
  "top_negative": [
    {"name": "股息率防御", "percentile": 25.6, "signed_points": -3.16}
  ]
}
```

</details>

---

## Benchmarks & Verification

Summary of out-of-sample (OOS) evaluation on 2 years of active A-share equities (500 liquid stocks, strict temporal split) against `Direct-RAG`, `ReAct`, `Reflexion`, `AlphaAgent`, and `RD-Agent(Q)` (see [Benchmarks](docs/BENCHMARKS.md) for all 5 tables, audit charts, limitations, and reproduction commands):

| Benchmark | Headline Result | Reference Comparison |
| :--- | :---: | :--- |
| Crowded 6-Factor Mining (`CrowdedPool-OOS-10`) | Net Sharpe **`2.39`** · Orthogonal Pass **`100%`** | MDD `2.8%` (vs. `Offline-SFT` `0%` pass / `7.5%` MDD) |
| Multi-Hop Audit & Redlines (`HardAgent-OOS-18`) | `FActScore-F1` **`91.2%`** · Violations **`0.0%`** | `pass@1` `88.9%` (vs. `ReAct 0%` / `Reflexion 16.7%`) |
| 6-Ch CGIR + MMR Diversity (32 cuts) | Pairwise Corr **`-58.7%`** (`0.356 → 0.147`) | Full-market `NDCG@5 +18.6%`, target dim `+30.8%` |
| 20% Memory Poisoning Recovery | Poison Reuse **`0.0%`** · Unseen Style **`90.0%`** | `3/3` blocked pre-admission (vs. `Reflexion` unrecovered) |

- **Automated Regression Suite**: CI runs `ruff` and `pytest` (**32 passing tests**) covering future-perturbation invariance, Preview → Admit → Rollback parity, `HTTP 409` optimistic locking, SSRF/CORS/Bearer auth, key-exfiltration lock, DeepSeek family quotas, compact `mmap` panels, and `/v1/responses` fallback request counts.

---

## Documentation

| Document | Description |
| :--- | :--- |
| [Architecture](docs/ARCHITECTURE.md) | 4-tier architecture diagram, `FactorRegistry` dataflow, and repository layout |
| [Benchmarks](docs/BENCHMARKS.md) | Full 5 OOS benchmark tables, audit dashboards, provenance, and reproduction CLI |
| [Configuration](docs/CONFIGURATION.md) · [Family Mobile Edition](docs/DEPLOY_FAMILY.md) | Optional extras, local A-share fetch, DeepSeek quota accounts, `/family` mobile UI & Docker deploy |
| [Roadmap](ROADMAP.md) | Completed milestones (Phase 1 security & Phase 2 closed loop) and upcoming work |
| [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) | Local dev workflow, contributor invariants, and release history |
| [Security Policy](SECURITY.md) | Private vulnerability reporting, security boundaries, and deployment notes |

---

## Disclaimer & License

- All scores, discipline checks, rankings, and backtests are for quantitative research and educational review only and **do not constitute investment advice**. Passing anti-lookahead and security regression tests does not eliminate all real-world market bias or equate to a formal security audit.
- Code is licensed under the [MIT License](LICENSE). The repository bundles only calibrated synthetic demo fixtures and does not redistribute third-party real market data.
