"""AlphaForge-Agent Modern Fintech Cockpit: Left-Right Linked Stock Scorer <-> 6-Channel CGIR Recommender + Factor Forge."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover - optional UI dependency
    go = None  # type: ignore[assignment]
    make_subplots = None  # type: ignore[assignment]

try:
    import streamlit as st
except ImportError:  # pragma: no cover - optional UI dependency
    st = None  # type: ignore[assignment]

from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
    FactorPoolSnapshot,
    OpenAICompatBackend,
    SkillMemory,
    render_grounded_pitch,
    run_residual_repair,
)
from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    UserPreference,
    backtest_expression,
    counterfactual_ablate_factor,
    counterfactual_reweight,
    explain_why_not_recommended,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)

_cache_resource = st.cache_resource if st is not None else (lambda fn: fn)

PLOTLY_BASE_LAYOUT: Dict[str, Any] = {
    "paper_bgcolor": "rgba(18, 24, 38, 0.0)",
    "plot_bgcolor": "rgba(11, 15, 25, 0.45)",
    "font": {"color": "#CBD5E1", "family": "Inter, -apple-system, BlinkMacSystemFont, 'Noto Sans SC', sans-serif", "size": 12},
    "xaxis": {"gridcolor": "rgba(148, 163, 184, 0.10)", "zerolinecolor": "rgba(148, 163, 184, 0.18)"},
    "yaxis": {"gridcolor": "rgba(148, 163, 184, 0.10)", "zerolinecolor": "rgba(148, 163, 184, 0.18)"},
}

STYLE_LABELS: Dict[str, str] = {
    "defensive_value": "稳健低波高股息 (defensive_value)",
    "balanced": "均衡配置 (balanced)",
    "low_vol": "极致低波防守 (low_vol)",
    "short_reversal": "短线超跌反转 (short_reversal)",
    "momentum": "量价趋势动量 (momentum)",
}

CHANNEL_SHORT: Dict[str, str] = {
    "ch_factor_composite": "综合因子",
    "ch_style_value": "估值红利",
    "ch_style_reversal": "短线反转",
    "ch_style_lowvol": "低波防御",
    "ch_style_pv_liq": "量价流动",
    "ch_cgir_i2i": "CGIR 互补",
}


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', sans-serif;
            font-variant-numeric: tabular-nums;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1520px;
        }
        /* Hide default Streamlit chrome clutter */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header[data-testid="stHeader"] {background: rgba(11, 15, 25, 0.85); backdrop-filter: blur(10px);}

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0E1422 0%, #090D16 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.12);
        }

        /* Top Hero Banner */
        .af-hero {
            background: radial-gradient(circle at 12% 20%, rgba(56, 189, 248, 0.18), transparent 45%),
                        radial-gradient(circle at 88% 80%, rgba(99, 102, 241, 0.16), transparent 48%),
                        linear-gradient(135deg, #111827 0%, #0F172A 100%);
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 16px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 32px rgba(2, 6, 23, 0.55);
        }
        .af-hero-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
        }
        .af-hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #F8FAFC 0%, #7DD3FC 55%, #A5B4FC 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .af-hero-sub {
            color: #94A3B8;
            font-size: 0.88rem;
            margin-top: 0.28rem;
        }
        .af-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .af-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 500;
            background: rgba(30, 41, 59, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            color: #E2E8F0;
        }
        .af-pill-cyan {
            background: rgba(14, 165, 233, 0.14);
            border-color: rgba(56, 189, 248, 0.38);
            color: #7DD3FC;
        }
        .af-pill-emerald {
            background: rgba(16, 185, 129, 0.14);
            border-color: rgba(52, 211, 153, 0.36);
            color: #6EE7B7;
        }
        .af-pill-amber {
            background: rgba(245, 158, 11, 0.14);
            border-color: rgba(251, 191, 36, 0.38);
            color: #FCD34D;
        }
        .af-pill-rose {
            background: rgba(244, 63, 94, 0.14);
            border-color: rgba(251, 113, 133, 0.38);
            color: #FDA4AF;
        }

        /* Section Surface Card */
        .af-section-hdr {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.5rem;
            margin-bottom: 0.8rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        }
        .af-section-title {
            font-size: 1.06rem;
            font-weight: 600;
            color: #F1F5F9;
            margin: 0;
        }
        .af-section-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.10);
            border: 1px solid rgba(56, 189, 248, 0.25);
            padding: 0.16rem 0.55rem;
            border-radius: 6px;
        }

        /* KPI Stat Cards */
        .af-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.65rem 0 0.9rem 0;
        }
        .af-kpi-grid-3 {
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }
        .af-kpi-card {
            background: linear-gradient(160deg, rgba(22, 30, 46, 0.92), rgba(15, 23, 42, 0.88));
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-top: 2px solid rgba(56, 189, 248, 0.55);
            border-radius: 12px;
            padding: 0.78rem 0.92rem;
        }
        .af-kpi-label {
            font-size: 0.74rem;
            color: #94A3B8;
            margin-bottom: 0.22rem;
        }
        .af-kpi-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.28rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.2;
        }
        .af-kpi-sub {
            font-size: 0.73rem;
            color: #64748B;
            margin-top: 0.2rem;
        }
        .af-up { color: #FB7185 !important; }     /* A-share Red = Up */
        .af-down { color: #34D399 !important; }   /* A-share Green = Down */
        .af-cyan { color: #38BDF8 !important; }

        /* Grounded Pitch Card */
        .af-pitch-box {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.96), rgba(17, 24, 39, 0.92));
            border: 1px solid rgba(56, 189, 248, 0.32);
            border-left: 4px solid #38BDF8;
            border-radius: 12px;
            padding: 1.0rem 1.15rem;
            margin: 0.6rem 0 0.85rem 0;
            box-shadow: 0 8px 24px rgba(2, 6, 23, 0.4);
        }
        .af-pitch-head {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.55rem;
        }
        .af-pitch-title {
            font-size: 0.90rem;
            font-weight: 600;
            color: #7DD3FC;
        }
        .af-pitch-body {
            font-size: 0.84rem;
            line-height: 1.68;
            color: #E2E8F0;
            white-space: pre-wrap;
        }

        /* Recommended Stock Cards */
        .af-stock-card {
            background: linear-gradient(135deg, rgba(20, 27, 45, 0.92), rgba(15, 23, 42, 0.86));
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.82rem 1.0rem;
            margin-bottom: 0.58rem;
            transition: border-color 0.15s ease;
        }
        .af-stock-card:hover {
            border-color: rgba(56, 189, 248, 0.45);
        }
        .af-stock-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.6rem;
            flex-wrap: wrap;
        }
        .af-rank-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 7px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 700;
            background: linear-gradient(135deg, #0284C7, #6366F1);
            color: #FFFFFF;
            margin-right: 0.45rem;
        }
        .af-rank-1 { background: linear-gradient(135deg, #F59E0B, #EA580C); }
        .af-stock-name {
            font-size: 0.98rem;
            font-weight: 600;
            color: #F8FAFC;
        }
        .af-stock-code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.80rem;
            color: #94A3B8;
            margin-left: 0.35rem;
        }
        .af-score-bar-wrap {
            width: 100%;
            height: 6px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.16);
            margin: 0.48rem 0 0.45rem 0;
            overflow: hidden;
        }
        .af-score-bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #0EA5E9 0%, #38BDF8 55%, #818CF8 100%);
        }
        .af-stock-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.76rem;
            color: #94A3B8;
        }
        .af-chip {
            padding: 0.12rem 0.48rem;
            border-radius: 5px;
            font-size: 0.72rem;
            background: rgba(51, 65, 85, 0.65);
            color: #CBD5E1;
            border: 1px solid rgba(148, 163, 184, 0.15);
        }
        .af-chip-cgir {
            background: rgba(99, 102, 241, 0.18);
            border-color: rgba(129, 140, 248, 0.45);
            color: #C7D2FE;
        }

        /* Skill Memory Cards */
        .af-skill-card {
            background: rgba(18, 24, 38, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 3px solid #6366F1;
            border-radius: 11px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.65rem;
        }
        .af-skill-card-evolved {
            border-left-color: #10B981;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.08), rgba(18, 24, 38, 0.92));
        }

        /* Tabs polish */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            padding: 0.55rem 1.05rem !important;
            border-radius: 8px 8px 0 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@_cache_resource
def load_market_panel(data_path: str, strict_explicit: bool = False) -> MarketPanel:
    p = Path(data_path)
    ext = p.suffix.lower()
    if p.exists() and ext == ".npz":
        return load_panel_npz(p)
    if p.exists() and ext == ".db":
        return load_panel_from_sqlite(p, top_n_liquid=500)
    if strict_explicit:
        if not p.exists():
            raise FileNotFoundError(f"Configured market panel path does not exist: {p}")
        raise ValueError(f"Unsupported market panel extension {p.suffix!r} for {p}; expected '.npz' or '.db'.")
    return make_synthetic_panel(n_days=220, n_stocks=80)


def _optional_llm_backend(base_url: str, api_key: str, model: str) -> Optional[OpenAICompatBackend]:
    if not base_url.strip() or not model.strip():
        return None
    try:
        return OpenAICompatBackend(base_url=base_url.strip(), api_key=api_key.strip() or "EMPTY", model=model.strip())
    except Exception:
        return None


def _kpi_card_html(label: str, value: str, sub: str = "", val_class: str = "") -> str:
    return (
        f'<div class="af-kpi-card">'
        f'<div class="af-kpi-label">{html.escape(label)}</div>'
        f'<div class="af-kpi-val {val_class}">{html.escape(value)}</div>'
        f'<div class="af-kpi-sub">{html.escape(sub)}</div>'
        f"</div>"
    )


def build_pit_snapshot_strip_html(snapshot: FactorPoolSnapshot) -> str:
    """Pure-Python HTML renderer for the Tab 1 PIT FactorPoolSnapshot summary strip."""
    n_base = sum(1 for e in snapshot.evidence if e.source == "starter_baseline")
    n_ev = len(snapshot.evolved_factor_ids)
    n_act = len(snapshot.active_evolved_factor_ids)
    return (
        '<div class="af-kpi-grid" style="margin-bottom:0.65rem;">'
        + _kpi_card_html("因子池时点快照 (PIT)", snapshot.as_of_date, f"Snapshot #{snapshot.snapshot_id[:8]}", "af-cyan")
        + _kpi_card_html("基础 + 进化因子", f"{n_base} + {n_ev}", f"其中激活进化因子 {n_act} 条")
        + _kpi_card_html("动态赋权口径", "60D 收缩 ICIR", "仅用 realized_at <= 决策日", "af-cyan")
        + _kpi_card_html("历史入池 Epoch", f"E{snapshot.epoch}", "严格隔离未来入池因子")
        + "</div>"
    )


def build_evolved_attribution_html(snapshot: FactorPoolSnapshot, card: Any) -> str:
    """Render compact evolved-factor attribution cards (distinct from leave-one-out ablation delta)."""
    contrib_map = {c.factor_id: c for c in (getattr(card, "contributions", None) or [])}
    factor_map = {f.factor_id: f for f in snapshot.factors}
    blocks: list[str] = []
    for ev in snapshot.evidence:
        if ev.source == "starter_baseline":
            continue
        pf = factor_map.get(ev.factor_id)
        if pf is None:
            continue
        c_obj = contrib_map.get(ev.factor_id)
        pct_txt = f"{c_obj.percentile * 100.0:.1f}%" if (c_obj is not None and c_obj.percentile is not None) else "N/A"
        pts_txt = f"{c_obj.signed_points:+.2f} 分" if c_obj is not None else "0.00 分"
        sh_txt = f"{ev.shrunk_icir:+.2f}" if ev.shrunk_icir is not None else "N/A"
        blocks.append(
            f'<div class="af-skill-card af-skill-card-evolved" style="padding:0.65rem 0.85rem;">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">'
            f'<span style="font-weight:600;color:#F8FAFC;font-size:0.86rem;">{html.escape(pf.name)} '
            f'<code style="font-size:0.74rem;color:#7DD3FC;">{html.escape(pf.factor_id)}</code></span>'
            f'<span class="af-pill af-pill-emerald" style="padding:0.08rem 0.45rem;font-size:0.70rem;">'
            f'权重 {ev.weight:+.2f}</span></div>'
            f'<div style="font-size:0.75rem;color:#94A3B8;margin-top:0.28rem;">'
            f'入池日 <code>{html.escape(str(ev.admitted_asof or "-"))}</code> · '
            f'最近已实现 IC <code>{html.escape(str(ev.last_realized_at or "-"))}</code> · '
            f'样本 <b>{ev.n_obs}</b> · 收缩 ICIR <b>{html.escape(sh_txt)}</b> · '
            f'个股分位 <b>{html.escape(pct_txt)}</b>（加权归因 {html.escape(pts_txt)}）'
            f'</div></div>'
        )
    return "\n".join(blocks)


def build_ablation_summary_html(ablation: Dict[str, Any]) -> str:
    """Render compact controlled single-factor ablation delta card."""
    sc = ablation.get("score") or {}
    rec_d = ablation.get("recommendation") or {}
    if sc and sc.get("delta_points") is not None:
        dp = float(sc["delta_points"])
        sc_val = f"{dp:+.2f} 分"
        sc_sub = f"{float(sc['without']):.2f} → {float(sc['full']):.2f} ({sc.get('name', '')})"
        sc_cls = "af-up" if dp >= 0 else "af-down"
    else:
        sc_val = "N/A"
        sc_sub = "移除后缺少有效暴露或未指定个股"
        sc_cls = ""
    entered = rec_d.get("entered_with_factor") or []
    dropped = rec_d.get("dropped_with_factor") or []
    retained = rec_d.get("retained") or []
    ov = float(rec_d.get("overlap_at_k", 1.0)) * 100.0
    return (
        '<div class="af-kpi-grid af-kpi-grid-3" style="margin-top:0.45rem;">'
        + _kpi_card_html("个股边际 ΔScore", sc_val, sc_sub, sc_cls)
        + _kpi_card_html(
            f"Top-{rec_d.get('top_k', 5)} 替换",
            f"+{len(entered)} / -{len(dropped)}",
            f"保留 {len(retained)} 只 · 重合度 {ov:.0f}%",
            "af-cyan",
        )
        + _kpi_card_html(
            "控制变量锁定",
            str(rec_d.get("style", "")),
            f"日期 {ablation.get('as_of_date', '')} · 锚点/MMR/其余权重不变",
        )
        + "</div>"
    )


def _build_score_gauge(score: float, lo: float, hi: float, name: str, ts_code: str) -> go.Figure:
    bar_color = "#FB7185" if score >= 72 else ("#38BDF8" if score >= 45 else "#34D399")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score, 1),
            number={"suffix": " / 100", "font": {"size": 28, "color": "#F8FAFC", "family": "JetBrains Mono"}},
            title={"text": f"{name} ({ts_code}) · 置信区间 {lo:.1f}~{hi:.1f}", "font": {"size": 12, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#475569", "tickfont": {"size": 10, "color": "#64748B"}},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(15, 23, 42, 0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(148, 163, 184, 0.18)",
                "steps": [
                    {"range": [0, 40], "color": "rgba(52, 211, 153, 0.10)"},
                    {"range": [40, 70], "color": "rgba(56, 189, 248, 0.08)"},
                    {"range": [70, 100], "color": "rgba(251, 113, 133, 0.12)"},
                ],
                "threshold": {"line": {"color": "#FCD34D", "width": 2}, "thickness": 0.75, "value": 50.0},
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=205,
        margin=dict(l=18, r=18, t=34, b=6),
    )
    return fig


def _build_kline_chart(panel: MarketPanel, ts_code: str, name: str, as_of_global: str) -> go.Figure:
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_global)
    s0 = max(0, d_idx - 59)
    ds = [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in panel.dates[s0 : d_idx + 1]]
    op = panel.fields["raw_open"][s0 : d_idx + 1, s_idx]
    hi = panel.fields["raw_high"][s0 : d_idx + 1, s_idx]
    lo = panel.fields["raw_low"][s0 : d_idx + 1, s_idx]
    cl = panel.fields["raw_close"][s0 : d_idx + 1, s_idx]
    vol = panel.fields["volume"][s0 : d_idx + 1, s_idx]
    ma5 = pd.Series(cl).rolling(5, min_periods=1).mean().to_numpy()
    ma20 = pd.Series(cl).rolling(20, min_periods=1).mean().to_numpy()
    vol_colors = ["rgba(244, 63, 94, 0.55)" if c >= o else "rgba(16, 185, 129, 0.55)" for o, c in zip(op, cl)]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.74, 0.26],
    )
    fig.add_trace(
        go.Candlestick(
            x=ds,
            open=op,
            high=hi,
            low=lo,
            close=cl,
            increasing_line_color="#F43F5E",
            increasing_fillcolor="#F43F5E",
            decreasing_line_color="#10B981",
            decreasing_fillcolor="#10B981",
            name="K线",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=ds, y=ma5, mode="lines", line=dict(color="#FBBF24", width=1.4), name="MA5"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ds, y=ma20, mode="lines", line=dict(color="#38BDF8", width=1.4), name="MA20"), row=1, col=1)
    fig.add_trace(go.Bar(x=ds, y=vol, marker_color=vol_colors, name="成交量", showlegend=False), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"{name} 近 60 日行情（红涨绿跌 · 物理截断至 {as_of_global}）", font=dict(size=13, color="#E2E8F0")),
        height=310,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=11)),
        margin=dict(l=10, r=10, t=42, b=10),
        **PLOTLY_BASE_LAYOUT,
    )
    fig.update_xaxes(type="category", nticks=6, gridcolor="rgba(148, 163, 184, 0.08)")
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.08)")
    return fig


def _render_stock_cards(rec_dict: Dict[str, Any], reveal_h: int) -> None:
    for item in rec_dict.get("recommendations") or []:
        rk = int(item["rank"])
        rk_cls = "af-rank-badge af-rank-1" if rk == 1 else "af-rank-badge"
        raw_s = float(item["raw_score"])
        deb_s = float(item["debiased_score"])
        bar_w = max(4.0, min(100.0, deb_s))
        ch_chips = "".join(
            f'<span class="af-chip">{html.escape(CHANNEL_SHORT.get(c, c))}</span>'
            for c in (item.get("recall_channels") or [])
        )
        cgir_chip = ""
        if item.get("cgir_gain") is not None:
            cgir_chip = f'<span class="af-chip af-chip-cgir">CGIR短板提升 {item["cgir_gain"]:+.1f}%</span>'
        tm_chip = ""
        if reveal_h > 0 and item.get("realized_excess_pct") is not None:
            ex = float(item["realized_excess_pct"])
            tm_cls = "af-pill-rose" if ex >= 0 else "af-pill-emerald"
            tm_chip = f'<span class="af-pill {tm_cls}" style="padding:0.12rem 0.5rem;font-size:0.72rem;">{reveal_h}日超额 {ex:+.2f}%</span>'
        reasons = " · ".join(item.get("top_reasons") or [])
        crowd_note = f"（拥挤度扣减 {raw_s - deb_s:.1f}）" if abs(raw_s - deb_s) >= 0.1 else ""
        st.markdown(
            f"""
            <div class="af-stock-card">
              <div class="af-stock-top">
                <div>
                  <span class="{rk_cls}">{rk}</span>
                  <span class="af-stock-name">{html.escape(str(item['name']))}</span>
                  <span class="af-stock-code">{html.escape(str(item['ts_code']))}</span>
                  <span class="af-chip" style="margin-left:0.35rem;">{html.escape(str(item['industry']))}</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.55rem;">
                  {tm_chip}
                  <span style="font-family:'JetBrains Mono',monospace;font-size:0.84rem;color:#94A3B8;">¥{item['close_price']:.2f}</span>
                  <span style="font-family:'JetBrains Mono',monospace;font-size:1.02rem;font-weight:700;color:#38BDF8;">{deb_s:.1f} 分</span>
                </div>
              </div>
              <div class="af-score-bar-wrap"><div class="af-score-bar-fill" style="width:{bar_w:.1f}%;"></div></div>
              <div class="af-stock-meta">
                {ch_chips}{cgir_chip}
                <span style="color:#64748B;">最大相关性 {item['max_corr_to_selected']:.3f}{html.escape(crowd_note)}</span>
              </div>
              <div style="font-size:0.77rem;color:#CBD5E1;margin-top:0.35rem;">核心依据：{html.escape(reasons)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    if st is None or go is None or make_subplots is None:
        raise ImportError("Install optional UI extras first: pip install -e '.[ui]'")
    st.set_page_config(
        page_title="AlphaForge-Agent | A-Share Quant & RecSys Cockpit",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    with st.sidebar:
        st.markdown("### ◆ AlphaForge 控制台")
        env_override = os.getenv("ALPHAFORGE_DATA_PATH", "").strip()
        if env_override:
            default_data = env_override
        elif Path("data/processed/ashare_top500.npz").exists():
            default_data = "data/processed/ashare_top500.npz"
        elif Path("data/demo/synthetic_ashare_demo.npz").exists():
            default_data = "data/demo/synthetic_ashare_demo.npz"
        else:
            default_data = "data/raw/a_share_daily.db"
        data_path = st.text_input("行情快照路径 (.npz / .db)", value=default_data)
        panel = load_market_panel(data_path, strict_explicit=bool(env_override) and data_path == env_override)
        is_demo_mode = str(panel.metadata.get("source", "")).lower().startswith("synthetic")
        st.caption(f"标的池：`{panel.n_stocks}` 只 · `{panel.n_days}` 交易日 (`{panel.dates[0]} ~ {panel.dates[-1]}`)")
        if is_demo_mode:
            st.info("当前为纯合成仿真演示集（SIMULATED DEMO）。运行 `alphaforge fetch --source baostock` 可按需拉取本地真实 A 股。")

        ledger_default = os.getenv("ALPHAFORGE_LEDGER_PATH", "").strip() or "runs/cockpit_ledger.db"
        ledger_path = st.text_input("AlphaStore 进化账本路径 (.db)", value=ledger_default)
        use_pit_pool = st.checkbox("启用 PIT 时点因子池快照（60日滚动收缩 ICIR）", value=True)

        as_of_global = st.selectbox(
            "时光机截至日期（零前视截断）",
            list(panel.dates[::-1]),
            index=min(15, panel.n_days - 1),
        )
        reveal_h = st.selectbox("时光机未来揭晓交易日（0=盲测）", [0, 5, 10, 20], index=0)

        st.divider()
        st.markdown("#### 本地模型接入（可选）")
        use_llm = st.checkbox("启用本地 Qwen3.5-4B / OpenAI API", value=False)
        llm_base = st.text_input("Base URL", value=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
        llm_model = st.text_input("Model ID", value=os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B"))
        llm_key = st.text_input("API Key", value=os.getenv("OPENAI_API_KEY", "EMPTY"), type="password")

        st.divider()
        rsi_skill_path = Path("runs/alphaforge_qwen35_4b/skill_memory_rsi.json")
        v2_skill_path = Path("runs/alphaforge_qwen35_4b/skill_memory.json")
        pb_skill_path = Path("playbook/skills.json")
        if rsi_skill_path.exists():
            skills = SkillMemory.load(rsi_skill_path)
        elif v2_skill_path.exists():
            skills = SkillMemory.load(v2_skill_path)
        elif pb_skill_path.exists():
            skills = SkillMemory.load(pb_skill_path)
        else:
            skills = SkillMemory()
        st.caption(f"SkillMemory: **v{skills.version}**（`{len(skills.skills)}` 条可进化技能）")

    # Hero Header
    st.markdown(
        f"""
        <div class="af-hero">
          <div class="af-hero-row">
            <div>
              <h1 class="af-hero-title">AlphaForge-Agent Quant & RecSys Cockpit</h1>
              <div class="af-hero-sub">A 股零前视量化打分 × 6 路动态配额 & CGIR 可控互补荐股 × Multi-Round RSI 因子进化工作台</div>
            </div>
            <div class="af-pill-row">
              <span class="af-pill {'af-pill-amber' if is_demo_mode else 'af-pill-cyan'}">● {'SIMULATED DEMO' if is_demo_mode else 'REAL LOCAL A-SHARE'} · {panel.n_stocks} Stocks · {panel.n_days}D</span>
              <span class="af-pill af-pill-amber">⏱ Time-Machine: {as_of_global}</span>
              <span class="af-pill af-pill-emerald">✦ SkillMemory v{skills.version} · Verifiable Harness</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    store = AlphaStore(ledger_path)
    pit_snapshot: Optional[FactorPoolSnapshot] = (
        store.get_pool_snapshot(as_of_global, include_starters=True) if use_pit_pool else None
    )
    serving_pool = None if pit_snapshot is not None else (store.get_pool_factors() or None)
    backend = _optional_llm_backend(llm_base, llm_key, llm_model) if use_llm else None

    if "cgir_anchor" not in st.session_state:
        st.session_state["cgir_anchor"] = ""
    if "cgir_dim" not in st.session_state:
        st.session_state["cgir_dim"] = "auto"

    tab_linked, tab_forge, tab_bench, tab_replay = st.tabs(
        [
            "左查股 · 右推荐（CGIR 左右联动 & 反事实实验室）",
            "离线因子工厂 & 秩空间残差 w-Sweep",
            "RSI Skill Memory & 权威无饱和评测基准",
            "轨迹回放 & 记忆污染自愈审计",
        ]
    )

    # ==================================================================
    # Tab 1: Left-Right Linked Stock Scorer <-> Active CGIR Recommender
    # ==================================================================
    with tab_linked:
        if pit_snapshot is not None:
            st.markdown(build_pit_snapshot_strip_html(pit_snapshot), unsafe_allow_html=True)
        left_col, right_col = st.columns([1.02, 1.18], gap="large")

        with left_col:
            st.markdown(
                '<div class="af-section-hdr"><span class="af-section-title">个股量化诊断与打分系统</span>'
                '<span class="af-section-tag">GROUNDED SCORER</span></div>',
                unsafe_allow_html=True,
            )
            default_sym = "000001.SZ" if "000001.SZ" in set(panel.symbols) else str(panel.symbols[0])
            q_col1, q_col2 = st.columns([1.15, 1.0])
            stock_query = q_col1.text_input("股票代码或中文名", value=default_sym, placeholder="如 600519.SH / 贵州茅台 / 平安银行")
            quick_pick = q_col2.selectbox("快捷切换热门标的", ["(自定义输入)", "600519.SH 贵州茅台", "000001.SZ 平安银行", "300750.SZ 宁德时代", "601318.SH 中国平安", "000858.SZ 五粮液"])
            if quick_pick != "(自定义输入)":
                stock_query = quick_pick.split()[0]

            try:
                card = score_stock(
                    panel,
                    stock_query,
                    pool=serving_pool,
                    snapshot=pit_snapshot,
                    as_of_date=as_of_global,
                    reveal_horizon=reveal_h,
                )
            except Exception as exc:
                st.error(f"未找到标的或计算失败：{exc}")
                card = None

            if card is not None:
                lo, hi = card.score_band
                st.plotly_chart(_build_score_gauge(card.score, lo, hi, card.name, card.ts_code), config={"displayModeBar": False})

                pct_txt = f"涨跌幅 {card.pct_chg:+.2f}%" if card.pct_chg is not None else "涨跌幅 N/A"
                pct_cls = "af-up" if (card.pct_chg is not None and card.pct_chg >= 0) else ("af-down" if card.pct_chg is not None else "")
                st.markdown(
                    '<div class="af-kpi-grid af-kpi-grid-3">'
                    + _kpi_card_html("当日收盘价", f"¥{card.close_price:.2f}", pct_txt, pct_cls)
                    + _kpi_card_html("全市场分位", f"Top {100.0 - card.market_percentile:.1f}%", f"有效因子 {card.n_factors_active}/{card.n_factors_total}", "af-cyan")
                    + _kpi_card_html(f"行业内排名 ({card.industry})", f"#{card.industry_rank} / {card.industry_total}", f"不确定性 ±{card.uncertainty:.1f}")
                    + "</div>",
                    unsafe_allow_html=True,
                )

                if card.risk_flags:
                    st.warning(f"风控标志触发：`{', '.join(card.risk_flags)}`（请降低看多预期）")

                weak_dim = min(card.contributions, key=lambda c: c.signed_points).category if card.contributions else "volatility"
                if st.button(
                    f"→ 锚定「{card.name}」，右侧启动 CGIR 同类扬长补短（增强短板：{weak_dim}）",
                    type="primary",
                    width="stretch",
                ):
                    st.session_state["cgir_anchor"] = card.ts_code
                    st.session_state["cgir_dim"] = weak_dim

                if card.time_machine is not None:
                    tm = card.time_machine
                    ex_pct = tm.excess_vs_market * 100.0
                    st_cls = "af-pill-rose" if ex_pct >= 0 else "af-pill-emerald"
                    st.markdown(
                        f'<div class="af-pill {st_cls}" style="width:100%;justify-content:center;padding:0.45rem 0.8rem;margin:0.45rem 0;">'
                        f'时光机 {tm.horizon_days} 日盲测揭晓（{tm.entry_date} → {tm.exit_date}）：'
                        f'个股 {tm.stock_return * 100:+.2f}% ｜ 相对市场超额 {ex_pct:+.2f}%</div>',
                        unsafe_allow_html=True,
                    )

                # Factor attribution diverging bar chart
                cdf = pd.DataFrame(
                    [{"因子": c.name, "贡献分": round(c.signed_points, 2)} for c in card.contributions]
                ).sort_values("贡献分")
                fig_bar = go.Figure(
                    go.Bar(
                        x=cdf["贡献分"],
                        y=cdf["因子"],
                        orientation="h",
                        text=[f"{v:+.2f}" for v in cdf["贡献分"]],
                        textposition="outside",
                        marker=dict(
                            color=["#F43F5E" if v >= 0 else "#10B981" for v in cdf["贡献分"]],
                            line=dict(width=0),
                        ),
                    )
                )
                max_abs_c = max(float(cdf["贡献分"].abs().max()), 5.0)
                fig_bar.update_layout(
                    title=dict(text="正交因子加减分归因（相对中性 50 分）", font=dict(size=13, color="#E2E8F0")),
                    height=245,
                    margin=dict(l=10, r=52, t=38, b=10),
                    **PLOTLY_BASE_LAYOUT,
                )
                fig_bar.update_xaxes(range=[-max_abs_c * 1.28, max_abs_c * 1.28])
                st.plotly_chart(fig_bar, config={"displayModeBar": False})

                if pit_snapshot is not None and pit_snapshot.evolved_factor_ids:
                    st.markdown(
                        '<div class="af-section-hdr" style="margin-top:0.35rem;"><span class="af-section-title">进化因子归因（PIT 滚动收缩 ICIR）</span>'
                        '<span class="af-section-tag">EVOLVED FACTORS</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(build_evolved_attribution_html(pit_snapshot, card), unsafe_allow_html=True)

                # K-line + MA5/MA20 + Volume subplot
                st.plotly_chart(_build_kline_chart(panel, card.ts_code, card.name, as_of_global), config={"displayModeBar": False})

                if backend is not None:
                    ask_q = st.text_input("向本地 Qwen3.5-4B 追问该股票", value=f"截至 {as_of_global}，评估 {card.name}（{card.ts_code}）的量化打分、正负因子与风险。")
                    if st.button("调用本地模型深度解读", width="stretch"):
                        agent = AlphaForgeAgent(
                            panel,
                            store=store,
                            skill_memory=skills,
                            default_as_of_date=as_of_global,
                            strict_as_of_cutoff=as_of_global if use_pit_pool else None,
                            pinned_snapshot=pit_snapshot,
                        )
                        ep = agent.run_episode(ask_q, backend, task_type="ask_stock", use_skills=True)
                        st.markdown(f'<div class="af-pitch-box"><div class="af-pitch-body">{html.escape(ep.final_answer)}</div></div>', unsafe_allow_html=True)

        with right_col:
            st.markdown(
                '<div class="af-section-hdr"><span class="af-section-title">6 路动态配额主动荐股 & CGIR 推荐话术</span>'
                '<span class="af-section-tag">6-CH RETRIEVAL + MMR</span></div>',
                unsafe_allow_html=True,
            )
            r1, r2, r3 = st.columns([1.45, 0.85, 0.95])
            style_keys = list(STYLE_LABELS.keys())
            style = r1.selectbox("推荐风格", style_keys, format_func=lambda k: STYLE_LABELS[k], index=0)
            top_k = r2.slider("Top-K", 3, 8, 5)
            crowd_alpha = r3.slider("拥挤度惩罚 α", 0.0, 0.4, 0.15, 0.05)

            r4, r5, r6 = st.columns([1.25, 1.15, 0.95])
            anchor_in = r4.text_input("CGIR 锚点股（留空=全市场风格推荐）", value=st.session_state["cgir_anchor"])
            dim_opts = ["auto", "volatility", "value", "liquidity", "price_volume", "reversal"]
            dim_idx = dim_opts.index(st.session_state["cgir_dim"]) if st.session_state["cgir_dim"] in dim_opts else 0
            improve_dim_in = r5.selectbox("CGIR 定向增强短板", dim_opts, index=dim_idx)
            mmr_lam = r6.slider("MMR 权衡 λ", 0.4, 1.0, 0.72, 0.02)

            pref = UserPreference(
                style=style,
                anchor_symbol=anchor_in.strip() or None,
                improve_dim=None if improve_dim_in == "auto" else improve_dim_in,
                top_k=top_k,
                crowding_penalty_alpha=crowd_alpha,
                mmr_lambda=mmr_lam,
            )
            rec = recommend_stocks(
                panel,
                pool=serving_pool,
                snapshot=pit_snapshot,
                as_of_date=as_of_global,
                preference=pref,
                reveal_horizon=reveal_h,
            )
            rec_dict = rec.to_dict()

            # Top KPI Summary Strip
            ild = 1.0 - rec.avg_pairwise_corr
            if rec.portfolio_excess_return is not None:
                ex_p = rec.portfolio_excess_return * 100.0
                k4_html = _kpi_card_html(
                    f"时光机 {reveal_h}日超额",
                    f"{ex_p:+.2f}%",
                    f"NDCG@{top_k}={rec.ndcg_at_k:.4f}",
                    "af-up" if ex_p >= 0 else "af-down",
                )
            else:
                k4_html = _kpi_card_html("动态召回候选池", f"Top-{rec.recall_pool_size}", f"尾部补位 {rec.tail_backfill_count} 只", "af-cyan")

            st.markdown(
                '<div class="af-kpi-grid">'
                + _kpi_card_html("可交易池", f"{rec.universe_size}", "过滤 ST/停牌/涨停")
                + _kpi_card_html("行业覆盖", f"{rec.industry_diversity} / {len(rec.recommendations)}", "单行业上限 <= 2", "af-cyan")
                + _kpi_card_html("列表多样性 ILD", f"{ild:.3f}", f"平均相关性 {rec.avg_pairwise_corr:.3f}")
                + k4_html
                + "</div>",
                unsafe_allow_html=True,
            )

            # Grounded AI Recommendation Pitch Box
            pitch_text = render_grounded_pitch(rec_dict)
            if backend is not None and st.button("由本地 Qwen3.5-4B 生成带证据 ID 话术", width="stretch"):
                agent = AlphaForgeAgent(
                    panel,
                    store=store,
                    skill_memory=skills,
                    default_as_of_date=as_of_global,
                    strict_as_of_cutoff=as_of_global if use_pit_pool else None,
                    pinned_snapshot=pit_snapshot,
                )
                q_rec = (
                    f"截至 {as_of_global}，按 {style} 风格推荐 {top_k} 只 A 股"
                    + (f"（锚点 {anchor_in.strip()}，增强维度 {improve_dim_in}）" if anchor_in.strip() else "")
                    + "并输出推荐话术"
                )
                ep = agent.run_episode(q_rec, backend, task_type="recommend_stocks", use_skills=True)
                if ep.final_answer:
                    pitch_text = ep.final_answer

            st.markdown(
                f"""
                <div class="af-pitch-box">
                  <div class="af-pitch-head">
                    <span class="af-pitch-title">AI 主动推荐话术框（Evidence-ID 确定性填数 · 零数字幻觉）</span>
                    <span class="af-pill af-pill-emerald" style="padding:0.12rem 0.55rem;font-size:0.70rem;">✓ 100% Grounded</span>
                  </div>
                  <div class="af-pitch-body">{html.escape(pitch_text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander("一键复制纯文本话术", expanded=False):
                st.code(pitch_text, language="text")

            # Visual Recommended Stock Cards
            _render_stock_cards(rec_dict, reveal_h)

            # 6-Channel Audit Chart + Table
            with st.expander("6 路动态配额与通道独有贡献审计（图表 + 明细）", expanded=False):
                adf = pd.DataFrame(rec_dict["channel_audits"])
                if not adf.empty:
                    adf["通道名称"] = adf["channel"].map(lambda c: CHANNEL_SHORT.get(c, c))
                    fig_ch = go.Figure()
                    fig_ch.add_trace(go.Bar(name="目标配额", x=adf["通道名称"], y=adf["target_quota"], marker_color="#475569"))
                    fig_ch.add_trace(go.Bar(name="实际填充", x=adf["通道名称"], y=adf["filled"], marker_color="#38BDF8"))
                    fig_ch.add_trace(go.Bar(name="通道独有", x=adf["通道名称"], y=adf["unique"], marker_color="#818CF8"))
                    fig_ch.add_trace(go.Bar(name="进入 Top-K", x=adf["通道名称"], y=adf["in_final_topk"], marker_color="#F59E0B"))
                    fig_ch.update_layout(barmode="group", height=230, margin=dict(l=10, r=10, t=20, b=10), **PLOTLY_BASE_LAYOUT)
                    st.plotly_chart(fig_ch, config={"displayModeBar": False})
                    st.dataframe(adf[["通道名称", "target_quota", "filled", "unique", "backfilled", "in_final_topk"]], width="stretch")

            # 3 Real Recomputed Counterfactual Buttons
            st.markdown(
                '<div class="af-section-hdr" style="margin-top:0.8rem;"><span class="af-section-title">反事实解释实验室（真实重算）</span>'
                '<span class="af-section-tag">LIVE RECOMPUTE</span></div>',
                unsafe_allow_html=True,
            )
            cf1, cf2, cf3 = st.columns([1.0, 1.35, 1.05])
            other_sym = cf2.text_input("输入想排查的未入选标的", value="600519.SH", label_visibility="collapsed")
            b_why1 = cf1.button("为什么推第 1 名？", width="stretch")
            b_whynot = cf2.button("为什么不推这只股？", width="stretch")
            b_reweight = cf3.button("若更看重低波动呢？", width="stretch")

            if b_why1 and rec.recommendations:
                top1 = rec.recommendations[0]
                cgir_line = (
                    f"\n• CGIR 锚点增益：相对 {rec.anchor_symbol} 在 `{rec.improve_dim}` 维度抬升 **{top1.cgir_gain:+.1f}%**"
                    if top1.cgir_gain is not None
                    else ""
                )
                st.success(
                    f"**Top #1 {top1.name}（{top1.ts_code}，{top1.industry}）入选根因**\n"
                    f"• 量化分 **{top1.raw_score:.1f}** → 拥挤度调整后 **{top1.debiased_score:.1f}**\n"
                    f"• 命中通道：`{', '.join(CHANNEL_SHORT.get(c, c) for c in top1.recall_channels)}`\n"
                    f"• 核心领先因子：`{'、'.join(top1.top_reasons)}`"
                    + cgir_line
                )
            if b_whynot:
                try:
                    cf_not = explain_why_not_recommended(panel, rec, other_sym)
                    st.warning(cf_not["summary"])
                except Exception as exc:
                    st.error(str(exc))
            if b_reweight:
                cf_rw = counterfactual_reweight(
                    panel, rec, new_style="low_vol", pool=serving_pool, snapshot=pit_snapshot
                )
                st.info(cf_rw["summary"])

            # Single-Factor Ablation Counterfactual (strictly controlled: only removes the chosen factor)
            active_evolved = list(pit_snapshot.active_evolved_factor_ids) if pit_snapshot is not None else []
            ab_c1, ab_c2 = st.columns([1.45, 1.0])
            current_decision_ctx_key: Optional[tuple] = None
            if active_evolved and pit_snapshot is not None:
                factor_name_map = {f.factor_id: f.name for f in pit_snapshot.factors}
                ab_fid = ab_c1.selectbox(
                    "单因子剥离反事实（选择当前已激活的进化因子）",
                    active_evolved,
                    format_func=lambda fid: f"{factor_name_map.get(fid, fid)} ({fid})",
                )
                ab_key = (
                    data_path,
                    ledger_path,
                    use_pit_pool,
                    pit_snapshot.snapshot_id,
                    stock_query,
                    as_of_global,
                    reveal_h,
                    style,
                    top_k,
                    anchor_in.strip(),
                    improve_dim_in,
                    crowd_alpha,
                    mmr_lam,
                    ab_fid,
                )
                current_decision_ctx_key = ab_key
                if ab_c2.button("移除该因子并真实重算", width="stretch"):
                    ab_res = counterfactual_ablate_factor(
                        panel,
                        factor_id=ab_fid,
                        symbol=card.ts_code if card is not None else None,
                        preference=pref,
                        snapshot=pit_snapshot,
                        as_of_date=as_of_global,
                        reveal_horizon=reveal_h,
                    )
                    st.session_state["last_ablation_key"] = ab_key
                    st.session_state["last_ablation_result"] = ab_res
                if st.session_state.get("last_ablation_key") == ab_key and st.session_state.get("last_ablation_result"):
                    ab_res = st.session_state["last_ablation_result"]
                    st.markdown(build_ablation_summary_html(ab_res), unsafe_allow_html=True)
                    st.caption(ab_res["summary"])
            else:
                st.caption("单因子剥离反事实：当前决策日尚无已激活的 PIT 进化因子（向账本按日期入池进化因子后可一键验证 ΔScore 与 Top-K 变化）。")

    # ==================================================================
    # Tab 2: Factor Forge & Residual Repair w-Sweep
    # ==================================================================
    with tab_forge:
        forge_panel = panel.slice_as_of(as_of_global) if use_pit_pool else panel
        st.markdown(
            '<div class="af-section-hdr"><span class="af-section-title">A 股零前视因子回测 & 0.70 相关性墙残差修复</span>'
            f'<span class="af-section-tag">{"PIT CUTOFF " + as_of_global if use_pit_pool else "FULL SAMPLE"}</span></div>',
            unsafe_allow_html=True,
        )
        f_col1, f_col2 = st.columns([1.6, 1.0])
        expr_in = f_col1.text_input("候选因子 DSL 表达式", value="rank(-decay_linear(returns, 8)) * rank(-ts_std(returns, 20))")
        peer_in = f_col2.text_input("冲突库内因子公式 (Peer)", value="rank(-ts_delta(close, 5) / delay(close, 5))")

        btn_c1, btn_c2 = st.columns(2)
        run_bt_btn = btn_c1.button("运行防坑向量化回测（T+1 · 涨跌停 · 15bps · 行业市值中性化）", type="primary", width="stretch")
        run_rep_btn = btn_c2.button("扫描秩空间残差对冲 w ∈ {0.2, 0.35, 0.5, 0.65, 0.8}", width="stretch")

        if run_bt_btn:
            try:
                bt = backtest_expression(expr_in, forge_panel, config=BacktestConfig())
                s = bt.summary_dict()
                st.markdown(
                    '<div class="af-kpi-grid">'
                    + _kpi_card_html("RankIC / ICIR", f"{s['rank_ic']*100:+.2f}%", f"ICIR = {s['icir']:+.2f}", "af-up" if s["rank_ic"] >= 0 else "af-down")
                    + _kpi_card_html("扣费多空夏普", f"{s['ls_sharpe']:+.2f}", f"年化 {s['ls_ann_return']*100:+.1f}% · MDD {s['ls_max_dd']*100:.1f}%", "af-cyan")
                    + _kpi_card_html("Top-30 多头超额", f"{s['excess_ann_return']*100:+.1f}%", f"超额夏普 {s['excess_sharpe']:+.2f}")
                    + _kpi_card_html("日换手 & 实盘拦截", f"{s['turnover']:.3f}", f"拦截涨停买 {int(s['blocked_buys'])} / 跌停卖 {int(s['blocked_sells'])}")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                eq_ls = np.cumprod(1.0 + bt.ls_daily_returns)
                eq_ex = np.cumprod(1.0 + bt.excess_daily_returns)
                fig_eq = go.Figure()
                fig_eq.add_trace(
                    go.Scatter(
                        x=bt.dates,
                        y=eq_ls,
                        name="多空净值 (扣 5/15bps)",
                        line=dict(color="#38BDF8", width=2.2),
                        fill="tozeroy",
                        fillcolor="rgba(56, 189, 248, 0.08)",
                    )
                )
                fig_eq.add_trace(
                    go.Scatter(x=bt.dates, y=eq_ex, name="Top-30 可执行多头超额净值", line=dict(color="#F59E0B", width=2.0))
                )
                fig_eq.update_layout(
                    title=dict(text="A 股实盘约束累计净值曲线", font=dict(size=14, color="#E2E8F0")),
                    height=340,
                    margin=dict(l=12, r=12, t=42, b=12),
                    **PLOTLY_BASE_LAYOUT,
                )
                st.plotly_chart(fig_eq, config={"displayModeBar": False})
            except Exception as exc:
                st.error(f"静态安全门控拦截或回测失败：{exc}")

        if run_rep_btn:
            try:
                peer_bt = backtest_expression(peer_in, forge_panel, config=BacktestConfig())
                rep, _ = run_residual_repair(
                    expr_in,
                    peer_in,
                    forge_panel,
                    {"peer": peer_bt.ls_daily_returns},
                    backtest_config=BacktestConfig(),
                )
                sdf = pd.DataFrame(rep.to_dict()["sweep"])
                fig_sw = make_subplots(specs=[[{"secondary_y": True}]])
                fig_sw.add_trace(
                    go.Bar(x=[f"w={w}" for w in sdf["w"]], y=sdf["icir"].abs(), name="|ICIR|", marker_color="#38BDF8", opacity=0.8),
                    secondary_y=False,
                )
                fig_sw.add_trace(
                    go.Scatter(x=[f"w={w}" for w in sdf["w"]], y=sdf["max_corr_to_pool"], name="池最大相关性", mode="lines+markers", line=dict(color="#F43F5E", width=2.5)),
                    secondary_y=True,
                )
                fig_sw.add_hline(y=0.70, line_dash="dash", line_color="#FBBF24", annotation_text="0.70 相关性墙红线", secondary_y=True)
                fig_sw.update_layout(title="秩空间残差 w-Sweep：|ICIR| vs 相关性墙权衡", height=300, **PLOTLY_BASE_LAYOUT)
                st.plotly_chart(fig_sw, config={"displayModeBar": False})
                st.dataframe(sdf, width="stretch")
            except Exception as exc:
                st.error(f"残差扫描失败：{exc}")

    # ==================================================================
    # Tab 3: RSI Skill Memory & Non-Saturating External Benchmarks
    # ==================================================================
    with tab_bench:
        st.markdown(
            f'<div class="af-section-hdr"><span class="af-section-title">可进化 RSI Skill Memory（v{skills.version} · Context-as-Code）</span>'
            f'<span class="af-section-tag">RSIPO + RRSI + MEMRSI</span></div>',
            unsafe_allow_html=True,
        )
        sk_cols = st.columns(2)
        for idx, s in enumerate(skills.skills.values()):
            is_ev = s.origin != "seed"
            card_cls = "af-skill-card af-skill-card-evolved" if is_ev else "af-skill-card"
            badge = '<span class="af-pill af-pill-emerald" style="padding:0.1rem 0.5rem;font-size:0.70rem;">H-Step 进化技能</span>' if is_ev else '<span class="af-pill" style="padding:0.1rem 0.5rem;font-size:0.70rem;">Seed 技能</span>'
            dsl_block = f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#7DD3FC;background:rgba(15,23,42,0.8);padding:0.4rem 0.6rem;border-radius:6px;margin-top:0.45rem;">{html.escape(s.example_dsl)}</div>' if s.example_dsl else ""
            with sk_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.35rem;">
                        <span style="font-weight:600;color:#F8FAFC;font-size:0.92rem;">{html.escape(s.title)}</span>
                        {badge}
                      </div>
                      <div style="font-size:0.75rem;color:#94A3B8;margin-bottom:0.3rem;">
                        <code>{html.escape(s.skill_id)}</code> · Task: <code>{html.escape(s.task_type)}</code> · 可靠度 <b>{s.reliability:.2f}</b> ({s.successes}/{s.uses})
                      </div>
                      <div style="font-size:0.80rem;color:#CBD5E1;line-height:1.55;"><b>触发</b>：{html.escape(s.trigger)}<br/><b>规范</b>：{html.escape(s.guidance)}</div>
                      {dsl_block}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # External Baseline Non-Saturating HardBench Charts
        hard_path = Path("runs/alphaforge_qwen35_4b/hard_benchmark_report.json")
        if hard_path.exists():
            hrep = json.loads(hard_path.read_text(encoding="utf-8"))
            st.markdown(
                '<div class="af-section-hdr" style="margin-top:1.0rem;"><span class="af-section-title">外部公开 Baseline 无饱和 OOS 对比（τ-bench / ToolSandbox / Qlib / AlphaAgent）</span>'
                '<span class="af-section-tag">QWEN3.5-4B OOS</span></div>',
                unsafe_allow_html=True,
            )
            t1_rows = hrep.get("table1_hard_agent_oos18") or []
            t2_rows = hrep.get("table2_crowded_pool_oos10") or []
            bc1, bc2 = st.columns(2)
            if t1_rows:
                df1 = pd.DataFrame(t1_rows)
                fig1 = go.Figure()
                fig1.add_trace(go.Bar(name="pass@1 (%)", x=df1["method"], y=df1["pass_at_1_pct"], marker_color="#38BDF8"))
                fig1.add_trace(go.Bar(name="pass^3 (τ-bench %)", x=df1["method"], y=df1["pass_hat_3_pct"], marker_color="#818CF8"))
                fig1.add_trace(go.Bar(name="FActScore-F1 (%)", x=df1["method"], y=df1["factscore_f1_pct"], marker_color="#10B981"))
                fig1.update_layout(title="HardAgent-OOS-18：多跳 + 对抗防御基准", barmode="group", height=320, **PLOTLY_BASE_LAYOUT)
                bc1.plotly_chart(fig1, config={"displayModeBar": False})
            if t2_rows:
                df2 = pd.DataFrame(t2_rows)
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(name="OOS RankIC (%)", x=df2["method"], y=df2["oos_rank_ic_pct"], marker_color="#F43F5E"))
                fig2.add_trace(go.Bar(name="OOS Net Sharpe", x=df2["method"], y=df2["oos_net_sharpe"], marker_color="#F59E0B"))
                fig2.update_layout(title="CrowdedPool-OOS-10：拥挤 6 因子池真实金融 OOS", barmode="group", height=320, **PLOTLY_BASE_LAYOUT)
                bc2.plotly_chart(fig2, config={"displayModeBar": False})

            if t1_rows:
                st.dataframe(pd.DataFrame(t1_rows), width="stretch")
            if t2_rows:
                st.dataframe(pd.DataFrame(t2_rows), width="stretch")

        # 6-Way Retrieval Benchmark
        six_path = Path("runs/retrieval_6way_202612.json")
        if not six_path.exists():
            six_path = Path("runs/retrieval_6way_benchmark.json")
        if six_path.exists():
            st.markdown(
                '<div class="af-section-hdr" style="margin-top:1.0rem;"><span class="af-section-title">6 组检索对照（全市场遍历 vs 6 路动态配额补位 + CGIR + MMR）</span>'
                '<span class="af-section-tag">17 OOS SNAPSHOTS</span></div>',
                unsafe_allow_html=True,
            )
            six_rep = json.loads(six_path.read_text(encoding="utf-8"))
            sdf6 = pd.DataFrame(six_rep.get("rows", []))
            if not sdf6.empty:
                fig6 = make_subplots(specs=[[{"secondary_y": True}]])
                fig6.add_trace(go.Bar(name="全市场归一化 NDCG@5", x=sdf6["config"], y=sdf6["mean_ndcg_at_k"], marker_color="#38BDF8"), secondary_y=False)
                fig6.add_trace(go.Scatter(name="组合两两相关性 ↓", x=sdf6["config"], y=sdf6["avg_pairwise_corr"], mode="lines+markers", line=dict(color="#F43F5E", width=2.5)), secondary_y=True)
                fig6.update_layout(height=300, **PLOTLY_BASE_LAYOUT)
                st.plotly_chart(fig6, config={"displayModeBar": False})
                st.dataframe(sdf6, width="stretch")

    # ==================================================================
    # Tab 4: Trajectory Replay & Memory Poisoning / Rigorous Eval Audit
    # ==================================================================
    with tab_replay:
        with st.expander("进化因子 · 决策影响审计（实时 PIT 账本）", expanded=True):
            lineage_rows = store.list_pool_lineage(as_of_date=as_of_global if use_pit_pool else None)
            if lineage_rows:
                st.dataframe(pd.DataFrame(lineage_rows), width="stretch")
                last_ab = st.session_state.get("last_ablation_result")
                if (
                    last_ab
                    and current_decision_ctx_key is not None
                    and st.session_state.get("last_ablation_key") == current_decision_ctx_key
                ):
                    st.markdown(build_ablation_summary_html(last_ab), unsafe_allow_html=True)
                    st.caption(f"最近一次严格单因子剥离审计（与当前 Tab 1 决策上下文一致）：{last_ab['summary']}")
                else:
                    st.caption("在 Tab 1 点击「移除该因子并真实重算」后，此处将同步展示与当前日期/风格/锚点严格匹配的剥离审计结果。")
            else:
                st.caption("当前账本在该决策日尚无已入池进化因子；以下展示离线预计算轨迹与抗污染基线示例。")

        st.markdown(
            '<div class="af-section-hdr"><span class="af-section-title">决策轨迹逐步回放（含失败拦截与反事实重算 · 离线示例）</span>'
            '<span class="af-section-tag">TRAJECTORY REPLAY</span></div>',
            unsafe_allow_html=True,
        )
        traces: list[dict[str, Any]] = []
        demo_trace_path = Path("data/demo/sample_traces.json")
        if demo_trace_path.exists():
            try:
                traces.extend(json.loads(demo_trace_path.read_text(encoding="utf-8")))
            except Exception:
                pass
        if traces:
            labels = [f"{i + 1}. {t.get('label', t.get('episode_id', 'trace'))} ({t.get('task_type', '')})" for i, t in enumerate(traces)]
            pick_idx = st.selectbox("选择要审计的 Agent 完整决策轨迹", range(len(labels)), format_func=lambda i: labels[i])
            tr = traces[pick_idx]
            st.markdown(
                '<div class="af-kpi-grid">'
                + _kpi_card_html("Episode ID", str(tr.get("episode_id", "")), f"Task: {tr.get('task_type', '')}")
                + _kpi_card_html("执行状态", "PASS ✓" if tr.get("success") else "FAIL ✗", f"工具调用 {tr.get('tool_calls_count', 0)} 次", "af-cyan" if tr.get("success") else "af-down")
                + _kpi_card_html("注入技能", str(len(tr.get("skill_ids") or [])), ", ".join(tr.get("skill_ids") or []) or "None")
                + _kpi_card_html("总轮次", str(len(tr.get("turns") or [])), "含工具观测与最终证据回答")
                + "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**用户请求**：{tr.get('user_query', '')}")
            for turn in tr.get("turns") or []:
                t_tool = turn.get("tool_name") or "final_answer"
                t_ms = turn.get("latency_ms", 0.0)
                status_tag = "HOOK BLOCKED" if turn.get("hook_blocked") else ("DUP BLOCKED" if turn.get("duplicate_blocked") else "OK")
                with st.expander(f"Turn {turn.get('turn_idx', 0) + 1} · {t_tool} · {t_ms:.1f} ms · [{status_tag}]", expanded=True):
                    if turn.get("parsed_action"):
                        st.json(turn["parsed_action"])
                    if turn.get("tool_observation"):
                        st.code(str(turn["tool_observation"]), language="text")
            if tr.get("final_answer"):
                st.markdown(
                    f'<div class="af-pitch-box"><div class="af-pitch-hdr"><span>最终证据回填回答</span>'
                    f'<span class="af-pill af-pill-emerald" style="padding:0.1rem 0.55rem;font-size:0.72rem;">Audited</span></div>'
                    f'<div class="af-pitch-body">{html.escape(str(tr["final_answer"]))}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("运行 `alphaforge demo` 可一键生成预计算成功/失败拦截/反事实决策轨迹用于回放。")

        rig_path = Path("runs/rigorous_eval_report.json")
        if rig_path.exists():
            rig = json.loads(rig_path.read_text(encoding="utf-8"))
            st.markdown(
                '<div class="af-section-hdr" style="margin-top:1.0rem;"><span class="af-section-title">组合边际 ΔSharpe · MMR 风险调整前沿 · 记忆污染与自愈</span>'
                '<span class="af-section-tag">RIGOROUS AUDIT</span></div>',
                unsafe_allow_html=True,
            )
            p_scen = (rig.get("memory_poisoning_recovery") or {}).get("scenarios") or {}
            if "poison_20pct" in p_scen:
                pdf = pd.DataFrame(p_scen["poison_20pct"])
                fig_p = go.Figure()
                fig_p.add_trace(go.Bar(name="任务成功率 (%)", x=pdf["method"], y=pdf["task_success_rate_pct"], marker_color="#38BDF8"))
                fig_p.add_trace(go.Bar(name="毒丸技能复用率 (%) ↓", x=pdf["method"], y=pdf["bad_skill_reuse_pct"], marker_color="#F43F5E"))
                fig_p.update_layout(title="20% 记忆污染注入下的抗毒与自愈对比（固定预算）", barmode="group", height=320, **PLOTLY_BASE_LAYOUT)
                st.plotly_chart(fig_p, config={"displayModeBar": False})
                st.dataframe(pdf, width="stretch")
            pareto_rows = (rig.get("mmr_risk_adjusted_pareto") or {}).get("rows") or []
            if pareto_rows:
                st.dataframe(pd.DataFrame(pareto_rows), width="stretch")


if __name__ == "__main__":
    main()
