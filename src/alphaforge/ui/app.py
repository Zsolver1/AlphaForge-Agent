"""智选量化 (AlphaForge) — 清爽易用的 A 股诊股、智能选股与策略回测工作台."""

from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from alphaforge.harness import (
    AlphaForgeAgent,
    AlphaStore,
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
    counterfactual_reweight,
    explain_why_not_recommended,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)

st.set_page_config(
    page_title="智选量化 · A股诊股与智能选股",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Plain-language dictionaries
# ---------------------------------------------------------------------------

NAV_ITEMS: List[str] = [
    "首页 · 诊股选股",
    "选股策略回测",
    "AI 经验与实测",
    "AI 思考过程回放",
]

STYLE_META: Dict[str, Dict[str, str]] = {
    "defensive_value": {
        "label": "稳健红利",
        "desc": "侧重估值便宜、分红高、走势平稳的蓝筹防御股",
    },
    "balanced": {
        "label": "均衡优选",
        "desc": "兼顾估值性价比、走势稳定性与筹码健康度",
    },
    "low_vol": {
        "label": "低波防守",
        "desc": "优先挑选波动小、回撤更可控的抗震型股票",
    },
    "short_reversal": {
        "label": "超跌反弹",
        "desc": "寻找回调充分、筹码降温、短线有修复空间的股票",
    },
    "momentum": {
        "label": "趋势强势",
        "desc": "关注量价配合健康、资金热度稳步回升的趋势股",
    },
}

DIM_LABELS: Dict[str, str] = {
    "auto": "自动补齐最弱短板",
    "volatility": "走势更稳健（降低波动）",
    "value": "估值更划算（低PE/高股息）",
    "liquidity": "交易更冷静（避免过热换手）",
    "price_volume": "量价配合更健康",
    "reversal": "短线超跌弹性更好",
}

DIM_SHORT: Dict[str, str] = {
    "auto": "综合短板",
    "volatility": "走势稳定性",
    "value": "估值性价比",
    "liquidity": "筹码冷静度",
    "price_volume": "量价健康度",
    "reversal": "短线回调空间",
}

CHANNEL_LABELS: Dict[str, str] = {
    "ch_factor_composite": "综合优选",
    "ch_style_value": "低估红利",
    "ch_style_reversal": "超跌修复",
    "ch_style_lowvol": "低波防守",
    "ch_style_pv_liq": "量价健康",
    "ch_cgir_i2i": "同类升级",
}

RISK_FLAG_LABELS: Dict[str, Tuple[str, str]] = {
    "ST_RISK_STOCK": ("ST 风险警示", "存在退市或经营风险警示，请谨慎对待"),
    "SUSPENDED": ("今日停牌", "股票当前停牌，暂时无法正常买卖"),
    "LIMIT_UP_UNBUYABLE": ("涨停难买", "当日封涨停板，实盘很难顺利买入"),
    "LIMIT_DOWN_UNSELLABLE": ("跌停难卖", "当日封跌停板，实盘卖出流动性不足"),
    "NEW_LISTING_UNDER_60D": ("次新股", "上市未满 60 个交易日，历史样本较短"),
    "HIGH_FACTOR_DISPERSION": ("指标分歧偏大", "不同维度指标意见不一，建议结合下方亮点与短板综合看"),
    "LOW_FACTOR_COVERAGE": ("部分指标缺失", "部分财务或量价数据缺失，评分可信度略降"),
}

FACTOR_DISPLAY_NAME: Dict[str, str] = {
    "5日缩量短线反转": "短线超跌弹性",
    "20日低波动防御": "近20日走势稳健",
    "10日量价背离": "量价配合健康",
    "换手率降温": "筹码冷静度",
    "估值性价比(EP)": "市盈率估值划算",
    "股息率防御": "高股息分红护城河",
}

FACTOR_PLAIN_EXPLAIN: Dict[str, Tuple[str, str]] = {
    "5日缩量短线反转": ("近 5 日适度回调，短线具备一定反弹空间", "近 5 日短期涨幅偏大，追高回调压力增加"),
    "20日低波动防御": ("近 20 日股价走势平稳，抗震能力优于同行", "近 20 日股价上下震荡偏剧烈，波动偏高"),
    "10日量价背离": ("近期量价结构克制健康，未出现盲目放量虚涨", "近期量价配合度偏弱，资金分歧加大"),
    "换手率降温": ("近期换手趋于冷静，筹码锁定度较好", "近期换手率偏高，短线博弈偏拥挤"),
    "估值性价比(EP)": ("市盈率在同行业中相对便宜，具备估值安全垫", "市盈率相对行业偏贵，估值性价比偏弱"),
    "股息率防御": ("股息分红水平在同行业中靠前，防守属性强", "股息分红水平相对偏低，红利保护较弱"),
}

STRATEGY_PRESETS: List[Dict[str, str]] = [
    {
        "id": "smooth_rev_lowvol",
        "title": "平滑超跌 + 低波动",
        "tagline": "挑近期温和回调且走势稳健的个股，减少频繁换手成本",
        "expr": "rank(-decay_linear(returns, 8)) * rank(-ts_std(returns, 20))",
        "peer": "rank(-ts_delta(close, 5) / delay(close, 5))",
    },
    {
        "id": "value_pv",
        "title": "行业低估值 + 量价健康",
        "tagline": "在每个行业里选市盈率更便宜、量价不虚高的性价比标的",
        "expr": "0.6 * group_rank(1.0 / clip(pe_ttm, 3.0, 200.0)) + 0.4 * rank(-ts_corr(close, volume, 15))",
        "peer": "group_rank(1.0 / clip(pe_ttm, 3.0, 200.0))",
    },
    {
        "id": "overnight_gap",
        "title": "10日隔夜跳空温和反转",
        "tagline": "回避盲目追高开盘，用 10 日平滑捕捉隔夜情绪回归",
        "expr": "rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))",
        "peer": "rank(-ts_delta(close, 5) / delay(close, 5))",
    },
    {
        "id": "turnover_cool",
        "title": "筹码冷静 + 高股息防守",
        "tagline": "筛选近期换手降温、不再过度炒作且分红稳定的稳健股",
        "expr": "0.5 * rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001)) + 0.5 * group_rank(dv_ttm)",
        "peer": "group_rank(dv_ttm)",
    },
]

REVEAL_OPTIONS: List[Tuple[int, str]] = [
    (0, "不查看后续（纯盲测）"),
    (5, "验证后 5 个交易日"),
    (10, "验证后 10 个交易日"),
    (20, "验证后 20 个交易日"),
]

PLOTLY_LIGHT_LAYOUT: Dict[str, Any] = {
    "paper_bgcolor": "#FFFFFF",
    "plot_bgcolor": "#FFFFFF",
    "font": {
        "color": "#374151",
        "family": "'PingFang SC', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif",
        "size": 12,
    },
    "xaxis": {"gridcolor": "#F3F4F6", "zerolinecolor": "#E5E7EB", "linecolor": "#E5E7EB"},
    "yaxis": {"gridcolor": "#F3F4F6", "zerolinecolor": "#E5E7EB", "linecolor": "#E5E7EB"},
}


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------


def _fmt_date(d: str) -> str:
    s = str(d)
    return f"{s[:4]}-{s[4:6]}-{s[6:]}" if len(s) == 8 else s


def _fmt_amount_k(val: float) -> str:
    if not np.isfinite(val) or val <= 0:
        return "--"
    if val >= 1e5:
        return f"{val / 1e5:.2f}亿"
    return f"{val / 10.0:,.0f}万"


def _fmt_mv_wan(val: float) -> str:
    if not np.isfinite(val) or val <= 0:
        return "--"
    yi = val / 1e4
    if yi >= 1000:
        return f"{yi:,.0f}亿"
    if yi >= 1:
        return f"{yi:.1f}亿"
    return f"{val:,.0f}万"


def _fmt_pe(val: float) -> str:
    if not np.isfinite(val):
        return "--"
    if val < 0:
        return "亏损"
    if val > 999:
        return ">999"
    return f"{val:.1f}"


def _fmt_num(val: float, digits: int = 2, suffix: str = "") -> str:
    if not np.isfinite(val):
        return "--"
    return f"{val:.{digits}f}{suffix}"


def _score_grade(score: float) -> Tuple[str, str]:
    if score >= 75:
        return "综合强势", "af-badge-red"
    if score >= 60:
        return "偏强关注", "af-badge-orange"
    if score >= 45:
        return "中性均衡", "af-badge-slate"
    return "偏弱谨慎", "af-badge-green"


def _corr_health_label(avg_corr: float) -> str:
    if avg_corr <= 0.22:
        return "分散优秀"
    if avg_corr <= 0.35:
        return "分散良好"
    return "偏集中"


def _display_factor_name(raw_name: str) -> str:
    return FACTOR_DISPLAY_NAME.get(raw_name, raw_name)


def _humanize_reason(reason: str) -> str:
    m = re.match(r"^(.*?)\(分位\s*([0-9.]+)%\)$", reason.strip())
    if m:
        friendly = _display_factor_name(m.group(1).strip())
        top_pct = max(1, int(round(100.0 - float(m.group(2)))))
        return f"{friendly}（前{top_pct}%）"
    for raw_k, friendly_v in FACTOR_DISPLAY_NAME.items():
        if raw_k in reason:
            reason = reason.replace(raw_k, friendly_v)
    return reason


def _plain_factor_note(name: str, signed_pts: float) -> str:
    if name in FACTOR_PLAIN_EXPLAIN:
        pos_txt, neg_txt = FACTOR_PLAIN_EXPLAIN[name]
        return pos_txt if signed_pts >= 0 else neg_txt
    return "当前处于行业偏优水平" if signed_pts >= 0 else "当前相对行业偏弱"


def _build_plain_summary(rec_dict: Dict[str, Any]) -> str:
    items = rec_dict.get("recommendations") or []
    as_of_fmt = _fmt_date(str(rec_dict.get("as_of_date", "")))
    style_key = str(rec_dict.get("style", "balanced"))
    style_name = STYLE_META.get(style_key, {}).get("label", style_key)
    if not items:
        return f"在 {as_of_fmt} 条件下，暂未筛出满足「{style_name}」与风控过滤的可交易股票。"

    anchor = rec_dict.get("anchor_symbol")
    imp_dim = DIM_SHORT.get(str(rec_dict.get("improve_dim") or "auto"), "综合短板")
    avg_corr = float(rec_dict.get("avg_pairwise_corr", 0.0))
    lead = (
        f"截至 {as_of_fmt}，从 {rec_dict['universe_size']} 只正常交易的 A 股（自动排除 ST、停牌和涨停难买股）中，"
        f"按「{style_name}」策略"
    )
    if anchor:
        lead += f"并参考 {anchor} 补齐「{imp_dim}」短板，"
    lead += (
        f"精选出 {len(items)} 只分散于 {rec_dict['industry_diversity']} 个行业的股票，"
        f"平均走势相关性 {avg_corr:.2f}（{_corr_health_label(avg_corr)}）。"
    )
    top1 = items[0]
    r1 = "、".join(_humanize_reason(r) for r in (top1.get("top_reasons") or [])[:2]) or "综合评分领先"
    body = (
        f"排第 1 的 {top1['name']}（{top1['ts_code']}，{top1['industry']}）"
        f"风格匹配分 {float(top1['debiased_score']):.1f}、现价 ¥{float(top1['close_price']):.2f}，亮点：{r1}。"
    )
    return lead + "\n\n" + body


# ---------------------------------------------------------------------------
# Clean Minimal Consumer Fintech CSS (Airy, Low-Noise, Clear Click Affordance)
# ---------------------------------------------------------------------------


def inject_app_css() -> None:
    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', -apple-system, BlinkMacSystemFont, sans-serif;
            font-variant-numeric: tabular-nums;
            color: #111827;
        }
        .stApp {
            background-color: #F6F7F9;
        }
        .block-container {
            padding-top: 0.75rem !important;
            padding-bottom: 2.2rem !important;
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            max-width: 1420px;
        }
        #MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] {
            display: none !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0.25rem !important;
            pointer-events: none;
        }

        /* Clean minimalist white surface cards (no heavy borders or nested visual clutter) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border: 1px solid #EAEDF2 !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
            padding: 0.2rem 0.3rem !important;
        }

        /* Compact Top Bar */
        .af-brand-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.8rem;
            padding: 0.15rem 0.1rem;
        }
        .af-brand {
            display: flex;
            align-items: center;
            gap: 0.58rem;
        }
        .af-brand-logo {
            width: 32px;
            height: 32px;
            border-radius: 9px;
            background: #1D4ED8;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .af-brand-name {
            font-size: 1.08rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.15;
        }
        .af-brand-meta {
            font-size: 0.74rem;
            color: #6B7280;
            margin-top: 1px;
        }
        .af-pulse-inline {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            font-size: 0.80rem;
            color: #4B5563;
            background: #F8FAFC;
            border: 1px solid #EFF2F6;
            border-radius: 999px;
            padding: 0.3rem 0.82rem;
        }
        .af-breadth-bar {
            display: flex;
            width: 68px;
            height: 5px;
            border-radius: 999px;
            overflow: hidden;
            background: #E5E7EB;
        }
        .af-dot-live {
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #00A854;
            margin-right: 4px;
            vertical-align: middle;
        }
        .af-dot-demo {
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #D97706;
            margin-right: 4px;
            vertical-align: middle;
        }

        /* Semantic Market Colors */
        .af-up { color: #E53935 !important; }
        .af-down { color: #00A854 !important; }
        .af-flat { color: #6B7280 !important; }
        .af-blue { color: #1D4ED8 !important; }

        /* Crisp Helper Guide Text (tells user clearly what to click) */
        .af-guide {
            font-size: 0.77rem;
            color: #6B7280;
            margin-bottom: 0.35rem;
            display: flex;
            align-items: center;
            gap: 0.35rem;
        }
        .af-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 17px;
            height: 17px;
            border-radius: 50%;
            background: #EFF6FF;
            color: #1D4ED8;
            font-size: 0.68rem;
            font-weight: 700;
            flex-shrink: 0;
        }

        /* Badges */
        .af-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.25rem;
            padding: 0.14rem 0.52rem;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 600;
            line-height: 1.35;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .af-badge-red { background: #FEF2F2; color: #DC2626; border: 1px solid #FECACA; }
        .af-badge-orange { background: #FFF7ED; color: #C2410C; border: 1px solid #FED7AA; }
        .af-badge-green { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
        .af-badge-blue { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
        .af-badge-slate { background: #F3F4F6; color: #4B5563; border: 1px solid #E5E7EB; }
        .af-badge-amber { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }

        /* Quote Header */
        .af-quote-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.4rem;
        }
        .af-quote-title {
            display: flex;
            align-items: center;
            gap: 0.45rem;
            flex-wrap: wrap;
        }
        .af-stock-h1 {
            font-size: 1.44rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.2;
        }
        .af-ticker {
            font-size: 0.84rem;
            color: #6B7280;
        }
        .af-quote-hero {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.9rem;
            padding: 0.45rem 0 0.7rem 0;
            border-bottom: 1px solid #F1F5F9;
            margin-bottom: 0.5rem;
        }
        .af-price-big {
            font-size: 2.1rem;
            font-weight: 700;
            line-height: 1.05;
            letter-spacing: -0.02em;
        }
        .af-price-sub {
            font-size: 0.90rem;
            font-weight: 600;
            margin-top: 0.22rem;
        }
        .af-quote-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(72px, 1fr));
            gap: 0.42rem 0.95rem;
            flex: 1;
            min-width: 300px;
        }
        .af-qcell-lbl {
            font-size: 0.71rem;
            color: #9CA3AF;
        }
        .af-qcell-val {
            font-size: 0.85rem;
            font-weight: 600;
            color: #1F2937;
            margin-top: 1px;
        }

        /* Clean Score Strip (No redundant nested boxes) */
        .af-score-row {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.6rem;
        }
        .af-score-num {
            font-size: 1.95rem;
            font-weight: 700;
            color: #111827;
            line-height: 1;
        }
        .af-meter-wrap {
            position: relative;
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(90deg, #D1FAE5 0%, #FEF3C7 50%, #FEE2E2 100%);
            margin: 0.55rem 0 0.25rem 0;
        }
        .af-meter-band {
            position: absolute;
            top: 0;
            height: 8px;
            border-radius: 999px;
            background: rgba(29, 78, 216, 0.18);
        }
        .af-meter-dot {
            position: absolute;
            top: -4px;
            width: 16px;
            height: 16px;
            margin-left: -8px;
            border-radius: 50%;
            background: #1D4ED8;
            border: 2.5px solid #FFFFFF;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.24);
        }

        /* Soft Tinted Strengths / Weaknesses (Airy, No Heavy Borders) */
        .af-diag-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.55rem 0 0.7rem 0;
        }
        .af-diag-pos {
            background: #FFF7F7;
            border-radius: 10px;
            padding: 0.68rem 0.82rem;
        }
        .af-diag-neg {
            background: #F3FBF7;
            border-radius: 10px;
            padding: 0.68rem 0.82rem;
        }
        .af-diag-hdr {
            font-size: 0.78rem;
            font-weight: 700;
            margin-bottom: 0.38rem;
        }
        .af-diag-item {
            font-size: 0.79rem;
            color: #374151;
            line-height: 1.5;
            margin-bottom: 0.34rem;
        }
        .af-diag-item:last-child { margin-bottom: 0; }

        /* Right Stock List Card */
        .af-rec-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: nowrap;
        }
        .af-rec-left {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.24rem;
            min-width: 0;
        }
        .af-rec-right {
            display: flex;
            align-items: baseline;
            gap: 0.45rem;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .af-rank {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 21px;
            height: 21px;
            border-radius: 6px;
            font-size: 0.74rem;
            font-weight: 700;
            color: #FFFFFF;
            background: #94A3B8;
            margin-right: 0.2rem;
            flex-shrink: 0;
        }
        .af-rank-1 { background: #E53935; }
        .af-rank-2 { background: #EA580C; }
        .af-rank-3 { background: #D97706; }
        .af-rec-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #111827;
        }
        .af-rec-code {
            font-size: 0.76rem;
            color: #6B7280;
        }
        .af-rec-reason {
            font-size: 0.78rem;
            color: #4B5563;
            line-height: 1.48;
            margin: 0.32rem 0 0.42rem 0;
        }

        /* Clean Compact Stat Strip for Backtest / Replay */
        .af-stat-strip-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.6rem;
            margin: 0.55rem 0 0.7rem 0;
        }
        .af-stat-box {
            background: #F8FAFC;
            border-radius: 10px;
            padding: 0.6rem 0.75rem;
        }
        .af-stat-lbl { font-size: 0.73rem; color: #6B7280; }
        .af-stat-val { font-size: 1.08rem; font-weight: 700; color: #111827; margin-top: 2px; }
        .af-stat-sub { font-size: 0.71rem; color: #9CA3AF; margin-top: 2px; }

        /* Card Titles */
        .af-card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #111827;
            margin: 0 0 0.12rem 0;
        }
        .af-card-sub {
            font-size: 0.77rem;
            color: #6B7280;
            margin: 0 0 0.45rem 0;
        }
        .af-chart-hdr {
            font-size: 0.86rem;
            font-weight: 700;
            color: #1F2937;
            margin: 0.15rem 0 0.2rem 0;
        }

        /* Soft Callout & Timeline */
        .af-brief {
            background: #F8FAFC;
            border-left: 3.5px solid #1D4ED8;
            border-radius: 9px;
            padding: 0.75rem 0.95rem;
            margin: 0.45rem 0;
            font-size: 0.83rem;
            color: #374151;
            line-height: 1.65;
            white-space: pre-wrap;
        }
        .af-step-card {
            background: #F9FAFB;
            border-left: 3.5px solid #1D4ED8;
            border-radius: 9px;
            padding: 0.7rem 0.95rem;
            margin-bottom: 0.5rem;
        }
        .af-step-blocked { border-left-color: #DC2626; background: #FEF2F2; }
        .af-step-done { border-left-color: #00A854; background: #F0FDF4; }

        /* Crisp Clickable Buttons & Pills */
        .stButton > button {
            border-radius: 8px !important;
            font-weight: 500 !important;
            font-size: 0.81rem !important;
            white-space: nowrap !important;
            padding: 0.34rem 0.65rem !important;
            min-height: 2.05rem !important;
            transition: all 0.12s ease !important;
        }
        .stButton > button[kind="secondary"] {
            background: #FFFFFF !important;
            border: 1px solid #D5DCE6 !important;
            color: #1F2937 !important;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: #1D4ED8 !important;
            color: #1D4ED8 !important;
            background: #F5F8FF !important;
        }
        .stButton > button[kind="primary"] {
            background: #1D4ED8 !important;
            border: 1px solid #1D4ED8 !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: #1E40AF !important;
        }
        div[data-testid="stPopover"] > button {
            border-radius: 8px !important;
            border: 1px solid #D5DCE6 !important;
            background: #FFFFFF !important;
            color: #1F2937 !important;
            font-size: 0.80rem !important;
            font-weight: 500 !important;
            white-space: nowrap !important;
            padding: 0.34rem 0.68rem !important;
            min-height: 2.05rem !important;
        }
        div[data-testid="stPopover"] > button:hover {
            border-color: #1D4ED8 !important;
            color: #1D4ED8 !important;
        }
        button[kind="pills"], button[kind="pillsActive"],
        button[kind="segmented_control"], button[kind="segmented_controlActive"] {
            font-size: 0.80rem !important;
            white-space: nowrap !important;
            padding-left: 0.62rem !important;
            padding-right: 0.62rem !important;
        }
        /* Softer, cleaner expanders (no heavy gray border box noise) */
        details[data-testid="stExpander"] {
            border: 1px solid #ECEFF4 !important;
            border-radius: 10px !important;
            background: #FAFBFD !important;
        }
        @media (max-width: 900px) {
            .af-quote-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .af-diag-grid { grid-template-columns: 1fr; }
            .af-stat-strip-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data & State
# ---------------------------------------------------------------------------


@st.cache_resource
def load_market_panel(data_path: str) -> MarketPanel:
    p = Path(data_path)
    if p.exists() and p.suffix == ".npz":
        return load_panel_npz(p)
    if p.exists() and p.suffix == ".db":
        return load_panel_from_sqlite(p, top_n_liquid=500)
    return make_synthetic_panel(n_days=220, n_stocks=80)


def _default_data_path() -> str:
    if Path("data/processed/ashare_top500.npz").exists():
        return "data/processed/ashare_top500.npz"
    if Path("data/demo/synthetic_ashare_demo.npz").exists():
        return "data/demo/synthetic_ashare_demo.npz"
    return "data/raw/a_share_daily.db"


def _load_skills() -> SkillMemory:
    for candidate in (
        Path("runs/alphaforge_qwen35_4b/skill_memory_rsi.json"),
        Path("runs/alphaforge_qwen35_4b/skill_memory.json"),
        Path("playbook/skills.json"),
    ):
        if candidate.exists():
            return SkillMemory.load(candidate)
    return SkillMemory()


def _optional_llm_backend(base_url: str, api_key: str, model: str) -> Optional[OpenAICompatBackend]:
    if not base_url.strip() or not model.strip():
        return None
    try:
        return OpenAICompatBackend(
            base_url=base_url.strip(),
            api_key=api_key.strip() or "EMPTY",
            model=model.strip(),
        )
    except Exception:
        return None


def _init_session_state(panel: MarketPanel) -> None:
    symbols = [str(s) for s in panel.symbols]
    sym_set = set(symbols)
    preferred_watch = [
        "600519.SH",
        "000001.SZ",
        "300750.SZ",
        "601318.SH",
        "600036.SH",
        "000858.SZ",
        "000333.SZ",
    ]
    default_watch = [s for s in preferred_watch if s in sym_set][:5] or symbols[:5]
    default_sym = "000001.SZ" if "000001.SZ" in sym_set else default_watch[0]

    st.session_state.setdefault("data_path", _default_data_path())
    if "as_of_date" not in st.session_state or st.session_state["as_of_date"] not in set(panel.dates):
        st.session_state["as_of_date"] = str(panel.dates[max(0, panel.n_days - 16)])
    st.session_state.setdefault("reveal_h", 10)
    st.session_state.setdefault("active_nav", NAV_ITEMS[0])
    if "selected_stock" not in st.session_state or st.session_state["selected_stock"] not in sym_set:
        st.session_state["selected_stock"] = default_sym
    st.session_state.setdefault("stock_rev", 0)
    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = default_watch
    else:
        valid_wl = [s for s in st.session_state["watchlist"] if s in sym_set]
        if not valid_wl:
            st.session_state["watchlist"] = default_watch
    st.session_state.setdefault("rec_style", "defensive_value")
    st.session_state.setdefault("rec_topk", 5)
    st.session_state.setdefault("rec_crowd", 0.15)
    st.session_state.setdefault("rec_mmr", 0.72)
    st.session_state.setdefault("cgir_anchor", "")
    st.session_state.setdefault("cgir_dim", "auto")
    st.session_state.setdefault("kline_days", 60)
    st.session_state.setdefault("use_llm", False)
    st.session_state.setdefault("llm_base", os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    st.session_state.setdefault("llm_model", os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B"))
    st.session_state.setdefault("llm_key", os.getenv("OPENAI_API_KEY", ""))
    st.session_state.setdefault("strategy_expr", STRATEGY_PRESETS[0]["expr"])
    st.session_state.setdefault("strategy_peer", STRATEGY_PRESETS[0]["peer"])


def _cb_select_stock(ts_code: str) -> None:
    st.session_state["selected_stock"] = ts_code
    st.session_state["stock_rev"] = int(st.session_state.get("stock_rev", 0)) + 1


def _cb_toggle_watchlist(ts_code: str) -> None:
    wl = list(st.session_state.get("watchlist", []))
    if ts_code in wl:
        if len(wl) > 1:
            wl.remove(ts_code)
    else:
        wl.insert(0, ts_code)
        wl = wl[:6]
    st.session_state["watchlist"] = wl


def _cb_set_anchor(ts_code: str, dim: str = "auto") -> None:
    st.session_state["cgir_anchor"] = ts_code
    st.session_state["cgir_dim"] = dim if dim in DIM_LABELS else "auto"


def _cb_clear_anchor() -> None:
    st.session_state["cgir_anchor"] = ""
    st.session_state["cgir_dim"] = "auto"


def _cb_load_preset(preset: Dict[str, str]) -> None:
    st.session_state["strategy_expr"] = preset["expr"]
    st.session_state["strategy_peer"] = preset["peer"]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _build_kline_chart(panel: MarketPanel, ts_code: str, as_of_date: str, lookback: int = 60) -> go.Figure:
    s_idx = panel.symbol_index(ts_code)
    d_idx = panel.date_index(as_of_date)
    s0 = max(0, d_idx - lookback + 1)
    ds = [_fmt_date(str(d)) for d in panel.dates[s0 : d_idx + 1]]
    op = panel.fields["raw_open"][s0 : d_idx + 1, s_idx]
    hi = panel.fields["raw_high"][s0 : d_idx + 1, s_idx]
    lo = panel.fields["raw_low"][s0 : d_idx + 1, s_idx]
    cl = panel.fields["raw_close"][s0 : d_idx + 1, s_idx]
    vol = panel.fields["volume"][s0 : d_idx + 1, s_idx]

    cl_s = pd.Series(cl)
    ma5 = cl_s.rolling(5, min_periods=1).mean().to_numpy()
    ma10 = cl_s.rolling(10, min_periods=1).mean().to_numpy()
    ma20 = cl_s.rolling(20, min_periods=1).mean().to_numpy()
    vol_colors = ["rgba(229, 57, 53, 0.55)" if c >= o else "rgba(0, 168, 84, 0.55)" for o, c in zip(op, cl)]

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
            increasing_line_color="#E53935",
            increasing_fillcolor="#E53935",
            decreasing_line_color="#00A854",
            decreasing_fillcolor="#00A854",
            name="日K",
            whiskerwidth=0.45,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(go.Scatter(x=ds, y=ma5, mode="lines", line=dict(color="#F59E0B", width=1.25), name="MA5"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ds, y=ma10, mode="lines", line=dict(color="#8B5CF6", width=1.25), name="MA10"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ds, y=ma20, mode="lines", line=dict(color="#1D4ED8", width=1.35), name="MA20"), row=1, col=1)
    fig.add_trace(go.Bar(x=ds, y=vol, marker_color=vol_colors, name="成交量(手)", showlegend=False), row=2, col=1)

    fig.update_layout(
        height=295,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(size=12, color="#111827")),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0.0, font=dict(size=11)),
        margin=dict(l=6, r=8, t=24, b=6),
        **PLOTLY_LIGHT_LAYOUT,
    )
    fig.update_xaxes(type="category", nticks=6, showgrid=False, linecolor="#E5E7EB")
    fig.update_yaxes(gridcolor="#F3F4F6", side="right", row=1, col=1)
    fig.update_yaxes(gridcolor="#F3F4F6", side="right", nticks=3, row=2, col=1)
    return fig


def _build_factor_bar(contributions: List[Any]) -> go.Figure:
    cdf = pd.DataFrame(
        [{"指标": _display_factor_name(c.name), "加减分": round(c.signed_points, 2)} for c in contributions]
    ).sort_values("加减分")
    max_abs = max(float(cdf["加减分"].abs().max()), 5.0)
    fig = go.Figure(
        go.Bar(
            x=cdf["加减分"],
            y=cdf["指标"],
            orientation="h",
            text=[f"{v:+.1f} 分" for v in cdf["加减分"]],
            textposition="outside",
            textfont=dict(size=11, color="#374151"),
            marker=dict(color=["#E53935" if v >= 0 else "#00A854" for v in cdf["加减分"]], opacity=0.88),
            hovertemplate="%{y}: %{x:+.2f} 分<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#CBD5E1")
    fig.update_layout(height=210, margin=dict(l=6, r=56, t=10, b=8), showlegend=False, **PLOTLY_LIGHT_LAYOUT)
    fig.update_xaxes(range=[-max_abs * 1.32, max_abs * 1.32], showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color="#1F2937"))
    return fig


# ---------------------------------------------------------------------------
# Unified Clean Top App Bar
# ---------------------------------------------------------------------------


def _render_top_header(panel: MarketPanel) -> None:
    as_of_date = st.session_state["as_of_date"]
    d_idx = panel.date_index(as_of_date)
    pct_arr = panel.fields["pct_chg"][d_idx]
    valid_pct = pct_arr[np.isfinite(pct_arr)]
    n_up = int(np.sum(valid_pct > 0.01))
    n_down = int(np.sum(valid_pct < -0.01))
    n_flat = int(valid_pct.size - n_up - n_down)
    med_pct = float(np.median(valid_pct)) if valid_pct.size else 0.0
    total_cnt = max(1, n_up + n_down + n_flat)
    up_w = n_up / total_cnt * 100.0
    flat_w = n_flat / total_cnt * 100.0
    down_w = 100.0 - up_w - flat_w
    med_cls = "af-up" if med_pct > 0 else ("af-down" if med_pct < 0 else "af-flat")

    is_demo = str(panel.metadata.get("source", "")).lower().startswith("synthetic")
    source_html = '<span class="af-dot-demo"></span>仿真演示' if is_demo else f'<span class="af-dot-live"></span>A股真实行情 · {panel.n_stocks}只'

    with st.container(border=True):
        h_brand, h_nav, h_ctrl = st.columns([2.25, 2.55, 1.45], gap="small", vertical_alignment="center")
        with h_brand:
            st.markdown(
                f"""
                <div class="af-brand">
                  <div class="af-brand-logo">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                      <polyline points="3 17 9 11 13 15 21 7"></polyline>
                      <polyline points="15 7 21 7 21 13"></polyline>
                    </svg>
                  </div>
                  <div>
                    <div class="af-brand-name">智选量化</div>
                    <div class="af-brand-meta">{source_html}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with h_nav:
            nav_pick = st.segmented_control(
                "页面导航",
                NAV_ITEMS,
                default=st.session_state["active_nav"],
                label_visibility="collapsed",
                key="main_nav_bar",
            )
            if nav_pick in NAV_ITEMS:
                st.session_state["active_nav"] = nav_pick

        with h_ctrl:
            c_date, c_cfg = st.columns([1.32, 0.88], gap="small", vertical_alignment="center")
            with c_date:
                short_d = f"{as_of_date[4:6]}-{as_of_date[6:]}" if len(as_of_date) == 8 else as_of_date
                rev_tag = f"·验{st.session_state['reveal_h']}日" if st.session_state["reveal_h"] > 0 else "·盲测"
                with st.popover(f"📅 {short_d}{rev_tag}", width="stretch"):
                    st.markdown("**回看历史日期（不偷看未来）**")
                    date_list = list(panel.dates[::-1])
                    cur_idx = date_list.index(as_of_date) if as_of_date in date_list else 0
                    picked_date = st.selectbox(
                        "选择交易日",
                        date_list,
                        index=cur_idx,
                        format_func=_fmt_date,
                        key="pop_date_select",
                    )
                    if picked_date != st.session_state["as_of_date"]:
                        st.session_state["as_of_date"] = picked_date
                        st.rerun()

                    rev_vals = [x[0] for x in REVEAL_OPTIONS]
                    rev_map = dict(REVEAL_OPTIONS)
                    cur_rev_idx = rev_vals.index(st.session_state["reveal_h"]) if st.session_state["reveal_h"] in rev_vals else 2
                    picked_rev = st.selectbox(
                        "打分后验证后续涨跌",
                        rev_vals,
                        index=cur_rev_idx,
                        format_func=lambda v: rev_map[v],
                        key="pop_reveal_select",
                    )
                    if picked_rev != st.session_state["reveal_h"]:
                        st.session_state["reveal_h"] = picked_rev
                        st.rerun()

            with c_cfg:
                ai_dot = "🟢 " if st.session_state["use_llm"] else ""
                with st.popover(f"{ai_dot}⚙️ 设置", width="stretch"):
                    st.markdown("**AI 对话助手连接（可选）**")
                    st.caption("接入本地模型或 OpenAI 兼容接口后，可直接向 AI 追问个股。")
                    st.session_state["use_llm"] = st.toggle(
                        "启用 AI 对话",
                        value=st.session_state["use_llm"],
                        key="pop_use_llm",
                    )
                    if st.session_state["use_llm"]:
                        st.session_state["llm_base"] = st.text_input("Base URL（以 /v1 结尾）", value=st.session_state["llm_base"], key="pop_llm_base")
                        st.session_state["llm_model"] = st.text_input("模型名称 (Model ID)", value=st.session_state["llm_model"], key="pop_llm_model")
                        st.session_state["llm_key"] = st.text_input("API Key", value=st.session_state["llm_key"], type="password", key="pop_llm_key")
                    st.divider()
                    new_path = st.text_input("本地行情文件 (.npz / .db)", value=st.session_state["data_path"], key="pop_data_path")
                    if new_path != st.session_state["data_path"]:
                        st.session_state["data_path"] = new_path
                        st.rerun()

    # Slim market pulse & quick usage cue line (airy, zero box weight)
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;padding:0.15rem 0.2rem 0.45rem 0.2rem;">
          <div style="font-size:0.78rem;color:#6B7280;">
            <b>使用引导：</b>左侧搜股票或点自选看体检报告 · 右侧选风格挑好股，点 <b>「看诊股 →」</b> 立即联动分析
          </div>
          <div class="af-pulse-inline">
            <span style="color:#6B7280;">{_fmt_date(as_of_date)} 盘面</span>
            <b class="af-up">涨 {n_up}</b>
            <span class="af-flat">平 {n_flat}</span>
            <b class="af-down">跌 {n_down}</b>
            <div class="af-breadth-bar">
              <div style="width:{up_w:.1f}%;background:#E53935;"></div>
              <div style="width:{flat_w:.1f}%;background:#D1D5DB;"></div>
              <div style="width:{down_w:.1f}%;background:#00A854;"></div>
            </div>
            <span>中位 <b class="{med_cls}">{med_pct:+.2f}%</b></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Clean Home — Left Stock Quote & Diagnosis <-> Right Top Picks First
# ---------------------------------------------------------------------------


def _render_home_page(
    panel: MarketPanel,
    store: AlphaStore,
    skills: SkillMemory,
    backend: Optional[OpenAICompatBackend],
) -> None:
    as_of_date = st.session_state["as_of_date"]
    reveal_h = int(st.session_state["reveal_h"])
    d_idx = panel.date_index(as_of_date)

    sym_list = [str(s) for s in panel.symbols]
    sym_to_label = {
        str(panel.symbols[i]): f"{panel.names[i]} ({panel.symbols[i]}) · {panel.industries[i]}"
        for i in range(panel.n_stocks)
    }

    left_col, right_col = st.columns([1.22, 1.0], gap="medium")

    # ==================================================================
    # LEFT: Search + Watchlist + Quote & K-Line + Clean Health Diagnosis
    # ==================================================================
    with left_col:
        # 1) Unified Search & Quote + K-line Card (less fragmentation!)
        with st.container(border=True):
            st.markdown(
                '<div class="af-guide"><span class="af-step-num">1</span>输入股票名/代码查询，或直接点下方自选股切换</div>',
                unsafe_allow_html=True,
            )
            cur_sym = st.session_state["selected_stock"]
            s_c1, s_c2 = st.columns([3.8, 1.1], gap="small", vertical_alignment="center")
            picked_sym = s_c1.selectbox(
                "搜索股票",
                sym_list,
                index=sym_list.index(cur_sym) if cur_sym in sym_list else 0,
                format_func=lambda s: sym_to_label.get(s, s),
                key=f"stock_search_{st.session_state['stock_rev']}",
                label_visibility="collapsed",
            )
            if picked_sym != cur_sym:
                st.session_state["selected_stock"] = picked_sym
                cur_sym = picked_sym

            in_wl = cur_sym in st.session_state["watchlist"]
            s_c2.button(
                "★ 已自选" if in_wl else "☆ 加自选",
                key="btn_toggle_wl_top",
                on_click=_cb_toggle_watchlist,
                args=(cur_sym,),
                width="stretch",
            )

            # Single-line Watchlist Pills
            wl_syms = st.session_state["watchlist"][:6]
            if wl_syms:
                wl_labels: Dict[str, str] = {}
                for ws in wl_syms:
                    wi = panel.symbol_index(ws)
                    w_pct = float(panel.fields["pct_chg"][d_idx, wi])
                    pct_txt = f" {w_pct:+.1f}%" if np.isfinite(w_pct) else ""
                    wl_labels[ws] = f"{panel.names[wi]}{pct_txt}"
                lbl_to_ws = {v: k for k, v in wl_labels.items()}
                picked_wl = st.pills(
                    "我的自选",
                    list(wl_labels.values()),
                    default=wl_labels.get(cur_sym),
                    label_visibility="collapsed",
                    key=f"wl_pills_{as_of_date}_{cur_sym}_{st.session_state['stock_rev']}",
                )
                if picked_wl in lbl_to_ws and lbl_to_ws[picked_wl] != cur_sym:
                    _cb_select_stock(lbl_to_ws[picked_wl])
                    st.rerun()

            st.markdown('<div style="border-top:1px solid #F1F5F9;margin:0.35rem 0 0.55rem 0;"></div>', unsafe_allow_html=True)

            # Compute Grounded Stock Scorecard
            try:
                card = score_stock(
                    panel,
                    cur_sym,
                    pool=store.get_pool_factors() or None,
                    as_of_date=as_of_date,
                    reveal_horizon=reveal_h,
                )
            except Exception as exc:
                st.error(f"暂时无法获取该股票评分：{exc}")
                card = None

            if card is not None:
                s_idx = panel.symbol_index(card.ts_code)
                raw_open = float(panel.fields["raw_open"][d_idx, s_idx])
                raw_high = float(panel.fields["raw_high"][d_idx, s_idx])
                raw_low = float(panel.fields["raw_low"][d_idx, s_idx])
                raw_close = float(panel.fields["raw_close"][d_idx, s_idx])
                raw_pre = float(panel.fields["raw_pre_close"][d_idx, s_idx])
                pct_chg = card.pct_chg if card.pct_chg is not None else 0.0
                delta_px = raw_close - raw_pre if np.isfinite(raw_pre) else 0.0
                amount_k = float(panel.fields["amount"][d_idx, s_idx])
                turnover = float(panel.fields["turnover"][d_idx, s_idx])
                pe_ttm = float(panel.fields["pe_ttm"][d_idx, s_idx])
                pb = float(panel.fields["pb"][d_idx, s_idx])
                dv_ttm = float(panel.fields["dv_ttm"][d_idx, s_idx])
                total_mv = float(panel.fields["total_mv"][d_idx, s_idx])

                px_cls = "af-up" if pct_chg > 0.005 else ("af-down" if pct_chg < -0.005 else "af-flat")
                grade_lbl, grade_cls = _score_grade(card.score)
                risk_badges = "".join(
                    f'<span class="af-badge af-badge-amber" title="{html.escape(RISK_FLAG_LABELS.get(rf, (rf, rf))[1])}">'
                    f'⚠ {html.escape(RISK_FLAG_LABELS.get(rf, (rf, rf))[0])}</span> '
                    for rf in card.risk_flags
                )

                st.markdown(
                    f"""
                    <div class="af-quote-top">
                      <div class="af-quote-title">
                        <span class="af-stock-h1">{html.escape(card.name)}</span>
                        <span class="af-ticker">{html.escape(card.ts_code)}</span>
                        <span class="af-badge af-badge-slate">{html.escape(card.industry)}</span>
                        <span class="af-badge {grade_cls}">{grade_lbl} · {card.score:.1f}分</span>
                        {risk_badges}
                      </div>
                      <span style="font-size:0.74rem;color:#9CA3AF;">截至 {_fmt_date(as_of_date)}</span>
                    </div>
                    <div class="af-quote-hero">
                      <div style="min-width:132px;">
                        <div class="af-price-big {px_cls}">{raw_close:.2f}</div>
                        <div class="af-price-sub {px_cls}">{delta_px:+.2f}&nbsp;&nbsp;{pct_chg:+.2f}%</div>
                      </div>
                      <div class="af-quote-grid">
                        <div><div class="af-qcell-lbl">今开</div><div class="af-qcell-val">{_fmt_num(raw_open)}</div></div>
                        <div><div class="af-qcell-lbl">最高</div><div class="af-qcell-val af-up">{_fmt_num(raw_high)}</div></div>
                        <div><div class="af-qcell-lbl">最低</div><div class="af-qcell-val af-down">{_fmt_num(raw_low)}</div></div>
                        <div><div class="af-qcell-lbl">成交额</div><div class="af-qcell-val">{_fmt_amount_k(amount_k)}</div></div>
                        <div><div class="af-qcell-lbl">换手率</div><div class="af-qcell-val">{_fmt_num(turnover, 2, '%')}</div></div>
                        <div><div class="af-qcell-lbl">市盈率 PE</div><div class="af-qcell-val">{_fmt_pe(pe_ttm)}</div></div>
                        <div><div class="af-qcell-lbl">股息率</div><div class="af-qcell-val">{_fmt_num(dv_ttm, 2, '%')}</div></div>
                        <div><div class="af-qcell-lbl">总市值</div><div class="af-qcell-val">{_fmt_mv_wan(total_mv)}</div></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                kc1, kc2 = st.columns([1.85, 1.35], vertical_alignment="center")
                kc1.markdown(
                    f'<div style="font-size:0.79rem;color:#6B7280;">日 K 线走势（红涨绿跌 · 市净率 PB {_fmt_num(pb)}）</div>',
                    unsafe_allow_html=True,
                )
                period_map = {"20日": 20, "60日": 60, "120日": 120}
                inv_period = {v: k for k, v in period_map.items()}
                picked_p = kc2.segmented_control(
                    "K线周期",
                    list(period_map.keys()),
                    default=inv_period.get(st.session_state["kline_days"], "60日"),
                    label_visibility="collapsed",
                    key="kline_period_seg",
                )
                if picked_p in period_map:
                    st.session_state["kline_days"] = period_map[picked_p]

                st.plotly_chart(
                    _build_kline_chart(panel, card.ts_code, as_of_date, lookback=st.session_state["kline_days"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )

        # 2) Clean Diagnosis Card
        if card is not None:
            with st.container(border=True):
                lo, hi = card.score_band
                score_pct = max(2.0, min(98.0, card.score))
                band_left = max(0.0, lo)
                band_w = max(2.0, min(100.0, hi) - band_left)
                top_pct = max(0.1, 100.0 - card.market_percentile)

                st.markdown(
                    f"""
                    <div class="af-score-row">
                      <div>
                        <div class="af-card-title">个股体检结论</div>
                        <div style="font-size:0.80rem;color:#4B5563;">
                          全市场排名前 <b class="af-blue">{top_pct:.1f}%</b> · {html.escape(card.industry)}行业 <b>第 {card.industry_rank}/{card.industry_total} 名</b> · 可信区间 {lo:.0f}~{hi:.0f} 分
                        </div>
                      </div>
                      <div>
                        <span class="af-score-num">{card.score:.1f}</span><span style="font-size:0.86rem;color:#9CA3AF;margin-left:3px;">/ 100</span>
                      </div>
                    </div>
                    <div class="af-meter-wrap">
                      <div class="af-meter-band" style="left:{band_left:.1f}%;width:{band_w:.1f}%;"></div>
                      <div class="af-meter-dot" style="left:{score_pct:.1f}%;"></div>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:0.70rem;color:#9CA3AF;">
                      <span>0 偏弱</span><span>50 市场平均</span><span>100 强势</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if card.time_machine is not None:
                    tm = card.time_machine
                    s_ret = tm.stock_return * 100.0
                    ex_mkt = tm.excess_vs_market * 100.0
                    bg = "#FEF2F2" if ex_mkt >= 0 else "#ECFDF5"
                    st.markdown(
                        f"""
                        <div style="background:{bg};border-radius:9px;padding:0.5rem 0.78rem;margin-top:0.55rem;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;font-size:0.80rem;">
                          <span style="color:#4B5563;"><b>事后盲测（后 {tm.horizon_days} 日）</b> {_fmt_date(tm.entry_date)} → {_fmt_date(tm.exit_date)}</span>
                          <span>个股 <b class="{'af-up' if s_ret >= 0 else 'af-down'}">{s_ret:+.2f}%</b> · 跑赢大盘 <b class="{'af-up' if ex_mkt >= 0 else 'af-down'}">{ex_mkt:+.2f}%</b></span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                pos_items = [c for c in card.contributions if c.signed_points > 0][:3]
                neg_items = sorted([c for c in card.contributions if c.signed_points < 0], key=lambda x: x.signed_points)[:3]
                pos_html = "".join(
                    f'<div class="af-diag-item"><b class="af-up">+{c.signed_points:.1f}分 · {html.escape(_display_factor_name(c.name))}</b><br/>'
                    f'<span style="color:#6B7280;">{html.escape(_plain_factor_note(c.name, c.signed_points))}</span></div>'
                    for c in pos_items
                ) or '<div class="af-diag-item" style="color:#9CA3AF;">暂无明显加分项</div>'
                neg_html = "".join(
                    f'<div class="af-diag-item"><b class="af-down">{c.signed_points:.1f}分 · {html.escape(_display_factor_name(c.name))}</b><br/>'
                    f'<span style="color:#6B7280;">{html.escape(_plain_factor_note(c.name, c.signed_points))}</span></div>'
                    for c in neg_items
                ) or '<div class="af-diag-item" style="color:#9CA3AF;">暂无明显拖累项</div>'

                st.markdown(
                    f"""
                    <div class="af-diag-grid">
                      <div class="af-diag-pos">
                        <div class="af-diag-hdr af-up">核心亮点（加分项）</div>
                        {pos_html}
                      </div>
                      <div class="af-diag-neg">
                        <div class="af-diag-hdr af-down">主要短板（扣分项）</div>
                        {neg_html}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                weak_dim = min(card.contributions, key=lambda c: c.signed_points).category if card.contributions else "volatility"
                weak_cn = DIM_SHORT.get(weak_dim, "薄弱项")
                st.button(
                    f"👉 帮我找和「{card.name}」相近、但「{weak_cn}」更优的替代股",
                    type="primary",
                    key="btn_upgrade_from_left",
                    on_click=_cb_set_anchor,
                    args=(card.ts_code, weak_dim),
                    width="stretch",
                )

                with st.expander("展开查看 6 项指标加减分明细图", expanded=False):
                    st.plotly_chart(
                        _build_factor_bar(card.contributions),
                        use_container_width=True,
                        config={"displayModeBar": False},
                    )

            if backend is not None:
                with st.container(border=True):
                    st.markdown('<div class="af-card-title">向 AI 助手追问这只股</div>', unsafe_allow_html=True)
                    ask_q = st.text_input(
                        "输入问题",
                        value=f"用大白话总结截至 {_fmt_date(as_of_date)}，{card.name}（{card.ts_code}）的优势、短板和需要留意的风险。",
                        key="left_ai_question",
                        label_visibility="collapsed",
                    )
                    if st.button("让 AI 结合真实数据回答", type="primary", key="btn_ask_left_ai", width="stretch"):
                        with st.spinner("AI 正在核对行情并生成回复..."):
                            agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of_date)
                            ep = agent.run_episode(ask_q, backend, task_type="ask_stock", use_skills=True)
                        st.markdown(f'<div class="af-brief">{html.escape(ep.final_answer)}</div>', unsafe_allow_html=True)

    # ==================================================================
    # RIGHT: Clean Style Header + STOCK LIST FIRST + Expandable Q&A
    # ==================================================================
    with right_col:
        # 1) Compact Style & Filter Control Card (Zero text wall pushing stocks down!)
        with st.container(border=True):
            rt1, rt2 = st.columns([2.8, 1.15], gap="small", vertical_alignment="center")
            rt1.markdown(
                '<div class="af-guide" style="margin-bottom:2px;"><span class="af-step-num">2</span>点选风格看今日精选，点任意股票联动查诊股</div>'
                '<div class="af-card-title" style="margin-bottom:0;">今日智选榜</div>',
                unsafe_allow_html=True,
            )
            with rt2:
                with st.popover("🎛️ 筛选条件", width="stretch"):
                    st.markdown("**微调筛选偏好**")
                    st.session_state["rec_topk"] = st.slider("推荐数量", 3, 8, int(st.session_state["rec_topk"]), key="pop_topk")
                    st.session_state["rec_crowd"] = st.slider(
                        "避开过热股力度",
                        0.0,
                        0.4,
                        float(st.session_state["rec_crowd"]),
                        0.05,
                        help="数值越大，对近期换手过热股票的扣分越重。",
                        key="pop_crowd",
                    )
                    st.session_state["rec_mmr"] = st.slider(
                        "集中 vs 分散",
                        0.4,
                        1.0,
                        float(st.session_state["rec_mmr"]),
                        0.02,
                        help="调低会更强调组合分散、减少同涨同跌。",
                        key="pop_mmr",
                    )
                    st.divider()
                    st.markdown("**同类替代股设置（可选）**")
                    anchor_opts = [""] + sym_list
                    cur_anc = st.session_state["cgir_anchor"].strip()
                    new_anc = st.selectbox(
                        "参考股票（留空=全市场选股）",
                        anchor_opts,
                        index=anchor_opts.index(cur_anc) if cur_anc in anchor_opts else 0,
                        format_func=lambda s: "不指定（全市场自由选股）" if s == "" else sym_to_label.get(s, s),
                        key="pop_anchor_sel",
                    )
                    if new_anc != st.session_state["cgir_anchor"]:
                        st.session_state["cgir_anchor"] = new_anc
                        st.rerun()
                    dim_keys = list(DIM_LABELS.keys())
                    cur_dim = st.session_state["cgir_dim"]
                    new_dim = st.selectbox(
                        "重点改善短板",
                        dim_keys,
                        index=dim_keys.index(cur_dim) if cur_dim in dim_keys else 0,
                        format_func=lambda k: DIM_LABELS[k],
                        key="pop_dim_sel",
                    )
                    if new_dim != st.session_state["cgir_dim"]:
                        st.session_state["cgir_dim"] = new_dim
                        st.rerun()

            # 5 Style Pills on 1 crisp row
            style_keys = list(STYLE_META.keys())
            style_lbl_to_key = {STYLE_META[k]["label"]: k for k in style_keys}
            picked_style_lbl = st.pills(
                "选股风格",
                list(style_lbl_to_key.keys()),
                default=STYLE_META[st.session_state["rec_style"]]["label"],
                label_visibility="collapsed",
                key="rec_style_pills",
            )
            if picked_style_lbl in style_lbl_to_key:
                st.session_state["rec_style"] = style_lbl_to_key[picked_style_lbl]
            style = st.session_state["rec_style"]

            # Execute Recommender immediately so we can show crisp 1-line status right under pills
            anchor_sym = st.session_state["cgir_anchor"].strip()
            improve_dim = st.session_state["cgir_dim"]
            top_k = int(st.session_state["rec_topk"])
            pref = UserPreference(
                style=style,
                anchor_symbol=anchor_sym or None,
                improve_dim=None if improve_dim == "auto" else improve_dim,
                top_k=top_k,
                crowding_penalty_alpha=float(st.session_state["rec_crowd"]),
                mmr_lambda=float(st.session_state["rec_mmr"]),
            )
            rec = recommend_stocks(
                panel,
                pool=store.get_pool_factors() or None,
                as_of_date=as_of_date,
                preference=pref,
                reveal_horizon=reveal_h,
            )
            rec_dict = rec.to_dict()

            # Clean 1-line portfolio summary strip (replaces 3 heavy boxes + 6-line text wall!)
            ex_pill = ""
            if rec.portfolio_excess_return is not None:
                ex_p = rec.portfolio_excess_return * 100.0
                ex_cls = "af-badge-red" if ex_p >= 0 else "af-badge-green"
                ex_pill = f'<span class="af-badge {ex_cls}">后{reveal_h}日超额 {ex_p:+.2f}%</span>'

            st.markdown(
                f"""
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;margin-top:0.2rem;font-size:0.77rem;color:#6B7280;">
                  <span>{html.escape(STYLE_META[style]['desc'])}</span>
                  <div style="display:flex;align-items:center;gap:0.35rem;flex-wrap:wrap;">
                    <span class="af-badge af-badge-slate">{rec.industry_diversity}个行业 · {_corr_health_label(rec.avg_pairwise_corr)}</span>
                    {ex_pill}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Active Similar-Upgrade Banner (only when user clicked "找替代股")
            if anchor_sym:
                try:
                    a_idx = panel.symbol_index(anchor_sym)
                    anchor_disp = f"{panel.names[a_idx]}（{panel.symbols[a_idx]}）"
                except Exception:
                    anchor_disp = anchor_sym
                ab1, ab2 = st.columns([3.3, 1.2], gap="small", vertical_alignment="center")
                ab1.markdown(
                    f'<div style="background:#EFF6FF;border-radius:8px;padding:0.42rem 0.68rem;margin-top:0.35rem;font-size:0.79rem;color:#1E40AF;">'
                    f'<b>同类替代模式</b>：参考 {html.escape(anchor_disp)}，强化「{html.escape(DIM_SHORT.get(improve_dim, improve_dim))}」</div>',
                    unsafe_allow_html=True,
                )
                ab2.button("恢复全市场", key="btn_exit_anchor", on_click=_cb_clear_anchor, width="stretch")

        # 2) TOP-K INTERACTIVE STOCK LIST — Immediately Visible Above the Fold!
        for item in rec_dict.get("recommendations") or []:
            rk = int(item["rank"])
            ts_code = str(item["ts_code"])
            name = str(item["name"])
            industry = str(item["industry"])
            raw_s = float(item["raw_score"])
            deb_s = float(item["debiased_score"])
            rk_cls = f"af-rank af-rank-{rk}" if rk <= 3 else "af-rank"

            try:
                i_idx = panel.symbol_index(ts_code)
                i_pct = float(panel.fields["pct_chg"][d_idx, i_idx])
            except Exception:
                i_pct = float("nan")
            pct_str = f"{i_pct:+.2f}%" if np.isfinite(i_pct) else "--"
            pct_cls = "af-up" if (np.isfinite(i_pct) and i_pct > 0.005) else ("af-down" if (np.isfinite(i_pct) and i_pct < -0.005) else "af-flat")

            extra_pills = ""
            if item.get("cgir_gain") is not None:
                dim_n = DIM_SHORT.get(str(rec_dict.get("improve_dim") or "auto"), "短板")
                extra_pills += f'<span class="af-badge af-badge-blue">{html.escape(dim_n)} {float(item["cgir_gain"]):+.1f}%</span> '
            if reveal_h > 0 and item.get("realized_excess_pct") is not None:
                ex = float(item["realized_excess_pct"])
                extra_pills += f'<span class="af-badge {"af-badge-red" if ex >= 0 else "af-badge-green"}">后{reveal_h}日 {ex:+.2f}%</span>'

            reasons = " · ".join(_humanize_reason(r) for r in (item.get("top_reasons") or [])[:2]) or "综合指标靠前"
            crowd_note = f"（高换手扣 -{raw_s - deb_s:.1f}分）" if (raw_s - deb_s) >= 0.3 else ""
            is_viewing = ts_code == st.session_state["selected_stock"]

            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="af-rec-top">
                      <div class="af-rec-left">
                        <span class="{rk_cls}">{rk}</span>
                        <span class="af-rec-name">{html.escape(name)}</span>
                        <span class="af-rec-code">{html.escape(ts_code)}</span>
                        <span class="af-badge af-badge-slate">{html.escape(industry)}</span>
                        {extra_pills}
                      </div>
                      <div class="af-rec-right">
                        <span style="font-size:0.92rem;font-weight:700;color:#111827;">¥{float(item['close_price']):.2f}</span>
                        <span class="{pct_cls}" style="font-size:0.79rem;font-weight:600;">{pct_str}</span>
                        <span style="font-size:0.92rem;font-weight:700;color:#1D4ED8;" title="按当前「{STYLE_META[style]['label']}」风格加权计算">{deb_s:.1f}分</span>
                      </div>
                    </div>
                    <div class="af-rec-reason">{html.escape(reasons)}{html.escape(crowd_note)}</div>
                    """,
                    unsafe_allow_html=True,
                )
                act1, act2, act3 = st.columns([1.85, 1.35, 0.55], gap="small")
                act1.button(
                    "✓ 左侧正在查看" if is_viewing else "看诊股 →",
                    key=f"rec_view_{rk}_{ts_code}",
                    type="primary" if is_viewing else "secondary",
                    on_click=_cb_select_stock,
                    args=(ts_code,),
                    width="stretch",
                )
                act2.button(
                    "找更优替代",
                    key=f"rec_anc_{rk}_{ts_code}",
                    on_click=_cb_set_anchor,
                    args=(ts_code, "auto"),
                    width="stretch",
                )
                in_w = ts_code in st.session_state["watchlist"]
                act3.button(
                    "★" if in_w else "☆",
                    key=f"rec_wl_{rk}_{ts_code}",
                    help="移出/加入自选股",
                    on_click=_cb_toggle_watchlist,
                    args=(ts_code,),
                    width="stretch",
                )

        # 3) Clear Interactive Q&A Card (Right Below Stock List)
        with st.container(border=True):
            st.markdown(
                '<div class="af-guide" style="margin-bottom:2px;"><span class="af-step-num">3</span>对榜单有疑问？点下面按钮现场重算解释</div>',
                unsafe_allow_html=True,
            )
            qa1, qa2 = st.columns(2, gap="small")
            b_why1 = qa1.button("💡 为什么第 1 名领跑？", key="btn_cf_why1", width="stretch")
            b_lowvol = qa2.button("🛡️ 改选「低波防守」会换谁？", key="btn_cf_reweight", width="stretch")

            wn1, wn2 = st.columns([2.25, 1.2], gap="small", vertical_alignment="center")
            default_check = "600519.SH" if "600519.SH" in sym_list else sym_list[0]
            other_sym = wn1.selectbox(
                "选择股票查落选原因",
                sym_list,
                index=sym_list.index(default_check),
                format_func=lambda s: sym_to_label.get(s, s),
                label_visibility="collapsed",
                key="cf_whynot_pick",
            )
            b_whynot = wn2.button("❓ 查落选原因", key="btn_cf_whynot", width="stretch")

            if b_why1 and rec.recommendations:
                top1 = rec.recommendations[0]
                ch_cn = "、".join(CHANNEL_LABELS.get(c, c) for c in top1.recall_channels)
                top1_reasons = "、".join(_humanize_reason(r) for r in top1.top_reasons)
                msg = (
                    f"**第 1 名 {top1.name}（{top1.ts_code}，{top1.industry}）领跑原因：**\n\n"
                    f"- 风格匹配分 **{top1.raw_score:.1f}**，扣除过热因素后仍达 **{top1.debiased_score:.1f} 分**\n"
                    f"- 同时入选 **{ch_cn}** 策略通道\n"
                    f"- 核心亮点：**{top1_reasons}**"
                )
                if top1.cgir_gain is not None:
                    dim_n = DIM_SHORT.get(str(rec.improve_dim or "auto"), "短板")
                    msg += f"\n- 相比参考股 {rec.anchor_symbol}，在「{dim_n}」维度提升 **{top1.cgir_gain:+.1f}%**"
                st.success(msg)

            if b_whynot:
                try:
                    cf_not = explain_why_not_recommended(panel, rec, other_sym)
                    if cf_not.get("already_recommended"):
                        st.info(cf_not["summary"])
                    else:
                        bullets = "\n".join(f"- {r}" for r in (cf_not.get("reasons") or []))
                        st.warning(
                            f"**{cf_not['name']}（{cf_not['ts_code']}）未进前 {top_k} 名原因：**\n\n"
                            f"{bullets}\n\n（调整后得分 {cf_not['debiased_score']:.1f}，本次上榜线 {cf_not['topk_cutoff_score']:.1f}）"
                        )
                except Exception as exc:
                    st.error(str(exc))

            if b_lowvol:
                cf_rw = counterfactual_reweight(panel, rec, new_style="low_vol", pool=store.get_pool_factors() or None)
                st.info(
                    f"**切换为「低波防守」实时重算：**\n\n"
                    f"- **新入选（{len(cf_rw['entered'])} 只）**：{'、'.join(cf_rw['entered']) or '无变化'}\n"
                    f"- **被替换（{len(cf_rw['dropped'])} 只）**：{'、'.join(cf_rw['dropped']) or '无变化'}\n"
                    f"- **走势相关性**：`{cf_rw['old_avg_corr']:.2f}` → `{cf_rw['new_avg_corr']:.2f}`"
                )

        # 4) Expandable Brief & Channel Details (Cleanly tucked out of primary visual noise)
        with st.expander("📄 查看今日文字版选股解读（可复制）", expanded=False):
            plain_brief = _build_plain_summary(rec_dict)
            if backend is not None and st.button("✨ 用已连接的 AI 重写更详细点评", key="btn_ai_pitch", width="stretch"):
                with st.spinner("AI 正在生成解读..."):
                    agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of_date)
                    q_rec = f"截至 {_fmt_date(as_of_date)}，按 {STYLE_META[style]['label']} 风格推荐 {top_k} 只 A 股并用通俗语言点评"
                    ep = agent.run_episode(q_rec, backend, task_type="recommend_stocks", use_skills=True)
                    if ep.final_answer:
                        plain_brief = ep.final_answer
            st.markdown(f'<div class="af-brief">{html.escape(plain_brief)}</div>', unsafe_allow_html=True)
            st.code(render_grounded_pitch(rec_dict), language="text")

        with st.expander("📊 进阶查看：底层 6 路选股通道配额明细", expanded=False):
            adf = pd.DataFrame(rec_dict["channel_audits"])
            if not adf.empty:
                adf["选股通道"] = adf["channel"].map(lambda c: CHANNEL_LABELS.get(c, c))
                fig_ch = go.Figure()
                fig_ch.add_trace(go.Bar(name="计划名额", x=adf["选股通道"], y=adf["target_quota"], marker_color="#CBD5E1"))
                fig_ch.add_trace(go.Bar(name="实际入选候选", x=adf["选股通道"], y=adf["filled"], marker_color="#3B82F6"))
                fig_ch.add_trace(go.Bar(name="通道独有发现", x=adf["选股通道"], y=adf["unique"], marker_color="#8B5CF6"))
                fig_ch.add_trace(go.Bar(name="进入最终榜单", x=adf["选股通道"], y=adf["in_final_topk"], marker_color="#E53935"))
                fig_ch.update_layout(
                    barmode="group",
                    height=230,
                    margin=dict(l=8, r=8, t=30, b=8),
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                st.plotly_chart(fig_ch, use_container_width=True, config={"displayModeBar": False})
                show_adf = adf[["选股通道", "target_quota", "filled", "unique", "backfilled", "in_final_topk"]].rename(
                    columns={
                        "target_quota": "计划名额",
                        "filled": "实际填入",
                        "unique": "通道独有",
                        "backfilled": "缺口补位",
                        "in_final_topk": "进入最终榜单",
                    }
                )
                st.dataframe(show_adf, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 2: Strategy Backtest & Overlap Deduplication
# ---------------------------------------------------------------------------


def _render_strategy_page(panel: MarketPanel) -> None:
    with st.container(border=True):
        st.markdown(
            '<div class="af-card-title">选股策略历史实盘回测</div>'
            '<div class="af-card-sub">自动按 A 股真实交易规则模拟回测（次日开盘成交 · T+1 限制 · 涨跌停拦截 · 真实双边手续费）</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="af-guide"><span class="af-step-num">1</span>先点选一个现成策略模板（或在下方直接修改公式）</div>',
            unsafe_allow_html=True,
        )
        p_cols = st.columns(len(STRATEGY_PRESETS), gap="small")
        for idx, preset in enumerate(STRATEGY_PRESETS):
            is_cur = st.session_state["strategy_expr"] == preset["expr"]
            p_cols[idx].button(
                preset["title"],
                key=f"preset_btn_{preset['id']}",
                type="primary" if is_cur else "secondary",
                on_click=_cb_load_preset,
                args=(preset,),
                help=preset["tagline"],
                width="stretch",
            )

        matched = [p for p in STRATEGY_PRESETS if p["expr"] == st.session_state["strategy_expr"]]
        if matched:
            st.caption(f"模板思路：{matched[0]['tagline']}")

        e_c1, e_c2 = st.columns([1.55, 1.0], gap="medium")
        expr_in = e_c1.text_input("策略公式", value=st.session_state["strategy_expr"], key="bt_expr_input")
        peer_in = e_c2.text_input("用于查重的旧策略公式（可选）", value=st.session_state["strategy_peer"], key="bt_peer_input")
        st.session_state["strategy_expr"] = expr_in
        st.session_state["strategy_peer"] = peer_in

        with st.expander("📖 看不懂公式？点这里查看常用指标白话对照", expanded=False):
            st.markdown(
                """
                - **基础行情**：`close`（收盘价）、`open`（开盘价）、`returns`（日涨跌幅）、`volume`（成交量）、`turnover`（换手率）
                - **财务估值**：`pe_ttm`（市盈率）、`pb`（市净率）、`dv_ttm`（股息率）
                - **常用函数**：`rank(x)`（全市场排名）、`group_rank(x)`（同行业排名）、`ts_mean(x, 10)`（10日均值）、`ts_std(x, 20)`（20日波动率）、`decay_linear(x, 8)`（8日加权平滑）
                - **防偷看保护**：`delay(x, n)` 中 `n` 必须为正整数，负数（偷看未来）会被立刻拦截。
                """
            )

        st.markdown(
            '<div class="af-guide" style="margin-top:0.3rem;"><span class="af-step-num">2</span>点击按钮运行回测，或检查与旧策略是否重复</div>',
            unsafe_allow_html=True,
        )
        b1, b2 = st.columns(2, gap="small")
        run_bt = b1.button("▶ 运行 A 股实盘约束回测", type="primary", key="btn_run_bt", width="stretch")
        run_rep = b2.button("⚖️ 策略查重与自动去重优化", key="btn_run_rep", width="stretch")

    if run_bt:
        with st.container(border=True):
            try:
                bt = backtest_expression(expr_in, panel, config=BacktestConfig())
                s = bt.summary_dict()
                ric_pct = s["rank_ic"] * 100.0
                ric_verdict = "预测信号较强" if abs(s["rank_ic"]) >= 0.03 else ("有一定参考性" if abs(s["rank_ic"]) >= 0.015 else "信号偏弱")

                st.markdown(
                    f"""
                    <div class="af-card-title">历史回测成绩单</div>
                    <div class="af-card-sub">回测周期：{_fmt_date(str(bt.dates[0]))} 至 {_fmt_date(str(bt.dates[-1]))} · 已扣除真实手续费与涨跌停成交限制</div>
                    <div class="af-stat-strip-4">
                      <div class="af-stat-box">
                        <div class="af-stat-lbl">选股预测准度 (RankIC)</div>
                        <div class="af-stat-val {'af-up' if ric_pct >= 0 else 'af-down'}">{ric_pct:+.2f}%</div>
                        <div class="af-stat-sub">{ric_verdict} · 稳定度 {s['icir']:+.2f}</div>
                      </div>
                      <div class="af-stat-box">
                        <div class="af-stat-lbl">扣费收益性价比 (夏普)</div>
                        <div class="af-stat-val af-blue">{s['ls_sharpe']:+.2f}</div>
                        <div class="af-stat-sub">年化 {s['ls_ann_return']*100:+.1f}% · 回撤 {s['ls_max_dd']*100:.1f}%</div>
                      </div>
                      <div class="af-stat-box">
                        <div class="af-stat-lbl">精选 30 只跑赢大盘</div>
                        <div class="af-stat-val {'af-up' if s['excess_ann_return'] >= 0 else 'af-down'}">{s['excess_ann_return']*100:+.1f}%</div>
                        <div class="af-stat-sub">年化超额 · 超额夏普 {s['excess_sharpe']:+.2f}</div>
                      </div>
                      <div class="af-stat-box">
                        <div class="af-stat-lbl">调仓换手与风控拦截</div>
                        <div class="af-stat-val">{s['turnover']*100:.1f}% / 日</div>
                        <div class="af-stat-sub">拦截涨停买 {int(s['blocked_buys'])} 次 · 跌停卖 {int(s['blocked_sells'])} 次</div>
                      </div>
                    </div>
                    <div class="af-chart-hdr">累计资金净值曲线（起点 = 1.00）</div>
                    """,
                    unsafe_allow_html=True,
                )

                eq_ls = np.cumprod(1.0 + bt.ls_daily_returns)
                eq_ex = np.cumprod(1.0 + bt.excess_daily_returns)
                fmt_dates = [_fmt_date(str(d)) for d in bt.dates]
                fig_eq = go.Figure()
                fig_eq.add_hline(y=1.0, line_dash="dot", line_color="#CBD5E1")
                fig_eq.add_trace(
                    go.Scatter(
                        x=fmt_dates,
                        y=eq_ls,
                        name="多空策略净值（扣除手续费）",
                        line=dict(color="#1D4ED8", width=2.2),
                        fill="tozeroy",
                        fillcolor="rgba(29, 78, 216, 0.06)",
                    )
                )
                fig_eq.add_trace(
                    go.Scatter(x=fmt_dates, y=eq_ex, name="精选 30 只相对大盘超额净值", line=dict(color="#E53935", width=2.0))
                )
                fig_eq.update_layout(
                    height=315,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    margin=dict(l=10, r=14, t=34, b=10),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                st.plotly_chart(fig_eq, use_container_width=True, config={"displayModeBar": False})
            except Exception as exc:
                st.error(f"策略安全检查拦截或运行失败：{exc}")

    if run_rep:
        with st.container(border=True):
            st.markdown(
                '<div class="af-card-title">策略查重与去重优化结果</div>'
                '<div class="af-card-sub">尝试按不同比例剥离与旧策略重叠的部分，目标是在保留选股能力的同时把相似度压到 0.70 红线以下</div>',
                unsafe_allow_html=True,
            )
            try:
                peer_bt = backtest_expression(peer_in, panel, config=BacktestConfig())
                rep, _ = run_residual_repair(
                    expr_in,
                    peer_in,
                    panel,
                    {"peer": peer_bt.ls_daily_returns},
                    backtest_config=BacktestConfig(),
                )
                sdf = pd.DataFrame(rep.to_dict()["sweep"])
                fig_sw = make_subplots(specs=[[{"secondary_y": True}]])
                fig_sw.add_trace(
                    go.Bar(x=[f"剥离 {int(w*100)}%" for w in sdf["w"]], y=sdf["icir"].abs(), name="信号稳定度 (|ICIR|)", marker_color="#3B82F6", opacity=0.85),
                    secondary_y=False,
                )
                fig_sw.add_trace(
                    go.Scatter(x=[f"剥离 {int(w*100)}%" for w in sdf["w"]], y=sdf["max_corr_to_pool"], name="与旧策略相似度", mode="lines+markers", line=dict(color="#E53935", width=2.4)),
                    secondary_y=True,
                )
                fig_sw.add_hline(y=0.70, line_dash="dash", line_color="#D97706", annotation_text="0.70 重复红线", secondary_y=True)
                fig_sw.update_layout(
                    height=300,
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    margin=dict(l=10, r=10, t=34, b=10),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                st.plotly_chart(fig_sw, use_container_width=True, config={"displayModeBar": False})
                rename_sw = {
                    "w": "剥离比例",
                    "rank_ic": "预测准度 (RankIC)",
                    "icir": "信号稳定度 (ICIR)",
                    "ls_sharpe": "扣费夏普",
                    "turnover": "日换手率",
                    "max_corr_to_pool": "与旧策略相似度",
                    "qualified": "是否通过去重门槛",
                }
                st.dataframe(sdf.rename(columns={k: v for k, v in rename_sw.items() if k in sdf.columns}), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"策略去重优化失败：{exc}")


# ---------------------------------------------------------------------------
# Page 3: AI Experience Library & Verified Benchmarks
# ---------------------------------------------------------------------------


def _render_experience_page(skills: SkillMemory) -> None:
    with st.container(border=True):
        n_evolved = sum(1 for s in skills.skills.values() if s.origin != "seed")
        st.markdown(
            f'<div class="af-card-title">AI 实战经验库（v{skills.version}）</div>'
            f'<div class="af-card-sub">系统在历史回测与诊股实战中总结有效规律，并自动淘汰退化规则。当前生效 {len(skills.skills)} 条（含 {n_evolved} 条实战自主进化规则）。</div>',
            unsafe_allow_html=True,
        )

        task_cn = {
            "forge_factor": "策略研发",
            "repair_factor": "策略去重",
            "ask_stock": "个股体检",
            "recommend_stocks": "智能选股",
        }
        sk_cols = st.columns(2, gap="medium")
        for idx, s in enumerate(skills.skills.values()):
            is_ev = s.origin != "seed"
            badge_html = (
                '<span class="af-badge af-badge-green">实战自主进化</span>'
                if is_ev
                else '<span class="af-badge af-badge-slate">内置基础规则</span>'
            )
            rel_pct = int(round(s.reliability * 100))
            t_label = task_cn.get(s.task_type, s.task_type)
            use_txt = f"实战有效 {s.successes}/{s.uses} 次（可靠度 {rel_pct}%）" if s.uses > 0 else f"默认可靠度 {rel_pct}%"
            dsl_html = (
                f'<div style="font-family:monospace;font-size:0.75rem;color:#1D4ED8;background:#FFFFFF;'
                f'border:1px solid #E5E7EB;padding:0.38rem 0.6rem;border-radius:7px;margin-top:0.42rem;overflow-x:auto;">'
                f'{html.escape(s.example_dsl)}</div>'
                if s.example_dsl
                else ""
            )
            with sk_cols[idx % 2]:
                st.markdown(
                    f"""
                    <div style="background:#F9FAFB;border-left:3.5px solid {'#00A854' if is_ev else '#1D4ED8'};border-radius:10px;padding:0.82rem 0.95rem;margin-bottom:0.6rem;">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.28rem;">
                        <span style="font-weight:700;color:#111827;font-size:0.91rem;">{html.escape(s.title)}</span>
                        {badge_html}
                      </div>
                      <div style="font-size:0.75rem;color:#6B7280;margin-bottom:0.4rem;">
                        适用场景：<b>{html.escape(t_label)}</b> · {html.escape(use_txt)}
                      </div>
                      <div style="font-size:0.80rem;color:#374151;line-height:1.56;">
                        <b>何时触发：</b>{html.escape(s.trigger)}<br/>
                        <b>执行要点：</b>{html.escape(s.guidance)}
                      </div>
                      {dsl_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    hard_path = Path("runs/alphaforge_qwen35_4b/hard_benchmark_report.json")
    if hard_path.exists():
        hrep = json.loads(hard_path.read_text(encoding="utf-8"))
        t1_rows = hrep.get("table1_hard_agent_oos18") or []
        t2_rows = hrep.get("table2_crowded_pool_oos10") or []
        with st.container(border=True):
            st.markdown(
                '<div class="af-card-title">真实历史样本外实测成绩（纯盲测）</div>'
                '<div class="af-card-sub">与常见 AI 代理方案放在同一批未见过的真实 A 股日期上盲测对比</div>',
                unsafe_allow_html=True,
            )
            bc1, bc2 = st.columns(2, gap="medium")
            if t1_rows:
                df1 = pd.DataFrame(t1_rows)
                bc1.markdown('<div class="af-chart-hdr">复杂诊股与防陷阱测试（越高越好）</div>', unsafe_allow_html=True)
                fig1 = go.Figure()
                fig1.add_trace(go.Bar(name="一次通过率 (%)", x=df1["method"], y=df1["pass_at_1_pct"], marker_color="#1D4ED8"))
                fig1.add_trace(go.Bar(name="连续3次稳定通过 (%)", x=df1["method"], y=df1["pass_hat_3_pct"], marker_color="#60A5FA"))
                fig1.add_trace(go.Bar(name="数据真实度 (%)", x=df1["method"], y=df1["factscore_f1_pct"], marker_color="#00A854"))
                fig1.update_layout(
                    barmode="group",
                    height=300,
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    margin=dict(l=8, r=8, t=34, b=10),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                bc1.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

            if t2_rows:
                df2 = pd.DataFrame(t2_rows)
                bc2.markdown('<div class="af-chart-hdr">策略研发实盘收益对比（样本外真实检验）</div>', unsafe_allow_html=True)
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(name="样本外选股准度 (%)", x=df2["method"], y=df2["oos_rank_ic_pct"], marker_color="#E53935"))
                fig2.add_trace(go.Bar(name="样本外扣费夏普", x=df2["method"], y=df2["oos_net_sharpe"], marker_color="#F59E0B"))
                fig2.update_layout(
                    barmode="group",
                    height=300,
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    margin=dict(l=8, r=8, t=34, b=10),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                bc2.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

            with st.expander("查看完整评测明细表（专业数据）", expanded=False):
                if t1_rows:
                    st.dataframe(
                        pd.DataFrame(t1_rows).rename(
                            columns={
                                "method": "方案名称",
                                "n_tasks": "测试题数",
                                "pass_at_1_pct": "一次通过率(%)",
                                "pass_hat_3_pct": "3次全对率(%)",
                                "adv_defense_pct": "防违规陷阱(%)",
                                "multihop_acc_pct": "多步推理(%)",
                                "factscore_f1_pct": "数字真实度(%)",
                                "minefield_viol_pct": "踩雷违规率(%)",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )
                if t2_rows:
                    st.dataframe(
                        pd.DataFrame(t2_rows).rename(
                            columns={
                                "method": "方案名称",
                                "valid_factor_pct": "合法公式率(%)",
                                "oos_ortho_yield_pct": "独立达标率(%)",
                                "oos_rank_ic_pct": "样本外RankIC(%)",
                                "oos_net_sharpe": "样本外扣费夏普",
                                "oos_arr_pct": "样本外年化(%)",
                                "oos_mdd_pct": "最大回撤(%)",
                            }
                        ),
                        width="stretch",
                        hide_index=True,
                    )

    six_path = Path("runs/retrieval_6way_202612.json")
    if not six_path.exists():
        six_path = Path("runs/retrieval_6way_benchmark.json")
    if six_path.exists():
        six_rep = json.loads(six_path.read_text(encoding="utf-8"))
        sdf6 = pd.DataFrame(six_rep.get("rows", []))
        if not sdf6.empty:
            cfg_cn = {
                "1_FullMarket_DefaultSort": "1. 全市场默认排序",
                "2_FullMarket_IntentExact": "2. 全市场按偏好排序",
                "3_SingleChannel_Composite": "3. 单通道综合精选",
                "4_6Channel_StaticQuota": "4. 6路固定名额选股",
                "5_6Channel_DynamicBackfill_MMR": "5. 6路动态补位+防雷同",
                "6_6Channel_CGIR_I2I_DynamicMMR": "6. 完整版（含同类升级+防雷同）",
            }
            sdf6["策略方案"] = sdf6["config"].map(lambda c: cfg_cn.get(c, c))
            with st.container(border=True):
                st.markdown(
                    '<div class="af-card-title">选股架构对比：为什么“多路选股 + 防同涨同跌”更好？</div>'
                    '<div class="af-card-sub">在 17 个历史真实交易日上，完整版在提升排序精准度的同时将组合走势相关性从 0.37 降至 0.15</div>',
                    unsafe_allow_html=True,
                )
                fig6 = make_subplots(specs=[[{"secondary_y": True}]])
                fig6.add_trace(go.Bar(name="选股排序精准度 (越高越好)", x=sdf6["策略方案"], y=sdf6["mean_ndcg_at_k"], marker_color="#1D4ED8"), secondary_y=False)
                fig6.add_trace(
                    go.Scatter(name="组合走势相关性 (越低越分散)", x=sdf6["策略方案"], y=sdf6["avg_pairwise_corr"], mode="lines+markers", line=dict(color="#E53935", width=2.4)),
                    secondary_y=True,
                )
                fig6.update_layout(
                    height=295,
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    margin=dict(l=10, r=10, t=34, b=10),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                st.plotly_chart(fig6, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Page 4: AI Thinking & Safety Replay
# ---------------------------------------------------------------------------


def _render_replay_page() -> None:
    trace_title_map = {
        "Grounded Stock Audit + Evidence-ID": "案例 1：个股诊股全流程（数据直连，防止 AI 编造数字）",
        "CGIR Recommendation + Counterfactual Check": "案例 2：同类升级选股 + 现场回答「为何没选某只股」",
        "Lookahead Failure Interception + Recovery": "案例 3：自动拦截「偷看未来数据」违规策略并自我修正",
    }
    tool_cn_map = {
        "score_stock": "调用个股体检打分引擎",
        "recommend_stocks": "调用多路智能选股引擎",
        "counterfactual_check": "现场重算未入选原因",
        "backtest_dsl": "运行策略安全预检与历史回测",
        "residual_repair": "运行策略去重优化",
    }

    with st.container(border=True):
        st.markdown(
            '<div class="af-card-title">AI 思考与风控拦截过程回放</div>'
            '<div class="af-card-sub">展示 AI 每一步调用了什么工具、拿到了哪些真实数据，以及遇到违规指令时如何当场拦截并纠正（内置脱敏示例样本）</div>',
            unsafe_allow_html=True,
        )
        traces: List[Dict[str, Any]] = []
        demo_trace_path = Path("data/demo/sample_traces.json")
        if demo_trace_path.exists():
            try:
                traces.extend(json.loads(demo_trace_path.read_text(encoding="utf-8")))
            except Exception:
                pass

        if traces:
            labels = [trace_title_map.get(str(t.get("label", "")), f"案例 {i+1}") for i, t in enumerate(traces)]
            pick_idx = st.selectbox("选择一段决策记录回放", range(len(labels)), format_func=lambda i: labels[i])
            tr = traces[pick_idx]

            st.markdown(
                f"""
                <div class="af-stat-strip-4">
                  <div class="af-stat-box"><div class="af-stat-lbl">执行结果</div><div class="af-stat-val af-blue">{'全部通过 ✓' if tr.get('success') else '失败'}</div></div>
                  <div class="af-stat-box"><div class="af-stat-lbl">工具调用</div><div class="af-stat-val">{tr.get('tool_calls_count', 0)} 次</div></div>
                  <div class="af-stat-box"><div class="af-stat-lbl">思考步骤</div><div class="af-stat-val">{len(tr.get('turns') or [])} 步</div></div>
                  <div class="af-stat-box"><div class="af-stat-lbl">参考经验</div><div class="af-stat-val">{len(tr.get('skill_ids') or [])} 条</div></div>
                </div>
                <div style="background:#F8FAFC;border-radius:9px;padding:0.62rem 0.85rem;margin-bottom:0.75rem;font-size:0.85rem;color:#111827;">
                  <b>用户提问：</b>{html.escape(str(tr.get('user_query', '')))}
                </div>
                """,
                unsafe_allow_html=True,
            )

            for step_i, turn in enumerate(tr.get("turns") or [], start=1):
                raw_tool = turn.get("tool_name")
                obs = str(turn.get("tool_observation") or "")
                t_ms = float(turn.get("latency_ms", 0.0))
                is_rejected = turn.get("hook_blocked") or turn.get("duplicate_blocked") or ('"ok": false' in obs)

                step_title = f"步骤 {step_i} · {tool_cn_map.get(raw_tool, raw_tool)}" if raw_tool else f"步骤 {step_i} · 汇总真实数据，生成最终答复"
                if is_rejected:
                    cls = "af-step-card af-step-blocked"
                    badge = '<span class="af-badge af-badge-red">已安全拦截</span>'
                    hint_line = "系统检测到不合规操作（如试图偷看未来价格），已当场拦截并提示 AI 修正。"
                elif not raw_tool:
                    cls = "af-step-card af-step-done"
                    badge = '<span class="af-badge af-badge-green">完成答复</span>'
                    hint_line = "所有价格、评分与排名均按证据编号自动填入，杜绝大模型凭空捏造数字。"
                else:
                    cls = "af-step-card"
                    badge = f'<span class="af-badge af-badge-blue">执行成功 · {t_ms:.1f}ms</span>'
                    args_obj = (turn.get("parsed_action") or {}).get("args") or {}
                    arg_preview = "，".join(f"{k}={v}" for k, v in list(args_obj.items())[:4])
                    hint_line = f"请求参数：{arg_preview}" if arg_preview else "已获取真实引擎计算结果。"

                st.markdown(
                    f"""
                    <div class="{cls}">
                      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.22rem;">
                        <span style="font-weight:700;font-size:0.87rem;color:#111827;">{html.escape(step_title)}</span>
                        {badge}
                      </div>
                      <div style="font-size:0.79rem;color:#4B5563;">{html.escape(hint_line)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"查看步骤 {step_i} 原始接口报文", expanded=False):
                    if turn.get("parsed_action"):
                        st.json(turn["parsed_action"])
                    if obs:
                        st.code(obs, language="text")

            if tr.get("final_answer"):
                st.markdown(f'<div class="af-brief"><b>最终呈现给用户的回答：</b>\n{html.escape(str(tr["final_answer"]))}</div>', unsafe_allow_html=True)
        else:
            st.info("暂无示例回放数据，运行 `alphaforge demo` 可生成示例轨迹。")

    rig_path = Path("runs/rigorous_eval_report.json")
    if rig_path.exists():
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        p_scen = (rig.get("memory_poisoning_recovery") or {}).get("scenarios") or {}
        if "poison_20pct" in p_scen:
            pdf = pd.DataFrame(p_scen["poison_20pct"])
            with st.container(border=True):
                st.markdown(
                    '<div class="af-card-title">抗干扰测试：历史经验混入 20% 错误规则时能否自动自愈？</div>'
                    '<div class="af-card-sub">往经验库刻意混入 20% 错误规则后，对比系统识别并剔除错误经验的能力</div>',
                    unsafe_allow_html=True,
                )
                fig_p = go.Figure()
                fig_p.add_trace(go.Bar(name="任务成功率 (越高越好 %)", x=pdf["method"], y=pdf["task_success_rate_pct"], marker_color="#1D4ED8"))
                fig_p.add_trace(go.Bar(name="误用错误规则比例 (越低越好 %)", x=pdf["method"], y=pdf["bad_skill_reuse_pct"], marker_color="#E53935"))
                fig_p.update_layout(
                    barmode="group",
                    height=295,
                    legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
                    margin=dict(l=10, r=10, t=34, b=10),
                    **PLOTLY_LIGHT_LAYOUT,
                )
                st.plotly_chart(fig_p, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    inject_app_css()
    st.session_state.setdefault("data_path", _default_data_path())
    panel = load_market_panel(st.session_state["data_path"])
    _init_session_state(panel)
    skills = _load_skills()
    store = AlphaStore("runs/cockpit_ledger.db")

    _render_top_header(panel)

    backend = (
        _optional_llm_backend(
            st.session_state["llm_base"],
            st.session_state["llm_key"],
            st.session_state["llm_model"],
        )
        if st.session_state["use_llm"]
        else None
    )

    active_nav = st.session_state["active_nav"]
    if active_nav == NAV_ITEMS[0]:
        _render_home_page(panel, store, skills, backend)
    elif active_nav == NAV_ITEMS[1]:
        _render_strategy_page(panel)
    elif active_nav == NAV_ITEMS[2]:
        _render_experience_page(skills)
    else:
        _render_replay_page()

    st.markdown(
        '<div style="text-align:center;font-size:0.73rem;color:#9CA3AF;margin-top:1.2rem;">'
        '风险提示：所有评分、排名与历史回测均基于历史公开行情与量化规则自动计算，仅供研究学习与复盘参考，不构成任何投资建议。'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
