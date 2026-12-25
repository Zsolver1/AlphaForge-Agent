"""Interactive Streamlit Cockpit: Active Stock Recommender + Pitch Box, Stock Scorer, Factor Forge, & Skill Memory."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
    backtest_expression,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)
from alphaforge.sandbox.recommender import UserPreference

st.set_page_config(page_title="AlphaForge-Agent Cockpit", page_icon="📈", layout="wide")


@st.cache_resource
def load_market_panel(data_path: str) -> MarketPanel:
    p = Path(data_path)
    if p.exists() and p.suffix == ".npz":
        return load_panel_npz(p)
    if p.exists() and p.suffix == ".db":
        return load_panel_from_sqlite(p, top_n_liquid=500)
    return make_synthetic_panel(n_days=220, n_stocks=80)


def _optional_llm_backend(base_url: str, api_key: str, model: str) -> Optional[OpenAICompatBackend]:
    if not base_url.strip() or not model.strip():
        return None
    try:
        return OpenAICompatBackend(base_url=base_url.strip(), api_key=api_key.strip() or "EMPTY", model=model.strip())
    except Exception:
        return None


def main() -> None:
    st.title("AlphaForge-Agent — A 股自进化因子挖掘、真实打分与主动荐股工作台")

    with st.sidebar:
        st.header("数据源与本地模型配置")
        default_data = (
            "data/processed/ashare_top500.npz"
            if Path("data/processed/ashare_top500.npz").exists()
            else "data/raw/a_share_daily.db"
        )
        data_path = st.text_input("行情快照路径 (.npz / .db)", value=default_data)
        panel = load_market_panel(data_path)
        st.caption(
            f"已加载 {panel.n_stocks} 只 A 股 · {panel.n_days} 交易日 ({panel.dates[0]} ~ {panel.dates[-1]})"
        )

        st.divider()
        st.subheader("本地大模型连接（可选）")
        use_llm = st.checkbox("启用本地 / OpenAI 兼容模型对话", value=False)
        llm_base = st.text_input("Base URL", value=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
        llm_model = st.text_input("Model ID", value=os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B"))
        llm_key = st.text_input("API Key", value=os.getenv("OPENAI_API_KEY", "EMPTY"), type="password")

        st.divider()
        skill_path = Path("runs/alphaforge_3b/skill_memory.json")
        skills = SkillMemory.load(skill_path) if skill_path.exists() else SkillMemory()
        st.caption(f"SkillMemory 版本: v{skills.version}（共 {len(skills.skills)} 条技能）")

    store = AlphaStore("runs/cockpit_ledger.db")
    backend = _optional_llm_backend(llm_base, llm_key, llm_model) if use_llm else None

    tab_rec, tab_score, tab_forge, tab_skills = st.tabs(
        [
            "🎯 主动荐股 & 推荐话术框",
            "🔍 个股提问 & 真实打分系统",
            "⚗️ 因子工厂 & 残差 w-Sweep",
            "🧠 Skill Memory & 3B 后训练对比",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Active Stock Recommendation + Pitch Box
    # ------------------------------------------------------------------
    with tab_rec:
        st.subheader("主动荐股（多路召回 + RRF → 拥挤度去偏 → 正交因子精排 → MMR 相关性重排）")
        c1, c2, c3, c4 = st.columns(4)
        style = c1.selectbox(
            "推荐风格",
            ["defensive_value", "balanced", "short_reversal", "low_vol", "momentum"],
            index=0,
        )
        as_of_rec = c2.selectbox("截至日期（支持时光机盲测）", list(panel.dates[::-1]), index=min(15, panel.n_days - 1))
        top_k = c3.slider("推荐标的数 Top-K", 3, 10, 5)
        reveal_h = c4.selectbox("时光机未来揭晓天数（0=不剧透）", [0, 5, 10, 20], index=2)

        c5, c6, c7 = st.columns([2, 1, 1])
        user_prompt_rec = c5.text_input(
            "自定义推荐偏好话术输入（可选）",
            value=f"帮我按 {style} 风格主动推荐 {top_k} 只低相关、控拥挤的 A 股，并给出有理有据的推荐话术。",
        )
        mmr_lam = c6.slider("MMR 分数/多样性权衡 λ", 0.4, 1.0, 0.72, 0.02)
        debias_a = c7.slider("换手拥挤度去偏系数", 0.0, 0.4, 0.15, 0.05)

        if st.button("🚀 生成主动推荐 & 推荐话术", type="primary"):
            rec = recommend_stocks(
                panel,
                pool=store.get_pool_factors() or None,
                as_of_date=as_of_rec,
                preference=UserPreference(
                    style=style,
                    top_k=top_k,
                    mmr_lambda=mmr_lam,
                    crowding_debias_alpha=debias_a,
                ),
                reveal_horizon=reveal_h,
            )
            rec_dict = rec.to_dict()

            # Generate grounded pitch (via local 3B Agent if enabled, else deterministic zero-hallucination pitch).
            pitch_text = render_grounded_pitch(rec_dict)
            if backend is not None:
                agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of_rec)
                ep = agent.run_episode(user_prompt_rec, backend, task_type="recommend_stocks", use_skills=True)
                if ep.final_answer:
                    pitch_text = ep.final_answer

            # Dedicated Recommendation Pitch Box!
            st.markdown("#### 💬 AI 主动推荐话术框（可直接复制 / 复盘）")
            st.text_area("推荐话术输出（全数字来自真实截面因子计算）", value=pitch_text, height=220)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("有效可交易池", f"{rec.universe_size} 只")
            m2.metric("覆盖行业数", f"{rec.industry_diversity} / {len(rec.recommendations)}")
            m3.metric("组合平均两两相关性", f"{rec.avg_pairwise_corr:.3f}")
            if rec.portfolio_excess_return is not None:
                m4.metric(
                    f"时光机未来 {reveal_h} 日超额",
                    f"{rec.portfolio_excess_return * 100:+.2f}%",
                    delta=f"NDCG@{top_k}={rec.ndcg_at_k:.3f}",
                )
            else:
                m4.metric("召回候选池", f"Top-{rec.recall_pool_size}")

            if rec_dict["recommendations"]:
                st.dataframe(pd.DataFrame(rec_dict["recommendations"]), use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 2: Grounded Stock Q&A & Scoring System (preserved!)
    # ------------------------------------------------------------------
    with tab_score:
        st.subheader("个股提问与真实量化打分系统（0–100 真实截面分 + 因子归因 + K 线 + 时光机验真）")
        s1, s2, s3 = st.columns([2, 1, 1])
        stock_query = s1.text_input("输入股票代码或中文名", value="600519.SH")
        as_of_sc = s2.selectbox("打分日期", list(panel.dates[::-1]), index=min(15, panel.n_days - 1), key="score_date")
        reveal_sc = s3.selectbox("未来走势揭晓天数", [0, 5, 10, 20], index=2, key="score_reveal")
        ask_question = st.text_input("向本地大模型追问该股票（可选）", value=f"{stock_query} 在 {as_of_sc} 打几分？核心看多看空逻辑是什么？")

        if st.button("🔍 计算真实分数 & 拆解归因", type="primary"):
            try:
                card = score_stock(
                    panel,
                    stock_query,
                    pool=store.get_pool_factors() or None,
                    as_of_date=as_of_sc,
                    reveal_horizon=reveal_sc,
                )
            except Exception as exc:
                st.error(f"未找到标的或计算失败：{exc}")
            else:
                lo, hi = card.score_band
                k1, k2, k3, k4 = st.columns(4)
                k1.metric(f"{card.name} ({card.ts_code})", f"{card.score:.1f} / 100", delta=f"区间 {lo}~{hi}")
                k2.metric("全市场截面分位", f"Top {100.0 - card.market_percentile:.1f}%")
                k3.metric(f"所属行业 ({card.industry})", f"第 {card.industry_rank} / {card.industry_total} 名")
                k4.metric("收盘价", f"{card.close_price:.2f}", delta=None if card.pct_chg is None else f"{card.pct_chg:+.2f}%")

                if card.risk_flags:
                    st.warning(f"⚠️ 触发 A 股实盘风险标志：`{', '.join(card.risk_flags)}`")

                if card.time_machine is not None:
                    tm = card.time_machine
                    st.info(
                        f"🕒 **时光机盲测揭晓（{tm.entry_date} → {tm.exit_date}，{tm.horizon_days} 交易日）**："
                        f"个股涨跌 **{tm.stock_return * 100:+.2f}%** ｜ 市场均值 **{tm.market_return * 100:+.2f}%** ｜ "
                        f"相对大盘超额 **{tm.excess_vs_market * 100:+.2f}%** ｜ 相对行业超额 **{tm.excess_vs_industry * 100:+.2f}%**"
                    )

                col_l, col_r = st.columns(2)
                # Factor attribution bar chart
                with col_l:
                    cdf = pd.DataFrame(
                        [
                            {
                                "因子": c.name,
                                "公式": c.expression,
                                "分位(%)": None if c.percentile is None else round(c.percentile * 100.0, 1),
                                "贡献分": round(c.signed_points, 2),
                            }
                            for c in card.contributions
                        ]
                    )
                    fig_bar = go.Figure(
                        go.Bar(
                            x=cdf["贡献分"],
                            y=cdf["因子"],
                            orientation="h",
                            marker_color=["#2ca02c" if v >= 0 else "#d62728" for v in cdf["贡献分"]],
                        )
                    )
                    fig_bar.update_layout(title="正交因子池逐因子得分贡献（相对中性 50 分）", height=340, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_bar, use_container_width=True)

                # Historical K-line chart strictly truncated to as_of_date
                with col_r:
                    s_idx = panel.symbol_index(card.ts_code)
                    d_idx = panel.date_index(as_of_sc)
                    s0 = max(0, d_idx - 60)
                    ds = panel.dates[s0 : d_idx + 1]
                    fig_k = go.Figure(
                        data=[
                            go.Candlestick(
                                x=ds,
                                open=panel.fields["raw_open"][s0 : d_idx + 1, s_idx],
                                high=panel.fields["raw_high"][s0 : d_idx + 1, s_idx],
                                low=panel.fields["raw_low"][s0 : d_idx + 1, s_idx],
                                close=panel.fields["raw_close"][s0 : d_idx + 1, s_idx],
                            )
                        ]
                    )
                    fig_k.update_layout(title=f"{card.name} 近 60 日 K 线（截至 {as_of_sc}，零前视）", height=340, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10))
                    st.plotly_chart(fig_k, use_container_width=True)

                if backend is not None:
                    with st.expander("🤖 本地大模型多轮工具调用审计", expanded=True):
                        agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of_sc)
                        ep = agent.run_episode(ask_question, backend, task_type="ask_stock", use_skills=True)
                        st.write(ep.final_answer)
                        st.json([{"turn": t.turn_idx, "tool": t.tool_name, "out": t.raw_output} for t in ep.turns])

    # ------------------------------------------------------------------
    # Tab 3: Factor Forge & Residual Repair w-Sweep
    # ------------------------------------------------------------------
    with tab_forge:
        st.subheader("A 股防前视因子回测与秩空间残差修复（w-Sweep）")
        expr_in = st.text_input("输入因子 DSL 表达式", value="rank(-decay_linear(returns, 8)) * rank(-ts_std(returns, 20))")
        if st.button("⚗️ 运行防坑回测（T+1 + 涨跌停 + 成本 + 行业市值中性化）"):
            try:
                bt = backtest_expression(expr_in, panel, config=BacktestConfig())
                st.json(bt.summary_dict())
                eq_ls = np.cumprod(1.0 + bt.ls_daily_returns)
                eq_ex = np.cumprod(1.0 + bt.excess_daily_returns)
                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(x=bt.dates, y=eq_ls, name="多空净值 (扣费)"))
                fig_eq.add_trace(go.Scatter(x=bt.dates, y=eq_ex, name="Top-30 多头超额净值"))
                fig_eq.update_layout(title="回测累计净值曲线", height=350)
                st.plotly_chart(fig_eq, use_container_width=True)
            except Exception as exc:
                st.error(f"安全门控拦截或回测失败：{exc}")

        st.divider()
        st.markdown("#### 秩空间部分残差正交修复（w-Sweep 演示）")
        peer_in = st.text_input("冲突库内因子公式 (Peer)", value="rank(-ts_delta(close, 5) / delay(close, 5))")
        if st.button("🔧 扫描残差对冲权重 w ∈ {0.2, 0.35, 0.5, 0.65, 0.8}"):
            try:
                peer_bt = backtest_expression(peer_in, panel, config=BacktestConfig())
                rep, _ = run_residual_repair(
                    expr_in,
                    peer_in,
                    panel,
                    {"peer": peer_bt.ls_daily_returns},
                    backtest_config=BacktestConfig(),
                )
                st.dataframe(pd.DataFrame(rep.to_dict()["sweep"]), use_container_width=True)
            except Exception as exc:
                st.error(f"残差扫描失败：{exc}")

    # ------------------------------------------------------------------
    # Tab 4: Skill Memory & 3B Benchmark
    # ------------------------------------------------------------------
    with tab_skills:
        st.subheader("可进化 Skill Memory（Context-as-Code）")
        for s in skills.skills.values():
            with st.expander(f"[{s.task_type}] {s.skill_id} — {s.title} (可靠度 {s.reliability:.2f})"):
                st.markdown(f"**触发场景**：{s.trigger}\n\n**执行规范**：{s.guidance}")
                if s.example_dsl:
                    st.code(s.example_dsl)

        bench_path = Path("runs/alphaforge_3b/benchmark_report.json")
        if bench_path.exists():
            st.subheader("Qwen2.5-3B 后训练工程对比表（严格样本外 OOS）")
            rep = json.loads(bench_path.read_text(encoding="utf-8"))
            rows = [{k: v for k, v in b.items() if k != "sample_outputs"} for b in rep.get("benchmarks", [])]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()
