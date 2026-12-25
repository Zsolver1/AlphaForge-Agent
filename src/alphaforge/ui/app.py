"""Left-Right Linked Streamlit Cockpit: Grounded Stock Scorer <-> 6-Channel CGIR Active Recommender + Counterfactuals."""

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
    st.title("AlphaForge-Agent — A 股真实打分 × CGIR 可控荐股 × 自进化因子工作台")

    with st.sidebar:
        st.header("行情与模型配置")
        default_data = (
            "data/processed/ashare_top500.npz"
            if Path("data/processed/ashare_top500.npz").exists()
            else "data/raw/a_share_daily.db"
        )
        data_path = st.text_input("行情快照路径 (.npz / .db)", value=default_data)
        panel = load_market_panel(data_path)
        st.caption(f"已加载 {panel.n_stocks} 只 A 股 · {panel.n_days} 交易日 ({panel.dates[0]} ~ {panel.dates[-1]})")

        as_of_global = st.selectbox(
            "全局时光机截至日期（物理截断零前视）",
            list(panel.dates[::-1]),
            index=min(15, panel.n_days - 1),
        )
        reveal_h = st.selectbox("时光机未来揭晓交易日（0=不剧透）", [0, 5, 10, 20], index=2)

        st.divider()
        st.subheader("本地大模型连接（可选）")
        use_llm = st.checkbox("启用本地 Qwen3.5-4B / OpenAI API 对话", value=False)
        llm_base = st.text_input("Base URL", value=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
        llm_model = st.text_input("Model ID", value=os.getenv("ALPHAFORGE_MODEL", "Qwen/Qwen3.5-4B"))
        llm_key = st.text_input("API Key", value=os.getenv("OPENAI_API_KEY", "EMPTY"), type="password")

        st.divider()
        skill_path = Path("runs/alphaforge_qwen35_4b/skill_memory.json")
        skills = SkillMemory.load(skill_path) if skill_path.exists() else SkillMemory()
        st.caption(f"SkillMemory 版本: v{skills.version}（{len(skills.skills)} 条技能）")

    store = AlphaStore("runs/cockpit_ledger.db")
    backend = _optional_llm_backend(llm_base, llm_key, llm_model) if use_llm else None

    if "cgir_anchor" not in st.session_state:
        st.session_state["cgir_anchor"] = ""
    if "cgir_dim" not in st.session_state:
        st.session_state["cgir_dim"] = "auto"

    tab_linked, tab_forge, tab_bench = st.tabs(
        [
            "🎯 左查股 · 右推荐（左右联动 + 话术框 + 反事实重算）",
            "⚗️ 离线因子工厂 & 秩空间残差 w-Sweep",
            "🧠 Skill Memory · 6 路召回对照 & 4B 后训练基准",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Left-Right Linked Stock Scorer <-> Active CGIR Recommender
    # ------------------------------------------------------------------
    with tab_linked:
        left_col, right_col = st.columns([1.05, 1.15], gap="large")

        with left_col:
            st.subheader("🔍 左侧：个股提问与真实打分系统")
            stock_query = st.text_input("输入股票代码或中文名（如 000001.SZ / 平安银行 / 600519.SH）", value="000001.SZ")
            ask_q = st.text_input("向本地模型追问（可选）", value=f"{stock_query} 在 {as_of_global} 打几分？有哪些加减分因子？")

            try:
                card = score_stock(
                    panel,
                    stock_query,
                    pool=store.get_pool_factors() or None,
                    as_of_date=as_of_global,
                    reveal_horizon=reveal_h,
                )
            except Exception as exc:
                st.error(f"未找到标的或计算失败：{exc}")
                card = None

            if card is not None:
                lo, hi = card.score_band
                k1, k2, k3 = st.columns(3)
                k1.metric(f"{card.name} ({card.ts_code})", f"{card.score:.1f} / 100", delta=f"区间 {lo}~{hi}")
                k2.metric("全市场分位", f"Top {100.0 - card.market_percentile:.1f}%")
                k3.metric(f"{card.industry}", f"第 {card.industry_rank} / {card.industry_total} 名")

                if card.risk_flags:
                    st.warning(f"⚠️ A 股风控标志：`{', '.join(card.risk_flags)}`")

                weak_dim = min(card.contributions, key=lambda c: c.signed_points).category if card.contributions else "volatility"
                if st.button(
                    f"➡️ 以「{card.name}」为锚点，右侧启动 CGIR 互补推荐（定向增强短板：{weak_dim}）",
                    type="primary",
                    use_container_width=True,
                ):
                    st.session_state["cgir_anchor"] = card.ts_code
                    st.session_state["cgir_dim"] = weak_dim

                if card.time_machine is not None:
                    tm = card.time_machine
                    st.info(
                        f"🕒 时光机 {tm.horizon_days} 日揭晓（{tm.entry_date}→{tm.exit_date}）："
                        f"个股 **{tm.stock_return * 100:+.2f}%** ｜ 相对市场超额 **{tm.excess_vs_market * 100:+.2f}%**"
                    )

                # Factor attribution bar chart
                cdf = pd.DataFrame(
                    [
                        {
                            "因子": c.name,
                            "类别": c.category,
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
                fig_bar.update_layout(title="逐因子得分贡献（相对中性 50 分）", height=260, margin=dict(l=10, r=10, t=35, b=10))
                st.plotly_chart(fig_bar, use_container_width=True)

                # K-line strictly truncated to as_of_global
                s_idx = panel.symbol_index(card.ts_code)
                d_idx = panel.date_index(as_of_global)
                s0 = max(0, d_idx - 55)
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
                fig_k.update_layout(
                    title=f"{card.name} 近 55 日 K 线（截至 {as_of_global}，零前视）",
                    height=260,
                    xaxis_rangeslider_visible=False,
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig_k, use_container_width=True)

                if backend is not None and st.button("🤖 用本地模型生成个股深度解读"):
                    agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of_global)
                    ep = agent.run_episode(ask_q, backend, task_type="ask_stock", use_skills=True)
                    st.write(ep.final_answer)

        with right_col:
            st.subheader("🎯 右侧：6 路动态召回主动荐股 & 推荐话术框")
            r1, r2, r3 = st.columns(3)
            style = r1.selectbox(
                "推荐风格",
                ["defensive_value", "balanced", "short_reversal", "low_vol", "momentum"],
                index=0,
            )
            top_k = r2.slider("Top-K", 3, 8, 5)
            crowd_alpha = r3.slider("交易拥挤度惩罚", 0.0, 0.4, 0.15, 0.05)

            r4, r5, r6 = st.columns([1.4, 1.2, 1.0])
            anchor_in = r4.text_input("CGIR 锚点股（留空=纯风格主动推荐）", value=st.session_state["cgir_anchor"])
            dim_opts = ["auto", "volatility", "value", "liquidity", "price_volume", "reversal"]
            dim_idx = dim_opts.index(st.session_state["cgir_dim"]) if st.session_state["cgir_dim"] in dim_opts else 0
            improve_dim_in = r5.selectbox("CGIR 定向增强维", dim_opts, index=dim_idx)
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
                pool=store.get_pool_factors() or None,
                as_of_date=as_of_global,
                preference=pref,
                reveal_horizon=reveal_h,
            )
            rec_dict = rec.to_dict()

            # Grounded Recommendation Pitch Box (Evidence-ID hydrated, zero hallucination)
            pitch_text = render_grounded_pitch(rec_dict)
            if backend is not None and st.button("🤖 由本地 Qwen3.5-4B 生成话术"):
                agent = AlphaForgeAgent(panel, store=store, skill_memory=skills, default_as_of_date=as_of_global)
                q_rec = f"截至 {as_of_global}，按 {style} 风格推荐 {top_k} 只 A 股并输出推荐话术"
                ep = agent.run_episode(q_rec, backend, task_type="recommend_stocks", use_skills=True)
                if ep.final_answer:
                    pitch_text = ep.final_answer

            st.markdown("#### 💬 AI 主动推荐话术框（证据 ID 确定性填数 · 零数字幻觉）")
            st.text_area("可直接复制或用于客户/复盘汇报", value=pitch_text, height=200)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("可交易池", f"{rec.universe_size} 只")
            m2.metric("覆盖行业", f"{rec.industry_diversity} / {len(rec.recommendations)}")
            m3.metric("组合平均相关性", f"{rec.avg_pairwise_corr:.3f}")
            if rec.portfolio_excess_return is not None:
                m4.metric(
                    f"时光机 {reveal_h} 日超额",
                    f"{rec.portfolio_excess_return * 100:+.2f}%",
                    delta=f"NDCG@{top_k}={rec.ndcg_at_k:.3f}",
                )
            else:
                m4.metric("动态召回池", f"Top-{rec.recall_pool_size}")

            if rec_dict["recommendations"]:
                st.dataframe(pd.DataFrame(rec_dict["recommendations"]), use_container_width=True, height=215)

            with st.expander("📊 6 路动态配额与通道独有贡献审计表", expanded=False):
                st.dataframe(pd.DataFrame(rec_dict["channel_audits"]), use_container_width=True)

            # 3 Real Recomputed Counterfactual Buttons!
            st.markdown("#### 🔁 真实重算反事实解释（Counterfactual Lab）")
            cf_col1, cf_col2, cf_col3 = st.columns([1.0, 1.3, 1.1])
            other_sym = cf_col2.text_input("对比未入选标的", value="600519.SH", label_visibility="collapsed")

            if cf_col1.button("❓ 为什么推第 1 名？", use_container_width=True):
                if rec.recommendations:
                    top1 = rec.recommendations[0]
                    st.success(
                        f"**第 1 名 {top1.name}（{top1.ts_code}，{top1.industry}）入选根因**：\n"
                        f"- 真实量化分 **{top1.raw_score:.1f}**（拥挤度惩罚后 **{top1.debiased_score:.1f}**）\n"
                        f"- 命中召回通道：`{', '.join(top1.recall_channels)}`\n"
                        f"- 核心领先因子：`{'、'.join(top1.top_reasons)}`"
                        + (f"\n- CGIR 相对锚点 {rec.anchor_symbol} 在 `{rec.improve_dim}` 维度提升 **{top1.cgir_gain:+.1f}%**" if top1.cgir_gain is not None else "")
                    )
            if cf_col2.button("🚫 为什么不推这只股？", use_container_width=True):
                try:
                    cf_not = explain_why_not_recommended(panel, rec, other_sym)
                    st.warning(cf_not["summary"])
                except Exception as exc:
                    st.error(str(exc))
            if cf_col3.button("⚖️ 更看重低波动呢？", use_container_width=True):
                cf_rw = counterfactual_reweight(panel, rec, new_style="low_vol", pool=store.get_pool_factors() or None)
                st.info(cf_rw["summary"])

    # ------------------------------------------------------------------
    # Tab 2: Factor Forge & Residual Repair w-Sweep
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
                fig_eq.update_layout(title="回测累计净值曲线", height=340)
                st.plotly_chart(fig_eq, use_container_width=True)
            except Exception as exc:
                st.error(f"安全检查拦截或回测失败：{exc}")

        st.divider()
        peer_in = st.text_input("冲突库内因子公式 (Peer)", value="rank(-ts_delta(close, 5) / delay(close, 5))")
        if st.button("🔧 扫描秩空间残差对冲权重 w ∈ {0.2, 0.35, 0.5, 0.65, 0.8}"):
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
    # Tab 3: Skill Memory, 6-Way Retrieval Benchmark, & 4B RL Report
    # ------------------------------------------------------------------
    with tab_bench:
        st.subheader("可进化 Skill Memory（Context-as-Code）")
        for s in skills.skills.values():
            with st.expander(f"[{s.task_type}] {s.skill_id} — {s.title} (可靠度 {s.reliability:.2f})"):
                st.markdown(f"**触发场景**：{s.trigger}\n\n**执行规范**：{s.guidance}")
                if s.example_dsl:
                    st.code(s.example_dsl)

        six_path = Path("runs/retrieval_6way_benchmark.json")
        if six_path.exists():
            st.subheader("6 组召回架构对照（全市场直接遍历 vs 6 路动态配额 + CGIR + MMR）")
            six_rep = json.loads(six_path.read_text(encoding="utf-8"))
            st.dataframe(pd.DataFrame(six_rep.get("rows", [])), use_container_width=True)

        bench_path = Path("runs/alphaforge_qwen35_4b/benchmark_report.json")
        if bench_path.exists():
            st.subheader("Qwen3.5-4B 后训练工程对比表（严格样本外 OOS）")
            rep = json.loads(bench_path.read_text(encoding="utf-8"))
            rows = [{k: v for k, v in b.items() if k != "sample_outputs"} for b in rep.get("benchmarks", [])]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)


if __name__ == "__main__":
    main()
