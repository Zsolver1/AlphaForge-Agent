# AlphaForge-Agent

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**一个面向 A 股因子挖掘与回测的自进化 Agent 工程框架（Pre-Execution Safety Gate × Dual-Lane Explore/Repair Harness × Multi-Turn Agentic RL）。**

支持 **纯本地开源模型（vLLM / Ollama，¥0 API 成本）** 与 **任意 OpenAI 兼容 API**，基于免费开源 A 股行情数据（`BaoStock / AKShare`，沪深 300 & 中证 500）提供开箱即用的向量化回测、执行前安全与去重门控、残差正交修复、多轮 SFT/GRPO 后训练与交互式 Web 看板。

---

## 为什么做 AlphaForge-Agent？

现有的开源量化 / 因子挖掘 Agent 在工程落地中普遍存在三个痛点：

1. **回测易造假、难防前视偏差**：直接让 LLM 写自由 Python 脚本，很容易混入未来函数（如 `shift(-1)`）、忽略 A 股 **T+1 / 涨跌停一字板 / ST 与停牌 / 真实交易成本**，纸面收益好看但无法实盘落地。
2. **高分因子大量撞相关性墙被白白丢弃**：实证中多数高质量候选因子死于与现有因子池高度相关（相关性坍缩）或同族重复，传统流水线既浪费回测算力，又直接把高分撞墙因子当废品扔掉。
3. **纯 Prompt 驱动难以持续进化**：冻结模型反复在上下文里堆失败记录，容易上下文膨胀与策略漂移；而单轮直接上 RL 又面临大量零方差废组与格式崩坏。

`AlphaForge-Agent` 将 **执行前安全门控、确定性修复工具链、多轮 Agentic RL 后训练** 整合进一套轻量、模块化的工程底座：

```mermaid
flowchart LR
    A["Multi-Turn Research Agent<br/>(Local vLLM / OpenAI API)"] -->|"DSL / Tool Call"| B["<2ms Pre-Execution Gate<br/>AST 防前视 + 共形克隆拦截"]
    B -->|"拦截 + Stop-and-Resume<br/>携带冲突 Peer 自动转修复"| A
    B -->|"放行"| C["A股向量化回测沙箱<br/>CSI300/500 · T+1 · 涨跌停 · 中性化"]
    C -->|"6态诊断反馈 + 血缘账本"| D["Dual-Lane Harness<br/>Explore 新逻辑 / Rank残差 Repair"]
    D -->|"多轮轨迹 + 可验证奖励"| E["Self-Evolving Post-Training<br/>Observation-Masked SFT + GRPO<br/>+ 记忆与门控阈值迭代"]
    E -->|"更新策略权重 & 门控记忆"| A
```

---

## 核心模块一览

| 模块 | 路径 | 核心能力 |
| :--- | :--- | :--- |
| **A 股防坑回测沙箱** | `src/alphaforge/sandbox/` | 免费拉取 `CSI 300 / CSI 500` 日频数据（SHA-256 锁定快照）；安全 AST 因子 DSL 解析器（禁止 `eval`）；向量化回测（T+1、涨跌停掩码、ST/停牌剔除、15 bps 成本、申万行业+市值中性化）；同时输出纯因子 `RankIC / ICIR` 与 A 股可执行 `Top-K Long-Only` 超额收益。 |
| **执行前 `< 2 ms` 安全与去重门控** | `src/alphaforge/gate/` | **硬静态门控**（0 容忍拦截前视/非法算子/AST 深度越界）+ **纯 CPU 统计门控**（BM25 + N-gram TF-IDF 检索历史血缘账本 + 算子共现风险 + Split Conformal 校准将正常误拦控制在 `<= 5%`）；触发拦截后执行 **Stop-and-Resume**，挂起原假设并注入冲突因子自动路由至修复通道。 |
| **双通道 Agent Harness 与血缘账本** | `src/alphaforge/harness/` | 5 个确定性研究工具（`inspect_pool` / `backtest_dsl` / `check_corr_wall` / `residual_repair` / `commit_factor`）；6 态诊断漏斗；前置本地相关性墙（`0.70`）+ Peer 墙继承（`0.90`）+ Epoch 失效；**秩空间部分残差对冲修复（$w$-sweep）**；SQLite + SHA-256 血缘 DAG。 |
| **Agentic RL 与 Harness 自进化** | `src/alphaforge/rl/` | 面向本地开源模型（如 `Qwen3-4B / 8B`）的多轮交错后训练流水线：去伪命中示范提纯 $\rightarrow$ **Action-Only Observation Masking LoRA SFT** $\rightarrow$ **多轮在线 GRPO**（Dynamic Sampling + Clip-Higher + 动作级 `logits_to_keep` + 单卡 `disable_adapter()` 零额外显存算 ref）$\rightarrow$ 失败轨迹回流更新门控记忆与阈值。 |
| **交互式 Web 看板** | `src/alphaforge/ui/` | Streamlit 实时看板：查看多轮工具调用轨迹、`< 2 ms` 门控拦截日志、6 态诊断漏斗、因子血缘 DAG、残差对冲 $w$-sweep 曲线与样本外超额净值。 |

---

## 项目目录结构

```text
AlphaForge-Agent/
├── src/alphaforge/
│   ├── sandbox/          # A股数据拉取与快照、DSL AST 解析器、向量化回测与合规检查
│   ├── gate/             # 硬安全静态检查 + <2ms 共形去重门控 + Stop-and-Resume
│   ├── harness/          # 多轮工具调用 Agent、6态漏斗、相关性墙、残差修复与 SQLite 账本
│   ├── rl/               # Observation-Masked SFT、多轮在线 GRPO 与 Harness 迭代脚本
│   └── ui/               # Streamlit 交互式诊断与回测看板
├── configs/              # 数据切分、回测约束、模型与训练配置
├── scripts/              # 一键拉数、跑基准、启动看板与训练入口
├── tests/                # 单元测试（防前视、T+1/涨跌停、共形校准、Token 掩码对齐）
└── .github/workflows/    # GitHub Actions 自动化测试与代码检查
```

---

## 快速开始（Quick Start）

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev]"
pytest
```

> 更多模块（A 股数据拉取、本地回测引擎、门控、Agent 与 RL 管线）正按下方路线图逐步合入。

---

## 开发路线图（Roadmap）

- [x] **Milestone 0**：仓库脚手架、工程规范与 GitHub Actions CI
- [ ] **Milestone 1 — A 股向量化回测沙箱 (`sandbox/`)**：`BaoStock/AKShare` 数据构建器（`CSI 300 + CSI 500`，严格 `IS / Val / OOS` 切分）、安全 DSL 算子引擎、T+1/涨跌停/成本/中性化向量化回测器与防前视单测
- [ ] **Milestone 2 — 双通道 Harness 与血缘账本 (`harness/`)**：SQLite 血缘账本、相关性墙与 Peer 继承、秩空间残差 $w$-sweep 修复工具、多轮 Tool-Calling Agent（兼容本地 vLLM 与 OpenAI API）
- [ ] **Milestone 3 — `< 2 ms` 执行前门控 (`gate/`)**：AST 静态拦截 + BM25/TF-IDF 混合检索 + Split Conformal 校准 + Stop-and-Resume 挂起续办
- [ ] **Milestone 4 — 交互式 Web 看板 (`ui/`)**：实时追踪多轮推理轨迹、门控拦截、血缘图与样本外超额净值
- [ ] **Milestone 5 — 自进化后训练 (`rl/`) 与工程基准报告**：Action-Only SFT + 多轮在线 GRPO + 门控记忆回流，发布完整工程对比表（`Base` vs `+Harness & Gate` vs `+Agentic RL`）

---

## License

[MIT License](LICENSE)
