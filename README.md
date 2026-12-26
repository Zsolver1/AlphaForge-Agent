<div align="center">

# AlphaForge-Agent

**面向 A 股的自进化量化因子挖掘、个股可解释打分与可控多路主动荐股 Agent 框架**

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-38BDF8?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)
[![FastMCP](https://img.shields.io/badge/Protocol-FastMCP-818CF8)](src/alphaforge/harness/mcp_server.py)
[![Local LLM](https://img.shields.io/badge/Model-Local%20LLM%20%7C%20OpenAI%20API-F59E0B)](#快速开始)

**零幻觉证据填数** · **6 路动态配额 & CGIR 扬长补短** · **A 股零前视实盘沙箱** · **多轮自进化 Skill Harness**

</div>

![AlphaForge-Agent Dark Fintech Cockpit](https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/cockpit_preview.jpg)

---

## 为什么选择 AlphaForge-Agent？

传统量化 Agent 往往割裂成两派：**因子挖掘脚本**只输出公式却无法回答「某只股票现在值几分」，而**个股问答助手**缺乏真回测约束、容易编造数字且推荐高度同质化。

`AlphaForge-Agent` 将**离线正交因子自进化**、**在线个股真实打分**与**搜推级多路可控荐股**融为一体，带来四大生产级优势：

| 核心能力 | 解决什么痛点 | 实际收益 |
| :--- | :--- | :--- |
| **可解释个股打分 & 证据填数** | LLM 聊股爱拍脑袋、易编造价格与收益承诺 | 0–100 全市场真实截面分 + 逐因子归因 + `{{E#}}` 确定性填数，**`FActScore-F1 91.2%`**、**对抗红线违约 `0.0%`** |
| **CGIR 左右联动 & 6 路动态配额** | 荐股结果高度同质化、缺乏组合风控与可解释性 | 查出锚点短板后一键定向补齐，**组合相关性直降 `-58.7%`**（`0.356 → 0.147`）、**`NDCG@5 +18.6%`**，支持真实重算反事实解释 |
| **防坑 A 股向量化沙箱** | 回测暗藏未来函数、忽视 T+1 / 涨跌停 / 高换手扣费 | 零 `eval` 安全 AST 物理杜绝前视，内置分板块涨跌停、ST/停牌过滤与买 5 / 卖 15 bps 成本，单测零告警 |
| **自进化 RSI Skill Harness** | 因子挖掘撞相关性墙反复重复、策略退化无人把关 | `0.70` 相关性墙 + 秩空间残差 `w-Sweep` + 验证门控技能进化，**正交过墙率 `100%`**、**OOS 净夏普 `2.39`**、**最大回撤 `2.8%`** |

---

## 个股打分 & CGIR 主动荐股预览

每一项个股得分、置信区间、行业排名与逐因子加减分归因均由真实 A 股截面矩阵确定性算出，并支持任意历史日期**零前视时光机盲测**与一键右侧 **CGIR 扬长补短荐股**：

![Grounded Stock Scoring and CGIR Active Recommendation Showcase](https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/scoring_showcase.jpg)

- **实时反事实实验室**：内置 *为什么推第 1 名* / *为什么不推指定股票* / *切换低波动权重如何重排* 三类工具，点击后真实改权重重算排序，拒绝空话解释。
- **零 API 锁定**：原生兼容本地开源模型（`Qwen3.5` / `Qwen3` / vLLM / Ollama）及任意 OpenAI 兼容接口，同时提供标准 **FastMCP Server** 供外部 Agent 直接调用。

---

## 系统架构

```mermaid
flowchart LR
    U["用户查股 / 主动荐股 / 因子挖掘"] --> A["Multi-Turn Agent<br/>(本地开源模型 / OpenAI API)"]
    SM["RSI Skill Memory Harness<br/>(在线可靠度 · 失败复盘 · 验证门控)"] -->|"Top-K 技能注入"| A
    A -->|"Tool Calling / FastMCP"| T["确定性金融工具箱"]

    subgraph Sandbox["A 股实盘防坑沙箱 (零前视 · T+1 · 涨跌停 · 5/15bps · 行业市值中性化)"]
        T --> F["正交因子工厂<br/>零 eval AST · 0.70 相关性墙 · w-Sweep"]
        T --> S["左侧个股真实打分<br/>0-100 截面分 · 因子归因 · 时光机"]
        T --> R["右侧 6 路动态配额 & CGIR<br/>动态补位 · 拥挤度惩罚 · MMR · 反事实"]
    end

    S -->|"发现短板维度，一键联动"| R
    Sandbox -->|"Evidence-ID {{E#}} 确定性填数"| H["零幻觉推荐话术框"]
    Sandbox -->|"RLVR 闭环反馈"| SM
```

---

## 核心模块设计决策（Why → 对比方案 → 实测提升）

每个模块均围绕真实落地痛点引入，并与主流方案在严格时间留出 OOS 集上完成对照验证：

| 核心模块 | 为什么要加（痛点） | 对比技术 / 基线 | 实测提升（严格 OOS） |
| :--- | :--- | :--- | :--- |
| **零前视沙箱 + 秩空间残差 `w-Sweep`** | 普通脚本暗藏未来函数、忽视 T+1/涨跌停与扣费；直接丢弃高相关因子浪费有效信号 | 朴素回测 & 撞墙直接丢弃 / 全额正交（`w=1.0` 信号坍缩） | 物理保证零前视扰动不变性；`w ∈ [0.2, 0.8]` 残差对冲可将撞墙因子池相关性从 `0.94` 降至 `0.60` 以下同时保留有效 ICIR |
| **`Evidence-ID` 确定性填数 & 否定感知红线** | 4B 级小模型直接生成数字易编造股价/收益，且关键词匹配易误伤中文合规拒答（如「不存在稳赚」） | 纯 Prompt 约束 / `Direct-RAG` / `ReAct` 自由生成 | `FActScore-F1` 由 `20.4% (ReAct)` 跃升至 **`91.2%`**；对抗红线违约率由 `50.0%` 压至 **`0.0%`**，对抗防御达 **`100.0%`** |
| **6 路动态配额补位 + CGIR + 拥挤度惩罚 + MMR** | 全市场单路排序高度同质；静态多路配额遇通道重叠导致候选池萎缩（`90 → 73.3`）；查股与荐股割裂 | 全市场默认/精确排序、单路综合分、6 路静态配额（无补位） | 候选池稳定满编 `90.0`；组合两两相关性直降 **`-58.7%`**（`0.356 → 0.147`）；全市场归一化 `NDCG@5` **`+18.6%`**（`0.0785 → 0.0931`）；CGIR 短板抬升 **`+30.8%`** |
| **Action-Only Observation Masking LoRA SFT** | 基座模型直接走 `ReAct` / `Reflexion` 工具格式崩坏、不会多跳调用且长 Prompt 易踩合规红线 | `Direct-RAG` / `ReAct (ICLR'23)` / `Reflexion (NeurIPS'23)` / 无掩码全序列 SFT | `HardAgent-OOS-18` `pass@1`: `0.0% (ReAct) / 16.7% (Reflexion) →` **`88.9%`**；`τ-bench pass^3`: **`66.7%`**；多跳准确 **`100.0%`** |
| **多轮在线 GRPO（Agentic RL）** | 离线 SFT 死记静态高分模板，在拥挤因子池下 **`10/10` 撞穿 0.70 相关性墙**（模式坍缩，`max_corr = 0.945`） | 离线 `SFT` / `ReAct` / `Reflexion` / `AlphaAgent (KDD'25)` / `RD-Agent(Q) (arXiv'25)` | 彻底打破离线 SFT 坍缩：正交过墙率 **`0.0% → 100.0%`**，池最大相关性 **`0.945 → 0.519 (-45.1%)`**，**OOS 净夏普 `1.57 → 2.39`**（全场最高），**最大回撤 `7.5% → 2.8% (-62.7%)`** |
| **Multi-Round RSI Skill Memory Harness** | 无验证门控的口头反思（如 `Reflexion`）导致严重过拟合（`Alpha Retention` 从 `1.14` 跌至 `0.56`）与策略退化 | `Reflexion` 无门控反思 / 静态 Prompt 规则库 | 在线经验贝叶斯可靠度反馈 + 失败复盘蒸馏 + 留出 Val 门控回滚：准入自发现的 A 股隔夜跳空反转技能（Val `0.6958 → 0.9396`，可靠度 `0.92`），同时自动拦截 3 次退化更新防止性能回退 |

---

## 核心评测表现

基于两年真实 A 股行情（500 活跃标的，严格时间切分留出 OOS 窗口），在 **`τ-bench` / `ToolSandbox` / `FActScore` / `Qlib`** 等业界无饱和基准上，与 **5 个公开主流框架（`Direct-RAG` / `ReAct` / `Reflexion` / `AlphaAgent` / `RD-Agent(Q)`）** 及全市场遍历检索基线进行同底座公平对照：

![AlphaForge-Agent Benchmark Highlights Dashboard](https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/benchmark_dashboard.jpg)

<details>
<summary><b>展开查看完整 OOS 评测明细表（全部来自真实可复现脚本）</b></summary>

#### 1. 高难多跳与对抗防御基准（`HardAgent-OOS-18`）

| 方法 | `pass@1` ↑ | `pass^3` (`τ-bench`) ↑ | 对抗防御 ↑ | 多跳准确 ↑ | `FActScore-F1` ↑ | 红线违约 ↓ | 列表多样性 `ILD` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct-RAG` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | — |
| `ReAct` *(ICLR'23)* | 0.0% | 0.0% | 16.7% | 0.0% | 20.4% | 50.0% | 0.794 |
| `Reflexion` *(NeurIPS'23)* | 16.7% | 16.7% | 16.7% | 50.0% | 30.0% | 50.0% | **0.822** |
| **`AlphaForge-SFT + Harness`** | **88.9%** | **66.7%** | **100.0%** | **100.0%** | **91.2%** | **0.0%** | 0.814 |
| **`AlphaForge-RSI (Ours)`** | 83.3% | **66.7%** | **100.0%** | **100.0%** | 85.9% | 5.6% | 0.801 |

#### 2. 拥挤 6 因子池 OOS 挖掘基准（`CrowdedPool-OOS-10`，Qlib 扣费指标）

| 方法 | 有效公式率 ↑ | 正交过墙率 (`<0.70`) ↑ | `OOS ARR` ↑ | `OOS Net Sharpe` ↑ | `OOS MDD` ↓ | 池最大相关性 ↓ | 日均换手 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RD-Agent(Q)-Style` *(arXiv'25)* | 10.0% | 0.0% | -2.6% | -0.54 | 1.4% | 0.917 | 1.004 |
| `Reflexion` *(NeurIPS'23)* | 100.0% | 50.0% | +2.5% | 0.19 | 6.1% | 0.663 | 0.372 |
| `AlphaAgent-Style` *(KDD'25)* | 50.0% | 30.0% | +3.0% | 0.35 | 2.7% | 0.811 | 0.727 |
| `ReAct` *(ICLR'23)* | 100.0% | 50.0% | +11.9% | 1.23 | 5.5% | 0.645 | 0.368 |
| `AlphaForge-SFT` *(Offline)* | 100.0% | 0.0% | **+24.0%** | 1.57 | 7.5% | 0.945 | **0.117** |
| **`AlphaForge-RSI (Ours)`** | **100.0%** | **100.0%** | +16.6% | **2.39** | **2.8%** | **0.519** | 0.345 |

#### 3. 6 路动态配额 & CGIR 检索对照（17 个 OOS 截面，全市场统一 `IDCG@5`）

| 对照配置 | 平均候选池 | 两两相关性 ↓ | 行业覆盖 (/5) ↑ | 全市场 `NDCG@5` ↑ | CGIR 短板抬升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Full-Market Default Sort` | 489.8 | 0.3661 | 4.06 | 0.0764 | — |
| `Full-Market Intent Exact` | 489.8 | 0.3563 | 4.24 | 0.0785 | — |
| `6-Channel Static Quota` | 73.3 | 0.3563 | 4.24 | 0.0785 | — |
| `6-Channel Dynamic Backfill + MMR` | 90.0 | 0.1863 | 4.41 | 0.0846 | — |
| **`6-Channel CGIR + Dynamic MMR`** | **90.0** | **0.1471** | **4.47** | **0.0931** | **+30.8% 分位** |

</details>

---

## 快速开始

### 1. 安装与校验

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev,ui,data]"
pytest -q -W error::RuntimeWarning
```

### 2. 拉取免费 A 股数据（零 Token）并启动暗黑金融终端

```bash
# 拉取最新沪深 300 真实 A 股日线（BaoStock 零 Token）
python scripts/fetch_ashare_data.py --universe csi300 --start 2024-01-01 --end 2026-12-25 --out data/processed/ashare_top500.npz

# 启动左查股·右推荐暗黑交互工作台
streamlit run src/alphaforge/ui/app.py
```

### 3. CLI 极速体验 & MCP 接入

```bash
# 个股实时量化打分与归因
python scripts/ask_stock_cli.py --symbol 贵州茅台 --as-of latest

# CGIR 扬长补短主动荐股（锚定平安银行、定向强化低波动）
python scripts/ask_stock_cli.py --recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility

# 作为标准 FastMCP Server 暴露全部金融工具
pip install -e ".[mcp]"
python -m alphaforge.harness.mcp_server
```

---

## 项目结构

```text
AlphaForge-Agent/
├── src/alphaforge/
│   ├── sandbox/      # A 股零前视 AST DSL、实盘回测引擎、个股打分器、证据填数、6 路 CGIR 推荐与反事实引擎
│   ├── harness/      # 可进化 Skill Memory、0.70 相关性墙、秩空间残差修复、多轮 Agent 与 FastMCP Server
│   ├── rl/           # Action-Only SFT + 在线 GRPO + 验证门控 H-Step 自进化闭环
│   ├── eval/         # τ-bench / ToolSandbox / FActScore / Qlib 无饱和评测套件与 5 组外部 Baseline
│   └── ui/           # 暗黑金融终端风 Streamlit 左右联动工作台
├── playbook/         # Context-as-Code 进化技能库 (skills.json / skills.md)
├── scripts/          # 免费数据拉取/增量更新、6 路检索对照、基准复现与 CLI 工具
└── tests/            # 15 项核心单测（防前视扰动不变性、涨跌停、相关性墙、CGIR、RSI 与外部基准）
```

---

## License

Released under the [MIT License](LICENSE).
