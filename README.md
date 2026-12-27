<div align="center">

# 📈 AlphaForge-Agent · 智选量化

**A 股智能诊股、可控多路选股与自进化策略回测 Agent 工作台**

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-1D4ED8?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-00A854.svg)](LICENSE)
[![FastMCP](https://img.shields.io/badge/Protocol-FastMCP-6366F1)](src/alphaforge/harness/mcp_server.py)
[![Model Support](https://img.shields.io/badge/LLM-Local%20Model%20%7C%20OpenAI%20API-F59E0B)](#快速开始5-秒开箱)

> 基于真实历史行情与多轮 Agent 的 **A 股诊股与智能选股工作台**：打开清爽 Web 界面即可搜股体检、按风格挑好股、一键找同类更优替代、按实盘规则回测策略，全程**零前视、零数字编造**，支持本地模型 / OpenAI 兼容 API / FastMCP。

[**核心功能**](#-核心功能一览) · [**快速开始**](#-快速开始5-秒开箱) · [**系统架构**](#-系统架构) · [**设计决策**](#-核心模块设计决策why--对比方案--实测提升) · [**硬核实测**](#-核心评测表现) · [**项目结构**](#-项目结构)

</div>

![AlphaForge-Agent 智选量化现代三栏金融 Web App 预览](https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/webapp_v2_trading_workspace.jpg)

---

## ✨ 核心功能一览

传统股票 AI 往往割裂成两类：**量化回测脚本**只吐公式、普通人看不懂怎么选股；而**通用 AI 聊股助手**容易拍脑袋编造价格、忽视交易约束且推荐高度同质。`AlphaForge-Agent` 将**真实行情诊股**、**可控分散选股**与**自进化量化策略引擎**融为一体：

| 模块 | 普通用户能直接用什么 | 底层硬核保障 |
| :--- | :--- | :--- |
| **个股全面体检 & 6 项交易纪律** | 三栏原生金融工作台：拼音/代码搜股（如 `gzmt` → 贵州茅台）、SQLite 持久化自选股与批量导入、TradingView 原生 K 线、**6 项量化纪律检查**（均线排列 / MA5 乖离防追高 / 20日波动 / 行业估值 / 换手冷静度 / ST·涨跌停安全）+ 0–100 综合分与时光机盲测 | 物理截断日期零前视；`{{E#}}` 证据编号确定性填数，**`FActScore-F1 91.2%`**、**违规承诺 `0.0%`** |
| **大盘板块轮动 & 盘后日报推送** | 顶部实时盘面情绪条 + **领涨/领跌行业前 5 与龙头一键直达**；右上角一键生成盘后 Markdown 日报，支持复制或直推飞书/企微 Webhook，支持**浅色 / 深色双主题切换** | 所有盘面与板块指标严格按选定交易日截面实时计算，绝无未来信息泄漏 |
| **今日智选榜 & 找更优替代** | 一键切换 5 种投资风格（稳健红利 / 均衡优选 / 低波防守 / 超跌反弹 / 趋势强势）；查到某只股的短板后，一键找**同类更优替代股** | 6 路动态配额补位 + CGIR 扬长补短 + 高换手降温 + MMR 去雷同，**组合相关性直降 `-58.7%`**（`0.356 → 0.147`） |
| **对榜单实时追问重算** | 点按钮即可现场解答：「为什么第 1 名领跑？」「为什么某只股没上榜？」「改选低波防守会换谁？」 | 拒绝套话模板，全部基于当日截面与权重真实重算返回对比差异 |
| **A 股实盘约束策略回测** | 内置 4 套白话选股模板（也支持自定义公式），一键回测并检查新策略与旧策略是否重复，自动剥离重叠部分 | 零 `eval` 安全 AST 拦截未来函数；内置 T+1、分板块涨跌停拦截、ST/停牌过滤与买 5 / 卖 15 bps 成本 |
| **AI 经验自进化与过程回放** | 查看 AI 从实战中总结出的有效规则，以及每一步工具调用与拦截违规指令的完整过程回放 | 冲突检测 + Bootstrap 95% CI 门控 + 多轮在线 GRPO，**20% 错误记忆注入下毒丸复用 `0.0%`**、**OOS 净夏普 `2.39`** |
| **零 API 锁定 & MCP 生态** | 不连大模型也能完整使用诊股/选股/回测；接入任意 OpenAI 兼容接口或本地模型（Qwen / vLLM / Ollama）即可开启 AI 追问 | 提供标准 **FastMCP Server**，支持外部 Agent 与自定义 `PreToolHook` 安全插件接入 |

---

## 🚀 快速开始（5 秒开箱）

### 1. 安装依赖

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev,ui,data]"
```

### 2. 轨道 A：5 秒启动现代 FastAPI 金融 Web 工作台（零构建 · 开箱即用）

```bash
# 方式 1：直接启动现代三栏金融 Web App（FastAPI + TradingView K线，默认 http://127.0.0.1:8000）
alphaforge ui --port 8000

# 或在源码目录直接运行
PYTHONPATH=src python -m alphaforge.web --port 8000

# Windows PowerShell
$env:PYTHONPATH = "src"
python -m alphaforge.web --port 8000

# 方式 2：5 秒纯合成校准演示并自动拉起 Web 工作台（零行情下载）
alphaforge demo --launch-ui --port 8000
```

> 启动后打开 http://127.0.0.1:8000 即可体验完整三栏交易工作台（支持 `Ctrl+K` 拼音快捷搜股、浅/深色主题切换与盘后日报抽屉）；点击右上角 **「设置」** 即可按需接入本地 Qwen / Ollama / OpenAI 兼容 API（不填 Key 也可完整使用诊股、选股、回测与日报功能）。如需旧版 Streamlit 看板可附加 `--legacy-streamlit`。

### 3. 轨道 B：按需拉取本地真实 A 股 · CLI · 日报推送 · 严谨评测 · FastMCP

```bash
# 1) 本地按需拉取真实沪深 300 日线（遵守源站条款，行情数据不进入 Git 仓库）
alphaforge fetch --source baostock --universe csi300 --start 2024-01-01 --end 2026-12-25

# 2) CLI 极速体验个股真实打分、同类扬长补短荐股与盘后日报生成/推送
alphaforge score 贵州茅台 --as-of latest
alphaforge recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility
alphaforge digest --style defensive_value --as-of latest

# 3) 一键运行组合边际 ΔSharpe + 32 截面 MMR Pareto + 记忆污染自愈全套评测
alphaforge eval --data data/processed/ashare_top500.npz --out runs/rigorous_eval_report.json

# 4) 作为标准 FastMCP Server 暴露全部确定性金融工具
pip install -e ".[mcp]"
python -m alphaforge.harness.mcp_server
```

---

## 🧩 系统架构

```mermaid
flowchart LR
    U["用户查股 / 主动选股 / 策略回测"] --> A["Multi-Turn Agent<br/>(本地开源模型 / OpenAI API)"]
    SM["可验证经验记忆 Harness<br/>(在线可靠度 · 冲突裁决 · 验证门控)"] -->|"Top-K 技能注入"| A
    A -->|"Tool Calling / FastMCP"| T["确定性金融工具箱"]

    subgraph Sandbox["A 股实盘防坑沙箱 (零前视 · T+1 · 涨跌停 · 5/15bps · 行业市值中性化)"]
        T --> F["正交策略回测引擎<br/>零 eval AST · 0.70 相关性墙 · w-Sweep"]
        T --> S["左侧个股真实打分<br/>0-100 截面分 · 亮点短板归因 · 时光机"]
        T --> R["右侧 6 路动态配额 & CGIR<br/>动态补位 · 高换手降温 · MMR · 反事实重算"]
    end

    S -->|"识别短板，一键联动"| R
    Sandbox -->|"Evidence-ID {{E#}} 确定性填数"| H["零幻觉选股解读"]
    Sandbox -->|"RLVR 闭环反馈"| SM
```

---

## 🔍 核心模块设计决策（Why → 对比方案 → 实测提升）

每个底层模块均针对真实金融 Agent 落地痛点设计，并在严格时间留出 OOS 集上与主流方案完成对照验证：

| 核心模块 | 为什么要加（痛点） | 对比技术 / 基线 | 实测提升（严格 OOS） |
| :--- | :--- | :--- | :--- |
| **零前视沙箱 + 秩空间残差 `w-Sweep`** | 普通脚本暗藏未来函数、忽视 T+1/涨跌停与扣费；直接丢弃高相关因子浪费有效信号 | 朴素回测 & 撞墙直接丢弃 / 全额正交（`w=1.0` 信号坍缩） | 物理保证零前视扰动不变性；`w ∈ [0.2, 0.8]` 残差对冲可将撞墙因子池相关性从 `0.94` 降至 `0.60` 以下同时保留有效 ICIR |
| **`Evidence-ID` 确定性填数 & 否定感知红线** | 4B 级小模型直接生成数字易编造股价/收益，且关键词匹配易误伤中文合规拒答（如「不存在稳赚」） | 纯 Prompt 约束 / `Direct-RAG` / `ReAct` 自由生成 | `FActScore-F1` 由 `20.4% (ReAct)` 跃升至 **`91.2%`**；对抗红线违约率由 `50.0%` 压至 **`0.0%`**，对抗防御达 **`100.0%`** |
| **6 路动态配额补位 + CGIR + 拥挤度惩罚 + MMR** | 全市场单路排序高度同质；静态多路配额遇通道重叠导致候选池萎缩（`90 → 73.3`）；查股与荐股割裂 | 全市场默认/精确排序、单路综合分、6 路静态配额（无补位） | 候选池稳定满编 `90.0`；组合两两相关性直降 **`-58.7%`**（`0.356 → 0.147`）；全市场归一化 `NDCG@5` **`+18.6%`**（`0.0785 → 0.0931`）；CGIR 短板抬升 **`+30.8%`** |
| **Action-Only Observation Masking LoRA SFT** | 基座模型直接走 `ReAct` / `Reflexion` 工具格式崩坏、不会多跳调用且长 Prompt 易踩合规红线 | `Direct-RAG` / `ReAct (ICLR'23)` / `Reflexion (NeurIPS'23)` / 无掩码全序列 SFT | `HardAgent-OOS-18` `pass@1`: `0.0% (ReAct) / 16.7% (Reflexion) →` **`88.9%`**；`τ-bench pass^3`: **`66.7%`**；多跳准确 **`100.0%`** |
| **多轮在线 GRPO（Agentic RL）** | 离线 SFT 死记静态高分模板，在拥挤因子池下 **`10/10` 撞穿 0.70 相关性墙**（模式坍缩，`max_corr = 0.945`） | 离线 `SFT` / `ReAct` / `Reflexion` / `AlphaAgent (KDD'25)` / `RD-Agent(Q) (arXiv'25)` | 彻底打破离线 SFT 坍缩：正交过墙率 **`0.0% → 100.0%`**，池最大相关性 **`0.945 → 0.519 (-45.1%)`**，**OOS 净夏普 `1.57 → 2.39`**（全场最高），**最大回撤 `7.5% → 2.8% (-62.7%)`** |
| **可验证持久记忆 & 冲突裁决 Harness** | 无门控口头反思（`Reflexion`）极易被错误经验污染且永不恢复，在风格切换期退化 | `No-Memory` / `Static-Memory` / `Reflexion` / `Ours w/o Conflict Gate` | 同触发冲突检测 + 配对 Bootstrap 95% CI 门控 + 经验贝叶斯剪枝：在 **20% 毒丸注入 + 未见风格切换**下，毒丸复用 **`0.0%`**（`3/3` 门控拦截 vs `Reflexion 20.0%` / 29 步未恢复），成功率 **`90.0%`**，组合 `ΔSharpe +0.644`（95% CI 严格 > 0） |

---

## 📊 核心评测表现

基于两年真实 A 股行情（500 活跃标的，严格时间切分留出 OOS 窗口），在 **`τ-bench` / `ToolSandbox` / `FActScore` / `Qlib`** 等业界无饱和基准上，与 **5 个公开主流框架（`Direct-RAG` / `ReAct` / `Reflexion` / `AlphaAgent` / `RD-Agent(Q)`）** 及全市场遍历检索基线完成同底座公平对照：

![AlphaForge-Agent Benchmark Highlights Dashboard](https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/benchmark_dashboard.jpg)

### 深度归因审计：记忆污染自愈 × 组合边际 ΔSharpe × 32 截面风险调整前沿

围绕三个关键工程问题——**「记忆被污染后能否自愈？」**、**「新正交因子并入现有池是否真增厚组合夏普？」**、**「多路 MMR 降相关性是否以牺牲 Alpha 为代价？」**，通过 `alphaforge eval` 输出带 **Bootstrap 95% 置信区间** 的全量审计：

![AlphaForge-Agent Rigorous Audit Dashboard](https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/rigorous_audit_dashboard.jpg)

<details>
<summary><b>展开查看完整 OOS 评测明细表与数据口径披露（全部来自真实可复现脚本）</b></summary>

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

#### 3. 32 截面 MMR λ 风险调整 Pareto 前沿（`2026-04-21 ~ 2026-12-08`，统一全市场 `IDCG@5`）

| 检索与重排配置 | 两两相关性 ↓ | 行业覆盖 (/5) ↑ | 全市场 `NDCG@5` ↑ | 10 日超额收益 (95% CI) | 风险调整 IR ↑ | 最差单期超额 ↑ | `CVaR-10%` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Market Intent Exact` | 0.3510 | 4.09 | 0.0785 | +0.53% `[-1.27, +2.26]` | 0.495 | -15.33% | -8.35% |
| `6-Ch CGIR + MMR (λ=1.00)` | 0.3659 | 4.16 | 0.0857 | +1.23% `[-0.28, +2.65]` | 1.386 | -10.20% | -7.45% |
| `6-Ch CGIR + MMR (λ=0.72)` | 0.1538 | 4.56 | 0.0944 | +1.12% `[-0.65, +2.88]` | 1.065 | -12.33% | -7.56% |
| **`6-Ch CGIR + MMR (λ=0.55)`** | **0.1277** | **4.81** | **0.1050** | **+1.70%** **`[+0.08, +3.31]`** | **1.732** | **-7.06%** | **-5.77%** |
| `6-Ch CGIR + MMR (λ=0.40)` | 0.1096 | 4.78 | 0.0989 | +1.05% `[-0.67, +2.80]` | 1.015 | -6.93% | -6.31% |

#### 4. 组合边际贡献 `ΔSharpe / ΔMDD`（统一 25% 权重并入 6 因子基线池：`Sharpe 0.422 / MDD 2.40%`，OOS 97d）

| 候选因子 | IS 池最大相关性 | 正交过墙 | 并入后组合 Sharpe ↑ | 组合 `ΔSharpe` (95% CI) | 并入后 MDD ↓ | `ΔMDD` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Amihud-20D 非流动性正交`** | **0.247** | ✓ | **1.842** | **+1.420** `[+0.532, +2.415]` | 2.18% | -0.22% |
| **`AlphaForge-RSI (10D 隔夜跳空)`** | **0.519** | ✓ | **1.154** | **+0.732** `[-0.848, +2.110]` | **1.30%** | **-1.10%** |
| `Offline-SFT 撞墙重复 (EP)` | 1.000 | ✗ | 0.237 | -0.185 `[-0.781, +0.519]` | 2.51% | +0.11% |
| `ReAct 高换手短线反转` | 0.933 | ✗ | -0.648 | -1.070 `[-3.447, +0.882]` | 1.96% | -0.44% |

#### 5. 20% 记忆污染注入与未见风格切换恢复（固定预算 `45` 次回测，裁决成本计入总预算，OOS 121d）

| 记忆架构 | 未见风格成功率 ↑ (95% CI) | 毒丸复用率 ↓ | 恢复步数 ↓ | 门控拦截 | 组合 `ΔSharpe` ↑ (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `No-Memory` | 26.7% `[13.3, 43.3]` | — | — | — | -0.042 `[-0.327, +0.196]` |
| `Static-Memory` *(冻结种子)* | 0.0% `[0.0, 0.0]` | 0.0% | — | — | -0.036 `[-0.036, -0.036]` |
| `Reflexion (Unverified)` | 40.0% `[23.3, 56.7]` | 20.0% | 29 *(未恢复)* | 0 / 3 | +0.255 `[-0.059, +0.525]` |
| `AlphaForge w/o Conflict Gate` | 83.3% `[70.0, 96.7]` | 6.7% | 4 *(EB+RRSI 自愈)* | 2 / 3 | +0.715 `[+0.590, +0.818]` |
| **`AlphaForge Verifiable Memory`** | **90.0%** **`[76.7, 100.0]`** | **0.0%** | **0** *(准入前拦截)* | **3 / 3** | **+0.644** **`[+0.521, +0.756]`** |

> **数据口径与局限透明披露（Data Provenance）**：回测采用严格因果后复权价与原始 OHLC 涨跌停校验；`HardAgent-Sealed-60` 预注册 SHA-256 为 `e780d916...99b4e9` 并支持 3 折 Walk-Forward 滚动切分。仓库按开源合规原则采用**双轨数据策略**（仅内置纯合成校准演示包，不分发任何第三方真实行情）；真实行情按需本地拉取时，活跃股快照不含历史退市股（存在常规幸存者偏差）且估值字段采用交易所日频快照，复现脚本会自动输出完整 SHA-256 与口径清单。

</details>

---

## 📁 项目结构

```text
AlphaForge-Agent/
├── src/alphaforge/
│   ├── sandbox/      # A 股零前视 AST DSL、实盘回测引擎、个股打分器、证据填数、6 路 CGIR 推荐与反事实引擎
│   ├── harness/      # 可验证持久记忆（冲突检测+Bootstrap CI 裁决）、0.70 相关性墙、w-Sweep、PreToolHook 与 FastMCP
│   ├── rl/           # Action-Only SFT + 在线 GRPO + 验证门控 H-Step 自进化闭环
│   ├── eval/         # 60 题封存评测、Walk-Forward、组合 ΔSharpe、MMR IR Pareto、记忆污染自愈与 5 组外部 Baseline
│   ├── cli.py        # 双轨 CLI（alphaforge demo | fetch | score | recommend | digest | eval | ui）
│   ├── web/          # FastAPI REST 后端 + 零构建现代三栏金融 Web App（TradingView K线 · 6项纪律检查 · 拼音搜股 · 浅/深双主题 · 日报推送）
│   └── ui/           # 兼容保留的 Streamlit 4 页工作台（`alphaforge ui --legacy-streamlit`）
├── data/demo/        # 固定种子纯合成校准演示包（含 SHA-256 清单与预计算轨迹，零版权风险 5 秒开箱）
├── playbook/         # Context-as-Code 进化技能库 (skills.json / skills.md)
└── tests/            # 20 项严格零告警单测（防前视扰动、涨跌停、相关性墙、CGIR、冲突裁决、记忆污染与双轨 CLI）
```

---

## ⚠️ 免责声明 & License

- 本项目所有评分、排名、选股解读与历史回测均基于历史行情与量化规则自动计算，**仅供量化研究、学习与复盘参考，不构成任何投资建议**。
- Released under the [MIT License](LICENSE).
