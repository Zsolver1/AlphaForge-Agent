<div align="center">

# 📈 AlphaForge-Agent · 智选量化

### A 股智能诊股、可控多路选股与自进化策略回测工作台

<p>
  <a href="https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml"><img src="https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.9%2B-2563EB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-059669?style=flat-square" alt="License"></a>
  <a href="src/alphaforge/web/server.py"><img src="https://img.shields.io/badge/Web-FastAPI%20%2B%20Lightweight%20Charts-0EA5E9?style=flat-square" alt="Web"></a>
  <a href="src/alphaforge/harness/mcp_server.py"><img src="https://img.shields.io/badge/Protocol-FastMCP-6366F1?style=flat-square" alt="FastMCP"></a>
</p>

<p>
  <a href="#-核心能力">核心能力</a> &nbsp;·&nbsp;
  <a href="#-快速开始5-秒开箱">5 秒开箱</a> &nbsp;·&nbsp;
  <a href="#-系统架构">系统架构</a> &nbsp;·&nbsp;
  <a href="#-实测成绩">实测成绩</a> &nbsp;·&nbsp;
  <a href="#-项目结构">项目结构</a> &nbsp;·&nbsp;
  <a href="#-演进路线图">路线图</a>
</p>

> 基于物理零前视 A 股金融沙箱与多轮 Agent：**搜股体检 + 6 项量化纪律检查 + 同类更优替代选股 + 实盘约束策略回测 + 盘后日报推送**，全程不偷看未来、不编造数字，开箱即用。

<br/>

<img src="https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/webapp_v2_trading_workspace.jpg" alt="AlphaForge-Agent 现代三栏金融 Web 工作台" width="100%" />

<sub>现代三栏金融工作台（支持浅色 / 深色主题切换）：左栏拼音搜索与持久化自选 · 中栏 TradingView 原生 K 线与 6 项交易纪律 · 右栏智选榜与实时反事实问答</sub>

</div>

---

## ✨ 核心能力

<table>
  <tr>
    <td width="50%" valign="top">
      <h4>🔍 个股全面体检 &amp; 6 项交易纪律</h4>
      输入代码、中文名或拼音首字母（如 <code>gzmt</code> → 贵州茅台）秒查行情与原生日 K 线；自动输出 <b>0–100 综合分</b>、亮点/短板归因，以及 <b>6 项纪律检查</b>（均线排列、MA5 乖离防追高、20 日波动、行业估值位置、换手冷静度、ST/停牌/涨跌停安全）。
    </td>
    <td width="50%" valign="top">
      <h4>🎯 智选榜 &amp; 同类更优替代（CGIR）</h4>
      内置 5 种风格一键切换（稳健红利 / 均衡优选 / 低波防守 / 超跌反弹 / 趋势强势）；查出某只股的短板后，一键找<b>风格相近但补齐短板的替代股</b>，并经 MMR 去雷同避免同涨同跌。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>💬 常见疑问实时重算（拒绝空话）</h4>
      点击即可现场重算回答：<b>「为什么第 1 名领跑？」</b>、<b>「为什么某只股没上榜？」</b>、<b>「改选低波防守会换谁？」</b>，且不覆盖原始推荐证据；配合 <code>{{E#}}</code> 确定性回填，杜绝大模型编造价格。
    </td>
    <td width="50%" valign="top">
      <h4>⚙️ A 股实盘约束策略回测与去重</h4>
      内置 4 套白话模板并支持自定义公式；零 <code>eval</code> 安全 AST 物理禁止未来函数，内置 <b>T+1、分板块涨跌停拦截、买 5 / 卖 15 bps 成本与行业市值中性化</b>，并支持 0.70 相关性墙自动残差去重。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>📰 板块轮动复盘 &amp; 盘后日报推送</h4>
      顶部盘面条实时统计全市场涨跌家数与<b>领涨/领跌前 5 行业龙头</b>；右上角或 CLI（<code>alphaforge digest</code>）一键生成盘后 Markdown 日报，支持复制或推送至飞书 / 企业微信 Webhook。
    </td>
    <td width="50%" valign="top">
      <h4>🧠 可验证经验进化 &amp; 零 API 锁定</h4>
      不连大模型也能完整使用诊股、选股、回测与日报；接入本地开源模型（Qwen / Ollama / vLLM）或任意 OpenAI 兼容 API 即可对话追问，同时原生提供 <b>FastMCP Server</b> 供外部 Agent 调用。
    </td>
  </tr>
</table>

---

## 🚀 快速开始（5 秒开箱）

### 1. 安装并启动现代 Web 工作台

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev,ui,data]"

# 启动现代三栏金融 Web App（默认 http://127.0.0.1:8000）
alphaforge ui --port 8000
```

<details>
<summary><b>更多启动方式（Windows PowerShell / 5 秒纯仿真演示 / 旧版 Streamlit）</b></summary>

```bash
# 5 秒零下载纯合成校准演示（无需拉取外部行情，自动打开 Web 工作台）
alphaforge demo --launch-ui --port 8000

# 源码目录直接运行（Linux / macOS）
PYTHONPATH=src python -m alphaforge.web --port 8000

# 源码目录直接运行（Windows PowerShell）
$env:PYTHONPATH = "src"
python -m alphaforge.web --port 8000

# 如需旧版 Streamlit 看板
alphaforge ui --legacy-streamlit --port 8501
```

</details>

### 2. 本地真实 A 股拉取 · CLI · 日报 · FastMCP

```bash
# 1) 按需本地拉取真实沪深 300 日线（遵守源站条款，真实行情不进入 Git 仓库）
alphaforge fetch --source baostock --universe csi300 --start 2024-01-01 --end 2026-12-25

# 2) 命令行极速诊股 / 同类更优推荐 / 生成盘后体检日报
alphaforge score 贵州茅台 --as-of latest
alphaforge recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility
alphaforge digest --style defensive_value --as-of latest

# 3) 运行全套严格样本外评测（ΔSharpe · 32 截面 MMR Pareto · 记忆污染自愈）
alphaforge eval --data data/processed/ashare_top500.npz --out runs/rigorous_eval_report.json

# 4) 启动标准 FastMCP Server 暴露全部确定性金融工具
pip install -e ".[mcp]"
python -m alphaforge.harness.mcp_server
```

---

## 🧩 系统架构

<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/architecture_v2.jpg" alt="AlphaForge-Agent 系统总体架构图" width="100%" />
</div>

- **零前视闭环**：从 Web 前端到 CLI/MCP，全链路透传不可变 `as_of_date`，物理截断未来行情，并支持任意历史日期「事后盲测验证」。
- **查股 ↔ 选股 ↔ 回测联动**：左侧发现短板可一键触发右侧 CGIR 同类更优替代；底层因子回测、0.70 相关性墙去重与可验证经验记忆形成持续进化闭环。
- **零幻觉证据护栏**：所有价格、打分、排名均由确定性引擎算出并通过 `{{E#}}` 证据编号回填，从机制上杜绝大模型胡编数字与违规收益承诺。

---

## 📊 实测成绩

在两年真实 A 股行情（500 活跃标的，严格时间切分留出 OOS 窗口）上，与 **5 个公开主流框架（`Direct-RAG` / `ReAct` / `Reflexion` / `AlphaAgent` / `RD-Agent(Q)`）** 同底座公平盲测的核心结论：

| 核心指标 | 实测表现 | 对比基线与意义 |
| :--- | :---: | :--- |
| **样本外扣费净夏普 (`CrowdedPool-OOS-10`)** | **`2.39`** | 正交过墙率 **`100%`**、最大回撤 **`2.8%`**（vs `Offline-SFT` 撞墙 `0%` / 回撤 `7.5%`） |
| **数字真实度 & 合规防守 (`HardAgent-OOS-18`)** | **`91.2%` / `0.0%` 违约** | `pass@1` **`88.9%`**、对抗防御 **`100%`**（vs `ReAct 0.0%` / `Reflexion 16.7%`） |
| **6 路 CGIR + MMR 组合去雷同** | **相关性 `-58.7%`** | 两两相关性 `0.356 → 0.147`、`NDCG@5 +18.6%`、目标短板平均抬升 **`+30.8%`** |
| **20% 错误记忆注入抗毒自愈** | **`0.0%` 毒丸复用** | `3/3` 门控准入前拦截、未见风格成功率 **`90.0%`**（vs `Reflexion` 29 步未恢复） |

<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/benchmark_dashboard.jpg" alt="AlphaForge-Agent Benchmark Highlights Dashboard" width="100%" />
</div>

<details>
<summary><b>展开查看：核心模块设计决策 · 深度归因审计图 · 全部 5 张严格 OOS 评测明细表与数据口径披露</b></summary>

<br/>

<div align="center">
  <img src="https://cdn.jsdelivr.net/gh/Zsolver1/AlphaForge-Agent@main/docs/assets/rigorous_audit_dashboard.jpg" alt="AlphaForge-Agent Rigorous Audit Dashboard" width="100%" />
</div>

#### 核心模块设计决策（Why → 对比基线 → OOS 提升）

| 核心模块 | 解决的真实痛点 | 对比技术 / 基线 | 严格 OOS 实测提升 |
| :--- | :--- | :--- | :--- |
| **零前视沙箱 + 秩空间残差 `w-Sweep`** | 普通脚本暗藏未来函数、忽视 T+1/涨跌停与扣费；撞相关性墙直接丢弃浪费信号 | 朴素回测 / 撞墙直接丢弃 / 全额正交 (`w=1.0`) | 物理保证零前视扰动不变性；`w ∈ [0.2, 0.8]` 残差对冲把相关性由 `0.94` 压至 `<0.60` 且保留 ICIR |
| **`Evidence-ID` 确定性填数 & 否定感知红线** | 4B 级模型自由生成易编造股价，简单关键词匹配易误伤合规拒答 | 纯 Prompt / `Direct-RAG` / `ReAct` | `FActScore-F1` `20.4% → 91.2%`；红线违约 `50.0% → 0.0%`；对抗防御 `100.0%` |
| **6 路动态配额补位 + CGIR + 拥挤度惩罚 + MMR** | 单路排序高度同质；静态配额遇重叠导致候选池萎缩 (`90 → 73.3`) | 全市场排序 / 单路综合分 / 6 路静态配额 | 候选池满编 `90.0`；相关性 `-58.7%` (`0.356 → 0.147`)；`NDCG@5 +18.6%`；CGIR 短板 `+30.8%` |
| **Action-Only Observation Masking LoRA SFT** | 基座模型直接走 ReAct/Reflexion 易格式崩坏、多跳失败 | `Direct-RAG` / `ReAct` / `Reflexion` | `HardAgent-OOS-18` `pass@1` `0% / 16.7% → 88.9%`；`τ-bench pass^3` `66.7%`；多跳 `100%` |
| **多轮在线 GRPO（Agentic RL）** | 离线 SFT 死记静态高分模板，在拥挤池下 `10/10` 撞墙坍缩 (`max_corr=0.945`) | `Offline-SFT` / `AlphaAgent` / `RD-Agent(Q)` | 正交过墙 `0% → 100%`，`max_corr 0.945 → 0.519`，OOS 净夏普 **`2.39`**，MDD **`2.8%`** |
| **可验证持久记忆 & 冲突裁决 Harness** | 无门控反思极易被错误经验污染且难以自愈 | `No-Memory` / `Static-Memory` / `Reflexion` | 20% 毒丸注入下毒丸复用 **`0.0%`**，未见风格成功率 **`90.0%`**，组合 `ΔSharpe +0.644` |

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

> **数据口径与局限透明披露（Data Provenance）**：回测采用严格因果后复权价与原始 OHLC 涨跌停校验；`HardAgent-Sealed-60` 预注册 SHA-256 为 `e780d916...99b4e9` 并支持 3 折 Walk-Forward 滚动切分。仓库采用**双轨数据策略**（仅内置纯合成校准演示包，不分发任何第三方真实行情）；本地按需拉取活跃股快照不含历史退市股（存在常规幸存者偏差）且估值字段采用交易所日频快照。

</details>

---

## 📁 项目结构

```text
AlphaForge-Agent/
├── src/alphaforge/
│   ├── web/          # FastAPI REST 后端 + 零构建现代三栏 Web App（TradingView K线 · 6项纪律 · 拼音自选 · 双主题 · 日报）
│   ├── sandbox/      # A 股零前视 AST DSL、实盘回测引擎、个股打分器、证据填数、6 路 CGIR 推荐与反事实引擎
│   ├── harness/      # 可验证持久记忆（冲突检测 + Bootstrap CI 裁决）、0.70 相关性墙、w-Sweep、PreToolHook 与 FastMCP
│   ├── rl/           # Action-Only SFT + 在线 GRPO + 验证门控自进化闭环
│   ├── eval/         # 60 题封存评测、Walk-Forward、组合 ΔSharpe、MMR Pareto、记忆污染自愈与 5 组外部基线
│   ├── cli.py        # 双轨 CLI（alphaforge demo | fetch | score | recommend | digest | eval | ui）
│   └── ui/           # 兼容保留的旧版 Streamlit 看板（alphaforge ui --legacy-streamlit）
├── data/demo/        # 固定种子纯合成校准演示包（SHA-256 校验，零版权风险 5 秒开箱）
├── playbook/         # Context-as-Code 进化技能库（skills.json / skills.md）
└── tests/            # 单元测试（防前视扰动、涨跌停、相关性墙、CGIR、记忆自愈、6项纪律检查与 Web 分析层）
```

---

## 🗺️ 演进路线图

- [x] 物理零前视 A 股沙箱、6 路 CGIR + MMR 推荐、实时反事实重算与可验证持久记忆
- [x] FastAPI 后端 + 现代三栏金融 Web App（TradingView K 线、6 项交易纪律、板块轮动、拼音自选与盘后日报）
- [ ] **Phase 1（工程安全加固）**：Webhook SSRF 防护、远程鉴权与限流、SQLite WAL 与绝对路径治理、FastAPI HTTP 路由 CI 全覆盖
- [ ] **Phase 2（核心研究闭环）**：Factor Registry（`Draft → Shadow → Active → Retired`），支持将策略回测通过的因子一键入池并实时驱动诊股与智选榜
- [ ] **Phase 3（日常研究工作流）**：Web 一键增量更新行情、GitHub Actions 定时日报模板、SSE 流式 AI 对话（兼容 `/v1/responses`）与多股对比 / 模拟组合

---

## ⚠️ 免责声明 & License

- 本项目所有评分、纪律检查、榜单排序与历史回测均基于历史公开行情与量化规则自动计算，**仅供量化研究、学习与复盘参考，不构成任何投资建议**。
- Released under the [MIT License](LICENSE).
