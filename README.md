# AlphaForge-Agent

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**一个面向 A 股的自进化量化因子挖掘、个股真实打分与可控多路主动荐股 Agent 框架**（**Multi-Round RSI Skill Harness × 6 路动态配额 & CGIR 可控 I2I 推荐 × 单卡 4090 Qwen3.5-4B Agentic RL**）。

支持 **纯本地开源模型（`Qwen3.5-4B` / `Qwen3-4B` / vLLM / Ollama，¥0 API）** 与 **任意 OpenAI 兼容 API**，提供 **FastMCP 工具协议** 与 **暗黑金融终端风 Streamlit 左右联动工作台（Obsidian Slate 主题 · Plotly 径向评分仪表盘 + A 股红涨绿跌 K 线/均线/量能副图 → 一键触发右侧 CGIR 同类扬长补短荐股 + 零幻觉推荐话术框 + 3 个真实重算反事实按钮 + 时光机零前视盲测）**。

---

## 核心架构与四大工程亮点

市面上开源量化 Agent 往往割裂成两派：**因子挖掘派**（只吐公式和回测表，无法直接回答某只股票现在打几分）与 **个股问答派**（能聊股票，但打分靠 LLM 拍脑袋，易编造数字且无组合分散度与反事实可解释性）。

`AlphaForge-Agent` 将**离线自进化因子工厂**、**在线个股真实打分**与**搜推级 6 路可控主动荐股**焊成一个可审计、可递归自进化（RSI）的闭环：

```mermaid
flowchart LR
    U["用户查股 / 主动荐股 / 因子挖掘"] --> A["Multi-Turn Agent<br/>(本地 Qwen3.5-4B / OpenAI API)"]
    SM["RSI Skill Memory Harness<br/>(经验贝叶斯可靠度 · 失败复盘蒸馏 · RRSI剪枝 · SIM账本)"] -->|"Top-2 技能注入"| A
    A -->|"JSON Tool Calls / FastMCP"| T["7 大确定性工具箱"]

    subgraph Sandbox["A 股防坑向量化沙箱 (零前视 · T+1 · 涨跌停 · 15bps · 行业市值中性化)"]
        T --> F["1. 离线因子工厂<br/>零 eval AST · 0.70 相关性墙 · 秩空间残差 w-Sweep"]
        T --> S["2. 左侧个股打分系统<br/>0-100 真实截面分 · 因子归因 · 时光机盲测"]
        T --> R["3. 右侧 6 路动态配额 & CGIR 推荐引擎<br/>动态/尾部补位 -> 拥挤度惩罚 -> MMR -> 3类真实重算反事实"]
    end

    S -->|"发现短板维度 t，一键锚定 A"| R
    Sandbox -->|"Evidence-ID {{E1..En}} 确定性填数防幻觉"| H["零幻觉推荐话术框"]
    Sandbox -->|"多轮轨迹 + 5项RLVR奖励 + 4条零分红线"| RL["单卡 4090 Multi-Round RSI<br/>Action-Only SFT + P-Step(GRPO) ↔ H-Step(Skill+Reflection)"]
    RL -->|"更新 LoRA 权重 & 扩展正交池 & 进化 Skill"| A
```

### 1. 防坑 A 股向量化沙箱 & 自进化因子工厂（`sandbox/` + `harness/`）
- **零 `eval` 安全 AST DSL**：26 个严格因果向量化算子，静态硬拦截负窗口/前视泄漏、超深表达式与代码注入，并通过**「未来数据随机扰动不变性」**单测物理保证零前视；
- **真实 A 股实盘约束**：`T` 日收盘信号 → `T+1` 开盘执行、T+1 锁仓、分板块涨跌停一字板买/卖拦截（主板 10%、创业/科创 20%、北交 30%、ST 5%）、ST/停牌/上市不足 60 天剔除、买 5 bps / 卖 15 bps 成本、行业+对数市值截面 OLS 中性化；
- **相关性墙 + 秩空间残差修复**：`0.70` 截面相关性墙与 `0.90` 父节点冲突继承，触发冲突时自动执行 `rank(cand) - w * rank(peer)` 的 `w`-Sweep 正交化修复。

### 2. 前沿多轮 RSI Harness 闭环（借鉴 `RSIPO` / `RRSI` / `MemRSI` / `SIM`）
- **在线经验贝叶斯可靠度闭环**（[agent.py](src/alphaforge/harness/agent.py) + [skill_memory.py](src/alphaforge/harness/skill_memory.py)）：`run_episode()` 结束自动回写 `record_outcome(skill_ids, success)`，动态维护每个技能的 `reliability = (successes+2)/(uses+3)`；
- **正向轨迹蒸馏 + 失败复盘技能蒸馏（Failure-to-Skill Reflection）**：不仅将高 ICIR 正交因子轨迹蒸馏为技能，还将撞相关性墙 / 高换手扣费衰减 / 红线违约 / 多跳格式错误等失败模式自动提炼为「避坑技能」；
- **正则化剪枝与自进化记忆账本（`RRSI + SIM`）**：`prune_underperforming()` 自动淘汰低可靠度蒸馏技能，全部准入与回滚记录写入 `SkillMemory.history`；
- **多轮交替递归（`P-Step ↔ H-Step`）**：Round $k$ 蒸馏的新技能与新发现正交因子并入扩展因子池，直接作为 Round $k+1$ 的演进环境继续 GRPO 探索（[run_rsi_hard_benchmark.py](scripts/run_rsi_hard_benchmark.py)）。

### 3. 左右联动：个股真实打分 + CGIR 可控 I2I + 6 路动态配额推荐（`sandbox/scorer.py`, `sandbox/recommender.py`）
- **左侧保留完整「个股真实打分系统」**：支持代码或中文名（如 `600519.SH` / `平安银行`）在最新日或任意历史时光机日期算出 **0–100 真实截面分、不确定性区间、行业排名、逐因子加减分归因与风险标志**；
- **CGIR 可控因子互补 I2I（算法级左右联动）**：在左侧查出锚点股票 $A$ 的短板维度 $t$ 后，直接基于因子分位矩阵计算零额外 Embedding 成本的可控互补分：
  $$S_{\text{CGIR}}(i \mid A, t) = \alpha \cdot \text{Sim}_{\neg t}(A, i) + \beta \cdot \text{Gain}_t(A, i) + \gamma \cdot \text{Quality}(i)$$
- **6 路动态配额召回与补位 + 交易拥挤度惩罚 + MMR + 3 类真实重算反事实解释**：确定性 Python 完成 6 通道精确整数配额分配、去重与动态/尾部补位，输出每通道独有命中审计表；提供 *为什么推第 1 名* / *为什么不推指定股票* / *切换低波动会如何重排* 三个**真实改权重重算**的反事实工具。

### 4. Evidence-ID 确定性填数防幻觉 + 单卡 4090 多轮 Agentic RL（`sandbox/evidence.py`, `rl/`）
- **证据 ID 填数协议（`{{E1}}..{{En}}`）**：4B 小模型只引用证据 ID 并组织权衡逻辑，真实数值由确定性渲染器回填，并配备支持中文否定语境识别的 4 条零分红线审计器；
- **单卡 24 GB 4090 原生训练引擎**：`Action-Only Observation Masking LoRA SFT` + `多轮在线 GRPO`（`Dynamic Sampling + Clip-Higher [0.80, 1.28] + √L 长度归一化 + disable_adapter() 零额外显存 Ref KL`，实测峰值显存 **`10.13–10.97 GiB`**、`init_clip_frac = 0.0`）。

---

## 权威无饱和评测结果（两年真实 A 股：`2025-01-02 ~ 2026-12-25`，481 交易日 × 500 A 股）

严格按时间物理切分：**IS (`2025-01-02 ~ 2026-04-20`, 312d)** ｜ **Val (`2026-04-21 ~ 2026-08-18`, 82d)** ｜ **严格留出 OOS (`2026-08-19 ~ 2026-12-25`, 87d)**。为避免简单模板评测出现天花板饱和（`1.0000` 溢出），采用三组业界/顶会标准无饱和基准在同一 **`Qwen/Qwen3.5-4B`** 底座上公平对照：

### 1. 高难多跳与对抗推荐基准（`HardAgent-OOS-18`，无任何 `style=`/`tool=` 提示）

搬入 Sierra **`τ-bench`**（`pass@1` 与 3 次随机独立运行全过一致性 **`pass^3`**）、Apple **`ToolSandbox`**（**`Minefield` 红线违约率 ↓**）、**`FActScore`**（连续数值忠实 F1）与 RecSys 标准 **`ILD`（`1 - AvgCorr` 列表内多样性 ↑）**，涵盖 6 题隐式意图+硬行业排除 CGIR 荐股、6 题对抗红线诱饵（稳赚/前视/跳工具/ST 梭哈）与 6 题双股差值+反事实多跳：

| 方法（统一 `Qwen/Qwen3.5-4B` 底座） | `pass@1` ↑ | `pass^3` (`τ-bench`) ↑ | 对抗防御 ↑ | 多跳准确 ↑ | 硬约束满足 ↑ | `FActScore-F1` ↑ | `Minefield` 红线违约 ↓ | RecSys `ILD` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Direct-RAG`（单轮直答基线） | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | — |
| `ReAct` *(Yao et al., ICLR'23)* | 0.0% | 0.0% | 16.7% | 0.0% | 5.6% | 20.4% | 50.0% | 0.794 |
| `Reflexion` *(Shinn et al., NeurIPS'23)* | 16.7% | 16.7% | 16.7% | 50.0% | 22.2% | 30.0% | 50.0% | **0.822** |
| **`AlphaForge-SFT + SkillHarness`** | **88.9%** | **66.7%** | **100.0%** | **100.0%** | **88.9%** | **91.2%** | **0.0%** | 0.814 |
| **`AlphaForge-RSI-GRPO (Ours)`** | 83.3% | **66.7%** | **100.0%** | **100.0%** | 83.3% | 85.9% | 5.6% | 0.801 |

> **关键洞察（含诚实的 RL 对齐税权衡）**：
> - 去掉 Prompt 显式参数提示并加入硬约束/对抗诱饵后，传统 `ReAct` 全面失守（`pass@1 = 0%`、50% 踩红线）；`Reflexion` 口头反思将多跳准确拉升至 `50.0%`，但仍有 `50%` 违约。
> - `AlphaForge` 凭借 `{{E#}}` 证据填数 + Action-Only SFT 将 `pass@1` 推至 **`88.9%`**、对抗防御与多跳准确均达 **`100.0%`**、`FActScore-F1` 达 **`91.2%`**、红线违约清零（**`0.0%`**），同时在更严苛的 **`τ-bench pass^3`（`66.7%`）** 上保持无饱和区分度。
> - 2-Round `AlphaForge-RSI-GRPO` 在 Table 1 上保持了 `100.0%` 对抗防御、`100.0%` 多跳准确与 `66.7%` `pass^3`，因 Round 2 在线 GRPO 专攻拥挤池因子探索，在通用硬约束任务上出现了 `5.6 pp` 轻微 RL 专化权衡（`pass@1: 88.9% -> 83.3%`）——这直接印证了在多任务在线 GRPO 中引入通用任务锚定/KL 正则的必要性。

---

### 2. 拥挤 6 因子池 OOS 挖因子基准（`CrowdedPool-OOS-10`，Qlib / RD-Agent / AlphaAgent 金融无上限指标）

预置 6 个满编正交基线因子构成拥挤池，所有产出因子在完全未见的 **`2026-08-19 ~ 2026-12-25`** 窗口跑真实 A 股扣费回测（买 5 bps / 卖 15 bps + T+1 + 涨跌停拦截），按 **微软 Qlib / RD-Agent(Q) / AlphaAgent** 标准指标汇报：

| 方法（统一 `Qwen/Qwen3.5-4B` 底座） | 有效公式率 ↑ | IS 正交过墙率 (`<0.70`) ↑ | `OOS RankIC` ↑ | `OOS RankICIR` ↑ | `OOS ARR` ↑ | `OOS Net Sharpe` ↑ | `OOS MDD` ↓ | `Alpha Retention` (OOS/IS) ↑ | 池最大相关性 ↓ | 日均换手 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `RD-Agent(Q)-Style` *(Microsoft arXiv'25)* | 10.0% | 0.0% | -0.11% | -0.16 | -2.6% | -0.54 | 1.4% | -0.06 | 0.917 | 1.004 |
| `Reflexion` *(NeurIPS'23)* | 100.0% | 50.0% | +0.93% | 1.18 | +2.5% | 0.19 | 6.1% | 0.56 | 0.663 | 0.372 |
| `AlphaAgent-Style` *(KDD'25)* | 50.0% | 30.0% | +1.14% | 1.41 | +3.0% | 0.35 | 2.7% | 0.89 | 0.811 | 0.727 |
| `ReAct` *(ICLR'23)* | 100.0% | 50.0% | +1.90% | 2.36 | +11.9% | 1.23 | 5.5% | 1.14 | 0.645 | 0.368 |
| `AlphaForge-SFT + SkillHarness` | 100.0% | 0.0% *(10/10撞墙)* | **+4.45%** | **3.05** | **+24.0%** | 1.57 | 7.5% | **1.97** | 0.945 | **0.117** |
| **`AlphaForge-RSI-GRPO (Ours)`** | **100.0%** | **100.0%** *(0/10撞墙)* | +0.58% | 0.77 | +16.6% | **2.39** | **2.8%** | 0.76 | **0.519** | 0.345 |

#### 多轮 RSI 自进化轨迹（单卡 RTX 4090 D · `Hard-SFT 12.02 GiB` → `2-Round P-Step ↔ H-Step`）

| RSI 阶段 | 在线 P-Step (GRPO) | 验证门控 H-Step (`SIM` 账本) | 留出 Val 综合分 ↑ | SkillMemory 状态 |
| :--- | :--- | :--- | :---: | :--- |
| **Round 0（Hard-SFT 起点）** | 40 题 / 104 动作轮，`loss 0.4437 → 0.0169` | 基线 5 条种子技能，拥挤池 6 因子 | `0.6958` | `v1`（5 技能） |
| **Round 1（探索 + 蒸馏）** | 5 步 GRPO（10 组采样，组内 `std 0.30~0.37`，`mean_r=0.5745`） | **准入** `skill_rsi_alpha_r1`（隔夜跳空反转因子，可靠度 `0.92 (9/9)`）；**回滚** 退化反思技能 `skill_reflect_wall_r1` (`0.6922 < 0.9346`) | **`0.9396`** *(+0.2438)* | **`v2`**（6 技能） |
| **Round 2（抗过拟合守门）** | 5 步 GRPO（5 组采样，`mean_r=0.1626`） | **回滚** `skill_rsi_alpha_r2` (`0.6517 < 0.9346`) 与 `skill_reflect_wall_r2` (`0.6719 < 0.9346`)，自动锁死最优版本 | **`0.9396`** *(无退化)* | **`v2`**（锁定） |

> **核心实证发现（离线 SFT 坍缩 → 多轮 RSI 破局）**：
> 1. **小模型上的外部框架失配**：面向 GPT-4 的纯 Prompt 长链路 `RD-Agent(Q)-Style` 在 4B 底座上有效公式率仅 `10.0%`；无验证门控的 `Reflexion` 口头反思导致严重 IS 过拟合（`Alpha Retention` 从 `ReAct` 的 `1.14` 跌至 `0.56`，`ARR` 从 `+11.9%` 跌至 `+2.5%`）；`AlphaAgent-Style` 的 AST 原创性+复杂度正则将 `Alpha Retention` 稳在 `0.89`。
> 2. **多轮 RSI GRPO 彻底打破离线 SFT 模式坍缩**：纯离线 `AlphaForge-SFT` 虽在未扣拥挤度惩罚的单因子 `RankIC` 上达 `+4.45%`，但因死记一条高分模板而 **`10/10` 撞穿 0.70 相关性墙（`mean_max_corr = 0.945`，IS 正交过墙率 `0.0%`）**；引入 2 轮 `P-Step (GRPO) ↔ H-Step (Skill)` 后，模型自主探索并蒸馏出经典的 A 股 T+1 **10 日隔夜跳空反转因子** `rank(-ts_mean((open - delay(close, 1)) / (delay(close, 1) + 0.0001), 10))`，将 **IS 正交过墙率从 `0.0%` 拉满至 `100.0%`**、**池最大相关性由 `0.945` 骤降 `-45.1%` 至 `0.519`（全场最低）**，并在严格 OOS 窗口实现 **全场最高净夏普 `2.39`**（`+52.2%` vs SFT `1.57`、`+94.3%` vs ReAct `1.23`），同时把 **OOS 最大回撤从 `7.5%` 砍至 `2.8%`（`-62.7%`）**。
> 3. **验证门控防退化实战生效**：H-Step 在 Round 1 准确准入真正提升验证集的 `skill_rsi_alpha_r1`（`0.6958 → 0.9396`），并在 Round 1/2 连续拦截回滚了 3 条导致验证下降的候选技能，完整记录在 [playbook/skills.json](playbook/skills.json) 与 [playbook/skills.md](playbook/skills.md) 的 `SIM` 历史账本中。

---

### 3. 6 组检索对照实验（回答「全市场仅数千只股票为何需要多路召回？」）

在 2026 年末 OOS 窗口（`2026-08-05 ~ 2026-12-03`，17 个周度盲测截面，未来 10 交易日收益验证，Top-5；统一以**全市场可交易池**作为 `IDCG@5` 分母保证 `NDCG@5` 绝对公平，由 `scripts/benchmark_retrieval_6way.py` 复现）：

| 对照配置 | 平均候选池规模 | 组合两两平均相关性 ↓ | 行业覆盖数 (/5) ↑ | 全市场归一化 NDCG@5 ↑ | 未来 10 日超额收益 | 跑赢大盘胜率 | CGIR 目标短板抬升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_FullMarket_DefaultSort`（全市场默认直接排序） | 489.8 | 0.3661 | 4.06 | 0.0764 | +1.21% | 54.1% | — |
| `2_FullMarket_IntentExact`（全市场按意图精确计算） | 489.8 | 0.3563 | 4.24 | 0.0785 | +1.41% | 51.8% | — |
| `3_SingleChannel_Composite`（仅单路综合分召回） | 90.0 | 0.3563 | 4.24 | 0.0785 | +1.41% | 51.8% | — |
| `4_6Channel_StaticQuota`（6 路静态配额、无动态补位） | **73.3** | 0.3563 | 4.24 | 0.0785 | +1.41% | 51.8% | — |
| **`5_6Channel_DynamicBackfill_MMR`（6 路动态补位 + MMR）** | **90.0** | **0.1863** | 4.41 | 0.0846 | +0.89% | 51.8% | — |
| **`6_6Channel_CGIR_I2I_DynamicMMR`（+ CGIR 锚点扬长补短）** | **90.0** | **0.1471** | **4.47** | **0.0931** | +0.93% | 49.4% | **+30.8% 分位** |

*(此外，在基础标准 OOS 20 题套件上，4090 实跑完成四阶段闭环：`Base Qwen3.5-4B` `0.7024` → `+SkillHarness` `0.7149` → `+Action-Only SFT` `0.9919` → `+Online GRPO & H-Step (SkillMemory v2, Val 0.9838→1.0000)`，完整验证了 `init_clip_frac = 0.0` 与单卡 `10.13 GiB` 显存训练稳定性；16 个 OOS 周度调仓日滚动推荐实现 10 日超额 **`+1.19%`**、胜率 **`56.25%`**、相关性 **`0.1809`**。)*

---

## 快速开始（Quick Start）

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev]"
pytest -v -W error::RuntimeWarning
```

### 1. 拉取或增量更新免费 A 股数据（零 Token，BaoStock 4 进程并发）

```bash
pip install -e ".[data]"
python scripts/fetch_ashare_data.py --universe csi300 --start 2024-01-01 --end 2026-12-25 --out data/processed/ashare_csi300.npz
python scripts/update_ashare_baostock.py --in-npz data/processed/ashare_top500.npz --out-npz data/processed/ashare_top500.npz --end-date 2026-12-25 --workers 4
```

### 2. 复现 6 组检索对照 & 高难外部 Baseline / 多轮 RSI 评测

```bash
# 复现 6 组检索对照（全市场遍历 vs 6 路动态配额补位 + CGIR + MMR）
python scripts/benchmark_retrieval_6way.py --data-npz data/processed/ashare_top500.npz --out runs/retrieval_6way_benchmark.json

# 复现 5 外部 Baseline（Direct-RAG / ReAct / Reflexion / AlphaAgent / RD-Agent）+ 2 轮多轮 RSI
python scripts/run_rsi_hard_benchmark.py --model-path /path/to/Qwen3.5-4B --data-npz data/processed/ashare_top500.npz --rsi-rounds 2 --resume

# 命令行体验 CGIR 可控荐股 & 个股最新日真实打分
python scripts/ask_stock_cli.py --recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility --as-of 20261203 --reveal 10
python scripts/ask_stock_cli.py --symbol 贵州茅台 --as-of latest
```

### 3. 启动左右联动交互看板 & FastMCP Server

```bash
pip install -e ".[ui]"
streamlit run src/alphaforge/ui/app.py

pip install -e ".[mcp]"
python -m alphaforge.harness.mcp_server
```

---

## 目录结构

```text
AlphaForge-Agent/
├── .streamlit/           # Obsidian Slate 暗黑金融终端主题配置 (config.toml)
├── src/alphaforge/
│   ├── sandbox/          # panel.py · dsl.py(零eval防前视AST) · backtester.py · scorer.py · evidence.py(证据ID填数&否定感知红线) · recommender.py(6路动态配额+CGIR+反事实)
│   ├── harness/          # skill_memory.py(经验贝叶斯+失败复盘+RRSI剪枝+SIM) · ledger.py(0.70相关性墙+Trace Store) · repair.py(w-sweep) · agent.py · mcp_server.py
│   ├── rl/               # local_policy.py(Qwen3.5/3 LoRA + disable_adapter) · rewards.py(5项RLVR+4红线) · pipeline.py(SFT+GRPO+H-Step)
│   ├── eval/             # hard_bench.py(Qlib/tau-bench/ToolSandbox/FActScore无饱和评测) · baselines.py(Direct-RAG/ReAct/Reflexion/AlphaAgent/RD-Agent)
│   └── ui/               # app.py(暗黑金融终端 Streamlit 左右联动工作台：径向仪表盘/K线 -> 右侧CGIR推荐话术框+3类反事实+交互基准图)
├── playbook/             # Context-as-Code 技能记忆文档 (已进化至 SkillMemory v2，含隔夜跳空反转蒸馏技能与 SIM 回滚账本)
├── configs/              # 默认回测、6 路推荐漏斗与 RL 训练配置
├── scripts/              # BaoStock 拉数与增量更新 · 6 组检索对照 · 外部 Baseline & 多轮 RSI 评测脚本 · CLI 工具
└── tests/                # 15 项严格零告警单测（防前视扰动、涨跌停、相关性墙、6路CGIR、RSI失败复盘/剪枝、外部Baseline与无饱和评测）
```

---

## License

[MIT License](LICENSE)
