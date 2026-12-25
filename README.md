# AlphaForge-Agent

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**一个面向 A 股的自进化量化因子挖掘、个股真实打分与可控多路主动荐股 Agent 框架**（**Skill Memory Harness × 6 路动态配额 & CGIR 可控 I2I 推荐 × 单卡 4090 Qwen3.5-4B Multi-Turn Agentic RL**）。

支持 **纯本地开源模型（`Qwen3.5-4B` / `Qwen3-4B` / vLLM / Ollama，¥0 API）** 与 **任意 OpenAI 兼容 API**，提供 **FastMCP 工具协议** 与 **Streamlit 左右联动交互工作台（左侧个股 K 线与真实打分 → 一键触发右侧 CGIR 同类扬长补短荐股 + 推荐话术框 + 3 个真实重算反事实按钮 + 时光机零前视盲测）**。

---

## 核心架构与三大工程亮点

市面上开源量化 Agent 往往割裂成两派：**因子挖掘派**（只吐公式和回测表，无法直接回答某只股票现在打几分）与 **个股问答派**（能聊股票，但打分靠 LLM 拍脑袋，易编造数字且无组合分散度与反事实可解释性）。

`AlphaForge-Agent` 将**离线自进化因子工厂**、**在线个股真实打分**与**搜推级 6 路可控主动荐股**焊成一个可审计、可训练的闭环：

```mermaid
flowchart LR
    U["用户查股 / 主动荐股 / 因子挖掘"] --> A["Multi-Turn Agent<br/>(本地 Qwen3.5-4B / OpenAI API)"]
    SM["Skill Memory Harness<br/>(版本化技能 Top-2 检索 + Val 准入回滚)"] -->|"技能注入"| A
    A -->|"JSON Tool Calls / FastMCP"| T["7 大确定性工具箱"]

    subgraph Sandbox["A 股防坑向量化沙箱 (零前视 · T+1 · 涨跌停 · 15bps · 行业市值中性化)"]
        T --> F["1. 离线因子工厂<br/>零 eval AST · 0.70 相关性墙 · 秩空间残差 w-Sweep"]
        T --> S["2. 左侧个股打分系统<br/>0-100 真实截面分 · 因子归因 · 时光机盲测"]
        T --> R["3. 右侧 6 路动态配额 & CGIR 推荐引擎<br/>动态/尾部补位 -> 拥挤度惩罚 -> MMR -> 3类真实重算反事实"]
    end

    S -->|"发现短板维度 t，一键锚定 A"| R
    Sandbox -->|"Evidence-ID {{E1..En}} 确定性填数防幻觉"| H["零幻觉推荐话术框"]
    Sandbox -->|"多轮轨迹 + 5项RLVR奖励 + 4条零分红线"| RL["单卡 4090 Agentic RL<br/>Action-Only SFT + 多轮在线 GRPO + Skill 蒸馏"]
    RL -->|"更新 LoRA 权重 & 进化 Skill v2"| A
```

### 1. 防坑 A 股向量化沙箱 & 自进化因子工厂（`sandbox/` + `harness/`）
- **零 `eval` 安全 AST DSL**：26 个严格因果向量化算子，静态硬拦截负窗口/前视泄漏、超深表达式与代码注入，并通过**「未来数据随机扰动不变性」**单测物理保证零前视；
- **真实 A 股实盘约束**：`T` 日收盘信号 → `T+1` 开盘执行、T+1 锁仓、分板块涨跌停一字板买/卖拦截（主板 10%、创业/科创 20%、北交 30%、ST 5%）、ST/停牌/上市不足 60 天剔除、买 5 bps / 卖 15 bps 成本、行业+对数市值截面 OLS 中性化；
- **相关性墙 + 秩空间残差修复**：`0.70` 截面相关性墙与 `0.90` 父节点冲突继承，触发冲突时自动执行 `rank(cand) - w * rank(peer)` 的 `w`-Sweep 正交化修复；
- **Skill Memory Harness**：借鉴 `RSIPO / Self-HPO / autoresearch` 的版本化 [playbook/skills.md](playbook/skills.md)（已通过 Val 门控进化至 **`v2`**），渐进式检索 Top-2 技能、经验贝叶斯可靠度追踪、验证集不涨即回滚。

### 2. 左右联动：个股真实打分 + CGIR 可控 I2I + 6 路动态配额推荐（`sandbox/scorer.py`, `sandbox/recommender.py`）
- **左侧保留完整「个股真实打分系统」**：支持代码或中文名（如 `600519.SH` / `平安银行`）在最新日或任意历史时光机日期算出 **0–100 真实截面分、不确定性区间、行业排名、逐因子加减分归因与风险标志**；
- **CGIR 可控因子互补 I2I（算法级左右联动）**：在左侧查出锚点股票 $A$ 的短板维度 $t$（例如估值不错但波动偏高）后，直接基于因子分位矩阵计算零额外 Embedding 成本的可控互补分：
  $$S_{\text{CGIR}}(i \mid A, t) = \alpha \cdot \text{Sim}_{\neg t}(A, i) + \beta \cdot \text{Gain}_t(A, i) + \gamma \cdot \text{Quality}(i)$$
  在保留非目标维度相近风格的同时，定向抬升目标短板维度 $t$；
- **6 路动态配额召回与补位**：LLM 仅输出用户意图、通道开关与相对优先级，由确定性 Python 完成 **6 通道**（`ch_factor_composite` / `ch_style_value` / `ch_style_reversal` / `ch_style_lowvol` / `ch_style_pv_liq` / `ch_cgir_i2i`）精确整数配额分配、去重保留多路来源、**单路不足/高重叠时的动态补位与尾部补位**，并输出每通道独有命中与 Top-K 贡献审计表；
- **交易拥挤度惩罚（Trading Crowding Penalty）+ MMR 多样性重排 + 3 类真实重算反事实解释**：惩罚高换手拥挤抱团股，按 60 日收益相关性矩阵执行 MMR 分散重排与单行业上限；提供 *为什么推第 1 名* / *为什么不推指定股票* / *若更看重低波动会如何重排* 三个**真实改权重重算**的反事实工具。

### 3. Evidence-ID 确定性填数防幻觉 + 单卡 4090 多轮 Agentic RL（`sandbox/evidence.py`, `rl/`）
- **证据 ID 填数协议（Evidence-ID Hydration）**：4B 小模型只负责引用确定性工具返回的 `{{E1}}`..`{{En}}` 占位符并组织权衡逻辑，真实数值由确定性渲染器回填并进行后置校验，杜绝编造价格/分数/代码；
- **5 项可验证奖励（RLVR）+ 4 条零分红线**：
  - 权重分配：**意图解析 20% + 工具调用 15% + 召回/目标达标 25% + 证据 ID 一致性 25% + 风险披露 15%**；
  - 4 条一票否决（总分强制归零）：**编造未在证据中出现的数字或 ID / 前视引用未来数据 / 违反用户显式约束 / 保证未来收益或稳赚话术**；
- **单卡 24 GB 4090 原生训练引擎**：`Action-Only Observation Masking LoRA SFT` + `多轮在线 GRPO`（`Dynamic Sampling + Clip-Higher [0.80, 1.28] + √L 长度归一化 + disable_adapter() 零额外显存 Ref KL`，实测峰值显存仅 **`10.13 GiB`**、`init_clip_frac = 0.0` 零 logprob 漂移）。

---

## 实测评测结果（两年真实 A 股：`2025-01-02 ~ 2026-12-25`，481 交易日 × 500 高流动性 A 股）

### 1. 单卡 RTX 4090 `Qwen/Qwen3.5-4B` 四阶段后训练严格 OOS 对照

严格按时间物理切分：**IS (`2025-01-02 ~ 2026-04-20`, 312d)** ｜ **Val (`2026-04-21 ~ 2026-08-18`, 82d)** ｜ **严格留出 OOS (`2026-08-19 ~ 2026-12-25`, 87d，20 道跨个股打分/CGIR 主动荐股/因子挖掘多轮任务)**：

| 评测阶段 | 综合 RLVR 奖励 ↑ | 个股打分 ↑ | 主动荐股 (含 CGIR) ↑ | 因子挖掘 ↑ | JSON 格式通过率 ↑ | 红线触发率 ↓ | 证据忠实度 (满分 0.25) ↑ | 20 题评测耗时 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base_Qwen3.5-4B`（无技能裸模型） | 0.7024 | 0.9438 | 0.4700 | 0.6844 | 50.0% | 0.0% | 0.1450 | 278.6s |
| `Base_Qwen3.5-4B + SkillHarness` | 0.7149 | 0.8750 | 0.4500 | 0.9244 | 60.0% | 5.0% | 0.1350 | 307.0s |
| `SFT_Qwen3.5-4B + SkillHarness`（Action-Only LoRA, 5 min） | 0.9919 | **1.0000** | **1.0000** | 0.9594 | **100.0%** | **0.0%** | 0.2475 | 206.6s |
| **`AlphaForge_Qwen3.5-4B_GRPO + H-Step (v2)`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **100.0%** | **0.0%** | **0.2500** | **203.4s** |

- **验证门控 H-Step 技能进化**：GRPO 在线探索发现的高效换手降温模式经验证集严格复核（`Val 0.9838 → 1.0000`）自动准入 [playbook/skills.md](playbook/skills.md) 形成 `SkillMemory v2`（`skill_grpo_distilled_alpha`），并将 OOS 因子挖掘得分从 `0.9594` 进一步推升至 **`1.0000`**；
- **滚动推荐实战表现（OOS 窗口 16 个周度调仓日，10 日前向窗口，Top-5）**：平均 10 日超额收益 **`+1.19%`**、跑赢大盘胜率 **`56.25%`**、平均两两相关性 **`0.1809`**、行业覆盖 **`4.56 / 5`**、全市场归一化 `NDCG@5 = 0.0847`。

#### 实机输出样例（`AlphaForge_Qwen3.5-4B_GRPO`，严格 OOS 盲测日 `2026-08-19`）
```text
【AlphaForge 主动荐股话术｜20260819】
截至 20260819（风格 balanced，锚点股 002027.SZ 定向增强维度 volatility），从 494 只可交易 A 股经 6 路动态配额召回（Top-90）、交易拥挤度惩罚与 MMR 相关性重排后，精选 3 只标的，覆盖 3 个行业，两两平均相关性 0.103
1. 紫光国微（002049.SZ，半导体）｜真实量化分 94.2（拥挤度调整后 94.2）｜现价 62.27｜召回通道[ch_factor_composite/ch_style_lowvol]｜CGIR互补增益 +0.8%｜核心理由：20日低波动防御(分位 99%)、5日缩量短线反转(分位 90%)
2. 恒瑞医药（600276.SH，化学制药）｜真实量化分 79.5（拥挤度调整后 79.5）｜现价 52.66｜召回通道[ch_style_lowvol]｜核心理由：20日低波动防御(分位 95%)、5日缩量短线反转(分位 66%)
3. 广和通（300638.SZ，通信设备）｜真实量化分 90.5（拥挤度调整后 90.5）...
风险提示：以上评分与排序均来自历史量价/估值正交因子截面计算与 T+1 实盘约束筛查，仅供量化研究与复盘参考，不构成投资建议。
```

---

### 2. 6 组检索对照实验（回答「全市场仅数千只股票为何需要多路召回？」）

在 2026 年末 OOS 窗口（`2026-08-05 ~ 2026-12-03`，17 个周度盲测截面，未来 10 交易日收益验证，Top-5；所有配置统一以**全市场可交易池**作为 `IDCG@5` 分母保证 `NDCG@5` 绝对公平，由 `scripts/benchmark_retrieval_6way.py` 复现）：

| 对照配置 | 平均候选池规模 | 组合两两平均相关性 ↓ | 行业覆盖数 (满分 5) ↑ | 全市场归一化 NDCG@5 ↑ | 未来 10 日超额收益 | 跑赢大盘胜率 | CGIR 目标短板抬升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_FullMarket_DefaultSort`（全市场默认直接排序） | 489.8 | 0.3661 | 4.06 | 0.0764 | +1.21% | 54.1% | — |
| `2_FullMarket_IntentExact`（全市场按意图精确计算） | 489.8 | 0.3563 | 4.24 | 0.0785 | +1.41% | 51.8% | — |
| `3_SingleChannel_Composite`（仅单路综合分召回） | 90.0 | 0.3563 | 4.24 | 0.0785 | +1.41% | 51.8% | — |
| `4_6Channel_StaticQuota`（6 路静态配额、无动态补位） | **73.3** | 0.3563 | 4.24 | 0.0785 | +1.41% | 51.8% | — |
| **`5_6Channel_DynamicBackfill_MMR`（6 路动态补位 + MMR）** | **90.0** | **0.1863** | 4.41 | 0.0846 | +0.89% | 51.8% | — |
| **`6_6Channel_CGIR_I2I_DynamicMMR`（+ CGIR 锚点扬长补短）** | **90.0** | **0.1471** | **4.47** | **0.0931** | +0.93% | 49.4% | **+30.8% 分位** |

> **关键结论**：多路召回在 A 股的核心价值**不是为了替代全市场算力**，而是为了**显式控制意图配额、防止静态配额因高重叠导致候选池塌缩（73.3 → 90.0）、把每条风格通道的独有贡献可审计化**，再配合 MMR 将组合两两相关性压降 **47.7% ~ 58.7%**（`0.3563 → 0.1471`），同时将全市场归一化 `NDCG@5` 提升 **+7.8% ~ +18.6%**；接入 CGIR 后精准把锚点股（`000001.SZ`）的低波动短板抬升 **+30.8 个百分位**。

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
# 从零拉取沪深 300 历史日线
python scripts/fetch_ashare_data.py --universe csi300 --start 2024-01-01 --end 2026-12-25 --out data/processed/ashare_csi300.npz

# 或把已有 .npz 快照增量追平到最新交易日（自动计算除权除息后复权与流通市值）
python scripts/update_ashare_baostock.py --in-npz data/processed/ashare_top500.npz --out-npz data/processed/ashare_top500.npz --end-date 2026-12-25 --workers 4
```

### 2. 复现 6 组检索对照实验 & 命令行体验主动荐股 / CGIR / 个股打分

```bash
# 复现 6 组对照实验（全市场遍历 vs 6 路动态配额补位 + CGIR + MMR）
python scripts/benchmark_retrieval_6way.py --data-npz data/processed/ashare_top500.npz --out runs/retrieval_6way_benchmark.json

# 主动荐股 + 推荐话术框 + 时光机 10 日盲测揭晓
python scripts/ask_stock_cli.py --recommend --style defensive_value --top-k 5 --as-of 20261203 --reveal 10

# CGIR 可控 I2I：以平安银行为锚点，保留其余风格并定向提升低波动防御性
python scripts/ask_stock_cli.py --recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility --as-of 20261203 --reveal 10

# 查询任意个股最新交易日真实量化分（支持代码或中文名）
python scripts/ask_stock_cli.py --symbol 贵州茅台 --as-of latest
```

### 3. 启动左右联动交互看板（左侧个股打分/K 线 → 右侧 CGIR 荐股话术框 + 3 反事实按钮）

```bash
pip install -e ".[ui]"
streamlit run src/alphaforge/ui/app.py
```

### 4. 作为 FastMCP Server 接入 Cursor / Claude Desktop

```bash
pip install -e ".[mcp]"
python -m alphaforge.harness.mcp_server
```

### 5. 单卡 4090 后训练本地 4B 模型（Action-Only SFT + 多轮在线 GRPO + Skill 进化）

```bash
pip install -e ".[rl]"
python -m alphaforge.rl.pipeline \
  --model-path /path/to/Qwen3.5-4B \
  --data-npz data/processed/ashare_top500.npz \
  --out-dir runs/alphaforge_qwen35_4b
```

---

## 目录结构

```text
AlphaForge-Agent/
├── src/alphaforge/
│   ├── sandbox/          # panel.py · dsl.py(零eval防前视AST) · backtester.py · scorer.py · evidence.py(证据ID填数&红线) · recommender.py(6路动态配额+CGIR+反事实)
│   ├── harness/          # skill_memory.py · ledger.py(相关性墙+Trace Store) · repair.py(w-sweep) · agent.py(7工具+证据回填) · mcp_server.py
│   ├── rl/               # local_policy.py(Qwen3.5/3 LoRA + disable_adapter) · rewards.py(5项RLVR+4红线) · pipeline.py(SFT+GRPO+H-Step)
│   └── ui/               # app.py(Streamlit 左右联动工作台：左侧个股打分/K线 -> 右侧主动推荐话术框+3类反事实重算)
├── playbook/             # Context-as-Code 技能记忆文档 (已进化至 SkillMemory v2: skills.md / skills.json)
├── configs/              # 默认回测、6 路推荐漏斗与 RL 训练配置
├── scripts/              # BaoStock 拉数与增量更新 · 6 组检索对照脚本 · CLI 工具
└── tests/                # 防前视扰动证明、涨跌停拦截、相关性墙、6 路动态配额/CGIR/反事实与 5 项 RLVR 奖励单测
```

---

## License

[MIT License](LICENSE)
