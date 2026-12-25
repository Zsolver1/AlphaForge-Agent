# AlphaForge-Agent

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**一个面向 A 股的自进化量化因子挖掘、个股真实打分与可控多路主动荐股 Agent 框架**（**Skill Memory Harness × 6 路动态配额 & CGIR 可控 I2I 推荐 × Multi-Turn Agentic RL**）。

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
    RL -->|"更新 LoRA 权重 & 进化 Skill"| A
```

### 1. 防坑 A 股向量化沙箱 & 自进化因子工厂（`sandbox/` + `harness/`）
- **零 `eval` 安全 AST DSL**：26 个严格因果向量化算子，静态硬拦截负窗口/前视泄漏、超深表达式与代码注入，并通过**「未来数据随机扰动不变性」**单测物理保证零前视；
- **真实 A 股实盘约束**：`T` 日收盘信号 → `T+1` 开盘执行、T+1 锁仓、分板块涨跌停一字板买/卖拦截（主板 10%、创业/科创 20%、北交 30%、ST 5%）、ST/停牌/上市不足 60 天剔除、买 5 bps / 卖 15 bps 成本、行业+对数市值截面 OLS 中性化；
- **相关性墙 + 秩空间残差修复**：`0.70` 截面相关性墙与 `0.90` 父节点冲突继承，触发冲突时自动执行 `rank(cand) - w * rank(peer)` 的 `w`-Sweep 正交化修复；
- **Skill Memory Harness**：借鉴 `RSIPO / Self-HPO / autoresearch` 的版本化 [playbook/skills.md](playbook/skills.md)，渐进式检索 Top-2 技能、经验贝叶斯可靠度追踪、验证集不涨即自动回滚。

### 2. 左右联动：个股真实打分 + CGIR 可控 I2I + 6 路动态配额推荐（`sandbox/scorer.py`, `sandbox/recommender.py`）
- **左侧保留完整「个股真实打分系统」**：支持代码或中文名（如 `600519.SH` / `平安银行`）在最新日或任意历史时光机日期算出 **0–100 真实截面分、不确定性区间、行业排名、逐因子加减分归因与风险标志**；
- **CGIR 可控因子互补 I2I（算法级左右联动）**：在左侧查出某只股票（锚点 $A$）的短板维度 $t$（例如估值不错但波动偏高）后，直接基于因子分位矩阵计算零额外 Embedding 成本的可控互补分：
  $$S_{\text{CGIR}}(i \mid A, t) = \alpha \cdot \text{Sim}_{\neg t}(A, i) + \beta \cdot \text{Gain}_t(A, i) + \gamma \cdot \text{Quality}(i)$$
  在保留非目标维度相近风格的同时，定向抬升目标短板维度 $t$；
- **6 路动态配额召回与补位**：LLM 仅输出用户意图、通道开关与相对优先级，由确定性 Python 完成 **6 通道**（`ch_factor_composite` / `ch_style_value` / `ch_style_reversal` / `ch_style_lowvol` / `ch_style_pv_liq` / `ch_cgir_i2i`）精确整数配额分配、去重保留多路来源、**单路不足/高重叠时的动态补位与尾部补位**，并输出每通道独有命中与 Top-K 贡献审计表；
- **交易拥挤度惩罚（Trading Crowding Penalty）+ MMR 多样性重排 + 3 类真实重算反事实解释**：惩罚高换手拥挤抱团股，按 60 日收益相关性矩阵执行 MMR 分散重排与单行业上限；提供 *为什么推第 1 名* / *为什么不推指定股票* / *若更看重低波动会如何重排* 三个**真实改权重重算**的反事实工具。

### 3. Evidence-ID 确定性填数防幻觉 + 单卡 4090 多轮 Agentic RL（`sandbox/evidence.py`, `rl/`）
- **证据 ID 填数协议（Evidence-ID Hydration）**：小模型（4B）只负责引用确定性工具返回的 `{{E1}}`..`{{En}}` 占位符并组织权衡逻辑，真实数值由确定性渲染器回填并进行后置校验，杜绝编造价格/分数/代码；
- **5 项可验证奖励（RLVR）+ 4 条零分红线**：
  - 权重分配：**意图解析 20% + 工具调用 15% + 召回/目标达标 25% + 证据 ID 一致性 25% + 风险披露 15%**；
  - 4 条一票否决（总分强制归零）：**编造未在证据中出现的数字或 ID / 前视引用未来数据 / 违反用户显式约束 / 保证未来收益或稳赚话术**；
- **单卡 24 GB 4090 原生训练引擎**：`Action-Only Observation Masking LoRA SFT` + `多轮在线 GRPO`（`Dynamic Sampling + Clip-Higher [0.80, 1.28] + √L 长度归一化 + disable_adapter() 零额外显存 Ref KL`），兼容 `Qwen3.5-4B` 与 `Qwen3-4B-Instruct`。

---

## 真实 A 股 6 组检索对照实验（回答「5,000 只股为何需要多路召回？」）

在真实高流动性 A 股数据集（`ashare_top500.npz`，严格 OOS 窗口 `2026-01-07 ~ 2026-03-19`，共 10 个周度盲测截面、未来 10 交易日收益验证、Top-5 推荐；所有配置统一以**全市场可交易池**作为 `IDCG@5` 分母保证 `NDCG@5` 绝对公平）上的实测结果（由 `scripts/benchmark_retrieval_6way.py` 复现）：

| 对照配置 | 平均候选池规模 | 组合两两平均相关性 ↓ | 行业覆盖数 (满分 5) ↑ | 全市场归一化 NDCG@5 ↑ | 未来 10 日超额收益 ↑ | 跑赢大盘胜率 ↑ | CGIR 目标短板抬升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_FullMarket_DefaultSort`（全市场默认直接排序） | 480.4 | 0.3172 | 4.20 | 0.0365 | -1.07% | 36.0% | — |
| `2_FullMarket_IntentExact`（全市场按意图精确计算） | 480.4 | 0.3721 | 4.20 | 0.0422 | -0.47% | 38.0% | — |
| `3_SingleChannel_Composite`（仅单路综合分召回） | 90.0 | 0.3721 | 4.20 | 0.0422 | -0.47% | 38.0% | — |
| `4_6Channel_StaticQuota`（6 路静态配额、无动态补位） | 69.1 | 0.3721 | 4.20 | 0.0422 | -0.47% | 38.0% | — |
| **`5_6Channel_DynamicBackfill_MMR`（6 路动态补位 + MMR）** | **90.0** | **0.1364** | 4.50 | 0.0553 | **+0.92%** | 48.0% | — |
| **`6_6Channel_CGIR_I2I_DynamicMMR`（+ CGIR 锚点扬长补短）** | **90.0** | **0.1376** | **4.70** | **0.0574** | +0.63% | **50.0%** | **+28.9% 分位** |

> **关键结论**：多路召回在数千只股票市场的核心价值**不是为了替代全市场算力**，而是为了**显式控制意图配额、防止静态配额因高重叠导致候选池塌缩（69.1 → 90.0）、把每条风格通道的独有贡献可审计化**，再配合 MMR 将组合两两相关性压降 **63.3%**（`0.3721 → 0.1364`），使 OOS 10 日超额收益由 `-0.47%` 翻正至 `+0.92%`、`NDCG@5` 提升 **+31% ~ +36%**；接入 CGIR 后，在保持行业分散度 `4.7/5` 与 `50%` 胜率的同时，精准将锚点股（`000001.SZ`）的低波动短板抬升 **+28.9 个百分位**。

---

## 快速开始（Quick Start）

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev]"
pytest -v -W error::RuntimeWarning
```

### 1. 拉取免费 A 股数据（零 Token，BaoStock）

```bash
pip install -e ".[data]"
python scripts/fetch_ashare_data.py --universe csi300 --start 2021-01-01 --end 2026-04-13 --out data/processed/ashare_csi300.npz
```

### 2. 复现 6 组检索对照实验 & 命令行体验主动荐股 / CGIR / 个股打分

```bash
# 复现 6 组对照实验（全市场遍历 vs 6 路动态配额补位 + CGIR + MMR）
python scripts/benchmark_retrieval_6way.py --data-npz data/processed/ashare_top500.npz --out runs/retrieval_6way_benchmark.json

# 主动荐股 + 推荐话术框 + 时光机 10 日盲测揭晓
python scripts/ask_stock_cli.py --recommend --style defensive_value --top-k 5 --as-of 20260302 --reveal 10

# CGIR 可控 I2I：以平安银行为锚点，保留其余风格并定向提升低波动防御性
python scripts/ask_stock_cli.py --recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility --as-of 20260302 --reveal 10

# 查询任意个股真实量化分（支持代码或中文名）
python scripts/ask_stock_cli.py --symbol 平安银行 --as-of 20260302 --reveal 10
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
├── playbook/             # Context-as-Code 技能记忆文档 (skills.md)
├── configs/              # 默认回测、6 路推荐漏斗与 RL 训练配置
├── scripts/              # 免费拉数脚本 · 6 组检索对照脚本 · CLI 工具
└── tests/                # 防前视扰动证明、涨跌停拦截、相关性墙、6 路动态配额/CGIR/反事实与 5 项 RLVR 奖励单测
```

---

## License

[MIT License](LICENSE)
