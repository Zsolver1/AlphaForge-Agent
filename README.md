# AlphaForge-Agent

[![CI](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Zsolver1/AlphaForge-Agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**一个面向 A 股的自进化量化因子挖掘、个股真实打分与主动荐股 Agent 框架**（**Skill Memory Harness × 4 级推荐漏斗 × Multi-Turn Agentic RL**）。

支持 **纯本地开源模型（`Qwen3.5-4B` / `Qwen3-4B` / vLLM / Ollama，¥0 API）** 与 **任意 OpenAI 兼容 API**，并提供 **FastMCP 工具协议** 与 **Streamlit 交互工作台（含个股打分系统 + 主动推荐话术框 + 时光机零前视盲测）**。

---

## 核心亮点（为什么和传统量化/荐股 Agent 不一样？）

市面上开源量化 Agent 往往割裂成两派：**因子挖掘派**（只吐公式和回测表，没法直接问一只股票现在打几分）与 **个股问答派**（能聊股票，但底层分数靠 LLM 拍脑袋或写死 RSI/MACD，未经全市场截面回测与自我进化）。

`AlphaForge-Agent` 将**离线自进化因子工厂**、**在线个股真实打分**与**搜推风格主动荐股**打通成同一套本地大模型 Agent 闭环：

```mermaid
flowchart LR
    U["用户提问 / 主动荐股 / 因子探索"] --> A["Multi-Turn Agent<br/>(本地 Qwen3.5-4B / OpenAI API)"]
    SM["Skill Memory Harness<br/>(版本化技能按需检索 + Val准入回滚)"] -->|"Top-2 技能注入"| A
    A -->|"JSON Tool Calls / FastMCP"| T["6 大确定性工具箱"]

    subgraph Sandbox["A股防坑向量化沙箱 (零前视 · T+1 · 涨跌停 · 15bps · 行业市值中性化)"]
        T --> F["1. 离线因子工厂<br/>AST 防前视 DSL · 0.70 相关性墙 · 秩空间残差 w-Sweep"]
        T --> S["2. 个股真实打分系统<br/>0-100 真实截面分 · 正负因子归因 · 时光机盲测"]
        T --> R["3. RecSys 主动荐股漏斗<br/>多路召回 RRF -> 拥挤度去偏 -> 精排 -> MMR 多样性重排 -> 推荐话术框"]
    end

    F -->|"正交因子池 + SQLite 血缘/Trace Store"| S
    F --> R
    Sandbox -->|"多轮轨迹 + 100%可验证奖励"| RL["单卡 4090 Agentic RL<br/>Observation-Masked SFT + 多轮在线 GRPO + Skill 蒸馏"]
    RL -->|"更新 LoRA 权重 & 进化 Skill"| A
```

1. **防坑 A 股向量化沙箱（`sandbox/`）**：
   - 安全 AST 因子 DSL 解析器（**禁用 `eval`**，26 个严格因果向量化算子，静态硬拦截 `delay(close, -1)` 等前视偏差与超深表达式）；
   - 真实 A 股实盘约束：T+1 锁仓、分板块涨跌停一字板不可买/不可卖掩码（主板 10%、创业/科创 20%、北交 30%、ST 5%）、ST/停牌/次新股（`< 60` 天）剔除、买 5 bps / 卖 15 bps 成本、行业+对数市值截面 OLS 中性化；
   - 通过「未来数据随机扰动不变性」单元测试，物理保证零前视泄漏。
2. **个股真实打分系统 + 时光机零前视盲测（`sandbox/scorer.py`）**：
   - 提问任意 A 股（支持代码或中文名，如 `600519.SH` / `平安银行`）与任意日期，用正交因子池在全市场截面算出 **0–100 真实分 + 不确定性区间 + 行业排名 + 逐因子加减分归因 + ST/涨跌停风险标志**；
   - 支持锁定任意历史日期盲测打分，再一键揭晓未来 5/10/20 交易日相对大盘与行业的真实超额收益。
3. **融合推荐系统 4 级漏斗的主动荐股与推荐话术框（`sandbox/recommender.py`）**：
   - **多路召回 + RRF 合流**（按风格偏好路由多族正交因子召回）$\rightarrow$ **换手拥挤度去偏**（类 LogQ 防热门股抱团）$\rightarrow$ **进化因子池精排** $\rightarrow$ **基于 60 日收益相关性矩阵的 MMR 多样性重排 + 单行业上限**；
   - 自动输出带真实量化分、召回通道、相关性分散度与风险提示的**「AI 主动推荐话术框」**，支持滚动回测 `NDCG@K` 与组合超额收益。
4. **2026 轻量 Skill Memory Harness + 单卡 4090 多轮 Agentic RL（`harness/` + `rl/`）**：
   - 借鉴 `RSIPO / Self-HPO / autoresearch` 的 **Skill Memory**（[playbook/skills.md](playbook/skills.md)）：渐进式检索 Top-2 技能注入上下文、经验贝叶斯可靠度追踪、验证集不涨即回滚；
   - 借鉴 `Agent-Lightning` 的 **SQLite Trace Store** 解耦执行与训练：平时零显卡即可调本地/云端 API 使用；有卡时无缝跑 **Action-Only Observation Masking LoRA SFT + 多轮在线 GRPO**（`Dynamic Sampling + Clip-Higher [0.80, 1.28] + √L 长度归一化 + disable_adapter() 零额外显存 Ref KL`）。

---

## 实测示例（真实 500 只高流动性 A 股，`20260302` 时光机盲测）

### 1. 主动荐股与推荐话术框输出（`0.24s`）

```text
【AlphaForge 主动荐股话术｜20260302｜风格：defensive_value】
本次从 468 只可交易 A 股经多路正交因子召回（Top-100）、换手拥挤度去偏及 60 日收益相关性 MMR 重排后，精选 5 只低相关标的（覆盖 5 个行业，组合两两平均相关性仅 0.215）：
1. 欧菲光（002456.SZ，元器件）｜真实量化分 92.4（去偏 92.4）｜现价 9.43｜召回源[price_volume/reversal/volatility]｜核心理由：10日量价背离(分位 100%)、20日低波动防御(分位 96%)
2. 中国移动（600941.SH，电信运营）｜真实量化分 81.0（去偏 81.0）｜现价 95.58｜召回源[value]｜核心理由：估值性价比(EP)(分位 96%)、股息率防御(分位 96%)
3. 大洋电机（002249.SZ，电气设备）｜真实量化分 91.4（去偏 91.4）｜现价 10.45｜召回源[price_volume/value/volatility]｜核心理由：股息率防御(分位 100%)、估值性价比(EP)(分位 99%)
4. 上海贝岭（600171.SH，半导体）｜真实量化分 91.6（去偏 91.6）｜现价 30.48｜召回源[liquidity/price_volume/value/volatility]｜核心理由：股息率防御(分位 99%)、10日量价背离(分位 98%)
5. 用友网络（600588.SH，软件服务）｜真实量化分 85.3（去偏 85.3）｜现价 13.71｜召回源[price_volume]｜核心理由：10日量价背离(分位 93%)、换手率降温(分位 88%)
风险提示：以上评分与排序均来自历史量价/估值正交因子截面计算与 T+1 实盘约束筛查，仅供量化研究与复盘参考，不构成投资建议。
```

### 2. 个股提问打分（支持中文名，如 `平安银行`）

```bash
python scripts/ask_stock_cli.py --symbol 平安银行 --as-of 20260302 --reveal 10
# -> 000001.SZ 平安银行 | 真实量化分 67.86 / 100 (区间 51.3~84.4) | 银行行业第 2/13
#    正贡献: 估值性价比(EP) +8.25、股息率防御 +5.16、10日量价背离 +4.25 | 风险标志: HIGH_FACTOR_DISPERSION
```

---

## 快速开始（Quick Start）

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev]"
pytest -v
```

### 1. 拉取免费 A 股数据（零 Token，BaoStock）

```bash
pip install -e ".[data]"
python scripts/fetch_ashare_data.py --universe csi300 --start 2021-01-01 --end 2026-04-13 --out data/processed/ashare_csi300.npz
```

### 2. 命令行体验主动荐股话术 & 个股打分

```bash
# 主动荐股 + 推荐话术 + 时光机 10 日盲测揭晓
python scripts/ask_stock_cli.py --recommend --style defensive_value --top-k 5 --as-of 20260302 --reveal 10

# 查询任意个股真实量化分
python scripts/ask_stock_cli.py --symbol 600519.SH --as-of 20260302 --reveal 10
```

### 3. 启动交互式 Web 看板（含主动推荐话术框 + 个股 K 线打分 + 因子工厂）

```bash
pip install -e ".[ui]"
streamlit run src/alphaforge/ui/app.py
```

### 4. 作为 MCP Server 接入 Cursor / Claude Desktop

```bash
pip install -e ".[mcp]"
python -m alphaforge.harness.mcp_server
```

### 5. 单卡 GPU 后训练本地模型（Action-Only SFT + 多轮在线 GRPO + Skill 进化）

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
│   ├── sandbox/          # panel.py(A股面板) · dsl.py(安全防前视AST) · backtester.py · scorer.py · recommender.py(RecSys 4级漏斗)
│   ├── harness/          # skill_memory.py · ledger.py(相关性墙+Trace Store) · repair.py(w-sweep) · agent.py · mcp_server.py
│   ├── rl/               # local_policy.py(Qwen3.5/3 LoRA + disable_adapter) · rewards.py · pipeline.py(SFT+GRPO+H-Step)
│   └── ui/               # app.py(Streamlit 主动推荐话术框 + 个股真实打分 + K线 + 因子工厂)
├── playbook/             # Context-as-Code 技能记忆文档 (skills.md)
├── configs/              # 默认回测、推荐漏斗与 RL 训练配置
├── scripts/              # 免费拉数脚本 & CLI 工具
└── tests/                # 防前视扰动证明、涨跌停拦截、相关性墙、推荐多样性与可验证奖励单元测试
```

---

## License

[MIT License](LICENSE)
