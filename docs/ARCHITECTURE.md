# 系统架构与目录结构（Architecture）

AlphaForge-Agent 将「因子研究验证」与「线上个股评分 / 多路选股 / 盘后日报」统一在同一套因果沙箱与版本化 `FactorRegistry` 之上，避免研究脚本与线上推荐各自为政。

![AlphaForge-Agent 系统总体架构](assets/architecture_v2.jpg)

---

## 核心闭环：`FactorRegistry → PoolSnapshot → Scoring & Picks`

![因子研究到实盘选股闭环](assets/factor-loop.svg)

1. **单一事实源**：个股体检（`score_stock`）、6 路智选榜（`recommend_stocks`）、反事实重算（`why_not` / `reweight`）、盘后日报与 AI 追问全部读取 `FactorRegistry.active_snapshot()`，不存在隐式回退到静态默认池的分叉路径。
2. **因果截断校验**：候选因子评估严格按 `<= as_of_date` 切片，经过无 `eval` AST 语法安全检查、有效覆盖率（≥ 75%）、样本天数与对活跃池 `max(|corr|) < 0.70` 校验；`PATCH` 重新激活历史因子同样触发全量门控，防止绕过。
3. **预览与上线同源一致**：`POST /api/v1/factors/preview-impact` 使用与正式入池完全一致的确定性权重映射和推荐引擎，保证预测的 After Top-K 与正式入池后的线上榜单完全一致。
4. **乐观锁与不可变回滚**：每次变更写入 `pool_revisions` 不可变快照并递增 `pool_revision`，提交携带过期 `expected_revision` 返回 `HTTP 409`；任意版本回滚都会生成新 `revision` 并保护活跃池至少保留 1 个有效非零权重因子。

---

## 仓库目录结构

```text
AlphaForge-Agent/
├── src/alphaforge/
│   ├── web/
│   │   ├── server.py      # FastAPI REST 路由、CORS/Bearer 鉴权、并发与超时门控
│   │   ├── registry.py    # 版本化 FactorRegistry（AST/相关性校验、影响预览、乐观锁、一键回滚）
│   │   ├── analytics.py   # 6 项交易纪律、拼音检索、SQLite WAL 自选/日报、IP 固定 SSRF 安全 Webhook
│   │   ├── __main__.py    # Web 服务启动入口（非本机绑定强制检查 ALPHAFORGE_API_TOKEN）
│   │   └── static/        # 零构建现代三栏 Web App（TradingView Lightweight Charts、浅/深双主题）
│   ├── sandbox/           # 安全 AST 因子 DSL、A 股实盘约束回测、个股打分、Evidence-ID、6 路 CGIR+MMR
│   ├── harness/           # Multi-Turn Agent（Chat & /v1/responses 安全回退）、SkillMemory、w-Sweep、FastMCP
│   ├── rl/                # Action-Only SFT + 在线 GRPO + 验证门控自进化闭环
│   ├── eval/              # 60 题封存评测、Walk-Forward、组合 ΔSharpe、MMR Pareto、记忆污染自愈
│   ├── cli.py             # 统一 CLI（demo | fetch | score | recommend | digest | eval | ui）
│   └── ui/                # 兼容保留的旧版 Streamlit 看板（alphaforge ui --legacy-streamlit）
├── data/demo/             # 固定种子纯合成校准演示包（零版权风险，5 秒离线开箱）
├── playbook/              # Context-as-Code 进化技能库（skills.json / skills.md）
├── docs/                  # 架构、评测基准、配置指南与静态视觉资产
└── tests/                 # 28 项单元、HTTP 路由、安全（SSRF/CORS/鉴权）与闭环一致性回归测试
```
