# Roadmap

## 已完成

- [x] **核心量化沙箱与 Agent 底座**
  - 零 `eval` AST 因子 DSL 与防负滞后校验、A 股实盘约束回测（T+1 / 分板块涨跌停 / 手续费 / 中性化）
  - 6 路动态配额 + CGIR 同类更优替代 + 拥挤度惩罚 + MMR 去雷同选股与反事实重算
  - `Evidence-ID {{E#}}` 确定性回填、可验证持久记忆（冲突裁决 + Bootstrap CI 门控）与 FastMCP Server
- [x] **现代三栏金融 Web 工作台**
  - FastAPI 零构建 SPA + TradingView 原生 K 线 + 6 项量化纪律检查 + 拼音自选 + 板块轮动条 + 浅/深色主题 + 盘后日报
- [x] **Phase 1：工程安全、可靠性与协议兼容（已合入 `e74640b`）**
  - Webhook IP 固定防 SSRF（禁内网 IP、禁 3xx 重定向、仅 HTTPS:443 与域名白名单）
  - 本机默认 CORS、非本机绑定强制 `ALPHAFORGE_API_TOKEN` 鉴权、服务端密钥 `base_url` 防外泄锁、`sessionStorage` 临时密钥
  - SQLite `WAL` + `busy_timeout` + CWD 无关数据路径、并发信号量与超时保护
  - OpenAI 兼容后端安全 `/v1/responses` 自动回退与缓存（兼容 Codex / CC Switch 中转）
  - FastAPI HTTP 路由、安全控制与闭环一致性 CI 测试全覆盖（28/28 通过）
- [x] **Phase 2：版本化 `FactorRegistry` 研究闭环（已合入 `e74640b`）**
  - 因子生命周期管理（`Active` / `Shadow` / `Retired` / 删除自定义因子）与幂等内置因子初始化
  - 因果截断评估（`<= as_of_date`）与 0.70 相关性墙（准入与重新激活统一门控）
  - 入池前 **Before vs After 影响预览**（与正式入池 Top-K 及个股得分 100% 同源一致）
  - 乐观锁并发控制（HTTP `409`）与基于 `pool_revisions` 不可变快照的一键版本回滚

- [x] **开源门面与双语社区规范**
  - 精简重构中文主页与完整英文主页（`README.md` / `README_EN.md`）、拆分层级文档（`docs/`）
  - 补齐 `CONTRIBUTING.md`、`CHANGELOG.md`、`SECURITY.md`、YAML Issue Forms（Bug / Feature / 数据与回测口径）及 PR 模板

## 规划中（Phase 3+）

- [ ] **增量行情与定时工作流**：Web 端触发本地增量更新行情、GitHub Actions 定时日报模板
- [ ] **多股对比与模拟组合**：横向对比 2–5 只标的的因子雷达与纪律差异，支持本地模拟组合跟踪
- [ ] **流式对话体验**：AI 追问与工具调用轨迹 SSE 流式输出
