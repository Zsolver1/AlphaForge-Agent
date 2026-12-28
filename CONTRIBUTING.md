# 贡献指南（Contributing to AlphaForge-Agent）

感谢你关注并愿意参与 AlphaForge-Agent 的建设！无论是修复 Bug、补充因子/数据源支持、完善测试还是改进文档，我们都非常欢迎。

---

## 1. 开发环境准备

要求 Python 3.9+（CI 在 Python 3.10 / 3.11 上运行）：

```bash
git clone https://github.com/Zsolver1/AlphaForge-Agent.git
cd AlphaForge-Agent
pip install -e ".[dev,ui]"
```

如需本地调试真实 A 股拉取或 FastMCP 服务，可按需追加可选依赖：

```bash
pip install -e ".[dev,ui,data,mcp]"
```

---

## 2. 提交前本地检查

每次提交 PR 前，请确保静态检查与全量回归测试通过：

```bash
# 代码规范检查
ruff check src tests

# 运行全部单元测试（含 HTTP 路由、安全控制与闭环一致性测试）
pytest -v
```

如果修改了前端静态资源（`src/alphaforge/web/static/`），请同步递增 `index.html` 中的资源查询版本号（如 `?v=6`），并在浏览器中确认浅色/深色主题与控制台无报错。

---

## 3. 核心工程红线（PR 必审项）

为保证量化结论可复现与部署边界可控，所有 PR 必须满足以下约束：

1. **因果截断与防前视**：任何评分、纪律检查、因子评估与影响预览逻辑，均须严格截断至 `<= as_of_date`，并通过未来数据扰动不变性测试。
2. **安全 DSL 执行**：严禁在因子表达式解析中引入 `eval` / `exec` 或放宽 AST 白名单，滚动/滞后窗口必须为正整数。
3. **单一事实源与闭环一致**：新增选股或打分入口必须统一读取 `FactorRegistry.active_snapshot()`，保持 `preview-impact` 与正式入池/回滚结果同源一致。
4. **安全边界与零版权数据**：
   - 不得绕过 Webhook SSRF 校验、远程绑定 Token 强制检查或服务端 API Key `base_url` 锁；
   - 严禁将任何真实 API Key、个人 `.env` 或第三方真实行情数据提交至 Git 仓库（仅允许提交合成测试夹具）。

---

## 4. 提交 PR 流程

1. Fork 本仓库并基于 `main` 创建特性分支（如 `feat/multi-stock-compare` 或 `fix/repair-sweep`）。
2. 保持单个 PR 聚焦一个清晰目标，并为新功能或修复补充对应单元测试。
3. 提交信息推荐使用 Conventional Commits 前缀：`feat:`、`fix:`、`docs:`、`test:`、`refactor:`、`chore:`。
4. 按 PR 模板勾选核查项并说明测试结果；若发现安全隐患，请勿提公开 Issue/PR，请按 [SECURITY.md](SECURITY.md) 私密上报。
