# 安装、真实行情拉取与配置指南（Configuration）

## 1. 按需安装依赖

```bash
# 仅体验 Web 工作台 + 5 秒离线合成演示（推荐新手）
pip install -e ".[ui]"

# 需要本地拉取真实 A 股日线（baostock / akshare）
pip install -e ".[ui,data]"

# 需要作为 FastMCP 工具服务接入外部 Agent
pip install -e ".[mcp]"

# 开发与测试全套依赖（pytest / httpx / ruff）
pip install -e ".[dev,ui,data]"
```

---

## 2. 启动方式与本地真实 A 股行情

```bash
# 5 秒零配置离线演示（自动生成固定种子合成行情并启动 Web 工作台）
alphaforge demo --launch-ui --port 8000

# 按需在本地拉取真实沪深 300 日线（遵守数据源条款，真实行情不进入 Git 仓库）
alphaforge fetch --source baostock --universe csi300 --start 2024-01-01 --end 2026-12-25

# 启动 Web 工作台（默认绑定本机 127.0.0.1:8000）
alphaforge ui --port 8000

# 如需源码目录直接启动（Windows PowerShell）
$env:PYTHONPATH = "src"
python -m alphaforge.web --host 127.0.0.1 --port 8000

# 兼容旧版 Streamlit 看板
alphaforge ui --legacy-streamlit --port 8501
```

---

## 3. 可选大模型接入（零 API 锁定）

不配置大模型也可完整使用诊股、6 项交易纪律、智选榜、因子回测、影响预览、入池/回滚与盘后日报。如需开启「AI 追问」，支持任意 OpenAI 兼容接口（本地 `Ollama` / `vLLM` / `Qwen3.5` 或云端/中转 API）：

| 环境变量 | 说明 | 默认值 |
| :--- | :--- | :--- |
| `OPENAI_BASE_URL` | OpenAI 兼容接口地址（以 `/v1` 结尾） | `http://127.0.0.1:8000/v1` |
| `OPENAI_API_KEY` | 服务端密钥（前端留空时使用；此时禁止客户端覆盖 `base_url`） | 无 |
| `ALPHAFORGE_MODEL` | 默认模型 ID | `Qwen/Qwen3.5-4B` |

- **协议兼容（`/v1/chat/completions` 与 `/v1/responses`）**：内置 `OpenAICompatBackend` 默认 `api_mode="auto"`，仅在服务端明确返回端点不支持（`405` / 端点级 `404`/`501`）时安全回退至 `/v1/responses` 并按 `(base_url, model)` 缓存，兼容仅开放 `/v1/responses` 的 Codex / CC Switch 中转，同时关闭 SDK 自动重试（`max_retries=0`）避免重复计费。
- **前端临时密钥**：在网页右上角「设置」中填写的 API Key 仅保存于当前标签页 `sessionStorage`，关闭页面即清除。

---

## 4. 安全与部署环境变量

| 环境变量 | 说明 |
| :--- | :--- |
| `ALPHAFORGE_API_TOKEN` | 启用写入与高开销接口的 `Authorization: Bearer <token>` 鉴权；当 `--host` 绑定非本机地址时**强制要求**配置此项，否则拒绝启动 |
| `ALPHAFORGE_CORS_ORIGINS` | 额外允许的跨域来源（逗号分隔）；默认仅允许 `localhost` / `127.0.0.1` |
| `ALPHAFORGE_ALLOW_CUSTOM_WEBHOOK_HOSTS` | 额外允许的盘后日报 Webhook 域名（逗号分隔）；默认仅放行飞书、企业微信、钉钉、Slack、Discord 官方 HTTPS:443 域名，并拒绝内网 IP 与 3xx 重定向 |
| `ALPHAFORGE_DATA_DIR` | 指定 SQLite 运行数据目录（`cockpit_user.db` / `cockpit_ledger.db`）；默认解析为绝对路径 `<repo_root>/runs`，不受启动目录 CWD 影响 |

---

## 5. CLI 与 FastMCP 常用命令

```bash
# 个股体检 JSON（含 0-100 评分、置信区间与加减分归因）
alphaforge score 600519.SH --as-of latest

# 同类更优替代选股（以 000001.SZ 为锚点，强化低波动维度）
alphaforge recommend --style defensive_value --anchor 000001.SZ --improve-dim volatility

# 生成盘后 Markdown 体检日报
alphaforge digest --style defensive_value --as-of latest

# 启动标准 FastMCP Server（暴露 score_stock / recommend_stocks / backtest_dsl / residual_repair 等确定性工具）
python -m alphaforge.harness.mcp_server
```
