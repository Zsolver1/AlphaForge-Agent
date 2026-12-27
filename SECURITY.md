# Security Policy

## 报告安全漏洞

如果你在 AlphaForge-Agent 中发现了安全隐患（如 SSRF 绕过、鉴权缺陷、DSL 沙箱逃逸或密钥泄露风险），**请勿直接提交公开 Issue**。

请通过以下私密方式反馈：
- 使用 GitHub 仓库的 **Security Advisories（Report a vulnerability）** 功能提交私密报告；
- 报告中请附带复现步骤、受影响接口/文件及建议修复方向。

我们会在确认问题后优先修复，并在发布补丁后再公开说明。

---

## 安全边界与内置防护机制

AlphaForge-Agent 默认面向**个人或受控内网量化研究环境**设计，内置以下工程防护措施（详见 `tests/test_web_http.py` 回归测试）：

1. **绑定与鉴权边界**：
   - Web 服务默认仅监听 `127.0.0.1`，默认 CORS 仅放行 `localhost` / `127.0.0.1`。
   - 当 `--host` 绑定到非本机地址（如 `0.0.0.0`）时，启动入口会检查 `ALPHAFORGE_API_TOKEN`，未设置则拒绝启动；开启后所有写入与高开销接口强制校验 `Authorization: Bearer <token>`。
2. **密钥与凭据保护**：
   - 浏览器端输入的 API Key 与访问口令仅保存在当前标签页 `sessionStorage`，关闭页面自动清除，不写入仓库或 `localStorage`。
   - 当 `/api/v1/ai/ask` 使用服务端 `OPENAI_API_KEY` 时，禁止客户端覆盖 `base_url`，防止服务端密钥被重定向至第三方服务器。
3. **Webhook SSRF 防护**：
   - 盘后日报 Webhook 推送仅允许 `https://` 且标准 `443` 端口，禁止 URL 内嵌凭据，默认仅放行已知官方机器人域名（可通过 `ALPHAFORGE_ALLOW_CUSTOM_WEBHOOK_HOSTS` 显式扩展）。
   - 解析全部 DNS A/AAAA 记录并拦截私网、回环、链路本地及保留 IP，使用已验证 IP 固定建立 TCP 连接并校验原域名 TLS/SNI，同时禁用环境代理与 3xx 重定向。
4. **公式执行安全**：
   - 量化表达式采用白名单 AST 解释器，禁止 Python `eval`/`exec`、属性访问与任意函数调用，并对时间窗口参数校验正整数。

---

## 重要说明与非保证项

- 通过单元与安全回归测试（28 项）**不等同于正式的第三方渗透测试或生产级安全认证**。
- 如需公网部署，请在反向代理（Nginx / Caddy / Cloudflare Tunnel）层叠加 HTTPS 终止、IP 限流与独立身份认证，切勿将未加反代保护的本地端口直接暴露至公网。
- 本仓库代码按 [MIT License](LICENSE) 开源，不分发任何第三方真实行情数据，用户本地拉取行情需自行遵守数据源服务条款。
