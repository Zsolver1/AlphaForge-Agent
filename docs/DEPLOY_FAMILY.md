# 父母极简手机版部署指南（家享诊股 · DeepSeek 托管限额版）

AlphaForge-Agent 同时提供两套互补界面：
- **版本 1（专业量化研究版 `/`)**：完整三栏桌面工作台、因子回测、影响预览、版本回滚与评测。
- **版本 2（父母极简手机版 `/family`）**：专为手机微信浏览器设计的清爽大字版，采用透明的 **6 项稳健规则（防 ST/亏损/追高/高波/暴炒）**、**绿黄红信号卡片**、**一键大字模式**、**稳健参考榜**与**服务端托管 DeepSeek AI 顾问**。

---

## 1. 本地创建父母账号与配置 DeepSeek

你的 DeepSeek 余额密钥只保存在服务端环境变量中，**父母完全不需要配置任何 API**：

```powershell
# 1) 创建管理员账号和父母账号（设置每人每日提问上限）
alphaforge user add admin --name 管理员 --password 你的管理密码 --role admin --daily-limit 100
alphaforge user add mama --name 妈妈 --password 家人密码 --role member --daily-limit 20
alphaforge user add baba --name 爸爸 --password 家人密码 --role member --daily-limit 20

# 2) 配置 DeepSeek API（仅保存在当前终端或平台 Secrets，绝不写入 Git）
$env:DEEPSEEK_API_KEY = "sk-你的DeepSeek密钥"
$env:DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
$env:DEEPSEEK_MODEL = "deepseek-flash"
$env:ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT = "100"

# 3) 启动服务：访问 http://127.0.0.1:8000/family 体验手机版（或 --mode family 让 / 直接展示手机版）
alphaforge ui --port 8000
```

- **调用防刷三重保护**：① 账号级每日次数上限（如 20 次/天）；② 全站每日总硬封顶（默认 100 次/天）；③ 单账号 8 秒冷却防长辈连点重复扣次；④ 若上游模型超时/失败自动退还当次额度。
- **账号管理**：用 `admin` 账号在手机版右上角点「管理」，可直接增删改父母账号、调整每日额度、停用账号或一键刷新磁盘盘面。

---

## 2. 本机 30 秒试用：一键 Cloudflare Tunnel 发给父母（推荐先试）

先不用折腾云服务器，直接用本机挂一条临时公网 HTTPS 链接发到微信给父母试看：

```powershell
# 首次使用安装 cloudflared（Windows 一行命令）
winget install --id Cloudflare.cloudflared

# 一键同时启动父母手机版（127.0.0.1:8000）与 Cloudflare 公网 HTTPS 隧道
.\scripts\start_family_tunnel.ps1
```

终端会出现一条 `https://xxxx.trycloudflare.com` 链接，直接发给父母即可；按 `Ctrl+C` 会自动清理隧道与本地服务。

> **添加到手机桌面（像原生 App 一样全屏打开）**：
> - **苹果 iPhone（Safari 打开链接）**：点底部「分享」按钮 → 选择 **添加到主屏幕** → 桌面直接出现红色「涨」字图标，全屏打开无地址栏。
> - **安卓手机（Chrome / Edge / 系统浏览器打开）**：点右上角菜单 `⋮` → 选择 **添加到主屏幕 / 安装应用**。

---

## 3. 长期免费挂公网（推荐：阿里云魔搭社区 ModelScope 创空间 · 国内手机免梯子秒开）

> 注：Hugging Face Spaces 现已对免费 Docker 空间要求 PRO 订阅；**魔搭社区创空间仍免费提供 2 核 16G CPU，且国内手机无需翻墙直连秒开**。

1. 打开 [魔搭社区创空间](https://www.modelscope.cn/studios)（支付宝/淘宝/手机号登录）→ 点 **创建创空间**：
   - 选 **编程式创建** → SDK 选 **Gradio**（或 Docker），硬件选免费 **CPU Basic（2核16G）**，空间名填 `alphaforge-family`，选 **公开**（我们的应用自带全站登录锁 `ALPHAFORGE_REQUIRE_LOGIN=1`，陌生人无账号进不去）。
2. 打开 [魔搭访问令牌](https://www.modelscope.cn/my/myaccesstoken) 复制 **Git Access Token**。
3. 在你本机仓库根目录运行一键部署脚本（自动打包纯净代码 + **5,502 只真实 A 股**推送到魔搭，并在本机生成 gitignored 的 `runs/modelscope_env_secrets.txt` 环境变量清单，**绝不上传任何密码或 API Key**）：

```powershell
python scripts/deploy_modelscope_studio.py
```

4. 打开本机生成的 `runs/modelscope_env_secrets.txt`，把里面的 8 项变量粘贴到魔搭创空间的 **设置 → 环境变量**，点击 **重启创空间**，等 1~2 分钟即可把创空间网址发给父母使用！

---

## 3B. 海外备选（Render Free / Hugging Face PRO）

### 方式 A：本机一键安全部署（自动打包 500 只真实 A 股 + 写入加密 Secrets，绝不泄漏密码/密钥）

1. 打开 [Hugging Face Access Tokens](https://huggingface.co/settings/tokens) 创建一个 **Write** 权限临时 Token（`hf_...`）。
2. 在本机仓库根目录运行一键部署脚本（会读取你本机 `.env` 的 DeepSeek Key 与本地 `runs/cockpit_user.db` 的 PBKDF2 密码哈希，**只写入 HF 加密 Secrets，绝不写入任何公开代码或 GitHub**）：

```powershell
python scripts/deploy_hf_space.py --space-name alphaforge-family
```

3. 构建完成后（约 2~3 分钟），直接把终端输出的直连网址 `https://<你的用户名>-alphaforge-family.hf.space` 发给父母即可（父母无需注册 HF 账号，且已自动开启 `ALPHAFORGE_REQUIRE_LOGIN=1` 全站登录锁）。部署完成后可顺手去 HF 网页撤销刚才的临时 Write Token。

### 方式 B：手动网页创建 Space

1. 注册/登录 [Hugging Face](https://huggingface.co/) → 点击 **New Space** → SDK 选择 **Docker（Blank）**，硬件选免费 **CPU basic（2 vCPU / 16 GB RAM）**。
2. 将本仓库代码推送或关联至该 Space（仓库根目录已自带适配 UID 1000 与端口 `7860` 的 `Dockerfile`）。
3. 在 Space 的 **Settings → Variables and secrets** 中添加以下 **Secrets**：
   - `ALPHAFORGE_APP_MODE` = `family`（访问根路径直接呈现父母极简手机版，专业写接口自动锁定）
   - `ALPHAFORGE_REQUIRE_LOGIN` = `1`（**推荐开启**：Public Space 对外只显示家庭登录页，父母无需注册 Hugging Face 账号，陌生人无账号连免费看盘也进不去）
   - `ALPHAFORGE_SESSION_SECRET` = 任意 32 位以上随机字符串（用于签名 30 天免重复登录 Cookie）
   - `DEEPSEEK_API_KEY` = `sk-你的DeepSeek密钥`
   - `DEEPSEEK_MODEL` = `deepseek-flash`
   - `ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT` = `80`
   - `ALPHAFORGE_BOOTSTRAP_USERS` = 容器启动自动初始化的账号 JSON，例如：
     ```json
     [
       {"username": "admin", "name": "管理员", "password": "强密码1", "role": "admin", "daily_limit": 80},
       {"username": "mama", "name": "妈妈", "password": "简单密码2", "role": "member", "daily_limit": 20},
       {"username": "baba", "name": "爸爸", "password": "简单密码3", "role": "member", "daily_limit": 20}
     ]
     ```
4. 构建完成后即可获得永久免费 HTTPS 链接（如 `https://你的用户名-alphaforge-family.hf.space`），直接发到微信家庭群；父母点开即可免费查股看红绿灯体检，登录一次账号后即可直接用 DeepSeek 大白话顾问和个人自选股。

---

## 4. 全 A 股超轻量导出与每日免费增量更新

```powershell
# 1) 将本地全量 SQLite（5,500+ 只 A 股）导出为超轻量 float32 + mmap 目录（常驻内存约 30-60 MB）
python scripts/sync_ashare_daily.py --export-from-db data/raw/a_share_daily.db --out-dir data/processed/ashare_all_compact --days 320

# 2) 每个交易日 15:10 后一键免费增量同步全市场 5,300+ 只最新收盘价并热重载网页（~3 秒）
python scripts/sync_ashare_daily.py --sync-today --panel-dir data/processed/ashare_all_compact --reload-url http://127.0.0.1:8000/api/v1/market/reload
```
