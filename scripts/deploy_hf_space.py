"""Deploy AlphaForge Family Edition to a Hugging Face Docker Space safely from your local PC.

Security guarantees:
- NEVER commits or uploads `.env`, SQLite `.db`, API keys, or plaintext passwords into any repo.
- Reads local `.env` (DeepSeek key) and local `runs/cockpit_user.db` (PBKDF2 password hashes only)
  and writes them exclusively into Hugging Face Space encrypted Secrets.
- Uploads only clean source files + optional market snapshot (`ashare_top500.npz` or compact panel).

Usage:
    python scripts/deploy_hf_space.py --space-name alphaforge-family
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from alphaforge.web.auth import AuthStore  # noqa: E402

SPACE_README_TEMPLATE = """---
title: 家享诊股 (AlphaForge Family)
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# 家享诊股 · AlphaForge Family Edition

Mobile-first A-share conservative stock check & server-funded DeepSeek AI advisor.
Protected by `ALPHAFORGE_REQUIRE_LOGIN=1` full-site authentication.
"""


def _read_dotenv(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def _validate_hf_token(raw: str) -> str:
    tok = (raw or "").strip().strip('"').strip("'")
    if "\x16" in tok:
        raise SystemExit(
            "检测到无效控制字符（Ctrl+V 粘贴异常）。请直接重新粘贴 hf_ 开头的完整令牌，或先运行：$env:HF_TOKEN='hf_你的令牌'"
        )
    if not re.fullmatch(r"hf_[A-Za-z0-9]{16,}", tok):
        raise SystemExit(
            "令牌格式不正确：请粘贴以 hf_ 开头的 Hugging Face Access Token（注意不要粘贴账号密码或多余文字）。"
        )
    return tok


def _resolve_hf_token(explicit: Optional[str]) -> str:
    if explicit and explicit.strip():
        return _validate_hf_token(explicit)
    for env_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val:
            return _validate_hf_token(val)
    cache_file = Path.home() / ".cache" / "huggingface" / "token"
    if cache_file.is_file():
        cached = cache_file.read_text(encoding="utf-8").strip()
        if cached:
            return _validate_hf_token(cached)
    print("请在 https://huggingface.co/settings/tokens 创建一个带 Write 权限的 Access Token（hf_...）。")
    # Use input() rather than getpass() so Windows PowerShell 5.1 supports Ctrl+V cleanly
    token = input("粘贴你的 Hugging Face Write Token（支持 Ctrl+V 或右键粘贴）并回车: ").strip()
    if not token:
        raise SystemExit("未提供 Hugging Face Token，已取消部署。")
    return _validate_hf_token(token)


def _stage_clean_bundle(stage_dir: Path, data_mode: str) -> None:
    """Copy strictly allowlisted clean code + market snapshot; never copy secrets or DBs."""
    (stage_dir / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")
    for fname in ("Dockerfile", ".dockerignore", "pyproject.toml", "LICENSE"):
        src = REPO_ROOT / fname
        if src.is_file():
            shutil.copy2(src, stage_dir / fname)

    ignore_junk = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "*.db", ".env*")
    for dirname in ("src", "playbook", "scripts"):
        src_dir = REPO_ROOT / dirname
        if src_dir.is_dir():
            shutil.copytree(src_dir, stage_dir / dirname, ignore=ignore_junk)

    shutil.copytree(REPO_ROOT / "data" / "demo", stage_dir / "data" / "demo", ignore=ignore_junk)

    cdir = REPO_ROOT / "data" / "processed" / "ashare_all_compact"
    npz = REPO_ROOT / "data" / "processed" / "ashare_top500.npz"

    if data_mode in ("auto", "compact") and cdir.is_dir() and (cdir / "meta.json").is_file():
        dst_dir = stage_dir / "data" / "processed" / "ashare_all_compact"
        shutil.copytree(cdir, dst_dir, ignore=ignore_junk)
        total_mb = sum(p.stat().st_size for p in dst_dir.rglob("*") if p.is_file()) / 1048576
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        n_stk = len(meta.get("symbols") or meta.get("ts_codes") or [])
        print(f"[数据] 已打包全市场 {n_stk} 只真实 A 股紧凑盘面 (ashare_all_compact, {total_mb:.1f} MB)")
    elif data_mode in ("auto", "compact", "top500") and npz.is_file():
        dst = stage_dir / "data" / "processed" / "ashare_top500.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz, dst)
        print(f"[数据] 已打包真实 500 只 A 股盘面 ({npz.stat().st_size / 1048576:.1f} MB)")
    elif data_mode != "demo":
        print("[数据] 未找到本地真实盘面，将使用内置演示数据。")

    # Final safety guard: make sure no .env or .db ever sneaked into staging
    for p in stage_dir.rglob("*"):
        if p.name.startswith(".env") or p.suffix in (".db", ".sqlite", ".sqlite3"):
            raise RuntimeError(f"安全拦截：禁止上传敏感文件 {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely deploy AlphaForge Family Edition to Hugging Face Spaces.")
    parser.add_argument("--space-name", default="alphaforge-family", help="Target Space name (default: alphaforge-family)")
    parser.add_argument("--owner", default="", help="HF username/org (defaults to token owner)")
    parser.add_argument(
        "--data",
        choices=["auto", "compact", "top500", "demo"],
        default="auto",
        help="Market data to bundle (default: auto = all 5,500+ A-shares if exported, else top500)",
    )
    parser.add_argument("--private", action="store_true", help="Make Space private (requires HF login for visitors)")
    parser.add_argument("--token", default="", help="Optional HF Write token (prefer HF_TOKEN env or prompt)")
    parser.add_argument("--user-db", default=str(REPO_ROOT / "runs" / "cockpit_user.db"), help="Local SQLite user store")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("请先安装 huggingface_hub：pip install huggingface_hub") from exc

    token = _resolve_hf_token(args.token)
    api = HfApi(token=token)
    who = api.whoami()
    owner = args.owner.strip() or str(who.get("name") or "")
    if not owner:
        raise SystemExit("无法识别 Hugging Face 用户名，请检查 Token。")
    repo_id = f"{owner}/{args.space_name.strip()}"

    dotenv = _read_dotenv(REPO_ROOT / ".env")
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip() or dotenv.get("DEEPSEEK_API_KEY", "").strip()
    ds_base = os.getenv("DEEPSEEK_BASE_URL", "").strip() or dotenv.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    ds_model = os.getenv("DEEPSEEK_MODEL", "").strip() or dotenv.get("DEEPSEEK_MODEL", "deepseek-flash")
    global_cap = (
        os.getenv("ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT", "").strip()
        or dotenv.get("ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT", "80")
    )

    db_path = Path(args.user_db)
    if not db_path.is_file():
        raise SystemExit(f"未找到本地账号数据库 {db_path}，请先用 `alphaforge user add` 创建账号。")
    users_payload = AuthStore(db_path).export_bootstrap_users()
    if not users_payload:
        raise SystemExit("本地账号库为空，请先创建管理员与家人账号。")

    print(f"[1/4] 创建/检查 Hugging Face Space: {repo_id} (private={args.private}) ...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=bool(args.private),
        exist_ok=True,
    )

    print(f"[2/4] 写入加密 Space Secrets（含 {len(users_payload)} 个哈希账号，全程不入仓库）...")
    secrets_map = {
        "ALPHAFORGE_APP_MODE": "family",
        "ALPHAFORGE_REQUIRE_LOGIN": "1",
        "ALPHAFORGE_SESSION_SECRET": secrets.token_hex(32),
        "ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT": str(global_cap),
        "ALPHAFORGE_BOOTSTRAP_USERS": json.dumps(users_payload, ensure_ascii=False, separators=(",", ":")),
        "DEEPSEEK_BASE_URL": ds_base,
        "DEEPSEEK_MODEL": ds_model,
    }
    if ds_key:
        secrets_map["DEEPSEEK_API_KEY"] = ds_key
    else:
        print("[提示] 本地 .env 中未检测到 DEEPSEEK_API_KEY，跳过写入该项（可稍后在 Space Settings 补充）。")

    for k, v in secrets_map.items():
        api.add_space_secret(repo_id=repo_id, key=k, value=v)

    print("[3/4] 打包纯净代码与行情快照并上传至 Space ...")
    with tempfile.TemporaryDirectory(prefix="af_hf_stage_") as tmp:
        stage_dir = Path(tmp)
        _stage_clean_bundle(stage_dir, args.data)
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy AlphaForge Family Edition (locked login gate)",
            delete_patterns=["*.py", "src/**", "data/**"],
        )

    subdomain = f"{owner}-{args.space_name.strip()}".lower().replace("_", "-").replace(".", "-")
    print("[4/4] 上传完成！Hugging Face 正在构建 Docker 容器（约 2~3 分钟）。")
    print(f"  - 构建状态页：https://huggingface.co/spaces/{repo_id}")
    print(f"  - 手机直连地址（发给父母用这条）：https://{subdomain}.hf.space")
    print("  - 建议：部署成功后可前往 https://huggingface.co/settings/tokens 撤销临时 Write Token。")


if __name__ == "__main__":
    main()
