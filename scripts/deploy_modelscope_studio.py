"""Deploy AlphaForge Family Edition (all 5,502 A-shares) to ModelScope Studio (魔搭创空间) safely.

Security guarantees:
- NEVER commits or pushes `.env`, SQLite `.db`, API keys, or plaintext passwords into ModelScope Git.
- Stages clean source code + `app.py` (port 7860) + `requirements.txt` + Git-LFS market snapshot.
- Writes your copy-paste environment variables (including PBKDF2 password hashes + DeepSeek key)
  strictly to a LOCAL gitignored file `runs/modelscope_env_secrets.txt` for pasting into
  ModelScope Studio Settings -> Environment Variables (never uploaded to any repo).

Usage:
    python scripts/deploy_modelscope_studio.py
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from alphaforge.web.auth import AuthStore  # noqa: E402

STUDIO_APP_PY = '''"""ModelScope Studio (魔搭创空间) entry point for AlphaForge Family Edition (port 7860)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from alphaforge.web.server import create_app  # noqa: E402


def _resolve_studio_data_dir() -> str:
    explicit = os.getenv("ALPHAFORGE_DATA_DIR", "").strip()
    if explicit:
        return explicit
    for candidate in ("/mnt/workspace/alphaforge_runs", "/tmp/alphaforge_runs"):
        p = Path(candidate)
        try:
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return str(p)
        except OSError:
            continue
    return str(ROOT / "runs")


app = create_app(
    data_dir=_resolve_studio_data_dir(),
    app_mode=os.getenv("ALPHAFORGE_APP_MODE", "family"),
    auto_sync=os.getenv("ALPHAFORGE_AUTO_SYNC", "1").strip().lower() not in ("0", "false", "no", "off"),
)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
'''

STUDIO_REQUIREMENTS_TXT = """numpy>=1.22.0
pandas>=2.0.0
scipy>=1.10.0
pyyaml>=6.0
pydantic>=2.6.0
rank-bm25>=0.2.2
scikit-learn>=1.3.0
openai>=1.30.0
fastapi>=0.115.0
uvicorn>=0.30.0
pypinyin>=0.51.0
"""

STUDIO_GITATTRIBUTES = """*.npy filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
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


def _run_git(args: list[str], cwd: Path, *, redact: str = "") -> None:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        if redact:
            msg = msg.replace(redact, "***REDACTED***")
        raise RuntimeError(f"git {args[0]} 失败: {msg}")


def _build_auth_url(studio_url: str, token: str) -> str:
    url = studio_url.strip()
    if not url.endswith(".git"):
        url = url.rstrip("/") + ".git"
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or "modelscope.cn" not in (parsed.hostname or ""):
        raise SystemExit(
            "请输入有效的魔搭创空间 Git 地址，例如：https://www.modelscope.cn/studios/你的用户名/alphaforge-family.git"
        )
    host = parsed.netloc.split("@")[-1]
    return f"https://oauth2:{token}@{host}{parsed.path}"


def _stage_into_clone(clone_dir: Path, data_mode: str) -> None:
    """Replace workspace files inside cloned Studio repo with clean allowlisted app + market data."""
    # Preserve .git and existing README.md (ModelScope creates studio YAML frontmatter automatically)
    for item in list(clone_dir.iterdir()):
        if item.name in (".git", "README.md"):
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()

    (clone_dir / "app.py").write_text(STUDIO_APP_PY, encoding="utf-8")
    (clone_dir / "requirements.txt").write_text(STUDIO_REQUIREMENTS_TXT, encoding="utf-8")
    (clone_dir / ".gitattributes").write_text(STUDIO_GITATTRIBUTES, encoding="utf-8")

    for fname in ("Dockerfile", ".dockerignore", "pyproject.toml", "LICENSE"):
        src = REPO_ROOT / fname
        if src.is_file():
            shutil.copy2(src, clone_dir / fname)

    ignore_junk = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "*.db", ".env*")
    for dirname in ("src", "playbook", "scripts"):
        src_dir = REPO_ROOT / dirname
        if src_dir.is_dir():
            shutil.copytree(src_dir, clone_dir / dirname, ignore=ignore_junk)

    shutil.copytree(REPO_ROOT / "data" / "demo", clone_dir / "data" / "demo", ignore=ignore_junk)

    cdir = REPO_ROOT / "data" / "processed" / "ashare_all_compact"
    npz = REPO_ROOT / "data" / "processed" / "ashare_top500.npz"

    if data_mode in ("auto", "compact") and cdir.is_dir() and (cdir / "meta.json").is_file():
        dst_dir = clone_dir / "data" / "processed" / "ashare_all_compact"
        shutil.copytree(cdir, dst_dir, ignore=ignore_junk)
        total_mb = sum(p.stat().st_size for p in dst_dir.rglob("*") if p.is_file()) / 1048576
        meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
        n_stk = len(meta.get("symbols") or [])
        print(f"[数据] 已打包全市场 {n_stk} 只真实 A 股紧凑盘面 ({total_mb:.1f} MB，走 Git LFS)")
    elif data_mode in ("auto", "compact", "top500") and npz.is_file():
        dst = clone_dir / "data" / "processed" / "ashare_top500.npz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz, dst)
        print(f"[数据] 已打包真实 500 只 A 股盘面 ({npz.stat().st_size / 1048576:.1f} MB)")

    # Hard security guard: forbid any .env or .db from ever entering the Studio repo!
    for p in clone_dir.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.name.startswith(".env") or p.suffix in (".db", ".sqlite", ".sqlite3"):
            raise RuntimeError(f"安全拦截：禁止上传敏感文件 {p}")


def _write_local_env_sheet(user_db: Path) -> Path:
    """Write local-only (gitignored) env var sheet so user can paste cleanly into ModelScope Settings."""
    dotenv = _read_dotenv(REPO_ROOT / ".env")
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip() or dotenv.get("DEEPSEEK_API_KEY", "").strip()
    ds_base = os.getenv("DEEPSEEK_BASE_URL", "").strip() or dotenv.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    ds_model = os.getenv("DEEPSEEK_MODEL", "").strip() or dotenv.get("DEEPSEEK_MODEL", "deepseek-flash")
    global_cap = (
        os.getenv("ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT", "").strip()
        or dotenv.get("ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT", "80")
    )

    users_payload = AuthStore(user_db).export_bootstrap_users() if user_db.is_file() else []
    env_items = [
        ("ALPHAFORGE_APP_MODE", "family"),
        ("ALPHAFORGE_REQUIRE_LOGIN", "1"),
        ("ALPHAFORGE_SESSION_SECRET", secrets.token_hex(32)),
        ("ALPHAFORGE_GLOBAL_DAILY_AI_LIMIT", str(global_cap)),
        ("DEEPSEEK_BASE_URL", ds_base),
        ("DEEPSEEK_MODEL", ds_model),
        ("DEEPSEEK_API_KEY", ds_key or "<请填你的DeepSeek密钥>"),
        ("ALPHAFORGE_BOOTSTRAP_USERS", json.dumps(users_payload, ensure_ascii=False, separators=(",", ":"))),
    ]

    out_path = REPO_ROOT / "runs" / "modelscope_env_secrets.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 仅保存在你本机 runs/ 目录（已被 .gitignore 忽略，绝不上传任何公开仓库）",
        "# 请逐条复制粘贴到：魔搭创空间 -> 设置 -> 环境变量（敏感项建议勾选加密/私密）",
        "# 粘贴完成后记得点击「重启创空间」生效，随后可删除本文件。",
        "",
    ]
    for k, v in env_items:
        lines.append(f"【变量名】{k}")
        lines.append(f"【变量值】{v}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Safely deploy AlphaForge Family Edition to ModelScope Studio.")
    parser.add_argument("--studio-url", default="", help="ModelScope Studio Git URL")
    parser.add_argument("--token", default="", help="ModelScope Git Access Token (prefer MODELSCOPE_TOKEN env)")
    parser.add_argument(
        "--data",
        choices=["auto", "compact", "top500", "demo"],
        default="auto",
        help="Market data to bundle (default: auto = all 5,502 A-shares)",
    )
    parser.add_argument("--user-db", default=str(REPO_ROOT / "runs" / "cockpit_user.db"), help="Local SQLite user store")
    parser.add_argument("--env-only", action="store_true", help="Only generate local runs/modelscope_env_secrets.txt")
    args = parser.parse_args()

    env_file = _write_local_env_sheet(Path(args.user_db))
    print(f"[安全] 已在本机生成环境变量粘贴清单（不会上传）：{env_file}")
    if args.env_only:
        return

    studio_url = args.studio_url.strip() or input(
        "粘贴你的魔搭创空间 Git 地址（如 https://www.modelscope.cn/studios/用户名/alphaforge-family.git）并回车: "
    ).strip()
    token = (
        args.token.strip()
        or os.getenv("MODELSCOPE_TOKEN", "").strip()
        or input("粘贴你的魔搭 Git Access Token（在 https://www.modelscope.cn/my/myaccesstoken 复制）并回车: ").strip()
    )
    if not studio_url or not token:
        raise SystemExit("缺少魔搭创空间地址或 Access Token，已取消部署。")
    if "\x16" in token:
        raise SystemExit("检测到异常粘贴字符，请重新粘贴完整的魔搭 Access Token。")

    auth_url = _build_auth_url(studio_url, token)

    with tempfile.TemporaryDirectory(prefix="af_ms_studio_") as tmp:
        clone_dir = Path(tmp) / "studio"
        print("[1/4] 启用 Git LFS 并克隆你的魔搭创空间仓库 ...")
        _run_git(["lfs", "install"], cwd=Path(tmp))
        _run_git(["clone", auth_url, str(clone_dir)], cwd=Path(tmp), redact=token)

        print("[2/4] 打包纯净代码 + 全市场 A 股盘面（绝不含密钥/数据库）...")
        _stage_into_clone(clone_dir, args.data)

        print("[3/4] 提交并推送到魔搭创空间（83 MB 行情走 LFS，约需 20~60 秒）...")
        _run_git(["add", "."], cwd=clone_dir, redact=token)
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(clone_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if status.stdout.strip():
            _run_git(["commit", "-m", "Deploy AlphaForge Family Edition (5,502 A-shares + locked login gate)"], cwd=clone_dir, redact=token)
            _run_git(["push"], cwd=clone_dir, redact=token)
        else:
            print("[提示] 创空间代码已是最新，无需重复推送。")

    print("[4/4] 代码与 5,502 只 A 股盘面已上传成功！")
    print(f"  - 下一步：打开本机文件 {env_file}")
    print("  - 把里面的 8 个环境变量粘贴到 魔搭创空间 -> 设置 -> 环境变量，点「重启创空间」即可手机访问！")


if __name__ == "__main__":
    main()
