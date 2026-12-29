"""Deploy AlphaForge Family Edition to ModelScope Studio (魔搭创空间) safely.

Supports two modes:
1. Recommended Private-Dataset mode (`--private-dataset <owner>/<dataset>`):
   - Uploads your 5,502 A-share compact panel ONLY to your **Private** ModelScope Dataset.
   - Uploads ONLY clean open-source code to the Public Studio (and purges old data blobs from Studio
     Git history cleanly via `--purge-history`, enabled by default in private-dataset mode).
   - At runtime, `app.py` downloads the private dataset once into persistent `/mnt/workspace` (or `/tmp`)
     using encrypted `MODELSCOPE_DATASET_ID` + `MODELSCOPE_READ_TOKEN`, then keeps it up to date daily
     via zero-dep 15:15 Tencent live auto-sync!
2. Self-contained Studio mode (omit `--private-dataset`):
   - Bundles clean code + compact panel directly inside the Studio repo via Git LFS.

Security guarantees:
- NEVER commits or pushes `.env`, SQLite `.db`, API keys, or plaintext passwords into any repo.
- Writes copy-paste env hints strictly to a LOCAL gitignored file `runs/modelscope_env_secrets.txt`.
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

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import uvicorn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from alphaforge.web.server import create_app  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alphaforge.studio")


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


def _find_compact_dir(base: Path) -> Optional[Path]:
    for cand in (base / "ashare_all_compact", base):
        if cand.is_dir() and (cand / "meta.json").is_file():
            return cand.resolve()
    return None


def _ensure_private_dataset_panel(data_dir: str) -> Optional[str]:
    """Optionally download baseline 5,502 A-share compact panel from a Private ModelScope Dataset."""
    dataset_id = os.getenv("MODELSCOPE_DATASET_ID", "").strip()
    if not dataset_id:
        return None

    cache_root = Path(data_dir) / "private_market"
    existing = _find_compact_dir(cache_root)
    if existing is not None:
        logger.info("Using cached private market panel: %s", existing)
        return str(existing)

    token = (
        os.getenv("MODELSCOPE_READ_TOKEN", "").strip()
        or os.getenv("MODELSCOPE_API_TOKEN", "").strip()
        or os.getenv("MODELSCOPE_TOKEN", "").strip()
    )
    cache_root.mkdir(parents=True, exist_ok=True)

    # Method 1: Preinstalled ModelScope Hub SDK (fast internal Alibaba Cloud download)
    try:
        from modelscope.hub.api import HubApi
        from modelscope.hub.snapshot_download import dataset_snapshot_download

        if token:
            HubApi().login(token)
        logger.info("Downloading private dataset %s via ModelScope SDK...", dataset_id)
        dl_dir = Path(dataset_snapshot_download(dataset_id, local_dir=str(cache_root)))
        found = _find_compact_dir(dl_dir) or _find_compact_dir(cache_root)
        if found is not None:
            logger.info("Private market panel ready: %s", found)
            return str(found)
    except Exception as exc:
        safe_err = str(exc).replace(token, "***") if token else str(exc)
        logger.warning("ModelScope SDK download fallback (%s); trying git-lfs clone...", safe_err)

    # Method 2: Git LFS clone fallback (token strictly redacted on error)
    try:
        clean_id = dataset_id.strip("/")
        auth_prefix = f"oauth2:{token}@" if token else ""
        url = f"https://{auth_prefix}www.modelscope.cn/datasets/{clean_id}.git"
        clone_dst = cache_root / "repo_dl"
        subprocess.run(["git", "lfs", "install"], check=False, capture_output=True)
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(clone_dst)],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            found = _find_compact_dir(clone_dst)
            if found is not None:
                logger.info("Private market panel ready via git-lfs: %s", found)
                return str(found)
        else:
            err = (proc.stderr or "").replace(token, "***") if token else (proc.stderr or "")
            logger.error("Private dataset git clone failed: %s", err[:300])
    except Exception as exc:
        safe_err = str(exc).replace(token, "***") if token else str(exc)
        logger.error("Private dataset download error: %s", safe_err)
    return None


_DATA_DIR = _resolve_studio_data_dir()
_BASELINE_PANEL = _ensure_private_dataset_panel(_DATA_DIR)

app = create_app(
    data_path=_BASELINE_PANEL,
    data_dir=_DATA_DIR,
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

PRIVATE_DATASET_README = """# AlphaForge Private A-Share Baseline Panel

Private baseline compact `float32 + mmap` snapshot for personal/family AlphaForge Studio deployment.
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


def _run_git(args: list[str], cwd: Path, *, redact: str = "") -> str:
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
    return (proc.stdout or "").strip()


def _build_auth_url(repo_url: str, token: str, *, kind: str = "studios") -> str:
    url = repo_url.strip()
    if "://" not in url and "/" in url:
        url = f"https://www.modelscope.cn/{kind}/{url.strip('/')}.git"
    if not url.endswith(".git"):
        url = url.rstrip("/") + ".git"
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or "modelscope.cn" not in (parsed.hostname or ""):
        raise SystemExit(f"请输入有效的魔搭 {kind} 地址，例如：https://www.modelscope.cn/{kind}/用户名/仓库名.git")
    host = parsed.netloc.split("@")[-1]
    return f"https://oauth2:{token}@{host}{parsed.path}"


def _stage_into_studio(clone_dir: Path, data_mode: str) -> None:
    """Replace workspace files inside cloned Studio repo with clean allowlisted app (+ optional data)."""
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

    if data_mode == "none":
        print("[数据] 私有数据集模式：公开创空间仓库仅含纯净开源代码（不含任何真实行情文件）")
    elif data_mode in ("auto", "compact") and cdir.is_dir() and (cdir / "meta.json").is_file():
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

    # Hard security guard: forbid any .env, .db, or (in `none` mode) processed data from entering Studio repo!
    for p in clone_dir.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.name.startswith(".env") or p.suffix in (".db", ".sqlite", ".sqlite3"):
            raise RuntimeError(f"安全拦截：禁止上传敏感文件 {p}")
        if data_mode == "none" and "processed" in p.parts:
            raise RuntimeError(f"安全拦截：私有数据集模式下禁止将真实行情放入公开创空间 {p}")


def _push_private_dataset(dataset_spec: str, token: str) -> str:
    """Upload `data/processed/ashare_all_compact` exclusively to the user's Private ModelScope Dataset."""
    cdir = REPO_ROOT / "data" / "processed" / "ashare_all_compact"
    if not cdir.is_dir() or not (cdir / "meta.json").is_file():
        raise SystemExit(f"未找到本地 5,502 只 A 股紧凑盘面：{cdir}")

    auth_url = _build_auth_url(dataset_spec, token, kind="datasets")
    parsed = urlparse(auth_url)
    dataset_id = parsed.path.lstrip("/")
    if dataset_id.startswith("datasets/"):
        dataset_id = dataset_id[len("datasets/") :]
    if dataset_id.endswith(".git"):
        dataset_id = dataset_id[:-4]

    meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
    n_stk = len(meta.get("symbols") or [])
    dates = meta.get("dates") or []
    date_span = f"{dates[0]}..{dates[-1]}" if dates else ""

    with tempfile.TemporaryDirectory(prefix="af_ms_ds_") as tmp:
        ds_dir = Path(tmp) / "dataset"
        print(f"[私有数据集 1/3] 克隆你的魔搭私有数据集 {dataset_id} ...")
        _run_git(["lfs", "install"], cwd=Path(tmp))
        _run_git(["clone", auth_url, str(ds_dir)], cwd=Path(tmp), redact=token)

        print(f"[私有数据集 2/3] 写入 {n_stk} 只真实 A 股盘面 ({date_span}) ...")
        for item in list(ds_dir.iterdir()):
            if item.name == ".git":
                continue
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()
        (ds_dir / ".gitattributes").write_text(STUDIO_GITATTRIBUTES, encoding="utf-8")
        (ds_dir / "README.md").write_text(PRIVATE_DATASET_README, encoding="utf-8")
        ignore_junk = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.db", ".env*")
        shutil.copytree(cdir, ds_dir / "ashare_all_compact", ignore=ignore_junk)

        print("[私有数据集 3/3] 推送行情至私有数据集（走 Git LFS，约 20~60 秒）...")
        _run_git(["add", "."], cwd=ds_dir, redact=token)
        if _run_git(["status", "--porcelain"], cwd=ds_dir):
            _run_git(["commit", "-m", f"Update baseline A-share compact panel ({n_stk} stocks, {date_span})"], cwd=ds_dir, redact=token)
            _run_git(["push"], cwd=ds_dir, redact=token)
        else:
            print("[提示] 私有数据集内容已是最新，无需重复推送。")

    return dataset_id


def _write_local_env_sheet(user_db: Path, *, private_dataset_id: str = "") -> Path:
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
    if private_dataset_id:
        env_items.extend(
            [
                ("MODELSCOPE_DATASET_ID", private_dataset_id),
                ("MODELSCOPE_READ_TOKEN", "<填一把魔搭只读访问令牌（只勾读权限即可）>"),
            ]
        )

    out_path = REPO_ROOT / "runs" / "modelscope_env_secrets.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 仅保存在你本机 runs/ 目录（已被 .gitignore 忽略，绝不上传任何公开仓库）",
        "# 请全部粘贴到：魔搭创空间 -> 部署设置 -> 密文变量（若前面 8 项已填过，只需新增最后 2 项！）",
        "# 粘贴完成后点击「确认并部署」生效，随后可删除本文件。",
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
    parser.add_argument(
        "--private-dataset",
        default="",
        help="Optional Private ModelScope Dataset (`owner/dataset` or Git URL) to keep market data out of public Studio",
    )
    parser.add_argument(
        "--skip-dataset-upload",
        action="store_true",
        help="When using --private-dataset, skip re-uploading the 83 MB dataset and only push Studio code (3s!)",
    )
    parser.add_argument(
        "--purge-history",
        action="store_true",
        help="Force-push a clean orphan commit to the Studio repo so old commits contain zero market data blobs",
    )
    parser.add_argument("--token", default="", help="ModelScope Git Access Token (prefer MODELSCOPE_TOKEN env)")
    parser.add_argument(
        "--data",
        choices=["auto", "compact", "top500", "demo", "none"],
        default="auto",
        help="Market data bundled in Studio repo (automatically forced to `none` when --private-dataset is set)",
    )
    parser.add_argument("--user-db", default=str(REPO_ROOT / "runs" / "cockpit_user.db"), help="Local SQLite user store")
    parser.add_argument("--env-only", action="store_true", help="Only generate local runs/modelscope_env_secrets.txt")
    args = parser.parse_args()

    private_ds_id = args.private_dataset.strip()
    if private_ds_id and "://" in private_ds_id:
        p_path = urlparse(private_ds_id).path.lstrip("/")
        if p_path.startswith("datasets/"):
            p_path = p_path[len("datasets/") :]
        private_ds_id = p_path[:-4] if p_path.endswith(".git") else p_path

    env_file = _write_local_env_sheet(Path(args.user_db), private_dataset_id=private_ds_id)
    print(f"[安全] 已在本机生成密文变量清单（不会上传）：{env_file}")
    if args.env_only:
        return

    studio_url = args.studio_url.strip() or input(
        "粘贴你的魔搭创空间 Git 地址（如 https://www.modelscope.cn/studios/用户名/zsolver1.git）并回车: "
    ).strip()
    token = (
        args.token.strip()
        or os.getenv("MODELSCOPE_TOKEN", "").strip()
        or input("粘贴你的魔搭【写权限】Access Token（在 https://www.modelscope.cn/my/myaccesstoken 复制）并回车: ").strip()
    )
    if not studio_url or not token:
        raise SystemExit("缺少魔搭创空间地址或 Access Token，已取消部署。")
    if "\x16" in token:
        raise SystemExit("检测到异常粘贴字符，请重新粘贴完整的魔搭 Access Token。")

    effective_data_mode = args.data
    purge_history = bool(args.purge_history)
    if private_ds_id:
        effective_data_mode = "none"
        purge_history = True
        if not args.skip_dataset_upload:
            private_ds_id = _push_private_dataset(args.private_dataset, token)
            _write_local_env_sheet(Path(args.user_db), private_dataset_id=private_ds_id)

    auth_url = _build_auth_url(studio_url, token, kind="studios")

    with tempfile.TemporaryDirectory(prefix="af_ms_studio_") as tmp:
        clone_dir = Path(tmp) / "studio"
        print("[1/4] 启用 Git LFS 并克隆你的魔搭创空间仓库 ...")
        _run_git(["lfs", "install"], cwd=Path(tmp))
        _run_git(["clone", auth_url, str(clone_dir)], cwd=Path(tmp), redact=token)
        branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=clone_dir) or "master"

        if purge_history:
            print("[2/4] 重建纯净无历史数据分支并写入开源代码（彻底清除公开仓库历史中的行情文件）...")
            _run_git(["checkout", "--orphan", "clean_release"], cwd=clone_dir, redact=token)
            _stage_into_studio(clone_dir, effective_data_mode)
            _run_git(["add", "."], cwd=clone_dir, redact=token)
            _run_git(["commit", "-m", "Deploy AlphaForge Family Edition (clean code only; data in private dataset)"], cwd=clone_dir, redact=token)
            _run_git(["branch", "-M", "clean_release", branch], cwd=clone_dir, redact=token)
            print("[3/4] 强制推送纯净代码至魔搭创空间（仅几百 KB，几秒完成）...")
            _run_git(["push", "--force", "origin", branch], cwd=clone_dir, redact=token)
        else:
            print("[2/4] 打包纯净代码 + 盘面（绝不含密钥/数据库）...")
            _stage_into_studio(clone_dir, effective_data_mode)
            print("[3/4] 提交并推送到魔搭创空间 ...")
            _run_git(["add", "."], cwd=clone_dir, redact=token)
            if _run_git(["status", "--porcelain"], cwd=clone_dir):
                _run_git(["commit", "-m", "Deploy AlphaForge Family Edition"], cwd=clone_dir, redact=token)
                _run_git(["push"], cwd=clone_dir, redact=token)
            else:
                print("[提示] 创空间代码已是最新，无需重复推送。")

    print("[4/4] 全部上传完成！")
    if private_ds_id:
        print(f"  - 5,502 只 A 股盘面已私密存入：{private_ds_id}（外人完全看不见）")
        print("  - 公开创空间仅剩纯净开源代码（历史行情文件也已彻底清空！）")
        print("  - 最后一步：去魔搭创空间「部署设置 -> 密文变量」新增 2 项：")
        print(f"      1) MODELSCOPE_DATASET_ID = {private_ds_id}")
        print("      2) MODELSCOPE_READ_TOKEN = 你的魔搭访问令牌（新建一个只读令牌最安全）")
        print("    然后点「确认并部署」即可！")
    else:
        print(f"  - 下一步：打开本机文件 {env_file}，粘贴到魔搭「部署设置 -> 密文变量」并点击「确认并部署」。")


if __name__ == "__main__":
    main()
