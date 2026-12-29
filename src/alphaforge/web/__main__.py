"""Run the modern AlphaForge-Agent FastAPI Web App (`python -m alphaforge.web`)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from alphaforge.web.server import create_app

LOCAL_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _load_dotenv() -> None:
    """Load optional repo-root .env into process env without overriding explicit shell vars."""
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Launch AlphaForge-Agent modern FastAPI Web App.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--data", default=None, help="Optional .npz/.db/compact-dir market data path")
    parser.add_argument("--data-dir", default=None, help="Optional absolute directory for SQLite stores")
    parser.add_argument(
        "--mode",
        choices=["pro", "family"],
        default=None,
        help="UI mode: 'pro' (full quant workbench on /, family on /family) or 'family' (parents mobile app on /)",
    )
    args = parser.parse_args()

    effective_mode = (args.mode or os.getenv("ALPHAFORGE_APP_MODE", "pro")).strip().lower()
    has_api_token = bool(os.getenv("ALPHAFORGE_API_TOKEN", "").strip())
    has_family_auth = effective_mode == "family" and bool(
        os.getenv("ALPHAFORGE_BOOTSTRAP_USERS", "").strip() or os.getenv("ALPHAFORGE_SESSION_SECRET", "").strip()
    )

    if args.host not in LOCAL_BIND_HOSTS and not (has_api_token or has_family_auth):
        print(
            "SECURITY ERROR: Binding to non-localhost host requires ALPHAFORGE_API_TOKEN "
            "(or --mode family with ALPHAFORGE_BOOTSTRAP_USERS / ALPHAFORGE_SESSION_SECRET).\n"
            "Set credentials before listening on a network interface.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    app = create_app(data_path=args.data, data_dir=args.data_dir, app_mode=effective_mode)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
