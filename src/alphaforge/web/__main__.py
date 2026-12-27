"""Run the modern AlphaForge-Agent FastAPI Web App (`python -m alphaforge.web`)."""

from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from alphaforge.web.server import create_app

LOCAL_BIND_HOSTS = {"127.0.0.1", "localhost", "::1"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch AlphaForge-Agent modern FastAPI Web App.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--data", default=None, help="Optional .npz/.db market data path")
    parser.add_argument("--data-dir", default=None, help="Optional absolute directory for SQLite stores")
    args = parser.parse_args()

    if args.host not in LOCAL_BIND_HOSTS and not os.getenv("ALPHAFORGE_API_TOKEN", "").strip():
        print(
            "SECURITY ERROR: Binding to non-localhost host requires ALPHAFORGE_API_TOKEN to be set.\n"
            "Set ALPHAFORGE_API_TOKEN=<strong-random-token> before listening on a network interface.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    app = create_app(data_path=args.data, data_dir=args.data_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
