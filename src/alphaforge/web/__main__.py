"""Run the modern AlphaForge-Agent FastAPI Web App (`python -m alphaforge.web`)."""

from __future__ import annotations

import argparse

import uvicorn

from alphaforge.web.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch AlphaForge-Agent modern FastAPI Web App.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--data", default=None, help="Optional .npz/.db market data path")
    args = parser.parse_args()

    app = create_app(data_path=args.data)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
