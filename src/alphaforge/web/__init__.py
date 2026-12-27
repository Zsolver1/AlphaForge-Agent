"""FastAPI backend & modern consumer fintech Web App for AlphaForge-Agent."""

from __future__ import annotations

from typing import Any


def create_app(*args: Any, **kwargs: Any) -> Any:
    """Lazy-import FastAPI application factory so `alphaforge.web.analytics` works without FastAPI installed."""
    from alphaforge.web.server import create_app as _create_app

    return _create_app(*args, **kwargs)


__all__ = ["create_app"]
