"""Optional FastMCP server exposing AlphaForge-Agent's A-share backtest, scoring, and RecSys tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

from alphaforge.harness.ledger import AlphaStore
from alphaforge.harness.skill_memory import SkillMemory
from alphaforge.sandbox import (
    BacktestConfig,
    backtest_expression,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)
from alphaforge.sandbox.recommender import UserPreference


def create_mcp_server(
    data_path: Optional[str] = None,
    ledger_path: str = "runs/alphaforge_ledger.db",
):
    """Build a FastMCP server exposing A-share factor backtesting, stock scoring, and active recommendation."""
    try:
        from fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError("Install optional MCP extra first: pip install -e '.[mcp]'") from exc

    path = Path(data_path or os.getenv("ALPHAFORGE_DATA_PATH", "data/processed/ashare_top500.npz"))
    if path.exists() and path.suffix == ".npz":
        panel = load_panel_npz(path)
    elif path.exists() and path.suffix == ".db":
        panel = load_panel_from_sqlite(path, top_n_liquid=500)
    else:
        panel = make_synthetic_panel(n_days=180, n_stocks=60)

    store = AlphaStore(ledger_path)
    skills = SkillMemory()
    mcp = FastMCP("AlphaForge-Agent")

    @mcp.tool()
    def mcp_score_stock(symbol: str, as_of_date: str = "latest", reveal_horizon: int = 0) -> str:
        """Compute grounded 0-100 A-share quantitative score, factor attribution, and risk flags."""
        as_of = None if as_of_date.lower() == "latest" else as_of_date
        pool = store.get_pool_factors() or None
        card = score_stock(panel, symbol, pool=pool, as_of_date=as_of, reveal_horizon=reveal_horizon)
        return json.dumps(card.to_dict(), ensure_ascii=False)

    @mcp.tool()
    def mcp_recommend_stocks(
        style: str = "balanced",
        top_k: int = 5,
        as_of_date: str = "latest",
        anchor_symbol: Optional[str] = None,
        improve_dim: Optional[str] = None,
        preferred_industries: Optional[List[str]] = None,
        reveal_horizon: int = 0,
    ) -> str:
        """Actively recommend A-share stocks via 6-channel dynamic-quota retrieval + CGIR I2I + Crowding Penalty + MMR."""
        as_of = None if as_of_date.lower() == "latest" else as_of_date
        pool = store.get_pool_factors() or None
        rec = recommend_stocks(
            panel,
            pool=pool,
            as_of_date=as_of,
            preference=UserPreference(
                style=style,
                anchor_symbol=anchor_symbol,
                improve_dim=improve_dim,
                top_k=max(1, min(10, top_k)),
                preferred_industries=tuple(preferred_industries or ()),
            ),
            reveal_horizon=reveal_horizon,
        )
        return json.dumps(rec.to_dict(), ensure_ascii=False)

    @mcp.tool()
    def mcp_backtest_factor(expression: str, name: str = "mcp_factor", category: str = "price_volume") -> str:
        """Validate anti-lookahead AST and run realistic A-share vectorized backtest + correlation wall diagnosis."""
        bt = backtest_expression(expression, panel, config=BacktestConfig())
        fid, diag, _ = store.record_factor(bt, name=name, category=category, lane="mcp_explore")
        return json.dumps(
            {
                "factor_id": fid,
                "metrics": bt.summary_dict(),
                "diagnosis": {
                    "stage": diag.stage,
                    "max_corr": round(diag.max_corr, 4),
                    "conflict_peer_id": diag.conflict_peer_id,
                    "message": diag.message,
                },
            },
            ensure_ascii=False,
        )

    @mcp.tool()
    def mcp_retrieve_skills(query: str, task_type: Optional[str] = None) -> str:
        """Retrieve Top-2 operational research/recommendation skills from SkillMemory."""
        return skills.format_context(query, task_type=task_type, top_k=2)

    return mcp


if __name__ == "__main__":
    create_mcp_server().run()
