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
    counterfactual_ablate_factor,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)
from alphaforge.sandbox.recommender import UserPreference


def create_mcp_server(
    data_path: Optional[str] = None,
    ledger_path: Optional[str] = None,
):
    """Build a FastMCP server exposing A-share factor backtesting, PIT stock scoring, active recommendation, and ablation."""
    try:
        from fastmcp import FastMCP
    except ImportError as exc:
        raise ImportError("Install optional MCP extra first: pip install -e '.[mcp]'") from exc

    explicit_data = data_path or os.getenv("ALPHAFORGE_DATA_PATH")
    if explicit_data:
        path = Path(explicit_data)
        if not path.exists():
            raise FileNotFoundError(f"Explicitly configured MCP data path does not exist: {path}")
        ext = path.suffix.lower()
        if ext == ".npz":
            panel = load_panel_npz(path)
        elif ext == ".db":
            panel = load_panel_from_sqlite(path, top_n_liquid=500)
        else:
            raise ValueError(f"Unsupported MCP data extension {path.suffix!r} for {path}; expected '.npz' or '.db'.")
    else:
        default_path = Path("data/processed/ashare_top500.npz")
        if default_path.exists():
            panel = load_panel_npz(default_path)
        else:
            panel = make_synthetic_panel(n_days=180, n_stocks=60)

    resolved_ledger = ledger_path or os.getenv("ALPHAFORGE_LEDGER_PATH") or "runs/alphaforge_ledger.db"
    store = AlphaStore(resolved_ledger)
    skills = SkillMemory()
    mcp = FastMCP("AlphaForge-Agent")

    def _resolve_pool(as_of: Optional[str], use_pit_pool: bool):
        if use_pit_pool:
            resolved_d = str(panel.dates[panel.date_index(as_of)])
            return None, store.get_pool_snapshot(resolved_d, include_starters=True)
        return store.get_pool_factors() or None, None

    @mcp.tool()
    def mcp_score_stock(
        symbol: str,
        as_of_date: str = "latest",
        reveal_horizon: int = 0,
        use_pit_pool: bool = False,
    ) -> str:
        """Compute grounded 0-100 A-share quantitative score, factor attribution, and risk flags."""
        as_of = None if as_of_date.lower() == "latest" else as_of_date
        pool, snap = _resolve_pool(as_of, use_pit_pool)
        card = score_stock(panel, symbol, pool=pool, snapshot=snap, as_of_date=as_of, reveal_horizon=reveal_horizon)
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
        use_pit_pool: bool = False,
    ) -> str:
        """Actively recommend A-share stocks via 6-channel dynamic-quota retrieval + CGIR I2I + Crowding Penalty + MMR."""
        as_of = None if as_of_date.lower() == "latest" else as_of_date
        pool, snap = _resolve_pool(as_of, use_pit_pool)
        rec = recommend_stocks(
            panel,
            pool=pool,
            snapshot=snap,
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
    def mcp_ablate_factor(
        factor_id: str,
        symbol: Optional[str] = None,
        style: str = "balanced",
        top_k: int = 5,
        as_of_date: str = "latest",
        anchor_symbol: Optional[str] = None,
        improve_dim: Optional[str] = None,
        reveal_horizon: int = 0,
    ) -> str:
        """Run strict single-variable leave-one-factor-out counterfactual on the PIT FactorPoolSnapshot."""
        as_of = None if as_of_date.lower() == "latest" else as_of_date
        resolved_d = str(panel.dates[panel.date_index(as_of)])
        snap = store.get_pool_snapshot(resolved_d, include_starters=True)
        res = counterfactual_ablate_factor(
            panel,
            factor_id=factor_id,
            symbol=symbol,
            snapshot=snap,
            preference=UserPreference(
                style=style,
                anchor_symbol=anchor_symbol,
                improve_dim=improve_dim,
                top_k=max(1, min(10, top_k)),
            ),
            reveal_horizon=reveal_horizon,
        )
        return json.dumps(res, ensure_ascii=False)

    @mcp.tool()
    def mcp_backtest_factor(
        expression: str,
        name: str = "mcp_factor",
        category: str = "price_volume",
        as_of_date: Optional[str] = None,
    ) -> str:
        """Validate anti-lookahead AST and run realistic A-share vectorized backtest + correlation wall diagnosis."""
        eval_panel = panel.slice_as_of(as_of_date) if as_of_date else panel
        bt = backtest_expression(expression, eval_panel, config=BacktestConfig())
        fid, diag, _ = store.record_factor(
            bt,
            name=name,
            category=category,
            lane="mcp_explore",
            evaluated_asof=str(eval_panel.dates[-1]),
        )
        return json.dumps(
            {
                "factor_id": fid,
                "evaluated_asof": str(eval_panel.dates[-1]),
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
    def mcp_admit_factor(factor_id: str, admitted_asof: Optional[str] = None) -> str:
        """Explicitly admit a qualified recorded factor into the orthogonal pool with causal date verification."""
        ok, msg = store.admit_factor(factor_id, admitted_asof=admitted_asof)
        return json.dumps({"ok": ok, "factor_id": factor_id, "message": msg}, ensure_ascii=False)

    @mcp.tool()
    def mcp_retrieve_skills(query: str, task_type: Optional[str] = None) -> str:
        """Retrieve Top-2 operational research/recommendation skills from SkillMemory."""
        return skills.format_context(query, task_type=task_type, top_k=2)

    return mcp


if __name__ == "__main__":
    create_mcp_server().run()
