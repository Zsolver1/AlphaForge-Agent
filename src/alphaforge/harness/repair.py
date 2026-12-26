"""Rank-space partial residual orthogonal repair (w-sweep) for correlation-walled high-quality factors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from alphaforge.sandbox.backtester import BacktestConfig, BacktestResult, backtest_factor_matrix
from alphaforge.sandbox.dsl import evaluate_expression, validate_expression
from alphaforge.sandbox.panel import MarketPanel


@dataclass(frozen=True)
class ResidualSweepPoint:
    w: float
    expression: str
    rank_ic: float
    icir: float
    ls_sharpe: float
    excess_ann_return: float
    turnover: float
    max_corr_to_pool: float
    rescued: bool


@dataclass
class ResidualRepairReport:
    candidate_expr: str
    peer_expr: str
    original_corr: float
    original_icir: float
    original_sharpe: float
    sweep: List[ResidualSweepPoint]
    best_point: Optional[ResidualSweepPoint]

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidate_expr": self.candidate_expr,
            "peer_expr": self.peer_expr,
            "original_corr": round(self.original_corr, 4),
            "original_icir": round(self.original_icir, 4),
            "original_sharpe": round(self.original_sharpe, 4),
            "rescued": self.best_point is not None and self.best_point.rescued,
            "best": None
            if self.best_point is None
            else {
                "w": self.best_point.w,
                "expression": self.best_point.expression,
                "rank_ic": round(self.best_point.rank_ic, 5),
                "icir": round(self.best_point.icir, 4),
                "ls_sharpe": round(self.best_point.ls_sharpe, 4),
                "max_corr_to_pool": round(self.best_point.max_corr_to_pool, 4),
                "rescued": self.best_point.rescued,
            },
            "sweep": [
                {
                    "w": p.w,
                    "rank_ic": round(p.rank_ic, 5),
                    "icir": round(p.icir, 4),
                    "ls_sharpe": round(p.ls_sharpe, 4),
                    "max_corr": round(p.max_corr_to_pool, 4),
                    "rescued": p.rescued,
                }
                for p in self.sweep
            ],
        }


def pnl_correlation(r_a: np.ndarray, r_b: np.ndarray) -> float:
    """Compute absolute Pearson correlation between two daily return series."""
    n = min(len(r_a), len(r_b))
    if n < 5:
        return 0.0
    a = np.asarray(r_a[:n], dtype=np.float64)
    b = np.asarray(r_b[:n], dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(m)) < 5:
        return 0.0
    a_m = a[m] - float(np.mean(a[m]))
    b_m = b[m] - float(np.mean(b[m]))
    denom = float(np.sqrt(np.sum(a_m * a_m) * np.sum(b_m * b_m)))
    if denom <= 1e-12:
        return 0.0
    return float(abs(np.sum(a_m * b_m) / denom))


def _strip_outer_rank(expr: str) -> str:
    s = expr.strip()
    if s.startswith("rank(") and s.endswith(")"):
        depth = 0
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    return s
        return s[5:-1].strip()
    return s


def run_residual_repair(
    candidate_expr: str,
    peer_expr: str,
    panel: MarketPanel,
    pool_returns: Dict[str, np.ndarray],
    *,
    w_grid: Sequence[float] = (0.2, 0.35, 0.5, 0.65, 0.8),
    corr_limit: float = 0.70,
    min_abs_icir: float = 1.0,
    backtest_config: Optional[BacktestConfig] = None,
) -> Tuple[ResidualRepairReport, Optional[BacktestResult]]:
    """Sweep partial rank-space residual hedges `rank(cand) - w * rank(peer)` to rescue walled factors."""
    cfg = backtest_config or BacktestConfig()
    cand_inner = _strip_outer_rank(candidate_expr)
    peer_inner = _strip_outer_rank(peer_expr)
    cand_rank = evaluate_expression(f"rank({cand_inner})", panel, max_depth=12, max_length=420)
    peer_rank = evaluate_expression(f"rank({peer_inner})", panel, max_depth=12, max_length=420)

    orig_bt = backtest_factor_matrix(cand_rank, panel, expression=candidate_expr, config=cfg)
    orig_corr = max(
        (pnl_correlation(orig_bt.ls_daily_returns, pr) for pr in pool_returns.values()),
        default=0.0,
    )

    points: List[ResidualSweepPoint] = []
    best_pt: Optional[ResidualSweepPoint] = None
    best_bt: Optional[BacktestResult] = None

    for w in w_grid:
        w_f = float(w)
        rep_expr = f"rank({cand_inner}) - {w_f:g} * rank({peer_inner})"
        val_rep = validate_expression(rep_expr)
        rep_mat = cand_rank - w_f * peer_rank
        bt = backtest_factor_matrix(
            rep_mat,
            panel,
            expression=rep_expr,
            ast_hash=val_rep.ast_hash if val_rep.valid else "",
            config=cfg,
        )
        max_c = max(
            (pnl_correlation(bt.ls_daily_returns, pr) for pr in pool_returns.values()),
            default=0.0,
        )
        # Only mark rescued when the serialized expression also passes exact serving DSL safety limits!
        rescued = bool(val_rep.valid) and (max_c < corr_limit) and (abs(bt.icir) >= min_abs_icir)
        pt = ResidualSweepPoint(
            w=w_f,
            expression=rep_expr,
            rank_ic=bt.rank_ic_mean,
            icir=bt.icir,
            ls_sharpe=bt.ls_sharpe,
            excess_ann_return=bt.excess_ann_return,
            turnover=bt.avg_daily_turnover,
            max_corr_to_pool=max_c,
            rescued=rescued,
        )
        points.append(pt)
        if rescued and (best_pt is None or abs(pt.icir) > abs(best_pt.icir)):
            best_pt = pt
            best_bt = bt

    if best_pt is None and points:
        # Pick the lowest-correlation high-ICIR tradeoff point for diagnostic inspection.
        best_pt = max(points, key=lambda p: abs(p.icir) - 3.0 * max(0.0, p.max_corr_to_pool - corr_limit))

    return (
        ResidualRepairReport(
            candidate_expr=candidate_expr,
            peer_expr=peer_expr,
            original_corr=orig_corr,
            original_icir=orig_bt.icir,
            original_sharpe=orig_bt.ls_sharpe,
            sweep=points,
            best_point=best_pt,
        ),
        best_bt,
    )
