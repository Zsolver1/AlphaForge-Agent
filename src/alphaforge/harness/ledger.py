"""Unified SQLite Lineage Ledger, Upstream Correlation Wall, 6-Stage Funnel, and Agent-Lightning Trace Store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from alphaforge.harness.repair import pnl_correlation
from alphaforge.sandbox.backtester import BacktestResult
from alphaforge.sandbox.scorer import PoolFactor


@dataclass(frozen=True)
class FunnelDiagnosis:
    stage: str  # qualified | correlation_repair | quality_repair | turnover_repair | quality_and_correlation | rejected_syntax
    max_corr: float
    conflict_peer_id: Optional[str]
    conflict_peer_expr: Optional[str]
    wall_reason: str  # clear | self_corr | peer_wall_inherited
    message: str


class AlphaStore:
    """SQLite coordination hub unifying:
    1. Orthogonal Factor Pool + Upstream Correlation Wall (0.70) + Peer Wall Inheritance (0.90) + Epoch tracking;
    2. Deterministic SHA-256 Lineage DAG & 6-Stage Diagnostic Funnel;
    3. Agent-Lightning-style Trajectory / Span Store for decoupled SFT & GRPO post-training.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        corr_limit: float = 0.70,
        peer_inherit_limit: float = 0.90,
        min_abs_icir: float = 1.0,
        min_coverage: float = 0.75,
        max_turnover: float = 0.75,
    ) -> None:
        self.db_path = str(db_path)
        self.corr_limit = float(corr_limit)
        self.peer_inherit_limit = float(peer_inherit_limit)
        self.min_abs_icir = float(min_abs_icir)
        self.min_coverage = float(min_coverage)
        self.max_turnover = float(max_turnover)

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout = 5000")
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode = WAL")
        self._init_schema()

        # In-memory cache of daily returns for instant <1ms correlation wall checks.
        self._pool_returns: Dict[str, np.ndarray] = {}
        self._walled_returns: Dict[str, np.ndarray] = {}
        self._load_returns_cache()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS factors (
                factor_id TEXT PRIMARY KEY,
                parent_id TEXT,
                lane TEXT NOT NULL,
                category TEXT NOT NULL,
                name TEXT NOT NULL,
                expression TEXT NOT NULL,
                ast_hash TEXT NOT NULL,
                hypothesis TEXT,
                rank_ic REAL,
                icir REAL,
                ls_sharpe REAL,
                excess_ann_return REAL,
                turnover REAL,
                coverage REAL,
                max_corr REAL,
                conflict_peer_id TEXT,
                stage TEXT NOT NULL,
                wall_reason TEXT NOT NULL,
                epoch INTEGER NOT NULL,
                in_pool INTEGER NOT NULL DEFAULT 0,
                returns_json TEXT,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS traces (
                episode_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                prompt TEXT NOT NULL,
                model_id TEXT,
                skill_ids_json TEXT,
                turns_json TEXT NOT NULL,
                final_answer TEXT,
                reward REAL,
                success INTEGER NOT NULL DEFAULT 0,
                meta_json TEXT,
                created_at REAL NOT NULL
            );
            """
        )
        self.conn.commit()

    def _load_returns_cache(self) -> None:
        rows = self.conn.execute(
            "SELECT factor_id, in_pool, stage, returns_json FROM factors WHERE returns_json IS NOT NULL"
        ).fetchall()
        for r in rows:
            arr = np.asarray(json.loads(r["returns_json"]), dtype=np.float64)
            if int(r["in_pool"]) == 1:
                self._pool_returns[str(r["factor_id"])] = arr
            elif str(r["stage"]) in {"correlation_repair", "quality_and_correlation"}:
                self._walled_returns[str(r["factor_id"])] = arr

    def current_epoch(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM factors WHERE in_pool = 1").fetchone()
        return int(row["c"]) if row else 0

    def has_ast_hash(self, ast_hash: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT factor_id FROM factors WHERE ast_hash = ? LIMIT 1", (ast_hash,)
        ).fetchone()
        return str(row["factor_id"]) if row else None

    def pool_returns_map(self) -> Dict[str, np.ndarray]:
        return dict(self._pool_returns)

    def get_pool_factors(self) -> List[PoolFactor]:
        rows = self.conn.execute(
            "SELECT factor_id, name, expression, category, rank_ic, icir, ls_sharpe FROM factors "
            "WHERE in_pool = 1 ORDER BY created_at ASC"
        ).fetchall()
        out: List[PoolFactor] = []
        for r in rows:
            icir = float(r["icir"] or 0.0)
            # Sign of weight follows IS ICIR direction so negative-IC factors are flipped cleanly.
            sign = 1.0 if icir >= 0.0 else -1.0
            mag = max(0.3, min(3.0, abs(icir) / 2.0))
            out.append(
                PoolFactor(
                    factor_id=str(r["factor_id"]),
                    name=str(r["name"]),
                    expression=str(r["expression"]),
                    weight=sign * mag,
                    category=str(r["category"]),
                    historical_rank_ic=None if r["rank_ic"] is None else float(r["rank_ic"]),
                    historical_sharpe=None if r["ls_sharpe"] is None else float(r["ls_sharpe"]),
                )
            )
        return out

    def get_factor_expression(self, factor_id: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT expression FROM factors WHERE factor_id = ?", (factor_id,)
        ).fetchone()
        return str(row["expression"]) if row else None

    def diagnose_backtest(self, bt: BacktestResult) -> FunnelDiagnosis:
        """Run upstream correlation wall + peer wall inheritance + 6-stage diagnostic funnel."""
        # 1. Peer wall inheritance check (>= 0.90 to a previously walled factor => instant clone flag).
        for wid, w_ret in self._walled_returns.items():
            c_w = pnl_correlation(bt.ls_daily_returns, w_ret)
            if c_w >= self.peer_inherit_limit:
                peer_row = self.conn.execute(
                    "SELECT conflict_peer_id FROM factors WHERE factor_id = ?", (wid,)
                ).fetchone()
                orig_peer = str(peer_row["conflict_peer_id"]) if peer_row and peer_row["conflict_peer_id"] else wid
                peer_expr = self.get_factor_expression(orig_peer)
                quality_ok = (abs(bt.icir) >= self.min_abs_icir) and (bt.coverage >= self.min_coverage)
                stage = "correlation_repair" if quality_ok else "quality_and_correlation"
                return FunnelDiagnosis(
                    stage=stage,
                    max_corr=c_w,
                    conflict_peer_id=orig_peer,
                    conflict_peer_expr=peer_expr,
                    wall_reason="peer_wall_inherited",
                    message=(
                        f"Inherited correlation wall (corr={c_w:.3f} >= {self.peer_inherit_limit:.2f} with walled {wid}). "
                        f"Route to residual_repair against {orig_peer}."
                    ),
                )

        # 2. Pool correlation wall check (>= 0.70 against any admitted pool factor).
        max_corr = 0.0
        conflict_id: Optional[str] = None
        for pid, p_ret in self._pool_returns.items():
            c = pnl_correlation(bt.ls_daily_returns, p_ret)
            if c > max_corr:
                max_corr = c
                conflict_id = pid

        walled = max_corr >= self.corr_limit
        wall_reason = "self_corr" if walled else "clear"
        conflict_expr = self.get_factor_expression(conflict_id) if (walled and conflict_id) else None

        quality_ok = (abs(bt.icir) >= self.min_abs_icir) and (bt.coverage >= self.min_coverage)
        turnover_ok = bt.avg_daily_turnover <= self.max_turnover

        if quality_ok and turnover_ok and not walled:
            stage = "qualified"
            msg = f"PASS all gates: |ICIR|={abs(bt.icir):.2f}, Sharpe={bt.ls_sharpe:.2f}, max_corr={max_corr:.3f}."
        elif quality_ok and walled:
            stage = "correlation_repair"
            msg = (
                f"High signal (|ICIR|={abs(bt.icir):.2f}) hit correlation wall "
                f"(corr={max_corr:.3f} >= {self.corr_limit:.2f} vs {conflict_id}). "
                "Do NOT discard: call residual_repair or rewrite with orthogonal fields."
            )
        elif quality_ok and not turnover_ok:
            stage = "turnover_repair"
            msg = (
                f"Signal strong (|ICIR|={abs(bt.icir):.2f}) but daily turnover={bt.avg_daily_turnover:.3f} > "
                f"{self.max_turnover:.2f}. Smooth with decay_linear or ts_mean."
            )
        elif (not quality_ok) and walled:
            stage = "quality_and_correlation"
            msg = f"Weak signal (|ICIR|={abs(bt.icir):.2f}) AND correlated (corr={max_corr:.3f}). Pivot mechanism."
        else:
            stage = "quality_repair"
            msg = (
                f"Orthogonal (max_corr={max_corr:.3f}) but signal weak "
                f"(|ICIR|={abs(bt.icir):.2f} < {self.min_abs_icir:.2f}, cov={bt.coverage:.2f})."
            )

        return FunnelDiagnosis(
            stage=stage,
            max_corr=max_corr,
            conflict_peer_id=conflict_id if walled else None,
            conflict_peer_expr=conflict_expr,
            wall_reason=wall_reason,
            message=msg,
        )

    def record_factor(
        self,
        bt: BacktestResult,
        *,
        name: str,
        category: str = "price_volume",
        lane: str = "explore",
        hypothesis: str = "",
        parent_id: Optional[str] = None,
        auto_admit_if_qualified: bool = False,
    ) -> Tuple[str, FunnelDiagnosis, bool]:
        """Persist evaluated factor into deterministic lineage ledger and optionally admit to pool."""
        diag = self.diagnose_backtest(bt)
        epoch = self.current_epoch()
        raw_key = f"{bt.ast_hash}|{lane}|{parent_id or ''}|{time.time_ns()}"
        factor_id = f"f_{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[:10]}"
        admitted = bool(auto_admit_if_qualified and diag.stage == "qualified")

        self.conn.execute(
            """
            INSERT INTO factors (
                factor_id, parent_id, lane, category, name, expression, ast_hash, hypothesis,
                rank_ic, icir, ls_sharpe, excess_ann_return, turnover, coverage,
                max_corr, conflict_peer_id, stage, wall_reason, epoch, in_pool, returns_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                factor_id,
                parent_id,
                lane,
                category,
                name,
                bt.expression,
                bt.ast_hash,
                hypothesis,
                float(bt.rank_ic_mean),
                float(bt.icir),
                float(bt.ls_sharpe),
                float(bt.excess_ann_return),
                float(bt.avg_daily_turnover),
                float(bt.coverage),
                float(diag.max_corr),
                diag.conflict_peer_id,
                diag.stage,
                diag.wall_reason,
                epoch + (1 if admitted else 0),
                1 if admitted else 0,
                json.dumps([round(float(x), 6) for x in bt.ls_daily_returns]),
                time.time(),
            ),
        )
        self.conn.commit()
        if admitted:
            self._pool_returns[factor_id] = bt.ls_daily_returns.copy()
        elif diag.stage in {"correlation_repair", "quality_and_correlation"}:
            self._walled_returns[factor_id] = bt.ls_daily_returns.copy()

        return factor_id, diag, admitted

    def admit_factor(self, factor_id: str) -> Tuple[bool, str]:
        """Re-check against current pool epoch before admitting a recorded factor."""
        row = self.conn.execute("SELECT * FROM factors WHERE factor_id = ?", (factor_id,)).fetchone()
        if row is None:
            return False, f"Factor {factor_id} not found."
        if int(row["in_pool"]) == 1:
            return True, f"Factor {factor_id} is already in pool."
        if str(row["stage"]) != "qualified":
            return False, f"Factor {factor_id} has stage={row['stage']}, cannot admit."
        r_arr = np.asarray(json.loads(row["returns_json"]), dtype=np.float64)
        for pid, p_ret in self._pool_returns.items():
            c = pnl_correlation(r_arr, p_ret)
            if c >= self.corr_limit:
                return False, f"Epoch stale: now correlates {c:.3f} >= {self.corr_limit:.2f} with {pid}."
        new_epoch = self.current_epoch() + 1
        self.conn.execute(
            "UPDATE factors SET in_pool = 1, epoch = ? WHERE factor_id = ?",
            (new_epoch, factor_id),
        )
        self.conn.commit()
        self._pool_returns[factor_id] = r_arr
        return True, f"Admitted {factor_id} into orthogonal pool (epoch={new_epoch})."

    def funnel_summary(self) -> Dict[str, Any]:
        stage_rows = self.conn.execute(
            "SELECT stage, COUNT(*) AS cnt FROM factors GROUP BY stage"
        ).fetchall()
        cat_rows = self.conn.execute(
            "SELECT category, COUNT(*) AS cnt FROM factors WHERE in_pool = 1 GROUP BY category"
        ).fetchall()
        repair_candidates = self.conn.execute(
            "SELECT factor_id, expression, icir, max_corr, conflict_peer_id "
            "FROM factors WHERE stage = 'correlation_repair' "
            "ORDER BY (max_corr - ?) ASC, ABS(icir) DESC LIMIT 5",
            (self.corr_limit,),
        ).fetchall()
        return {
            "epoch": self.current_epoch(),
            "pool_size": len(self._pool_returns),
            "stage_counts": {str(r["stage"]): int(r["cnt"]) for r in stage_rows},
            "pool_categories": {str(r["category"]): int(r["cnt"]) for r in cat_rows},
            "top_repair_queue": [dict(r) for r in repair_candidates],
        }

    def record_trace(
        self,
        *,
        episode_id: str,
        task_type: str,
        prompt: str,
        turns: List[Dict[str, Any]],
        final_answer: str,
        reward: float,
        success: bool,
        model_id: str = "",
        skill_ids: Optional[List[str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist a full multi-turn trajectory (Agent-Lightning Trace Store pattern)."""
        self.conn.execute(
            """
            INSERT OR REPLACE INTO traces (
                episode_id, task_type, prompt, model_id, skill_ids_json,
                turns_json, final_answer, reward, success, meta_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                episode_id,
                task_type,
                prompt,
                model_id,
                json.dumps(skill_ids or [], ensure_ascii=False),
                json.dumps(turns, ensure_ascii=False),
                final_answer,
                float(reward),
                1 if success else 0,
                json.dumps(meta or {}, ensure_ascii=False),
                time.time(),
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
