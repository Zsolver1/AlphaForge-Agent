"""Unified SQLite Lineage Ledger, Upstream Correlation Wall, 6-Stage Funnel, and Agent-Lightning Trace Store."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from alphaforge.harness.repair import pnl_correlation
from alphaforge.sandbox.backtester import BacktestResult
from alphaforge.sandbox.panel import normalize_trade_date
from alphaforge.sandbox.scorer import PoolFactor, default_starter_pool


@dataclass(frozen=True)
class FunnelDiagnosis:
    stage: str  # qualified | correlation_repair | quality_repair | turnover_repair | quality_and_correlation | rejected_syntax
    max_corr: float
    conflict_peer_id: Optional[str]
    conflict_peer_expr: Optional[str]
    wall_reason: str  # clear | self_corr | peer_wall_inherited
    message: str


@dataclass(frozen=True)
class FactorWeightEvidence:
    """Strictly point-in-time weight provenance for one factor inside a FactorPoolSnapshot."""

    factor_id: str
    admitted_asof: Optional[str]
    n_obs: int
    last_realized_at: Optional[str]
    mean_rank_ic: Optional[float]
    rank_icir: Optional[float]
    shrunk_icir: Optional[float]
    weight: float
    source: str  # starter_baseline | pit_rolling_icir | insufficient_obs | zero_variance


@dataclass(frozen=True)
class FactorPoolSnapshot:
    """Immutable, content-addressed point-in-time factor pool shared by scorer, recommender, agent, CLI, MCP, and UI."""

    as_of_date: str
    snapshot_id: str
    epoch: int
    policy: str
    factors: Tuple[PoolFactor, ...]
    evidence: Tuple[FactorWeightEvidence, ...]
    evaluation_key: Optional[str] = None

    @property
    def evolved_factor_ids(self) -> Tuple[str, ...]:
        return tuple(e.factor_id for e in self.evidence if e.source != "starter_baseline")

    @property
    def active_evolved_factor_ids(self) -> Tuple[str, ...]:
        return tuple(
            e.factor_id
            for e in self.evidence
            if e.source != "starter_baseline" and abs(e.weight) > 1e-12
        )

    def evidence_for(self, factor_id: str) -> Optional[FactorWeightEvidence]:
        for e in self.evidence:
            if e.factor_id == factor_id:
                return e
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of_date": self.as_of_date,
            "snapshot_id": self.snapshot_id,
            "epoch": self.epoch,
            "policy": self.policy,
            "evaluation_key": self.evaluation_key,
            "n_factors": len(self.factors),
            "n_evolved": len(self.evolved_factor_ids),
            "n_active_evolved": len(self.active_evolved_factor_ids),
            "factors": [
                {
                    "factor_id": f.factor_id,
                    "name": f.name,
                    "category": f.category,
                    "expression": f.expression,
                    "weight": round(float(f.weight), 4),
                    "historical_rank_ic": None if f.historical_rank_ic is None else round(float(f.historical_rank_ic), 5),
                }
                for f in self.factors
            ],
            "evidence": [
                {
                    "factor_id": e.factor_id,
                    "admitted_asof": e.admitted_asof,
                    "n_obs": e.n_obs,
                    "last_realized_at": e.last_realized_at,
                    "mean_rank_ic": None if e.mean_rank_ic is None else round(float(e.mean_rank_ic), 5),
                    "rank_icir": None if e.rank_icir is None else round(float(e.rank_icir), 4),
                    "shrunk_icir": None if e.shrunk_icir is None else round(float(e.shrunk_icir), 4),
                    "weight": round(float(e.weight), 4),
                    "source": e.source,
                }
                for e in self.evidence
            ],
        }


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
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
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

            CREATE TABLE IF NOT EXISTS factor_daily_ic (
                factor_id TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                realized_at TEXT NOT NULL,
                rank_ic REAL,
                ls_return REAL,
                PRIMARY KEY (factor_id, signal_date),
                FOREIGN KEY (factor_id) REFERENCES factors(factor_id)
            );
            """
        )
        # Idempotent schema migration for pre-PR3 SQLite databases (preserves all existing rows & traces).
        existing_cols = {
            str(r["name"])
            for r in self.conn.execute("PRAGMA table_info(factors)").fetchall()
        }
        for col_name in ("evaluated_asof", "admitted_asof", "evaluation_key"):
            if col_name not in existing_cols:
                self.conn.execute(f"ALTER TABLE factors ADD COLUMN {col_name} TEXT")
        self.conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_factor_ic_realized
                ON factor_daily_ic(factor_id, realized_at);
            CREATE INDEX IF NOT EXISTS idx_factor_admitted_asof
                ON factors(in_pool, admitted_asof);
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

    def has_ast_hash(self, ast_hash: str, *, as_of_date: Optional[str] = None) -> Optional[str]:
        if as_of_date is not None:
            cutoff = normalize_trade_date(as_of_date)
            row = self.conn.execute(
                "SELECT factor_id FROM factors "
                "WHERE ast_hash = ? AND COALESCE(admitted_asof, evaluated_asof) IS NOT NULL "
                "AND COALESCE(admitted_asof, evaluated_asof) <= ? LIMIT 1",
                (ast_hash, cutoff),
            ).fetchone()
            return str(row["factor_id"]) if row else None
        row = self.conn.execute(
            "SELECT factor_id FROM factors WHERE ast_hash = ? LIMIT 1", (ast_hash,)
        ).fetchone()
        return str(row["factor_id"]) if row else None

    def _dated_ls_series(self, factor_id: str, as_of_date: Optional[str] = None) -> Dict[str, float]:
        if as_of_date is not None:
            cutoff = normalize_trade_date(as_of_date)
            rows = self.conn.execute(
                "SELECT signal_date, ls_return FROM factor_daily_ic "
                "WHERE factor_id = ? AND realized_at <= ? AND ls_return IS NOT NULL "
                "ORDER BY signal_date ASC",
                (factor_id, cutoff),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT signal_date, ls_return FROM factor_daily_ic "
                "WHERE factor_id = ? AND ls_return IS NOT NULL ORDER BY signal_date ASC",
                (factor_id,),
            ).fetchall()
        return {str(r["signal_date"]): float(r["ls_return"]) for r in rows}

    def _aligned_pnl_corr(
        self,
        bt_dates: Optional[np.ndarray],
        bt_returns: np.ndarray,
        peer_id: str,
        peer_fallback_returns: np.ndarray,
        *,
        as_of_date: Optional[str] = None,
    ) -> float:
        """Compute date-aligned return correlation when dated history exists, falling back cleanly to positional alignment."""
        if bt_dates is not None and len(bt_dates) == len(bt_returns):
            peer_map = self._dated_ls_series(peer_id, as_of_date=as_of_date)
            if peer_map:
                a_vals: List[float] = []
                b_vals: List[float] = []
                for d_raw, r_val in zip(bt_dates, bt_returns):
                    d_str = normalize_trade_date(str(d_raw))
                    if d_str in peer_map and np.isfinite(r_val):
                        a_vals.append(float(r_val))
                        b_vals.append(peer_map[d_str])
                if len(a_vals) >= 10:
                    return pnl_correlation(np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64))
        return pnl_correlation(bt_returns, peer_fallback_returns)

    def pool_returns_map(self, *, as_of_date: Optional[str] = None) -> Dict[str, np.ndarray]:
        if as_of_date is None:
            return dict(self._pool_returns)
        cutoff = normalize_trade_date(as_of_date)
        rows = self.conn.execute(
            "SELECT factor_id, returns_json FROM factors "
            "WHERE in_pool = 1 AND admitted_asof IS NOT NULL AND admitted_asof <= ?",
            (cutoff,),
        ).fetchall()
        out: Dict[str, np.ndarray] = {}
        for r in rows:
            fid = str(r["factor_id"])
            dated = self._dated_ls_series(fid, as_of_date=cutoff)
            if dated:
                out[fid] = np.asarray(list(dated.values()), dtype=np.float64)
            elif r["returns_json"] is not None:
                out[fid] = np.asarray(json.loads(r["returns_json"]), dtype=np.float64)
        return out

    def get_pool_snapshot(
        self,
        as_of_date: str,
        *,
        window: int = 60,
        min_obs: int = 20,
        shrinkage: float = 20.0,
        annualization_days: int = 242,
        include_starters: bool = True,
        evaluation_key: Optional[str] = None,
        max_abs_weight: float = 3.0,
    ) -> FactorPoolSnapshot:
        """Build an immutable, content-addressed point-in-time FactorPoolSnapshot strictly <= `as_of_date`.

        Enforces:
        - Membership: only `in_pool = 1` factors with `admitted_asof IS NOT NULL AND admitted_asof <= as_of_date`.
        - Dynamic weights: rolling shrunk RankICIR computed strictly from `factor_daily_ic` rows with
          `realized_at <= as_of_date` (no future IC or future admission leakage, zero positive floor on weak/stale IC).
        - Starter continuity: when `include_starters=True`, preserves the 6 starter factors (deduplicated by
          canonical AST against eligible evolved factors) so evolution is additive rather than replacing starters.
        """
        if window < 2:
            raise ValueError(f"window must be >= 2, got {window}")
        if min_obs < 2:
            raise ValueError(f"min_obs must be >= 2, got {min_obs}")
        if shrinkage < 0.0 or not np.isfinite(shrinkage):
            raise ValueError(f"shrinkage must be finite and >= 0, got {shrinkage}")
        if max_abs_weight <= 0.0 or not np.isfinite(max_abs_weight):
            raise ValueError(f"max_abs_weight must be finite and > 0, got {max_abs_weight}")

        as_of_norm = normalize_trade_date(as_of_date)
        from alphaforge.harness.structure_hook import canonicalize_factor_ast

        policy = f"pit_dynamic_v1(w={window},min={min_obs},k={shrinkage:g},ann={annualization_days},starters={int(include_starters)})"

        if evaluation_key is not None:
            evolved_rows = self.conn.execute(
                "SELECT factor_id, name, expression, category, admitted_asof "
                "FROM factors "
                "WHERE in_pool = 1 AND admitted_asof IS NOT NULL AND admitted_asof <= ? AND evaluation_key = ? "
                "ORDER BY admitted_asof ASC, factor_id ASC",
                (as_of_norm, evaluation_key),
            ).fetchall()
        else:
            evolved_rows = self.conn.execute(
                "SELECT factor_id, name, expression, category, admitted_asof "
                "FROM factors "
                "WHERE in_pool = 1 AND admitted_asof IS NOT NULL AND admitted_asof <= ? "
                "ORDER BY admitted_asof ASC, factor_id ASC",
                (as_of_norm,),
            ).fetchall()

        evolved_factors: List[PoolFactor] = []
        evolved_evidence: List[FactorWeightEvidence] = []
        evolved_canon_hashes: set[str] = set()
        seen_ids: set[str] = set()

        for row in evolved_rows:
            fid = str(row["factor_id"])
            if fid in seen_ids:
                continue
            seen_ids.add(fid)
            expr = str(row["expression"])
            canon = canonicalize_factor_ast(expr)
            if canon is not None:
                evolved_canon_hashes.add(canon.canonical_hash)

            ic_rows = self.conn.execute(
                "SELECT realized_at, rank_ic FROM factor_daily_ic "
                "WHERE factor_id = ? AND realized_at <= ? AND rank_ic IS NOT NULL "
                "ORDER BY realized_at DESC, signal_date DESC LIMIT ?",
                (fid, as_of_norm, int(window)),
            ).fetchall()
            ics = np.asarray([float(r["rank_ic"]) for r in ic_rows if np.isfinite(float(r["rank_ic"]))], dtype=np.float64)
            n_obs = int(ics.size)
            last_realized = str(ic_rows[0]["realized_at"]) if ic_rows else None
            mean_ic: Optional[float] = float(np.mean(ics)) if n_obs > 0 else None
            raw_icir: Optional[float] = None
            shrunk_icir: Optional[float] = None

            if n_obs < min_obs:
                weight = 0.0
                source = "insufficient_obs"
            else:
                std_ic = float(np.std(ics, ddof=1))
                if std_ic <= 1e-12:
                    weight = 0.0
                    source = "zero_variance"
                else:
                    raw_icir = math.sqrt(float(annualization_days)) * float(mean_ic) / std_ic
                    shrunk_icir = (float(n_obs) / (float(n_obs) + float(shrinkage))) * raw_icir
                    weight = float(np.clip(shrunk_icir / 2.0, -max_abs_weight, max_abs_weight))
                    source = "pit_rolling_icir"

            evolved_factors.append(
                PoolFactor(
                    factor_id=fid,
                    name=str(row["name"]),
                    expression=expr,
                    weight=weight,
                    category=str(row["category"]),
                    historical_rank_ic=mean_ic,
                    historical_sharpe=None,
                )
            )
            evolved_evidence.append(
                FactorWeightEvidence(
                    factor_id=fid,
                    admitted_asof=str(row["admitted_asof"]),
                    n_obs=n_obs,
                    last_realized_at=last_realized,
                    mean_rank_ic=mean_ic,
                    rank_icir=raw_icir,
                    shrunk_icir=shrunk_icir,
                    weight=weight,
                    source=source,
                )
            )

        final_factors: List[PoolFactor] = []
        final_evidence: List[FactorWeightEvidence] = []
        if include_starters:
            for spf in default_starter_pool():
                if spf.factor_id in seen_ids:
                    continue
                s_canon = canonicalize_factor_ast(spf.expression)
                if s_canon is not None and s_canon.canonical_hash in evolved_canon_hashes:
                    continue
                seen_ids.add(spf.factor_id)
                final_factors.append(spf)
                final_evidence.append(
                    FactorWeightEvidence(
                        factor_id=spf.factor_id,
                        admitted_asof=None,
                        n_obs=0,
                        last_realized_at=None,
                        mean_rank_ic=spf.historical_rank_ic,
                        rank_icir=None,
                        shrunk_icir=None,
                        weight=float(spf.weight),
                        source="starter_baseline",
                    )
                )

        final_factors.extend(evolved_factors)
        final_evidence.extend(evolved_evidence)

        epoch_at_date = len(evolved_factors)
        digest_payload = {
            "as_of_date": as_of_norm,
            "policy": policy,
            "evaluation_key": evaluation_key,
            "epoch": epoch_at_date,
            "factors": [
                {
                    "factor_id": f.factor_id,
                    "expression": f.expression,
                    "category": f.category,
                    "weight": repr(float(f.weight)),
                }
                for f in final_factors
            ],
            "evidence": [
                {
                    "factor_id": e.factor_id,
                    "admitted_asof": e.admitted_asof,
                    "n_obs": e.n_obs,
                    "last_realized_at": e.last_realized_at,
                    "source": e.source,
                    "weight": repr(float(e.weight)),
                }
                for e in final_evidence
            ],
        }
        snapshot_id = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]

        return FactorPoolSnapshot(
            as_of_date=as_of_norm,
            snapshot_id=snapshot_id,
            epoch=epoch_at_date,
            policy=policy,
            factors=tuple(final_factors),
            evidence=tuple(final_evidence),
            evaluation_key=evaluation_key,
        )

    def refresh_factor_ic_history(
        self,
        factor_id: str,
        bt: BacktestResult,
        *,
        allow_revision: bool = False,
    ) -> int:
        """Append newly matured finite daily IC & LS return rows without silently mutating historical evidence."""
        row = self.conn.execute("SELECT factor_id FROM factors WHERE factor_id = ?", (factor_id,)).fetchone()
        if row is None:
            raise KeyError(f"Factor {factor_id!r} not found in ledger.")
        if bt.realized_dates is None:
            raise ValueError("BacktestResult.realized_dates is required to persist point-in-time IC history.")
        n = min(len(bt.dates), len(bt.realized_dates), len(bt.daily_rank_ic), len(bt.ls_daily_returns))
        existing = {
            str(r["signal_date"]): (str(r["realized_at"]), r["rank_ic"])
            for r in self.conn.execute(
                "SELECT signal_date, realized_at, rank_ic FROM factor_daily_ic WHERE factor_id = ?",
                (factor_id,),
            ).fetchall()
        }
        inserted = 0
        for i in range(n):
            sig_d = normalize_trade_date(str(bt.dates[i]))
            real_d = normalize_trade_date(str(bt.realized_dates[i]))
            ic_val = float(bt.daily_rank_ic[i]) if np.isfinite(bt.daily_rank_ic[i]) else None
            ret_val = float(bt.ls_daily_returns[i]) if np.isfinite(bt.ls_daily_returns[i]) else None
            if ic_val is None and ret_val is None:
                continue
            if sig_d in existing:
                old_real, old_ic = existing[sig_d]
                ic_conflict = (
                    (old_ic is None) != (ic_val is None)
                    or (old_ic is not None and ic_val is not None and abs(float(old_ic) - ic_val) > 1e-9)
                )
                if old_real != real_d or ic_conflict:
                    if not allow_revision:
                        raise ValueError(
                            f"Conflicting historical IC for {factor_id} on {sig_d}: "
                            f"stored=({old_real}, {old_ic}) vs new=({real_d}, {ic_val}). "
                            "Pass allow_revision=True for explicit data revision."
                        )
                    self.conn.execute(
                        "UPDATE factor_daily_ic SET realized_at = ?, rank_ic = ?, ls_return = ? "
                        "WHERE factor_id = ? AND signal_date = ?",
                        (real_d, ic_val, ret_val, factor_id, sig_d),
                    )
                    inserted += 1
                continue
            self.conn.execute(
                "INSERT INTO factor_daily_ic (factor_id, signal_date, realized_at, rank_ic, ls_return) "
                "VALUES (?, ?, ?, ?, ?)",
                (factor_id, sig_d, real_d, ic_val, ret_val),
            )
            inserted += 1
        self.conn.commit()
        return inserted

    def list_pool_lineage(self, *, as_of_date: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return deterministic lineage metadata for admitted pool factors (optionally scoped <= as_of_date)."""
        if as_of_date is not None:
            cutoff = normalize_trade_date(as_of_date)
            rows = self.conn.execute(
                "SELECT factor_id, parent_id, lane, category, name, expression, evaluated_asof, admitted_asof, "
                "evaluation_key, epoch FROM factors "
                "WHERE in_pool = 1 AND admitted_asof IS NOT NULL AND admitted_asof <= ? "
                "ORDER BY admitted_asof ASC, factor_id ASC",
                (cutoff,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT factor_id, parent_id, lane, category, name, expression, evaluated_asof, admitted_asof, "
                "evaluation_key, epoch FROM factors WHERE in_pool = 1 ORDER BY created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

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

    def get_factor_expression(self, factor_id: str, *, as_of_date: Optional[str] = None) -> Optional[str]:
        if as_of_date is not None:
            cutoff = normalize_trade_date(as_of_date)
            row = self.conn.execute(
                "SELECT expression FROM factors WHERE factor_id = ? "
                "AND COALESCE(admitted_asof, evaluated_asof) IS NOT NULL "
                "AND COALESCE(admitted_asof, evaluated_asof) <= ?",
                (factor_id, cutoff),
            ).fetchone()
            return str(row["expression"]) if row else None
        row = self.conn.execute(
            "SELECT expression FROM factors WHERE factor_id = ?", (factor_id,)
        ).fetchone()
        return str(row["expression"]) if row else None

    def diagnose_backtest(self, bt: BacktestResult, *, as_of_date: Optional[str] = None) -> FunnelDiagnosis:
        """Run upstream correlation wall + peer wall inheritance + 6-stage diagnostic funnel."""
        cutoff = normalize_trade_date(as_of_date) if as_of_date is not None else None
        if cutoff is not None:
            walled_rows = self.conn.execute(
                "SELECT factor_id, conflict_peer_id, returns_json FROM factors "
                "WHERE stage IN ('correlation_repair', 'quality_and_correlation') "
                "AND COALESCE(admitted_asof, evaluated_asof) IS NOT NULL "
                "AND COALESCE(admitted_asof, evaluated_asof) <= ? AND returns_json IS NOT NULL",
                (cutoff,),
            ).fetchall()
            walled_items = [
                (str(r["factor_id"]), np.asarray(json.loads(r["returns_json"]), dtype=np.float64), r["conflict_peer_id"])
                for r in walled_rows
            ]
            pool_map = self.pool_returns_map(as_of_date=cutoff)
        else:
            walled_items = [(wid, w_ret, None) for wid, w_ret in self._walled_returns.items()]
            pool_map = self._pool_returns

        # 1. Peer wall inheritance check (>= 0.90 to a previously walled factor => instant clone flag).
        for wid, w_ret, cached_peer in walled_items:
            c_w = self._aligned_pnl_corr(bt.dates, bt.ls_daily_returns, wid, w_ret, as_of_date=cutoff)
            if c_w >= self.peer_inherit_limit:
                if cached_peer is not None:
                    orig_peer = str(cached_peer)
                else:
                    peer_row = self.conn.execute(
                        "SELECT conflict_peer_id FROM factors WHERE factor_id = ?", (wid,)
                    ).fetchone()
                    orig_peer = str(peer_row["conflict_peer_id"]) if peer_row and peer_row["conflict_peer_id"] else wid
                peer_expr = self.get_factor_expression(orig_peer, as_of_date=cutoff)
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
        for pid, p_ret in pool_map.items():
            c = self._aligned_pnl_corr(bt.dates, bt.ls_daily_returns, pid, p_ret, as_of_date=cutoff)
            if c > max_corr:
                max_corr = c
                conflict_id = pid

        walled = max_corr >= self.corr_limit
        wall_reason = "self_corr" if walled else "clear"
        conflict_expr = self.get_factor_expression(conflict_id, as_of_date=cutoff) if (walled and conflict_id) else None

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
        fixed_factor_id: Optional[str] = None,
        force_admit: bool = False,
        evaluated_asof: Optional[str] = None,
        admitted_asof: Optional[str] = None,
        evaluation_key: Optional[str] = None,
    ) -> Tuple[str, FunnelDiagnosis, bool]:
        """Persist evaluated factor into deterministic lineage ledger and optionally admit to pool."""
        max_realized: Optional[str] = None
        if bt.realized_dates is not None and len(bt.realized_dates) > 0:
            max_realized = normalize_trade_date(str(bt.realized_dates[-1]))

        eval_asof_norm = normalize_trade_date(evaluated_asof) if evaluated_asof is not None else max_realized
        if max_realized is not None and eval_asof_norm is not None and eval_asof_norm < max_realized:
            raise ValueError(
                f"evaluated_asof ({eval_asof_norm}) precedes latest realized backtest observation ({max_realized})."
            )

        diag = self.diagnose_backtest(bt, as_of_date=eval_asof_norm if evaluated_asof is not None else None)
        epoch = self.current_epoch()
        raw_key = f"{bt.ast_hash}|{lane}|{parent_id or ''}|{time.time_ns()}"
        factor_id = fixed_factor_id or f"f_{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[:10]}"
        admitted = True if force_admit else bool(auto_admit_if_qualified and diag.stage == "qualified")

        adm_asof_norm: Optional[str] = None
        if admitted:
            if admitted_asof is not None:
                adm_asof_norm = normalize_trade_date(admitted_asof)
                if eval_asof_norm is not None and adm_asof_norm < eval_asof_norm:
                    raise ValueError(
                        f"admitted_asof ({adm_asof_norm}) precedes evaluated_asof ({eval_asof_norm})."
                    )
            else:
                adm_asof_norm = eval_asof_norm

        self.conn.execute(
            """
            INSERT INTO factors (
                factor_id, parent_id, lane, category, name, expression, ast_hash, hypothesis,
                rank_ic, icir, ls_sharpe, excess_ann_return, turnover, coverage,
                max_corr, conflict_peer_id, stage, wall_reason, epoch, in_pool, returns_json, created_at,
                evaluated_asof, admitted_asof, evaluation_key
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                json.dumps([float(x) for x in bt.ls_daily_returns]),
                time.time(),
                eval_asof_norm,
                adm_asof_norm,
                evaluation_key,
            ),
        )
        if bt.realized_dates is not None and len(bt.realized_dates) > 0:
            n_hist = min(len(bt.dates), len(bt.realized_dates), len(bt.daily_rank_ic), len(bt.ls_daily_returns))
            for i in range(n_hist):
                ic_v = float(bt.daily_rank_ic[i]) if np.isfinite(bt.daily_rank_ic[i]) else None
                ret_v = float(bt.ls_daily_returns[i]) if np.isfinite(bt.ls_daily_returns[i]) else None
                if ic_v is None and ret_v is None:
                    continue
                self.conn.execute(
                    "INSERT INTO factor_daily_ic (factor_id, signal_date, realized_at, rank_ic, ls_return) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        factor_id,
                        normalize_trade_date(str(bt.dates[i])),
                        normalize_trade_date(str(bt.realized_dates[i])),
                        ic_v,
                        ret_v,
                    ),
                )
        self.conn.commit()
        if admitted:
            self._pool_returns[factor_id] = bt.ls_daily_returns.copy()
        elif diag.stage in {"correlation_repair", "quality_and_correlation"}:
            self._walled_returns[factor_id] = bt.ls_daily_returns.copy()

        return factor_id, diag, admitted

    def admit_factor(
        self,
        factor_id: str,
        *,
        admitted_asof: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Re-check against current pool epoch (and causal dates when supplied) before admitting a recorded factor."""
        row = self.conn.execute("SELECT * FROM factors WHERE factor_id = ?", (factor_id,)).fetchone()
        if row is None:
            return False, f"Factor {factor_id} not found."
        if int(row["in_pool"]) == 1:
            return True, f"Factor {factor_id} is already in pool."
        if str(row["stage"]) != "qualified":
            return False, f"Factor {factor_id} has stage={row['stage']}, cannot admit."

        eval_asof = row["evaluated_asof"]
        adm_asof_norm: Optional[str] = None
        if admitted_asof is not None:
            adm_asof_norm = normalize_trade_date(admitted_asof)
            if eval_asof is None:
                return False, f"Factor {factor_id} lacks evaluated_asof; cannot verify causal admission at {adm_asof_norm}."
            if str(eval_asof) > adm_asof_norm:
                return (
                    False,
                    f"LOOKAHEAD_BLOCKED: factor {factor_id} was evaluated through {eval_asof}, cannot admit at {adm_asof_norm}.",
                )
        elif eval_asof is not None:
            adm_asof_norm = str(eval_asof)

        r_arr = np.asarray(json.loads(row["returns_json"]), dtype=np.float64)
        cand_dated = self._dated_ls_series(factor_id, as_of_date=adm_asof_norm)
        cand_dates = np.asarray(list(cand_dated.keys()), dtype=object) if cand_dated else None
        cand_vals = np.asarray(list(cand_dated.values()), dtype=np.float64) if cand_dated else r_arr

        pool_map = self.pool_returns_map(as_of_date=adm_asof_norm) if admitted_asof is not None else self._pool_returns
        for pid, p_ret in pool_map.items():
            c = self._aligned_pnl_corr(cand_dates, cand_vals, pid, p_ret, as_of_date=adm_asof_norm)
            if c >= self.corr_limit:
                return False, f"Epoch stale: now correlates {c:.3f} >= {self.corr_limit:.2f} with {pid}."
        new_epoch = self.current_epoch() + 1
        self.conn.execute(
            "UPDATE factors SET in_pool = 1, epoch = ?, admitted_asof = COALESCE(?, admitted_asof) WHERE factor_id = ?",
            (new_epoch, adm_asof_norm, factor_id),
        )
        self.conn.commit()
        self._pool_returns[factor_id] = r_arr
        return True, f"Admitted {factor_id} into orthogonal pool (epoch={new_epoch})."

    def funnel_summary(self, *, as_of_date: Optional[str] = None) -> Dict[str, Any]:
        if as_of_date is not None:
            cutoff = normalize_trade_date(as_of_date)
            stage_rows = self.conn.execute(
                "SELECT stage, COUNT(*) AS cnt FROM factors "
                "WHERE COALESCE(admitted_asof, evaluated_asof) IS NOT NULL "
                "AND COALESCE(admitted_asof, evaluated_asof) <= ? GROUP BY stage",
                (cutoff,),
            ).fetchall()
            cat_rows = self.conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM factors "
                "WHERE in_pool = 1 AND admitted_asof IS NOT NULL AND admitted_asof <= ? GROUP BY category",
                (cutoff,),
            ).fetchall()
            repair_candidates = self.conn.execute(
                "SELECT factor_id, expression, icir, max_corr, conflict_peer_id "
                "FROM factors WHERE stage = 'correlation_repair' "
                "AND COALESCE(admitted_asof, evaluated_asof) IS NOT NULL "
                "AND COALESCE(admitted_asof, evaluated_asof) <= ? "
                "ORDER BY (max_corr - ?) ASC, ABS(icir) DESC LIMIT 5",
                (cutoff, self.corr_limit),
            ).fetchall()
            pool_cnt = sum(int(r["cnt"]) for r in cat_rows)
            return {
                "as_of_date": cutoff,
                "epoch": pool_cnt,
                "pool_size": pool_cnt,
                "stage_counts": {str(r["stage"]): int(r["cnt"]) for r in stage_rows},
                "pool_categories": {str(r["category"]): int(r["cnt"]) for r in cat_rows},
                "top_repair_queue": [dict(r) for r in repair_candidates],
            }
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
