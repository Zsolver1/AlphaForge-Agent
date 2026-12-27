"""Versioned FactorRegistry & Closed-Loop Active Pool Engine.

Single source of truth connecting Strategy Forge -> Active Factor Pool -> Live Scoring & Smart Picks:
  Registry -> PoolSnapshot(pool_revision, factors) -> score_stock / recommend_stocks

Guarantees:
1. Idempotent built-in 6-factor seeding (never overwrites user state on restart).
2. Versioned `pool_revision` + immutable `pool_revisions` history for deterministic 1-click rollback.
3. Optimistic concurrency control (`expected_revision` -> HTTP 409 Conflict if stale).
4. Unified validation gate on BOTH admit AND re-activation (safe AST DSL, min coverage/sample,
   non-constant signal, strict IS truncation `<= as_of_date`, `max(abs(corr)) < 0.70` against active pool).
5. Exact preview-to-admit parity: the `after` Top-K picks in `preview_factor_impact` match
   `recommend_stocks` after `admit_factor`, and `rollback_to_revision` restores `before` picks.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from alphaforge.harness.repair import pnl_correlation
from alphaforge.sandbox import (
    BacktestConfig,
    MarketPanel,
    UserPreference,
    backtest_expression,
    recommend_stocks,
    score_stock,
)
from alphaforge.sandbox.dsl import validate_expression
from alphaforge.sandbox.scorer import PoolFactor, default_starter_pool
from alphaforge.web.analytics import (
    STYLE_META,
    corr_health_label,
    fmt_date,
    humanize_reason,
    sanitize_json,
)

ALLOWED_STATUSES = ("active", "shadow", "retired")
ALLOWED_CATEGORIES = ("price_volume", "reversal", "volatility", "liquidity", "value", "momentum", "custom")


class RevisionConflictError(ValueError):
    """Raised when a mutating pool operation supplies an outdated `expected_revision`."""


class FactorValidationError(ValueError):
    """Raised when a candidate factor fails AST, coverage, sample, or correlation-wall gates."""


@dataclass(frozen=True)
class PoolSnapshot:
    revision: int
    factors: Tuple[PoolFactor, ...]
    n_builtin_active: int
    n_custom_active: int


def _deterministic_factor_weight(icir: float) -> float:
    """Deterministic weight mapping shared identically by preview & formal admission."""
    sign = 1.0 if icir >= 0.0 else -1.0
    mag = max(0.3, min(3.0, abs(icir) / 2.0))
    return round(sign * mag, 3)


def _factor_id_for_expr(expression: str) -> str:
    digest = hashlib.sha256(expression.strip().encode("utf-8")).hexdigest()[:10]
    return f"usr_{digest}"


class FactorRegistry:
    """SQLite-backed versioned factor registry with WAL, transactions, and immutable revision snapshots."""

    def __init__(
        self,
        db_path: Path,
        *,
        corr_limit: float = 0.70,
        min_coverage: float = 0.75,
        min_days: int = 30,
    ) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.corr_limit = float(corr_limit)
        self.min_coverage = float(min_coverage)
        self.min_days = int(min_days)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS registry_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS factor_registry (
                        factor_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        expression TEXT NOT NULL,
                        category TEXT NOT NULL,
                        weight REAL NOT NULL,
                        status TEXT NOT NULL,
                        is_builtin INTEGER NOT NULL DEFAULT 0,
                        historical_rank_ic REAL,
                        historical_icir REAL,
                        historical_sharpe REAL,
                        max_corr REAL,
                        coverage REAL,
                        turnover REAL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS pool_revisions (
                        revision INTEGER PRIMARY KEY,
                        reason TEXT NOT NULL,
                        snapshot_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                row = conn.execute("SELECT value FROM registry_meta WHERE key = 'seeded_v1'").fetchone()
                if row is None:
                    for pf in default_starter_pool():
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO factor_registry
                            (factor_id, name, expression, category, weight, status, is_builtin,
                             historical_rank_ic, historical_icir, historical_sharpe, max_corr, coverage, turnover,
                             created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, 'active', 1, ?, NULL, ?, 0.0, 1.0, NULL, ?, ?)
                            """,
                            (
                                pf.factor_id,
                                pf.name,
                                pf.expression,
                                pf.category,
                                float(pf.weight),
                                pf.historical_rank_ic,
                                pf.historical_sharpe,
                                now,
                                now,
                            ),
                        )
                    conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('seeded_v1', '1')")
                    conn.execute("INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('pool_revision', '1')")
                    snap_rows = self._read_all_rows(conn)
                    conn.execute(
                        "INSERT OR IGNORE INTO pool_revisions (revision, reason, snapshot_json, created_at) VALUES (1, ?, ?, ?)",
                        ("初始化内置 6 因子基准池", json.dumps(snap_rows, ensure_ascii=False), now),
                    )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _read_all_rows(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
        rows = conn.execute(
            "SELECT * FROM factor_registry ORDER BY is_builtin DESC, created_at ASC, factor_id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _read_revision(conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT value FROM registry_meta WHERE key = 'pool_revision'").fetchone()
        return int(row["value"]) if row else 1

    def active_snapshot(self) -> PoolSnapshot:
        """Return the immutable active PoolSnapshot (single source of truth for scoring & picks)."""
        with closing(self._connect()) as conn:
            rev = self._read_revision(conn)
            rows = conn.execute(
                "SELECT * FROM factor_registry WHERE status = 'active' ORDER BY is_builtin DESC, created_at ASC, factor_id ASC"
            ).fetchall()
        factors: List[PoolFactor] = []
        n_builtin = 0
        n_custom = 0
        for r in rows:
            w = float(r["weight"])
            if abs(w) <= 1e-9:
                continue
            if int(r["is_builtin"]) == 1:
                n_builtin += 1
            else:
                n_custom += 1
            factors.append(
                PoolFactor(
                    factor_id=str(r["factor_id"]),
                    name=str(r["name"]),
                    expression=str(r["expression"]),
                    weight=w,
                    category=str(r["category"]),
                    historical_rank_ic=None if r["historical_rank_ic"] is None else float(r["historical_rank_ic"]),
                    historical_sharpe=None if r["historical_sharpe"] is None else float(r["historical_sharpe"]),
                )
            )
        return PoolSnapshot(
            revision=rev,
            factors=tuple(factors),
            n_builtin_active=n_builtin,
            n_custom_active=n_custom,
        )

    def list_state(self) -> Dict[str, Any]:
        with closing(self._connect()) as conn:
            rev = self._read_revision(conn)
            factors = self._read_all_rows(conn)
            hist_rows = conn.execute(
                "SELECT revision, reason, created_at FROM pool_revisions ORDER BY revision DESC LIMIT 20"
            ).fetchall()
        n_active = sum(1 for f in factors if f["status"] == "active")
        n_builtin_active = sum(1 for f in factors if f["status"] == "active" and int(f["is_builtin"]) == 1)
        n_custom_active = sum(1 for f in factors if f["status"] == "active" and int(f["is_builtin"]) == 0)
        return sanitize_json(
            {
                "pool_revision": rev,
                "n_active": n_active,
                "n_builtin_active": n_builtin_active,
                "n_custom_active": n_custom_active,
                "factors": factors,
                "revisions": [dict(r) for r in hist_rows],
            }
        )

    def evaluate_candidate(
        self,
        panel: MarketPanel,
        expression: str,
        *,
        as_of_date: str,
        exclude_factor_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Strictly causal IS evaluation (`<= as_of_date`) + max(abs(corr)) against active factors."""
        expr = (expression or "").strip()
        if not expr:
            raise FactorValidationError("因子表达式不能为空。")

        # 1. Safe AST validation (zero eval, positive rolling windows only)
        validation = validate_expression(expr)
        if not validation.valid:
            raise FactorValidationError("安全语法校验拦截：" + "；".join(validation.violations))

        # 2. Strict temporal slice: NEVER let bars after `as_of_date` enter candidate evaluation!
        as_of_idx = panel.date_index(as_of_date)
        obs_panel = panel.slice_by_indices(0, as_of_idx + 1)
        if obs_panel.n_days < self.min_days:
            raise FactorValidationError(f"截至 {fmt_date(as_of_date)} 的可用历史交易日不足 {self.min_days} 天。")

        cfg = BacktestConfig()
        cand_bt = backtest_expression(expr, obs_panel, config=cfg)
        summary = cand_bt.summary_dict()

        if summary["coverage"] < self.min_coverage:
            raise FactorValidationError(
                f"因子有效覆盖率仅 {summary['coverage']*100:.1f}%（低于 {self.min_coverage*100:.0f}% 门槛），存在过多缺失或常数信号。"
            )
        if not math.isfinite(summary["icir"]) or np.nanstd(cand_bt.ls_daily_returns) < 1e-10:
            raise FactorValidationError("因子收益序列为常数或包含无效数值，无法激活。")

        # 3. Correlation check against ALL currently active factors (using abs(corr)!)
        snap = self.active_snapshot()
        max_abs_corr = 0.0
        conflict_peer_id: Optional[str] = None
        conflict_peer_name: Optional[str] = None
        for pf in snap.factors:
            if exclude_factor_id and pf.factor_id == exclude_factor_id:
                continue
            try:
                peer_bt = backtest_expression(pf.expression, obs_panel, config=cfg)
                c_abs = abs(float(pnl_correlation(cand_bt.ls_daily_returns, peer_bt.ls_daily_returns)))
                if math.isfinite(c_abs) and c_abs > max_abs_corr:
                    max_abs_corr = c_abs
                    conflict_peer_id = pf.factor_id
                    conflict_peer_name = pf.name
            except Exception:
                continue

        weight = _deterministic_factor_weight(float(summary["icir"]))
        eligible_active = max_abs_corr < self.corr_limit
        return {
            "expression": expr,
            "as_of_date": as_of_date,
            "pool_revision": snap.revision,
            "summary": summary,
            "weight": weight,
            "max_abs_corr": round(max_abs_corr, 4),
            "corr_limit": self.corr_limit,
            "conflict_peer_id": conflict_peer_id,
            "conflict_peer_name": conflict_peer_name,
            "eligible_for_active": eligible_active,
            "gate_message": (
                f"通过 0.70 相关性墙（与活跃池最大 |相关性| = {max_abs_corr:.3f}）"
                if eligible_active
                else f"触发 0.70 相关性墙（与「{conflict_peer_name or conflict_peer_id}」|相关性| = {max_abs_corr:.3f} ≥ 0.70），建议先执行去重修复或仅存入影子池 (Shadow)"
            ),
        }

    def preview_impact(
        self,
        panel: MarketPanel,
        *,
        expression: str,
        name: str,
        category: str,
        as_of_date: str,
        style: str = "defensive_value",
        top_k: int = 5,
        crowding_penalty_alpha: float = 0.15,
        mmr_lambda: float = 0.72,
        reveal_horizon: int = 10,
        selected_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute exact before-vs-after impact preview on the immutable current PoolSnapshot."""
        cat = category if category in ALLOWED_CATEGORIES else "custom"
        ev = self.evaluate_candidate(panel, expression, as_of_date=as_of_date)
        snap = self.active_snapshot()

        fid = _factor_id_for_expr(ev["expression"])
        cand_pf = PoolFactor(
            factor_id=fid,
            name=(name or "").strip() or f"自定义因子_{fid[-4:]}",
            expression=ev["expression"],
            weight=ev["weight"],
            category=cat,
            historical_rank_ic=ev["summary"]["rank_ic"],
            historical_sharpe=ev["summary"]["ls_sharpe"],
        )

        # Avoid duplicate factor_id in preview pool
        base_factors = [f for f in snap.factors if f.factor_id != fid]
        after_factors = base_factors + [cand_pf]

        pref = UserPreference(
            style=style,
            top_k=top_k,
            crowding_penalty_alpha=crowding_penalty_alpha,
            mmr_lambda=mmr_lambda,
        )
        before_rec = recommend_stocks(
            panel,
            pool=snap.factors,
            as_of_date=as_of_date,
            preference=pref,
            reveal_horizon=reveal_horizon,
        )
        after_rec = recommend_stocks(
            panel,
            pool=after_factors,
            as_of_date=as_of_date,
            preference=pref,
            reveal_horizon=reveal_horizon,
        )

        before_map = {r.ts_code: r for r in before_rec.recommendations}
        after_map = {r.ts_code: r for r in after_rec.recommendations}
        entered = [
            {"ts_code": r.ts_code, "name": r.name, "industry": r.industry, "new_rank": r.rank, "score": round(r.debiased_score, 1)}
            for r in after_rec.recommendations
            if r.ts_code not in before_map
        ]
        dropped = [
            {"ts_code": r.ts_code, "name": r.name, "industry": r.industry, "old_rank": r.rank, "score": round(r.debiased_score, 1)}
            for r in before_rec.recommendations
            if r.ts_code not in after_map
        ]
        retained = [
            {
                "ts_code": r.ts_code,
                "name": r.name,
                "old_rank": before_map[r.ts_code].rank,
                "new_rank": r.rank,
                "score_delta": round(r.debiased_score - before_map[r.ts_code].debiased_score, 2),
            }
            for r in after_rec.recommendations
            if r.ts_code in before_map
        ]

        selected_delta = None
        if selected_code:
            try:
                sc_before = score_stock(panel, selected_code, pool=snap.factors, as_of_date=as_of_date, reveal_horizon=0)
                sc_after = score_stock(panel, selected_code, pool=after_factors, as_of_date=as_of_date, reveal_horizon=0)
                cand_contrib = next((c for c in sc_after.contributions if c.factor_id == fid), None)
                selected_delta = {
                    "ts_code": sc_after.ts_code,
                    "name": sc_after.name,
                    "score_before": round(sc_before.score, 1),
                    "score_after": round(sc_after.score, 1),
                    "score_delta": round(sc_after.score - sc_before.score, 2),
                    "candidate_points": round(cand_contrib.signed_points, 2) if cand_contrib else 0.0,
                }
            except Exception:
                selected_delta = None

        def _compact_recs(res: Any) -> List[Dict[str, Any]]:
            return [
                {
                    "rank": r.rank,
                    "ts_code": r.ts_code,
                    "name": r.name,
                    "industry": r.industry,
                    "debiased_score": round(r.debiased_score, 2),
                    "reasons_cn": [humanize_reason(x) for x in r.top_reasons[:2]],
                }
                for r in res.recommendations
            ]

        return sanitize_json(
            {
                "factor_id": fid,
                "name": cand_pf.name,
                "category": cat,
                "style": style,
                "style_label": STYLE_META.get(style, {}).get("label", style),
                "as_of_date": as_of_date,
                "pool_revision": snap.revision,
                "evaluation": ev,
                "selected_stock_delta": selected_delta,
                "before_summary": {
                    "avg_pairwise_corr": round(before_rec.avg_pairwise_corr, 4),
                    "corr_health": corr_health_label(before_rec.avg_pairwise_corr),
                    "industry_diversity": before_rec.industry_diversity,
                    "portfolio_excess_return_pct": None
                    if before_rec.portfolio_excess_return is None
                    else round(before_rec.portfolio_excess_return * 100.0, 2),
                },
                "after_summary": {
                    "avg_pairwise_corr": round(after_rec.avg_pairwise_corr, 4),
                    "corr_health": corr_health_label(after_rec.avg_pairwise_corr),
                    "industry_diversity": after_rec.industry_diversity,
                    "portfolio_excess_return_pct": None
                    if after_rec.portfolio_excess_return is None
                    else round(after_rec.portfolio_excess_return * 100.0, 2),
                },
                "entered": entered,
                "dropped": dropped,
                "retained": retained,
                "before_recommendations": _compact_recs(before_rec),
                "after_recommendations": _compact_recs(after_rec),
            }
        )

    def admit_factor(
        self,
        panel: MarketPanel,
        *,
        expression: str,
        name: str,
        category: str,
        as_of_date: str,
        target_status: str = "active",
        expected_revision: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Validate & atomically admit a candidate factor into `active` or `shadow` state."""
        if target_status not in ("active", "shadow"):
            raise FactorValidationError("准入状态仅支持 active 或 shadow。")
        cat = category if category in ALLOWED_CATEGORIES else "custom"
        ev = self.evaluate_candidate(panel, expression, as_of_date=as_of_date)

        if target_status == "active" and not ev["eligible_for_active"]:
            raise FactorValidationError(ev["gate_message"])

        fid = _factor_id_for_expr(ev["expression"])
        clean_name = (name or "").strip() or f"自定义因子_{fid[-4:]}"
        now = datetime.now(timezone.utc).isoformat()

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._read_revision(conn)
                if expected_revision is not None and cur_rev != int(expected_revision):
                    raise RevisionConflictError(
                        f"策略池已更新至版本 v{cur_rev}（你的预览基于 v{expected_revision}），请重新预览影响后再提交。"
                    )
                conn.execute(
                    """
                    INSERT INTO factor_registry
                    (factor_id, name, expression, category, weight, status, is_builtin,
                     historical_rank_ic, historical_icir, historical_sharpe, max_corr, coverage, turnover,
                     created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(factor_id) DO UPDATE SET
                      name=excluded.name,
                      category=excluded.category,
                      weight=excluded.weight,
                      status=excluded.status,
                      historical_rank_ic=excluded.historical_rank_ic,
                      historical_icir=excluded.historical_icir,
                      historical_sharpe=excluded.historical_sharpe,
                      max_corr=excluded.max_corr,
                      coverage=excluded.coverage,
                      turnover=excluded.turnover,
                      updated_at=excluded.updated_at
                    """,
                    (
                        fid,
                        clean_name,
                        ev["expression"],
                        cat,
                        float(ev["weight"]),
                        target_status,
                        ev["summary"]["rank_ic"],
                        ev["summary"]["icir"],
                        ev["summary"]["ls_sharpe"],
                        ev["max_abs_corr"],
                        ev["summary"]["coverage"],
                        ev["summary"]["turnover"],
                        now,
                        now,
                    ),
                )
                new_rev = cur_rev + 1
                conn.execute(
                    "INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('pool_revision', ?)",
                    (str(new_rev),),
                )
                snap_rows = self._read_all_rows(conn)
                action_cn = "正式入池 (Active)" if target_status == "active" else "存入影子池 (Shadow)"
                conn.execute(
                    "INSERT INTO pool_revisions (revision, reason, snapshot_json, created_at) VALUES (?, ?, ?, ?)",
                    (new_rev, f"{action_cn}：{clean_name}", json.dumps(snap_rows, ensure_ascii=False), now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        out = self.list_state()
        out["admitted_factor_id"] = fid
        out["evaluation"] = sanitize_json(ev)
        return out

    def update_factor_status(
        self,
        panel: MarketPanel,
        factor_id: str,
        *,
        new_status: str,
        as_of_date: str,
        expected_revision: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Atomically transition factor status (`active|shadow|retired|delete`) with re-validation on activation."""
        if new_status not in ("active", "shadow", "retired", "delete"):
            raise FactorValidationError(f"不支持的目标状态：{new_status}")

        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM factor_registry WHERE factor_id = ?", (factor_id,)).fetchone()
        if row is None:
            raise KeyError(f"未找到因子：{factor_id}")
        if new_status == "delete" and int(row["is_builtin"]) == 1:
            raise FactorValidationError("内置基准因子不支持删除，可切换为「停用 (Retired)」。")

        # Re-run full unified validation when transitioning into `active` so PATCH can never bypass gates!
        eval_res: Optional[Dict[str, Any]] = None
        if new_status == "active" and str(row["status"]) != "active":
            eval_res = self.evaluate_candidate(
                panel,
                str(row["expression"]),
                as_of_date=as_of_date,
                exclude_factor_id=factor_id,
            )
            if not eval_res["eligible_for_active"]:
                raise FactorValidationError(eval_res["gate_message"])

        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._read_revision(conn)
                if expected_revision is not None and cur_rev != int(expected_revision):
                    raise RevisionConflictError(
                        f"策略池已更新至版本 v{cur_rev}（请求版本 v{expected_revision} 已过期），请刷新后重试。"
                    )
                cur_row = conn.execute("SELECT * FROM factor_registry WHERE factor_id = ?", (factor_id,)).fetchone()
                if cur_row is None:
                    raise KeyError(f"未找到因子：{factor_id}")

                # Enforce >= 1 active non-zero weight factor invariant
                if str(cur_row["status"]) == "active" and new_status != "active":
                    other_active = conn.execute(
                        "SELECT COUNT(*) AS c FROM factor_registry WHERE status = 'active' AND factor_id != ? AND ABS(weight) > 1e-9",
                        (factor_id,),
                    ).fetchone()
                    if not other_active or int(other_active["c"]) < 1:
                        raise FactorValidationError("活跃策略池至少必须保留 1 个有效因子，无法停用最后一个活跃因子。")

                if new_status == "delete":
                    conn.execute("DELETE FROM factor_registry WHERE factor_id = ?", (factor_id,))
                    reason = f"删除自定义因子：{cur_row['name']}"
                else:
                    if eval_res is not None and int(cur_row["is_builtin"]) == 0:
                        conn.execute(
                            "UPDATE factor_registry SET status = ?, weight = ?, max_corr = ?, updated_at = ? WHERE factor_id = ?",
                            (new_status, float(eval_res["weight"]), eval_res["max_abs_corr"], now, factor_id),
                        )
                    else:
                        conn.execute(
                            "UPDATE factor_registry SET status = ?, updated_at = ? WHERE factor_id = ?",
                            (new_status, now, factor_id),
                        )
                    reason = f"切换状态 ({new_status})：{cur_row['name']}"

                new_rev = cur_rev + 1
                conn.execute(
                    "INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('pool_revision', ?)",
                    (str(new_rev),),
                )
                snap_rows = self._read_all_rows(conn)
                conn.execute(
                    "INSERT INTO pool_revisions (revision, reason, snapshot_json, created_at) VALUES (?, ?, ?, ?)",
                    (new_rev, reason, json.dumps(snap_rows, ensure_ascii=False), now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return self.list_state()

    def rollback_to_revision(
        self,
        target_revision: int,
        *,
        expected_revision: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Restore factor registry state from an immutable historical revision, generating a NEW pool_revision."""
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur_rev = self._read_revision(conn)
                if expected_revision is not None and cur_rev != int(expected_revision):
                    raise RevisionConflictError(
                        f"策略池当前为 v{cur_rev}，与请求版本 v{expected_revision} 冲突。"
                    )
                rev_row = conn.execute(
                    "SELECT snapshot_json FROM pool_revisions WHERE revision = ?",
                    (int(target_revision),),
                ).fetchone()
                if rev_row is None:
                    raise KeyError(f"未找到历史版本 v{target_revision}")
                snap_rows = json.loads(str(rev_row["snapshot_json"]))
                active_valid = [r for r in snap_rows if r.get("status") == "active" and abs(float(r.get("weight", 0.0))) > 1e-9]
                if not active_valid:
                    raise FactorValidationError(f"历史版本 v{target_revision} 不含有效活跃因子，无法回滚。")

                conn.execute("DELETE FROM factor_registry")
                for r in snap_rows:
                    conn.execute(
                        """
                        INSERT INTO factor_registry
                        (factor_id, name, expression, category, weight, status, is_builtin,
                         historical_rank_ic, historical_icir, historical_sharpe, max_corr, coverage, turnover,
                         created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            r["factor_id"],
                            r["name"],
                            r["expression"],
                            r["category"],
                            float(r["weight"]),
                            r["status"],
                            int(r["is_builtin"]),
                            r.get("historical_rank_ic"),
                            r.get("historical_icir"),
                            r.get("historical_sharpe"),
                            r.get("max_corr"),
                            r.get("coverage"),
                            r.get("turnover"),
                            r.get("created_at", now),
                            now,
                        ),
                    )
                new_rev = cur_rev + 1
                conn.execute(
                    "INSERT OR REPLACE INTO registry_meta (key, value) VALUES ('pool_revision', ?)",
                    (str(new_rev),),
                )
                conn.execute(
                    "INSERT INTO pool_revisions (revision, reason, snapshot_json, created_at) VALUES (?, ?, ?, ?)",
                    (new_rev, f"回滚至历史版本 v{target_revision}", json.dumps(snap_rows, ensure_ascii=False), now),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

        return self.list_state()
