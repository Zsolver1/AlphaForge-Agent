"""Built-in PreToolHook plugin: <0.5ms canonical AST isomorphism gate + multi-etiology repair advisor.

Hooks directly into `AlphaForgeAgent(pre_tool_hooks=[FactorStructureHook(store=store)])` without
creating any parallel agent/DSL framework. Hard-blocks exact isomorphic duplicates (commutativity,
idempotent wrappers, identity constants) while keeping distinct economic subtrees unblocked.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from alphaforge.harness.agent import PreToolDecision
from alphaforge.harness.ledger import AlphaStore
from alphaforge.sandbox.dsl import validate_expression

_IDEMPOTENT_UNARY_OPS: Set[str] = {"rank", "group_rank", "zscore", "group_neutralize"}
_COMMUTATIVE_TWO_ARG_OPS: Set[str] = {"min", "max"}
_COMMUTATIVE_TS_PAIR_OPS: Set[str] = {"ts_corr", "ts_cov"}
_WIDE_SCALE_FIELDS: Set[str] = {"pe_ttm", "pb", "ps_ttm", "volume", "amount", "circ_mv", "total_mv"}
_PRICE_RETURN_FIELDS: Set[str] = {"close", "open", "high", "low", "vwap", "returns", "pct_chg"}


@dataclass(frozen=True)
class CanonicalASTSignature:
    """Canonicalized AST representations for fast exact-isomorphism & near-duplicate checks."""

    canonical_expr: str
    canonical_hash: str
    skeleton_expr: str
    skeleton_hash: str
    fields_used: Tuple[str, ...]
    operators_used: Tuple[str, ...]


def _is_const_value(node: ast.AST, target: float) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return abs(float(node.value) - target) <= 1e-12
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        v = float(node.operand.value)
        val = -v if isinstance(node.op, ast.USub) else v
        return abs(val - target) <= 1e-12
    return False


def _flatten_assoc(node: ast.AST, op_cls: type) -> List[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, op_cls):
        return _flatten_assoc(node.left, op_cls) + _flatten_assoc(node.right, op_cls)
    return [node]


def _canonical_node_str(node: ast.AST, *, mask_constants: bool = False) -> str:
    if isinstance(node, ast.Expression):
        return _canonical_node_str(node.body, mask_constants=mask_constants)

    if isinstance(node, ast.Constant):
        if mask_constants:
            return "<K>"
        if isinstance(node.value, float):
            if float(node.value).is_integer():
                return str(int(node.value))
            return f"{float(node.value):.8g}"
        return repr(node.value)

    if isinstance(node, ast.Name):
        return node.id

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.UAdd):
            return _canonical_node_str(node.operand, mask_constants=mask_constants)
        if isinstance(node.op, ast.USub):
            # Eliminate double negation -(-x) -> x and negate numeric constants directly.
            if isinstance(node.operand, ast.UnaryOp) and isinstance(node.operand.op, ast.USub):
                return _canonical_node_str(node.operand.operand, mask_constants=mask_constants)
            if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                if mask_constants:
                    return "(-<K>)"
                val = -float(node.operand.value)
                if abs(val) <= 1e-12:
                    return "0"
                return str(int(val)) if val.is_integer() else f"{val:.8g}"
            return f"(-{_canonical_node_str(node.operand, mask_constants=mask_constants)})"

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            terms = [t for t in _flatten_assoc(node, ast.Add) if not _is_const_value(t, 0.0)]
            if not terms:
                return "<K>" if mask_constants else "0"
            if len(terms) == 1:
                return _canonical_node_str(terms[0], mask_constants=mask_constants)
            parts = sorted(_canonical_node_str(t, mask_constants=mask_constants) for t in terms)
            return "(" + "+".join(parts) + ")"
        if isinstance(node.op, ast.Mult):
            factors = [f for f in _flatten_assoc(node, ast.Mult) if not _is_const_value(f, 1.0)]
            if not factors:
                return "<K>" if mask_constants else "1"
            if len(factors) == 1:
                return _canonical_node_str(factors[0], mask_constants=mask_constants)
            parts = sorted(_canonical_node_str(f, mask_constants=mask_constants) for f in factors)
            return "(" + "*".join(parts) + ")"
        if isinstance(node.op, ast.Sub):
            if _is_const_value(node.right, 0.0):
                return _canonical_node_str(node.left, mask_constants=mask_constants)
            if _is_const_value(node.left, 0.0):
                return f"(-{_canonical_node_str(node.right, mask_constants=mask_constants)})"
            lhs = _canonical_node_str(node.left, mask_constants=mask_constants)
            rhs = _canonical_node_str(node.right, mask_constants=mask_constants)
            return f"({lhs}-{rhs})"
        if isinstance(node.op, ast.Div):
            if _is_const_value(node.right, 1.0):
                return _canonical_node_str(node.left, mask_constants=mask_constants)
            lhs = _canonical_node_str(node.left, mask_constants=mask_constants)
            rhs = _canonical_node_str(node.right, mask_constants=mask_constants)
            return f"({lhs}/{rhs})"

    if isinstance(node, ast.Compare):
        cmp_map = {ast.Gt: ">", ast.Lt: "<", ast.GtE: ">=", ast.LtE: "<="}
        sym = cmp_map[type(node.ops[0])]
        lhs = _canonical_node_str(node.left, mask_constants=mask_constants)
        rhs = _canonical_node_str(node.comparators[0], mask_constants=mask_constants)
        return f"({lhs}{sym}{rhs})"

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        # Collapse idempotent cross-sectional wrappers: rank(rank(x)) -> rank(x), etc.
        if (
            fn in _IDEMPOTENT_UNARY_OPS
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
            and node.args[0].func.id == fn
        ):
            return _canonical_node_str(node.args[0], mask_constants=mask_constants)

        args_s = [_canonical_node_str(a, mask_constants=mask_constants) for a in node.args]
        if fn in _COMMUTATIVE_TWO_ARG_OPS and len(args_s) == 2:
            args_s = sorted(args_s)
        elif fn in _COMMUTATIVE_TS_PAIR_OPS and len(args_s) == 3:
            args_s = sorted(args_s[:2]) + [args_s[2]]
        return f"{fn}({','.join(args_s)})"

    return ast.dump(node, include_attributes=False)


def canonicalize_factor_ast(expr: str) -> Optional[CanonicalASTSignature]:
    """Return canonical exact-isomorphism & window-masked skeleton signatures (<0.5ms per expression)."""
    val = validate_expression(expr)
    if not val.valid:
        return None
    tree = ast.parse(expr.strip(), mode="eval")
    canon = _canonical_node_str(tree, mask_constants=False)
    skel = _canonical_node_str(tree, mask_constants=True)
    return CanonicalASTSignature(
        canonical_expr=canon,
        canonical_hash=hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16],
        skeleton_expr=skel,
        skeleton_hash=hashlib.sha256(skel.encode("utf-8")).hexdigest()[:16],
        fields_used=val.fields_used,
        operators_used=val.operators_used,
    )


def diagnose_and_suggest_repairs(backtest_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Produce deterministic multi-etiology DSL structural surgery suggestions from a backtest diagnostic."""
    metrics = backtest_entry.get("metrics") or {}
    diag = backtest_entry.get("diagnosis") or {}
    expr = str(backtest_entry.get("expression", "")).strip()
    stage = str(diag.get("stage", ""))
    max_corr = float(diag.get("max_corr", 0.0))
    peer_id = diag.get("conflict_peer_id")
    turnover = float(metrics.get("turnover", 0.0))
    lo_turnover = float(metrics.get("long_only_turnover", 0.0))
    coverage = float(metrics.get("coverage", 1.0))
    abs_icir = abs(float(metrics.get("icir", 0.0)))

    sig = canonicalize_factor_ast(expr)
    fields = set(sig.fields_used) if sig is not None else set()
    ops = set(sig.operators_used) if sig is not None else set()

    etiologies: List[str] = []
    suggestions: List[str] = []

    if stage == "correlation_repair" or max_corr >= 0.70:
        etiologies.append("correlation_wall")
        if peer_id:
            suggestions.append(
                f"Correlation wall ({max_corr:.2f} vs {peer_id}): run residual_repair(peer_id='{peer_id}') "
                "or switch feature family (e.g. dv_ttm / pe_ttm / pb / turnover / amount)."
            )
        else:
            suggestions.append(
                f"Correlation wall ({max_corr:.2f}): switch feature family away from pure price reversal."
            )

    if stage == "rejected_turnover" or turnover > 0.45 or lo_turnover > 0.45:
        etiologies.append("high_turnover")
        suggestions.append(
            "High turnover friction: apply temporal smoothing (decay_linear(x, 8) or ts_mean(x, 10)) "
            "or multiply by turnover-cooling gate rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))."
        )

    if stage == "rejected_coverage" or coverage < 0.70:
        etiologies.append("low_coverage")
        suggestions.append(
            f"Low coverage ({coverage:.2%}): shorten rolling window (<= 20) or avoid sparse fundamental fields."
        )

    if (fields & _WIDE_SCALE_FIELDS) and not (ops & {"rank", "group_rank", "winsorize", "clip"}):
        etiologies.append("scale_or_outlier_sensitivity")
        suggestions.append(
            "Scale/outlier sensitivity on wide-range fields: wrap with clip()/winsorize() and rank() or group_rank()."
        )

    if (fields & {"pe_ttm", "pb", "ps_ttm", "dv_ttm", "turnover"}) and not (ops & {"group_rank", "group_neutralize"}):
        etiologies.append("industry_exposure")
        suggestions.append(
            "Unneutralized sector exposure: apply group_rank(...) or group_neutralize(...) to remove industry tilt."
        )

    if stage == "rejected_quality" or abs_icir < 1.0:
        etiologies.append("low_snr")
        if fields and fields.issubset(_PRICE_RETURN_FIELDS):
            suggestions.append(
                f"Low SNR (|ICIR|={abs_icir:.2f}): stabilize via ts_mean(x, 10) / (ts_std(x, 20) + 0.0001) "
                "or condition with low-volatility filter rank(-ts_std(returns, 20))."
            )
        else:
            suggestions.append(
                f"Low SNR (|ICIR|={abs_icir:.2f}): combine cross-sectional rank() with volatility damping or longer smoothing."
            )

    return {
        "expression": expr,
        "stage": stage,
        "etiologies": etiologies,
        "suggestions": suggestions,
    }


class FactorStructureHook:
    """Native PreToolHook implementation for canonical AST isomorphism gating & multi-etiology repair advice.

    - Exact canonical isomorphism (e.g. `a + b` vs `b + a`, `rank(rank(x))` vs `rank(x)`, `ts_corr(x, y, d)` vs
      `ts_corr(y, x, d)`) is hard-blocked before wasting a backtest.
    - Near-duplicate window/constant tweaks share a skeleton and emit an advisory note without hard-blocking.
    - Distinct economic subtrees (e.g. `rank(ts_mean(returns, 10))` vs `rank(ts_std(returns, 10))`) pass untouched.
    """

    def __init__(
        self,
        *,
        store: Optional[AlphaStore] = None,
        seed_expressions: Optional[Sequence[Tuple[str, str]]] = None,
        block_exact_isomorphism: bool = True,
        track_near_duplicates: bool = True,
    ) -> None:
        self.store = store
        self.block_exact_isomorphism = bool(block_exact_isomorphism)
        self.track_near_duplicates = bool(track_near_duplicates)
        self._canon_index: Dict[str, str] = {}
        self._skeleton_index: Dict[str, str] = {}
        self._seed_from_store_and_list(seed_expressions or ())

    def _register_expr(self, label: str, expr: str) -> None:
        sig = canonicalize_factor_ast(expr)
        if sig is None:
            return
        self._canon_index.setdefault(sig.canonical_hash, label)
        self._skeleton_index.setdefault(sig.skeleton_hash, label)

    def _seed_from_store_and_list(self, seed_expressions: Sequence[Tuple[str, str]]) -> None:
        for label, expr in seed_expressions:
            self._register_expr(label, expr)
        if self.store is not None:
            for pf in self.store.get_pool_factors():
                self._register_expr(pf.factor_id, pf.expression)

    def _sync_from_artifacts_and_store(self, artifacts: Dict[str, Any]) -> None:
        if self.store is not None:
            for pf in self.store.get_pool_factors():
                self._register_expr(pf.factor_id, pf.expression)
        for bt in artifacts.get("backtests") or []:
            fid = str(bt.get("factor_id", "prior_backtest"))
            expr = str(bt.get("expression", ""))
            if expr:
                self._register_expr(fid, expr)

    def before_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
        artifacts: Dict[str, Any],
        turn_idx: int,
    ) -> PreToolDecision:
        if tool_name != "backtest_dsl":
            return PreToolDecision(allow=True)

        expr = str(args.get("expression", "")).strip()
        sig = canonicalize_factor_ast(expr)
        if sig is None:
            # Let execute_tool return its standard detailed syntax/lookahead violation payload.
            return PreToolDecision(allow=True)

        self._sync_from_artifacts_and_store(artifacts)

        latest_bts = artifacts.get("backtests") or []
        repair_advice = diagnose_and_suggest_repairs(latest_bts[-1]) if latest_bts else None
        if repair_advice is not None and repair_advice["suggestions"]:
            artifacts.setdefault("repair_advisories", []).append(repair_advice)

        matched_exact = self._canon_index.get(sig.canonical_hash)
        if self.block_exact_isomorphism and matched_exact is not None:
            advice_tail = ""
            if repair_advice is not None and repair_advice["suggestions"]:
                advice_tail = " Repair surgery: " + " | ".join(repair_advice["suggestions"][:2])
            return PreToolDecision(
                allow=False,
                reason=(
                    f"Canonical AST isomorphism duplicate of '{matched_exact}' "
                    f"(canon={sig.canonical_expr}). Propose a structurally distinct factor.{advice_tail}"
                ),
            )

        matched_skel = self._skeleton_index.get(sig.skeleton_hash)
        if self.track_near_duplicates and matched_skel is not None:
            advisory = {
                "turn_idx": int(turn_idx),
                "type": "near_duplicate_skeleton",
                "expression": expr,
                "matched_factor_id": matched_skel,
                "skeleton": sig.skeleton_expr,
                "repair_suggestions": repair_advice["suggestions"] if repair_advice else [],
            }
            artifacts.setdefault("structure_advisories", []).append(advisory)

        # Register the accepted candidate so repeated isomorphic variants within the same episode are caught.
        label = str(args.get("name") or f"turn_{turn_idx}")
        self._canon_index.setdefault(sig.canonical_hash, label)
        self._skeleton_index.setdefault(sig.skeleton_hash, label)
        return PreToolDecision(allow=True)
