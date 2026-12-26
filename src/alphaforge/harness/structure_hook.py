"""Built-in PreToolHook plugin: exact canonical AST isomorphism gate + multi-etiology repair advisor.

Hooks directly into `AlphaForgeAgent(pre_tool_hooks=[FactorStructureHook(store=store)])` without
creating any parallel agent/DSL framework. Hard-blocks ONLY exact IEEE-754-safe AST isomorphisms
(single-node commutativity, exact 0/1 identities, idempotent wrappers) while never merging distinct
floating-point thresholds, non-associative parenthesizations, or distinct economic subtrees.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from alphaforge.harness.agent import PreToolDecision
from alphaforge.harness.ledger import AlphaStore
from alphaforge.sandbox.dsl import validate_expression

_IDEMPOTENT_UNARY_OPS: Set[str] = {"rank", "group_rank", "zscore", "group_neutralize", "scale"}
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


def _format_exact_number(val: float) -> str:
    """Lossless numeric formatting: never truncates distinct float thresholds like 1e-13 vs 0."""
    if val == 0.0:
        return "0"
    if float(val).is_integer() and abs(val) < 1e16:
        return str(int(val))
    return repr(float(val))


def _canonical_node(node: ast.AST, *, mask_constants: bool = False) -> Tuple[str, Optional[float], Optional[str]]:
    """Bottom-up canonicalizer returning `(canonical_str, exact_const_val_or_None, outer_call_name_or_None)`.

    Preserves exact IEEE-754 grouping (never reassociates `(a+b)+c` with `a+(b+c)`), uses exact 0/1
    identity checks (never epsilon tolerance), and collapses idempotent wrappers after child normalization.
    """
    if isinstance(node, ast.Expression):
        return _canonical_node(node.body, mask_constants=mask_constants)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        fval = float(node.value)
        if mask_constants:
            return "<K>", fval, None
        return _format_exact_number(fval), fval, None

    if isinstance(node, ast.Name):
        return node.id, None, None

    if isinstance(node, ast.UnaryOp):
        c_str, c_val, c_fn = _canonical_node(node.operand, mask_constants=mask_constants)
        if isinstance(node.op, ast.UAdd):
            return c_str, c_val, c_fn
        if isinstance(node.op, ast.USub):
            if c_val is not None:
                neg_v = -c_val
                if mask_constants:
                    return ("<K>" if neg_v == 0.0 else "(-<K>)"), neg_v, None
                return _format_exact_number(neg_v), neg_v, None
            # Exact double-negation elimination: -(-x) -> x.
            if c_str.startswith("(-") and c_str.endswith(")"):
                inner = c_str[2:-1]
                return inner, None, None
            return f"(-{c_str})", None, None

    if isinstance(node, ast.BinOp):
        l_str, l_val, l_fn = _canonical_node(node.left, mask_constants=mask_constants)
        r_str, r_val, r_fn = _canonical_node(node.right, mask_constants=mask_constants)

        if isinstance(node.op, ast.Add):
            if l_val == 0.0:
                return r_str, r_val, r_fn
            if r_val == 0.0:
                return l_str, l_val, l_fn
            # Single-node commutativity only (`a + b == b + a` is IEEE-754 exact; preserves parenthesization).
            a, b = sorted((l_str, r_str))
            return f"({a}+{b})", None, None

        if isinstance(node.op, ast.Mult):
            if l_val == 1.0:
                return r_str, r_val, r_fn
            if r_val == 1.0:
                return l_str, l_val, l_fn
            # Single-node commutativity only (`a * b == b * a` is IEEE-754 exact).
            a, b = sorted((l_str, r_str))
            return f"({a}*{b})", None, None

        if isinstance(node.op, ast.Sub):
            if r_val == 0.0:
                return l_str, l_val, l_fn
            if l_val == 0.0:
                if r_val is not None:
                    neg_v = -r_val
                    return ("<K>" if mask_constants else _format_exact_number(neg_v)), neg_v, None
                return f"(-{r_str})", None, None
            return f"({l_str}-{r_str})", None, None

        if isinstance(node.op, ast.Div):
            if r_val == 1.0:
                return l_str, l_val, l_fn
            return f"({l_str}/{r_str})", None, None

    if isinstance(node, ast.Compare):
        cmp_map = {ast.Gt: ">", ast.Lt: "<", ast.GtE: ">=", ast.LtE: "<="}
        sym = cmp_map[type(node.ops[0])]
        l_str, _, _ = _canonical_node(node.left, mask_constants=mask_constants)
        r_str, _, _ = _canonical_node(node.comparators[0], mask_constants=mask_constants)
        return f"({l_str}{sym}{r_str})", None, None

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = node.func.id
        norm_args = [_canonical_node(a, mask_constants=mask_constants) for a in node.args]
        # Collapse idempotent unary wrappers AFTER child normalization (e.g. rank(rank(x) + 0) -> rank(x)).
        if fn in _IDEMPOTENT_UNARY_OPS and len(norm_args) == 1 and norm_args[0][2] == fn:
            return norm_args[0][0], norm_args[0][1], fn

        args_s = [a[0] for a in norm_args]
        if fn in _COMMUTATIVE_TWO_ARG_OPS and len(args_s) == 2:
            args_s = sorted(args_s)
        elif fn in _COMMUTATIVE_TS_PAIR_OPS and len(args_s) == 3:
            args_s = sorted(args_s[:2]) + [args_s[2]]
        return f"{fn}({','.join(args_s)})", None, fn

    return ast.dump(node, include_attributes=False), None, None


def canonicalize_factor_ast(expr: str) -> Optional[CanonicalASTSignature]:
    """Return canonical exact-isomorphism & window-masked skeleton signatures for a valid DSL expression."""
    val = validate_expression(expr)
    if not val.valid:
        return None
    tree = ast.parse(expr.strip(), mode="eval")
    canon, _, _ = _canonical_node(tree, mask_constants=False)
    skel, _, _ = _canonical_node(tree, mask_constants=True)
    return CanonicalASTSignature(
        canonical_expr=canon,
        canonical_hash=hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16],
        skeleton_expr=skel,
        skeleton_hash=hashlib.sha256(skel.encode("utf-8")).hexdigest()[:16],
        fields_used=val.fields_used,
        operators_used=val.operators_used,
    )


def diagnose_and_suggest_repairs(
    backtest_entry: Dict[str, Any],
    *,
    corr_limit: float = 0.70,
    min_abs_icir: float = 1.0,
    max_turnover: float = 0.45,
    min_coverage: float = 0.75,
) -> Dict[str, Any]:
    """Produce deterministic multi-etiology DSL structural surgery suggestions aligned with AlphaStore funnel stages."""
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

    if stage in {"correlation_repair", "quality_and_correlation"} or max_corr >= corr_limit:
        etiologies.append("correlation_wall")
        if peer_id:
            suggestions.append(
                f"Correlation wall ({max_corr:.2f} vs {peer_id}): call residual_repair("
                f"candidate_expr='{expr}', peer_id='{peer_id}') or switch feature family (dv_ttm / pe_ttm / pb / turnover / amount)."
            )
        else:
            suggestions.append(
                f"Correlation wall ({max_corr:.2f}): switch feature family away from pure price reversal."
            )

    if stage in {"turnover_repair", "rejected_turnover"} or turnover > max_turnover or lo_turnover > max_turnover:
        etiologies.append("high_turnover")
        suggestions.append(
            "High turnover friction: apply temporal smoothing (decay_linear(x, 8) or ts_mean(x, 10)) "
            "or multiply by turnover-cooling gate rank(-ts_mean(turnover, 5) / (ts_mean(turnover, 20) + 0.0001))."
        )

    if stage == "rejected_coverage" or coverage < min_coverage:
        etiologies.append("low_coverage")
        suggestions.append(
            f"Low coverage ({coverage:.2%} < {min_coverage:.0%}): shorten rolling window (<= 20) or avoid sparse fundamental fields."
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

    if stage in {"quality_repair", "quality_and_correlation", "rejected_quality"} or abs_icir < min_abs_icir:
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

    - Hard-blocks exact IEEE-754-safe AST isomorphisms against already-executed pool/episode expressions.
    - Never registers unexecuted expressions (so a downstream hook rejection never pollutes the index).
    - Incrementally indexes new pool/artifact expressions in O(1) amortized time per turn.
    """

    def __init__(
        self,
        *,
        store: Optional[AlphaStore] = None,
        seed_expressions: Optional[Sequence[Tuple[str, str]]] = None,
        block_exact_isomorphism: bool = True,
        track_near_duplicates: bool = True,
        as_of_date: Optional[str] = None,
        evaluation_key: Optional[str] = None,
    ) -> None:
        self.store = store
        self.block_exact_isomorphism = bool(block_exact_isomorphism)
        self.track_near_duplicates = bool(track_near_duplicates)
        self.as_of_date = as_of_date
        self.evaluation_key = evaluation_key
        self._seed_expressions: Tuple[Tuple[str, str], ...] = tuple(seed_expressions or ())
        self._canon_index: Dict[str, str] = {}
        self._skeleton_index: Dict[str, str] = {}
        self._indexed_pool_ids: Set[str] = set()
        self._indexed_bt_keys: Set[Tuple[int, str]] = set()
        self._seed_from_store_and_list(self._seed_expressions)

    def scope_to_as_of(self, as_of_date: str, *, evaluation_key: Optional[str] = None) -> None:
        """Rebuild the store-backed index strictly <= `as_of_date` so future pool entries cannot leak."""
        self.as_of_date = as_of_date
        if evaluation_key is not None:
            self.evaluation_key = evaluation_key
        self._canon_index.clear()
        self._skeleton_index.clear()
        self._indexed_pool_ids.clear()
        self._indexed_bt_keys.clear()
        self._seed_from_store_and_list(self._seed_expressions)

    def _register_expr(self, label: str, expr: str) -> None:
        sig = canonicalize_factor_ast(expr)
        if sig is None:
            return
        self._canon_index.setdefault(sig.canonical_hash, label)
        self._skeleton_index.setdefault(sig.skeleton_hash, label)

    def _seed_from_store_and_list(self, seed_expressions: Sequence[Tuple[str, str]]) -> None:
        for label, expr in seed_expressions:
            self._register_expr(label, expr)
        self._sync_store()

    def _sync_store(self) -> None:
        if self.store is None:
            return
        if self.as_of_date is not None:
            snap = self.store.get_pool_snapshot(
                self.as_of_date,
                include_starters=False,
                evaluation_key=self.evaluation_key,
            )
            pool_factors = snap.factors
        else:
            pool_factors = self.store.get_pool_factors()
        for pf in pool_factors:
            if pf.factor_id not in self._indexed_pool_ids:
                self._indexed_pool_ids.add(pf.factor_id)
                self._register_expr(pf.factor_id, pf.expression)

    def _sync_from_artifacts(self, artifacts: Dict[str, Any]) -> None:
        self._sync_store()
        art_id = id(artifacts)
        for bt in artifacts.get("backtests") or []:
            fid = str(bt.get("factor_id", "prior_backtest"))
            expr = str(bt.get("expression", ""))
            key = (art_id, fid)
            if expr and key not in self._indexed_bt_keys:
                self._indexed_bt_keys.add(key)
                self._register_expr(fid, expr)

    def _funnel_thresholds(self) -> Dict[str, float]:
        if self.store is None:
            return {"corr_limit": 0.70, "min_abs_icir": 1.0, "max_turnover": 0.45, "min_coverage": 0.75}
        return {
            "corr_limit": float(self.store.corr_limit),
            "min_abs_icir": float(self.store.min_abs_icir),
            "max_turnover": float(self.store.max_turnover),
            "min_coverage": float(self.store.min_coverage),
        }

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
            return PreToolDecision(allow=True)

        self._sync_from_artifacts(artifacts)
        thresh = self._funnel_thresholds()

        latest_bts = artifacts.get("backtests") or []
        repair_advice = diagnose_and_suggest_repairs(latest_bts[-1], **thresh) if latest_bts else None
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

        # Do NOT register before execution succeeds; _sync_from_artifacts indexes only executed backtests!
        return PreToolDecision(allow=True)
