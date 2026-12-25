"""Safe AST-based Factor DSL compiler with zero-eval execution and hard anti-lookahead checks."""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Union

import numpy as np
import pandas as pd

from alphaforge.sandbox.panel import MarketPanel

ArrayOrScalar = Union[np.ndarray, float]

ALLOWED_FIELDS: Set[str] = {
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "amount",
    "returns",
    "pct_chg",
    "turnover",
    "turnover_free",
    "volume_ratio",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "dv_ttm",
    "total_mv",
    "circ_mv",
    "log_mv",
}

# Operators requiring a strictly positive integer rolling/lag window as their last argument.
TS_WINDOW_OPS: Dict[str, int] = {
    "delay": 2,
    "ts_delta": 2,
    "ts_mean": 2,
    "ts_std": 2,
    "ts_sum": 2,
    "ts_min": 2,
    "ts_max": 2,
    "ts_rank": 2,
    "decay_linear": 2,
    "ts_argmax": 2,
    "ts_corr": 3,
    "ts_cov": 3,
}

CS_OPS: Dict[str, Tuple[int, int]] = {
    "rank": (1, 1),
    "zscore": (1, 1),
    "scale": (1, 1),
    "winsorize": (1, 2),
    "group_neutralize": (1, 1),
    "group_rank": (1, 1),
}

ELEM_OPS: Dict[str, Tuple[int, int]] = {
    "abs": (1, 1),
    "log": (1, 1),
    "sign": (1, 1),
    "sqrt": (1, 1),
    "signed_power": (2, 2),
    "clip": (3, 3),
    "where": (3, 3),
    "min": (2, 2),
    "max": (2, 2),
}

ALL_OPS: Set[str] = set(TS_WINDOW_OPS) | set(CS_OPS) | set(ELEM_OPS)

ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)
ALLOWED_CMPOPS = (ast.Gt, ast.Lt, ast.GtE, ast.LtE)


@dataclass(frozen=True)
class DSLValidationResult:
    valid: bool
    ast_hash: str
    depth: int
    operators_used: Tuple[str, ...]
    fields_used: Tuple[str, ...]
    violations: Tuple[str, ...] = field(default_factory=tuple)


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(ch) for ch in children)


def _canonical_ast_repr(node: ast.AST) -> str:
    if isinstance(node, ast.Expression):
        return _canonical_ast_repr(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, float):
            return f"{node.value:.8g}"
        return repr(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.UnaryOp):
        op = "+" if isinstance(node.op, ast.UAdd) else "-"
        return f"({op}{_canonical_ast_repr(node.operand)})"
    if isinstance(node, ast.BinOp):
        op_map = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
        sym = op_map[type(node.op)]
        return f"({_canonical_ast_repr(node.left)}{sym}{_canonical_ast_repr(node.right)})"
    if isinstance(node, ast.Compare):
        cmp_map = {ast.Gt: ">", ast.Lt: "<", ast.GtE: ">=", ast.LtE: "<="}
        sym = cmp_map[type(node.ops[0])]
        return f"({_canonical_ast_repr(node.left)}{sym}{_canonical_ast_repr(node.comparators[0])})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args_s = ",".join(_canonical_ast_repr(a) for a in node.args)
        return f"{node.func.id}({args_s})"
    return ast.dump(node, include_attributes=False)


def _extract_const_int(node: ast.AST) -> Tuple[bool, int]:
    """Extract an integer literal (including unary minus to detect negative lookahead lags!)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return True, int(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        val = int(node.operand.value)
        return True, -val if isinstance(node.op, ast.USub) else val
    return False, 0


def validate_expression(
    expr: str,
    *,
    max_depth: int = 8,
    max_length: int = 300,
    max_window: int = 250,
    allowed_fields: Set[str] = ALLOWED_FIELDS,
) -> DSLValidationResult:
    """Strictly validate a factor DSL string before execution (zero-tolerance static safety gate)."""
    text = (expr or "").strip()
    violations: List[str] = []
    if not text:
        return DSLValidationResult(False, "", 0, (), (), ("EMPTY_EXPRESSION",))
    if len(text) > max_length:
        violations.append(f"EXPR_TOO_LONG:{len(text)}>{max_length}")

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        return DSLValidationResult(False, "", 0, (), (), (f"SYNTAX_ERROR:{exc.msg}",))

    depth = _ast_depth(tree.body)
    if depth > max_depth:
        violations.append(f"AST_DEPTH_EXCEEDED:{depth}>{max_depth}")

    ops_used: List[str] = []
    fields_used: List[str] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.Expression):
            _walk(node.body)
            return
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                violations.append(f"FORBIDDEN_LITERAL:{type(node.value).__name__}")
            return
        if isinstance(node, ast.Name):
            if node.id not in allowed_fields:
                violations.append(f"UNKNOWN_FIELD:{node.id}")
            else:
                fields_used.append(node.id)
            return
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, ALLOWED_UNARYOPS):
                violations.append(f"FORBIDDEN_UNARY_OP:{type(node.op).__name__}")
            _walk(node.operand)
            return
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, ALLOWED_BINOPS):
                violations.append(f"FORBIDDEN_BIN_OP:{type(node.op).__name__}")
            _walk(node.left)
            _walk(node.right)
            return
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or not isinstance(node.ops[0], ALLOWED_CMPOPS):
                violations.append("FORBIDDEN_COMPARE")
            _walk(node.left)
            for comp in node.comparators:
                _walk(comp)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                violations.append("FORBIDDEN_CALL_TARGET")
                return
            if node.keywords:
                violations.append(f"KEYWORD_ARGS_NOT_ALLOWED:{node.func.id}")
            fn = node.func.id
            if fn not in ALL_OPS:
                violations.append(f"UNKNOWN_OPERATOR:{fn}")
                return
            ops_used.append(fn)
            if fn in TS_WINDOW_OPS:
                req = TS_WINDOW_OPS[fn]
                if len(node.args) != req:
                    violations.append(f"ARITY_MISMATCH:{fn}:expected_{req}_got_{len(node.args)}")
                else:
                    for arg in node.args[:-1]:
                        _walk(arg)
                    is_int, win = _extract_const_int(node.args[-1])
                    if not is_int:
                        violations.append(f"NON_INTEGER_WINDOW:{fn}")
                    elif win <= 0:
                        violations.append(f"LOOKAHEAD_OR_NONPOSITIVE_WINDOW:{fn}({win})")
                    elif win > max_window:
                        violations.append(f"WINDOW_TOO_LARGE:{fn}({win}>{max_window})")
            else:
                lo, hi = CS_OPS.get(fn) or ELEM_OPS[fn]
                if not (lo <= len(node.args) <= hi):
                    violations.append(f"ARITY_MISMATCH:{fn}:expected_{lo}..{hi}_got_{len(node.args)}")
                for arg in node.args:
                    _walk(arg)
            return
        violations.append(f"FORBIDDEN_AST_NODE:{type(node).__name__}")

    _walk(tree)
    canonical = _canonical_ast_repr(tree) if not violations else text
    ast_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return DSLValidationResult(
        valid=len(violations) == 0,
        ast_hash=ast_hash,
        depth=depth,
        operators_used=tuple(sorted(set(ops_used))),
        fields_used=tuple(sorted(set(fields_used))),
        violations=tuple(violations),
    )


def _to_matrix(x: ArrayOrScalar, shape: Tuple[int, int]) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    return np.full(shape, float(x), dtype=np.float64)


def _cs_rank(x: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(x)
    return df.rank(axis=1, pct=True, method="average").to_numpy(dtype=np.float64)


def _cs_zscore(x: np.ndarray) -> np.ndarray:
    valid_rows = np.any(np.isfinite(x), axis=1)
    out = np.full_like(x, np.nan, dtype=np.float64)
    if not np.any(valid_rows):
        return out
    sub = x[valid_rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(sub, axis=1, keepdims=True)
        sd = np.nanstd(sub, axis=1, keepdims=True)
        out[valid_rows] = np.where(sd > 1e-12, (sub - mu) / sd, np.nan)
    return out


def _cs_scale(x: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = np.nansum(np.abs(x), axis=1, keepdims=True)
        return np.where(denom > 1e-12, x / denom, np.nan)


def _cs_winsorize(x: np.ndarray, k: float = 3.0) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    valid_rows = np.any(np.isfinite(x), axis=1)
    if not np.any(valid_rows):
        return out
    sub = x[valid_rows]
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(sub, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(sub - med), axis=1, keepdims=True)
        scale = np.maximum(1.4826 * mad, 1e-12)
        lo = med - k * scale
        hi = med + k * scale
        out[valid_rows] = np.clip(sub, lo, hi)
    return out


def _group_neutralize(x: np.ndarray, industries: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for ind in np.unique(industries):
        cols = np.where(industries == ind)[0]
        sub = x[:, cols]
        valid_rows = np.any(np.isfinite(sub), axis=1)
        if not np.any(valid_rows):
            continue
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(sub[valid_rows], axis=1, keepdims=True)
        out[np.ix_(valid_rows, cols)] = sub[valid_rows] - mu
    return out


def _group_rank(x: np.ndarray, industries: np.ndarray) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    for ind in np.unique(industries):
        cols = np.where(industries == ind)[0]
        out[:, cols] = _cs_rank(x[:, cols])
    return out


def _ts_delay(x: np.ndarray, d: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    if d < x.shape[0]:
        out[d:] = x[:-d]
    return out


def _ts_rolling_apply_rank(x: np.ndarray, d: int) -> np.ndarray:
    """Strictly causal rolling percentile rank of x[t] within x[t-d+1 : t+1]."""
    t_len, n_stocks = x.shape
    out = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
    if d <= 0 or t_len < d:
        return out
    # Vectorized over all N stocks at each day t (t_len is small, e.g. 250-2000).
    for t in range(d - 1, t_len):
        win = x[t - d + 1 : t + 1]
        cur = x[t : t + 1]
        valid = np.isfinite(win) & np.isfinite(cur)
        cnt = np.sum(valid, axis=0)
        lt = np.sum(valid & (win < cur), axis=0)
        eq = np.sum(valid & (win == cur), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(cnt >= max(2, d // 2), (lt + 0.5 * eq) / cnt, np.nan)
    return out


def _ts_decay_linear(x: np.ndarray, d: int) -> np.ndarray:
    t_len, n_stocks = x.shape
    out = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
    if d <= 0 or t_len < d:
        return out
    weights = np.arange(1, d + 1, dtype=np.float64)[:, None]
    for t in range(d - 1, t_len):
        win = x[t - d + 1 : t + 1]
        valid = np.isfinite(win)
        w_sum = np.sum(np.where(valid, weights, 0.0), axis=0)
        v_sum = np.sum(np.where(valid, win * weights, 0.0), axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[t] = np.where(w_sum > 0.0, v_sum / w_sum, np.nan)
    return out


def _ts_argmax(x: np.ndarray, d: int) -> np.ndarray:
    """Strictly causal index of rolling maximum normalized to [0, 1] (0=oldest, 1=today)."""
    t_len, n_stocks = x.shape
    out = np.full((t_len, n_stocks), np.nan, dtype=np.float64)
    if d <= 1 or t_len < d:
        return out
    for t in range(d - 1, t_len):
        win = x[t - d + 1 : t + 1]
        all_nan = np.all(np.isnan(win), axis=0)
        safe = np.where(np.isfinite(win), win, -np.inf)
        idx = np.argmax(safe, axis=0).astype(np.float64) / float(d - 1)
        out[t] = np.where(all_nan, np.nan, idx)
    return out


def evaluate_expression(
    expr: str,
    panel: MarketPanel,
    *,
    max_depth: int = 8,
    max_length: int = 300,
    max_window: int = 250,
) -> np.ndarray:
    """Validate and evaluate a factor DSL expression into a strictly causal [T, N] float64 matrix."""
    val = validate_expression(
        expr,
        max_depth=max_depth,
        max_length=max_length,
        max_window=max_window,
        allowed_fields=set(panel.fields.keys()) & ALLOWED_FIELDS,
    )
    if not val.valid:
        raise ValueError(f"Invalid factor DSL {expr!r}: {', '.join(val.violations)}")

    tree = ast.parse(expr.strip(), mode="eval")
    shape = (panel.n_days, panel.n_stocks)

    def _eval(node: ast.AST) -> ArrayOrScalar:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return panel.fields[node.id]
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            return -v if isinstance(node.op, ast.USub) else +v
        if isinstance(node, ast.BinOp):
            lhs = _eval(node.left)
            rhs = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, ast.Div):
                with np.errstate(divide="ignore", invalid="ignore"):
                    res = lhs / rhs
                    if isinstance(res, np.ndarray):
                        res = np.where(np.isfinite(res), res, np.nan)
                    return res
        if isinstance(node, ast.Compare):
            lhs = _eval(node.left)
            rhs = _eval(node.comparators[0])
            op = node.ops[0]
            with np.errstate(invalid="ignore"):
                if isinstance(op, ast.Gt):
                    mask = lhs > rhs
                elif isinstance(op, ast.Lt):
                    mask = lhs < rhs
                elif isinstance(op, ast.GtE):
                    mask = lhs >= rhs
                else:
                    mask = lhs <= rhs
            return np.asarray(mask, dtype=np.float64)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn in TS_WINDOW_OPS:
                _, d = _extract_const_int(node.args[-1])
                x = _to_matrix(_eval(node.args[0]), shape)
                if fn == "delay":
                    return _ts_delay(x, d)
                if fn == "ts_delta":
                    return x - _ts_delay(x, d)
                if fn == "ts_rank":
                    return _ts_rolling_apply_rank(x, d)
                if fn == "decay_linear":
                    return _ts_decay_linear(x, d)
                if fn == "ts_argmax":
                    return _ts_argmax(x, d)

                df_x = pd.DataFrame(x)
                min_p = max(2, d // 2) if d > 1 else 1
                if fn == "ts_mean":
                    return df_x.rolling(d, min_periods=min_p).mean().to_numpy(dtype=np.float64)
                if fn == "ts_std":
                    return df_x.rolling(d, min_periods=min_p).std(ddof=1).to_numpy(dtype=np.float64)
                if fn == "ts_sum":
                    return df_x.rolling(d, min_periods=min_p).sum().to_numpy(dtype=np.float64)
                if fn == "ts_min":
                    return df_x.rolling(d, min_periods=min_p).min().to_numpy(dtype=np.float64)
                if fn == "ts_max":
                    return df_x.rolling(d, min_periods=min_p).max().to_numpy(dtype=np.float64)
                if fn in {"ts_corr", "ts_cov"}:
                    y = _to_matrix(_eval(node.args[1]), shape)
                    df_y = pd.DataFrame(y)
                    if fn == "ts_corr":
                        out = df_x.rolling(d, min_periods=max(3, d // 2)).corr(df_y).to_numpy(dtype=np.float64)
                    else:
                        out = df_x.rolling(d, min_periods=max(3, d // 2)).cov(df_y).to_numpy(dtype=np.float64)
                    return np.where(np.isfinite(out), out, np.nan)

            if fn == "rank":
                return _cs_rank(_to_matrix(_eval(node.args[0]), shape))
            if fn == "zscore":
                return _cs_zscore(_to_matrix(_eval(node.args[0]), shape))
            if fn == "scale":
                return _cs_scale(_to_matrix(_eval(node.args[0]), shape))
            if fn == "winsorize":
                k = float(_eval(node.args[1])) if len(node.args) == 2 else 3.0
                return _cs_winsorize(_to_matrix(_eval(node.args[0]), shape), k=k)
            if fn == "group_neutralize":
                return _group_neutralize(_to_matrix(_eval(node.args[0]), shape), panel.industries)
            if fn == "group_rank":
                return _group_rank(_to_matrix(_eval(node.args[0]), shape), panel.industries)
            if fn == "abs":
                return np.abs(_eval(node.args[0]))
            if fn == "log":
                v = _to_matrix(_eval(node.args[0]), shape)
                return np.sign(v) * np.log1p(np.abs(v))
            if fn == "sign":
                return np.sign(_eval(node.args[0]))
            if fn == "sqrt":
                v = _to_matrix(_eval(node.args[0]), shape)
                return np.where(v >= 0.0, np.sqrt(np.maximum(v, 0.0)), np.nan)
            if fn == "signed_power":
                base = _to_matrix(_eval(node.args[0]), shape)
                p = float(_eval(node.args[1]))
                with np.errstate(invalid="ignore", over="ignore"):
                    out = np.sign(base) * (np.abs(base) ** p)
                    return np.where(np.isfinite(out), out, np.nan)
            if fn == "clip":
                v = _to_matrix(_eval(node.args[0]), shape)
                lo = float(_eval(node.args[1]))
                hi = float(_eval(node.args[2]))
                return np.clip(v, lo, hi)
            if fn == "where":
                cond = _to_matrix(_eval(node.args[0]), shape)
                a = _to_matrix(_eval(node.args[1]), shape)
                b = _to_matrix(_eval(node.args[2]), shape)
                return np.where(cond > 0.0, a, b)
            if fn == "min":
                return np.fmin(_eval(node.args[0]), _eval(node.args[1]))
            if fn == "max":
                return np.fmax(_eval(node.args[0]), _eval(node.args[1]))

        raise ValueError(f"Unsupported AST expression node: {type(node).__name__}")

    result = _to_matrix(_eval(tree), shape)
    return np.where(np.isfinite(result), result, np.nan)
