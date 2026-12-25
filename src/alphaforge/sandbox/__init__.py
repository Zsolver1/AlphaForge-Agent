"""A-share vectorized backtesting sandbox, safe factor DSL parser, grounded scorer, and RecSys recommender."""

from alphaforge.sandbox.backtester import (
    BacktestConfig,
    BacktestResult,
    backtest_expression,
    backtest_factor_matrix,
    neutralize_cross_section,
)
from alphaforge.sandbox.dsl import (
    ALL_OPS,
    ALLOWED_FIELDS,
    DSLValidationResult,
    evaluate_expression,
    validate_expression,
)
from alphaforge.sandbox.panel import (
    MarketPanel,
    board_limit_pct,
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    normalize_trade_date,
    normalize_ts_code,
    save_panel_npz,
)
from alphaforge.sandbox.recommender import (
    RecommendationResult,
    RecommendedStock,
    UserPreference,
    recommend_stocks,
)
from alphaforge.sandbox.scorer import (
    FactorContribution,
    PoolFactor,
    StockScorecard,
    TimeMachineOutcome,
    default_starter_pool,
    score_stock,
)

__all__ = [
    "ALL_OPS",
    "ALLOWED_FIELDS",
    "BacktestConfig",
    "BacktestResult",
    "DSLValidationResult",
    "FactorContribution",
    "MarketPanel",
    "PoolFactor",
    "RecommendationResult",
    "RecommendedStock",
    "StockScorecard",
    "TimeMachineOutcome",
    "UserPreference",
    "backtest_expression",
    "backtest_factor_matrix",
    "board_limit_pct",
    "default_starter_pool",
    "evaluate_expression",
    "load_panel_from_sqlite",
    "load_panel_npz",
    "make_synthetic_panel",
    "neutralize_cross_section",
    "normalize_trade_date",
    "normalize_ts_code",
    "recommend_stocks",
    "save_panel_npz",
    "score_stock",
    "validate_expression",
]
