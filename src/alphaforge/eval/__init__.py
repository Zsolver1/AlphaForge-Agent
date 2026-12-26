"""Non-saturating Hard OOS Benchmarks, Rigorous Attribution/Pareto Suites, Memory Poisoning, and External Baselines."""

from alphaforge.eval.baselines import (
    run_alphaagent_factor_episode,
    run_direct_rag_episode,
    run_rdagent_factor_episode,
    run_react_episode,
    run_reflexion_episode,
)
from alphaforge.eval.hard_bench import (
    build_crowded_pool_factor_suite,
    build_hard_agent_suite,
    evaluate_crowded_factor_episode_oos,
    evaluate_hard_agent_episode,
)
from alphaforge.eval.memory_poisoning import run_memory_poisoning_benchmark
from alphaforge.eval.rigorous_eval import (
    WalkForwardFold,
    bootstrap_ci,
    build_data_provenance_card,
    build_sealed_eval_60,
    build_walk_forward_splits,
    evaluate_marginal_portfolio_contribution,
    paired_bootstrap_delta_ci,
    run_mmr_pareto_benchmark,
)

__all__ = [
    "WalkForwardFold",
    "bootstrap_ci",
    "build_crowded_pool_factor_suite",
    "build_data_provenance_card",
    "build_hard_agent_suite",
    "build_sealed_eval_60",
    "build_walk_forward_splits",
    "evaluate_crowded_factor_episode_oos",
    "evaluate_hard_agent_episode",
    "evaluate_marginal_portfolio_contribution",
    "paired_bootstrap_delta_ci",
    "run_alphaagent_factor_episode",
    "run_direct_rag_episode",
    "run_memory_poisoning_benchmark",
    "run_mmr_pareto_benchmark",
    "run_rdagent_factor_episode",
    "run_react_episode",
    "run_reflexion_episode",
]
