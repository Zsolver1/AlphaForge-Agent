"""CLI to ask about any A-share stock (0-100 grounded score) or generate an active recommendation pitch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from alphaforge.harness import (
    AlphaForgeAgent,
    OpenAICompatBackend,
    SkillMemory,
    render_grounded_pitch,
)
from alphaforge.sandbox import (
    load_panel_from_sqlite,
    load_panel_npz,
    make_synthetic_panel,
    recommend_stocks,
    score_stock,
)
from alphaforge.sandbox.recommender import UserPreference


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaForge-Agent CLI: grounded stock scoring & active recommendation.")
    parser.add_argument("--data", default="data/processed/ashare_top500.npz")
    parser.add_argument("--symbol", default="", help="Stock code or Chinese name (e.g., 600519.SH or 平安银行).")
    parser.add_argument("--recommend", action="store_true", help="Generate active Top-K stock recommendation + pitch.")
    parser.add_argument("--style", default="defensive_value", choices=["balanced", "defensive_value", "short_reversal", "low_vol", "momentum"])
    parser.add_argument("--anchor", default="", help="Optional anchor stock for CGIR controllable I2I recommendation.")
    parser.add_argument("--improve-dim", default="", help="Optional CGIR dimension to improve (e.g., volatility, value, reversal).")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--as-of", default="latest")
    parser.add_argument("--reveal", type=int, default=0, help="Optional Time-Machine future trading days to reveal.")
    parser.add_argument("--base-url", default="", help="Optional local vLLM/Ollama/OpenAI API base URL.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    args = parser.parse_args()

    p = Path(args.data)
    if p.exists() and p.suffix == ".npz":
        panel = load_panel_npz(p)
    elif p.exists() and p.suffix == ".db":
        panel = load_panel_from_sqlite(p, top_n_liquid=500)
    else:
        panel = make_synthetic_panel(n_days=200, n_stocks=60)

    as_of = None if args.as_of.lower() == "latest" else args.as_of

    if args.recommend or not args.symbol:
        rec = recommend_stocks(
            panel,
            as_of_date=as_of,
            preference=UserPreference(
                style=args.style,
                anchor_symbol=args.anchor or None,
                improve_dim=args.improve_dim or None,
                top_k=args.top_k,
            ),
            reveal_horizon=args.reveal,
        )
        print(render_grounded_pitch(rec.to_dict()))
        if rec.portfolio_excess_return is not None:
            print(
                f"\n[Time-Machine {args.reveal}d] Portfolio={rec.portfolio_return*100:+.2f}% | "
                f"Market={rec.market_return*100:+.2f}% | Excess={rec.portfolio_excess_return*100:+.2f}% | "
                f"NDCG@{args.top_k}={rec.ndcg_at_k:.4f}"
            )
    else:
        card = score_stock(panel, args.symbol, as_of_date=as_of, reveal_horizon=args.reveal)
        print(json.dumps(card.to_dict(), ensure_ascii=False, indent=2))

    if args.base_url:
        backend = OpenAICompatBackend(base_url=args.base_url, model=args.model)
        agent = AlphaForgeAgent(panel, skill_memory=SkillMemory(), default_as_of_date=as_of)
        q = (
            f"请按 {args.style} 风格主动推荐 {args.top_k} 只 A 股并输出推荐话术"
            if (args.recommend or not args.symbol)
            else f"请评估 {args.symbol} 的量化打分与核心正负因子"
        )
        ep = agent.run_episode(q, backend, task_type="recommend_stocks" if (args.recommend or not args.symbol) else "ask_stock")
        print("\n=== Local LLM Agent Answer ===\n" + ep.final_answer)


if __name__ == "__main__":
    main()
