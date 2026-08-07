"""End-to-end run on real data. Downloads seasons on first run (needs network).

    python scripts/run_pipeline.py --league E0 --from 2005 --to 2024
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from odds_calibration.backtest import prob_matrix, walk_forward
from odds_calibration.calibration import (brier_score, expected_calibration_error,
                                          implied_probabilities, overround,
                                          reliability_table)
from odds_calibration.features import build_features
from odds_calibration.ingest import load_matches
from odds_calibration.model import EloLogistic, GBMModel
from odds_calibration.strategy import simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league", default="E0", help="E0=Premier League, D1=Bundesliga, SP1=La Liga...")
    ap.add_argument("--from", dest="start", type=int, default=2005)
    ap.add_argument("--to", dest="end", type=int, default=2024)
    ap.add_argument("--min-edge", type=float, default=0.03)
    ap.add_argument("--kelly", type=float, default=0.25)
    args = ap.parse_args()

    print(f"Loading {args.league} seasons {args.start}-{args.end}...")
    df = load_matches(range(args.start, args.end + 1), league=args.league)
    print(f"  {len(df)} matches with closing odds")

    ovr = overround(df[["odds_h", "odds_d", "odds_a"]].to_numpy())
    print(f"  mean bookmaker margin: {ovr.mean() - 1:.2%}")

    print("\nBuilding features (chronological, no lookahead)...")
    df = build_features(df)

    print("\n=== How calibrated is the market itself? ===")
    market = implied_probabilities(df[["odds_h", "odds_d", "odds_a"]].to_numpy(), "power")
    print(f"  market Brier: {brier_score(market, df['result']):.4f}  "
          f"(uniform guessing = 0.6667)")
    print(f"  market ECE:   {expected_calibration_error(market, df['result']):.4f}")
    print("  reliability (predicted vs observed):")
    for mid, pred, obs, n in reliability_table(market, df["result"]):
        print(f"    bin {mid:.2f}: predicted {pred:.3f}  observed {obs:.3f}  (n={n})")

    for name, factory in [("Elo-logistic baseline", EloLogistic), ("Gradient boosting", GBMModel)]:
        print(f"\n=== Walk-forward: {name} ===")
        preds = walk_forward(df, factory)
        bm = brier_score(prob_matrix(preds, "model"), preds["result"])
        bk = brier_score(prob_matrix(preds, "market"), preds["result"])
        em = expected_calibration_error(prob_matrix(preds, "model"), preds["result"])
        print(f"  model Brier:  {bm:.4f}   model ECE: {em:.4f}")
        print(f"  market Brier: {bk:.4f}   ({'model ahead' if bm < bk else 'market ahead'})")

        s = simulate(preds, fraction=args.kelly, min_edge=args.min_edge)
        print(f"  strategy: {s['n_bets']} bets | hit rate {s['hit_rate']:.1%} | "
              f"ROI/bet {s['roi_per_bet_pct']:+.2f}% | "
              f"final bankroll {s['final_bankroll']:.3f}x | "
              f"max drawdown {s['max_drawdown_pct']:.1f}%")


if __name__ == "__main__":
    main()