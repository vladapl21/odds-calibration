"""Fractional Kelly staking over model-vs-market disagreements.

Full Kelly is optimal only if your probabilities are exactly right, which
they are not; overbetting a wrong edge is ruinous, so quarter Kelly is the
default. min_edge filters out noise-level disagreements that are really just
the two probability estimates wobbling around the same value.
"""

import numpy as np
import pandas as pd

from .backtest import prob_matrix
from .calibration import OUTCOMES, one_hot


def kelly_fraction(p: float, odds: float) -> float:
    """Optimal bankroll fraction for prob p at decimal odds. 0 if no edge."""
    b = odds - 1.0
    if b <= 0:
        return 0.0
    return max(0.0, (p * b - (1.0 - p)) / b)


def simulate(preds: pd.DataFrame, fraction: float = 0.25, min_edge: float = 0.03,
             start_bankroll: float = 1.0) -> dict:
    """Bet every outcome where model prob exceeds market prob by min_edge."""
    model = prob_matrix(preds, "model")
    odds = preds[["odds_h", "odds_d", "odds_a"]].to_numpy()
    market = prob_matrix(preds, "market")
    won = one_hot(preds["result"]).astype(bool)

    bankroll = start_bankroll
    history = [bankroll]
    n_bets = n_wins = 0
    staked = returned = 0.0

    for i in range(len(preds)):
        for j in range(len(OUTCOMES)):
            edge = model[i, j] - market[i, j]
            if edge < min_edge:
                continue
            f = fraction * kelly_fraction(model[i, j], odds[i, j])
            if f <= 0:
                continue
            stake = f * bankroll
            bankroll -= stake
            staked += stake
            n_bets += 1
            if won[i, j]:
                bankroll += stake * odds[i, j]
                returned += stake * odds[i, j]
                n_wins += 1
        history.append(bankroll)

    return {
        "final_bankroll": bankroll,
        "return_pct": (bankroll / start_bankroll - 1.0) * 100,
        "n_bets": n_bets,
        "hit_rate": n_wins / n_bets if n_bets else float("nan"),
        "roi_per_bet_pct": ((returned - staked) / staked * 100) if staked else float("nan"),
        "max_drawdown_pct": _max_drawdown(history) * 100,
        "history": np.array(history),
    }


def _max_drawdown(history) -> float:
    h = np.asarray(history)
    peak = np.maximum.accumulate(h)
    return float(np.max((peak - h) / peak))
