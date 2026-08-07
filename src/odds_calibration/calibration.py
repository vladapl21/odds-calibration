"""Turning odds into probabilities, and measuring whether probabilities are honest.

Decimal odds embed a bookmaker margin (the "overround"): summed inverse odds
exceed 1. Two removal methods here. Proportional is the standard baseline;
the power method pushes more of the margin onto longshots, which better
matches how books actually shade their prices (favourite-longshot bias).
"""

import numpy as np

OUTCOMES = ["H", "D", "A"]


def implied_probabilities(odds: np.ndarray, method: str = "proportional") -> np.ndarray:
    """(n, 3) decimal odds -> (n, 3) probabilities summing to 1 per row."""
    odds = np.asarray(odds, dtype=float)
    raw = 1.0 / odds

    if method == "proportional":
        return raw / raw.sum(axis=1, keepdims=True)

    if method == "power":
        # find k per row so that sum((1/o)^k) = 1, by bisection
        out = np.empty_like(raw)
        for i, r in enumerate(raw):
            lo, hi = 0.5, 2.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if (r ** mid).sum() > 1.0:
                    lo = mid
                else:
                    hi = mid
            out[i] = r ** ((lo + hi) / 2)
        return out / out.sum(axis=1, keepdims=True)

    raise ValueError(f"unknown method: {method}")


def overround(odds: np.ndarray) -> np.ndarray:
    """Bookmaker margin per row; ~1.02-1.07 for big-league closing lines."""
    return (1.0 / np.asarray(odds, dtype=float)).sum(axis=1)


def one_hot(results) -> np.ndarray:
    idx = np.array([OUTCOMES.index(r) for r in results])
    out = np.zeros((len(idx), 3))
    out[np.arange(len(idx)), idx] = 1.0
    return out


def brier_score(probs: np.ndarray, results) -> float:
    """Multiclass Brier. Lower is better; 3-way uniform guessing scores 0.6667."""
    y = one_hot(results)
    return float(np.mean(np.sum((probs - y) ** 2, axis=1)))


def reliability_table(probs: np.ndarray, results, n_bins: int = 10):
    """Bin predicted probability vs observed frequency, pooled over outcomes.

    A calibrated forecaster's rows satisfy predicted ~= observed. Returns
    (bin_mid, mean_predicted, observed_freq, count) rows, skipping empty bins.
    """
    p = probs.ravel()
    y = one_hot(results).ravel()
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.sum() == 0:
            continue
        rows.append(((lo + hi) / 2, p[mask].mean(), y[mask].mean(), int(mask.sum())))
    return rows


def expected_calibration_error(probs: np.ndarray, results, n_bins: int = 10) -> float:
    """Count-weighted mean |predicted - observed| over reliability bins."""
    rows = reliability_table(probs, results, n_bins)
    total = sum(n for *_, n in rows)
    return float(sum(abs(pred - obs) * n for _, pred, obs, n in rows) / total)
