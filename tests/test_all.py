"""Tests. Run with pytest, or `python tests/test_all.py` if pytest is absent."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from odds_calibration.backtest import prob_matrix, walk_forward
from odds_calibration.calibration import (brier_score, expected_calibration_error,
                                          implied_probabilities, one_hot, overround)
from odds_calibration.features import Elo, build_features
from odds_calibration.model import EloLogistic
from odds_calibration.strategy import kelly_fraction, simulate
from synthetic import make_league


# ---------- calibration math ----------

def test_implied_probs_sum_to_one():
    odds = np.array([[2.1, 3.4, 3.6], [1.3, 5.5, 11.0]])
    for method in ("proportional", "power"):
        p = implied_probabilities(odds, method)
        assert np.allclose(p.sum(axis=1), 1.0, atol=1e-9)
        assert (p > 0).all()


def test_overround_positive_for_real_quotes():
    odds = np.array([[2.1, 3.4, 3.6]])
    assert overround(odds)[0] > 1.0


def test_power_method_shades_longshots_more():
    # removing margin by power should give the longshot LESS prob than proportional
    odds = np.array([[1.2, 6.0, 15.0]])
    prop = implied_probabilities(odds, "proportional")[0]
    powr = implied_probabilities(odds, "power")[0]
    assert powr[2] < prop[2]
    assert powr[0] > prop[0]


def test_brier_bounds():
    results = ["H", "A", "D"]
    perfect = one_hot(results)
    assert brier_score(perfect, results) == 0.0
    uniform = np.full((3, 3), 1 / 3)
    assert abs(brier_score(uniform, results) - 2 / 3) < 1e-9


def test_true_probs_are_calibrated_on_synthetic():
    df = make_league(n_teams=14, n_seasons=8)
    p = df[["true_h", "true_d", "true_a"]].to_numpy()
    ece = expected_calibration_error(p, df["result"], n_bins=10)
    assert ece < 0.03, f"true probabilities should be near-perfectly calibrated, got {ece}"


# ---------- Elo ----------

def test_elo_symmetric_start():
    e = Elo(home_adv=0.0)
    assert abs(e.expected_home("A", "B") - 0.5) < 1e-12


def test_elo_home_advantage_shifts_up():
    assert Elo(home_adv=60).expected_home("A", "B") > 0.5


def test_elo_winner_gains():
    e = Elo()
    before = e.rating["A"]
    e.update("A", "B", 3, 0)
    assert e.rating["A"] > before
    assert e.rating["B"] < e.base


# ---------- lookahead ----------

def test_no_lookahead_in_features():
    df = make_league(n_teams=8, n_seasons=3)
    feats1 = build_features(df)

    tampered = df.copy()
    last = tampered.index[-1]
    tampered.loc[last, ["home_goals", "away_goals", "result"]] = [9, 0, "H"]
    feats2 = build_features(tampered)

    cols = ["elo_diff", "home_form", "away_form", "home_gd5"]
    a = feats1.loc[feats1.index != last, cols].to_numpy()
    b = feats2.loc[feats2.index != last, cols].to_numpy()
    assert np.array_equal(a, b), "changing a later result moved an earlier feature"


# ---------- Kelly ----------

def test_kelly_zero_without_edge():
    assert kelly_fraction(0.5, 2.0) == 0.0        # fair coin at fair odds
    assert kelly_fraction(0.4, 2.0) == 0.0        # negative edge clamps to 0


def test_kelly_known_value():
    # p=0.6 at evens: f = (0.6*1 - 0.4)/1 = 0.2
    assert abs(kelly_fraction(0.6, 2.0) - 0.2) < 1e-12


# ---------- pipeline ----------

def test_walk_forward_end_to_end():
    df = build_features(make_league(n_teams=10, n_seasons=6))
    preds = walk_forward(df, EloLogistic, min_train_seasons=3)

    assert len(preds) > 0
    assert np.allclose(prob_matrix(preds, "model").sum(axis=1), 1.0, atol=1e-6)

    b_model = brier_score(prob_matrix(preds, "model"), preds["result"])
    b_market = brier_score(prob_matrix(preds, "market"), preds["result"])
    assert b_model < 2 / 3, "model should beat uniform guessing"
    assert b_market < 2 / 3

    summary = simulate(preds)
    assert np.isfinite(summary["final_bankroll"])
    assert summary["final_bankroll"] >= 0


def _run_all():
    fns = {k: v for k, v in globals().items() if k.startswith("test_") and callable(v)}
    failed = 0
    for name, fn in fns.items():
        try:
            fn()
            print(f"  PASS {name}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {name}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    _run_all()
