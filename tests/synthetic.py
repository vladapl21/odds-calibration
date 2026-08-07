"""Synthetic league generator with known true probabilities.

Teams get latent strengths; outcomes are drawn from an Elo-style curve; a
synthetic bookmaker quotes the true probabilities plus a margin. Because the
true probabilities are known, calibration math can be tested exactly.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)


def true_probs(strength_h: float, strength_a: float, home_adv: float = 0.30):
    diff = strength_h + home_adv - strength_a
    p_home_raw = 1.0 / (1.0 + np.exp(-diff))
    p_draw = 0.26 - 0.08 * abs(p_home_raw - 0.5)  # draws likeliest when even
    p_home = p_home_raw * (1 - p_draw)
    p_away = (1 - p_home_raw) * (1 - p_draw)
    return p_home, p_draw, p_away


def make_league(n_teams: int = 12, n_seasons: int = 6, margin: float = 0.05,
                rng=RNG) -> pd.DataFrame:
    teams = [f"T{i:02d}" for i in range(n_teams)]
    strength = {t: rng.normal(0, 0.7) for t in teams}

    rows = []
    day = pd.Timestamp("2018-08-01")
    for season in range(n_seasons):
        fixtures = [(h, a) for h in teams for a in teams if h != a]
        rng.shuffle(fixtures)
        for h, a in fixtures:
            p = np.array(true_probs(strength[h], strength[a]))
            result = ["H", "D", "A"][rng.choice(3, p=p)]
            if result == "H":
                hg = rng.poisson(1.6) + 1; ag = rng.integers(0, hg)
            elif result == "A":
                ag = rng.poisson(1.6) + 1; hg = rng.integers(0, ag)
            else:
                hg = ag = rng.poisson(1.1)
            # bookmaker: true probs, proportional margin, tiny quote noise
            quoted = p * (1 + margin) * np.exp(rng.normal(0, 0.01, 3))
            odds = 1.0 / quoted
            rows.append({
                "date": day, "season": season, "home": h, "away": a,
                "home_goals": int(hg), "away_goals": int(ag), "result": result,
                "odds_h": odds[0], "odds_d": odds[1], "odds_a": odds[2],
                "true_h": p[0], "true_d": p[1], "true_a": p[2],
            })
            day += pd.Timedelta(days=1)
    return pd.DataFrame(rows)
