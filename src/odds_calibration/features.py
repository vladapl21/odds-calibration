"""Pre-match features, built strictly chronologically.

The invariant that matters: every feature for match i is computed only from
matches that finished before i. build_features walks the frame in date order,
records features first, and only then updates state with the result. Tests
enforce this by flipping a later result and checking earlier rows don't move.
"""

from collections import defaultdict, deque

import numpy as np
import pandas as pd


class Elo:
    """Standard Elo with a home-advantage offset and goal-margin scaling."""

    def __init__(self, k: float = 20.0, home_adv: float = 60.0, base: float = 1500.0):
        self.k = k
        self.home_adv = home_adv
        self.base = base
        self.rating = defaultdict(lambda: base)

    def expected_home(self, home: str, away: str) -> float:
        diff = self.rating[home] + self.home_adv - self.rating[away]
        return 1.0 / (1.0 + 10 ** (-diff / 400.0))

    def update(self, home: str, away: str, home_goals: int, away_goals: int):
        exp = self.expected_home(home, away)
        actual = 1.0 if home_goals > away_goals else (0.5 if home_goals == away_goals else 0.0)
        margin = np.log1p(abs(home_goals - away_goals)) + 1.0
        delta = self.k * margin * (actual - exp)
        self.rating[home] += delta
        self.rating[away] -= delta


FEATURES = [
    "elo_diff", "elo_expected_home",
    "home_form", "away_form",
    "home_rest", "away_rest",
    "home_gd5", "away_gd5",
]


def build_features(matches: pd.DataFrame, form_window: int = 5) -> pd.DataFrame:
    """Return matches with FEATURES columns attached. Chronological, no lookahead."""
    elo = Elo()
    points = defaultdict(lambda: deque(maxlen=form_window))
    goal_diff = defaultdict(lambda: deque(maxlen=form_window))
    last_played = {}

    rows = []
    for _, m in matches.sort_values("date").iterrows():
        h, a = m["home"], m["away"]

        def rest(team):
            if team not in last_played:
                return 7.0  # neutral default for a team's first appearance
            return float(min((m["date"] - last_played[team]).days, 30))

        rows.append({
            "elo_diff": elo.rating[h] - elo.rating[a],
            "elo_expected_home": elo.expected_home(h, a),
            "home_form": float(np.mean(points[h])) if points[h] else 1.0,
            "away_form": float(np.mean(points[a])) if points[a] else 1.0,
            "home_rest": rest(h),
            "away_rest": rest(a),
            "home_gd5": float(np.mean(goal_diff[h])) if goal_diff[h] else 0.0,
            "away_gd5": float(np.mean(goal_diff[a])) if goal_diff[a] else 0.0,
        })

        # -- state updates happen only after features are recorded --
        hg, ag = int(m["home_goals"]), int(m["away_goals"])
        elo.update(h, a, hg, ag)
        points[h].append(3 if hg > ag else (1 if hg == ag else 0))
        points[a].append(3 if ag > hg else (1 if hg == ag else 0))
        goal_diff[h].append(hg - ag)
        goal_diff[a].append(ag - hg)
        last_played[h] = m["date"]
        last_played[a] = m["date"]

    feats = pd.DataFrame(rows, index=matches.sort_values("date").index)
    return matches.join(feats)
