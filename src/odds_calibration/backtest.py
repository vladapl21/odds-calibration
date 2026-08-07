"""Walk-forward evaluation by season.

Train on all completed seasons, predict the next one, roll forward. Never a
random split: shuffled splits leak future team strength into the training set
and produce flattering, meaningless scores.
"""

import numpy as np
import pandas as pd

from .calibration import OUTCOMES, implied_probabilities


def walk_forward(df: pd.DataFrame, model_factory, min_train_seasons: int = 3) -> pd.DataFrame:
    """Fit fresh each season on the past; predict the present.

    Returns test rows with model_h/d/a and margin-free market_h/d/a attached.
    """
    seasons = sorted(df["season"].unique())
    out = []

    for i in range(min_train_seasons, len(seasons)):
        train = df[df["season"].isin(seasons[:i])]
        test = df[df["season"] == seasons[i]].copy()

        model = model_factory().fit(train)
        probs = model.predict_proba(test)
        for j, o in enumerate(OUTCOMES):
            test[f"model_{o.lower()}"] = probs[:, j]

        market = implied_probabilities(
            test[["odds_h", "odds_d", "odds_a"]].to_numpy(), method="power")
        for j, o in enumerate(OUTCOMES):
            test[f"market_{o.lower()}"] = market[:, j]

        out.append(test)

    return pd.concat(out, ignore_index=True)


def prob_matrix(df: pd.DataFrame, prefix: str) -> np.ndarray:
    return df[[f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"]].to_numpy()
