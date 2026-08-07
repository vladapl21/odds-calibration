"""Two probability models for the 3-way match outcome.

EloLogistic is the honest baseline: multinomial logistic regression on the
Elo features alone. GBMModel throws the full feature set at gradient boosting.
If the GBM can't beat the baseline out-of-sample, the extra features carry
no real signal - which is itself a finding worth reporting.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .calibration import OUTCOMES
from .features import FEATURES

CLASS_ORDER = OUTCOMES  # H, D, A


def _proba_in_order(model, X, classes) -> np.ndarray:
    """sklearn orders predict_proba by model.classes_; remap to H, D, A."""
    p = model.predict_proba(X)
    idx = [list(classes).index(c) for c in CLASS_ORDER]
    return p[:, idx]


class EloLogistic:
    cols = ["elo_diff", "elo_expected_home"]

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=1000)

    def fit(self, df):
        X = self.scaler.fit_transform(df[self.cols])
        self.model.fit(X, df["result"])
        return self

    def predict_proba(self, df) -> np.ndarray:
        X = self.scaler.transform(df[self.cols])
        return _proba_in_order(self.model, X, self.model.classes_)


class GBMModel:
    cols = FEATURES

    def __init__(self, **kwargs):
        params = dict(max_depth=3, learning_rate=0.05, max_iter=300,
                      l2_regularization=1.0, random_state=0)
        params.update(kwargs)
        self.model = HistGradientBoostingClassifier(**params)

    def fit(self, df):
        self.model.fit(df[self.cols], df["result"])
        return self

    def predict_proba(self, df) -> np.ndarray:
        return _proba_in_order(self.model, df[self.cols], self.model.classes_)
