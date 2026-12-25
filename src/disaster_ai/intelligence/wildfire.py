"""Daily ignition risk per zone, against climatology and an FWI-only model."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import SEED
from ..processing.features import FIRE_FEATURES, fire_features

PURGE_DAYS = 14


def danger_class(fwi: float) -> str:
    """Illustrative FWI bands; agencies calibrate their own to local fire history."""
    for limit, name in ((5, "low"), (12, "moderate"), (22, "high"), (38, "very high")):
        if fwi < limit:
            return name
    return "extreme"


def _logistic(columns):
    """Logistic regression on selected columns, with skewed codes log-transformed."""
    return _Columns(columns, make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)))


class _Columns:
    LOGGED = ("rain_mm", "dmc", "dc", "isi", "bui", "fwi")

    def __init__(self, columns, model):
        self.columns, self.model = columns, model

    def _x(self, frame):
        x = frame[self.columns].copy()
        for c in self.LOGGED:
            if c in x:
                x[c] = np.log1p(x[c])
        return x.to_numpy(dtype=float)

    def fit(self, frame, y):
        self.model.fit(self._x(frame), y)
        return self

    def predict_proba(self, frame):
        return self.model.predict_proba(self._x(frame))


def _candidates(seed: int) -> dict:
    return {
        "logistic": _logistic(FIRE_FEATURES),
        "gbm": _Columns(FIRE_FEATURES, HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.04, max_leaf_nodes=8, min_samples_leaf=100,
            l2_regularization=1.0, early_stopping=False, random_state=seed)),
    }


@dataclass
class IgnitionModel:
    """Chooses between logistic regression and boosting by validation PR-AUC."""

    seed: int = SEED
    chosen: str = ""
    validation_pr_auc: dict[str, float] = field(default_factory=dict)
    test_start: pd.Timestamp | None = None
    _models: dict = field(default_factory=dict)
    _climatology: dict = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> "IgnitionModel":
        data = fire_features(frame)
        dates = np.sort(data["date"].unique())
        if len(dates) // 5 <= PURGE_DAYS:
            raise ValueError(f"{len(dates)} days of fire weather are too few: a fifth of the record "
                             f"must be longer than the {PURGE_DAYS} day gap before the test data")
        a, b = dates[int(len(dates) * 0.6)], dates[int(len(dates) * 0.8)]
        purge = pd.Timedelta(days=PURGE_DAYS)
        train = data[data["date"] < a]
        val = data[(data["date"] >= a + purge) & (data["date"] < b)]
        dev = data[data["date"] < b]
        self.test_start = pd.Timestamp(b) + purge

        for name, model in _candidates(self.seed).items():
            p = model.fit(train, train["ignition"]).predict_proba(val)[:, 1]
            self.validation_pr_auc[name] = float(average_precision_score(val["ignition"], p))
        self.chosen = max(self.validation_pr_auc, key=self.validation_pr_auc.get)
        self._models = {n: m.fit(dev, dev["ignition"]) for n, m in _candidates(self.seed).items()}
        self._models["fwi_only"] = _logistic(["fwi"]).fit(dev, dev["ignition"])
        by_month = dev.groupby(dev["date"].dt.month)["ignition"].mean()
        self._climatology = by_month.reindex(range(1, 13)).fillna(dev["ignition"].mean()).to_dict()
        return self

    def predict(self, data: pd.DataFrame, kind: str = "chosen") -> np.ndarray:
        """Ignition probability per row of :func:`fire_features` output.

        ``kind``: chosen, logistic, gbm, fwi_only or climatology (monthly base rate).
        """
        if kind == "climatology":
            return data["date"].dt.month.map(self._climatology).to_numpy(dtype=float)
        model = self._models[self.chosen if kind == "chosen" else kind]
        return model.predict_proba(data)[:, 1]
