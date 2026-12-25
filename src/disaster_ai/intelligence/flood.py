"""River-stage forecasting: gradient boosting and ridge against persistence."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import FLOOD_LEADS_H, SEED
from ..processing.features import MAX_LOOKBACK_H, flood_features
from .metrics import rmse

QUANTILES = (0.1, 0.9)


def time_split(n: int, purge: int, fractions=(0.6, 0.2)) -> tuple[slice, slice, slice]:
    """Consecutive train/validation/test slices separated by ``purge`` unused rows."""
    a, b = int(n * fractions[0]), int(n * sum(fractions))
    return slice(0, a), slice(a + purge, b), slice(b + purge, n)


def persistence(frame: pd.DataFrame) -> np.ndarray:
    """Baseline: the river stays where it was last seen (carried over gaps <= 6 h)."""
    return flood_features(frame)["stage"].to_numpy()


def _candidates(seed: int) -> dict:
    ridge = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10.0))
    return {
        "ridge": ridge,
        "gbm_shallow": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=30,
            early_stopping=False, random_state=seed),
        "gbm_deep": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=30,
            early_stopping=False, random_state=seed),
    }


@dataclass
class FloodForecaster:
    """One model per lead time, predicting the *change* in stage from now.

    Predicting the change makes persistence the zero forecast, so the model only has to
    learn departures from it. Trees still cannot predict a rise larger than any seen.
    """

    leads: tuple[int, ...] = FLOOD_LEADS_H
    seed: int = SEED
    chosen: dict[int, str] = field(default_factory=dict)
    validation_rmse: dict[int, dict[str, float]] = field(default_factory=dict)
    test_start: pd.Timestamp | None = None
    _models: dict = field(default_factory=dict)

    def fit(self, frame: pd.DataFrame) -> "FloodForecaster":
        """Select on validation, then refit the winner on train + validation."""
        purge = MAX_LOOKBACK_H + max(self.leads)
        train, val, test = time_split(len(frame), purge)
        if val.start >= val.stop or test.start >= test.stop:
            raise ValueError(f"{len(frame)} hourly rows are too few: a fifth of the record must be "
                             f"longer than the {purge} h gap between training and test data")
        x = flood_features(frame)
        self.test_start = frame.index[test.start]
        dev = slice(0, val.stop)
        for lead in self.leads:
            y = frame["stage_m"].shift(-lead) - x["stage"]
            y.iloc[val.stop - lead : val.stop] = np.nan  # keep test values out of the refit

            def fit_on(model, rows):
                ok = y.iloc[rows].notna()
                return model.fit(x.iloc[rows][ok], y.iloc[rows][ok])

            scores = {name: rmse(y.iloc[val], fit_on(m, train).predict(x.iloc[val]))
                      for name, m in _candidates(self.seed).items()}
            self.validation_rmse[lead] = scores
            self.chosen[lead] = min(scores, key=scores.get)
            self._models[lead, "mean"] = {
                name: fit_on(m, dev) for name, m in _candidates(self.seed).items()}
            for q in QUANTILES:
                self._models[lead, q] = fit_on(HistGradientBoostingRegressor(
                    loss="quantile", quantile=q, max_iter=200, learning_rate=0.05,
                    max_leaf_nodes=8, min_samples_leaf=30, early_stopping=False,
                    random_state=self.seed), dev)
        return self

    def predict(self, frame: pd.DataFrame, lead: int, kind: str = "chosen") -> np.ndarray:
        """Stage ``lead`` hours after each row. ``kind``: chosen, ridge or gbm_*."""
        x = flood_features(frame)
        name = self.chosen[lead] if kind == "chosen" else kind
        return self._add(x, self._models[lead, "mean"][name])

    def predict_interval(self, frame: pd.DataFrame, lead: int) -> tuple[np.ndarray, np.ndarray]:
        """10th and 90th percentile forecasts, sorted so they cannot cross."""
        x = flood_features(frame)
        pair = np.sort([self._add(x, self._models[lead, q]) for q in QUANTILES], axis=0)
        return pair[0], pair[1]

    @staticmethod
    def _add(x, model):
        # NaN where the present stage is unknown: no gauge, no forecast.
        return x["stage"].to_numpy() + model.predict(x)


def exceedance_probability(low: float, mid: float, high: float, threshold: float) -> float:
    """P(stage > threshold) from P10 / central / P90, using a two-piece normal."""
    from scipy.stats import norm

    side = high - mid if threshold >= mid else mid - low
    sigma = max(side / 1.2816, 0.03)
    return float(norm.sf((threshold - mid) / sigma))


def inundation(hand: np.ndarray, river: np.ndarray, stage: float, bankfull: float) -> np.ndarray:
    """Cells lower than the water surface (HAND method) and connected to the river."""
    from scipy.ndimage import label

    depth = stage - bankfull
    if not depth > 0:
        return np.zeros_like(river)
    labels, _ = label((hand < depth) | river)
    return np.isin(labels, np.unique(labels[river])) & (labels > 0) & ~river
