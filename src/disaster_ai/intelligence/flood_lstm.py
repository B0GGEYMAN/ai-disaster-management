"""Optional Keras LSTM for the same task (install the ``lstm`` extra)."""

import numpy as np
import pandas as pd

from ..config import SEED
from ..processing.features import rain_columns
from ..processing.gapfill import fill_causal


class FloodLSTM:
    """Sequence model: ``window`` hours of stage and rain -> stage change after ``lead`` h."""

    def __init__(self, lead: int = 6, window: int = 48, units: int = 32, seed: int = SEED):
        self.lead, self.window, self.units, self.seed = lead, window, units, seed
        self.model = self._mean = self._std = None
        self._scale = 1.0

    def _inputs(self, frame: pd.DataFrame) -> np.ndarray:
        rain = rain_columns(frame)
        stage = fill_causal(frame[["stage_m"]])["stage_m"]
        data = np.column_stack([stage, np.log1p(frame[rain].fillna(0.0))])
        return data.astype("float32")

    def _windows(self, data: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Windows ending at (and including) row ``end``."""
        index = ends[:, None] + np.arange(-self.window + 1, 1)[None, :]
        return ((data - self._mean) / self._std)[index].astype("float32")

    def _valid_ends(self, data: np.ndarray) -> np.ndarray:
        bad = np.isnan(data).any(axis=1).astype(int)
        total = np.concatenate([[0], np.cumsum(bad)])
        ends = np.arange(self.window - 1, len(data))
        return ends[total[ends + 1] - total[ends + 1 - self.window] == 0]

    def fit(self, frame: pd.DataFrame, epochs: int = 10, batch_size: int = 256,
            validation_fraction: float = 0.15) -> "FloodLSTM":
        """Train on ``frame`` only; its last part is held out in time for early stopping."""
        import keras

        keras.utils.set_random_seed(self.seed)
        data = self._inputs(frame)
        stage = frame["stage_m"].to_numpy(dtype="float32")
        ends = self._valid_ends(data)
        ends = ends[ends + self.lead < len(data)]
        ends = ends[np.isfinite(stage[ends + self.lead])]
        cut = int(len(ends) * (1 - validation_fraction))
        train = ends[:cut]
        val = ends[ends > ends[cut - 1] + self.window + self.lead]
        if len(train) == 0 or len(val) == 0:
            raise ValueError("not enough complete windows to train on")

        seen = data[: train[-1] + 1]
        self._mean, self._std = np.nanmean(seen, axis=0), np.nanstd(seen, axis=0) + 1e-6
        change = lambda e: stage[e + self.lead] - data[e, 0]  # noqa: E731
        self._scale = float(change(train).std() + 1e-6)

        self.model = keras.Sequential([
            keras.Input((self.window, data.shape[1])),
            keras.layers.LSTM(self.units),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1),
        ])
        self.model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        self.model.fit(
            self._windows(data, train), change(train) / self._scale,
            validation_data=(self._windows(data, val), change(val) / self._scale),
            epochs=epochs, batch_size=batch_size, verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
        )
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Stage ``lead`` hours after each row; NaN without a complete window."""
        if self.model is None:
            raise RuntimeError("call fit() first")
        data = self._inputs(frame)
        out = np.full(len(data), np.nan)
        ends = self._valid_ends(data)
        if len(ends):
            step = self.model.predict(self._windows(data, ends), batch_size=1024, verbose=0)
            out[ends] = data[ends, 0] + step[:, 0] * self._scale
        return out
