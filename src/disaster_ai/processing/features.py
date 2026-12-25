"""Model inputs. Row t only ever uses data stamped t or earlier."""

import numpy as np
import pandas as pd

from ..intelligence.fwi import fwi_series
from .gapfill import fill_causal

STAGE_LAGS_H = (1, 2, 3, 6, 12, 24)
RAIN_WINDOWS_H = (1, 3, 6, 12, 24, 72)
MAX_LOOKBACK_H = 14 * 24


def rain_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame if c.startswith("rain_") and c.endswith("_mm")]


def flood_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Lagged stage, rates of rise, rolling rain totals and an antecedent wetness index."""
    rain = rain_columns(frame)
    # Stage is persistent, so short gaps are carried forward. Rain is not: a missing hour is
    # left out and the window total is scaled up from the hours that did report.
    obs = fill_causal(frame[["stage_m"]]).join(frame[rain])
    x = {"stage": obs["stage_m"]}
    for lag in STAGE_LAGS_H:
        x[f"rise_{lag}h"] = obs["stage_m"] - obs["stage_m"].shift(lag)
    for col in rain:
        for w in RAIN_WINDOWS_H:
            x[f"{col[:-3]}_sum_{w}h"] = obs[col].rolling(w, min_periods=max(1, w // 2)).mean() * w
    mean_rain = obs[rain].mean(axis=1)
    x["wetness_7d"] = mean_rain.fillna(0).ewm(halflife=7 * 24).mean()
    angle = 2 * np.pi * frame.index.dayofyear.to_numpy() / 365.25
    out = pd.DataFrame(x, index=frame.index)
    out["season_sin"], out["season_cos"] = np.sin(angle), np.cos(angle)
    return out


FIRE_FEATURES = [
    "temp_c", "rh_pct", "wind_kmh", "rain_mm", "ffmc", "dmc", "dc", "isi", "bui", "fwi",
    "wildland", "dist_town_km", "weekend", "season_sin", "season_cos",
]


def fire_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add FWI codes, computed per zone in date order, plus calendar terms.

    The weather is a same-day noon reading and the label is an ignition later that day.
    A missing reading takes that day's mean of the other zones, because yesterday's rain says
    little about today's. If no zone reported, the day before is repeated. Days before the first
    one with all four values are left out, because there is nothing to fill them with.
    """
    weather = ["temp_c", "rh_pct", "wind_kmh", "rain_mm"]
    reported = frame.groupby("date")[weather].count().gt(0).all(axis=1)
    frame = frame[frame["date"] >= reported.index[reported].min()]
    frame = frame.sort_values(["date", "zone"]).reset_index(drop=True)
    wide = {}
    for v in weather:
        table = frame.pivot(index="date", columns="zone", values=v)
        wide[v] = table.T.fillna(table.mean(axis=1)).T.ffill()
    dates = wide["temp_c"].index
    codes = fwi_series(*(wide[v].to_numpy() for v in weather), dates.month.to_numpy())
    zones = wide["temp_c"].columns
    row, col = dates.get_indexer(frame["date"]), zones.get_indexer(frame["zone"])
    for name, values in {**{v: wide[v].to_numpy() for v in weather}, **codes}.items():
        frame[name] = values[row, col]
    angle = 2 * np.pi * frame["date"].dt.dayofyear / 365.25
    frame["season_sin"], frame["season_cos"] = np.sin(angle), np.cos(angle)
    frame["weekend"] = (frame["date"].dt.dayofweek >= 5).astype(int)
    return frame
