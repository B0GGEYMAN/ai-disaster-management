"""Rainfall-runoff simulator: storms -> soil bucket -> Nash cascade -> river stage."""

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..config import SEED

AREA_KM2 = {"a": 230.0, "b": 190.0, "c": 270.0}
DELAY_H = {"a": 4, "b": 6, "c": 2}  # channel travel time to the gauge
CASCADE_K_H = (2.0, 3.0, 3.0)  # three linear reservoirs
BASEFLOW_K_H = 240.0
SOIL_MM = 120.0


def linear_reservoir(inflow: np.ndarray, k_hours: float) -> np.ndarray:
    """Outflow of dS/dt = I - Q, Q = S/k, for hourly steps. Conserves volume."""
    decay = np.exp(-1.0 / k_hours)
    return lfilter([1 - decay], [1, -decay], inflow)


def rating_curve(discharge: np.ndarray) -> np.ndarray:
    """Stage (m) from discharge (m3/s): h = 0.4 + (Q / 11)^0.45, a power-law rating."""
    return 0.4 + (np.maximum(discharge, 0) / 11.0) ** 0.45


def _storms(index: pd.DatetimeIndex, rng: np.random.Generator) -> dict[str, np.ndarray]:
    n = len(index)
    # wet season centred on November, dry season on May
    season = 0.5 * (1 + np.cos(2 * np.pi * (index.dayofyear.to_numpy() - 315) / 365.25))
    starts = np.flatnonzero(rng.random(n) < 0.004 + 0.012 * season)
    rain = {k: np.zeros(n) for k in AREA_KM2}
    for s in starts:
        length = int(np.clip(rng.gamma(2.2, 4.5), 2, 48))
        mean = rng.gamma(1.6, 1.4)
        shape = np.sin(np.pi * (np.arange(length) + 0.5) / length) ** rng.uniform(0.4, 2)
        for k in rain:
            lag = rng.integers(0, 4)
            burst = mean * shape * rng.lognormal(0, 0.4) * rng.gamma(2.5, 1 / 2.5, length)
            a, b = min(s + lag, n), min(s + lag + length, n)
            rain[k][a:b] += burst[: b - a]
    return rain


def runoff(rain_mm: np.ndarray, evap_mm: np.ndarray, wet0: float = 0.5):
    """Bucket soil model. Returns (fast runoff, percolation) in mm/h."""
    store = wet0 * SOIL_MM
    fast, deep = np.empty_like(rain_mm), np.empty_like(rain_mm)
    for i, (p, e) in enumerate(zip(rain_mm, evap_mm)):
        frac = store / SOIL_MM
        fast[i] = p * frac**2
        store += p - fast[i]
        fast[i] += max(store - SOIL_MM, 0)
        store = min(store, SOIL_MM)
        deep[i] = 0.0012 * store
        store = max(store - deep[i] - e * frac, 0)
    return fast, deep


def simulate_hydrology(
    hours: int = 10 * 8766,
    seed: int = SEED,
    start: str = "2015-01-01",
    design_storm: tuple[int, int, float] | None = None,
) -> pd.DataFrame:
    """Hourly truth and noisy observations at one river gauge and three rain gauges.

    ``design_storm=(start_hour, length_h, mean_mm_h)`` adds a storm for drills.
    Columns ``stage_m`` and ``rain_*_mm`` are what the sensors report (noise, tipping
    bucket resolution, outages as NaN); ``*_true`` columns are for verification only.
    """
    rng = np.random.default_rng([seed, 1])
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC", name="time")
    rain = _storms(index, rng)
    if design_storm:
        s, length, mean = design_storm
        bump = 1.5 * mean * np.sin(np.pi * (np.arange(length) + 0.5) / length)
        for k in rain:
            rain[k][s : s + length] += bump[: max(0, hours - s)] * rng.lognormal(0, 0.15)
    warm = 0.5 * (1 + np.cos(2 * np.pi * (index.dayofyear.to_numpy() - 200) / 365.25))
    evap = 0.02 + 0.16 * warm

    flow = np.zeros(hours)
    for k, area in AREA_KM2.items():
        fast, deep = runoff(rain[k], evap)
        for kh in CASCADE_K_H:
            fast = linear_reservoir(fast, kh)
        base = lfilter([1 - np.exp(-1 / BASEFLOW_K_H)], [1, -np.exp(-1 / BASEFLOW_K_H)],
                       deep, zi=[0.05])[0]
        q = (fast + base) * area / 3.6
        d = DELAY_H[k]
        flow += np.concatenate([np.full(d, q[0]), q[:-d]])
    stage = rating_curve(flow)

    out = pd.DataFrame(index=index)
    out["stage_m"] = np.round(stage + rng.normal(0, 0.03, hours), 3)
    for k in rain:
        measured = rain[k] * rng.lognormal(-0.05, 0.2, hours)
        out[f"rain_{k}_mm"] = np.round(np.floor(measured / 0.2) * 0.2, 1)
    for col in list(out.columns):
        for s in np.flatnonzero(rng.random(hours) < 0.002):
            out.iloc[s : s + int(rng.integers(1, 9)), out.columns.get_loc(col)] = np.nan
    out["stage_true"] = stage
    out["flow_true"] = flow
    return out
