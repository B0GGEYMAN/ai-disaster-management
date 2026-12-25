"""Daily noon weather and ignitions for the 16 fire-weather zones."""

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from ..config import SEED
from ..intelligence.fwi import fwi_series
from ..region import FOREST, SHRUB, Region, demo_region, zone_centres


def zone_attributes(region: Region) -> pd.DataFrame:
    """Static zone predictors: elevation, wildland fraction, distance to nearest town."""
    rows = []
    n = region.grid.n // 4
    for i, (zone, x, y) in enumerate(zone_centres()):
        r, c = divmod(i, 4)
        block = np.s_[r * n : (r + 1) * n, c * n : (c + 1) * n]
        rows.append({
            "zone": zone,
            "elev_m": float(region.dem[block].mean()),
            "wildland": float(np.isin(region.fuel[block], (SHRUB, FOREST)).mean()),
            "dist_town_km": min(float(np.hypot(t.x - x, t.y - y)) for t in region.towns),
        })
    return pd.DataFrame(rows).set_index("zone")


def simulate_fire_weather(
    days: int = 8 * 365, seed: int = SEED, start: str = "2017-01-01", dry_spell: bool = False
) -> pd.DataFrame:
    """Long table, one row per (date, zone), with observed weather and an ignition flag.

    Ignitions are Bernoulli draws whose log-odds depend on the *true* weather, fuels,
    people and an unobserved lightning/day effect, so no model can predict them fully.
    ``dry_spell`` removes rain in the final 30 days (used by the drill scenario).
    """
    rng = np.random.default_rng([seed, 2])
    attrs = zone_attributes(demo_region())
    nz = len(attrs)
    dates = pd.date_range(start, periods=days, freq="D", tz="UTC")
    warm = np.cos(2 * np.pi * (dates.dayofyear.to_numpy() - 200) / 365.25)[:, None]

    def ar1(phi, sd, shape):
        return lfilter([1], [1, -phi], rng.normal(0, sd * np.sqrt(1 - phi**2), shape), axis=0)

    lapse = -0.0065 * (attrs["elev_m"].to_numpy() - attrs["elev_m"].mean())
    temp = 13 + 10 * warm + ar1(0.75, 3.5, (days, 1)) + ar1(0.4, 0.8, (days, nz)) + lapse
    wet = np.zeros((days, 1), bool)
    p_wet = 0.27 - 0.14 * warm[:, 0]
    draw = rng.random(days)
    for i in range(1, days):
        wet[i] = draw[i] < (p_wet[i] + 0.3 if wet[i - 1] else p_wet[i])
    rain = wet * rng.gamma(0.8, 7.0, (days, 1)) * rng.lognormal(0, 0.5, (days, nz))
    if dry_spell:
        rain[-30:] = 0
        wet[-30:] = False
        temp[-30:] += 4
    rh = 60 - 11 * warm + 18 * wet - 1.1 * (temp - 13 - 10 * warm) + ar1(0.5, 8, (days, nz))
    rh = np.clip(rh, 12, 100)
    wind = np.clip(rng.gamma(4.0, 3.6, (days, 1)) + ar1(0.2, 3, (days, nz)), 0, 90)

    true = fwi_series(temp, rh, wind, rain, dates.month.to_numpy())
    near = np.exp(-attrs["dist_town_km"].to_numpy() / 6)
    weekend = (dates.dayofweek.to_numpy() >= 5)[:, None]
    logit = (
        -10.0 + 1.5 * np.log1p(true["isi"]) + 0.9 * np.log1p(true["bui"]) / 1.5
        - 2.5 * (true["ffmc"] < 78) + 1.6 * attrs["wildland"].to_numpy()
        + (1.6 + 0.9 * weekend) * near
        + rng.normal(0, 0.7, (days, 1)) + rng.normal(0, 0.5, (days, nz))
    )
    fire = rng.random((days, nz)) < 1 / (1 + np.exp(-logit))

    frame = pd.DataFrame({
        "date": np.repeat(dates, nz),
        "zone": np.tile(attrs.index.to_numpy(), days),
        "temp_c": (temp + rng.normal(0, 0.5, temp.shape)).round(1).ravel(),
        "rh_pct": np.clip(rh + rng.normal(0, 3, rh.shape), 5, 100).round(0).ravel(),
        "wind_kmh": np.clip(wind + rng.normal(0, 2, wind.shape), 0, None).round(1).ravel(),
        "rain_mm": np.where(rain > 0, rain * rng.lognormal(0, 0.2, rain.shape), 0).round(1).ravel(),
        "wildland": np.tile(attrs["wildland"].round(3), days),
        "dist_town_km": np.tile(attrs["dist_town_km"].round(2), days),
        "ignition": fire.astype(int).ravel(),
    })
    return frame
