"""Probabilistic cellular automaton for fire spread.

Similar in form to Alexandridis et al. (2008): p = p0 (1 + fuel) * wind * slope over the
eight neighbours, with a simpler wind term, exp(c V cos(angle to wind)). The base rate, wind
coefficient and time step were set by hand for 500 m cells and are not calibrated.
"""

import numpy as np

from ..config import SEED
from ..region import CROP, FOREST, SHRUB, URBAN, WATER

P0 = 0.07
FUEL_FACTOR = {WATER: None, URBAN: -0.7, CROP: -0.3, SHRUB: 0.4, FOREST: 0.3}
WIND, SLOPE = 0.11, 0.078  # wind (per m/s) and slope (per degree) coefficients
STEPS_PER_HOUR = 2
_NEIGHBOURS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift the last two axes without wrap-around; vacated cells become 0."""
    out = np.zeros_like(a)
    h, w = a.shape[-2:]
    out[..., max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = \
        a[..., max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)]
    return out


def simulate_spread(
    fuel: np.ndarray, dem: np.ndarray, ignition: np.ndarray, wind_kmh: float,
    wind_to_deg: float, hours: float, members: int = 40, cell_km: float = 0.5,
    seed: int = SEED,
) -> np.ndarray:
    """Burned masks, shape (members, rows, cols).

    ``wind_to_deg`` is the direction the wind blows *towards*, clockwise from north.
    """
    rng = np.random.default_rng([seed, 5])
    burnable = fuel != WATER
    factor = np.zeros(fuel.shape)
    for cls, f in FUEL_FACTOR.items():
        if f is not None:
            factor[fuel == cls] = 1 + f
    speed = wind_kmh / 3.6
    probs = []
    for dy, dx in _NEIGHBOURS:
        bearing = np.degrees(np.arctan2(dx, dy))
        align = np.cos(np.radians(bearing - wind_to_deg))
        wind = np.exp(WIND * speed * align)
        run_m = cell_km * 1000 * np.hypot(dx, dy)
        rise = dem - _shift(dem, dy, dx)
        slope = np.exp(SLOPE * np.degrees(np.arctan(rise / run_m)))
        probs.append(np.clip(P0 * factor * wind * slope / np.hypot(dx, dy), 0, 0.95))

    burning = np.broadcast_to(ignition & burnable, (members, *fuel.shape)).copy()
    burned = burning.copy()
    for _ in range(int(round(hours * STEPS_PER_HOUR))):
        no_catch = np.ones(burned.shape)
        for (dy, dx), p in zip(_NEIGHBOURS, probs):
            no_catch *= 1 - p * _shift(burning, dy, dx)
        new = (rng.random(burned.shape) > no_catch) & burnable & ~burned
        burning = new | (burning & (rng.random(burned.shape) < 0.8))  # burnout ~2.5 h
        burned |= new
    return burned
