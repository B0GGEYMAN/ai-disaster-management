"""The fictional basin: terrain, river, fuels, towns, shelters, stations and roads."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter

from .config import GRID, Grid

KM_PER_DEG_LAT = 111.32

# fuel classes
WATER, URBAN, CROP, SHRUB, FOREST = range(5)
FUEL_NAMES = ("water", "urban", "cropland", "shrub", "forest")


def to_lonlat(x_km, y_km, grid: Grid = GRID):
    """Local km -> (lon, lat) with an equirectangular approximation."""
    lat = grid.lat0 + np.asarray(y_km) / KM_PER_DEG_LAT
    lon = grid.lon0 + np.asarray(x_km) / (KM_PER_DEG_LAT * np.cos(np.radians(grid.lat0)))
    return lon, lat


def to_xy(lon, lat, grid: Grid = GRID):
    """Inverse of :func:`to_lonlat`."""
    y = (np.asarray(lat) - grid.lat0) * KM_PER_DEG_LAT
    x = (np.asarray(lon) - grid.lon0) * KM_PER_DEG_LAT * np.cos(np.radians(grid.lat0))
    return x, y


def river_y(x_km):
    """Centre line of the river, flowing west to east."""
    x = np.asarray(x_km, dtype=float)
    return 32 + 6 * np.sin(x / 9) + 2 * np.sin(x / 3.7)


@dataclass(frozen=True)
class Place:
    id: str
    name: str
    x: float
    y: float
    population: int = 0
    shelter_capacity: int = 0


@dataclass(frozen=True)
class Road:
    a: str
    b: str
    speed_kmh: float
    bridge_deck_m: float | None = None  # deck height above bankfull; None = no bridge


@dataclass(frozen=True)
class Station:
    id: str
    kind: str  # "river", "rain", "weather" or "seismic"
    x: float
    y: float
    variables: tuple[str, ...] = ()


@dataclass
class Region:
    grid: Grid
    dem: np.ndarray  # elevation, m
    hand: np.ndarray  # height above nearest drainage, m
    river: np.ndarray  # bool, permanent water
    fuel: np.ndarray  # fuel class
    places: dict[str, Place]
    roads: list[Road]
    stations: dict[str, Station] = field(default_factory=dict)

    @property
    def towns(self) -> list[Place]:
        return [p for p in self.places.values() if p.population]

    @property
    def shelters(self) -> list[Place]:
        return [p for p in self.places.values() if p.shelter_capacity]

    def cell(self, x: float, y: float) -> tuple[int, int]:
        """(row, col) of a point, clipped to the raster."""
        n, c = self.grid.n, self.grid.cell_km
        return int(np.clip(y // c, 0, n - 1)), int(np.clip(x // c, 0, n - 1))

    def disc(self, x: float, y: float, radius_km: float) -> np.ndarray:
        """Boolean mask of the cells whose centre lies within ``radius_km``."""
        gx, gy = cell_centres(self.grid)
        return np.hypot(gx - x, gy - y) <= radius_km


def cell_centres(grid: Grid = GRID) -> tuple[np.ndarray, np.ndarray]:
    c = (np.arange(grid.n) + 0.5) * grid.cell_km
    return np.meshgrid(c, c)


def _river_offset(x, dy):
    return float(river_y(x)) + dy


def _places() -> dict[str, Place]:
    items = [
        Place("T1", "Alder Ford", 12, _river_offset(12, 0.9), 14_000),
        Place("T2", "Brookmere", 23, _river_offset(23, -1.6), 9_500),
        Place("T3", "Cedar Bend", 36, _river_offset(36, 1.3), 21_000),
        Place("T4", "Dunmore", 52, _river_offset(52, -4.5), 32_000),
        Place("T5", "Eastfell", 47, 13, 6_200),
        Place("T6", "Fenwick", 33, 11, 4_800),
        Place("T7", "Grayling", 25, 53, 7_700),
        Place("T8", "Highmoor", 55, 54, 11_000),
        Place("S1", "West Hall shelter", 9, 52, 0, 26_000),
        Place("S2", "South Field shelter", 20, 9, 0, 22_000),
        Place("S3", "East Arena shelter", 60, 25, 0, 45_000),
        Place("J1", "North junction", 40, 48),
        Place("J2", "South junction", 26, 19),
        Place("J3", "West bridge north", 17, _river_offset(17, 4.0)),
        Place("J4", "East bridge north", 45, _river_offset(45, 5.0)),
        Place("J5", "Mid bridge south", 38, _river_offset(38, -5.0)),
        Place("J6", "West bridge south", 13, _river_offset(13, -6.0)),
    ]
    return {p.id: p for p in items}


def _roads() -> list[Road]:
    return [
        Road("S1", "T7", 70), Road("S1", "J3", 60), Road("T1", "J3", 50),
        Road("T1", "S1", 50), Road("T7", "J1", 80), Road("J1", "T8", 80),
        Road("J1", "J4", 70), Road("J4", "T3", 60), Road("J3", "T7", 60),
        Road("J4", "T8", 60), Road("T3", "J1", 50),
        Road("T1", "J6", 50, bridge_deck_m=1.0),
        Road("T3", "J5", 60, bridge_deck_m=1.5),
        Road("J4", "T4", 70, bridge_deck_m=6.0),
        Road("T8", "S3", 80, bridge_deck_m=6.0),
        Road("J6", "S2", 60), Road("J6", "J2", 50), Road("T2", "J2", 60),
        Road("T2", "J5", 50), Road("J2", "S2", 70), Road("J2", "T6", 60),
        Road("T6", "S2", 60), Road("J2", "J5", 60), Road("J5", "T4", 70),
        Road("J5", "T5", 60), Road("T6", "T5", 60), Road("T5", "S3", 60),
        Road("T4", "S3", 80), Road("T5", "T4", 60),
    ]


ZONES_PER_SIDE = 4
SEISMIC_SITES = [(-14, 14), (-10, 34), (-13, 52), (4, 24), (6, 44), (22, 30), (40, 46), (50, 18)]
RAIN_SITES = {"RAIN-A": (-9, 44), "RAIN-B": (-6, 26), "RAIN-C": (2, 38)}


def zone_centres() -> list[tuple[str, float, float]]:
    """Fire-weather zones (a 4 x 4 tiling), each with one weather station."""
    w = GRID.size_km / ZONES_PER_SIDE
    return [
        (f"Z{r}{c}", (c + 0.5) * w, (r + 0.5) * w)
        for r in range(ZONES_PER_SIDE) for c in range(ZONES_PER_SIDE)
    ]


def _stations() -> dict[str, Station]:
    out = [Station("RIVER-1", "river", 12, float(river_y(12)), ("stage_m",))]
    out += [Station(k, "rain", x, y, ("rain_mm",)) for k, (x, y) in RAIN_SITES.items()]
    out += [
        Station(f"WX-{z}", "weather", x, y, ("temp_c", "rh_pct", "wind_kmh", "rain_day_mm"))
        for z, x, y in zone_centres()
    ]
    out += [
        Station(f"SEIS-{i + 1}", "seismic", x, y, ("p_pick", "p_delay", "pv1", "pv2", "pv3"))
        for i, (x, y) in enumerate(SEISMIC_SITES)
    ]
    return {s.id: s for s in out}


@lru_cache(maxsize=1)
def demo_region() -> Region:
    """Build the basin. Deterministic: the terrain seed is fixed, not user-set."""
    grid = GRID
    rng = np.random.default_rng(2026)
    gx, gy = cell_centres(grid)
    dist = np.abs(gy - river_y(gx)) * 0.85  # approximate normal distance to the channel

    rough = gaussian_filter(rng.standard_normal((grid.n, grid.n)), 5)
    rough /= rough.std()
    hills = 260 * np.exp(-((gx - 44) ** 2 + (gy - 6) ** 2) / 160)
    hills += 320 * np.exp(-((gx - 40) ** 2 + (gy - 62) ** 2) / 220)
    hills += 180 * np.exp(-((gx - 5) ** 2 + (gy - 62) ** 2) / 150)
    hills *= 1 - np.exp(-((dist / 9) ** 2))  # keep the valley floor flat
    hand = 0.9 * dist**1.45 + 0.25 * rough * np.minimum(dist, 12) + hills
    hand = np.maximum(hand, 0.05)
    river = dist < 0.45
    hand[river] = 0.0
    dem = hand + 120 - 0.8 * gx

    moisture = gaussian_filter(rng.standard_normal((grid.n, grid.n)), 4)
    moisture /= moisture.std()
    score = hand / 75 + 0.7 * moisture
    fuel = np.full((grid.n, grid.n), CROP)
    fuel[score > 0.7] = SHRUB
    fuel[score > 1.6] = FOREST
    fuel[river] = WATER
    places = _places()
    for p in places.values():
        if p.population:
            fuel[(np.hypot(gx - p.x, gy - p.y) < 0.5 + p.population / 40_000) & ~river] = URBAN
    return Region(grid, dem, hand, river, fuel, places, _roads(), _stations())
