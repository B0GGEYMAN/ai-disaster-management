"""Shared constants. Everything here describes a fictional demo basin."""

from dataclasses import dataclass

SEED = 42


@dataclass(frozen=True)
class Grid:
    """Square raster in a local frame: x east, y north, in km; row 0 is the south edge."""

    n: int = 128
    cell_km: float = 0.5
    # South-west corner. Deliberately open North Atlantic so that no alert polygon
    # produced by the demo can cover a real community.
    lat0: float = 45.0
    lon0: float = -30.0

    @property
    def size_km(self) -> float:
        return self.n * self.cell_km


GRID = Grid()

# River gauge (metres). Above BANKFULL_M water leaves the channel.
BANKFULL_M = 4.0
FLOOD_LEADS_H = (3, 6, 12)

# Uniform crust used by both the simulator and the locator (km/s).
VP_KMS = 6.0
VS_KMS = 3.46

LEVELS = ("Normal", "Advisory", "Watch", "Warning")
