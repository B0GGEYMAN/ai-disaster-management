"""Evacuation routing on the road graph, avoiding hazard cells."""

import heapq
from dataclasses import dataclass

import numpy as np

from ..region import Place, Region, Road

FIRE_UNKNOWN = "the fire may reach this road, because the wind is unknown"
ORIGIN_RADIUS_KM = 1.2  # a town leaves *before* impact, so its own cells do not trap it


@dataclass
class Route:
    town: str
    shelter: str | None
    path: list[str]
    minutes: float | None
    km: float | None
    people: int
    starts_in_hazard: bool = False
    reason: str | None = None  # why there is no shelter: "no_road" or "shelters_full"
    warning: str | None = None  # what is uncertain about the road

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def road_km(region: Region, road: Road) -> float:
    a, b = region.places[road.a], region.places[road.b]
    return float(np.hypot(a.x - b.x, a.y - b.y))


def _crossed(region: Region, road: Road):
    """Cut a road at the raster lines: row and column of each cell it passes, start and end (km)."""
    a, b = region.places[road.a], region.places[road.b]
    p, q, c = np.array([a.x, a.y]), np.array([b.x, b.y]), region.grid.cell_km
    cuts = [0.0, 1.0]
    for u, v in zip(p, q):
        if u != v:
            lines = np.arange(np.ceil(min(u, v) / c), np.floor(max(u, v) / c) + 1) * c
            cuts.extend((lines - u) / (v - u))
    points = p + np.unique(np.clip(cuts, 0, 1))[:, None] * (q - p)
    # Both end points are added as they are: a place on a raster line touches two cells.
    start, end = np.vstack([p, points[:-1], q]), np.vstack([p, points[1:], q])
    middle = (start + end) / 2
    along = (p == q) & (p % c == 0)
    if along.any():  # the road lies on a raster line, so it has a cell on each side
        start, end = np.vstack([start, start]), np.vstack([end, end])
        middle = np.vstack([middle, middle - along * c / 2])
    col, row = np.clip(middle // c, 0, region.grid.n - 1).astype(int).T
    return row, col, start, end


def blocked_reason(region: Region, road: Road, flood: np.ndarray, fire: np.ndarray,
                   flood_depth_m: float, origin: Place | None = None) -> str | None:
    """'fire', 'flood', or None if the road can be used.

    A bridge spans the river as long as its deck is above the flood level, but the road that
    leads to it lies on the ground. A road without a bridge that crosses the river is always
    closed. Pieces within ORIGIN_RADIUS_KM of ``origin`` are ignored.
    """
    row, col, start, end = _crossed(region, road)
    if origin is not None:
        home = (origin.x, origin.y)
        far = np.maximum(np.hypot(*(start - home).T), np.hypot(*(end - home).T)) > ORIGIN_RADIUS_KM
        row, col = row[far], col[far]
    river = region.river[row, col]
    if fire[row, col].any():
        return "fire"
    if (flood[row, col] & ~river).any():
        return "flood"
    if river.any() and (road.bridge_deck_m is None or road.bridge_deck_m <= flood_depth_m):
        return "flood"
    return None


def shortest_paths(region: Region, usable: list[Road], start: str):
    """Dijkstra by travel time. Returns (minutes, previous node) maps."""
    links: dict[str, list[tuple[str, float]]] = {}
    for r in usable:
        minutes = road_km(region, r) / r.speed_kmh * 60
        links.setdefault(r.a, []).append((r.b, minutes))
        links.setdefault(r.b, []).append((r.a, minutes))
    best, prev, queue = {start: 0.0}, {}, [(0.0, start)]
    while queue:
        t, node = heapq.heappop(queue)
        if t > best[node]:
            continue
        for other, cost in links.get(node, []):
            if t + cost < best.get(other, np.inf):
                best[other], prev[other] = t + cost, node
                heapq.heappush(queue, (t + cost, other))
    return best, prev


def plan_evacuation(region: Region, towns: list[tuple[Place, float]], flood: np.ndarray,
                    fire: np.ndarray, flood_depth_m: float,
                    now: tuple[np.ndarray, np.ndarray, float] | None = None,
                    fire_is_assumed: bool = False) -> list[Route]:
    """Send each town to its fastest reachable shelter that still has room.

    ``towns`` holds (place, priority); higher priority chooses first. Towns are not split,
    so this is a greedy plan and not a global optimum. ``shelter=None`` means that no road
    route or no capacity is left and the town needs another plan (boats, air, refuge).

    ``flood``, ``fire`` and ``flood_depth_m`` are what may come; near the town they are ignored,
    because it leaves before they arrive. ``now`` holds the same three for what is already
    there, which closes a road everywhere.

    ``fire_is_assumed`` says that ``fire`` was made without weather, from winds in all directions,
    which cannot blow together. A town that finds no road is then planned again with only the present
    fire, and its route carries a warning.
    """
    room = {s.id: s.shelter_capacity for s in region.shelters}
    routes = []
    for town, _ in sorted(towns, key=lambda t: -t[1]):
        attempts = [(fire, None)]
        if fire_is_assumed:
            attempts.append((now[1], FIRE_UNKNOWN))
        for avoid, warning in attempts:
            usable = [r for r in region.roads
                      if blocked_reason(region, r, flood, avoid, flood_depth_m, town) is None
                      and (now is None or blocked_reason(region, r, *now) is None)]
            best, prev = shortest_paths(region, usable, town.id)
            options = [s for s in room if s in best and room[s] >= town.population]
            if options:
                break
        inside = bool((flood | fire)[region.disc(town.x, town.y, ORIGIN_RADIUS_KM)].any())
        if not options:
            reason = "shelters_full" if any(s in best for s in room) else "no_road"
            routes.append(
                Route(town.id, None, [town.id], None, None, town.population, inside, reason))
            continue
        goal = min(options, key=best.get)
        room[goal] -= town.population
        path = [goal]
        while path[-1] != town.id:
            path.append(prev[path[-1]])
        path.reverse()
        km = sum(float(np.hypot(region.places[a].x - region.places[b].x,
                                region.places[a].y - region.places[b].y))
                 for a, b in zip(path, path[1:]))
        routes.append(Route(town.id, goal, path, round(best[goal], 1), round(km, 1),
                            town.population, inside, warning=warning))
    return routes
