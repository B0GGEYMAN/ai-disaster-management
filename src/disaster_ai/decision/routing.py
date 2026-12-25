"""Evacuation routing on the road graph, avoiding hazard cells."""

import heapq
from dataclasses import dataclass

import numpy as np

from ..region import Place, Region, Road

SAMPLE_KM = 0.2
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

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def road_km(region: Region, road: Road) -> float:
    a, b = region.places[road.a], region.places[road.b]
    return float(np.hypot(a.x - b.x, a.y - b.y))


def blocked_reason(region: Region, road: Road, flood: np.ndarray, fire: np.ndarray,
                   flood_depth_m: float, origin: Place | None = None) -> str | None:
    """'fire', 'flood', or None if the road can be used.

    A bridge passes over water as long as its deck is above the flood level; a road
    without a bridge that crosses water is always closed.
    """
    a, b = region.places[road.a], region.places[road.b]
    n = max(2, int(road_km(region, road) / SAMPLE_KM))
    x, y = np.linspace(a.x, b.x, n), np.linspace(a.y, b.y, n)
    if origin is not None:
        far = np.hypot(x - origin.x, y - origin.y) > ORIGIN_RADIUS_KM
        x, y = x[far], y[far]
    cells = [region.cell(px, py) for px, py in zip(x, y)]
    if any(fire[c] for c in cells):
        return "fire"
    if any(flood[c] or region.river[c] for c in cells):
        if road.bridge_deck_m is None or road.bridge_deck_m <= flood_depth_m:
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
                    fire: np.ndarray, flood_depth_m: float) -> list[Route]:
    """Send each town to its fastest reachable shelter that still has room.

    ``towns`` holds (place, priority); higher priority chooses first. Towns are not split,
    so this is a greedy plan and not a global optimum. ``shelter=None`` means that no road
    route or no capacity is left and the town needs another plan (boats, air, refuge).
    """
    room = {s.id: s.shelter_capacity for s in region.shelters}
    routes = []
    for town, _ in sorted(towns, key=lambda t: -t[1]):
        usable = [r for r in region.roads
                  if blocked_reason(region, r, flood, fire, flood_depth_m, town) is None]
        best, prev = shortest_paths(region, usable, town.id)
        inside = bool((flood | fire)[region.disc(town.x, town.y, ORIGIN_RADIUS_KM)].any())
        options = [s for s in room if s in best and room[s] >= town.population]
        if not options:
            routes.append(Route(town.id, None, [town.id], None, None, town.population, inside))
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
                            town.population, inside))
    return routes
