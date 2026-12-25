"""Allocates a limited number of response units between towns."""

import math

FLEET = {"flood": ("rescue boats", 12), "wildfire": ("fire engines", 14),
         "earthquake": ("search and rescue teams", 10)}
PEOPLE_PER_UNIT = {"flood": 2500, "wildfire": 1000, "earthquake": 4000}


def coverage(units: int, need: float) -> float:
    """Share of the need met, with diminishing returns: 1 - exp(-units / need)."""
    return 1 - math.exp(-units / need) if need > 0 else 0.0


def allocate(units: int, demand: dict[str, tuple[float, float]]) -> dict[str, int]:
    """Maximise sum(weight * coverage(units_i, need_i)) over whole units.

    ``demand`` maps town -> (weight, need). Adding one unit at a time where it gains most
    is optimal here because every term is concave.
    """
    given = {t: 0 for t in demand}
    active = [t for t, (w, need) in demand.items() if w > 0 and need > 0]
    for _ in range(units if active else 0):
        def gain(t):
            w, need = demand[t]
            return w * (coverage(given[t] + 1, need) - coverage(given[t], need))

        given[max(active, key=gain)] += 1
    return given


def plan_resources(risks: list, population: dict[str, int]) -> list[dict]:
    """Allocate each fleet over the towns at Watch or above for its hazard."""
    plan = []
    for hazard, (unit, count) in FLEET.items():
        demand = {}
        for r in risks:
            p = r.probabilities.get(hazard, 0.0)
            if r.hazard_levels.get(hazard, 0) >= 2:
                exposed = population[r.town] * p
                demand[r.town] = (exposed, exposed / PEOPLE_PER_UNIT[hazard])
        given = allocate(count, demand)
        plan.append({"hazard": hazard, "unit": unit, "available": count,
                     "allocation": {t: n for t, n in given.items() if n}})
    return plan
