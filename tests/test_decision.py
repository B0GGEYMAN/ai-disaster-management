import itertools
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from disaster_ai.decision import cap
from disaster_ai.decision.fusion import TownRisk, level_from_probability
from disaster_ai.decision.resources import allocate, coverage
from disaster_ai.decision.routing import Route, blocked_reason, plan_evacuation
from disaster_ai.region import Place, Road, demo_region
from disaster_ai.scenario import _alerts


def test_levels():
    assert [level_from_probability(p) for p in (0, 0.05, 0.2, 0.5, 1)] == [0, 1, 2, 3, 3]
    single = TownRisk("T", {"flood": 0.3, "wildfire": 0.0})
    double = TownRisk("T", {"flood": 0.3, "wildfire": 0.3})
    assert (single.level, double.level) == (2, 3)
    assert double.score == pytest.approx(1 - (1 - 0.24) * (1 - 0.27))


def test_missing_probability_is_never_normal():
    unknown = TownRisk("T", {"flood": float("nan"), "wildfire": 0.0})
    assert unknown.hazard_levels == {"flood": 1, "wildfire": 0} and unknown.level == 1
    assert unknown.score == 0  # what is known still ranks the towns
    assert unknown.as_dict()["probabilities"] == {"flood": None, "wildfire": 0.0}


def test_an_estimate_can_raise_a_level_but_not_lower_it():
    def level(p):
        return TownRisk("T", {"flood": p}, at_least={"flood": 1}).hazard_levels["flood"]

    assert [level(p) for p in (0.0, 0.3, 0.9)] == [1, 2, 3]


def _alert(**changes):
    now = datetime(2026, 8, 20, 14, tzinfo=timezone.utc)
    base = dict(identifier="DEMO-1", hazard="flood", level=3, sent=now,
                expires=now + timedelta(hours=6), headline="A < B & C", description="d",
                instruction="i", area=cap.Area("Town", [(45.1, -29.9, 2.0)],
                                               [[(45, -30), (45, -29), (46, -29), (45, -30)]]))
    return cap.Alert(**{**base, **changes})


@pytest.mark.parametrize("hazard, level", [
    (h, n) for h in ("flood", "wildfire", "earthquake") for n in (1, 2, 3)])
def test_cap_messages_are_well_formed_exercises(hazard, level):
    xml = cap.to_xml(_alert(hazard=hazard, level=level))
    assert cap.check(xml) == []
    root, ns = ET.fromstring(xml), {"c": cap.NS}
    assert root.findtext("c:status", namespaces=ns) == "Exercise"
    assert root.findtext("c:sent", namespaces=ns) == "2026-08-20T14:00:00-00:00"
    assert root.findtext("c:info/c:headline", namespaces=ns) == "A < B & C"


def test_cap_check_finds_problems():
    good = cap.to_xml(_alert())
    assert cap.check(good.replace("<urgency>Immediate", "<urgency>Now"))
    assert cap.check(good.replace("DEMO-1", "DEMO 1"))
    assert cap.check(good.replace("14:00:00-00:00", "14:00:00Z"))
    assert cap.check(good.replace("45.0000,-30.0000 45.0000,-29.0000", "45.0000,-29.0000"))


def test_cap_time_needs_a_time_zone():
    india = timezone(timedelta(hours=5, minutes=30))
    assert cap.cap_time(datetime(2026, 8, 20, 19, 30, tzinfo=india)) == "2026-08-20T14:00:00-00:00"
    with pytest.raises(ValueError, match="time zone"):
        cap.cap_time(datetime(2026, 8, 20, 14))


def test_warning_does_not_send_a_town_to_a_route_it_does_not_have():
    region = demo_region()
    risks = [TownRisk(t, {"flood": 0.9}, {"flood": "note"}) for t in ("T1", "T2")]
    routed = Route("T2", "S2", ["T2", "J2", "S2"], 25.0, 27.0, 9500)
    cut_off = [Route(t, None, [t], None, None, 1, reason="no_road") for t in ("T1", "T2")]

    def instruction(routes):
        return _alerts(region, risks, {}, 1, routes)[0].instruction

    some = instruction([cut_off[0], routed])
    assert "marked route" in some and "Alder Ford: no safe road" in some and "Brookmere" not in some
    none = instruction(cut_off)
    assert "marked route" not in none and "Alder Ford, Brookmere: no safe road" in none
    doubtful = instruction([cut_off[0], replace(routed, warning="the fire may reach this road")])
    assert "Brookmere: the fire may reach this road" in doubtful


def _empty():
    r = demo_region()
    return r, np.zeros_like(r.river), np.zeros_like(r.river)


def test_routes_exist_without_hazards_and_respect_capacity():
    region, flood, fire = _empty()
    routes = plan_evacuation(region, [(t, 0.5) for t in region.towns], flood, fire, 0.0)
    used = {}
    for r in routes:
        if r.shelter:
            used[r.shelter] = used.get(r.shelter, 0) + r.people
    assert sum(r.shelter is not None for r in routes) >= 6
    assert all(n <= region.places[s].shelter_capacity for s, n in used.items())


def test_route_changes_when_fire_blocks_the_road():
    region, flood, fire = _empty()
    town = region.places["T5"]
    before = plan_evacuation(region, [(town, 1)], flood, fire, 0)[0]
    a, b = (region.places[p] for p in before.path[:2])
    fire = region.disc((a.x + b.x) / 2, (a.y + b.y) / 2, 1.5)
    after = plan_evacuation(region, [(town, 1)], flood, fire, 0)[0]
    assert after.path != before.path and after.minutes > before.minutes
    everywhere = np.ones_like(fire)
    assert plan_evacuation(region, [(town, 1)], flood, everywhere, 0)[0].shelter is None


def test_an_assumed_fire_may_not_take_away_the_last_road():
    """Eight winds that cannot blow together close more roads than any real one."""
    region, flood, nothing = _empty()
    town = region.places["T5"]
    ring = region.disc(town.x, town.y, 4) & ~region.disc(town.x, town.y, 3)

    def route(fire, now, **options):
        return plan_evacuation(region, [(town, 1)], flood, fire, 0, (flood, now, 0), **options)[0]

    assert route(ring, nothing).shelter is None
    doubtful = route(ring, nothing, fire_is_assumed=True)
    assert doubtful.shelter and "may reach this road" in doubtful.warning
    assert route(ring, ring, fire_is_assumed=True).shelter is None  # it burns there now
    certain = route(nothing, nothing, fire_is_assumed=True)
    assert certain.shelter and certain.warning is None


def test_bridge_is_open_until_water_reaches_the_deck():
    region, flood, fire = _empty()
    bridge = next(r for r in region.roads if r.bridge_deck_m == 1.0)
    assert blocked_reason(region, bridge, flood, fire, 0.5) is None
    assert blocked_reason(region, bridge, flood, fire, 1.0) == "flood"


def _cells(region, path):
    """Raster cells under a route, from points about a metre apart. Touching a corner is not enough."""
    out = set()
    for a, b in zip((region.places[p] for p in path), (region.places[p] for p in path[1:])):
        t = np.linspace(0, 1, 40_001)
        rows, cols = (a.y + t * (b.y - a.y)) // 0.5, (a.x + t * (b.x - a.x)) // 0.5
        hits = Counter(zip(rows.astype(int).tolist(), cols.astype(int).tolist()))
        out |= {cell for cell, n in hits.items() if n > 1}
    return out


def test_a_road_is_closed_by_fire_in_any_cell_it_passes():
    region, flood, fire = _empty()
    for road in region.roads:
        for cell in _cells(region, (road.a, road.b)):
            fire[cell] = True
            assert blocked_reason(region, road, flood, fire, 0.0) == "fire", (road, cell)
            fire[cell] = False


def test_a_road_along_a_raster_line_looks_at_the_cells_on_both_sides():
    region, flood, fire = _empty()
    region = replace(region, places={"A": Place("A", "A", 40.0, 50.0), "B": Place("B", "B", 45.0, 50.0),
                                     "C": Place("C", "C", 40.0, 55.0)})
    for road, side, beyond in ((Road("A", "B", 50), ((99, 85), (100, 85)), ((98, 85), (101, 85))),
                               (Road("A", "C", 50), ((105, 79), (105, 80)), ((105, 78), (105, 81)))):
        for cell in side + beyond:
            fire[cell] = True
            expected = "fire" if cell in side else None
            assert blocked_reason(region, road, flood, fire, 0.0) == expected, (road, cell)
            fire[cell] = False


def test_flooded_approach_closes_a_bridge_with_a_high_deck():
    region, flood, fire = _empty()
    bridge = next(r for r in region.roads if r.bridge_deck_m == 6.0)
    cell = next(c for c in _cells(region, (bridge.a, bridge.b)) if not region.river[c])
    flood[cell] = True
    assert blocked_reason(region, bridge, flood, fire, 1.0) == "flood"


def test_no_route_drives_through_what_is_burning_or_flooded_now():
    """The exemption around the home town is for hazards that have yet to arrive."""
    region, flood, fire = _empty()
    dry = np.zeros_like(fire)
    for town in region.towns:
        home = plan_evacuation(region, [(town, 1)], flood, fire, 0.0)[0]
        near = region.disc(town.x, town.y, 1.5)
        for cell in (c for c in _cells(region, home.path) if near[c]):
            now = np.zeros_like(fire)
            now[cell] = True
            burning = plan_evacuation(region, [(town, 1)], flood, now, 0, (dry, now, 0))[0]
            assert burning.shelter is None or cell not in _cells(region, burning.path)
            if not region.river[cell]:
                wet = plan_evacuation(region, [(town, 1)], now, fire, 0, (now, dry, 0))[0]
                assert wet.shelter is None or cell not in _cells(region, wet.path)


def test_no_route_says_whether_roads_or_shelters_are_the_problem():
    region, flood, fire = _empty()
    everyone = plan_evacuation(region, [(t, t.population) for t in region.towns], flood, fire, 0)
    assert {r.reason for r in everyone if r.shelter is None} == {"shelters_full"}
    assert {r.reason for r in everyone if r.shelter} == {None}
    cut_off = plan_evacuation(region, [(region.places["T5"], 1)], flood, ~fire, 0)[0]
    assert cut_off.shelter is None and cut_off.reason == "no_road"


def test_only_bridges_cross_the_river():
    region, flood, fire = _empty()
    for road in region.roads:
        assert blocked_reason(region, road, flood, fire, 0.0) is None, road


def test_allocation_is_optimal_and_complete():
    demand = {"a": (900.0, 2.0), "b": (400.0, 3.0), "c": (50.0, 0.5)}

    def value(given):
        return sum(w * coverage(n, need) for n, (w, need) in zip(given, demand.values()))

    plan = allocate(6, demand)
    best = max((g for g in itertools.product(range(7), repeat=3) if sum(g) == 6), key=value)
    assert sum(plan.values()) == 6
    assert value(tuple(plan.values())) == pytest.approx(value(best))
    assert allocate(5, {}) == {}
