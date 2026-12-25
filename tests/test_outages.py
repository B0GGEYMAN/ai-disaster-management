"""The drill with some of its sensors silent, frozen or late."""

import json

import numpy as np
import pytest

from disaster_ai import scenario
from disaster_ai.decision.cap import check

NOW = scenario.NOW.timestamp()
HOUR = 3600.0


@pytest.fixture
def drill_with(models, tmp_path, monkeypatch):
    """Run the drill after passing every reading through ``change`` (None drops it)."""
    corrupt = scenario._corrupt

    def run(change):
        def changed(readings, seed):
            return corrupt([r for r in map(change, readings) if r is not None], seed)

        monkeypatch.setattr(scenario, "_corrupt", changed)
        return scenario.run_scenario(models, tmp_path, seed=7)

    return run


def _strict_json(path):
    def refuse(token):
        raise AssertionError(f"{token} is not valid JSON ({path.name})")

    return json.loads(path.read_text("utf-8"), parse_constant=refuse)


def test_silent_river_gauge_is_reported_as_unknown_not_as_safe(drill_with, tmp_path):
    state = drill_with(
        lambda r: None if r.sensor == "RIVER-1" and r.time > NOW - 8 * HOUR else r)
    assert state["flood"]["stage_now_m"] is None and state["flood"]["forecasts"] == []
    for town in state["towns"]:
        assert town["probabilities"]["flood"] is None
        assert town["hazard_levels"]["flood"] == 1 and town["level"] >= 1
        assert "unknown" in town["notes"]["flood"]
    assert _strict_json(tmp_path / "state.json") == state
    for layer in (tmp_path / "layers").glob("*.geojson"):
        _strict_json(layer)
    flood_alerts = list((tmp_path / "cap").glob("*flood-1.xml"))
    assert len(flood_alerts) == 1 and check(flood_alerts[0].read_text("utf-8")) == []
    assert "flood risk unknown" in scenario.format_state(state)


def test_no_bridge_is_trusted_without_a_river_level(drill_with):
    state = drill_with(
        lambda r: None if r.sensor == "RIVER-1" and r.time > NOW - 8 * HOUR else r)
    bridges = {frozenset((r.a, r.b)) for r in scenario.demo_region().roads if r.bridge_deck_m}
    for route in state["routes"]:
        assert not bridges & {frozenset(leg) for leg in zip(route["path"], route["path"][1:])}
    assert state["roads_closed"] >= len(bridges)
