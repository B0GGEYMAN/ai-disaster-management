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

    def run(change, **options):
        def changed(readings, seed):
            return corrupt([r for r in map(change, readings) if r is not None], seed)

        monkeypatch.setattr(scenario, "_corrupt", changed)
        return scenario.run_scenario(models, tmp_path, seed=7, **options)

    return run


def _strict_json(path):
    def refuse(token):
        raise AssertionError(f"{token} is not valid JSON ({path.name})")

    return json.loads(path.read_text("utf-8"), parse_constant=refuse)


def _no_weather(r):
    return None if r.sensor.startswith("WX") and r.time > NOW - 24 * HOUR else r


def _fire_in(town, folder, east=0.0, north=0.0):
    """Hotspot file with a fire in each of the four raster cells that meet at the town.

    ``east`` and ``north`` move the fire away from the town, in km.
    """
    place, path = scenario.demo_region().places[town], folder / "hotspots.csv"
    rows = ["latitude,longitude,acq_date,acq_time,frp"]
    for dx, dy in ((-0.2, -0.2), (-0.2, 0.2), (0.2, -0.2), (0.2, 0.2)):
        lon, lat = scenario.to_lonlat(place.x + east + dx, place.y + north + dy)
        rows.append(f"{lat},{lon},2026-08-20,1300,50")
    path.write_text("\n".join(rows))
    return path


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
    assert state["verification"]["forecast_iou"] is None  # nothing was forecast, so no score
    assert "flood risk unknown" in scenario.format_state(state)


def test_a_river_gauge_listed_as_silent_is_not_used(drill_with):
    """The last reading is 6 h 1 min old, which rounds to the 6 h that may still be carried on."""
    def late(r):
        if r.sensor != "RIVER-1":
            return r
        time = r.time - 60
        return None if time > NOW - 6 * HOUR else scenario.Reading(r.sensor, r.variable, time, r.value)

    state = drill_with(late)
    assert state["sensors_without_data"] == {"RIVER-1": "silent"}
    assert state["flood"]["stage_now_m"] is None and state["flood"]["forecasts"] == []


def test_no_bridge_is_trusted_without_a_river_level(drill_with):
    state = drill_with(
        lambda r: None if r.sensor == "RIVER-1" and r.time > NOW - 8 * HOUR else r)
    bridges = {frozenset((r.a, r.b)) for r in scenario.demo_region().roads if r.bridge_deck_m}
    for route in state["routes"]:
        assert not bridges & {frozenset(leg) for leg in zip(route["path"], route["path"][1:])}
    assert state["roads_closed"] >= len(bridges)


def test_drill_survives_a_silent_weather_station(drill_with, drill):
    state = drill_with(lambda r: None if r.sensor == "WX-Z02" and r.time > NOW - 24 * HOUR else r)
    assert state["sensors_without_data"] == {"WX-Z02": "silent"}
    assert "WX-Z02 silent" in scenario.format_state(state)
    assert drill[1]["sensors_without_data"] == {}
    zones = {z["zone"]: z for z in state["wildfire"]["zones"]}
    assert len(zones) == 16 and zones["Z02"]["fwi"] > 0
    assert state["flood"] == drill[1]["flood"]  # the other hazards do not notice


def test_weather_stations_may_start_a_day_late(drill_with, drill):
    first = min(r.time for r in scenario._readings(*scenario._sense(7)[:2], [])
                if r.sensor.startswith("WX"))
    state = drill_with(
        lambda r: None if r.sensor.startswith("WX") and r.time == first else r)
    assert state["sensors_without_data"] == {}
    assert state["wildfire"]["wind_kmh"] == drill[1]["wildfire"]["wind_kmh"]


@pytest.mark.parametrize("town, east, north", [("T5", 0.75, -1.3), ("T6", 0.75, -1.3)])
def test_a_fire_is_not_taken_less_seriously_without_weather(drill_with, tmp_path, town, east, north):
    fire = _fire_in(town, tmp_path, east, north)
    before, after = (drill_with(change, hotspots_csv=fire) for change in (lambda r: r, _no_weather))
    levels = [{t["town"]: t["hazard_levels"]["wildfire"] for t in s["towns"]} for s in (before, after)]
    assert levels[0][town] >= 2
    assert all(levels[1][t] >= levels[0][t] for t in levels[0])
    engines = next(p for p in after["resources"] if p["hazard"] == "wildfire")["allocation"]
    assert engines[town] > 0
    note = next(t for t in after["towns"] if t["town"] == town)["notes"]["wildfire"]
    assert "Cautious assumption: 40 km/h wind" in note
    assert "Cautious assumption" in scenario.format_state(after)
    assert "Cautious assumption" not in json.dumps(before)


@pytest.mark.parametrize("days", [1, 30, 1000])  # the last one is all of the record
def test_risk_of_a_new_fire_is_unknown_without_any_weather_station(drill_with, tmp_path, days):
    state = drill_with(
        lambda r: None if r.sensor.startswith("WX") and r.time > NOW - days * 24 * HOUR else r)
    towns = {t["name"]: t for t in state["towns"]}
    assert towns.pop("Eastfell")["hazard_levels"]["wildfire"] >= 1  # 3 km from the default fire
    for town in towns.values():
        assert town["probabilities"]["wildfire"] is None
        assert town["hazard_levels"]["wildfire"] == 1 and town["level"] >= 1
        assert "unknown" in town["notes"]["wildfire"]
    fire = state["wildfire"]
    assert fire["zones"] == [] and fire["wind_kmh"] is None and fire["mean_burned_km2"] is None
    assert _strict_json(tmp_path / "state.json") == state
    (alert,) = (tmp_path / "cap").glob("*wildfire-1.xml")
    xml = alert.read_text("utf-8")
    assert check(xml) == []
    assert "wildfire risk unknown" in xml and "<value>unknown</value>" in xml
    assert "risk of a new fire unknown" in scenario.format_state(state)


def test_nobody_is_routed_through_a_fire_that_burns_at_home(drill_with, tmp_path, monkeypatch):
    """Near home the forecast is ignored, so only the present fire can close these roads."""
    monkeypatch.setattr(scenario, "FIRE_HOURS", 0)  # no spread, which could close them as well
    state = drill_with(lambda r: r, hotspots_csv=_fire_in("T8", tmp_path))
    (route,) = (r for r in state["routes"] if r["town"] == "T8")
    assert route["shelter"] is None and route["reason"] == "no_road"


def test_router_is_told_that_the_present_river_level_is_unknown(drill_with, monkeypatch):
    """It must not take silence for low water at a bridge that is close to home."""
    seen, plan = {}, scenario.plan_evacuation
    monkeypatch.setattr(scenario, "plan_evacuation",
                        lambda *args, now: seen.update(depth=now[2]) or plan(*args, now=now))
    drill_with(lambda r: None if r.sensor == "RIVER-1" else r)
    assert seen["depth"] == float("inf")


def test_fire_already_in_town_is_known_without_weather(drill_with, tmp_path):
    state = drill_with(lambda r: None if r.sensor.startswith("WX") else r,
                       hotspots_csv=_fire_in("T8", tmp_path))
    levels = {t["town"]: t["hazard_levels"]["wildfire"] for t in state["towns"]}
    assert levels.pop("T8") == 3 and set(levels.values()) == {1}


def test_drill_survives_one_silent_instrument(drill_with):
    state = drill_with(lambda r: None if (r.sensor, r.variable) == ("WX-Z30", "temp_c")
                       and r.time > NOW - 24 * HOUR else r)
    assert state["sensors_without_data"] == {"WX-Z30": "silent"}


def test_frozen_river_gauge_is_not_believed(drill_with):
    state = drill_with(lambda r: scenario.Reading(r.sensor, r.variable, r.time, 1.234)
                       if r.sensor == "RIVER-1" and r.time > NOW - 12 * HOUR else r)
    assert state["sensors_without_data"] == {"RIVER-1": "frozen"}
    assert state["flood"]["stage_now_m"] is None
    assert all(t["hazard_levels"]["flood"] == 1 for t in state["towns"])


def test_a_river_gauge_that_drifts_downwards_is_not_believed(drill_with):
    """Its sensor sinks by 5 cm an hour for three days while the river rises."""
    def drift(r):
        hours = (r.time - NOW) / HOUR + 72
        if r.sensor != "RIVER-1" or hours < 0:
            return r
        return scenario.Reading(r.sensor, r.variable, r.time, r.value - 0.05 * hours)

    state = drill_with(drift)
    assert state["sensors_without_data"] == {"RIVER-1": "too low"}
    assert state["flood"]["stage_now_m"] is None
    assert all(t["hazard_levels"]["flood"] == 1 for t in state["towns"])


@pytest.mark.parametrize("below, reason", [(0.29, {}), (0.31, {"RIVER-1": "too low"})])
def test_a_river_only_just_below_its_record_is_still_believed(tmp_path, below, reason):
    store = scenario.Store(tmp_path / "t.sqlite")
    readings = [scenario.Reading("RIVER-1", "stage_m", NOW - h * HOUR, 1.0 + h % 3) for h in range(1, 400)]
    # Lower values of the last week do not count: they may be part of the drift.
    readings += [scenario.Reading("RIVER-1", "stage_m", NOW - 1800, 0.2),
                 scenario.Reading("RIVER-1", "stage_m", NOW, 1.0 - below)]
    store.insert(readings)
    unusable = scenario._unusable_sensors(store)
    assert {k: v for k, v in unusable.items() if k == "RIVER-1"} == reason


def test_an_impossible_time_does_not_stop_the_drill(drill_with):
    state = drill_with(lambda r: scenario.Reading(r.sensor, r.variable, -1e18, r.value)
                       if r.sensor == "RAIN-A" and r.time == NOW - 5 * HOUR else r)
    assert state["ingestion"]["counts"]["old_timestamp"] == 1


def test_drill_survives_an_empty_store(drill_with, tmp_path):
    state = drill_with(lambda r: None)
    assert state["ingestion"]["stored"] == 0 and state["ingestion"]["counts"]["malformed"] == 1
    assert state["flood"]["forecasts"] == [] and state["earthquake"] is None
    assert all(t["level"] == 1 or t["name"] == "Eastfell" for t in state["towns"])
    assert _strict_json(tmp_path / "state.json") == state
    assert "flood risk unknown" in scenario.format_state(state)


def test_water_already_there_is_known_without_a_forecast(drill_with, monkeypatch):
    simulate = scenario.simulate_hydrology
    storm = (scenario.HYDRO_HOURS - 20, 15, 7.5)
    monkeypatch.setattr(scenario, "simulate_hydrology",
                        lambda *args, design_storm: simulate(*args, design_storm=storm))
    state = drill_with(
        lambda r: None if r.sensor.startswith("RAIN") and r.time > NOW - 24 * HOUR else r)
    assert state["flood"]["stage_now_m"] > 5 and state["flood"]["forecasts"] == []
    towns = {t["name"]: t for t in state["towns"]}
    assert towns["Alder Ford"]["hazard_levels"]["flood"] == 3  # under water now
    assert towns["Highmoor"]["probabilities"]["flood"] is None  # dry now, later unknown


def test_no_picks_is_not_presented_as_proof_of_quiet(drill_with):
    """Seismometers only send picks, so the store cannot tell a dead one from a quiet day."""
    state = drill_with(lambda r: None if r.sensor.startswith("SEIS") else r)
    assert state["earthquake"] is None
    assert all("would look the same" in t["notes"]["earthquake"] for t in state["towns"])
    assert "would look the same" in scenario.format_state(state)


def test_a_lost_message_does_not_mix_up_two_picks(tmp_path):
    """SEIS-1 saw two waves; the first one's pv2 never arrived."""
    store = scenario.Store(tmp_path / "t.sqlite")
    values = {"p_pick": 9.0, "p_delay": 0.2, "pv1": 1.0, "pv2": 2.0, "pv3": 3.0}
    store.insert(scenario.Reading("SEIS-1", k, NOW + t, v * scale)
                 for t, scale in ((10, 1), (30, 100)) for k, v in values.items()
                 if (t, k) != (10, "pv2"))
    (pick,) = scenario._picks_from_store(store)
    assert pick.time == 30 and pick.pv == (100, 200, 300)


@pytest.mark.parametrize("hours", [3, 4, 24])
def test_no_flood_forecast_without_any_rain_gauge(drill_with, hours):
    """The river may still look calm while the storm that no gauge reports is on its way."""
    state = drill_with(
        lambda r: None if r.sensor.startswith("RAIN") and r.time > NOW - hours * HOUR else r)
    assert state["flood"]["stage_now_m"] > 0 and state["flood"]["forecasts"] == []
    assert all(t["probabilities"]["flood"] is None for t in state["towns"])
    assert "flood risk unknown" in scenario.format_state(state)


@pytest.mark.parametrize("silent", ["A", "B", "C", "AB", "AC", "BC"])
def test_silent_rain_gauges_do_not_hide_the_storm(drill_with, drill, silent):
    """Without an estimate the model takes a silent gauge for a dry one."""
    ids = {f"RAIN-{k}" for k in silent}
    state = drill_with(lambda r: None if r.sensor in ids and r.time > NOW - 24 * HOUR else r)
    assert state["sensors_without_data"] == dict.fromkeys(ids, "silent")
    after, before = ({t["town"]: t for t in s["towns"]} for s in (state, drill[1]))
    assert before["T1"]["hazard_levels"]["flood"] == 3
    assert after["T1"]["probabilities"]["flood"] == pytest.approx(
        before["T1"]["probabilities"]["flood"], abs=0.2)
    text = f"estimated from {3 - len(ids)} of 3 gauges"
    assert all(t["hazard_levels"]["flood"] >= 1 and text in t["notes"]["flood"]
               for t in state["towns"])
    assert text in scenario.format_state(state)


def test_a_missing_rain_hour_takes_the_mean_of_the_gauges_that_reported(tmp_path):
    store = scenario.Store(tmp_path / "t.sqlite")
    rain = {"RAIN-A": [1, 2, 6], "RAIN-B": [3, None, None], "RAIN-C": [5, 4, None]}  # mm, last 3 h
    store.insert(scenario.Reading(k, "rain_mm", NOW - (2 - i) * HOUR, float(v))
                 for k, values in rain.items() for i, v in enumerate(values) if v is not None)
    hydro, _ = scenario._hydro_from_store(store, {})
    assert hydro.filter(like="rain").tail(3).to_numpy().tolist() == [[1, 3, 5], [2, 3, 4], [6, 6, 6]]


@pytest.mark.parametrize("change, text", [
    # A was silent for a while and is back: no sensor is listed, but the 72 h total has a hole
    (lambda r: r.sensor == "RAIN-A" and NOW - 30 * HOUR < r.time < NOW - 5 * HOUR,
     "estimated from 2 of 3 gauges"),
    (lambda r: r.sensor.startswith("RAIN") and r.time == NOW, "no gauge reported"),
], ids=["came back", "all late"])
def test_an_estimate_is_never_a_reason_for_normal(drill_with, change, text):
    state = drill_with(lambda r: None if change(r) else r)
    assert state["sensors_without_data"] == {} and len(state["flood"]["forecasts"]) == 3
    assert all(t["hazard_levels"]["flood"] >= 1 and text in t["notes"]["flood"]
               for t in state["towns"])


def _lost(hours):
    """Drop the readings of RAIN-A for these hours before NOW."""
    return lambda r: None if r.sensor == "RAIN-A" and (NOW - r.time) / HOUR in hours else r


def _one_percent_of_the_rain_lost():
    rng = np.random.default_rng(0)
    return lambda r: None if r.sensor.startswith("RAIN") and rng.random() < 0.01 else r


@pytest.mark.parametrize("change", [_one_percent_of_the_rain_lost(), _lost(range(10, 60, 10))],
                         ids=["1% lost", "5 hours lost"])
def test_a_few_lost_rain_messages_are_filled_without_an_advisory(drill_with, drill, change):
    """Otherwise 1% of lost messages would mean an Advisory nearly all the time."""
    state = drill_with(change)
    assert state["ingestion"]["stored"] < drill[1]["ingestion"]["stored"]
    assert state["flood"]["rain_note"] is None
    levels, full = ([t["hazard_levels"]["flood"] for t in s["towns"]] for s in (state, drill[1]))
    assert levels == full and 0 in levels


def test_six_lost_rain_hours_at_one_gauge_count_as_an_outage(drill_with):
    state = drill_with(_lost(range(10, 70, 10)))
    assert state["flood"]["rain_note"] == "Rain estimated from 2 of 3 gauges."
    assert all(t["hazard_levels"]["flood"] >= 1 for t in state["towns"])


def test_no_estimate_is_mentioned_when_every_gauge_reports(drill):
    assert drill[1]["flood"]["rain_note"] is None
    assert not any("estimated" in t["notes"]["flood"] for t in drill[1]["towns"])


def test_one_silent_rain_gauge_or_one_late_hour_still_gives_a_forecast(drill_with):
    state = drill_with(lambda r: None if r.sensor == "RAIN-A" and r.time > NOW - 4 * HOUR else r)
    assert state["sensors_without_data"] == {"RAIN-A": "silent"}
    assert len(state["flood"]["forecasts"]) == 3
    state = drill_with(lambda r: None if r.sensor.startswith("RAIN") and r.time > NOW - HOUR else r)
    assert state["sensors_without_data"] == {} and len(state["flood"]["forecasts"]) == 3


@pytest.mark.parametrize("hours", [1, 2])
def test_missing_newest_rain_does_not_look_like_the_end_of_the_storm(drill_with, drill, hours):
    state = drill_with(
        lambda r: None if r.sensor.startswith("RAIN") and r.time > NOW - hours * HOUR else r)
    late, full = (max(t["probabilities"]["flood"] for t in s["towns"]) for s in (state, drill[1]))
    assert full > 0.2 and late == pytest.approx(full, abs=0.2)


def test_late_timestamps_are_still_used(drill_with, drill):
    """Real clocks are seconds off the hour, and instruments of one station differ."""
    lag = {"stage_m": 3, "rain_mm": 7, "temp_c": 1, "rh_pct": 2, "wind_kmh": 3, "rain_day_mm": 4}
    state = drill_with(
        lambda r: scenario.Reading(r.sensor, r.variable, r.time + lag.get(r.variable, 0), r.value))
    assert state["flood"] == drill[1]["flood"] and state["wildfire"] == drill[1]["wildfire"]


def test_falling_river_still_counts_the_water_that_is_there_now(models, tmp_path, monkeypatch):
    """After the crest the forecast is lower than the present level."""
    simulate = scenario.simulate_hydrology
    storm = (scenario.HYDRO_HOURS - 20, 15, 7.5)
    monkeypatch.setattr(scenario, "simulate_hydrology",
                        lambda *args, design_storm: simulate(*args, design_storm=storm))
    state = scenario.run_scenario(models, tmp_path, seed=42)
    now = state["flood"]["stage_now_m"]
    assert now > max(f["mid"] for f in state["flood"]["forecasts"]) > scenario.BANKFULL_M
    layer = json.loads((tmp_path / "layers/flood_forecast.geojson").read_text())["features"]
    assert all(f["properties"]["stage_m"] >= round(now, 2) for f in layer)
    region = scenario.demo_region()
    wet = scenario.inundation(region.hand, region.river, now, scenario.BANKFULL_M)
    roads = {frozenset((r.a, r.b)): r for r in region.roads}
    for route in state["routes"]:
        for leg in zip(route["path"], route["path"][1:]):
            assert scenario.blocked_reason(region, roads[frozenset(leg)], wet, wet & False,
                                           now - scenario.BANKFULL_M) is None
