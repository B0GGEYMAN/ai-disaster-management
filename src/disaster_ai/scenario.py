"""End-to-end drill: one compound event passed through all seven layers.

The three hazards are simulated independently and placed at the same time on purpose, to
exercise fusion, routing and allocation. Such a coincidence is not a realistic forecast.
"""

import json
from collections import deque
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from .config import BANKFULL_M, LEVELS, SEED
from .decision.cap import Alert, Area, check, to_xml
from .decision.fusion import TownRisk, level_from_probability
from .decision.resources import plan_resources
from .decision.routing import FIRE_UNKNOWN, blocked_reason, plan_evacuation
from .ingestion.bus import LocalBus
from .ingestion.csv_loader import load_csv
from .ingestion.readings import Reading, Validator
from .ingestion.service import IngestService
from .intelligence.earthquake import (
    Pick, blind_radius, early_warning, expected_intensity, pick_trace, s_wave_lead)
from .intelligence.flood import exceedance_probability, inundation
from .intelligence.metrics import iou
from .intelligence.spread import simulate_spread
from .intelligence.wildfire import danger_class
from .processing.features import RAIN_WINDOWS_H, fire_features
from .processing.indices import burned_area, flood_extent
from .region import demo_region, river_y, to_lonlat, to_xy
from .sensing.hydrology import simulate_hydrology
from .sensing.satellite import simulate_tile
from .sensing.seismic import FS, STATIONS_XY, Quake, simulate_waveforms
from .sensing.weather import simulate_fire_weather, zone_attributes
from .storage import geojson
from .storage.timeseries import Store

NOW = pd.Timestamp("2026-08-20T14:00:00Z")
HYDRO_HOURS, OUTCOME_HOURS = 45 * 24, 24
FIRE_DAYS = 172  # 1 March to 19 August, plus today
FIRE_AT = (47.0, 10.0)  # km
FIRE_HOURS = 12
PASS_HOURS = 12  # satellite pass after NOW, for verification
WIND_TO_DEG = 330.0  # a constant of the drill: no station measures the direction
# Wind to assume while no weather station reports: a judgement, not a calculated value. The highest
# noon wind in the simulated record of the default drill is 43 km/h.
CAUTIOUS_WIND_KMH = 40.0
WEATHER = ["temp_c", "rh_pct", "wind_kmh", "rain_mm"]
# Age in hours at which a sensor counts as silent. Seismometers only speak when they pick a wave.
# Rain: the shortest totals the flood model reads cover 1 h and 3 h. Once three hours are missing at
# every gauge both are empty, and the model takes a storm for dry weather.
MAX_AGE_H = {"river": 6, "rain": 2, "weather": 24}
RAIN_GAP_H = 6  # hours a rain gauge may miss of those the model adds up; single lost messages are normal
FROZEN_READINGS = 12  # a live river gauge jitters, so this many equal values mean a stuck one
TOO_LOW_M = 0.3  # a river level this far below all of the record up to a week ago is not trusted
WEEK, SHORTEST_RECORD = pd.Timedelta(days=7), pd.Timedelta(days=10)
LAYERS = ("river", "roads", "flood_forecast", "flood_observed", "fire_spread", "burned_observed",
          "epicentre", "catalogue")


# --- layers 1 and 2: sense, then publish and ingest -----------------------------------------

def _sense(seed: int):
    """Everything the simulated sensors observe, plus the truth kept for verification."""
    start = NOW - pd.Timedelta(hours=HYDRO_HOURS - 1)
    hydro = simulate_hydrology(HYDRO_HOURS + OUTCOME_HOURS, seed + 1, str(start.date()),
                               design_storm=(HYDRO_HOURS - 9, 15, 7.5))
    hydro.index = pd.date_range(start, periods=len(hydro), freq="h", name="time")
    fire = simulate_fire_weather(FIRE_DAYS + 1, seed + 1, "2026-03-01", dry_spell=True)
    quake = Quake(-11.0, 27.0, 9.0, 5.5, 15.0)
    traces, _, _ = simulate_waveforms(quake, seed + 1)
    return hydro, fire, quake, traces


def _readings(hydro, fire, picks) -> list[Reading]:
    out = []
    sensors = {"stage_m": ("RIVER-1", "stage_m")}
    sensors |= {f"rain_{k}_mm": (f"RAIN-{k.upper()}", "rain_mm") for k in "abc"}
    past = hydro[hydro.index <= NOW]
    for col, (sensor, variable) in sensors.items():
        out += [Reading(sensor, variable, t.timestamp(), float(v))
                for t, v in past[col].dropna().items()]
    noon = fire["date"] + pd.Timedelta(hours=12)
    for col in WEATHER:
        name = "rain_day_mm" if col == "rain_mm" else col
        out += [Reading(f"WX-{z}", name, t.timestamp(), float(v))
                for z, t, v in zip(fire["zone"], noon, fire[col])]
    for p in picks:  # seismic stations pick on site and send parameters, not waveforms
        t, sensor = NOW.timestamp() + p.time, f"SEIS-{p.station + 1}"
        values = {"p_pick": p.ratio, "p_delay": p.trigger - p.time,
                  "pv1": p.pv[0], "pv2": p.pv[1], "pv3": p.pv[2]}
        out += [Reading(sensor, k, t, float(v)) for k, v in values.items()]
    return out


def _corrupt(readings: list[Reading], seed: int) -> list[tuple[str, str]]:
    """Turn readings into (topic, payload), adding faults the ingestion layer must catch."""
    rng = np.random.default_rng([seed, 7])
    sent = list(readings)
    if readings:
        sent += [readings[i] for i in rng.integers(0, len(readings), 25)]
    sent += [Reading("RIVER-1", "stage_m", NOW.timestamp() - 1800, 99.0),
             Reading("RIVER-1", "stage_m", NOW.timestamp() + 86400, 2.0),
             Reading("GHOST-9", "stage_m", NOW.timestamp(), 2.0)]
    messages = [(r.topic, r.to_json()) for r in sent] + [("sensors/RIVER-1/stage_m", "{not json")]
    rng.shuffle(messages)
    return messages


# --- layer 4: rebuild model inputs from the store -------------------------------------------

def _trusted(stage: pd.Series) -> pd.Series:
    """Which river levels can be believed: False if more than TOO_LOW_M below the record.

    The record is the lowest trusted level that is older than a week. Levels that are not trusted
    never join it, or a gauge that stays too low would soon set its own standard. Of three trusted
    levels only the middle one joins, so a single wild value at the start of the record, where there
    is nothing to compare it with, does no harm either.
    """
    record, waiting, last, trusted = np.inf, deque(), deque(maxlen=3), []
    for time, level in stage.items():
        while waiting and waiting[0][0] <= time - WEEK:
            record = min(record, waiting.popleft()[1])
        good = time - stage.index[0] < SHORTEST_RECORD or level >= record - TOO_LOW_M
        trusted.append(good)
        if good:
            last.append(level)
            if len(last) == 3:
                waiting.append((time, sorted(last)[1]))
    return pd.Series(trusted, stage.index, dtype=bool)


def _unusable_sensors(store: Store) -> dict[str, str]:
    """Sensors with no trustworthy recent reading: id -> 'silent', 'frozen' or 'too low'."""
    out = {}
    for s in demo_region().stations.values():
        if s.kind not in MAX_AGE_H:
            continue
        oldest = NOW.timestamp() - MAX_AGE_H[s.kind] * 3600
        recent = [store.latest(s.id, v, FROZEN_READINGS) for v in s.variables]
        if any(not rows or rows[-1]["time"] < oldest for rows in recent):
            out[s.id] = "silent"
        elif s.kind == "river" and len(recent[0]) == FROZEN_READINGS \
                and len({r["value"] for r in recent[0]}) == 1:
            out[s.id] = "frozen"
        elif s.kind == "river":
            # A flood lifts a low gauge above its record again, just when it matters most. So after
            # three bad values (one may be a glitch) it stays unusable for a week.
            bad = ~_trusted(store.series(s.id, "stage_m"))
            if bad.iloc[-1] or bad[bad.index > NOW - WEEK].sum() >= 3:
                out[s.id] = "too low"
    return out


def _hydro_from_store(store: Store, unusable: dict[str, str]) -> tuple[pd.DataFrame, str | None]:
    """Hourly table up to NOW, and a note if much of the rain in it had to be estimated.

    A reading counts for the nearest full hour.
    """
    stage = store.series("RIVER-1", "stage_m")
    cols = {"stage_m": stage[_trusted(stage)]}
    cols |= {f"rain_{k}_mm": store.series(f"RAIN-{k.upper()}", "rain_mm") for k in "abc"}
    index = pd.date_range(NOW - pd.Timedelta(hours=HYDRO_HOURS - 1), NOW, freq="h", name="time")
    hydro = pd.DataFrame({c: s.groupby(s.index.round("h")).last() for c, s in cols.items()})
    hydro = hydro.reindex(index)
    # The model takes an empty hour for a dry one. So a gauge without a reading gets the mean of
    # the gauges that did report for that hour. While every gauge is late, but not yet silent,
    # assume that it still rains as last reported.
    rain = [c for c in cols if c != "stage_m"]
    reported = hydro[rain].tail(max(RAIN_WINDOWS_H)).notna()  # the hours that the model adds up
    mean = hydro[rain].mean(axis=1)
    for c in rain:
        hydro[c] = hydro[c].fillna(mean)
    last = hydro[rain].last_valid_index()
    hydro.loc[last:, rain] = hydro.loc[last:, rain].ffill()
    fewest = int(reported.sum(axis=1).min())
    if fewest == 0:
        return hydro, "Rain estimated: no gauge reported for at least one hour."
    if (~reported).sum().max() >= RAIN_GAP_H or any(s.startswith("RAIN") for s in unusable):
        return hydro, f"Rain estimated from {fewest} of {len(rain)} gauges."
    return hydro, None


def _fire_from_store(store: Store) -> pd.DataFrame:
    """One row per zone and day up to today, also for days on which a station was silent."""
    attrs = zone_attributes(demo_region())
    days = pd.date_range(end=NOW.normalize(), periods=FIRE_DAYS + 1, freq="D", name="date")
    parts = []
    for zone, a in attrs.iterrows():
        cols = {c: store.series(f"WX-{zone}", "rain_day_mm" if c == "rain_mm" else c)
                for c in WEATHER}
        daily = {c: s.groupby(s.index.normalize()).last() for c, s in cols.items()}
        part = pd.DataFrame(daily).reindex(days).reset_index()
        part["zone"] = zone
        part["wildland"], part["dist_town_km"] = a["wildland"], a["dist_town_km"]
        parts.append(part)
    return fire_features(pd.concat(parts, ignore_index=True))


def _picks_from_store(store: Store) -> list[Pick]:
    """Picks for which all five values arrived; they belong together by their time stamp."""
    picks = []
    for i in range(len(STATIONS_XY)):
        values = [{r["time"]: r["value"] for r in store.latest(f"SEIS-{i + 1}", v)}
                  for v in ("p_pick", "p_delay", "pv1", "pv2", "pv3")]
        for time in sorted(set.intersection(*map(set, values))):
            ratio, delay, *pv = (v[time] for v in values)
            t = time - NOW.timestamp()
            picks.append(Pick(i, t, t + delay, ratio, tuple(pv)))
    return picks


def _burn_probability(region, ignition: np.ndarray, wind: float, seed: int) -> np.ndarray:
    """Chance that each cell burns within FIRE_HOURS.

    If the wind is unknown (NaN), take the highest value of eight runs with a strong wind, each in
    another direction.
    """
    cases = [(wind, WIND_TO_DEG)]
    if np.isnan(wind):
        cases = [(CAUTIOUS_WIND_KMH, WIND_TO_DEG + turn) for turn in range(0, 360, 45)]
    return np.max([simulate_spread(region.fuel, region.dem, ignition, speed, to_deg, FIRE_HOURS,
                                   seed=seed).mean(axis=0) for speed, to_deg in cases], axis=0)


# --- layer 6 helpers ------------------------------------------------------------------------

def _hull(mask: np.ndarray, region) -> list[list[tuple[float, float]]]:
    """Convex hull of the mask as one closed lat/lon ring."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return []
    c = region.grid.cell_km
    corners = np.array([((x + dx) * c, (y + dy) * c)
                        for y, x in zip(rows, cols) for dx in (0, 1) for dy in (0, 1)])
    ring = corners[ConvexHull(corners).vertices]
    lon, lat = to_lonlat(ring[:, 0], ring[:, 1], region.grid)
    points = list(zip(lat.tolist(), lon.tolist()))
    return [points + points[:1]]


_ADVICE = {
    "flood": ("Leave by the marked route before the water arrives. Do not drive through water.",
              "Move valuables up and be ready to leave.", "Stay away from the river bank."),
    "wildfire": ("Leave now by the marked route, away from the smoke.",
                 "Pack essentials and be ready to leave.", "Avoid any open flame outdoors."),
    "earthquake": ("Drop, cover and hold on.", "Drop, cover and hold on.",
                   "Weak shaking is possible. Expect aftershocks."),
}


_NO_ROUTE = {"flood": "Go to an upper floor or high ground and wait to be collected.",
             "wildfire": "Go to a solid building or open bare ground and wait to be collected."}


def _alerts(region, risks, polygons, seed, routes) -> list[Alert]:
    """One message per (hazard, level) listing all towns at that level."""
    places = region.places
    cut_off = {r.town for r in routes if r.shelter is None}
    doubtful = {r.town for r in routes if r.warning}
    alerts = []
    for hazard, advice in _ADVICE.items():
        for level in (3, 2, 1):
            hit = [r for r in risks if r.hazard_levels.get(hazard, 0) == level]
            if not hit:
                continue
            names = ", ".join(places[r.town].name for r in hit)
            circles = []
            for r in hit:
                lon, lat = to_lonlat(places[r.town].x, places[r.town].y, region.grid)
                circles.append((float(lat), float(lon), 2.0))
            hours = 1 if hazard == "earthquake" else 12
            top = np.max([r.probabilities[hazard] for r in hit])  # NaN if any is unknown
            instruction = advice[3 - level]
            stuck = [places[r.town].name for r in hit if r.town in cut_off]
            if level == 3 and hazard in _NO_ROUTE and stuck:
                # "the marked route" does not exist for these towns
                instruction = "" if len(stuck) == len(hit) else instruction + " "
                instruction += f"{', '.join(stuck)}: no safe road is known. {_NO_ROUTE[hazard]}"
            unsure = [places[r.town].name for r in hit if r.town in doubtful]
            if level == 3 and hazard in _NO_ROUTE and unsure:
                instruction += f" {', '.join(unsure)}: {FIRE_UNKNOWN}."
            alerts.append(Alert(
                identifier=f"DEMO-{NOW:%Y%m%dT%H%M}-{seed}-{hazard}-{level}", hazard=hazard,
                level=level, sent=NOW.to_pydatetime(),
                expires=NOW.to_pydatetime() + timedelta(hours=hours),
                headline=f"EXERCISE: {hazard} {LEVELS[level].lower()} for {names}",
                description=" ".join(f"{places[r.town].name}: {r.notes[hazard]}" for r in hit),
                instruction=instruction,
                area=Area(names, circles, polygons.get(hazard, []) if level == 3 else []),
                parameters={"maxProbability": "unknown" if np.isnan(top) else f"{top:.2f}"},
            ))
    return alerts


def run_scenario(models: dict, out_dir: str | Path, seed: int = SEED,
                 hotspots_csv=None, quakes_csv=None) -> dict:
    """Run the drill, write its outputs under ``out_dir`` and return the state."""
    out = Path(out_dir)
    (out / "layers").mkdir(parents=True, exist_ok=True)
    (out / "cap").mkdir(exist_ok=True)
    for old in (out / "state.json", *out.glob("cap/*.xml"), *out.glob("layers/*.geojson"),
                out / "drill.sqlite"):
        old.unlink(missing_ok=True)
    region = demo_region()
    places = region.places

    # 1 sensing
    hydro_true, fire_true, quake, traces = _sense(seed)
    edge_picks = [p for k, t in enumerate(traces) for p in pick_trace(t, FS, k)]

    # 2 ingestion and 3 storage
    store, bus = Store(out / "drill.sqlite"), LocalBus()
    validator = Validator(region.stations, NOW.timestamp, max_age_s=(FIRE_DAYS + 1) * 86400)
    service = IngestService(bus, store, validator)
    messages = _corrupt(_readings(hydro_true, fire_true, edge_picks), seed)
    for topic, payload in messages:
        bus.publish(topic, payload)
    service.flush()

    # 4 processing
    unusable = _unusable_sensors(store)
    (hydro, rain_note), fire = _hydro_from_store(store, unusable), _fire_from_store(store)
    today = fire[fire["date"] == NOW.normalize()].set_index("zone")

    def none_usable(kind: str) -> bool:
        return all(s.id in unusable for s in region.stations.values() if s.kind == kind)

    # 5 intelligence: flood
    stage_known = "RIVER-1" not in unusable
    stage_now = float(hydro["stage_m"].ffill(limit=6).iloc[-1]) if stage_known else np.nan
    # A forecast needs the river level and at least one of the rain gauges.
    flood_known = stage_known and not none_usable("rain")
    if not flood_known:
        rain_note = None  # no forecast, so nothing was estimated
    forecasts = []
    for lead in models["flood"].leads if flood_known else ():
        mid = float(models["flood"].predict(hydro, lead)[-1])
        low, high = (float(v[-1]) for v in models["flood"].predict_interval(hydro, lead))
        actual = float(hydro_true["stage_true"].loc[NOW + pd.Timedelta(hours=lead)])
        forecasts.append({"lead_h": lead, "p10": min(low, mid), "mid": mid, "p90": max(high, mid),
                          "simulated_outcome": actual})
    # The present level counts too: behind the crest it is higher than any forecast.
    likely_stage = max([stage_now, *(f["mid"] for f in forecasts)])
    high_stage = max([stage_now, *(f["p90"] for f in forecasts)])
    flood_likely = inundation(region.hand, region.river, likely_stage, BANKFULL_M)
    flood_possible = inundation(region.hand, region.river, high_stage, BANKFULL_M)
    flood_now = inundation(region.hand, region.river, stage_now, BANKFULL_M)

    # 5 intelligence: wildfire
    fire_known = not none_usable("weather")
    ignition_p = models["fire"].predict(today.reset_index()) if fire_known else ()
    hotspots = [FIRE_AT]
    if hotspots_csv:
        table = load_csv(hotspots_csv, "firms_hotspots")
        x, y = to_xy(table["longitude"], table["latitude"], region.grid)
        size = region.grid.size_km
        hotspots = [(a, b) for a, b in zip(x, y) if 0 <= a < size and 0 <= b < size]
    ignition = np.zeros_like(region.river)
    for x, y in hotspots:
        ignition[region.cell(x, y)] = True
    wind = float(today.loc["Z02", "wind_kmh"]) if fire_known else np.nan
    burn_p = _burn_probability(region, ignition, wind, seed)
    wind_note = None if fire_known else (
        f"Cautious assumption: {CAUTIOUS_WIND_KMH:.0f} km/h wind in any direction, because no weather "
        "station reports.")

    # 5 intelligence: earthquake
    estimate = early_warning(_picks_from_store(store), STATIONS_XY, models["magnitude"])

    # 1 and 4 again: a satellite pass after the event, used only to verify the forecast
    later = float(hydro_true["stage_true"].loc[NOW + pd.Timedelta(hours=PASS_HOURS)])
    wet_truth = inundation(region.hand, region.river, later, BANKFULL_M)
    true_wind = float(fire_true.loc[fire_true["zone"] == "Z02", "wind_kmh"].iloc[-1])
    burn_truth = simulate_spread(region.fuel, region.dem, ignition, true_wind, WIND_TO_DEG,
                                 PASS_HOURS, members=1, seed=seed + 9)[0]
    pre = simulate_tile(region, seed=seed + 1)
    post = simulate_tile(region, wet_truth, burn_truth, seed=seed + 2)
    wet_seen = flood_extent(post, region.river, None)
    burn_seen = burned_area(pre, post, water=region.river | wet_seen)
    seen = np.isfinite(post["green"]) & np.isfinite(pre["green"])

    # 6 decision
    levels = [(f["p10"], f["mid"], f["p90"]) for f in forecasts]
    levels += [(stage_now,) * 3] if stage_known else []
    risks = []
    for t in region.towns:
        near = region.disc(t.x, t.y, 0.75)
        ground = float(np.quantile(region.hand[near], 0.2))
        flood_p = max([exceedance_probability(*level, BANKFULL_M + ground) for level in levels],
                      default=np.nan)
        if not flood_known and level_from_probability(flood_p) == 0:
            flood_p = np.nan  # dry now, but nobody can say for how long
        fire_p = float(burn_p[near].max())
        if not fire_known and level_from_probability(fire_p) == 0:
            fire_p = np.nan  # a new fire may start, and nobody can say how likely that is
        probs = {"flood": flood_p, "wildfire": fire_p, "earthquake": 0.0}
        notes = {
            "flood": f"{flood_p:.0%} chance of water in low parts of town within 12 h."
            if np.isfinite(flood_p) else "No usable river or rain readings: flood risk unknown.",
            "wildfire": f"{fire_p:.0%} chance of fire at the edge of town within {FIRE_HOURS} h."
            if np.isfinite(fire_p) else "No usable weather readings: wildfire risk unknown.",
            "earthquake": "No event detected. Silent seismometers would look the same.",
        }
        if rain_note:
            notes["flood"] += f" {rain_note}"
        if wind_note and np.isfinite(fire_p):
            notes["wildfire"] += f" {wind_note}"
        if estimate:
            r = float(np.sqrt((t.x - estimate.x) ** 2 + (t.y - estimate.y) ** 2 + estimate.depth**2))
            shaking = expected_intensity(estimate.magnitude, r)
            lead = s_wave_lead(estimate.x, estimate.y, estimate.depth, estimate.origin,
                               estimate.alert_time, t.x, t.y)
            # chance of intensity 6 or more, with a one-unit spread on the estimate
            probs["earthquake"] = exceedance_probability(
                shaking - 1.28, shaking, shaking + 1.28, 6.0)
            when = f"{lead:.0f} s after the alert" if lead > 0 else "before the alert (blind zone)"
            notes["earthquake"] = f"Intensity about {shaking:.1f}; S wave arrives {when}."
        risks.append(TownRisk(t.id, probs, notes, {"flood": 1} if rain_note else {}))

    fire_zone = burn_p >= 0.1
    # Without a forecast no bridge can be called safe.
    depth = max(high_stage - BANKFULL_M, 0.0) if flood_known else np.inf
    depth_now = max(stage_now - BANKFULL_M, 0.0) if stage_known else np.inf
    leave = [(places[r.town], r.score) for r in risks
             if max(r.hazard_levels["flood"], r.hazard_levels["wildfire"]) >= 2]
    routes = plan_evacuation(region, leave, flood_possible, fire_zone, depth,
                             now=(flood_now, ignition, depth_now), fire_is_assumed=not fire_known)
    population = {t.id: t.population for t in region.towns}
    resources = plan_resources(risks, population)
    polygons = {"flood": _hull(flood_likely, region), "wildfire": _hull(fire_zone, region)}
    alerts = _alerts(region, risks, polygons, seed, routes)
    for a in alerts:
        xml = to_xml(a)
        if problems := check(xml):
            raise ValueError(f"invalid CAP message: {problems}")
        store.save_alert(a.identifier, a.sent.isoformat(), a.hazard, a.level, a.headline, xml)
        (out / "cap" / f"{a.identifier}.xml").write_text(xml, "utf-8")

    # 7 presentation: files read by the API
    xs = np.linspace(0, region.grid.size_km, 129)
    in_use = {frozenset(leg) for r in routes for leg in zip(r.path, r.path[1:])}
    roads, closed = [], 0
    for road in region.roads:
        a, b = places[road.a], places[road.b]
        reason = blocked_reason(region, road, flood_possible, fire_zone, depth)
        early = reason is not None and frozenset((road.a, road.b)) in in_use
        closed += reason is not None and not early
        roads.append(geojson.line([(a.x, a.y), (b.x, b.y)], {
            "from": a.name, "to": b.name, "bridge": road.bridge_deck_m is not None,
            "blocked": reason, "usable_before_impact": early}))
    layers = {
        "river": [geojson.line(zip(xs, river_y(xs)), {"name": "River"})],
        "roads": roads,
        "flood_forecast": [
            geojson.mask(flood_possible, {"kind": "possible", "stage_m": round(high_stage, 2)}),
            geojson.mask(flood_likely, {"kind": "likely", "stage_m": round(likely_stage, 2)})]
        if stage_known else [],
        "flood_observed": [geojson.mask(wet_seen, {"method": "NDWI, Otsu threshold"})],
        "fire_spread": [geojson.mask(burn_p >= p, {
            "min_probability": p, **({"note": wind_note} if wind_note else {})}) for p in (0.1, 0.5)],
        "burned_observed": [geojson.mask(burn_seen, {"method": "dNBR >= 0.27"})],
        "epicentre": [geojson.point(estimate.x, estimate.y, {
            "magnitude": round(estimate.magnitude, 1), "depth_km": estimate.depth})]
        if estimate else [],
        "catalogue": [],
    }
    if quakes_csv:
        table = load_csv(quakes_csv, "usgs_quakes")
        table = table.dropna(subset=["longitude", "latitude", "mag"])
        x, y = to_xy(table["longitude"], table["latitude"], region.grid)
        layers["catalogue"] = [
            geojson.point(a, b, {"magnitude": float(m), "time": str(t)})
            for a, b, m, t in zip(x, y, table["mag"], table["time"])]
    for name, features in layers.items():
        geojson.write(out / "layers" / f"{name}.geojson", features)

    state = {
        "exercise": True, "seed": seed, "now": NOW.isoformat(),
        "quick_models": bool(models["meta"]["quick"]),
        "ingestion": {"messages": len(messages), "counts": service.counts,
                      "stored": store.count()},
        "sensors_without_data": unusable,
        "flood": {"bankfull_m": BANKFULL_M, "stage_now_m": stage_now if stage_known else None,
                  "forecasts": forecasts, "rain_note": rain_note,
                  "outcome": [[t.timestamp(), round(float(v), 2)] for t, v in
                              hydro_true["stage_true"].loc[NOW:].items()]},
        "wildfire": {
            "hours": FIRE_HOURS, "wind_kmh": wind if fire_known else None,
            "wind_to_deg": WIND_TO_DEG if fire_known else None, "wind_note": wind_note,
            "mean_burned_km2": round(float(burn_p.sum()) * region.grid.cell_km**2, 1)
            if fire_known else None,
            "zones": [{"zone": z, "fwi": round(float(r.fwi), 1), "class": danger_class(r.fwi),
                       "ignition_probability": round(float(p), 3)}
                      for (z, r), p in zip(today.iterrows(), ignition_p)]},
        "earthquake": None if estimate is None else {
            "magnitude": round(estimate.magnitude, 2), "x_km": estimate.x, "y_km": estimate.y,
            "depth_km": estimate.depth, "stations": estimate.n_stations,
            "alert_delay_s": round(estimate.alert_time - quake.origin_s, 1),
            "blind_radius_km": round(blind_radius(estimate), 1),
            "true_magnitude": quake.magnitude,
            "epicentre_error_km": round(float(np.hypot(estimate.x - quake.x,
                                                       estimate.y - quake.y)), 1)},
        "verification": {
            "hours_after": PASS_HOURS,
            "map_iou": {"flood": round(iou(wet_truth, wet_seen, seen), 3),
                        "burned": round(iou(burn_truth & ~wet_truth, burn_seen, seen), 3)},
            "forecast_iou": {"flood_likely": round(iou(wet_seen, flood_likely, seen), 3),
                             "flood_possible": round(iou(wet_seen, flood_possible, seen), 3)}
            if flood_known else None},
        "towns": [{**r.as_dict(), "name": places[r.town].name,
                   "population": places[r.town].population} for r in risks],
        "routes": [r.as_dict() for r in routes],
        "roads_closed": closed,
        "resources": resources,
        "alerts": len(alerts),
    }
    (out / "state.json").write_text(json.dumps(state, indent=2, allow_nan=False), "utf-8")
    return state


def format_state(state: dict) -> str:
    """Short text summary for the terminal."""
    names = {t["town"]: t["name"] for t in state["towns"]}
    ing = state["ingestion"]
    river = state["flood"]["stage_now_m"]
    lines = [f"EXERCISE at {state['now']} (simulated data, seed {state['seed']})",
             f"ingestion: {ing['messages']} messages, {ing['stored']} stored, "
             f"rejected {({k: v for k, v in ing['counts'].items() if k != 'accepted'})}",
             f"river now {'unknown' if river is None else f'{river:.2f} m'}, "
             f"bankfull {state['flood']['bankfull_m']:.1f} m"]
    if state["sensors_without_data"]:
        lines.append("no usable data from: " + ", ".join(
            f"{s} {why}" for s, why in state["sensors_without_data"].items()))
    if state["flood"]["rain_note"]:
        lines.append(f"  {state['flood']['rain_note']} No town below Advisory.")
    if not state["flood"]["forecasts"]:
        lines.append("  no forecast: flood risk unknown")
    for f in state["flood"]["forecasts"]:
        lines.append(f"  +{f['lead_h']:>2} h: {f['mid']:.2f} m (80% {f['p10']:.2f}-{f['p90']:.2f}), "
                     f"simulated outcome {f['simulated_outcome']:.2f} m")
    w = state["wildfire"]
    if w["zones"]:
        worst = max(w["zones"], key=lambda z: z["fwi"])
        lines.append(f"wildfire: highest FWI {worst['fwi']} ({worst['class']}) in {worst['zone']}; "
                     f"mean modelled burn {w['mean_burned_km2']} km2 in {w['hours']} h")
    else:
        lines.append("wildfire: no usable weather readings, risk of a new fire unknown")
        lines.append(f"  {w['wind_note']}")
    q = state["earthquake"]
    lines.append("earthquake: no event detected; silent seismometers would look the same"
                 if q is None else
                 f"earthquake: M{q['magnitude']:.1f} estimated (true {q['true_magnitude']}), "
                 f"epicentre off by {q['epicentre_error_km']} km, alert {q['alert_delay_s']} s "
                 "after origin")
    lines.append(f"{'town':<12}{'level':<10}{'flood':>7}{'fire':>7}{'quake':>7}{'score':>7}")
    for t in state["towns"]:
        p = [f"{'?':>7}" if v is None else f"{v:7.2f}" for v in t["probabilities"].values()]
        lines.append(f"{t['name']:<12}{t['level_name']:<10}{''.join(p)}{t['score']:7.2f}")
    for r in state["routes"]:
        early = ", before impact only" if r["starts_in_hazard"] else ""
        doubt = f"; {r['warning']}" if r["warning"] else ""
        goal = (f"{' > '.join(r['path'])} ({r['km']} km, {r['minutes']} min{early}{doubt})" if r["shelter"]
                else "NO ROOM in any shelter it can reach: needs another plan"
                if r["reason"] == "shelters_full" else "NO ROAD ROUTE: needs another plan")
        lines.append(f"evacuate {names[r['town']]}: {goal}")
    for p in state["resources"]:
        lines.append(f"{p['unit']}: " + (", ".join(
            f"{names[t]} {n}" for t, n in p["allocation"].items()) or "none needed"))
    v = state["verification"]
    if v["forecast_iou"]:
        lines.append(f"check against satellite pass +{v['hours_after']} h: flood extent IoU "
                     f"{v['forecast_iou']['flood_likely']:.2f} (likely), "
                     f"{v['forecast_iou']['flood_possible']:.2f} (possible)")
    lines.append(f"{state['alerts']} CAP alerts, {state['roads_closed']} roads closed")
    return "\n".join(lines)
