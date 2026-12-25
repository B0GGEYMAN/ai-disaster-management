import numpy as np
import pandas as pd
import pytest

from disaster_ai.config import VP_KMS
from disaster_ai.intelligence import earthquake as eq
from disaster_ai.intelligence import metrics
from disaster_ai.intelligence.flood import FloodForecaster, exceedance_probability, time_split
from disaster_ai.intelligence.spread import simulate_spread
from disaster_ai.intelligence.wildfire import IgnitionModel
from disaster_ai.region import FOREST, WATER
from disaster_ai.sensing.hydrology import simulate_hydrology
from disaster_ai.sensing.seismic import FS, STATIONS_XY, Quake, simulate_waveforms
from disaster_ai.sensing.weather import simulate_fire_weather


def test_scores_on_known_values():
    obs = np.array([1.0, 2.0, 3.0, 4.0])
    assert metrics.nse(obs, obs) == 1 and metrics.nse(obs, np.full(4, 2.5)) == 0
    assert metrics.rmse(obs, obs + 2) == pytest.approx(2)
    table = metrics.contingency([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert (table["hits"], table["misses"], table["false_alarms"]) == (2, 1, 1)
    assert table["far"] == pytest.approx(1 / 3) and table["csi"] == 0.5
    assert metrics.brier([1, 0], [0.5, 0.5]) == 0.25
    assert metrics.iou([1, 1, 0], [0, 1, 1]) == pytest.approx(1 / 3)


def test_flood_event_scores():
    stage = np.full(300, 1.0)
    stage[100:120] = 5.0
    stage[200:220] = 5.0
    forecast = np.full(300, 1.0)
    forecast[95:101] = 5.0  # warns 5 h ahead of the first event
    forecast[260:264] = 5.0  # false alarm
    s = metrics.flood_event_scores(stage, forecast, 4.0, lead=6)
    assert (s["events"], s["warned"], s["episodes"], s["false"]) == (2, 1, 2, 1)
    assert s["median_warning_h"] == 5
    persistence = metrics.flood_event_scores(stage, stage, 4.0, lead=6)
    assert persistence["warned"] == 0


def test_time_split_is_ordered_and_purged():
    a, b, c = time_split(1000, 50)
    assert (a.stop, b.start, b.stop, c.start, c.stop) == (600, 650, 800, 850, 1000)


def test_training_says_when_the_record_is_too_short():
    with pytest.raises(ValueError, match="1700 hourly rows are too few"):
        FloodForecaster().fit(simulate_hydrology(1700, 1))
    with pytest.raises(ValueError, match="60 days of fire weather are too few"):
        IgnitionModel().fit(simulate_fire_weather(60, 1))


def test_flood_model(models, report):
    flood = report["flood"]
    assert pd.Timestamp(flood["test_start"]) == models["flood"].test_start
    for lead, row in flood["leads"].items():
        chosen, base = row["methods"][row["chosen"]], row["methods"]["persistence"]
        assert chosen["rmse_m"] < base["rmse_m"], lead
        assert 0.5 < row["interval_80_coverage"] <= 1
    assert flood["leads"]["3"]["methods"]["gbm_shallow"]["nse"] > \
        flood["leads"]["12"]["methods"]["gbm_shallow"]["nse"]


def test_exceedance_probability():
    assert exceedance_probability(4, 5, 7, 5) == pytest.approx(0.5)
    assert exceedance_probability(4, 5, 7, 7) == pytest.approx(0.1, abs=1e-3)
    assert exceedance_probability(4, 5, 7, 4) == pytest.approx(0.9, abs=1e-3)


def test_fire_model_beats_climatology_but_is_not_perfect(report):
    methods = report["wildfire"]["methods"]
    for name in ("logistic", "gbm"):
        assert methods["climatology"]["pr_auc"] < methods[name]["pr_auc"] < 0.8


def test_fire_spreads_downwind_and_not_through_water():
    fuel, dem = np.full((61, 61), FOREST), np.zeros((61, 61))
    start = np.zeros((61, 61), bool)
    start[30, 30] = True
    burned = simulate_spread(fuel, dem, start, 40, 90, 8, members=30).mean(axis=0)
    assert burned[:, 31:].sum() > 2 * burned[:, :30].sum()  # blowing towards the east
    fuel[:, 33:35] = WATER
    assert simulate_spread(fuel, dem, start, 40, 90, 24, members=10)[:, :, 33:].sum() == 0


def test_fire_prefers_uphill():
    fuel = np.full((61, 61), FOREST)
    dem = np.repeat(np.arange(61)[:, None] * 80.0, 61, axis=1)
    start = np.zeros((61, 61), bool)
    start[30, 30] = True
    burned = simulate_spread(fuel, dem, start, 0, 0, 10, members=40).mean(axis=0)
    assert burned[31:].sum() > burned[:30].sum()


def test_sta_lta_is_causal_and_finds_a_step():
    rng = np.random.default_rng(0)
    trace = rng.standard_normal(3000)
    trace[2000:] *= 20
    ratio = eq.sta_lta(trace, FS)
    assert ratio[:2000].max() < 6 < ratio[2000:2030].max()
    np.testing.assert_array_equal(eq.sta_lta(trace[:1500], FS), ratio[:1500])
    pick = eq.pick_trace(trace, FS)[0]
    assert pick.time == pytest.approx(40, abs=0.1) and pick.trigger >= pick.time


def _picks(x, y, depth, origin):
    r = np.sqrt((STATIONS_XY[:, 0] - x) ** 2 + (STATIONS_XY[:, 1] - y) ** 2 + depth**2)
    return [eq.Pick(i, origin + d / VP_KMS, origin + d / VP_KMS, 9, (1, 1, 1))
            for i, d in enumerate(r)]


def test_location_survives_a_stray_pick():
    picks = _picks(-5, 30, 11, 10)
    picks[3] = eq.Pick(3, picks[3].time + 6, 0, 9, (1, 1, 1))
    loc = eq.locate(picks, STATIONS_XY)
    assert np.hypot(loc.x + 5, loc.y - 30) < 2 and loc.origin == pytest.approx(10, abs=0.4)
    assert 3 not in loc.used
    assert eq.locate(picks[:3], STATIONS_XY) is None


def test_one_faulty_station_cannot_raise_an_alarm(models):
    """Four picks that agree must come from four stations."""
    repeats = [eq.Pick(2, 10 + i / 10, 10.2 + i / 10, 9, (500, 500, 500)) for i in range(20)]
    assert eq.early_warning(repeats, STATIONS_XY, models["magnitude"]) is None
    real = [p for p in _picks(-5, 30, 11, 10) if p.station != 2]
    est = eq.early_warning(real + repeats, STATIONS_XY, models["magnitude"])
    assert np.hypot(est.x + 5, est.y - 30) < 2 and est.n_stations == 4


def test_magnitude_relation_recovers_known_coefficients():
    rng = np.random.default_rng(1)
    rows = [(w, -0.5 + 0.8 * m - 1.4 * np.log10(r), m, r)
            for w in (1, 2, 3) for m, r in zip(rng.uniform(3, 7, 50), rng.uniform(10, 90, 50))]
    model = eq.MagnitudeModel.fit(rows)
    assert model.coef[2] == pytest.approx((-0.5, 0.8, 1.4))
    assert model.station_magnitude(10 ** (-0.5 + 4.0 - 1.4 * 1.5), 10**1.5, 2) == pytest.approx(5)


def test_p_window_ends_before_the_s_wave():
    assert eq.usable_window(5) is None
    assert eq.usable_window(9) == 1 and eq.usable_window(100) == 3
    assert eq.usable_window(100, elapsed_s=2.4) == 2


def test_early_warning_uses_only_past_picks(models):
    traces, _, _ = simulate_waveforms(Quake(-8, 30, 9, 5.8, 15), seed=3, spike_rate=0)
    picks = [p for k, t in enumerate(traces) for p in eq.pick_trace(t, FS, k)]
    est = eq.early_warning(picks, STATIONS_XY, models["magnitude"])
    assert np.hypot(est.x + 8, est.y - 30) < 5 and abs(est.magnitude - 5.8) < 1
    past = [p for p in picks if p.trigger <= est.alert_time]
    assert eq.early_warning(past, STATIONS_XY, models["magnitude"]) == est
    far = eq.s_wave_lead(est.x, est.y, est.depth, est.origin, est.alert_time, 60, 30)
    near = eq.s_wave_lead(est.x, est.y, est.depth, est.origin, est.alert_time, -8, 30)
    assert near < 0 < far


def test_no_quake_alert_from_noise(report):
    assert report["earthquake"]["false_alerts_in_noise"] == 0
    assert report["earthquake"]["detection_rate"] > 0.5
