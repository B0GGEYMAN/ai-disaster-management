import numpy as np
import pandas as pd
import pytest

from disaster_ai.config import BANKFULL_M
from disaster_ai.intelligence.flood import inundation
from disaster_ai.intelligence.metrics import iou
from disaster_ai.intelligence.wildfire import IgnitionModel
from disaster_ai.processing import indices
from disaster_ai.processing.features import fire_features, flood_features
from disaster_ai.processing.gapfill import fill_causal, fill_offline
from disaster_ai.region import demo_region, to_lonlat, to_xy
from disaster_ai.sensing.hydrology import linear_reservoir, runoff, simulate_hydrology
from disaster_ai.sensing.satellite import simulate_tile
from disaster_ai.sensing.weather import simulate_fire_weather


def test_linear_reservoir_conserves_water_and_delays_the_peak():
    pulse = np.zeros(400)
    pulse[5] = 10
    out = linear_reservoir(linear_reservoir(pulse, 5), 5)
    assert out.sum() == pytest.approx(10, rel=1e-6)
    assert np.argmax(out) > 5


def test_wet_soil_gives_more_runoff():
    rain = np.r_[np.full(10, 5.0), np.zeros(20)]
    dry, wet = (runoff(rain, np.zeros(30), w)[0].sum() for w in (0.2, 0.9))
    assert wet > 2 * dry and wet <= rain.sum()


def test_simulators_are_seeded():
    a, b, c = (simulate_hydrology(500, s) for s in (1, 1, 2))
    pd.testing.assert_frame_equal(a, b)
    assert not a["stage_m"].equals(c["stage_m"])
    pd.testing.assert_frame_equal(simulate_fire_weather(40, 1), simulate_fire_weather(40, 1))


def test_flood_features_ignore_the_future():
    frame = simulate_hydrology(1500, 3)
    changed = frame.copy()
    changed.iloc[1000:] = 25.0
    pd.testing.assert_frame_equal(flood_features(frame).iloc[:1000],
                                  flood_features(changed).iloc[:1000])


def test_fire_features_ignore_the_future():
    frame = simulate_fire_weather(60, 3)
    cut = frame["date"].unique()[40]
    changed = frame.copy()
    changed.loc[changed["date"] >= cut, ["temp_c", "wind_kmh"]] = 40.0
    a, b = fire_features(frame), fire_features(changed)
    pd.testing.assert_frame_equal(a[a["date"] < cut], b[b["date"] < cut])


def test_silent_station_takes_the_same_day_mean_of_the_others():
    frame = simulate_fire_weather(30, 3)
    days = frame["date"].unique()
    gap = (frame["zone"] == "Z11") & (frame["date"] >= days[10])
    others = frame[~gap].groupby("date")["rain_mm"].mean()
    broken = frame.copy()
    broken["rain_mm"] = broken["rain_mm"].mask(gap)
    out = fire_features(broken)
    filled = out[(out["zone"] == "Z11") & (out["date"] >= days[10])].set_index("date")["rain_mm"]
    np.testing.assert_allclose(filled, others[filled.index])
    assert out.notna().all().all()


def test_fire_codes_start_when_all_four_values_have_been_reported():
    """Nothing can be filled in before that, and an unknown start would spoil every later day."""
    frame = simulate_fire_weather(30, 3)
    days = frame["date"].unique()
    frame.loc[frame["date"] == days[0], ["temp_c", "rh_pct", "wind_kmh", "rain_mm"]] = np.nan
    frame.loc[frame["date"] == days[1], "wind_kmh"] = np.nan
    out = fire_features(frame)
    assert out["date"].min() == days[2] and len(out) == 28 * 16
    assert out.notna().all().all()
    frame["wind_kmh"] = np.nan
    assert len(fire_features(frame)) == 0


def test_ignition_model_accepts_empty_weather_cells():
    frame = simulate_fire_weather(400, 3)
    for i, col in enumerate(("temp_c", "rh_pct", "wind_kmh", "rain_mm")):
        frame.loc[100 + i :: 97, col] = np.nan
    model = IgnitionModel().fit(frame)
    assert np.isfinite(model.predict(fire_features(frame))).all()


def test_gap_filling():
    t = pd.date_range("2026-01-01", periods=12, freq="h")
    f = pd.DataFrame({"v": [0, np.nan, 2, np.nan, np.nan, np.nan, np.nan, 7, 8, 9, 10, np.nan]}, t)
    causal = fill_causal(f, limit=2)["v"]
    assert causal.iloc[1] == 0 and causal.iloc[4] == 2 and np.isnan(causal.iloc[5])
    offline = fill_offline(f, limit=2)["v"]
    assert offline.iloc[1] == 1 and offline.iloc[3:7].isna().all() and np.isnan(offline.iloc[11])


def test_index_formulas():
    tile = {"green": np.array([0.2, 0.0]), "red": np.array([0.1, 0.0]),
            "nir": np.array([0.3, 0.0]), "swir": np.array([0.1, 0.0])}
    assert indices.ndvi(tile)[0] == pytest.approx(0.5)
    assert indices.ndwi(tile)[0] == pytest.approx(-0.2)
    assert indices.nbr(tile)[0] == pytest.approx(0.5)
    assert np.isnan(indices.ndvi(tile)[1])


def test_flood_extent_on_a_tile():
    region = demo_region()
    truth = inundation(region.hand, region.river, 7.0, BANKFULL_M)
    tile = simulate_tile(region, truth, seed=5)
    seen = np.isfinite(tile["green"])
    found = indices.flood_extent(tile, region.river, None)
    assert iou(truth, found, seen) > 0.6
    assert not found[~seen].any()  # cloud is never reported as water
    dry = indices.flood_extent(simulate_tile(region, seed=5), region.river, None)
    assert dry.sum() < 20


def test_inundation_grows_with_stage():
    r = demo_region()
    areas = [inundation(r.hand, r.river, s, BANKFULL_M).sum() for s in (3.0, 5.0, 7.0, 9.0)]
    assert areas[0] == 0 and areas == sorted(areas) and areas[-1] > areas[1]


def test_inundation_needs_a_connection_to_the_river():
    hand = np.array([[0.0, 1.0, 9.0, 1.0]])
    river = np.array([[True, False, False, False]])
    assert inundation(hand, river, 6.0, 4.0).tolist() == [[False, True, False, False]]


def test_projection_round_trip():
    x, y = to_xy(*to_lonlat(12.5, 40.0))
    assert (x, y) == (pytest.approx(12.5), pytest.approx(40.0))
