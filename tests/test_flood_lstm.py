"""Runs only where TensorFlow is installed (the CI job ``lstm``)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from disaster_ai.intelligence.flood_lstm import FloodLSTM  # noqa: E402
from disaster_ai.intelligence.metrics import rmse  # noqa: E402
from disaster_ai.sensing.hydrology import simulate_hydrology  # noqa: E402
from disaster_ai.training import evaluate_lstm  # noqa: E402


@pytest.fixture(scope="module")
def setup():
    frame = simulate_hydrology(8000, 5)
    return frame, FloodLSTM(lead=6, window=24, units=12).fit(frame.iloc[:6000], epochs=4)


def test_shapes_and_missing_windows(setup):
    frame, model = setup
    out = model.predict(frame.iloc[:200])
    assert out.shape == (200,)
    assert np.isnan(out[:23]).all() and np.isfinite(out[23:]).any()


def test_not_worse_than_the_mean(setup):
    """A smoke-level check: a few epochs should beat a constant forecast."""
    frame, model = setup
    test = frame.iloc[6100:]
    observed = test["stage_m"].shift(-6).to_numpy()
    constant = np.full(len(test), frame["stage_m"].iloc[:6000].mean())
    assert rmse(observed, model.predict(test)) < rmse(observed, constant)


def test_predictions_do_not_use_the_future(setup):
    frame, model = setup
    a = frame.iloc[:300].copy()
    b = a.copy()
    b.iloc[200:] = 9.0
    np.testing.assert_allclose(model.predict(a)[:200], model.predict(b)[:200], rtol=1e-4)


def test_scored_like_the_other_methods():
    hydro = simulate_hydrology(8000, 5)
    split = SimpleNamespace(test_start=hydro.index[6400], leads=(3, 6, 12))
    scores = evaluate_lstm(split, hydro, epochs=1)
    assert np.isfinite(scores["rmse_m"]) and {"nse", "warned", "false"} <= scores.keys()


def test_predict_before_fit():
    with pytest.raises(RuntimeError):
        FloodLSTM().predict(simulate_hydrology(100, 1))
