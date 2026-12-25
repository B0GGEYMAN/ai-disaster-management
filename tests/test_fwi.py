import numpy as np
import pytest

from disaster_ai.intelligence.fwi import fwi_day, fwi_series

# First five days of the worked example distributed with the FWI system
# (Van Wagner & Pickett, 1985): temp, rh, wind, rain, then the six published outputs.
EXAMPLE = [
    (17.0, 42, 25, 0.0, 87.7, 8.5, 19.0, 10.9, 8.5, 10.1),
    (20.0, 21, 25, 2.4, 86.2, 10.4, 23.6, 8.8, 10.4, 9.3),
    (8.5, 40, 17, 0.0, 87.0, 11.8, 26.1, 6.5, 11.7, 7.6),
    (6.5, 25, 6, 0.0, 88.8, 13.2, 28.2, 4.9, 13.1, 6.2),
    (13.0, 34, 24, 0.0, 89.1, 15.4, 31.5, 12.6, 15.3, 14.8),
]


def test_reference_day():
    out = fwi_day(17, 42, 25, 0, 4, ffmc=85, dmc=6, dc=15)
    expected = dict(ffmc=87.692980, dmc=8.5450511, dc=19.014, isi=10.853661, bui=8.4904265,
                    fwi=10.096371)
    for name, value in expected.items():
        assert float(out[name]) == pytest.approx(value, abs=1e-3), name


def test_published_sequence():
    data = np.array(EXAMPLE)
    out = fwi_series(*data[:, :4].T, [4] * len(data))
    for i, name in enumerate(("ffmc", "dmc", "dc", "isi", "bui", "fwi")):
        np.testing.assert_allclose(out[name], data[:, 4 + i], atol=0.1, err_msg=name)


def test_behaviour_and_limits():
    dry = fwi_day(30, 20, 30, 0, 7, 90, 40, 300)
    assert dry["fwi"] > fwi_day(30, 80, 30, 0, 7, 90, 40, 300)["fwi"]
    assert dry["isi"] > fwi_day(30, 20, 5, 0, 7, 90, 40, 300)["isi"]
    wet = fwi_day(30, 20, 30, 40, 7, 90, 40, 300)
    assert wet["ffmc"] < dry["ffmc"] and wet["dmc"] < 40 and wet["dc"] < 300
    extreme = fwi_day([-40, 50], [100, 0], [0, 150], [300, 0], 1, 0, 0, 0)
    assert all(np.isfinite(v).all() and (v >= 0).all() for v in extreme.values())


def test_zones_are_independent():
    rng = np.random.default_rng(0)
    w = [rng.uniform(0, 30, (20, 3)), rng.uniform(10, 100, (20, 3)),
         rng.uniform(0, 40, (20, 3)), rng.uniform(0, 5, (20, 3))]
    together = fwi_series(*w, [6] * 20)["fwi"]
    alone = fwi_series(*(v[:, 1] for v in w), [6] * 20)["fwi"]
    np.testing.assert_allclose(together[:, 1], alone)
