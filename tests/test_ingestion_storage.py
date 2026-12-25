import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from disaster_ai.ingestion.bus import LocalBus, MqttBus, topic_matches
from disaster_ai.ingestion.csv_loader import SchemaError, load_csv
from disaster_ai.ingestion.readings import Reading, Validator
from disaster_ai.ingestion.service import IngestService
from disaster_ai.region import demo_region
from disaster_ai.storage import geojson
from disaster_ai.storage.timeseries import MAX_ROWS, Store

NOW = 1_800_000_000.0


@pytest.mark.parametrize("reading, reason", [
    (Reading("RIVER-1", "stage_m", NOW, 3.2), None),
    (Reading("NOPE", "stage_m", NOW, 3.2), "unknown_sensor"),
    (Reading("RIVER-1", "temp_c", NOW, 3.2), "unexpected_variable"),
    (Reading("RIVER-1", "stage_m", NOW, 99.0), "out_of_range"),
    (Reading("RIVER-1", "stage_m", NOW, float("nan")), "not_finite"),
    (Reading("RIVER-1", "stage_m", NOW + 9999, 3.2), "future_timestamp"),
])
def test_validation(reading, reason):
    assert Validator(demo_region().stations, NOW).reason(reading) == reason


@pytest.mark.parametrize("payload", ["{", "[]", "3", '{"sensor": "x"}',
                                     '{"sensor":"a","variable":"b","time":"x","value":1}',
                                     '{"sensor":"a","variable":"b","time":1,"value":1' + "0" * 400 + "}",
                                     "[" * 200_000],
                         ids=lambda payload: payload[:50])
def test_malformed_messages(payload):
    with pytest.raises(ValueError):
        Reading.from_json(payload)


@pytest.mark.parametrize("pattern, topic, ok", [
    ("sensors/#", "sensors/a/b", True), ("sensors/+/b", "sensors/a/b", True),
    ("sensors/+", "sensors/a/b", False), ("sensors/a/b", "sensors/a", False),
    ("#/a", "x/a", False),
])
def test_topic_wildcards(pattern, topic, ok):
    assert topic_matches(pattern, topic) is ok


def test_bus_to_store(tmp_path):
    store, bus = Store(tmp_path / "t.sqlite"), LocalBus()
    service = IngestService(bus, store, Validator(demo_region().stations, NOW))
    good = [Reading("RIVER-1", "stage_m", NOW - 3600 * i, 2.0 + i) for i in range(5)]
    for r in [*good, good[0], Reading("RIVER-1", "stage_m", NOW, 77.0)]:
        bus.publish(r.topic, r.to_json())
    bus.publish("sensors/x", "garbage")
    service.flush()
    assert service.counts == {"accepted": 5, "duplicate": 1, "out_of_range": 1, "malformed": 1}
    assert [r["value"] for r in store.latest("RIVER-1", "stage_m", 2)] == [3.0, 2.0]
    assert store.series("RIVER-1", "stage_m").index.is_monotonic_increasing


def test_store_bounds_the_query_and_binds_parameters(tmp_path):
    store = Store(tmp_path / "t.sqlite")
    store.insert(Reading("a", "v", float(i), 0.0) for i in range(MAX_ROWS + 10))
    assert len(store.latest("a", "v", 10**9)) == MAX_ROWS
    assert store.latest("a' OR 1=1 --", "v") == []
    store.insert([Reading("a", "v", 0.0, 5.0)])  # an existing key is not overwritten
    assert store.count() == MAX_ROWS + 10


def test_mqtt_adapter_with_a_stand_in_client():
    calls = []
    client = SimpleNamespace(
        on_message=None, subscribe=lambda p, qos: calls.append(("sub", p)),
        publish=lambda t, p, qos: calls.append(("pub", t, p)))
    bus, got = MqttBus(client=client), []
    bus.subscribe("sensors/+/stage_m", lambda t, p: got.append((t, p)))
    bus.publish("sensors/a/stage_m", "hi")
    client.on_message(client, None, SimpleNamespace(topic="sensors/a/stage_m", payload=b"hi"))
    client.on_message(client, None, SimpleNamespace(topic="other", payload=b"no"))
    assert calls == [("sub", "sensors/+/stage_m"), ("pub", "sensors/a/stage_m", "hi")]
    assert got == [("sensors/a/stage_m", "hi")]


def test_mqtt_adapter_subscribes_again_after_a_reconnect():
    """A broker forgets the subscriptions of a clean session when the connection drops."""
    calls = []
    client = SimpleNamespace(subscribe=lambda p, qos: calls.append(p))
    bus = MqttBus(client=client)
    bus.subscribe("sensors/#", lambda t, p: None)
    client.on_connect(client, None, {}, 0, None)  # paho-mqtt 2 callback signature
    assert calls == ["sensors/#", "sensors/#"]


def test_hydro_csv_becomes_a_regular_hourly_series(tmp_path):
    path = tmp_path / "h.csv"
    path.write_text("time,stage_m,rain_a_mm\n2026-01-01T02:00Z,2.0,1\n2026-01-01T00:00Z,1.0,\n")
    frame = load_csv(path, "hydro")
    assert len(frame) == 3 and np.isnan(frame["stage_m"].iloc[1])
    assert frame.index.tz is not None


@pytest.mark.parametrize("text, message", [
    ("time,stage_m\n2026-01-01,1\n", "rain_"),
    ("time,rain_a_mm\n2026-01-01,1\n", "missing column"),
    ("time,stage_m,rain_a_mm\n2026-01-01,99,1\n", "outside"),
    ("time,stage_m,rain_a_mm\n2026-01-01,abc,1\n", "stage_m"),
    ("time,stage_m,rain_a_mm\n2026-01-01,1,1\n2026-01-01,1,1\n", "duplicate"),
    ("time,stage_m,rain_a_mm\n2026-01-01T05:30+05:30,1,1\n2026-01-01T00:00Z,1,1\n", "duplicate"),
    ("time,stage_m,rain_a_mm\n2026-01-01T00:00Z,1,1\n2026-01-01T00:15Z,1,1\n", "hour"),
    ("time,stage_m,rain_a_mm\n1700000000,1,1\n1700003600,1,1\n", "hour"),  # Unix seconds
    ("time,stage_m,rain_a_mm\n2026-01-01,1,1\n,2,1\n", "time: 1 empty"),
    ("time,stage_m,rain_a_mm\n2026-01-01,1,9999\n", "rain_a_mm.*outside"),
    ("time,stage_m,rain_a_mm\n2026-01-01,1,inf\n", "rain_a_mm.*outside"),
    ("time,stage_m,rain_a_mm\n2026-01-01,1,abc\n", "rain_a_mm"),
    ("time,stage_m,rain_a_mm\n2026-01-01,1,1,7\n2026-01-02,2,1,7\n", "more fields"),
])
def test_bad_csv_is_rejected(tmp_path, text, message):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(SchemaError, match=message):
        load_csv(path, "hydro")


def test_comma_at_the_end_of_each_row_does_not_shift_the_columns(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("time,latitude,longitude,depth,mag\n2026-01-01T00:00Z,45.2,-30.1,10,4.5,\n")
    assert load_csv(path, "usgs_quakes")["mag"].tolist() == [4.5]


def test_blank_rows_are_skipped(tmp_path):
    """Spreadsheet programs often leave some at the end of an export."""
    path = tmp_path / "h.csv"
    path.write_text("time,stage_m,rain_a_mm\n2026-01-01T00:00Z,1.0,0\n,,\n2026-01-01T01:00Z,1.1,2\n,,\n")
    frame = load_csv(path, "hydro")
    assert frame["stage_m"].tolist() == [1.0, 1.1] and frame["rain_a_mm"].tolist() == [0, 2]


def test_public_catalogue_layouts(tmp_path):
    usgs = tmp_path / "q.csv"
    usgs.write_text("time,latitude,longitude,depth,mag,magType,place\n"
                    '2026-01-01T00:00:00.000Z,45.2,-30.1,10,4.5,mb,"A, B"\n')
    assert load_csv(usgs, "usgs_quakes")["mag"].tolist() == [4.5]
    firms = tmp_path / "f.csv"
    firms.write_text("latitude,longitude,acq_date,acq_time,confidence,frp\n"
                     "45.1,-29.5,2026-08-20,0415,n,12.5\n45.1,-29.5,2026-08-20,5,n,1\n")
    times = load_csv(firms, "firms_hotspots")["time"]
    assert times.tolist() == [pd.Timestamp("2026-08-20T04:15Z"), pd.Timestamp("2026-08-20T00:05Z")]


def test_geojson_mask_covers_exactly_the_cells():
    mask = np.zeros((128, 128), bool)
    mask[3, 2:5] = mask[3, 9] = mask[7, 0] = True
    feature = geojson.mask(mask, {})
    polygons = feature["geometry"]["coordinates"]
    assert len(polygons) == 3
    assert all(p[0][0] == p[0][-1] and len(p[0]) == 5 for p in polygons)
    json.dumps(geojson.collection([feature]))
