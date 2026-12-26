import json
import sqlite3
import sys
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
DAY = 86400.0


def _validator(now=lambda: NOW):
    return Validator(demo_region().stations, now, max_age_s=45 * DAY)


@pytest.mark.parametrize("reading, reason", [
    (Reading("RIVER-1", "stage_m", NOW, 3.2), None),
    (Reading("NOPE", "stage_m", NOW, 3.2), "unknown_sensor"),
    (Reading("RIVER-1", "temp_c", NOW, 3.2), "unexpected_variable"),
    (Reading("RIVER-1", "stage_m", NOW, 99.0), "out_of_range"),
    (Reading("RIVER-1", "stage_m", NOW, float("nan")), "not_finite"),
    (Reading("RIVER-1", "stage_m", NOW + 9999, 3.2), "future_timestamp"),
    (Reading("RIVER-1", "stage_m", NOW - 45 * DAY, 3.2), None),
    (Reading("RIVER-1", "stage_m", NOW - 45 * DAY - 1, 3.2), "old_timestamp"),
    (Reading("RIVER-1", "stage_m", -1e18, 3.2), "old_timestamp"),
])
def test_validation(reading, reason):
    assert _validator().reason(reading) == reason


@pytest.mark.parametrize("payload", ["{", "[]", "3", '{"sensor": "x"}',
                                     '{"sensor":"a","variable":"b","time":"x","value":1}',
                                     '{"sensor":"a","variable":"b","time":1,"value":1' + "0" * 400 + "}",
                                     '{"sensor":"a","variable":"b","time":1,"value":true}',
                                     '{"sensor":"a","variable":"b","time":true,"value":1}',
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
    service = IngestService(bus, store, _validator())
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


def _live_service(tmp_path, now=lambda: NOW, batch=1):
    """(send, service, store): ingestion behind the MQTT adapter with a stand-in client."""
    client, store = SimpleNamespace(subscribe=lambda p, qos: None), Store(tmp_path / "t.sqlite")
    service = IngestService(MqttBus(client=client), store, _validator(now), batch)

    def send(topic, reading):
        payload = reading.to_json().encode()
        client.on_message(client, None, SimpleNamespace(topic=topic, payload=payload))

    return send, service, store


def test_a_sensor_account_cannot_report_for_another_sensor(tmp_path):
    """The broker limits an account to its topics, so the topic has to match the reading."""
    send, service, store = _live_service(tmp_path)
    real = Reading("RIVER-1", "stage_m", NOW, 5.5)
    send("sensors/RAIN-A/rain_mm", Reading("RIVER-1", "stage_m", NOW, 0.5))  # comes first
    send("sensors/RIVER-1/stage_m", real)
    assert store.latest("RIVER-1", "stage_m") == [{"time": NOW, "value": 5.5}]
    assert service.counts == {"wrong_topic": 1, "accepted": 1}


def test_a_live_service_follows_the_clock(tmp_path):
    clock = [NOW]
    send, service, store = _live_service(tmp_path, now=lambda: clock[0])
    for hour in range(3):
        clock[0] = NOW + 3600 * hour
        send("sensors/RIVER-1/stage_m", Reading("RIVER-1", "stage_m", clock[0], 2.0))
    assert service.counts == {"accepted": 3} and store.count() == 3


def _reading(i):
    return Reading("RIVER-1", "stage_m", NOW - 3600 * i, 2.0)


@pytest.fixture
def broken_store(tmp_path, monkeypatch):
    """(send, service, store, attempts, repair) with batches of 2 and a locked database."""
    send, service, store = _live_service(tmp_path, batch=2)
    insert, attempts = store.insert, []

    def locked(readings):
        attempts.append(len(readings))
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "insert", locked)
    return (lambda i: send("sensors/RIVER-1/stage_m", _reading(i)), service, store, attempts,
            lambda: monkeypatch.setattr(store, "insert", insert))


def test_a_locked_database_does_not_end_the_service(broken_store, caplog):
    """paho ends its thread when an exception leaves the callback."""
    send, service, store, attempts, repair = broken_store
    for i in range(5):
        send(i)
    assert attempts == [2, 4]  # once for each new batch, not once for each message
    assert "database is locked" in caplog.text and store.count() == 0
    repair()
    send(5)
    assert store.count() == 6  # nothing is lost


def test_waiting_readings_do_not_fill_the_memory(broken_store, monkeypatch, caplog):
    monkeypatch.setattr(IngestService, "MAX_WAITING", 6)
    send, service, store, _, repair = broken_store
    for i in range(20):
        send(i)
    assert "2 oldest dropped" in caplog.text
    repair()
    send(20), send(21)
    times = [r["time"] for r in store.latest("RIVER-1", "stage_m")]
    assert times == sorted(_reading(i).time for i in range(14, 22))  # the newest arrivals


def test_a_last_flush_reports_a_failure(broken_store):
    send, service, *_ = broken_store
    send(0)
    with pytest.raises(sqlite3.Error):
        service.flush()


@pytest.fixture
def paho(monkeypatch):
    """Stand-in for the paho-mqtt package, which records what is called on its client."""
    calls = []

    class Client:
        def __init__(self, version):
            pass

        def __getattr__(self, name):
            return lambda *args, **options: calls.append((name, *args, *options.values()))

    module = SimpleNamespace(Client=Client, CallbackAPIVersion=SimpleNamespace(VERSION2=2))
    monkeypatch.setitem(sys.modules, "paho", SimpleNamespace(mqtt=SimpleNamespace(client=module)))
    monkeypatch.setitem(sys.modules, "paho.mqtt", SimpleNamespace(client=module))
    monkeypatch.setitem(sys.modules, "paho.mqtt.client", module)
    return calls


def test_mqtt_login_and_encryption_are_set_before_connecting(paho):
    MqttBus("broker.example", username="collector", password="test-only", ca_file="ca.pem")
    assert paho == [("tls_set", "ca.pem"), ("username_pw_set", "collector", "test-only"),
                    ("connect", "broker.example", 8883), ("loop_start",)]


def test_mqtt_on_this_computer_needs_no_encryption(paho):
    MqttBus()
    assert paho == [("connect", "127.0.0.1", 1883), ("loop_start",)]


@pytest.mark.parametrize("host", ["broker.example", "192.168.1.5", "localhost.example"])
def test_mqtt_refuses_a_remote_broker_without_encryption(paho, host):
    with pytest.raises(ValueError, match="ca_file"):
        MqttBus(host, username="collector", password="test-only")
    assert paho == []


def test_a_refused_login_is_reported(caplog):
    client = SimpleNamespace(subscribe=lambda p, qos: None)
    MqttBus(client=client)
    client.on_connect(client, None, {}, 0, None)
    assert caplog.text == ""
    client.on_connect(client, None, {}, 135, None)  # 135 is "not authorized" in MQTT 5
    assert "135" in caplog.text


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
