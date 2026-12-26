import json

import pytest

from disaster_ai.cli import main
from disaster_ai.decision.cap import check
from disaster_ai.presentation.api import create_app
from disaster_ai.scenario import LAYERS, format_state, run_scenario


@pytest.fixture(scope="module")
def client(drill):
    return create_app(drill[0]).test_client()


def test_drill_goes_through_every_layer(drill):
    out, state = drill
    counts = state["ingestion"]["counts"]
    assert counts["duplicate"] == 25 and counts["malformed"] == 1 and counts["out_of_range"] == 1
    assert state["ingestion"]["stored"] == counts["accepted"]
    assert len(state["flood"]["forecasts"]) == 3
    assert state["earthquake"]["epicentre_error_km"] < 10
    files = list((out / "cap").glob("*.xml"))
    assert len(files) == state["alerts"] > 0
    assert all(check(f.read_text("utf-8")) == [] for f in files)
    for name in LAYERS:
        assert json.loads((out / "layers" / f"{name}.geojson").read_text())["type"] == "FeatureCollection"
    assert "EXERCISE" in format_state(state)


def test_drill_is_reproducible(drill, models, tmp_path):
    assert run_scenario(models, tmp_path, seed=7) == drill[1]


def test_drill_accepts_external_csv(models, tmp_path):
    fires, quakes = tmp_path / "f.csv", tmp_path / "q.csv"
    fires.write_text("latitude,longitude,acq_date,acq_time,frp\n10,10,2026-08-20,0400,5\n")
    quakes.write_text("time,latitude,longitude,depth,mag\n2026-01-01T00:00Z,45.2,-30.0,9,4.0\n"
                      "2026-01-02T00:00Z,,-30.0,9,5.0\n")  # no latitude: cannot be drawn
    state = run_scenario(models, tmp_path / "run", 7, fires, quakes)
    assert state["wildfire"]["mean_burned_km2"] == 0  # the only hotspot is outside the basin
    layer = json.loads((tmp_path / "run/layers/catalogue.geojson").read_text())
    assert [f["properties"]["magnitude"] for f in layer["features"]] == [4.0]


def test_failed_run_does_not_leave_the_last_result_on_show(models, tmp_path):
    run_scenario(models, tmp_path, seed=7)
    with pytest.raises(AttributeError):
        run_scenario({**models, "magnitude": None}, tmp_path, seed=7)
    with pytest.raises(FileNotFoundError):
        create_app(tmp_path)


def test_pages_and_headers(client):
    page = client.get("/")
    assert page.status_code == 200 and b"EXERCISE" in page.data
    assert "script-src 'self'" in page.headers["Content-Security-Policy"]
    assert client.get("/static/dashboard.js").status_code == 200
    assert client.get("/api/health").json["status"] == "ok"
    assert len(client.get("/api/region").json["elevation"]) == 64
    for name in LAYERS:
        assert client.get(f"/api/layers/{name}").json["type"] == "FeatureCollection"


def test_alert_endpoints(client):
    alerts = client.get("/api/alerts").json["alerts"]
    response = client.get(f"/api/alerts/{alerts[0]['identifier']}.xml")
    assert response.mimetype == "application/cap+xml" and check(response.text) == []


@pytest.mark.parametrize("url, code", [
    ("/api/layers/../state", 404), ("/api/layers/secrets", 404), ("/api/alerts/none.xml", 404),
    ("/api/alerts/..%2Fstate.xml", 404), ("/api/readings?sensor=x&variable=stage_m", 404),
    ("/api/readings?sensor=RIVER-1&variable=temp_c", 400),
    ("/api/readings?sensor=RIVER-1&variable=stage_m&limit=999999", 400),
    ("/api/readings?sensor=RIVER-1&variable=stage_m&limit=abc", 400),
    ("/api/fwi?temp=17&rh=42&wind=25", 400), ("/api/fwi?temp=nan&rh=42&wind=25&rain=0&month=4", 400),
    ("/api/fwi?temp=17&rh=142&wind=25&rain=0&month=4", 400), ("/nothing", 404),
    ("/api/readings?sensor=RIVER-1&variable=stage_m&limit=" + "9" * 400, 400),
    ("/api/fwi?temp=17&rh=42&wind=25&rain=0&month=" + "9" * 400, 400),
    ("/api/fwi?temp=17&rh=42&wind=25&rain=0&month=" + "9" * 5000, 400),
    ("/api/fwi?temp=inf&rh=42&wind=25&rain=0&month=4", 400),
], ids=lambda value: str(value)[:60])
def test_bad_requests_get_json_errors(client, url, code):
    response = client.get(url)
    assert response.status_code == code and "error" in response.json


def test_api_is_read_only(client):
    assert client.post("/api/state").status_code == 405


def test_api_values(client):
    r = client.get("/api/readings?sensor=RIVER-1&variable=stage_m&limit=3").json["readings"]
    assert len(r) == 3 and r[0]["time"] < r[2]["time"]
    fwi = client.get("/api/fwi?temp=17&rh=42&wind=25&rain=0&month=4").json
    assert fwi["fwi"] == 10.1 and fwi["class"] == "moderate"


def test_cli_simulate_and_train_on_csv(tmp_path, capsys):
    data, model = str(tmp_path / "d"), str(tmp_path / "m")
    assert main(["simulate", "--quick", "--out", data]) == 0
    assert main(["train", "--quick", "--data", data, "--models", model]) == 0
    assert main(["evaluate", "--models", model, "--out", str(tmp_path / "r.json")]) == 0
    assert "NSE" in capsys.readouterr().out
    assert json.loads((tmp_path / "r.json").read_text())["meta"]["data_dir"] == data


def test_cli_errors_are_short(tmp_path, capsys):
    assert main(["serve", "--run", str(tmp_path)]) == 1
    assert main(["evaluate", "--models", str(tmp_path)]) == 1
    assert main(["train", "--seed", "-1"]) == 2
    assert "Traceback" not in capsys.readouterr().err
