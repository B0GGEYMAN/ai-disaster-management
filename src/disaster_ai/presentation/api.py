"""Flask app over the files written by one drill run. Read-only and local-only."""

import json
import math
import re
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from ..config import FLOOD_LEADS_H, LEVELS
from ..intelligence.fwi import DC0, DMC0, FFMC0, fwi_day
from ..intelligence.wildfire import danger_class
from ..region import FUEL_NAMES, demo_region, to_lonlat
from ..scenario import LAYERS
from ..storage.timeseries import MAX_ROWS, Store

_ALERT_ID = re.compile(r"[A-Za-z0-9-]{1,80}")


def _number(name: str, low: float, high: float, default=None, kind=float):
    """Bounded numeric query parameter, or 400."""
    raw = request.args.get(name)
    if raw is None:
        if default is None:
            abort(400, f"missing parameter: {name}")
        return default
    try:
        value = kind(raw)
    except ValueError:
        abort(400, f"{name} must be a number")
    if not math.isfinite(value) or not low <= value <= high:
        abort(400, f"{name} must be between {low} and {high}")
    return value


def create_app(run_dir: str | Path) -> Flask:
    run = Path(run_dir).resolve()
    if not (run / "state.json").exists():
        raise FileNotFoundError(f"no drill output in {run_dir}; run `python -m disaster_ai run`")
    region, store = demo_region(), Store(run / "drill.sqlite")
    app = Flask(__name__, static_folder="static")

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
            "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.errorhandler(HTTPException)
    def error(exc):
        return jsonify(error=exc.description), exc.code

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "dashboard.html")

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", readings=store.count(), exercise=True)

    @app.get("/api/state")
    def state():
        return jsonify(json.loads((run / "state.json").read_text("utf-8")))

    @app.get("/api/region")
    def basin():
        """Places, stations and a half-resolution terrain raster (row 0 = south)."""
        g = region.grid

        def spot(p, **extra):
            lon, lat = to_lonlat(p.x, p.y, g)
            return {"id": p.id, "lon": float(lon), "lat": float(lat), **extra}

        west, south = to_lonlat(0, 0, g)
        east, north = to_lonlat(g.size_km, g.size_km, g)
        return jsonify(
            bounds=[float(west), float(south), float(east), float(north)], size_km=g.size_km,
            levels=LEVELS, leads_h=FLOOD_LEADS_H, fuels=FUEL_NAMES,
            towns=[spot(p, name=p.name, population=p.population) for p in region.towns],
            shelters=[spot(p, name=p.name, capacity=p.shelter_capacity) for p in region.shelters],
            nodes={p.id: spot(p, name=p.name) for p in region.places.values()},
            stations=[spot(s, kind=s.kind, variables=s.variables)
                      for s in region.stations.values()],
            elevation=region.dem[::2, ::2].round().astype(int).tolist())

    @app.get("/api/layers/<name>")
    def layer(name):
        if name not in LAYERS:
            abort(404, f"unknown layer; choose from {', '.join(LAYERS)}")
        return send_from_directory(run / "layers", f"{name}.geojson",
                                   mimetype="application/geo+json")

    @app.get("/api/readings")
    def readings():
        """?sensor=&variable=&limit= : most recent values, oldest first."""
        sensor, variable = request.args.get("sensor", ""), request.args.get("variable", "")
        station = region.stations.get(sensor)
        if station is None:
            abort(404, "unknown sensor")
        if variable not in station.variables:
            abort(400, f"variable must be one of: {', '.join(station.variables)}")
        limit = _number("limit", 1, MAX_ROWS, 240, int)
        return jsonify(sensor=sensor, variable=variable,
                       readings=store.latest(sensor, variable, limit))

    @app.get("/api/alerts")
    def alerts():
        return jsonify(alerts=store.alerts())

    @app.get("/api/alerts/<identifier>.xml")
    def alert_xml(identifier):
        xml = store.alert_xml(identifier) if _ALERT_ID.fullmatch(identifier) else None
        if xml is None:
            abort(404, "unknown alert")
        return Response(xml, mimetype="application/cap+xml")

    @app.get("/api/fwi")
    def fwi():
        """One day of the FWI system from query parameters."""
        out = fwi_day(
            _number("temp", -50, 60), _number("rh", 0, 100), _number("wind", 0, 200),
            _number("rain", 0, 500), _number("month", 1, 12, kind=int),
            _number("ffmc", 0, 101, FFMC0), _number("dmc", 0, 1000, DMC0),
            _number("dc", 0, 2000, DC0))
        codes = {k: round(float(v), 2) for k, v in out.items()}
        return jsonify({**codes, "class": danger_class(codes["fwi"])})

    return app
