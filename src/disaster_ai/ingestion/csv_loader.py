"""CSV loaders with explicit schemas, so recorded data can replace the simulators.

These read files you supply. Nothing here downloads data or talks to an agency.
"""

import warnings
from pathlib import Path

import pandas as pd

from .readings import VARIABLES

# name: {column: (kind, min, max)}; kind is "time", "number" or "text"
SCHEMAS = {
    # hourly gauge record; add one or more rain_<name>_mm columns
    "hydro": {"time": ("time",), "stage_m": ("number", -2, 30)},
    # daily noon weather per zone, with ignition labels (0/1)
    "fire_weather": {
        "date": ("time",), "zone": ("text",), "temp_c": ("number", -60, 60),
        "rh_pct": ("number", 0, 100), "wind_kmh": ("number", 0, 300),
        "rain_mm": ("number", 0, 1000), "wildland": ("number", 0, 1),
        "dist_town_km": ("number", 0, 1000), "ignition": ("number", 0, 1),
    },
    # column names used by USGS earthquake catalogue CSV exports
    "usgs_quakes": {
        "time": ("time",), "latitude": ("number", -90, 90), "longitude": ("number", -180, 180),
        "depth": ("number", -10, 800), "mag": ("number", -2, 10),
    },
    # column names used by NASA FIRMS active-fire CSV exports
    "firms_hotspots": {
        "latitude": ("number", -90, 90), "longitude": ("number", -180, 180),
        "acq_date": ("text",), "acq_time": ("text",), "frp": ("number", 0, 1e5),
    },
}


class SchemaError(ValueError):
    """The file does not match the documented schema."""


def load_csv(path: str | Path, schema: str) -> pd.DataFrame:
    """Read and check a CSV. Missing columns, bad types and bad ranges raise SchemaError.

    Empty numeric cells become NaN; extra columns are kept; blank rows are skipped.
    """
    spec = SCHEMAS[schema]
    text = {c: str for c, rule in spec.items() if rule[0] == "text"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            # index_col=False: otherwise a comma at the end of each row shifts every column
            frame = pd.read_csv(path, dtype=text, index_col=False).dropna(how="all")
    except pd.errors.ParserWarning as exc:
        raise SchemaError(f"{path}: rows have more fields than the header") from exc
    if schema == "hydro":  # any number of rain gauges, with the limits used for live readings
        rain = [c for c in frame if c.startswith("rain_") and c.endswith("_mm")]
        if not rain:
            raise SchemaError(f"{path}: needs at least one rain_<name>_mm column")
        spec = {**spec, **{c: ("number", *VARIABLES["rain_mm"][1:]) for c in rain}}
    missing = [c for c in spec if c not in frame]
    if missing:
        raise SchemaError(f"{path}: missing column(s) {', '.join(missing)}")
    for col, (kind, *limits) in spec.items():
        try:
            if kind == "time":
                frame[col] = pd.to_datetime(frame[col], utc=True)
            elif kind == "number":
                frame[col] = pd.to_numeric(frame[col])
        except (ValueError, TypeError) as exc:
            raise SchemaError(f"{path}: column {col}: {exc}") from exc
        if kind == "time" and frame[col].isna().any():
            raise SchemaError(f"{path}: column {col}: {int(frame[col].isna().sum())} empty value(s)")
        if limits:
            bad = (frame[col] < limits[0]) | (frame[col] > limits[1])
            if bad.any():
                raise SchemaError(f"{path}: column {col}: {int(bad.sum())} value(s) outside "
                                  f"{limits[0]}..{limits[1]}")
    if schema == "hydro":
        return _hydro_index(frame, path)
    if schema == "fire_weather" and frame.duplicated(["date", "zone"]).any():
        raise SchemaError(f"{path}: duplicate (date, zone) rows")
    if schema == "firms_hotspots":
        clock = frame["acq_time"].str.zfill(4)
        frame["time"] = pd.to_datetime(frame["acq_date"] + " " + clock,
                                       format="%Y-%m-%d %H%M", utc=True)
    return frame


def _hydro_index(frame: pd.DataFrame, path) -> pd.DataFrame:
    if frame["time"].duplicated().any():
        raise SchemaError(f"{path}: duplicate timestamps")
    if ((frame["time"] - frame["time"].min()) % pd.Timedelta(hours=1) != pd.Timedelta(0)).any():
        raise SchemaError(f"{path}: rows must be whole hours apart; sum or average them per hour")
    # Regular hourly index; missing hours become NaN rows rather than being skipped.
    return frame.set_index("time").sort_index().asfreq("h")
