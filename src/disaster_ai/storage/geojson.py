"""Minimal GeoJSON (RFC 7946) helpers for points, lines and raster masks."""

import json
from pathlib import Path

import numpy as np

from ..config import GRID, Grid
from ..region import to_lonlat


def _coord(x, y, grid):
    lon, lat = to_lonlat(x, y, grid)
    return [round(float(lon), 5), round(float(lat), 5)]


def point(x: float, y: float, properties: dict, grid: Grid = GRID) -> dict:
    return {"type": "Feature", "properties": properties,
            "geometry": {"type": "Point", "coordinates": _coord(x, y, grid)}}


def line(xy, properties: dict, grid: Grid = GRID) -> dict:
    return {"type": "Feature", "properties": properties,
            "geometry": {"type": "LineString", "coordinates": [_coord(x, y, grid) for x, y in xy]}}


def mask(cells: np.ndarray, properties: dict, grid: Grid = GRID) -> dict:
    """Boolean raster -> MultiPolygon, one rectangle per horizontal run of cells."""
    c, polygons = grid.cell_km, []
    for row, line_ in enumerate(cells):
        edges = np.flatnonzero(np.diff(np.concatenate([[0], line_.astype(int), [0]])))
        for a, b in edges.reshape(-1, 2):
            x0, x1, y0, y1 = a * c, b * c, row * c, (row + 1) * c
            ring = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
            polygons.append([[_coord(x, y, grid) for x, y in ring]])
    return {"type": "Feature", "properties": properties,
            "geometry": {"type": "MultiPolygon", "coordinates": polygons}}


def collection(features: list[dict]) -> dict:
    return {"type": "FeatureCollection", "features": features}


def write(path: str | Path, features: list[dict]) -> None:
    Path(path).write_text(json.dumps(collection(features), separators=(",", ":"),
                                     allow_nan=False), "utf-8")
