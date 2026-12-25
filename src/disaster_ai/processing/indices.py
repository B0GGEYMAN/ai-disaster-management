"""Spectral indices and the masks derived from them. NaN (cloud) stays unknown."""

import numpy as np

# dNBR class limits commonly used with Landsat (Key & Benson, 2006)
DNBR_CLASSES = ((0.10, "low"), (0.27, "moderate-low"), (0.44, "moderate-high"), (0.66, "high"))


def normalised_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b), with NaN where the denominator is zero."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    total = a + b
    return np.divide(a - b, total, out=np.full(total.shape, np.nan), where=total != 0)


def ndvi(tile: dict) -> np.ndarray:
    """Vegetation: (NIR - red) / (NIR + red)."""
    return normalised_difference(tile["nir"], tile["red"])


def ndwi(tile: dict) -> np.ndarray:
    """Open water, McFeeters (1996): (green - NIR) / (green + NIR)."""
    return normalised_difference(tile["green"], tile["nir"])


def nbr(tile: dict) -> np.ndarray:
    """Normalised burn ratio: (NIR - SWIR) / (NIR + SWIR)."""
    return normalised_difference(tile["nir"], tile["swir"])


def otsu_threshold(values: np.ndarray, bins: int = 128) -> float:
    """Threshold that maximises between-class variance."""
    values = values[np.isfinite(values)]
    hist, edges = np.histogram(values, bins=bins)
    mid = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist).astype(float)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * mid)
    ok = (w0 > 0) & (w1 > 0)
    m0 = np.divide(s0, w0, out=np.zeros_like(s0), where=ok)
    m1 = np.divide(s0[-1] - s0, w1, out=np.zeros_like(s0), where=ok)
    return float(edges[1:][np.argmax(np.where(ok, w0 * w1 * (m0 - m1) ** 2, -1))])


def flood_extent(post: dict, permanent_water: np.ndarray, threshold: float | None = 0.0):
    """New water: NDWI above ``threshold`` (None = Otsu) outside permanent water."""
    index = ndwi(post)
    if threshold is None:
        threshold = otsu_threshold(index)
    return (index > threshold) & ~permanent_water


def dnbr(pre: dict, post: dict) -> np.ndarray:
    """Pre-fire minus post-fire NBR; larger means more severe."""
    return nbr(pre) - nbr(post)


def burned_area(pre: dict, post: dict, threshold: float = 0.27, water=None) -> np.ndarray:
    """Cells with dNBR at or above ``threshold`` (default: moderate-low and up)."""
    burned = dnbr(pre, post) >= threshold
    return burned if water is None else burned & ~water
