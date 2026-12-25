"""Synthetic four-band surface-reflectance tiles (green, red, NIR, SWIR)."""

import numpy as np
from scipy.ndimage import gaussian_filter

from ..config import SEED
from ..region import CROP, FOREST, SHRUB, URBAN, WATER, Region

BANDS = ("green", "red", "nir", "swir")
# Illustrative class-mean reflectances, not a spectral library.
SPECTRA = {
    WATER: (0.080, 0.050, 0.030, 0.020),
    URBAN: (0.140, 0.150, 0.200, 0.220),
    CROP: (0.090, 0.090, 0.280, 0.220),
    SHRUB: (0.080, 0.080, 0.240, 0.200),
    FOREST: (0.055, 0.040, 0.330, 0.150),
}
FLOOD_WATER = (0.120, 0.120, 0.085, 0.050)  # turbid
BURNED = (0.050, 0.065, 0.120, 0.250)


def simulate_tile(
    region: Region,
    flood: np.ndarray | None = None,
    burned: np.ndarray | None = None,
    seed: int = SEED,
    cloud_fraction: float = 0.05,
) -> dict[str, np.ndarray]:
    """Render a tile. Mixed pixels, emergent vegetation, haze, noise and clouds (NaN)."""
    rng = np.random.default_rng([seed, 4])
    shape = region.fuel.shape
    img = np.zeros(shape + (4,))
    for cls, spec in SPECTRA.items():
        img[region.fuel == cls] = spec

    def blend(mask, spectrum, low):
        cover = gaussian_filter(mask.astype(float), 0.6)
        patchy = gaussian_filter(rng.standard_normal(shape), 1.5)
        patchy = low + (1 - low) / (1 + np.exp(-(patchy / patchy.std() + 0.8) * 2))
        w = (cover * np.where(mask, patchy, 0.6))[..., None]
        img[:] = (1 - w) * img + w * np.array(spectrum)

    if burned is not None:
        blend(burned, BURNED, 0.45)
    if flood is not None:
        blend(flood & ~region.river, FLOOD_WATER, 0.45)
    texture = gaussian_filter(rng.standard_normal(shape), 1.0)
    img *= (1 + 0.12 * texture / texture.std())[..., None]
    img += rng.uniform(0.0, 0.015) + rng.normal(0, 0.008, img.shape)
    img = np.clip(img, 0.001, 1)
    if cloud_fraction > 0:
        field = gaussian_filter(rng.standard_normal(shape), 6)
        img[field > np.quantile(field, 1 - cloud_fraction)] = np.nan
    return {b: img[..., i] for i, b in enumerate(BANDS)}
