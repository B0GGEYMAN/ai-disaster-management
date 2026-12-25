"""Synthetic seismograms for an array of vertical velocity sensors (um/s)."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

from ..config import SEED, VP_KMS, VS_KMS
from ..region import SEISMIC_SITES

FS = 50  # samples per second
DURATION_S = 60.0
# Simulator's ground-motion law: log10(Pv) = A + B*M - C*log10(R), plus scatter.
PV_A, PV_B, PV_C = -0.6, 0.85, 1.5
EVENT_SD, STATION_SD = 0.15, 0.2

_BAND = butter(3, [1.0, 10.0], btype="bandpass", fs=FS, output="sos")
STATIONS_XY = np.array(SEISMIC_SITES, dtype=float)


@dataclass(frozen=True)
class Quake:
    x: float
    y: float
    depth: float
    magnitude: float
    origin_s: float  # seconds after the start of the record


def random_quake(rng: np.random.Generator) -> Quake:
    """Event near the western fault zone; M 3.0-6.8, truncated Gutenberg-Richter, b = 0.5.

    b is lower than the usual ~1 on purpose, so that larger events are represented.
    """
    beta = 0.5 * np.log(10)
    u = rng.random()
    mag = 3.0 - np.log(1 - u * (1 - np.exp(-beta * 3.8))) / beta
    return Quake(rng.uniform(-20, 6), rng.uniform(4, 60), rng.uniform(4, 18), mag,
                 rng.uniform(12, 18))


def hypocentral_km(quake, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    return np.sqrt((xy[:, 0] - quake.x) ** 2 + (xy[:, 1] - quake.y) ** 2 + quake.depth**2)


def _phase(rng, n, start, magnitude, peak, decay_s):
    """Band-limited burst whose maximum over the first 3 s equals ``peak``."""
    out = np.zeros(n)
    i0 = int(np.ceil(start * FS))
    if i0 >= n:
        return out
    t = np.arange(n - i0) / FS
    rise = 0.04 * 10 ** (0.3 * (magnitude - 3))
    grain = sosfilt(_BAND, rng.standard_normal(n - i0 + 100))[100:]
    wave = grain * (1 - np.exp(-(t + 1 / FS) / rise)) * np.exp(-t / decay_s)
    head = np.abs(wave[: 3 * FS]).max()
    out[i0:] = wave * peak / max(head, 1e-9)
    return out


def simulate_waveforms(quake: Quake | None, seed: int = SEED, spike_rate: float = 0.12):
    """Return (traces [station, sample], true P times, true S times).

    ``quake=None`` gives a noise-only record. Travel times get a 2 % per-path error the
    locator does not know about, and some stations carry local impulsive disturbances.
    """
    rng = np.random.default_rng([seed, 3])
    n, ns = int(DURATION_S * FS), len(STATIONS_XY)
    noise_sd = rng.lognormal(np.log(0.25), 0.5, ns)
    noise = sosfilt(_BAND, rng.standard_normal((ns, n)), axis=1)
    noise *= (noise_sd / noise.std(axis=1))[:, None]
    noise += 0.3 * noise_sd[:, None] * np.sin(
        2 * np.pi * 0.2 * np.arange(n) / FS + rng.uniform(0, 6.28, (ns, 1)))
    traces = noise
    for i in range(ns):
        if rng.random() < spike_rate:  # door slam, vehicle...
            at = rng.uniform(5, DURATION_S - 5)
            traces[i] += _phase(rng, n, at, 3.0, noise_sd[i] * rng.uniform(8, 40), 0.4)
    if quake is None:
        return traces, None, None

    dist = hypocentral_km(quake, STATIONS_XY)
    path = rng.normal(1, 0.02, ns)
    tp = quake.origin_s + dist / VP_KMS * path
    ts = quake.origin_s + dist / VS_KMS * path
    log_pv = PV_A + PV_B * quake.magnitude - PV_C * np.log10(dist)
    log_pv += rng.normal(0, EVENT_SD) + rng.normal(0, STATION_SD, ns)
    for i in range(ns):
        pv = 10 ** log_pv[i]
        traces[i] += _phase(rng, n, tp[i], quake.magnitude, pv, 6.0)
        traces[i] += _phase(rng, n, ts[i], quake.magnitude, 4 * pv, 9.0)
    return traces, tp, ts
