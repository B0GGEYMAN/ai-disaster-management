"""Earthquake early warning: detect shaking that has already begun and outrun the S wave.

This is *not* earthquake prediction. No method can state the time, place and size of a
future earthquake; everything here starts after the rupture has started.
"""

from dataclasses import dataclass

import numpy as np

from ..config import VP_KMS, VS_KMS

STA_S, LTA_S = 0.4, 8.0
TRIGGER_ON = 6.0
DEAD_TIME_S = 12.0
PV_WINDOWS_S = (1, 2, 3)
TELEMETRY_S = 0.5
MIN_STATIONS = 4
MAX_RESIDUAL_S = 0.45


def sta_lta(trace: np.ndarray, fs: int, sta_s: float = STA_S, lta_s: float = LTA_S) -> np.ndarray:
    """Causal ratio of short- to long-term mean energy (after Allen, 1978).

    The long window ends where the short one starts, so an onset does not raise its own
    background level. Samples without a full long window are 0.
    """
    ns, nl = int(sta_s * fs), int(lta_s * fs)
    total = np.concatenate([[0.0], np.cumsum(np.asarray(trace, dtype=float) ** 2)])
    ratio = np.zeros(len(trace))
    end = np.arange(ns + nl, len(trace) + 1)
    sta = (total[end] - total[end - ns]) / ns
    lta = (total[end - ns] - total[end - ns - nl]) / nl
    ratio[end - 1] = sta / np.maximum(lta, 1e-12)
    return ratio


def refine_onset(trace: np.ndarray, trigger: int, fs: int) -> int:
    """Move a trigger back to the onset: minimum of the AIC of a two-segment variance model."""
    lo = max(0, trigger - int(1.5 * fs))
    x = np.asarray(trace[lo : trigger + 1], dtype=float)
    n = len(x)
    if n < 12:
        return trigger
    k = np.arange(4, n - 4)
    s1, s2 = np.cumsum(x), np.cumsum(x**2)
    v1 = s2[k - 1] / k - (s1[k - 1] / k) ** 2
    m = n - k
    v2 = (s2[-1] - s2[k - 1]) / m - ((s1[-1] - s1[k - 1]) / m) ** 2
    aic = k * np.log(np.maximum(v1, 1e-12)) + m * np.log(np.maximum(v2, 1e-12))
    return lo + int(k[np.argmin(aic)])


@dataclass(frozen=True)
class Pick:
    """One P-wave trigger with the peak velocity in the first 1, 2 and 3 s after it."""

    station: int
    time: float  # onset, s
    trigger: float  # when the picker fired, s
    ratio: float
    pv: tuple[float, float, float]  # um/s


def pick_trace(trace: np.ndarray, fs: int, station: int = 0) -> list[Pick]:
    """All triggers on one trace, separated by at least the dead time."""
    ratio = sta_lta(trace, fs)
    fired = ratio >= TRIGGER_ON
    starts = np.flatnonzero(fired & ~np.concatenate([[False], fired[:-1]]))
    picks, ready = [], 0
    for i in starts:
        if i < ready:
            continue
        onset = refine_onset(trace, i, fs)
        pv = tuple(float(np.abs(trace[onset : onset + w * fs + 1]).max()) for w in PV_WINDOWS_S)
        picks.append(Pick(station, onset / fs, i / fs, float(ratio[i]), pv))
        ready = i + int(DEAD_TIME_S * fs)
    return picks


@dataclass(frozen=True)
class Location:
    x: float
    y: float
    depth: float
    origin: float
    rms: float
    used: tuple[int, ...]  # indices into the pick list


def locate(picks: list[Pick], stations: np.ndarray, bounds=((-40, 80), (-15, 80))) -> Location | None:
    """Grid search for the source that explains the most picks, then the smallest misfit.

    The origin time at each node is the median of (pick time - travel time), so a stray
    pick cannot drag the solution. Depth is weakly constrained; a coarse set is searched.
    """
    if len(picks) < MIN_STATIONS:
        return None
    t = np.array([p.time for p in picks])
    xy = stations[[p.station for p in picks]]

    def search(xs, ys, zs):
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        d = np.sqrt((gx[..., None] - xy[:, 0]) ** 2 + (gy[..., None] - xy[:, 1]) ** 2
                    + gz[..., None] ** 2)
        start = t - d / VP_KMS
        origin = np.median(start, axis=-1)
        res = np.abs(start - origin[..., None])
        good = res < MAX_RESIDUAL_S
        cost = np.minimum(res, MAX_RESIDUAL_S).sum(-1) - good.sum(-1) * 2 * MAX_RESIDUAL_S
        i = np.unravel_index(np.argmin(cost), cost.shape)
        used = np.flatnonzero(good[i])
        rms = float(np.sqrt(np.mean(res[i][used] ** 2))) if used.size else float("inf")
        return Location(float(gx[i]), float(gy[i]), float(gz[i]), float(origin[i]), rms,
                        tuple(int(u) for u in used))

    (x0, x1), (y0, y1) = bounds
    zs = np.array([6.0, 11.0, 16.0])
    best = search(np.arange(x0, x1 + 1, 3.0), np.arange(y0, y1 + 1, 3.0), zs)
    best = search(best.x + np.arange(-3, 3.1, 0.75), best.y + np.arange(-3, 3.1, 0.75), zs)
    return best if len(best.used) >= MIN_STATIONS else None


def usable_window(distance_km: float, elapsed_s: float = np.inf) -> int | None:
    """Longest P window (s) that ends before the S wave and has already been recorded."""
    s_minus_p = distance_km * (1 / VS_KMS - 1 / VP_KMS)
    fits = [w for w in PV_WINDOWS_S if w <= min(s_minus_p, elapsed_s)]
    return fits[-1] if fits else None


@dataclass
class MagnitudeModel:
    """Empirical attenuation relation, one coefficient set per P window w:

        log10(Pv) = a + b * M - c * log10(R)

    Pv is peak P velocity (um/s) and R hypocentral distance (km). The form is that of
    published P-amplitude relations (e.g. Wu & Zhao, 2006); the coefficients are fitted to
    simulated events and mean nothing for real ground motion.
    """

    coef: dict[int, tuple[float, float, float]]
    mean_magnitude: float = 0.0

    @classmethod
    def fit(cls, rows: list[tuple[int, float, float, float]], mean_magnitude: float = 0.0) -> "MagnitudeModel":
        """``rows`` are (window, log10 Pv, magnitude, distance) from training events.

        ``mean_magnitude`` is kept only as the baseline guess for the evaluation.
        """
        data = np.array(rows, dtype=float)
        coef = {}
        for w in PV_WINDOWS_S:
            d = data[data[:, 0] == w]
            design = np.column_stack([np.ones(len(d)), d[:, 2], -np.log10(d[:, 3])])
            coef[w] = tuple(float(v) for v in np.linalg.lstsq(design, d[:, 1], rcond=None)[0])
        return cls(coef, mean_magnitude)

    def station_magnitude(self, pv: float, distance_km: float, window: int) -> float:
        a, b, c = self.coef[window]
        return (np.log10(max(pv, 1e-6)) - a + c * np.log10(distance_km)) / b


@dataclass(frozen=True)
class QuakeEstimate:
    x: float
    y: float
    depth: float
    origin: float
    magnitude: float
    n_stations: int
    alert_time: float  # when the estimate was available, s


def early_warning(picks: list[Pick], stations: np.ndarray, model: MagnitudeModel,
                  span_s: float = 20.0) -> QuakeEstimate | None:
    """Replay picks in arrival order and return the first estimate that associates.

    An alert needs MIN_STATIONS consistent picks and at least one station with a usable
    amplitude window; only information available by then is used.
    """
    ordered, picks, last = sorted(picks, key=lambda p: p.trigger), [], {}
    for p in ordered:
        # A working picker pauses for DEAD_TIME_S. Faster repeats come from a faulty station and
        # must not pass for several stations that agree.
        if p.trigger - last.get(p.station, -np.inf) > DEAD_TIME_S / 2:
            picks.append(p)
            last[p.station] = p.trigger
    for i in range(MIN_STATIONS - 1, len(picks)):
        now = picks[i].trigger
        recent = [p for p in picks[: i + 1] if now - p.trigger <= span_s]
        loc = locate(recent, stations)
        if loc is None:
            continue
        ready = now + 1.0
        used = [recent[j] for j in loc.used]
        mags = []
        for p in used:
            sx, sy = stations[p.station]
            r = float(np.sqrt((sx - loc.x) ** 2 + (sy - loc.y) ** 2 + loc.depth**2))
            w = usable_window(r, ready - p.time)
            if w is not None:
                mags.append(model.station_magnitude(p.pv[w - 1], r, w))
        if mags:
            return QuakeEstimate(loc.x, loc.y, loc.depth, loc.origin, float(np.median(mags)),
                                 len(used), ready + TELEMETRY_S)
    return None


def s_wave_lead(est_x, est_y, est_depth, origin, alert_time, x, y) -> float:
    """Seconds between the alert and S arrival at (x, y). Negative = blind zone."""
    r = np.sqrt((x - est_x) ** 2 + (y - est_y) ** 2 + est_depth**2)
    return float(origin + r / VS_KMS - alert_time)


def blind_radius(estimate: QuakeEstimate) -> float:
    """Epicentral distance (km) the S wave has covered when the alert goes out."""
    reach = (estimate.alert_time - estimate.origin) * VS_KMS
    return float(np.sqrt(max(reach**2 - estimate.depth**2, 0.0)))


def expected_intensity(magnitude: float, distance_km: float) -> float:
    """Rough shaking intensity on a 1-10 scale: I = 2 + 1.5 M - 3.2 log10(R).

    The coefficients are illustrative, not a published ground-motion model.
    """
    return float(np.clip(2 + 1.5 * magnitude - 3.2 * np.log10(max(distance_km, 5)), 1, 10))
