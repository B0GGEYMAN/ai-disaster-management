"""Skill scores used in the evaluation."""

import numpy as np


def _finite(obs, pred):
    obs, pred = np.asarray(obs, dtype=float), np.asarray(pred, dtype=float)
    ok = np.isfinite(obs) & np.isfinite(pred)
    return obs[ok], pred[ok]


def rmse(obs, pred) -> float:
    obs, pred = _finite(obs, pred)
    return float(np.sqrt(np.mean((obs - pred) ** 2)))


def nse(obs, pred) -> float:
    """Nash-Sutcliffe efficiency: 1 is perfect, 0 is no better than the observed mean."""
    obs, pred = _finite(obs, pred)
    return float(1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2))


def contingency(obs, pred) -> dict[str, float]:
    """POD, false alarm ratio and critical success index for yes/no forecasts."""
    obs, pred = np.asarray(obs, bool), np.asarray(pred, bool)
    hits, misses = int((obs & pred).sum()), int((obs & ~pred).sum())
    false = int((~obs & pred).sum())

    def ratio(a, b):
        return a / b if b else float("nan")

    return {"hits": hits, "misses": misses, "false_alarms": false,
            "pod": ratio(hits, hits + misses), "far": ratio(false, hits + false),
            "csi": ratio(hits, hits + misses + false)}


def iou(truth, pred, valid=None) -> float:
    truth, pred = np.asarray(truth, bool), np.asarray(pred, bool)
    if valid is not None:
        truth, pred = truth & valid, pred & valid
    union = (truth | pred).sum()
    return float((truth & pred).sum() / union) if union else 1.0


def brier(obs, prob) -> float:
    return float(np.mean((np.asarray(prob, float) - np.asarray(obs, float)) ** 2))


def onsets(active: np.ndarray, quiet: int = 24) -> np.ndarray:
    """Indices where ``active`` turns on after at least ``quiet`` inactive steps."""
    out, last = [], -quiet - 1
    for i in np.flatnonzero(active):
        if i - last > quiet and i >= quiet:
            out.append(i)
        last = i
    return np.array(out, dtype=int)


def flood_event_scores(stage, forecast, danger: float, lead: int) -> dict[str, float]:
    """Event-level skill of 'forecast for t+lead crosses the danger level'.

    ``forecast[t]`` is issued at t for t+lead. A crossing counts as warned if an alert was
    issued in the ``2 * lead`` hours before it; warning time runs from the first such alert.
    An alert episode, issued while below danger, is false if no crossing follows within
    ``2 * lead`` hours.
    """
    stage, forecast = np.asarray(stage, float), np.asarray(forecast, float)
    above = np.nan_to_num(stage, nan=-np.inf) >= danger
    alert = (np.nan_to_num(forecast, nan=-np.inf) >= danger) & ~above
    window = 2 * lead
    warned, times = 0, []
    crossings = onsets(above)
    for t in crossings:
        issued = np.flatnonzero(alert[max(0, t - window) : t])
        if issued.size:
            warned += 1
            times.append(min(t, window) - issued[0])
    episodes = onsets(alert, quiet=window)
    false = sum(not above[t : t + window + 1].any() for t in episodes)
    n, e = len(crossings), len(episodes)
    return {"events": n, "warned": warned, "pod": warned / n if n else float("nan"),
            "episodes": e, "false": int(false), "far": false / e if e else float("nan"),
            "median_warning_h": float(np.median(times)) if times else float("nan")}
