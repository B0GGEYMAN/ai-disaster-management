"""Data preparation, model training and evaluation on held-out periods and events."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import BANKFULL_M, SEED
from .ingestion.csv_loader import load_csv
from .intelligence.earthquake import (
    MagnitudeModel, early_warning, pick_trace, s_wave_lead, usable_window)
from .intelligence.flood import FloodForecaster, inundation, persistence
from .intelligence.metrics import (
    brier, contingency, flood_event_scores, iou, nse, rmse)
from .intelligence.spread import simulate_spread
from .intelligence.wildfire import IgnitionModel
from .processing.features import MAX_LOOKBACK_H, fire_features
from .processing.indices import burned_area, flood_extent
from .region import SHRUB, FOREST, demo_region
from .sensing.hydrology import simulate_hydrology
from .sensing.satellite import simulate_tile
from .sensing.seismic import (
    DURATION_S, FS, STATIONS_XY, hypocentral_km, random_quake, simulate_waveforms)
from .sensing.weather import simulate_fire_weather

MODEL_FILE = "models.joblib"
HYDRO_CSV, FIRE_CSV = "hydro.csv", "fire_weather.csv"


def sizes(quick: bool) -> dict[str, int]:
    """Simulation sizes. ``quick`` is for smoke tests; its scores mean little."""
    if quick:
        return {"hours": 2 * 8766, "days": 2 * 365, "train_quakes": 40, "test_quakes": 20,
                "noise_records": 10, "tiles": 3}
    return {"hours": 10 * 8766, "days": 8 * 365, "train_quakes": 200, "test_quakes": 200,
            "noise_records": 200, "tiles": 20}


def load_data(data_dir: str | Path | None, seed: int, quick: bool):
    """Hydrology and fire-weather tables from CSV if given, otherwise simulated."""
    n = sizes(quick)
    if data_dir:
        root = Path(data_dir)
        return load_csv(root / HYDRO_CSV, "hydro"), load_csv(root / FIRE_CSV, "fire_weather")
    return simulate_hydrology(n["hours"], seed), simulate_fire_weather(n["days"], seed)


def _quake_seed(seed: int, group: int, i: int) -> int:
    return seed * 1_000_000 + group * 100_000 + i


def fit_magnitude(n_events: int, seed: int) -> MagnitudeModel:
    """Fit the attenuation relation on picks from training events with known sources.

    Only events picked by nearly every station are used. A weak event is otherwise seen
    just where it happened to be strong, which biases the magnitude slope.
    """
    rows, magnitudes = [], []
    for i in range(n_events):
        s = _quake_seed(seed, 1, i)
        quake = random_quake(np.random.default_rng(s))
        traces, tp, _ = simulate_waveforms(quake, s)
        magnitudes.append(quake.magnitude)
        dist = hypocentral_km(quake, STATIONS_XY)
        picks = [p for k, trace in enumerate(traces) for p in pick_trace(trace, FS, k)
                 if abs(p.time - tp[k]) < 0.5]
        if len(picks) < len(STATIONS_XY) - 1:
            continue
        for p in picks:
            r = dist[p.station]
            rows += [(w, np.log10(p.pv[w - 1]), quake.magnitude, r)
                     for w in range(1, (usable_window(r) or 0) + 1)]
    return MagnitudeModel.fit(rows, float(np.mean(magnitudes)))


def train_all(out_dir: str | Path, seed: int = SEED, quick: bool = False, data_dir=None) -> dict:
    """Fit all three hazard models and save them with their metadata."""
    hydro, fire = load_data(data_dir, seed, quick)
    models = {
        "flood": FloodForecaster(seed=seed).fit(hydro),
        "fire": IgnitionModel(seed=seed).fit(fire),
        "magnitude": fit_magnitude(sizes(quick)["train_quakes"], seed),
        "meta": {"seed": seed, "quick": quick, "data_dir": str(data_dir) if data_dir else None},
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, out / MODEL_FILE, compress=3)
    return models


def load_models(model_dir: str | Path) -> dict:
    """Load saved models. joblib files run code on load: only open files you made."""
    path = Path(model_dir) / MODEL_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m disaster_ai train` first")
    return joblib.load(path)


def evaluate_flood(model: FloodForecaster, hydro: pd.DataFrame) -> dict:
    """Test-period scores against observed stage, per lead time and per method."""
    test = hydro.index >= model.test_start
    out = {"test_start": str(model.test_start), "test_hours": int(test.sum()),
           "danger_level_m": BANKFULL_M, "leads": {}}
    for lead in model.leads:
        obs = hydro["stage_m"].shift(-lead).to_numpy()
        low, high = model.predict_interval(hydro, lead)
        methods = {
            "persistence": persistence(hydro),
            "ridge": model.predict(hydro, lead, "ridge"),
            "gbm_shallow": model.predict(hydro, lead, "gbm_shallow"),
            "gbm_deep": model.predict(hydro, lead, "gbm_deep"),
        }
        scores = {}
        rising = (hydro["stage_m"].shift(-lead) - hydro["stage_m"] > 0.3).to_numpy()
        for name, pred in methods.items():
            scores[name] = {
                "nse": nse(obs[test], pred[test]), "rmse_m": rmse(obs[test], pred[test]),
                "rmse_rising_m": rmse(obs[test & rising], pred[test & rising]),
                **flood_event_scores(hydro["stage_m"][test], pred[test], BANKFULL_M, lead),
            }
        scores["gbm_p90_trigger"] = flood_event_scores(
            hydro["stage_m"][test], high[test], BANKFULL_M, lead)
        ok = test & np.isfinite(obs) & np.isfinite(low)
        out["leads"][str(lead)] = {
            "chosen": model.chosen[lead], "methods": scores,
            "interval_80_coverage": float(np.mean((obs >= low)[ok] & (obs <= high)[ok])),
            "interval_80_coverage_rising": float(
                np.mean((obs >= low)[ok & rising] & (obs <= high)[ok & rising])),
        }
    return out


def evaluate_lstm(model: FloodForecaster, hydro: pd.DataFrame, lead: int = 6,
                  epochs: int = 15) -> dict:
    """Train the optional Keras LSTM on the same development period; score on the test period."""
    from importlib.util import find_spec

    from .intelligence.flood_lstm import FloodLSTM

    if find_spec("keras") is None:
        raise ImportError("the LSTM needs TensorFlow: pip install -e '.[lstm]'")
    gap = pd.Timedelta(hours=MAX_LOOKBACK_H + max(model.leads))
    lstm = FloodLSTM(lead=lead).fit(hydro[hydro.index < model.test_start - gap], epochs=epochs)
    test = hydro.index >= model.test_start
    obs, pred = hydro["stage_m"].shift(-lead).to_numpy(), lstm.predict(hydro)
    rising = (hydro["stage_m"].shift(-lead) - hydro["stage_m"] > 0.3).to_numpy()
    return {"nse": nse(obs[test], pred[test]), "rmse_m": rmse(obs[test], pred[test]),
            "rmse_rising_m": rmse(obs[test & rising], pred[test & rising]),
            **flood_event_scores(hydro["stage_m"][test], pred[test], BANKFULL_M, lead)}


def evaluate_fire(model: IgnitionModel, fire: pd.DataFrame) -> dict:
    data = fire_features(fire)
    data = data[data["date"] >= model.test_start]
    y = data["ignition"].to_numpy()
    out = {"test_start": str(model.test_start), "rows": len(y), "base_rate": float(y.mean()),
           "chosen": model.chosen, "methods": {}}
    reference = brier(y, model.predict(data, "climatology"))
    for kind in ("climatology", "fwi_only", "logistic", "gbm"):
        p = model.predict(data, kind)
        b = brier(y, p)
        out["methods"][kind] = {
            "pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "brier": b, "brier_skill": 1 - b / reference}
    return out


def evaluate_quakes(model: MagnitudeModel, n_events: int, n_noise: int, seed: int) -> dict:
    """Fresh events, never used for fitting, plus noise-only records."""
    region = demo_region()
    errors, missed, picks_true, extra = [], 0, 0, 0
    epi, mag, mag_base, delay, leads, misses = [], [], [], [], [], []
    for i in range(n_events):
        s = _quake_seed(seed, 2, i)
        quake = random_quake(np.random.default_rng(s))
        traces, tp, ts = simulate_waveforms(quake, s)
        picks = [p for k, t in enumerate(traces) for p in pick_trace(t, FS, k)]
        for k in range(len(traces)):
            mine = [p.time - tp[k] for p in picks if p.station == k]
            match = [e for e in mine if abs(e) < 0.5]
            picks_true += 1
            missed += not match
            errors += match[:1]
            extra += len(mine) - len(match[:1])
        est = early_warning(picks, STATIONS_XY, model)
        if est is None:
            misses.append(quake.magnitude)
            continue
        epi.append(np.hypot(est.x - quake.x, est.y - quake.y))
        mag.append(est.magnitude - quake.magnitude)
        mag_base.append(model.mean_magnitude - quake.magnitude)
        delay.append(est.alert_time - quake.origin_s)
        if quake.magnitude >= 5:
            leads += [s_wave_lead(quake.x, quake.y, quake.depth, quake.origin_s,
                                  est.alert_time, t.x, t.y) for t in region.towns]
    false_alerts = false_picks = 0
    for i in range(n_noise):
        traces, _, _ = simulate_waveforms(None, _quake_seed(seed, 3, i))
        picks = [p for k, t in enumerate(traces) for p in pick_trace(t, FS, k)]
        false_picks += len(picks)
        false_alerts += early_warning(picks, STATIONS_XY, model) is not None
    errors, leads = np.array(errors), np.array(leads)
    detected = len(epi)
    hours = n_noise * DURATION_S / 3600
    return {
        "events": n_events, "detected": detected, "detection_rate": detected / n_events,
        "largest_missed_magnitude": max(misses, default=None),
        "pick_mae_s": float(np.abs(errors).mean()), "pick_missed_rate": missed / picks_true,
        "picks_not_p": extra / max(1, extra + len(errors)),
        "epicentre_error_km_median": float(np.median(epi)),
        "epicentre_error_km_p90": float(np.quantile(epi, 0.9)),
        "magnitude_mae": float(np.abs(mag).mean()), "magnitude_bias": float(np.mean(mag)),
        "magnitude_mae_mean_baseline": float(np.abs(mag_base).mean()),
        "alert_delay_s_median": float(np.median(delay)),
        "s_lead_s_median_m5plus": float(np.median(leads)) if leads.size else None,
        "s_lead_blind_fraction_m5plus": float((leads <= 0).mean()) if leads.size else None,
        "noise_hours": hours, "false_picks_per_station_hour": false_picks / hours / 8,
        "false_alerts_in_noise": false_alerts,
    }


def evaluate_tiles(n: int, seed: int) -> dict:
    """Flood extent and burned area recovered from synthetic tiles with known truth."""
    region = demo_region()
    rng = np.random.default_rng([seed, 6])
    wild = np.argwhere(np.isin(region.fuel, (SHRUB, FOREST)))
    flood_scores = {"ndwi_0": [], "ndwi_otsu": []}
    burn_scores = {"dnbr_0.10": [], "dnbr_0.27": []}
    for i in range(n):
        s = seed * 1000 + i
        flood = inundation(region.hand, region.river, BANKFULL_M + rng.uniform(1, 5), BANKFULL_M)
        start = np.zeros_like(region.river)
        start[tuple(wild[rng.integers(len(wild))])] = True
        burned = simulate_spread(region.fuel, region.dem, start, rng.uniform(10, 45),
                                 rng.uniform(0, 360), 10, members=1, seed=s)[0]
        pre, post = simulate_tile(region, seed=s), simulate_tile(region, flood, burned, seed=s + 500)
        seen = np.isfinite(post["green"])
        both = seen & np.isfinite(pre["green"])
        flood_scores["ndwi_0"].append(iou(flood, flood_extent(post, region.river), seen))
        flood_scores["ndwi_otsu"].append(iou(flood, flood_extent(post, region.river, None), seen))
        # flooding also changes NBR, so mapped flood water is removed from the burn map
        wet = region.river | flood_extent(post, region.river)
        for t in (0.10, 0.27):
            burn_scores[f"dnbr_{t:.2f}"].append(
                contingency((burned & ~flood)[both], burned_area(pre, post, t, wet)[both])["csi"])
    return {"tiles": n,
            "flood_iou": {k: float(np.mean(v)) for k, v in flood_scores.items()},
            "burned_iou": {k: float(np.nanmean(v)) for k, v in burn_scores.items()}}


def _no_nan(value):
    """NaN (undefined score) -> None, because NaN is not valid JSON."""
    if isinstance(value, dict):
        return {k: _no_nan(v) for k, v in value.items()}
    return None if isinstance(value, float) and np.isnan(value) else value


def evaluate_all(models: dict, out_file: str | Path | None = None, data_dir=None,
                 lstm: bool = False) -> dict:
    """Score saved models on the held-out part of the data they were trained from."""
    meta = models["meta"]
    n = sizes(meta["quick"])
    hydro, fire = load_data(data_dir or meta["data_dir"], meta["seed"], meta["quick"])
    report = {
        "meta": meta,
        "flood": evaluate_flood(models["flood"], hydro),
        "wildfire": evaluate_fire(models["fire"], fire),
        "earthquake": evaluate_quakes(
            models["magnitude"], n["test_quakes"], n["noise_records"], meta["seed"]),
        "satellite": evaluate_tiles(n["tiles"], meta["seed"]),
    }
    if lstm:
        report["flood"]["leads"]["6"]["methods"]["lstm"] = evaluate_lstm(models["flood"], hydro)
    if out_file:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        Path(out_file).write_text(json.dumps(_no_nan(report), indent=2), "utf-8")
    return report


def format_report(report: dict) -> str:
    """Plain-text tables for the terminal."""
    f = report["flood"]
    lines = [f"FLOOD  test from {f['test_start'][:10]}, {f['test_hours']} h, "
             f"danger level {f['danger_level_m']} m",
             f"{'lead':>5} {'method':<16}{'NSE':>7}{'RMSE m':>8}{'rising':>8}"
             f"{'warned':>9}{'FAR':>6}{'warn h':>8}"]
    for lead, row in f["leads"].items():
        for name, m in row["methods"].items():
            mark = "*" if name == row["chosen"] else ""
            skill = (f"{m['nse']:7.3f}{m['rmse_m']:8.3f}{m['rmse_rising_m']:8.3f}"
                     if "nse" in m else " " * 23)
            lines.append(f"{lead + 'h':>5} {name + mark:<16}{skill}"
                         f"{m['warned']:>5}/{m['events']:<3}{m['far']:>6.2f}"
                         f"{m['median_warning_h']:>8.1f}")
        lines.append(f"      80% interval covers {row['interval_80_coverage']:.0%} overall, "
                     f"{row['interval_80_coverage_rising']:.0%} on rising limbs")
    w = report["wildfire"]
    lines += ["", f"WILDFIRE  test from {w['test_start'][:10]}, {w['rows']} zone-days, "
              f"base rate {w['base_rate']:.3f}",
              f"      {'method':<16}{'PR-AUC':>8}{'ROC-AUC':>9}{'Brier':>9}{'skill':>8}"]
    for name, m in w["methods"].items():
        mark = "*" if name == w["chosen"] else ""
        lines.append(f"      {name + mark:<16}{m['pr_auc']:8.3f}{m['roc_auc']:9.3f}"
                     f"{m['brier']:9.4f}{m['brier_skill']:8.3f}")
    lines += ["", "EARTHQUAKE early warning (not prediction)"]
    lines += [f"      {k:<32}{v:.3f}" if isinstance(v, float) else f"      {k:<32}{v}"
              for k, v in report["earthquake"].items()]
    s = report["satellite"]
    lines += ["", f"SATELLITE  mean IoU over {s['tiles']} tiles"]
    lines += [f"      {k:<32}{v:.3f}" for k, v in {**s["flood_iou"], **s["burned_iou"]}.items()]
    lines.append("\n* chosen on the validation period. All data are simulated"
                 if not report["meta"]["data_dir"] else "\n* chosen on the validation period.")
    return "\n".join(lines)
