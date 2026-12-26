# AI in Disaster Management

A small, runnable version of a seven-layer early-warning architecture for floods, wildfires and
earthquakes. It grew out of a B.Tech seminar project (2026) that studied machine learning in disaster
warning and designed the architecture.

> **Seminar and reference implementation on simulated data. Not for operational use.** The basin, towns,
> sensors and events are fictional, all results are synthetic, and there are no live data feeds. Every alert
> it writes is marked as an exercise. Earthquakes cannot be predicted: the earthquake part only detects
> shaking that has already begun.

![Dashboard after the default drill, showing the hazard map, alerts, evacuation routes and river forecast](docs/dashboard.png)

## Quick start

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m disaster_ai run        # trains the models on first use, then runs the drill
python -m disaster_ai serve      # dashboard at http://127.0.0.1:8000
python -m pytest
```

| Command | What it does |
|---|---|
| `simulate` | writes the simulated training data as CSV to `data/sim` |
| `train` | trains the models into `models/`; `--data DIR` uses your own CSV files |
| `evaluate` | scores them on held-out data and writes `reports/metrics.json` |
| `run` | runs one event through all seven layers into `runs/latest` |
| `serve` | serves the API and dashboard for that run, on 127.0.0.1 only |

`simulate`, `train` and `run` take `--seed`, and `--quick` for a small smoke test. Full training took about 45 seconds
with `OMP_NUM_THREADS=1`, which is worth setting if other jobs keep your cores busy.

Load only models that you trained yourself. `models/models.joblib` is a joblib file, and opening one can run any
code that is hidden in it. That applies to `evaluate` and `run` with a `--models` folder from someone else.

Optional extras: `.[lstm]` adds a Keras LSTM river model (`evaluate --lstm`), `.[mqtt]` an MQTT adapter for the
message bus.

## The seven layers

| Layer | Package | Contents |
|---|---|---|
| 1 Sensing | `sensing/` | rainfall-runoff model with river and rain gauges, weather stations, seismograms, 4-band satellite tiles |
| 2 Ingestion | `ingestion/` | message bus, validation, de-duplication, CSV loaders with schemas |
| 3 Storage | `storage/` | SQLite time series and alerts, GeoJSON layers |
| 4 Processing | `processing/` | causal gap filling, lagged features, NDVI, NDWI, NBR, flood and burn masks |
| 5 Intelligence | `intelligence/` | river stage forecast, Canadian FWI system, ignition risk, fire spread, quake picking, location and magnitude |
| 6 Decision | `decision/` | risk fusion, alert levels, CAP 1.2 messages, evacuation routes, unit allocation |
| 7 Presentation | `presentation/` | read-only Flask API, dashboard without external scripts or map tiles |

`training.py` trains and scores, `scenario.py` runs the drill, `region.py` defines the fictional basin.
More detail: [architecture and data formats](docs/architecture.md), [hazard background and
formulas](docs/hazards.md).

## Results

Held-out simulated data, seed 42. Full tables, a second seed and the weak spots are in
[docs/results.md](docs/results.md).

| Task | Result | Baseline |
|---|---|---|
| River stage, 6 h ahead | RMSE 0.078 m, 10 of 10 floods warned, 21% false alarms | persistence: 0.287 m, 0 of 10 |
| River stage, 12 h ahead | RMSE 0.253 m, 10 of 10 floods warned, 45% false alarms | persistence: 0.463 m, 0 of 10 |
| Daily ignition risk | PR-AUC 0.267 with logistic regression, ahead of gradient boosting at 0.228 | FWI alone: 0.210 |
| Earthquake magnitude | mean absolute error 0.33 | training mean: 0.64 |
| Earthquake alert | median 7.2 s after origin, 8.0 s before the S wave at the towns (M 5 and above) | none |
| Flood map from a tile | IoU 0.84 with an Otsu threshold | NDWI above 0: 0.28 |

## Limits

- The models learned a simulator that this project also wrote. Expect much lower skill on real data.
- One river gauge drives the flood map along the whole reach, and the map ignores flow dynamics.
- Twelve-hour flood forecasts do not know future rain; their ranges are too narrow on rising water.
- The fire spread rate, shaking formula, alert thresholds and severity weights are illustrative and
  not calibrated.
- FWI day-length tables suit mid northern latitudes and would need changing for India.
- Hazards are treated as independent. A quake that damages a bridge does not close it here.
- The routing is greedy, keeps each town together and ignores congestion.
- The LSTM and the MQTT adapter are optional and have not been used with real data or a real broker. No
  command starts the adapter. [How to run it safely](docs/architecture.md#live-sensors-over-mqtt): TLS and
  one broker account for each sensor. A stolen sensor account can still report false values.

## License

[MIT](LICENSE)
