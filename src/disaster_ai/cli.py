"""Command line: python -m disaster_ai simulate|train|evaluate|run|serve."""

import argparse
import sys
from pathlib import Path

from .config import SEED


def _simulate(args) -> None:
    from .sensing.hydrology import simulate_hydrology
    from .sensing.weather import simulate_fire_weather
    from .training import FIRE_CSV, HYDRO_CSV, sizes

    n, out = sizes(args.quick), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hydro = simulate_hydrology(n["hours"], args.seed)
    hydro.drop(columns=["stage_true", "flow_true"]).to_csv(
        out / HYDRO_CSV, date_format="%Y-%m-%dT%H:%M:%SZ")
    fire = simulate_fire_weather(n["days"], args.seed)
    fire.to_csv(out / FIRE_CSV, index=False, date_format="%Y-%m-%d")
    print(f"wrote {len(hydro)} gauge hours and {len(fire)} zone-days to {out}")


def _train(args) -> None:
    from .training import train_all

    models = train_all(args.models, args.seed, args.quick, args.data)
    for lead, scores in models["flood"].validation_rmse.items():
        text = ", ".join(f"{k} {v:.3f}" for k, v in scores.items())
        print(f"flood +{lead} h validation RMSE (m): {text} -> {models['flood'].chosen[lead]}")
    text = ", ".join(f"{k} {v:.3f}" for k, v in models["fire"].validation_pr_auc.items())
    print(f"wildfire validation PR-AUC: {text} -> {models['fire'].chosen}")
    for w, (a, b, c) in models["magnitude"].coef.items():
        print(f"magnitude, {w} s window: log10(Pv) = {a:.2f} + {b:.2f} M - {c:.2f} log10(R)")
    print(f"saved to {args.models}")


def _evaluate(args) -> None:
    from .training import evaluate_all, format_report, load_models

    print(format_report(evaluate_all(
        load_models(args.models), args.out, args.data, args.lstm)))
    print(f"full report: {args.out}")


def _run(args) -> None:
    from .scenario import format_state, run_scenario
    from .training import MODEL_FILE, load_models, train_all

    if (Path(args.models) / MODEL_FILE).exists():
        models = load_models(args.models)
    else:
        print(f"no models in {args.models}; training first", flush=True)
        models = train_all(args.models, args.seed, args.quick)
    print(format_state(run_scenario(models, args.out, args.seed, args.hotspots, args.quakes)))
    print(f"outputs in {args.out}")


def _serve(args) -> None:
    from .presentation.api import create_app

    app = create_app(args.run)
    print(f"dashboard: http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    app.run(host="127.0.0.1", port=args.port, debug=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="disaster_ai", description=(
        "Seven-layer disaster early-warning reference implementation (simulated data)."))
    sub = parser.add_subparsers(dest="command", required=True)

    def command(name, func, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        return p

    def common(p):
        p.add_argument("--seed", type=int, default=SEED)
        p.add_argument("--quick", action="store_true", help="small data, for smoke tests")

    p = command("simulate", _simulate, "write the simulated training data as CSV")
    common(p)
    p.add_argument("--out", default="data/sim")
    p = command("train", _train, "train the hazard models")
    common(p)
    p.add_argument("--models", default="models")
    p.add_argument("--data", help="folder with hydro.csv and fire_weather.csv to use instead")
    p = command("evaluate", _evaluate, "score saved models on held-out data")
    p.add_argument("--models", default="models")
    p.add_argument("--data", help="same folder as used in training, if it has moved")
    p.add_argument("--out", default="reports/metrics.json")
    p.add_argument("--lstm", action="store_true",
                   help="also train and score the Keras LSTM at +6 h (needs the lstm extra)")
    p = command("run", _run, "run the end-to-end drill through all seven layers")
    common(p)
    p.add_argument("--models", default="models")
    p.add_argument("--out", default="runs/latest")
    p.add_argument("--hotspots", help="FIRMS-style CSV: fire start points instead of the default")
    p.add_argument("--quakes", help="USGS-style catalogue CSV to show on the map")
    p = command("serve", _serve, "serve the API and dashboard on 127.0.0.1")
    p.add_argument("--run", default="runs/latest")
    p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "seed", 0) < 0:
        print("error: --seed must not be negative", file=sys.stderr)
        return 2
    try:
        args.func(args)
    except (FileNotFoundError, ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
