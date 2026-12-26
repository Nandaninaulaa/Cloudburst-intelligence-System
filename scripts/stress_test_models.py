"""Offline, seeded feature-sensitivity experiments (issue #69).

This is NOT validation against observations, calibration, a drift baseline, or an
operational warning. No network access, model fitting, alerts or app imports.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

# Support direct execution: python scripts/stress_test_models.py from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.prediction.feature_contract import (
    FeatureContractError, RAINFALL_SEQUENCE_V1, TABULAR_V1,
    lstm_input, rainfall_sequence, screen_loaded_models,
    split_rainfall_history, tabular_features,
)

WHEN = datetime(2026, 8, 14, 15)
FIELDS = ("rainfall", "humidity", "pressure", "lag1", "lag2", "lag3")
LIMITS = {"rainfall": (0, None), "humidity": (0, 100), "pressure": (300, 1100),
          "lag1": (0, None), "lag2": (0, None), "lag3": (0, None)}
STEPS = {"rainfall": 5.0, "humidity": 2.0, "pressure": 5.0,
         "lag1": 5.0, "lag2": 5.0, "lag3": 5.0}
THRESHOLDS = {"rainfall": (50.0, 100.0, 150.0),
              "humidity": (85.0, 95.0), "pressure": (1000.0,)}


@dataclass(frozen=True)
class Scenario:
    rainfall: tuple[float, float, float, float] = (3.0, 6.0, 12.0, 52.0)
    humidity: float = 89.0
    pressure: float = 1005.0
    pressure_delta: float = -2.0
    humidity_delta: float = 3.0
    latitude: float = 30.3165
    longitude: float = 78.0322
    wind: float = 4.0
    temp: float = 19.0


def change(s: Scenario, field: str, value: float) -> Scenario:
    if field in {"rainfall", "lag1", "lag2", "lag3"}:
        index = {"rainfall": 3, "lag1": 2, "lag2": 1, "lag3": 0}[field]
        rainfall = list(s.rainfall)
        rainfall[index] = value
        return replace(s, rainfall=tuple(rainfall))
    if field in {"humidity", "pressure"}:
        return replace(s, **{field: value})
    raise ValueError(f"Unknown field: {field}")


def value(s: Scenario, field: str) -> float:
    return (s.rainfall[{"rainfall": 3, "lag1": 2, "lag2": 1, "lag3": 0}[field]]
            if field in {"rainfall", "lag1", "lag2", "lag3"} else getattr(s, field))


def bounded_change(s: Scenario, field: str, offset: float):
    low, high = LIMITS[field]
    target = value(s, field) + offset
    bounded = max(low, target)
    if high is not None:
        bounded = min(high, bounded)
    return change(s, field, bounded), bounded != target


def feature_inputs(s: Scenario):
    current, lag1, lag2, lag3 = split_rainfall_history(s.rainfall)
    frame = tabular_features(
        latitude=s.latitude, longitude=s.longitude, precip_mm=current,
        when=WHEN, rain_lags_mm=(lag1, lag2, lag3),
        humidity_pct=s.humidity, pressure_hpa=s.pressure,
        wind_ms=s.wind, temp_c=s.temp, pressure_delta_hpa=s.pressure_delta,
        humidity_delta_pct=s.humidity_delta,
    )
    sequence = rainfall_sequence(current, lag1, lag2, lag3)
    return frame, sequence


def _score_probability(output, name):
    array = np.asarray(output, dtype=float)
    if array.shape != (1, 2) or not np.isfinite(array).all():
        raise ValueError(f"{name} returned invalid predict_proba shape or values")
    probability = float(array[0, 1])
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} returned an out-of-range probability")
    return probability * 100.0


def _score_lstm(output):
    array = np.asarray(output, dtype=float)
    if array.shape != (1, 1) or not np.isfinite(array).all():
        raise ValueError("LSTM returned invalid shape or values")
    probability = float(array[0, 0])
    if not 0.0 <= probability <= 1.0:
        raise ValueError("LSTM returned an out-of-range probability")
    return probability * 100.0


def combined_score(s: Scenario, scores: dict[str, dict]) -> float | None:
    """Mirror app.predict_for_watchlist's hybrid score, without side effects."""
    if scores["rf"]["status"] != "ok":
        return None
    rf = scores["rf"]["score"]
    xgb_ok = scores["xgb"]["status"] == "ok"
    stack_ok = scores["stacking"]["status"] == "ok"
    lstm_ok = scores["lstm"]["status"] == "ok"
    xgb = scores["xgb"]["score"] if xgb_ok else rf
    stack = scores["stacking"]["score"] if stack_ok else None
    lstm = scores["lstm"]["score"] if lstm_ok else None
    if lstm is not None:
        if stack is not None:
            ml_score = 0.50 * lstm + 0.50 * stack
        elif xgb_ok:
            ml_score = 0.40 * lstm + 0.30 * xgb + 0.30 * rf
        else:
            ml_score = 0.60 * lstm + 0.40 * rf
    elif stack is not None:
        ml_score = stack
    elif xgb_ok:
        ml_score = 0.50 * xgb + 0.50 * rf
    else:
        ml_score = rf

    rain = s.rainfall[-1]
    heuristic = 0
    if rain > 150:
        heuristic += 50
    elif rain > 100:
        heuristic += 30
    elif rain > 50:
        heuristic += 15
    if s.humidity > 95:
        heuristic += 15
    elif s.humidity > 85:
        heuristic += 10
    if s.pressure < 1000:
        heuristic += 10
    # Synthetic scenarios contain no elevation; dashboard's missing elevation is 0.
    result = 0.6 * ml_score + 0.4 * min(heuristic, 100)
    if rain > 150 and s.humidity > 90:
        result = max(result, 90)
    return result


def evaluate(s: Scenario, models: dict) -> dict:
    """Return each estimator separately, plus the uncalibrated hybrid score."""
    frame, sequence = feature_inputs(s)  # never predict on invalid features
    scores = {}
    for name in ("rf", "xgb", "stacking", "lstm"):
        model = models.get(name)
        if model is None:
            scores[name] = {"status": "unavailable", "score": None}
            continue
        try:
            if name == "lstm":
                scaler = models.get("scaler")
                if scaler is None:
                    scores[name] = {"status": "unavailable", "score": None,
                                    "detail": "LSTM scaler unavailable"}
                    continue
                score = _score_lstm(model.predict(lstm_input(scaler, sequence), verbose=0))
            else:
                score = _score_probability(model.predict_proba(frame), name)
            scores[name] = {"status": "ok", "score": score}
        except (ValueError, TypeError, RuntimeError, FeatureContractError) as exc:
            scores[name] = {"status": "error", "score": None,
                            "detail": f"{type(exc).__name__}: {exc}"[:300]}
    hybrid = combined_score(s, scores)
    scores["combined"] = {"status": "ok" if hybrid is not None else "unavailable",
                          "score": hybrid}
    return scores


def seeded_scenarios(seed: int, count: int):
    if count < 1:
        raise ValueError("Scenario count must be >= 1")
    rng = np.random.default_rng(seed)
    scenarios = [Scenario()]
    for _ in range(count - 1):
        scenarios.append(Scenario(
            rainfall=tuple(float(x) for x in rng.uniform(0, 180, size=4)),
            humidity=float(rng.uniform(35, 99)),
            pressure=float(rng.uniform(960, 1040)),
            pressure_delta=float(rng.uniform(-8, 8)),
            humidity_delta=float(rng.uniform(-10, 10)),
        ))
    return scenarios


def _pair_row(group, scenario, field, offset, before, after, clipped=False):
    row = {"experiment": group, "scenario": scenario, "feature": field,
           "requested_offset": offset, "clipped": clipped}
    for name in ("rf", "xgb", "stacking", "lstm", "combined"):
        b, a = before[name], after[name]
        row[f"{name}_status"] = a["status"]
        row[f"{name}_before"] = b["score"]
        row[f"{name}_after"] = a["score"]
        row[f"{name}_abs_delta"] = (abs(a["score"] - b["score"])
                                    if a["score"] is not None and b["score"] is not None else None)
    return row


def run_experiments(models: dict, *, seed=17, count=5, scale=1.0,
                    jump_tolerance=5.0, steps=None, boundary_epsilon=0.01):
    if not isinstance(seed, int) or count < 1:
        raise ValueError("Seed must be an integer; scenario count must be positive")
    if not math.isfinite(scale) or scale <= 0 or not math.isfinite(jump_tolerance) or jump_tolerance < 0:
        raise ValueError("Scale must be positive and jump tolerance nonnegative")
    if not math.isfinite(boundary_epsilon) or not 0 < boundary_epsilon < 1:
        raise ValueError("Boundary epsilon must be between 0 and 1")
    deltas = dict(STEPS if steps is None else steps)
    if set(deltas) != set(FIELDS) or any(not math.isfinite(x) or x <= 0 for x in deltas.values()):
        raise ValueError("Every field requires a finite positive perturbation step")
    rows = []
    invalid = []
    scenarios = seeded_scenarios(seed, count)

    for index, original in enumerate(scenarios):
        base = evaluate(original, models)
        for field in FIELDS:
            for sign in (-1, 1):
                offset = sign * deltas[field] * scale
                altered, clipped = bounded_change(original, field, offset)
                assert abs(value(altered, field) - value(original, field)) <= abs(offset) + 1e-9
                row = _pair_row("single", index, field, offset, base, evaluate(altered, models), clipped)
                row["actual_offset"] = value(altered, field) - value(original, field)
                rows.append(row)
        for first, second in (("rainfall", "humidity"), ("rainfall", "pressure"),
                              ("rainfall", "lag1")):
            altered, clip_a = bounded_change(original, first, deltas[first] * scale)
            altered, clip_b = bounded_change(altered, second, deltas[second] * scale)
            row = _pair_row("joint", index, first + "+" + second, None,
                            base, evaluate(altered, models), clip_a or clip_b)
            row["actual_offset"] = None
            rows.append(row)

    # Probe both sides of known *heuristic* boundaries, not an assumed
    # monotonicity law for learned estimators.
    for field, thresholds in THRESHOLDS.items():
        for threshold in thresholds:
            base = scenarios[0]
            below = change(base, field, threshold - boundary_epsilon)
            above = change(base, field, threshold + boundary_epsilon)
            rows.append(_pair_row("threshold", 0, f"{field}@{threshold}", 2 * boundary_epsilon,
                                  evaluate(below, models), evaluate(above, models)))

    bad_inputs = (
        ("negative_rainfall", "rainfall", -1),
        ("humidity_over_100", "humidity", 101),
        ("pressure_below_contract", "pressure", 299),
        ("negative_lag", "lag1", -1),
        ("nan_pressure", "pressure", float("nan")),
    )
    for name, field, bad in bad_inputs:
        try:
            feature_inputs(change(scenarios[0], field, bad))
        except FeatureContractError as exc:
            invalid.append({"case": name, "status": "rejected", "reason": str(exc)})
        else:
            invalid.append({"case": name, "status": "accepted_unexpectedly"})
    for row in rows:
        row["discontinuities"] = [
            name for name in ("rf", "xgb", "stacking", "lstm", "combined")
            if row[f"{name}_abs_delta"] is not None
            and row[f"{name}_abs_delta"] > jump_tolerance
        ]
    availability = evaluate(scenarios[0], models)
    return {
        "experiment_type": "synthetic_feature_sensitivity_not_accuracy_or_calibration",
        "seed": seed, "scenario_count": count, "scale": scale,
        "jump_tolerance_score_points": jump_tolerance,
        "steps": deltas, "boundary_epsilon": boundary_epsilon,
        "feature_contract": TABULAR_V1.contract_id,
        "sequence_contract": RAINFALL_SEQUENCE_V1.contract_id,
        "model_availability": {k: {"status": v["status"], **({"detail": v["detail"]} if "detail" in v else {})}
                               for k, v in availability.items()},
        "perturbations": rows, "invalid_inputs": invalid,
    }


class FakeEstimator:
    """Deterministic demo only; never a claim about fitted model robustness."""
    def __init__(self, gain=1.0):
        self.gain = gain
        self.feature_names_in_ = np.array(TABULAR_V1.names, dtype=object)

    def predict_proba(self, frame):
        rain = float(frame["precip_hour"].iloc[0])
        humid = float(frame["humidity"].iloc[0])
        pressure = float(frame["pressure"].iloc[0])
        lag = float(frame["rain_lag1"].iloc[0])
        logit = self.gain * (0.018 * rain + 0.012 * (humid - 80)
                            - 0.009 * (pressure - 1000) + 0.003 * lag - 1.2)
        p = 1 / (1 + math.exp(-max(-50, min(50, logit))))
        return np.array([[1 - p, p]])


class FakeScaler:
    n_features_in_ = 4

    def transform(self, sequence):
        return np.asarray(sequence, dtype=float) / 200.0


class FakeLSTM:
    input_shape = (None, 4, 1)

    def predict(self, sequence, verbose=0):
        avg = float(np.mean(sequence))
        return np.array([[max(0, min(1, avg))]])


def demo_models():
    return {"rf": FakeEstimator(), "xgb": FakeEstimator(1.2),
            "stacking": FakeEstimator(0.8), "lstm": FakeLSTM(), "scaler": FakeScaler()}


def artifact_models(model_dir: Path):
    """Explicit opt-in: joblib/pickle artifacts must come from a trusted source."""
    import joblib

    def load(filename):
        path = model_dir / filename
        if not path.is_file():
            return None
        try:
            return joblib.load(path)
        except (OSError, ValueError, ImportError, ModuleNotFoundError) as exc:
            return None

    rf = load("rf_cloudburst_model.pkl")
    xgb = load("xgb_cloudburst_model.pkl")
    stacking = load("stacking_cloudburst_model.pkl")
    scaler = load("lstm_scaler.pkl")
    lstm = None
    keras_path = model_dir / "cloudburst_lstm_model.keras"
    if keras_path.is_file():
        try:
            from tensorflow.keras.models import load_model
            lstm = load_model(keras_path)
        except (ImportError, OSError, ValueError):
            lstm = None
    if rf is None:
        return {"rf": None, "xgb": xgb, "stacking": stacking, "lstm": lstm, "scaler": scaler}
    screened = screen_loaded_models(rf, xgb, stacking, lstm, scaler)
    return {"rf": screened.rf_model, "xgb": screened.xgb_model,
            "stacking": screened.stacking_model, "lstm": screened.lstm_model,
            "scaler": screened.lstm_scaler}


def export_results(report: dict, directory: Path, *, plots=True):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "stress_results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    rows = report["perturbations"]
    with (directory / "stress_results.csv").open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows({**row, "discontinuities": "|".join(row["discontinuities"])} for row in rows)
    if plots:
        # SVG is dependency-free and works even when the application's
        # Streamlit test suite replaces matplotlib with a lightweight stub.
        from html import escape

        for name in ("rf", "xgb", "stacking", "lstm", "combined"):
            magnitudes = [
                max((row[f"{name}_abs_delta"] for row in rows
                     if row["experiment"] == "single"
                     and row["feature"] == field
                     and row[f"{name}_abs_delta"] is not None), default=0.0)
                for field in FIELDS
            ]
            ceiling = max([1.0, *magnitudes])
            bars = []
            for index, (field, magnitude) in enumerate(zip(FIELDS, magnitudes)):
                x = 80 + index * 120
                height = 185 * magnitude / ceiling
                y = 245 - height
                bars.extend([
                    f'<rect x="{x}" y="{y:.2f}" width="72" height="{height:.2f}" fill="#64748b"/>',
                    f'<text x="{x + 36}" y="267" font-size="12" text-anchor="middle">{escape(field)}</text>',
                    f'<text x="{x + 36}" y="{y - 6:.2f}" font-size="12" text-anchor="middle">{magnitude:.2f}</text>',
                ])
            svg = "\n".join([
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 830 310" role="img">',
                f'<title>Seeded synthetic feature sensitivity: {escape(name)}</title>',
                '<rect width="830" height="310" fill="#ffffff"/>',
                '<text x="25" y="30" font-size="18" fill="#1f2937">Synthetic sensitivity (not accuracy)</text>',
                '<text x="25" y="49" font-size="12" fill="#374151">Max absolute score change (points)</text>',
                '<line x1="65" y1="245" x2="795" y2="245" stroke="#111827"/>',
                *bars,
                '</svg>',
            ])
            (directory / f"sensitivity_{name}.svg").write_text(svg + "\n", encoding="utf-8")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--scenarios", type=int, default=5)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--jump-tolerance", type=float, default=5.0)
    parser.add_argument("--boundary-epsilon", type=float, default=0.01)
    parser.add_argument("--output", type=Path, default=Path("artifacts/model_stress"))
    parser.add_argument("--model-dir", type=Path, help="Opt in to trusted saved models instead of fake estimators")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    models = artifact_models(args.model_dir) if args.model_dir else demo_models()
    report = run_experiments(models, seed=args.seed, count=args.scenarios,
                             scale=args.scale, jump_tolerance=args.jump_tolerance,
                             boundary_epsilon=args.boundary_epsilon)
    report["model_source"] = "trusted_saved_artifacts" if args.model_dir else "deterministic_fakes"
    export_results(report, args.output, plots=not args.no_plots)
    print(json.dumps({"output": str(args.output), "scenarios": args.scenarios,
                      "model_source": report["model_source"],
                      "invalid_rejected": sum(x["status"] == "rejected" for x in report["invalid_inputs"]),
                      "discontinuity_rows": sum(bool(r["discontinuities"]) for r in report["perturbations"])},
                     sort_keys=True))


if __name__ == "__main__":
    main()
