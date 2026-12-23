"""Offline probability-calibration diagnostics for raw model probabilities.

This script is an offline, experimental assessment tool. It reads ground-truth
labels and separately supplied *raw model probabilities*, reports how well those
probabilities are calibrated, and can compare them with Platt-scaled and
isotonic-calibrated probabilities.

Calibrators are fitted only on a separate calibration partition and applied to
an evaluation partition. The two partitions must not share any sample: the
script refuses to run when they overlap.

Nothing produced here is fed back into the dashboard. The dashboard's 0-100
value is a heuristic risk index, not a probability, and must not be passed in
as one.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.evaluate_temporal import calibration_summary  # noqa: E402

REPORT_VERSION = 1
CALIBRATION_METHODS = ("platt", "isotonic")
# Probabilities are clipped to [EPSILON, 1 - EPSILON] before the logit used by
# Platt scaling, so that exact 0 and 1 stay finite.
EPSILON = 1e-6

OFFLINE_NOTICE = (
    "Offline experimental diagnostic. These results are not used by the "
    "dashboard and are not an operational warning signal."
)
SYNTHETIC_NOTICE = (
    "This report was produced from synthetic data. It checks the arithmetic "
    "of the tool and does not establish real-world calibration."
)
HOLDOUT_NOTICE = (
    "These results describe calibration only if the evaluation partition is an "
    "untouched future-period holdout that was never used to train or select "
    "the model."
)


class PartitionOverlapError(ValueError):
    """Raised when calibration and evaluation partitions share samples."""


def clean_probability_inputs(
    y_true: Any,
    y_probability: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Validate labels and probabilities and drop unusable rows explicitly.

    Rows whose label or probability is missing or non-finite are dropped and
    counted. Labels other than 0/1 and probabilities outside [0, 1] are errors,
    because silently dropping them would hide a broken input file.
    """
    labels = pd.to_numeric(pd.Series(np.asarray(y_true).reshape(-1)), errors="coerce")
    probabilities = pd.to_numeric(
        pd.Series(np.asarray(y_probability).reshape(-1)), errors="coerce"
    )
    if labels.size != probabilities.size:
        raise ValueError("Labels and probabilities must have the same length.")

    label_values = labels.to_numpy(dtype=float)
    probability_values = probabilities.to_numpy(dtype=float)

    missing_label = ~np.isfinite(label_values)
    missing_probability = ~np.isfinite(probability_values)
    keep = ~(missing_label | missing_probability)

    kept_labels = label_values[keep]
    kept_probabilities = probability_values[keep]

    if not np.isin(kept_labels, [0.0, 1.0]).all():
        raise ValueError("Labels must contain only binary values 0 and 1.")
    if ((kept_probabilities < 0.0) | (kept_probabilities > 1.0)).any():
        raise ValueError("Probabilities must lie in [0, 1]; got a value outside that range.")

    counts = {
        "input_rows": int(label_values.size),
        "used_rows": int(keep.sum()),
        "dropped_missing_or_non_finite_label": int(missing_label.sum()),
        "dropped_missing_or_non_finite_probability": int(
            (missing_probability & ~missing_label).sum()
        ),
    }
    return kept_labels.astype(int), kept_probabilities, counts


def assess_probabilities(
    y_true: Any,
    y_probability: Any,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return Brier score, log loss, ECE, reliability bins and sample metadata.

    Raises ``ValueError`` when no usable rows remain. Single-class data is
    assessed but flagged, because calibration can only be judged loosely when
    every label is the same.
    """
    labels, probabilities, counts = clean_probability_inputs(y_true, y_probability)
    if labels.size == 0:
        raise ValueError("No usable rows: every label or probability is missing or non-finite.")

    summary = calibration_summary(labels, probabilities, n_bins=n_bins)
    positives = int(labels.sum())
    gaps = [item["absolute_gap"] for item in summary["bins"] if item["absolute_gap"] is not None]
    unique_probabilities = np.unique(probabilities)

    notes: list[str] = []
    single_class = positives in (0, labels.size)
    if single_class:
        notes.append(
            "All labels belong to one class. Brier score, log loss and ECE are still "
            "computed, but they cannot show whether events and non-events are separated."
        )
    if unique_probabilities.size == 1:
        notes.append(
            "Every probability is the same value. The reliability diagram has a single "
            "populated bin."
        )

    return {
        "sample_counts": counts,
        "positive_count": positives,
        "negative_count": int(labels.size - positives),
        "event_prevalence": float(positives / labels.size),
        "mean_predicted_probability": float(probabilities.mean()),
        "single_class": bool(single_class),
        "constant_predictions": bool(unique_probabilities.size == 1),
        "brier_score": summary["brier_score"],
        "log_loss": summary["log_loss"],
        "expected_calibration_error": summary["expected_calibration_error"],
        "maximum_calibration_error": float(max(gaps)) if gaps else 0.0,
        "bin_count": summary["bin_count"],
        "reliability_bins": summary["bins"],
        "notes": notes,
    }


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, EPSILON, 1.0 - EPSILON)
    return np.log(clipped / (1.0 - clipped))


class PlattCalibrator:
    """Logistic regression on the logit of the raw probability."""

    method = "platt"

    def __init__(self) -> None:
        self._model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)

    def fit(self, y_true: np.ndarray, y_probability: np.ndarray) -> "PlattCalibrator":
        self._model.fit(_logit(y_probability).reshape(-1, 1), y_true)
        return self

    def transform(self, y_probability: np.ndarray) -> np.ndarray:
        positive_column = list(self._model.classes_).index(1)
        return self._model.predict_proba(_logit(y_probability).reshape(-1, 1))[:, positive_column]

    def parameters(self) -> dict[str, float]:
        return {
            "slope": float(self._model.coef_[0][0]),
            "intercept": float(self._model.intercept_[0]),
        }


class IsotonicCalibrator:
    """Monotone, piecewise-constant mapping fitted with isotonic regression."""

    method = "isotonic"

    def __init__(self) -> None:
        self._model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(self, y_true: np.ndarray, y_probability: np.ndarray) -> "IsotonicCalibrator":
        self._model.fit(y_probability, y_true)
        return self

    def transform(self, y_probability: np.ndarray) -> np.ndarray:
        return np.clip(self._model.predict(y_probability), 0.0, 1.0)

    def parameters(self) -> dict[str, float]:
        return {"threshold_count": int(len(self._model.X_thresholds_))}


def make_calibrator(method: str) -> PlattCalibrator | IsotonicCalibrator:
    if method == "platt":
        return PlattCalibrator()
    if method == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"Unknown calibration method {method!r}; use one of {CALIBRATION_METHODS}.")


def sample_keys(frame: pd.DataFrame, id_column: str | None) -> pd.Series:
    """Return one key per row, used to prove the two partitions are disjoint.

    With an id column the key is the id. Without one, the key is a hash of the
    whole row, so an identical row in both partitions still counts as overlap.
    """
    if id_column:
        if id_column not in frame.columns:
            raise ValueError(f"Id column {id_column!r} is missing from a partition.")
        ids = frame[id_column]
        if ids.isna().any():
            raise ValueError(f"Id column {id_column!r} contains missing values.")
        if ids.duplicated().any():
            raise ValueError(f"Id column {id_column!r} contains duplicate values within a partition.")
        return ids.astype(str)

    columns = sorted(frame.columns)
    return frame[columns].apply(
        lambda row: hashlib.sha256(
            json.dumps([str(value) for value in row.tolist()]).encode("utf-8")
        ).hexdigest(),
        axis=1,
    )


def ensure_disjoint_partitions(
    calibration_frame: pd.DataFrame,
    evaluation_frame: pd.DataFrame,
    id_column: str | None = None,
) -> None:
    """Raise ``PartitionOverlapError`` if any sample is in both partitions."""
    calibration_keys = set(sample_keys(calibration_frame, id_column))
    evaluation_keys = set(sample_keys(evaluation_frame, id_column))
    shared = calibration_keys & evaluation_keys
    if shared:
        how = f"id column {id_column!r}" if id_column else "identical rows"
        raise PartitionOverlapError(
            f"Calibration and evaluation partitions overlap on {len(shared)} sample(s) "
            f"({how}). Calibrators must never be fitted on evaluation data."
        )


def fit_and_compare(
    calibration_labels: Any,
    calibration_probabilities: Any,
    evaluation_labels: Any,
    evaluation_probabilities: Any,
    methods: tuple[str, ...] = CALIBRATION_METHODS,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Fit each calibrator on the calibration partition and assess it on the evaluation one.

    The evaluation arrays are only ever passed to ``transform`` and to the
    metric functions, never to ``fit``.
    """
    fit_labels, fit_probabilities, fit_counts = clean_probability_inputs(
        calibration_labels, calibration_probabilities
    )
    eval_labels, eval_probabilities, _ = clean_probability_inputs(
        evaluation_labels, evaluation_probabilities
    )

    results: dict[str, Any] = {
        "uncalibrated": assess_probabilities(eval_labels, eval_probabilities, n_bins=n_bins),
        "calibrated": {},
        "calibration_partition": {
            "sample_counts": fit_counts,
            "positive_count": int(fit_labels.sum()),
            "negative_count": int(fit_labels.size - fit_labels.sum()),
        },
    }

    for method in methods:
        if fit_labels.size == 0:
            results["calibrated"][method] = {
                "status": "skipped",
                "reason": "The calibration partition has no usable rows.",
            }
            continue
        if np.unique(fit_labels).size < 2:
            results["calibrated"][method] = {
                "status": "skipped",
                "reason": "The calibration partition contains only one class, so a calibrator cannot be fitted.",
            }
            continue

        calibrator = make_calibrator(method).fit(fit_labels, fit_probabilities)
        calibrated = calibrator.transform(eval_probabilities)
        assessment = assess_probabilities(eval_labels, calibrated, n_bins=n_bins)
        assessment["status"] = "fitted"
        assessment["parameters"] = calibrator.parameters()
        results["calibrated"][method] = assessment

    return results


def build_report(
    calibration_frame: pd.DataFrame,
    evaluation_frame: pd.DataFrame,
    *,
    label_column: str = "label",
    probability_column: str = "probability",
    id_column: str | None = None,
    methods: tuple[str, ...] = CALIBRATION_METHODS,
    n_bins: int = 10,
    model_name: str = "unspecified",
    calibration_split: str = "calibration",
    evaluation_split: str = "evaluation",
    synthetic: bool = False,
) -> dict[str, Any]:
    """Check the partitions, run the comparison and attach provenance metadata."""
    for name, frame in (("calibration", calibration_frame), ("evaluation", evaluation_frame)):
        for column in (label_column, probability_column):
            if column not in frame.columns:
                raise ValueError(f"The {name} partition is missing the {column!r} column.")
    if evaluation_frame.empty:
        raise ValueError("The evaluation partition is empty.")

    ensure_disjoint_partitions(calibration_frame, evaluation_frame, id_column=id_column)

    comparison = fit_and_compare(
        calibration_frame[label_column],
        calibration_frame[probability_column],
        evaluation_frame[label_column],
        evaluation_frame[probability_column],
        methods=methods,
        n_bins=n_bins,
    )

    notices = [OFFLINE_NOTICE, SYNTHETIC_NOTICE if synthetic else HOLDOUT_NOTICE]
    return {
        "report_version": REPORT_VERSION,
        "model": model_name,
        "dataset": {
            "calibration_split": calibration_split,
            "evaluation_split": evaluation_split,
            "synthetic": bool(synthetic),
            "partition_overlap_checked_by": id_column or "row hash",
        },
        "event_prevalence_evaluation": comparison["uncalibrated"]["event_prevalence"],
        "methods": list(methods),
        "bin_count": n_bins,
        "results": comparison,
        "notices": notices,
    }


def reliability_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten reliability bins of every method into rows for a CSV file."""
    rows: list[dict[str, Any]] = []
    sections = [("uncalibrated", report["results"]["uncalibrated"])]
    sections += list(report["results"]["calibrated"].items())
    for method, section in sections:
        for item in section.get("reliability_bins", []):
            rows.append(
                {
                    "model": report["model"],
                    "evaluation_split": report["dataset"]["evaluation_split"],
                    "method": method,
                    "bin_lower": round(item["lower"], 10),
                    "bin_upper": round(item["upper"], 10),
                    "count": item["count"],
                    "mean_predicted_probability": item["mean_predicted_probability"],
                    "observed_positive_rate": item["observed_positive_rate"],
                }
            )
    return rows


def write_outputs(report: dict[str, Any], output_dir: Path, stem: str) -> tuple[Path, Path]:
    """Write the JSON report and the reliability CSV, deterministically."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{stem}-calibration.json"
    csv_path = output_dir / f"{stem}-reliability.csv"

    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows = reliability_rows(report)
    fieldnames = [
        "model",
        "evaluation_split",
        "method",
        "bin_lower",
        "bin_upper",
        "count",
        "mean_predicted_probability",
        "observed_positive_rate",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if value is None else value for key, value in row.items()})
    return json_path, csv_path


def synthetic_partitions(seed: int = 0, size: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make an over-confident synthetic model for a self-check of the tool.

    The true event rate is ``p``, but the "model" reports ``p ** 0.5``, so it
    is systematically too high. Calibration should pull it back down.
    """
    rng = np.random.default_rng(seed)
    true_probability = rng.uniform(0.0, 1.0, size=2 * size) ** 2
    labels = (rng.uniform(0.0, 1.0, size=2 * size) < true_probability).astype(int)
    reported = np.sqrt(true_probability)
    frame = pd.DataFrame(
        {
            "sample_id": [f"synthetic-{index}" for index in range(2 * size)],
            "label": labels,
            "probability": reported,
        }
    )
    return frame.iloc[:size].reset_index(drop=True), frame.iloc[size:].reset_index(drop=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluation-data", help="CSV with labels and raw model probabilities to assess.")
    source.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Use built-in synthetic data to check the tool. Does not establish real-world calibration.",
    )
    parser.add_argument(
        "--calibration-data",
        help="Separate CSV used only to fit calibrators. Without it, only uncalibrated metrics are reported.",
    )
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--probability-column", default="probability")
    parser.add_argument(
        "--id-column",
        default=None,
        help="Column with a unique sample id, used to check the partitions are disjoint. "
        "Without it, whole rows are compared.",
    )
    parser.add_argument("--methods", nargs="+", choices=CALIBRATION_METHODS, default=list(CALIBRATION_METHODS))
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--model-name", default="unspecified", help="Model identity to record in the report.")
    parser.add_argument("--calibration-split", default="calibration", help="Name of the calibration split.")
    parser.add_argument("--evaluation-split", default="evaluation", help="Name of the evaluation split.")
    parser.add_argument("--output-dir", default="reports")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_demo and args.calibration_data:
        raise SystemExit("--synthetic-demo makes its own partitions; do not pass --calibration-data with it.")

    if args.synthetic_demo:
        calibration_frame, evaluation_frame = synthetic_partitions()
        id_column = "sample_id"
        model_name = args.model_name if args.model_name != "unspecified" else "synthetic-overconfident"
        methods = tuple(args.methods)
    else:
        evaluation_frame = pd.read_csv(args.evaluation_data)
        if args.calibration_data:
            calibration_frame = pd.read_csv(args.calibration_data)
            methods = tuple(args.methods)
        else:
            calibration_frame = evaluation_frame.iloc[0:0]
            methods = ()
        id_column = args.id_column
        model_name = args.model_name

    report = build_report(
        calibration_frame,
        evaluation_frame,
        label_column=args.label_column,
        probability_column=args.probability_column,
        id_column=id_column,
        methods=methods,
        n_bins=args.bins,
        model_name=model_name,
        calibration_split=args.calibration_split,
        evaluation_split=args.evaluation_split,
        synthetic=args.synthetic_demo,
    )

    stem = "".join(character if character.isalnum() or character in "-_" else "-" for character in model_name)
    json_path, csv_path = write_outputs(report, Path(args.output_dir), stem)

    uncalibrated = report["results"]["uncalibrated"]
    print(f"Calibration JSON: {json_path}")
    print(f"Reliability CSV: {csv_path}")
    print(f"Uncalibrated ECE: {uncalibrated['expected_calibration_error']:.6f}")
    for method, section in report["results"]["calibrated"].items():
        if section.get("status") == "fitted":
            print(f"{method} ECE: {section['expected_calibration_error']:.6f}")
        else:
            print(f"{method}: skipped ({section['reason']})")
    for notice in report["notices"]:
        print(f"Note: {notice}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
