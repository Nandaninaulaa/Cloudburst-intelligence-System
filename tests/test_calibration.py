import json

import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_calibration import (
    PartitionOverlapError,
    assess_probabilities,
    build_report,
    ensure_disjoint_partitions,
    fit_and_compare,
    main,
    reliability_rows,
    synthetic_partitions,
)


def _calibrated_sample(seed: int = 1, size: int = 20000):
    rng = np.random.default_rng(seed)
    probabilities = rng.uniform(0.0, 1.0, size=size)
    labels = (rng.uniform(0.0, 1.0, size=size) < probabilities).astype(int)
    return labels, probabilities


def test_perfectly_calibrated_predictions_have_small_ece():
    labels, probabilities = _calibrated_sample()

    result = assess_probabilities(labels, probabilities, n_bins=10)

    assert result["expected_calibration_error"] < 0.02
    assert result["brier_score"] == pytest.approx(np.mean((probabilities - labels) ** 2))
    assert sum(item["count"] for item in result["reliability_bins"]) == labels.size


def test_poorly_calibrated_predictions_have_large_ece():
    labels, probabilities = _calibrated_sample()
    overconfident = np.where(probabilities >= 0.5, 0.99, 0.01)

    good = assess_probabilities(labels, probabilities)
    bad = assess_probabilities(labels, overconfident)

    assert bad["expected_calibration_error"] > 0.2
    assert bad["expected_calibration_error"] > good["expected_calibration_error"]
    assert bad["log_loss"] > good["log_loss"]


def test_empty_data_is_rejected():
    with pytest.raises(ValueError, match="No usable rows"):
        assess_probabilities([], [])


def test_rows_with_only_missing_values_are_rejected():
    with pytest.raises(ValueError, match="No usable rows"):
        assess_probabilities([np.nan, 1], [0.2, np.inf])


def test_missing_and_non_finite_rows_are_dropped_and_counted():
    result = assess_probabilities(
        [0, 1, np.nan, 1, 0],
        [0.1, 0.9, 0.5, np.nan, np.inf],
    )

    counts = result["sample_counts"]
    assert counts["input_rows"] == 5
    assert counts["used_rows"] == 2
    assert counts["dropped_missing_or_non_finite_label"] == 1
    assert counts["dropped_missing_or_non_finite_probability"] == 2


def test_out_of_range_probabilities_and_non_binary_labels_are_errors():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        assess_probabilities([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError, match="binary"):
        assess_probabilities([0, 2], [0.2, 0.8])


def test_boundary_probabilities_give_finite_metrics():
    result = assess_probabilities([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])

    assert result["brier_score"] == 0.0
    assert np.isfinite(result["log_loss"])
    assert result["expected_calibration_error"] == 0.0


def test_constant_predictions_are_flagged():
    result = assess_probabilities([0, 1, 0, 0], [0.25, 0.25, 0.25, 0.25])

    assert result["constant_predictions"] is True
    assert result["expected_calibration_error"] == pytest.approx(0.0)
    assert sum(1 for item in result["reliability_bins"] if item["count"]) == 1


def test_single_class_labels_are_flagged_not_hidden():
    result = assess_probabilities([0, 0, 0], [0.1, 0.2, 0.3])

    assert result["single_class"] is True
    assert result["event_prevalence"] == 0.0
    assert result["notes"]


def test_calibrators_are_skipped_when_calibration_partition_has_one_class():
    result = fit_and_compare([0, 0, 0], [0.1, 0.2, 0.3], [0, 1], [0.2, 0.8])

    for method in ("platt", "isotonic"):
        assert result["calibrated"][method]["status"] == "skipped"


def test_calibration_improves_an_overconfident_model():
    calibration, evaluation = synthetic_partitions(seed=3, size=4000)

    result = fit_and_compare(
        calibration["label"],
        calibration["probability"],
        evaluation["label"],
        evaluation["probability"],
    )

    before = result["uncalibrated"]["expected_calibration_error"]
    for method in ("platt", "isotonic"):
        after = result["calibrated"][method]["expected_calibration_error"]
        assert result["calibrated"][method]["status"] == "fitted"
        assert after < before


def test_calibrators_never_see_evaluation_labels():
    """Changing only the evaluation labels must not change the fitted calibrator."""
    calibration, evaluation = synthetic_partitions(seed=5, size=500)
    flipped = 1 - evaluation["label"]

    first = fit_and_compare(
        calibration["label"], calibration["probability"],
        evaluation["label"], evaluation["probability"],
    )
    second = fit_and_compare(
        calibration["label"], calibration["probability"],
        flipped, evaluation["probability"],
    )

    for method in ("platt", "isotonic"):
        assert first["calibrated"][method]["parameters"] == second["calibrated"][method]["parameters"]


def test_overlapping_partitions_fail_by_id():
    calibration = pd.DataFrame({"sample_id": ["a", "b"], "label": [0, 1], "probability": [0.1, 0.9]})
    evaluation = pd.DataFrame({"sample_id": ["b", "c"], "label": [1, 0], "probability": [0.9, 0.2]})

    with pytest.raises(PartitionOverlapError, match="overlap on 1 sample"):
        ensure_disjoint_partitions(calibration, evaluation, id_column="sample_id")
    with pytest.raises(PartitionOverlapError):
        build_report(calibration, evaluation, id_column="sample_id")


def test_overlapping_partitions_fail_by_row_hash_without_id():
    calibration = pd.DataFrame({"label": [0, 1], "probability": [0.1, 0.9]})
    evaluation = pd.DataFrame({"label": [1, 0], "probability": [0.9, 0.3]})

    with pytest.raises(PartitionOverlapError, match="identical rows"):
        ensure_disjoint_partitions(calibration, evaluation)


def test_disjoint_partitions_pass_and_duplicate_ids_are_rejected():
    calibration = pd.DataFrame({"sample_id": ["a", "b"], "label": [0, 1], "probability": [0.1, 0.9]})
    evaluation = pd.DataFrame({"sample_id": ["c", "d"], "label": [1, 0], "probability": [0.8, 0.2]})
    ensure_disjoint_partitions(calibration, evaluation, id_column="sample_id")

    duplicated = pd.DataFrame({"sample_id": ["c", "c"], "label": [1, 0], "probability": [0.8, 0.2]})
    with pytest.raises(ValueError, match="duplicate"):
        ensure_disjoint_partitions(calibration, duplicated, id_column="sample_id")


def test_report_records_identity_split_prevalence_and_notices():
    calibration, evaluation = synthetic_partitions(seed=7, size=300)

    report = build_report(
        calibration,
        evaluation,
        id_column="sample_id",
        model_name="stacking-v1",
        calibration_split="2024-validation",
        evaluation_split="2025-holdout",
        synthetic=True,
    )

    assert report["model"] == "stacking-v1"
    assert report["dataset"]["evaluation_split"] == "2025-holdout"
    assert report["dataset"]["synthetic"] is True
    assert 0.0 < report["event_prevalence_evaluation"] < 1.0
    assert any("does not establish real-world calibration" in notice for notice in report["notices"])
    methods = {row["method"] for row in reliability_rows(report)}
    assert methods == {"uncalibrated", "platt", "isotonic"}


def test_cli_synthetic_demo_is_deterministic(tmp_path, capsys):
    first = tmp_path / "first"
    second = tmp_path / "second"

    assert main(["--synthetic-demo", "--output-dir", str(first)]) == 0
    assert main(["--synthetic-demo", "--output-dir", str(second)]) == 0

    for name in ("synthetic-overconfident-calibration.json", "synthetic-overconfident-reliability.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()

    report = json.loads((first / "synthetic-overconfident-calibration.json").read_text(encoding="utf-8"))
    assert report["dataset"]["synthetic"] is True
    assert "does not establish real-world calibration" in capsys.readouterr().out


def test_cli_with_csv_files(tmp_path):
    calibration, evaluation = synthetic_partitions(seed=11, size=400)
    calibration_path = tmp_path / "calibration.csv"
    evaluation_path = tmp_path / "evaluation.csv"
    calibration.to_csv(calibration_path, index=False)
    evaluation.to_csv(evaluation_path, index=False)

    exit_code = main(
        [
            "--evaluation-data", str(evaluation_path),
            "--calibration-data", str(calibration_path),
            "--id-column", "sample_id",
            "--model-name", "rf",
            "--output-dir", str(tmp_path / "out"),
        ]
    )

    assert exit_code == 0
    report = json.loads((tmp_path / "out" / "rf-calibration.json").read_text(encoding="utf-8"))
    assert report["dataset"]["synthetic"] is False
    assert set(report["results"]["calibrated"]) == {"platt", "isotonic"}


def test_cli_rejects_overlapping_csv_files(tmp_path):
    calibration, _ = synthetic_partitions(seed=13, size=100)
    path = tmp_path / "same.csv"
    calibration.to_csv(path, index=False)

    with pytest.raises(PartitionOverlapError):
        main(
            [
                "--evaluation-data", str(path),
                "--calibration-data", str(path),
                "--id-column", "sample_id",
                "--output-dir", str(tmp_path / "out"),
            ]
        )


def test_cli_without_calibration_data_reports_uncalibrated_only(tmp_path):
    _, evaluation = synthetic_partitions(seed=17, size=200)
    path = tmp_path / "evaluation.csv"
    evaluation.to_csv(path, index=False)

    assert main(["--evaluation-data", str(path), "--output-dir", str(tmp_path / "out")]) == 0

    report = json.loads((tmp_path / "out" / "unspecified-calibration.json").read_text(encoding="utf-8"))
    assert report["results"]["calibrated"] == {}
    assert report["methods"] == []
