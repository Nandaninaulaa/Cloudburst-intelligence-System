"""Deterministic offline robustness checks; no real model weights or network."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.stress_test_models import (
    FIELDS, LIMITS, Scenario, bounded_change, change, combined_score,
    demo_models, evaluate, export_results, feature_inputs,
    run_experiments, seeded_scenarios, value,
)
from src.prediction.feature_contract import FeatureContractError, TABULAR_V1


def test_seeded_scenarios_are_repeatable_and_seed_sensitive():
    assert seeded_scenarios(12, 5) == seeded_scenarios(12, 5)
    assert seeded_scenarios(12, 5) != seeded_scenarios(13, 5)


def test_perturbations_clamp_at_feature_contract_limits():
    case = Scenario(rainfall=(0.0, 0.0, 0.0, 0.0), humidity=99.5, pressure=301)
    for field, offset, expected, clipped in [
        ("rainfall", -5, 0, True), ("lag1", -5, 0, True),
        ("humidity", 3, 100, True), ("pressure", -5, 300, True),
        ("lag2", 5, 5, False),
    ]:
        changed, was_clipped = bounded_change(case, field, offset)
        assert value(changed, field) == expected
        assert was_clipped == clipped
        frame, sequence = feature_inputs(changed)
        assert TABULAR_V1.validate_frame(frame) is frame
        assert sequence.shape == (1, 4)
    assert set(LIMITS) == set(FIELDS)


def test_fake_estimators_and_combined_score_are_reported_separately():
    scores = evaluate(Scenario(), demo_models())
    assert set(scores) == {"rf", "xgb", "stacking", "lstm", "combined"}
    assert all(v["status"] == "ok" for v in scores.values())
    assert all(0 <= v["score"] <= 100 for v in scores.values())
    assert scores["combined"]["score"] == pytest.approx(combined_score(Scenario(), scores))


def test_no_model_or_scaler_is_reported_without_silent_fake_scores():
    scores = evaluate(Scenario(), {"rf": None, "xgb": None, "stacking": None, "lstm": None})
    assert scores["rf"] == {"status": "unavailable", "score": None}
    assert scores["combined"]["status"] == "unavailable"
    models = demo_models()
    models["scaler"] = None
    scores = evaluate(Scenario(), models)
    assert scores["lstm"]["status"] == "unavailable"
    assert scores["combined"]["status"] == "ok"


def test_invalid_estimator_probability_is_not_used_by_combined_score():
    class InvalidEstimator:
        def predict_proba(self, frame):
            return np.array([[0.0, 1.5]])

    models = demo_models()
    models["xgb"] = InvalidEstimator()
    scores = evaluate(Scenario(), models)
    assert scores["xgb"]["status"] == "error"
    assert scores["xgb"]["score"] is None
    assert scores["combined"]["status"] == "ok"


def test_stress_outputs_are_repeatable_and_include_joint_and_threshold_probes():
    left = run_experiments(demo_models(), seed=123, count=3, jump_tolerance=1)
    right = run_experiments(demo_models(), seed=123, count=3, jump_tolerance=1)
    assert left == right
    rows = left["perturbations"]
    assert sum(r["experiment"] == "single" for r in rows) == 3 * len(FIELDS) * 2
    assert sum(r["experiment"] == "joint" for r in rows) == 3 * 3
    assert sum(r["experiment"] == "threshold" for r in rows) == 6
    assert {r["feature"] for r in rows if r["experiment"] == "threshold"} == {
        "rainfall@50.0", "rainfall@100.0", "rainfall@150.0",
        "humidity@85.0", "humidity@95.0", "pressure@1000.0",
    }
    for row in rows:
        if row["experiment"] == "single":
            assert abs(row["actual_offset"]) <= abs(row["requested_offset"]) + 1e-9
        assert set(row["discontinuities"]) <= {"rf", "xgb", "stacking", "lstm", "combined"}


def test_threshold_crossing_can_detect_a_hybrid_score_jump_without_monotonicity_assumptions():
    report = run_experiments(demo_models(), count=1, boundary_epsilon=0.0001,
                             jump_tolerance=3.0)
    threshold = next(row for row in report["perturbations"]
                     if row["feature"] == "rainfall@150.0")
    assert "combined" in threshold["discontinuities"]
    assert threshold["combined_abs_delta"] > 3.0
    # We only flag abrupt changes; a model is not required to be monotone.


def test_invalid_inputs_are_rejected_before_any_estimator_is_called():
    class NeverPredict:
        def predict_proba(self, frame):
            raise AssertionError("Must not predict invalid features")

    models = {"rf": NeverPredict()}
    for field, invalid in [("rainfall", -1), ("lag3", -1),
                           ("humidity", 101), ("pressure", 299),
                           ("pressure", float("nan"))]:
        with pytest.raises(FeatureContractError):
            evaluate(change(Scenario(), field, invalid), models)
    report = run_experiments(demo_models(), count=1)
    assert len(report["invalid_inputs"]) == 5
    assert {item["status"] for item in report["invalid_inputs"]} == {"rejected"}


@pytest.mark.parametrize("settings", [
    {"scale": 0}, {"scale": float("nan")},
    {"jump_tolerance": -1}, {"boundary_epsilon": 0},
    {"boundary_epsilon": 1}, {"count": 0},
    {"steps": {"rainfall": 3}},
])
def test_invalid_configuration_is_rejected(settings):
    with pytest.raises(ValueError):
        run_experiments(demo_models(), **settings)


def test_export_writes_machine_readable_files_and_local_plots(tmp_path):
    report = run_experiments(demo_models(), count=2)
    export_results(report, tmp_path, plots=True)
    loaded = json.loads((tmp_path / "stress_results.json").read_text(encoding="utf-8"))
    assert loaded == report
    text = (tmp_path / "stress_results.csv").read_text(encoding="utf-8")
    assert "experiment,scenario,feature" in text
    assert "threshold" in text
    for name in ("rf", "xgb", "stacking", "lstm", "combined"):
        path = tmp_path / f"sensitivity_{name}.svg"
        assert path.exists() and path.stat().st_size > 100
        assert "<svg" in path.read_text(encoding="utf-8")


def test_missing_models_remain_visible_in_export(tmp_path):
    report = run_experiments({"rf": None}, count=1)
    assert report["model_availability"]["rf"]["status"] == "unavailable"
    assert report["model_availability"]["combined"]["status"] == "unavailable"
    assert all(row["combined_abs_delta"] is None for row in report["perturbations"])
    export_results(report, tmp_path, plots=False)
    assert not list(tmp_path.glob("*.svg"))
