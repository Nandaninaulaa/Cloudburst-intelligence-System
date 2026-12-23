import ast
from datetime import datetime, timezone
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.prediction.feature_contract import FeatureContractError
from src.prediction.inference import (
    InferenceError,
    InferenceRequest,
    InferenceResult,
    ModelBundle,
    calculate_confidence,
    compute_rule_risk,
    run_inference,
    scan_lead_time_hours,
)
from src.prediction.risk_utils import risk_label


NOW = datetime(2026, 7, 15, 14, 0, tzinfo=timezone.utc)

DEMO_WEATHER = {
    "lat": 30.73,
    "lon": 79.07,
    "temp": 18.5,
    "humidity": 88.0,
    "pressure": 996.0,
    "wind": 9.5,
    "cloud": 94.0,
    "precip": 60.0,
    "elevation": 1850.0,
    "pressure_delta": -1.5,
    "humidity_delta": 4.0,
}


class FakeTabularModel:
    def __init__(self, prob_one, *, exc=None):
        self._prob_one = prob_one
        self._exc = exc

    def predict_proba(self, _frame):
        if self._exc is not None:
            raise self._exc
        return np.array([[1.0 - self._prob_one, self._prob_one]], dtype=float)


class FakeScaler:
    def transform(self, array):
        return np.asarray(array, dtype=float) / 100.0


class FakeLSTM:
    def __init__(self, prob, *, exc=None):
        self._prob = prob
        self._exc = exc

    def predict(self, _seq, verbose=0):
        if self._exc is not None:
            raise self._exc
        return np.array([[self._prob]], dtype=float)


class MalformedModel:
    def __init__(self, payload):
        self._payload = payload

    def predict_proba(self, _frame):
        return self._payload

    def predict(self, _seq, verbose=0):
        return self._payload


def test_inference_module_has_no_streamlit_import():
    source = Path("src/prediction/inference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "streamlit" not in imported
    assert "src.prediction.inference" in sys.modules


def test_golden_parity_for_demo_inputs_across_ensembles():
    rf = FakeTabularModel(0.20)
    xgb = FakeTabularModel(0.40)
    stack = FakeTabularModel(0.60)
    lstm = FakeLSTM(0.80)
    scaler = FakeScaler()

    expected_full_rule = 15 + 10 + 10 + 10 + 5 + 12  # 62
    assert compute_rule_risk(DEMO_WEATHER, 60.0, include_cloud_and_wind=True) == expected_full_rule
    assert compute_rule_risk(DEMO_WEATHER, 60.0, include_cloud_and_wind=False) == 47.0

    cases = [
        (ModelBundle(rf, xgb, stack, lstm, scaler), "meta_learner", 0.50 * 80.0 + 0.50 * 60.0, ()),
        (ModelBundle(rf, xgb, None, lstm, scaler), "hybrid", 0.40 * 80.0 + 0.30 * 40.0 + 0.30 * 20.0, ("stacking",)),
        (ModelBundle(rf, None, None, lstm, scaler), "lstm_rf", 0.60 * 80.0 + 0.40 * 20.0, ("xgb", "stacking")),
        (ModelBundle(rf, xgb, stack, None, None), "stacking", 60.0, ("lstm",)),
        (ModelBundle(rf, xgb, None, None, None), "rf_xgb", 0.50 * 40.0 + 0.50 * 20.0, ("stacking", "lstm")),
        (ModelBundle(rf, None, None, None, None), "rf_only", 20.0, ("xgb", "stacking", "lstm")),
    ]

    req = InferenceRequest(
        weather=DEMO_WEATHER,
        when=NOW,
        precip_mm=60.0,
        rain_lags_mm=(10.0, 5.0, 2.0),
        include_cloud_and_wind=True,
    )

    for bundle, expected_mode, expected_ml, expected_unavail in cases:
        res = run_inference(req, bundle)
        assert isinstance(res, InferenceResult)
        assert res.ensemble_mode == expected_mode
        assert res.ml_probability == pytest.approx(expected_ml)
        expected_prob = 0.6 * expected_ml + 0.4 * expected_full_rule
        assert res.probability == pytest.approx(expected_prob)
        assert res.risk_band == risk_label(expected_prob)
        assert res.unavailable_models == expected_unavail


def test_hard_override_and_risk_bands_preserved():
    extreme_wx = dict(DEMO_WEATHER, humidity=92.0, precip=160.0)
    req = InferenceRequest(weather=extreme_wx, when=NOW, precip_mm=160.0)
    res = run_inference(req, ModelBundle(rf_model=FakeTabularModel(0.05)))
    assert res.probability >= 90.0
    assert res.risk_band == "SEVERE"


def test_partial_failures_and_malformed_outputs_expose_unavailable_models():
    rf = FakeTabularModel(0.30)
    broken_xgb = FakeTabularModel(0.50, exc=RuntimeError("xgb crashed"))
    nan_stack = MalformedModel(np.array([[0.5, float("nan")]]))
    oob_lstm = MalformedModel(np.array([[1.4]]))

    req = InferenceRequest(weather=DEMO_WEATHER, when=NOW, precip_mm=60.0)
    res = run_inference(
        req,
        ModelBundle(
            rf_model=rf,
            xgb_model=broken_xgb,
            stacking_model=nan_stack,
            lstm_model=oob_lstm,
            lstm_scaler=FakeScaler(),
        ),
    )

    assert res.ensemble_mode == "rf_only"
    assert res.ml_probability == pytest.approx(30.0)
    assert res.unavailable_models == ("xgb", "stacking", "lstm")
    assert res.model_outcomes["xgb"].status == "failed"
    assert "xgb crashed" in res.model_outcomes["xgb"].reason
    assert res.model_outcomes["stacking"].status == "failed"
    assert res.model_outcomes["lstm"].status == "failed"
    assert res.confidence_score == calculate_confidence(30.0, None, None, None)[0]


def test_missing_or_failing_primary_rf_raises_inference_error():
    req = InferenceRequest(weather=DEMO_WEATHER, when=NOW, precip_mm=60.0)

    with pytest.raises(InferenceError, match="required"):
        run_inference(req, ModelBundle(rf_model=None))

    with pytest.raises(InferenceError, match="Primary Random Forest"):
        run_inference(req, ModelBundle(rf_model=MalformedModel("not-an-array")))


def test_invalid_weather_inputs_raise_feature_contract_error():
    bad_wx = dict(DEMO_WEATHER, humidity=150.0)
    req = InferenceRequest(weather=bad_wx, when=NOW, precip_mm=60.0)
    with pytest.raises(FeatureContractError):
        run_inference(req, ModelBundle(rf_model=FakeTabularModel(0.2)))


def test_scan_lead_time_hours_returns_first_exceeding_hour():
    class HourThresholdStack:
        def predict_proba(self, frame):
            precip = float(frame.iloc[0]["precip_hour"])
            return np.array([[0.1, 0.9]] if precip >= 80.0 else [[0.8, 0.2]])

    forecast = [
        {"precip": 10.0, "humidity": 80.0},
        {"precip": 85.0, "humidity": 90.0},
        {"precip": 90.0, "humidity": 95.0},
    ]
    models = ModelBundle(rf_model=FakeTabularModel(0.2), stacking_model=HourThresholdStack())
    assert (
        scan_lead_time_hours(
            weather=DEMO_WEATHER,
            forecast=forecast,
            now=NOW,
            base_precip_mm=60.0,
            lag1_mm=10.0,
            lag2_mm=5.0,
            models=models,
        )
        == 2
    )
    assert (
        scan_lead_time_hours(
            weather=DEMO_WEATHER,
            forecast=[{"precip": 10.0, "humidity": 80.0}],
            now=NOW,
            base_precip_mm=60.0,
            lag1_mm=10.0,
            lag2_mm=5.0,
            models=models,
        )
        is None
    )
