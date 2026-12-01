"""Tests for per-model prediction breakdown (issue #31)."""

from __future__ import annotations

import numpy as np
import pytest

from src.prediction.model_breakdown import (
    render_model_breakdown_html,
    run_per_model_predictions,
)


class _FakeTabularModel:
    def __init__(self, prob: float):
        self._prob = prob

    def predict_proba(self, X):
        return np.array([[1.0 - self._prob, self._prob]])


class _FailingTabularModel:
    def predict_proba(self, X):
        raise RuntimeError("estimator crashed")


class _FakeLstmModel:
    def __init__(self, prob: float):
        self._prob = prob

    def predict(self, X, verbose=0):
        return np.array([[self._prob]])


class _FailingLstmModel:
    def predict(self, X, verbose=0):
        raise ValueError("shape mismatch")


def _identity_lstm_input(scaler, seq):
    return np.asarray(seq)


def test_all_models_available():
    breakdown = run_per_model_predictions(
        X_rf=np.zeros((1, 10)),
        rain_seq=[1.0, 2.0, 3.0, 4.0],
        rf_model=_FakeTabularModel(0.25),
        xgb_model=_FakeTabularModel(0.40),
        stacking_model=_FakeTabularModel(0.55),
        lstm_model=_FakeLstmModel(0.70),
        lstm_scaler=object(),
        lstm_input_fn=_identity_lstm_input,
    )

    assert breakdown["rf"].available is True
    assert breakdown["rf"].score == pytest.approx(25.0)
    assert breakdown["xgb"].available is True
    assert breakdown["xgb"].score == pytest.approx(40.0)
    assert breakdown["stacking"].available is True
    assert breakdown["stacking"].score == pytest.approx(55.0)
    assert breakdown["lstm"].available is True
    assert breakdown["lstm"].score == pytest.approx(70.0)


def test_partial_availability_never_copies_fallback_score():
    breakdown = run_per_model_predictions(
        X_rf=np.zeros((1, 10)),
        rain_seq=[1.0, 2.0, 3.0, 4.0],
        rf_model=_FakeTabularModel(0.62),
        xgb_model=None,
        stacking_model=None,
        lstm_model=_FakeLstmModel(0.45),
        lstm_scaler=None,  # missing scaler makes LSTM unavailable
        lstm_input_fn=_identity_lstm_input,
    )

    assert breakdown["rf"].available is True
    assert breakdown["rf"].score == 62.0

    for key in ("xgb", "stacking", "lstm"):
        assert breakdown[key].available is False
        assert breakdown[key].score is None
        assert breakdown[key].status == "unavailable"


def test_failed_estimators_are_marked_failed_without_breaking_others():
    breakdown = run_per_model_predictions(
        X_rf=np.zeros((1, 10)),
        rain_seq=[1.0, 2.0, 3.0, 4.0],
        rf_model=_FakeTabularModel(0.30),
        xgb_model=_FailingTabularModel(),
        stacking_model=_FakeTabularModel(0.50),
        lstm_model=_FailingLstmModel(),
        lstm_scaler=object(),
        lstm_input_fn=_identity_lstm_input,
    )

    assert breakdown["rf"].available is True
    assert breakdown["rf"].score == 30.0
    assert breakdown["stacking"].available is True
    assert breakdown["stacking"].score == 50.0

    assert breakdown["xgb"].available is False
    assert breakdown["xgb"].score is None
    assert breakdown["xgb"].status == "failed"

    assert breakdown["lstm"].available is False
    assert breakdown["lstm"].score is None
    assert breakdown["lstm"].status == "failed"


def test_rendered_html_distinguishes_models_hybrid_index_and_agreement_disclaimer():
    breakdown = run_per_model_predictions(
        X_rf=np.zeros((1, 10)),
        rain_seq=[1.0, 2.0, 3.0, 4.0],
        rf_model=_FakeTabularModel(0.25),
        xgb_model=None,
        stacking_model=_FailingTabularModel(),
        lstm_model=_FakeLstmModel(0.70),
        lstm_scaler=object(),
        lstm_input_fn=_identity_lstm_input,
    )

    html = render_model_breakdown_html(
        breakdown,
        hybrid_index=48.5,
        agreement_score=65.0,
        agreement_label="Moderate",
        agreement_color="#d97706",
    )

    assert "Random Forest" in html
    assert "25.0/100" in html
    assert "XGBoost" in html
    assert "Unavailable" in html
    assert "Stacking Meta-Learner" in html
    assert "Unavailable (failed)" in html
    assert "Attention-LSTM" in html
    assert "70.0/100" in html
    assert "Hybrid Model Risk Index: 48.5/100" in html
    assert "not a calibrated event probability" in html
    assert "not a statistical confidence interval" in html
