"""UI-independent cloudburst inference orchestration engine.

Extracts feature-contract validation, model invocation, ensemble aggregation,
rule-based risk scoring, confidence calculation, and lead-time scanning out of
Streamlit UI code. This module must never import ``streamlit``.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.prediction.feature_contract import (
    FeatureContractError,
    lstm_input,
    rainfall_sequence,
    tabular_features,
    tabular_features_from_weather,
)
from src.prediction.risk_utils import risk_label


class InferenceError(RuntimeError):
    """Raised when required inference inputs or the primary model fail."""


@dataclass(frozen=True)
class ModelBundle:
    """Loaded estimators used by the inference orchestration engine."""

    rf_model: Any
    xgb_model: Any = None
    stacking_model: Any = None
    lstm_model: Any = None
    lstm_scaler: Any = None


@dataclass(frozen=True)
class InferenceRequest:
    """Typed request for a single cloudburst risk evaluation."""

    weather: Mapping[str, Any]
    when: datetime
    precip_mm: float
    rain_lags_mm: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    include_cloud_and_wind: bool = True


@dataclass(frozen=True)
class ModelOutcome:
    """Execution status and optional probability for a single estimator."""

    name: str
    status: str  # "ok", "unavailable", or "failed"
    probability: Optional[float] = None
    reason: Optional[str] = None
    latency_ms: Optional[float] = None


@dataclass(frozen=True)
class InferenceResult:
    """Typed output of the hybrid ML + rule-based inference engine."""

    probability: float
    ml_probability: float
    rule_risk: float
    risk_band: str
    ensemble_mode: str
    confidence_score: float
    confidence_label: str
    confidence_color: str
    rf_prob: float
    xgb_prob: float
    stacking_prob: Optional[float]
    lstm_prob: Optional[float]
    model_outcomes: Dict[str, ModelOutcome]
    unavailable_models: Tuple[str, ...]


def calculate_confidence(
    rf_p: Optional[float],
    xgb_p: Optional[float],
    stack_p: Optional[float],
    lstm_p: Optional[float],
) -> Tuple[float, str, str]:
    """Compute ensemble agreement confidence score, label, and hex color."""
    preds = [p for p in (rf_p, xgb_p, stack_p, lstm_p) if p is not None]

    if len(preds) > 1:
        std_val = float(np.std(preds))
        conf = max(10.0, 100.0 - (std_val * 2.5))
    else:
        conf = 85.0

    if conf > 80:
        label = "High"
        color = "#059669"
    elif conf > 50:
        label = "Moderate"
        color = "#d97706"
    else:
        label = "Low"
        color = "#dc2626"

    return round(conf, 1), label, color


def compute_rule_risk(
    weather: Mapping[str, Any],
    precip_mm: float,
    *,
    include_cloud_and_wind: bool = True,
) -> float:
    """Compute the bounded 0-100 rule-based meteorological risk score."""
    rule = 0.0

    if precip_mm > 150:
        rule += 50
    elif precip_mm > 100:
        rule += 30
    elif precip_mm > 50:
        rule += 15

    humidity = weather["humidity"]
    if humidity > 95:
        rule += 15
    elif humidity > 85:
        rule += 10

    if weather["pressure"] < 1000:
        rule += 10

    if include_cloud_and_wind:
        cloud = weather.get("cloud", "—")
        if cloud != "—" and cloud is not None and cloud > 90:
            rule += 10
        wind = weather.get("wind", 0) or 0
        if wind > 8:
            rule += 5

    elev = weather.get("elevation", 0) or 0
    if 1000 <= elev <= 3000:
        rule += 12
    elif elev > 3000:
        rule += 5

    return float(min(rule, 100))


def _validate_unit_probability(raw_value: Any, model_name: str) -> float:
    try:
        value = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{model_name} returned non-numeric probability: {raw_value!r}") from exc

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{model_name} returned out-of-range probability: {value!r}")

    return value * 100.0


def _invoke_tabular_estimator(model: Any, frame: Any, name: str) -> ModelOutcome:
    if model is None:
        return ModelOutcome(name=name, status="unavailable", reason="Model not loaded")

    t0 = time.perf_counter()
    try:
        raw = model.predict_proba(frame)
        prob = _validate_unit_probability(raw[0][1], name)
    except Exception as exc:
        return ModelOutcome(name=name, status="failed", reason=str(exc))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ModelOutcome(name=name, status="ok", probability=prob, latency_ms=latency_ms)


def _invoke_lstm_estimator(
    lstm_model: Any, lstm_scaler: Any, seq: np.ndarray
) -> ModelOutcome:
    if lstm_model is None or lstm_scaler is None:
        return ModelOutcome(name="lstm", status="unavailable", reason="Model or scaler not loaded")

    t0 = time.perf_counter()
    try:
        seq_scaled = lstm_input(lstm_scaler, seq)
        raw = lstm_model.predict(seq_scaled, verbose=0)
        prob = _validate_unit_probability(raw[0][0], "lstm")
    except Exception as exc:
        return ModelOutcome(name="lstm", status="failed", reason=str(exc))

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ModelOutcome(name="lstm", status="ok", probability=prob, latency_ms=latency_ms)


def _aggregate_ml_probability(
    rf_prob: float,
    xgb_outcome: ModelOutcome,
    stack_outcome: ModelOutcome,
    lstm_outcome: ModelOutcome,
) -> Tuple[float, str]:
    lstm_prob = lstm_outcome.probability
    stack_prob = stack_outcome.probability
    xgb_prob = xgb_outcome.probability

    if lstm_prob is not None:
        if stack_prob is not None:
            return (0.50 * lstm_prob) + (0.50 * stack_prob), "meta_learner"
        if xgb_prob is not None:
            return (0.40 * lstm_prob) + (0.30 * xgb_prob) + (0.30 * rf_prob), "hybrid"
        return (0.60 * lstm_prob) + (0.40 * rf_prob), "lstm_rf"

    if stack_prob is not None:
        return stack_prob, "stacking"
    if xgb_prob is not None:
        return (0.50 * xgb_prob) + (0.50 * rf_prob), "rf_xgb"
    return rf_prob, "rf_only"


def run_inference(request: InferenceRequest, models: ModelBundle) -> InferenceResult:
    """Validate inputs against feature contracts, run available models, and aggregate risk."""
    if models.rf_model is None:
        raise InferenceError("Random Forest model is required for inference.")

    X = tabular_features_from_weather(
        request.weather,
        request.when,
        precip_mm=request.precip_mm,
        rain_lags_mm=request.rain_lags_mm,
        latitude=request.latitude,
        longitude=request.longitude,
    )
    seq = rainfall_sequence(request.precip_mm, *request.rain_lags_mm)

    rf_outcome = _invoke_tabular_estimator(models.rf_model, X, "rf")
    if rf_outcome.status != "ok" or rf_outcome.probability is None:
        raise InferenceError(f"Primary Random Forest inference failed: {rf_outcome.reason}")

    rf_prob = rf_outcome.probability
    xgb_outcome = _invoke_tabular_estimator(models.xgb_model, X, "xgb")
    stack_outcome = _invoke_tabular_estimator(models.stacking_model, X, "stacking")
    lstm_outcome = _invoke_lstm_estimator(models.lstm_model, models.lstm_scaler, seq)

    ml_prob, ensemble_mode = _aggregate_ml_probability(
        rf_prob, xgb_outcome, stack_outcome, lstm_outcome
    )

    rule_risk = compute_rule_risk(
        request.weather,
        request.precip_mm,
        include_cloud_and_wind=request.include_cloud_and_wind,
    )

    probability = 0.6 * ml_prob + 0.4 * rule_risk
    if request.precip_mm > 150 and request.weather["humidity"] > 90:
        probability = max(probability, 90.0)

    conf_score, conf_label, conf_color = calculate_confidence(
        rf_prob,
        xgb_outcome.probability,
        stack_outcome.probability,
        lstm_outcome.probability,
    )

    outcomes = {
        "rf": rf_outcome,
        "xgb": xgb_outcome,
        "stacking": stack_outcome,
        "lstm": lstm_outcome,
    }
    unavailable = tuple(
        name for name in ("xgb", "stacking", "lstm") if outcomes[name].status != "ok"
    )

    return InferenceResult(
        probability=probability,
        ml_probability=ml_prob,
        rule_risk=rule_risk,
        risk_band=risk_label(probability),
        ensemble_mode=ensemble_mode,
        confidence_score=conf_score,
        confidence_label=conf_label,
        confidence_color=conf_color,
        rf_prob=rf_prob,
        xgb_prob=xgb_outcome.probability if xgb_outcome.probability is not None else rf_prob,
        stacking_prob=stack_outcome.probability,
        lstm_prob=lstm_outcome.probability,
        model_outcomes=outcomes,
        unavailable_models=unavailable,
    )


def scan_lead_time_hours(
    *,
    weather: Mapping[str, Any],
    forecast: Sequence[Mapping[str, Any]],
    now: datetime,
    base_precip_mm: float,
    lag1_mm: float,
    lag2_mm: float,
    models: ModelBundle,
    threshold_pct: float = 75.0,
    max_hours: int = 12,
) -> Optional[int]:
    """Return the first forecast hour (1-indexed) where stacking risk exceeds threshold_pct."""
    if not forecast or models.stacking_model is None:
        return None

    for idx, f_hr in enumerate(forecast[:max_hours]):
        f_precip = f_hr.get("precip", 0)
        f_humid = f_hr.get("humidity", weather["humidity"])
        f_when = now + timedelta(hours=idx + 1)
        try:
            future_X = tabular_features(
                latitude=weather["lat"],
                longitude=weather["lon"],
                precip_mm=f_precip,
                when=f_when,
                rain_lags_mm=(base_precip_mm, lag1_mm, lag2_mm),
                humidity_pct=f_humid,
                pressure_hpa=weather["pressure"] - 2,
                wind_ms=weather["wind"],
                temp_c=weather["temp"],
                pressure_delta_hpa=-2.0,
                humidity_delta_pct=5.0,
            )
            rainfall_sequence(f_precip, base_precip_mm, lag1_mm, lag2_mm)
        except FeatureContractError as exc:
            print(f"[feature contract] lead-time scan stopped at forecast hour {idx + 1}: {exc}")
            break

        outcome = _invoke_tabular_estimator(models.stacking_model, future_X, "stacking")
        if outcome.status == "ok" and outcome.probability is not None and outcome.probability > threshold_pct:
            return idx + 1

    return None
