"""Per-model prediction breakdown and transparency formatting (issue #31).

Runs each available estimator independently, never copies a fallback score
from another model into an unavailable/failed model's slot, and formats a
compact dashboard breakdown distinguishing individual raw model outputs from
the hybrid model risk index.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class ModelPredictionResult:
    """Raw inference outcome for a single estimator."""

    key: str
    name: str
    available: bool
    score: Optional[float]  # 0-100 raw model output, or None if unavailable/failed
    status: str             # "available", "unavailable", or "failed"
    detail: str = ""


def _safe_predict_tabular(model: Any, X: Any) -> float:
    return float(model.predict_proba(X)[0][1] * 100.0)


def run_per_model_predictions(
    X_rf: Any,
    rain_seq: Any,
    rf_model: Any,
    xgb_model: Any = None,
    stacking_model: Any = None,
    lstm_model: Any = None,
    lstm_scaler: Any = None,
    lstm_input_fn: Optional[Callable[[Any, Any], Any]] = None,
) -> Dict[str, ModelPredictionResult]:
    """Run each estimator independently and return a dict keyed by model id.

    Missing (``None``) or failing estimators are marked ``unavailable`` or
    ``failed`` with ``score=None``. No fallback value from another model is
    ever placed into an unavailable estimator's result.
    """
    results: Dict[str, ModelPredictionResult] = {}

    for key, name, model in (
        ("rf", "Random Forest", rf_model),
        ("xgb", "XGBoost", xgb_model),
        ("stacking", "Stacking Meta-Learner", stacking_model),
    ):
        if model is None:
            results[key] = ModelPredictionResult(
                key=key,
                name=name,
                available=False,
                score=None,
                status="unavailable",
                detail="Model artifact not loaded",
            )
            continue
        try:
            score = _safe_predict_tabular(model, X_rf)
            results[key] = ModelPredictionResult(
                key=key,
                name=name,
                available=True,
                score=score,
                status="available",
            )
        except Exception as exc:
            results[key] = ModelPredictionResult(
                key=key,
                name=name,
                available=False,
                score=None,
                status="failed",
                detail=str(exc),
            )

    # Attention-LSTM requires both model and scaler
    if lstm_model is None or lstm_scaler is None or lstm_input_fn is None:
        results["lstm"] = ModelPredictionResult(
            key="lstm",
            name="Attention-LSTM",
            available=False,
            score=None,
            status="unavailable",
            detail="Model or scaler artifact not loaded",
        )
    else:
        try:
            lstm_3d = lstm_input_fn(lstm_scaler, rain_seq)
            score = float(lstm_model.predict(lstm_3d, verbose=0)[0][0] * 100.0)
            results["lstm"] = ModelPredictionResult(
                key="lstm",
                name="Attention-LSTM",
                available=True,
                score=score,
                status="available",
            )
        except Exception as exc:
            results["lstm"] = ModelPredictionResult(
                key="lstm",
                name="Attention-LSTM",
                available=False,
                score=None,
                status="failed",
                detail=str(exc),
            )

    return results


def render_model_breakdown_html(
    breakdown: Dict[str, ModelPredictionResult],
    hybrid_index: float,
    agreement_score: float,
    agreement_label: str,
    agreement_color: str,
) -> str:
    """Render a compact HTML card showing per-model raw outputs vs hybrid index."""
    order: List[str] = ["rf", "xgb", "stacking", "lstm"]
    rows_html = []
    for key in order:
        item = breakdown[key]
        if item.available and item.score is not None:
            val_html = (
                f'<span style="font-family:\'JetBrains Mono\',monospace;'
                f'font-weight:700;color:#0f172a;">{item.score:.1f}/100</span>'
            )
            badge_html = (
                '<span style="background:#d1fae5;color:#059669;font-size:0.62rem;'
                'font-weight:700;padding:0.12rem 0.45rem;border-radius:99px;">RAN</span>'
            )
        elif item.status == "failed":
            val_html = '<span style="color:#dc2626;font-size:0.75rem;font-weight:600;">Unavailable (failed)</span>'
            badge_html = (
                '<span style="background:#fee2e2;color:#dc2626;font-size:0.62rem;'
                'font-weight:700;padding:0.12rem 0.45rem;border-radius:99px;">FAILED</span>'
            )
        else:
            val_html = '<span style="color:#94a3b8;font-size:0.75rem;font-weight:600;">Unavailable</span>'
            badge_html = (
                '<span style="background:#f1f5f9;color:#64748b;font-size:0.62rem;'
                'font-weight:700;padding:0.12rem 0.45rem;border-radius:99px;">UNAVAILABLE</span>'
            )

        rows_html.append(
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'padding:0.45rem 0;border-bottom:1px solid #f1f5f9;">'
            f'<div style="display:flex;align-items:center;gap:0.5rem;">'
            f'<span style="font-size:0.8rem;font-weight:600;color:#334155;">{item.name}</span>'
            f'{badge_html}'
            f'</div>'
            f'<div>{val_html}</div>'
            f'</div>'
        )

    return f"""
    <div style="background:#fff;border-radius:14px;border:1px solid #e2e8f0;
                padding:1.1rem 1.4rem;margin-top:0.8rem;box-shadow:0 1px 5px rgba(0,0,0,0.04);">
        <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.1em;
                    text-transform:uppercase;color:#475569;margin-bottom:0.55rem;">
            Per-Model Raw Outputs (Active Location)
        </div>
        {''.join(rows_html)}
        <div style="display:flex;justify-content:space-between;align-items:center;
                    margin-top:0.75rem;padding-top:0.65rem;border-top:1px solid #e2e8f0;">
            <div>
                <div style="font-size:0.8rem;font-weight:700;color:#1e3a5f;">
                    Hybrid Model Risk Index: {hybrid_index:.1f}/100
                </div>
                <div style="font-size:0.7rem;color:#64748b;margin-top:0.15rem;">
                    Combined index includes rule-based weather heuristics and is not a calibrated event probability.
                </div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.72rem;color:#64748b;">Heuristic model agreement</div>
                <div style="font-size:0.78rem;font-weight:700;color:{agreement_color};">
                    {agreement_label} ({agreement_score:.1f}/100)
                </div>
                <div style="font-size:0.64rem;color:#94a3b8;">
                    Based on model disagreement, not a statistical confidence interval.
                </div>
            </div>
        </div>
    </div>
    """
