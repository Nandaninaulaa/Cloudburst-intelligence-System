"""Map legend formatting derived from the shared risk-band thresholds (issue #30).

All band names and numeric boundaries come directly from
``src.prediction.risk_utils.RISK_THRESHOLDS`` and ``risk_label()`` so the
map legend cannot drift from the rest of the dashboard.
"""

from __future__ import annotations

from typing import Dict, List, Mapping

from src.prediction.risk_utils import RISK_THRESHOLDS, risk_label

RISK_BAND_COLORS: Dict[str, str] = {
    "LOW": "#059669",
    "MODERATE": "#d97706",
    "HIGH": "#ea580c",
    "SEVERE": "#dc2626",
}

HISTORICAL_MARKER_COLOR = "#4f46e5"

HEAT_LAYER_NOTE = (
    "Heat layer is a smoothed visualization around the selected point's score, "
    "not a validated, independently predicted gridded hazard surface."
)


def _fmt(value: float) -> str:
    return f"{int(value)}" if float(value).is_integer() else f"{value:g}"


def build_map_legend_entries(
    thresholds: Mapping[str, float] = RISK_THRESHOLDS,
) -> List[Dict[str, str]]:
    """Return ordered legend entries derived from *thresholds*.

    Each entry contains ``label``, ``range_text``, and ``color``.
    Boundaries match ``risk_label()`` (strict ``>`` comparisons:
    0–moderate, >moderate–high, >high–severe, >severe–100).
    """
    mod = float(thresholds["moderate"])
    high = float(thresholds["high"])
    sev = float(thresholds["severe"])

    return [
        {
            "label": risk_label(0.0),
            "range_text": f"0–{_fmt(mod)}",
            "color": RISK_BAND_COLORS["LOW"],
        },
        {
            "label": "MODERATE",
            "range_text": f">{_fmt(mod)}–{_fmt(high)}",
            "color": RISK_BAND_COLORS["MODERATE"],
        },
        {
            "label": "HIGH",
            "range_text": f">{_fmt(high)}–{_fmt(sev)}",
            "color": RISK_BAND_COLORS["HIGH"],
        },
        {
            "label": risk_label(100.0),
            "range_text": f">{_fmt(sev)}–100",
            "color": RISK_BAND_COLORS["SEVERE"],
        },
    ]


def render_map_legend_html(
    thresholds: Mapping[str, float] = RISK_THRESHOLDS,
    show_historical: bool = False,
) -> str:
    """Render the Folium map legend HTML using shared risk-band thresholds."""
    entries = build_map_legend_entries(thresholds)
    rows = "\n        ".join(
        f'<span style="color:{entry["color"]};">●</span> '
        f'{entry["label"]} ({entry["range_text"]})<br>'
        for entry in entries
    )
    historical_row = ""
    if show_historical:
        historical_row = (
            f'<div style="margin-top:4px;padding-top:4px;border-top:1px solid #e2e8f0;">'
            f'<span style="color:{HISTORICAL_MARKER_COLOR};">◆</span> Historical Event</div>'
        )
    return f"""
    <div style="position:fixed;bottom:20px;right:20px;z-index:9999;
                background:#fff;border:1px solid #e2e8f0;border-radius:10px;
                padding:10px 14px;font-family:sans-serif;font-size:12px;
                max-width:240px;box-shadow:0 2px 8px rgba(0,0,0,0.1);">
        <b>Model Risk Index (0–100)</b><br>
        {rows}
        {historical_row}
        <div style="margin-top:6px;font-size:10px;color:#64748b;line-height:1.3;">
            {HEAT_LAYER_NOTE}
        </div>
    </div>
    """
