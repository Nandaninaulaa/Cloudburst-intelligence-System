"""Tests for the map legend formatting (issue #30)."""

from __future__ import annotations

from pathlib import Path

from src.prediction.map_legend import (
    HEAT_LAYER_NOTE,
    HISTORICAL_MARKER_COLOR,
    RISK_BAND_COLORS,
    build_map_legend_entries,
    render_map_legend_html,
)
from src.prediction.risk_utils import RISK_THRESHOLDS, risk_label


def test_legend_entries_match_shared_risk_bands():
    entries = build_map_legend_entries()
    assert [e["label"] for e in entries] == ["LOW", "MODERATE", "HIGH", "SEVERE"]
    assert entries[0]["range_text"] == "0–40"
    assert entries[1]["range_text"] == ">40–65"
    assert entries[2]["range_text"] == ">65–85"
    assert entries[3]["range_text"] == ">85–100"


def test_boundary_behavior_consistent_with_risk_label():
    assert risk_label(40) == "LOW"
    assert risk_label(40.1) == "MODERATE"
    assert risk_label(65) == "MODERATE"
    assert risk_label(65.1) == "HIGH"
    assert risk_label(85) == "HIGH"
    assert risk_label(85.1) == "SEVERE"


def test_legend_avoids_safe_all_clear_and_danger_labels():
    html = render_map_legend_html()
    lowered = html.lower()
    for forbidden in ("safe", "all clear", "all-clear", "danger"):
        assert forbidden not in lowered


def test_legend_includes_heat_layer_limitation_note():
    html = render_map_legend_html()
    assert HEAT_LAYER_NOTE in html


def test_legend_follows_threshold_configuration_without_drift():
    custom = {"moderate": 30.0, "high": 60.0, "severe": 80.0}
    entries = build_map_legend_entries(custom)
    assert entries[0]["range_text"] == "0–30"
    assert entries[1]["range_text"] == ">30–60"
    assert entries[2]["range_text"] == ">60–80"
    assert entries[3]["range_text"] == ">80–100"
    html = render_map_legend_html(custom)
    assert "0–30" in html
    assert ">80–100" in html


def test_historical_marker_color_distinct_from_risk_band_colors():
    assert HISTORICAL_MARKER_COLOR not in RISK_BAND_COLORS.values()
    html_with_hist = render_map_legend_html(RISK_THRESHOLDS, show_historical=True)
    assert "Historical Event" in html_with_hist
    assert HISTORICAL_MARKER_COLOR in html_with_hist


def test_app_py_does_not_contain_legacy_map_legend_labels():
    app_source = (
        Path(__file__).resolve().parents[1] / "src" / "prediction" / "app.py"
    ).read_text(encoding="utf-8")
    for legacy_text in ("Safe (&lt;50%)", "Monitor (50–75%)", "Danger (&gt;75%)"):
        assert legacy_text not in app_source
