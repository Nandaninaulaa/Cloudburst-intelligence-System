import math
import pytest

from src.prediction.spatial_layer import (
    CellBounds,
    HistoricalEventPoint,
    ModelScorePoint,
    PointCoordinate,
    ProviderObservationPoint,
    SpatialRecord,
    build_spatial_layer_state,
    build_spatial_overlay,
)


def _point_grid_fixture(record_kind="grid_observation"):
    """2x2 regular grid of georeferenced point-cell centers."""
    coords = [
        (30.00, 79.00, 12.4),
        (30.00, 79.10, 18.2),
        (30.10, 79.00, 25.0),
        (30.10, 79.10, 31.5),
    ]
    return [
        {
            "lat": lat,
            "lon": lon,
            "value": val,
            "unit": "mm/hr",
            "timestamp": "2026-12-07T10:00:00Z",
            "source": "GPM IMERG" if record_kind == "grid_observation" else "Independent WRF-ML Grid",
            "spatial_resolution": "0.1 deg (~11 km)",
            "record_kind": record_kind,
        }
        for lat, lon, val in coords
    ]


def _cell_bounds_grid_fixture(record_kind="grid_prediction"):
    """2x2 grid of explicit rectangular cell bounds."""
    cells = [
        (30.00, 79.00, 30.10, 79.10, 42.0),
        (30.00, 79.10, 30.10, 79.20, 58.0),
        (30.10, 79.00, 30.20, 79.10, 67.0),
        (30.10, 79.10, 30.20, 79.20, 74.0),
    ]
    return [
        SpatialRecord(
            geometry=CellBounds(south=s, west=w, north=n, east=e),
            value=val,
            unit="0-100 risk index",
            timestamp="2026-12-07T10:00:00+05:30",
            source="Independent Gridded Forecast",
            spatial_resolution="0.1 deg",
            record_kind=record_kind,
        )
        for s, w, n, e, val in cells
    ]


def test_valid_grid_observations():
    overlay, reason = build_spatial_overlay(_point_grid_fixture("grid_observation"))
    assert overlay is not None
    assert len(overlay.records) == 4
    assert overlay.record_kind == "grid_observation"
    assert overlay.source == "GPM IMERG"
    assert overlay.unit == "mm/hr"
    assert overlay.timestamp == "2026-12-07T10:00:00Z"
    assert overlay.spatial_resolution == "0.1 deg (~11 km)"
    assert overlay.is_advisory_only is True
    assert "Valid" in reason


def test_valid_independent_grid_predictions():
    overlay, _ = build_spatial_overlay(_cell_bounds_grid_fixture("grid_prediction"))
    assert overlay is not None
    assert len(overlay.records) == 4
    assert overlay.record_kind == "grid_prediction"
    assert overlay.source == "Independent Gridded Forecast"
    assert overlay.unit == "0-100 risk index"
    assert isinstance(overlay.records[0].geometry, CellBounds)


@pytest.mark.parametrize("empty_input", [None, [], ()])
def test_empty_input_produces_no_overlay(empty_input):
    overlay, reason = build_spatial_overlay(empty_input)
    assert overlay is None
    assert reason


@pytest.mark.parametrize("missing_field", ["source", "timestamp", "unit", "spatial_resolution"])
def test_missing_provenance_metadata_rejected(missing_field):
    records = _point_grid_fixture()
    records[0][missing_field] = "   "
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert missing_field in reason


def test_invalid_iso8601_timestamp_rejected():
    records = _point_grid_fixture()
    for rec in records:
        rec["timestamp"] = "not-a-timestamp"
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert "timestamp" in reason


def test_invalid_record_kind_rejected():
    records = _point_grid_fixture()
    for rec in records:
        rec["record_kind"] = "synthetic_decay"
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert "record_kind" in reason


@pytest.mark.parametrize(
    "bad_coords",
    [
        {"lat": 95.0, "lon": 79.0},
        {"lat": 30.0, "lon": 185.0},
        {"south": 30.2, "west": 79.0, "north": 30.1, "east": 79.1},
        {"south": 30.0, "west": 79.2, "north": 30.1, "east": 79.1},
    ],
)
def test_invalid_coordinates_and_geometry_rejected(bad_coords):
    records = _point_grid_fixture()
    first = {
        **bad_coords,
        "value": 10.0,
        "unit": "mm/hr",
        "timestamp": "2026-12-07T10:00:00Z",
        "source": "GPM IMERG",
        "spatial_resolution": "0.1 deg",
        "record_kind": "grid_observation",
    }
    records[0] = first
    overlay, _ = build_spatial_overlay(records)
    assert overlay is None


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), True, "bad"])
def test_nan_infinite_and_non_numeric_values_rejected(bad_value):
    records = _point_grid_fixture()
    records[0]["value"] = bad_value
    overlay, _ = build_spatial_overlay(records)
    assert overlay is None


def test_duplicate_cells_rejected():
    records = _point_grid_fixture()
    records[1]["lat"] = records[0]["lat"]
    records[1]["lon"] = records[0]["lon"]
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert "Duplicate" in reason


def test_two_or_three_points_not_a_valid_grid():
    records = _point_grid_fixture()
    for subset in (records[:2], records[:3]):
        overlay, _ = build_spatial_overlay(subset)
        assert overlay is None


def test_collinear_points_not_a_valid_grid():
    collinear = [
        {
            "lat": 30.0,
            "lon": 79.0 + i * 0.1,
            "value": 10.0 + i,
            "unit": "mm/hr",
            "timestamp": "2026-12-07T10:00:00Z",
            "source": "GPM IMERG",
            "spatial_resolution": "0.1 deg",
            "record_kind": "grid_observation",
        }
        for i in range(4)
    ]
    overlay, _ = build_spatial_overlay(collinear)
    assert overlay is None


def test_arbitrary_irregular_points_not_a_valid_grid():
    irregular = [
        (30.00, 79.00, 10.0),
        (30.00, 79.10, 12.0),
        (30.10, 79.00, 14.0),
        (30.27, 79.43, 18.0),  # breaks regular grid spacing
    ]
    records = [
        {
            "lat": lat,
            "lon": lon,
            "value": val,
            "unit": "mm/hr",
            "timestamp": "2026-12-07T10:00:00Z",
            "source": "Station Network",
            "spatial_resolution": "irregular",
            "record_kind": "grid_observation",
        }
        for lat, lon, val in irregular
    ]
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert "valid spatial grid" in reason


def test_single_point_fallback_produces_no_overlay():
    single = _point_grid_fixture()[:1]
    overlay, _ = build_spatial_overlay(single)
    assert overlay is None


def test_lone_model_risk_score_never_creates_grid_and_preserves_separation():
    obs = ProviderObservationPoint(
        latitude=30.7346,
        longitude=79.0669,
        location_name="Kedarnath, Uttarakhand",
        provider="Open-Meteo",
        precipitation_mm=180.0,
        temperature_c=10.0,
        humidity_pct=98.0,
        pressure_hpa=995.0,
        elevation_m=3583.0,
        observed_at="2026-12-07T10:00:00Z",
    )
    score = ModelScorePoint(
        latitude=30.7346,
        longitude=79.0669,
        location_name="Kedarnath, Uttarakhand",
        risk_score=92.4,
        risk_band="SEVERE",
        is_advisory_only=True,
    )
    hist = [
        HistoricalEventPoint(
            latitude=30.73,
            longitude=79.07,
            date="2013-06-16",
            precipitation_mm=180.0,
        )
    ]

    state = build_spatial_layer_state(
        selected_observation=obs,
        model_score=score,
        historical_events=hist,
        raw_grid_records=None,
    )
    assert state.overlay is None
    assert state.selected_observation is obs
    assert state.model_score is score
    assert state.model_score.is_advisory_only is True
    assert len(state.historical_events) == 1
    assert math.isclose(state.model_score.risk_score, 92.4)


def test_complete_larger_rectangular_grid_passes():
    records = []
    for r in range(2):
        for c in range(3):
            records.append(
                {
                    "lat": 30.0 + r * 0.1,
                    "lon": 79.0 + c * 0.1,
                    "value": 10.0 + r * 3 + c,
                    "unit": "mm/hr",
                    "timestamp": "2026-12-07T10:00:00Z",
                    "source": "GPM IMERG",
                    "spatial_resolution": "0.1 deg",
                    "record_kind": "grid_observation",
                }
            )
    overlay, _ = build_spatial_overlay(records)
    assert overlay is not None
    assert len(overlay.records) == 6


def test_diagonal_points_from_larger_lattice_rejected():
    diagonal = [
        {
            "lat": 30.0 + i * 0.1,
            "lon": 79.0 + i * 0.1,
            "value": 10.0 + i,
            "unit": "mm/hr",
            "timestamp": "2026-12-07T10:00:00Z",
            "source": "GPM IMERG",
            "spatial_resolution": "0.1 deg",
            "record_kind": "grid_observation",
        }
        for i in range(4)
    ]
    overlay, reason = build_spatial_overlay(diagonal)
    assert overlay is None
    assert "complete rectangular lattice" in reason


def test_incomplete_rectangular_grid_missing_one_cell_rejected():
    records = []
    for r in range(2):
        for c in range(3):
            if (r, c) == (1, 2):
                continue
            records.append(
                {
                    "lat": 30.0 + r * 0.1,
                    "lon": 79.0 + c * 0.1,
                    "value": 10.0 + r * 3 + c,
                    "unit": "mm/hr",
                    "timestamp": "2026-12-07T10:00:00Z",
                    "source": "GPM IMERG",
                    "spatial_resolution": "0.1 deg",
                    "record_kind": "grid_observation",
                }
            )
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert "complete rectangular lattice" in reason


def test_cell_bounds_duplicate_and_zero_area_rejected():
    dup_cells = _cell_bounds_grid_fixture()
    dup_cells[1] = dup_cells[0]
    overlay, reason = build_spatial_overlay(dup_cells)
    assert overlay is None
    assert "Duplicate" in reason

    zero_area = _cell_bounds_grid_fixture()
    zero_area[0] = SpatialRecord(
        geometry=CellBounds(south=30.0, west=79.0, north=30.0, east=79.1),
        value=42.0,
        unit="0-100 risk index",
        timestamp="2026-12-07T10:00:00+05:30",
        source="Independent Gridded Forecast",
        spatial_resolution="0.1 deg",
        record_kind="grid_prediction",
    )
    overlay, _ = build_spatial_overlay(zero_area)
    assert overlay is None


def test_cell_bounds_overlapping_cells_rejected():
    overlapping = _cell_bounds_grid_fixture()
    overlapping[1] = SpatialRecord(
        geometry=CellBounds(south=30.05, west=79.05, north=30.15, east=79.15),
        value=58.0,
        unit="0-100 risk index",
        timestamp="2026-12-07T10:00:00+05:30",
        source="Independent Gridded Forecast",
        spatial_resolution="0.1 deg",
        record_kind="grid_prediction",
    )
    overlay, reason = build_spatial_overlay(overlapping)
    assert overlay is None
    assert "Overlapping" in reason


@pytest.mark.parametrize(
    "field,alt_value",
    [
        ("source", "Other Provider"),
        ("timestamp", "2026-12-07T11:00:00Z"),
        ("unit", "mm"),
        ("spatial_resolution", "0.25 deg"),
        ("record_kind", "grid_prediction"),
    ],
)
def test_mixed_provenance_rejected(field, alt_value):
    records = _point_grid_fixture("grid_observation")
    records[2][field] = alt_value
    overlay, reason = build_spatial_overlay(records)
    assert overlay is None
    assert "consistent provenance" in reason
