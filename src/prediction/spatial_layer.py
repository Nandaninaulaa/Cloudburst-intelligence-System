"""Provenance-aware spatial data contract and validation for the dashboard map.

This module replaces synthetic distance-decay heatmap generation with strict
contracts for georeferenced spatial data. A gridded overlay is eligible for
rendering ONLY when validated grid-level observations or independently
computed grid predictions are supplied with complete provenance metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence, Tuple, Union

MIN_GRID_CELLS = 4
VALID_RECORD_KINDS: Tuple[str, ...] = ("grid_observation", "grid_prediction")
_GRID_STEP_TOLERANCE = 1e-5

RecordKind = Literal["grid_observation", "grid_prediction"]


@dataclass(frozen=True)
class PointCoordinate:
    """Georeferenced grid point center in decimal degrees (WGS84)."""

    lat: float
    lon: float


@dataclass(frozen=True)
class CellBounds:
    """Georeferenced rectangular grid cell in decimal degrees (WGS84)."""

    south: float
    west: float
    north: float
    east: float


Geometry = Union[PointCoordinate, CellBounds]


@dataclass(frozen=True)
class SpatialRecord:
    """Single validated georeferenced cell or grid-point record."""

    geometry: Geometry
    value: float
    unit: str
    timestamp: str
    source: str
    spatial_resolution: str
    record_kind: RecordKind


@dataclass(frozen=True)
class SpatialOverlay:
    """Validated, provenance-complete spatial overlay eligible for map display."""

    records: Tuple[SpatialRecord, ...]
    source: str
    timestamp: str
    unit: str
    spatial_resolution: str
    record_kind: RecordKind
    is_advisory_only: bool = True


@dataclass(frozen=True)
class HistoricalEventPoint:
    """Historical cloudburst observation marker (kept separate from model/grid layers)."""

    latitude: float
    longitude: float
    date: str
    precipitation_mm: float
    source: str = "Historical event log"


@dataclass(frozen=True)
class ProviderObservationPoint:
    """Weather-provider point observation for the selected location."""

    latitude: float
    longitude: float
    location_name: str
    provider: str
    precipitation_mm: float
    temperature_c: float
    humidity_pct: float
    pressure_hpa: float
    elevation_m: float
    observed_at: Optional[str] = None


@dataclass(frozen=True)
class ModelScorePoint:
    """Uncalibrated model-derived point score for the selected location only."""

    latitude: float
    longitude: float
    location_name: str
    risk_score: float
    risk_band: str
    is_advisory_only: bool = True


@dataclass(frozen=True)
class SpatialLayerState:
    """Complete map layer state separating point data from optional gridded overlay."""

    selected_observation: ProviderObservationPoint
    model_score: ModelScorePoint
    historical_events: Tuple[HistoricalEventPoint, ...]
    overlay: Optional[SpatialOverlay] = None
    overlay_status_reason: str = "No validated grid-level spatial data supplied."


def _require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, not bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite.")
    return num


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _validate_iso8601_timestamp(value: Any) -> str:
    ts = _require_non_empty_str(value, "timestamp")
    normalized = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(f"timestamp must be valid ISO-8601: {ts!r}") from exc
    return ts


def _validate_lat(lat: Any, field_name: str = "lat") -> float:
    num = _require_finite_number(lat, field_name)
    if not -90.0 <= num <= 90.0:
        raise ValueError(f"{field_name} must be within [-90, 90].")
    return num


def _validate_lon(lon: Any, field_name: str = "lon") -> float:
    num = _require_finite_number(lon, field_name)
    if not -180.0 <= num <= 180.0:
        raise ValueError(f"{field_name} must be within [-180, 180].")
    return num


def _parse_geometry(raw: Any) -> Geometry:
    if isinstance(raw, PointCoordinate):
        return PointCoordinate(lat=_validate_lat(raw.lat), lon=_validate_lon(raw.lon))
    if isinstance(raw, CellBounds):
        south = _validate_lat(raw.south, "south")
        north = _validate_lat(raw.north, "north")
        west = _validate_lon(raw.west, "west")
        east = _validate_lon(raw.east, "east")
        if south >= north:
            raise ValueError("CellBounds requires south < north.")
        if west >= east:
            raise ValueError("CellBounds requires west < east.")
        return CellBounds(south=south, west=west, north=north, east=east)
    if isinstance(raw, Mapping):
        if "lat" in raw and "lon" in raw:
            return PointCoordinate(lat=_validate_lat(raw["lat"]), lon=_validate_lon(raw["lon"]))
        if all(k in raw for k in ("south", "west", "north", "east")):
            return _parse_geometry(
                CellBounds(
                    south=raw["south"],
                    west=raw["west"],
                    north=raw["north"],
                    east=raw["east"],
                )
            )
    raise ValueError("geometry must be PointCoordinate(lat, lon) or CellBounds(south, west, north, east).")


def parse_spatial_record(raw: Union[SpatialRecord, Mapping[str, Any]]) -> SpatialRecord:
    """Validate and normalize a single spatial record."""
    if isinstance(raw, SpatialRecord):
        geometry = _parse_geometry(raw.geometry)
        value = _require_finite_number(raw.value, "value")
        unit = _require_non_empty_str(raw.unit, "unit")
        timestamp = _validate_iso8601_timestamp(raw.timestamp)
        source = _require_non_empty_str(raw.source, "source")
        spatial_resolution = _require_non_empty_str(raw.spatial_resolution, "spatial_resolution")
        record_kind = _require_non_empty_str(raw.record_kind, "record_kind")
    elif isinstance(raw, Mapping):
        geom_source = raw["geometry"] if "geometry" in raw else raw
        geometry = _parse_geometry(geom_source)
        value = _require_finite_number(raw.get("value"), "value")
        unit = _require_non_empty_str(raw.get("unit"), "unit")
        timestamp = _validate_iso8601_timestamp(raw.get("timestamp"))
        source = _require_non_empty_str(raw.get("source"), "source")
        spatial_resolution = _require_non_empty_str(raw.get("spatial_resolution"), "spatial_resolution")
        record_kind = _require_non_empty_str(raw.get("record_kind"), "record_kind")
    else:
        raise ValueError("Spatial record must be a SpatialRecord or mapping.")

    if record_kind not in VALID_RECORD_KINDS:
        raise ValueError(
            f"record_kind must be one of {VALID_RECORD_KINDS}; got {record_kind!r}."
        )

    return SpatialRecord(
        geometry=geometry,
        value=value,
        unit=unit,
        timestamp=timestamp,
        source=source,
        spatial_resolution=spatial_resolution,
        record_kind=record_kind,  # type: ignore[arg-type]
    )


def _geometry_key(geometry: Geometry) -> Tuple[Any, ...]:
    if isinstance(geometry, PointCoordinate):
        return ("point", round(geometry.lat, 6), round(geometry.lon, 6))
    return (
        "cell",
        round(geometry.south, 6),
        round(geometry.west, 6),
        round(geometry.north, 6),
        round(geometry.east, 6),
    )


def _is_uniformly_spaced(coords: Sequence[float]) -> bool:
    if len(coords) < 2:
        return False
    steps = [coords[i + 1] - coords[i] for i in range(len(coords) - 1)]
    first_step = steps[0]
    if first_step <= _GRID_STEP_TOLERANCE:
        return False
    return all(abs(step - first_step) <= _GRID_STEP_TOLERANCE for step in steps)


def _validate_grid_structure(records: Sequence[SpatialRecord]) -> None:
    if len(records) < MIN_GRID_CELLS:
        raise ValueError(
            f"At least {MIN_GRID_CELLS} distinct grid cells are required; got {len(records)}."
        )

    seen_keys = set()
    for rec in records:
        key = _geometry_key(rec.geometry)
        if key in seen_keys:
            raise ValueError("Duplicate spatial cells are not allowed in a grid overlay.")
        seen_keys.add(key)

    geom_types = {type(rec.geometry) for rec in records}
    if len(geom_types) != 1:
        raise ValueError("All records in a spatial overlay must use the same geometry type.")

    if PointCoordinate in geom_types:
        unique_lats = sorted({round(rec.geometry.lat, 6) for rec in records})  # type: ignore[union-attr]
        unique_lons = sorted({round(rec.geometry.lon, 6) for rec in records})  # type: ignore[union-attr]
        if len(unique_lats) < 2 or len(unique_lons) < 2:
            raise ValueError("Point grid must span at least 2 latitudes and 2 longitudes.")
        if not (_is_uniformly_spaced(unique_lats) and _is_uniformly_spaced(unique_lons)):
            raise ValueError("Arbitrary/irregular point coordinates do not form a valid spatial grid.")
        if len(records) != len(unique_lats) * len(unique_lons):
            raise ValueError("Point grid must form a complete rectangular lattice with no missing cells.")
    else:
        cells = [rec.geometry for rec in records]
        for i in range(len(cells)):
            a = cells[i]  # type: ignore[assignment]
            for j in range(i + 1, len(cells)):
                b = cells[j]  # type: ignore[assignment]
                if (
                    max(a.south, b.south) < min(a.north, b.north)
                    and max(a.west, b.west) < min(a.east, b.east)
                ):
                    raise ValueError("Overlapping CellBounds cells are not allowed in a grid overlay.")


def build_spatial_overlay(
    raw_records: Optional[Iterable[Union[SpatialRecord, Mapping[str, Any]]]],
) -> Tuple[Optional[SpatialOverlay], str]:
    """Validate raw spatial records and return `(overlay, status_reason)`.

    Returns `(None, reason)` whenever the input is empty, invalid, single-point,
    missing provenance metadata, or not a valid spatial grid.
    """
    if raw_records is None:
        return None, "No spatial grid records supplied."

    if isinstance(raw_records, (str, bytes, Mapping)):
        return None, "Spatial grid input must be a sequence of records."

    try:
        items = list(raw_records)
    except TypeError:
        return None, "Spatial grid input must be an iterable of records."

    if not items:
        return None, "Spatial grid input is empty."

    try:
        parsed = tuple(parse_spatial_record(item) for item in items)
        _validate_grid_structure(parsed)
    except ValueError as exc:
        return None, str(exc)

    first = parsed[0]
    for rec in parsed[1:]:
        if (
            rec.source != first.source
            or rec.unit != first.unit
            or rec.spatial_resolution != first.spatial_resolution
            or rec.record_kind != first.record_kind
            or rec.timestamp != first.timestamp
        ):
            return None, "All records in a spatial overlay must share consistent provenance metadata."

    overlay = SpatialOverlay(
        records=parsed,
        source=first.source,
        timestamp=first.timestamp,
        unit=first.unit,
        spatial_resolution=first.spatial_resolution,
        record_kind=first.record_kind,
        is_advisory_only=True,
    )
    return overlay, "Valid data-backed spatial overlay."


def build_spatial_layer_state(
    *,
    selected_observation: ProviderObservationPoint,
    model_score: ModelScorePoint,
    historical_events: Iterable[HistoricalEventPoint] = (),
    raw_grid_records: Optional[Iterable[Union[SpatialRecord, Mapping[str, Any]]]] = None,
) -> SpatialLayerState:
    """Assemble separated map layers; a lone point score never generates a grid."""
    overlay, reason = build_spatial_overlay(raw_grid_records)
    return SpatialLayerState(
        selected_observation=selected_observation,
        model_score=model_score,
        historical_events=tuple(historical_events),
        overlay=overlay,
        overlay_status_reason=reason,
    )
