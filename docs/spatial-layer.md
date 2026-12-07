# Provenance-Aware Spatial Layer

The dashboard map (`src/prediction/app.py`, Tab 2) uses `src/prediction/spatial_layer.py` to separate point observations, model-derived point scores, historical event markers, and optional gridded spatial overlays.

## Why the synthetic heatmap was removed

Previously, Tab 2 generated a 17×17 grid around the selected coordinate using Gaussian distance decay and a fixed elevation bonus applied to that single location's model risk index. Those synthetic cells could be mistaken for independently measured rainfall or spatially resolved hazard predictions.

A single-point weather observation or single-point model risk score only describes conditions at that point; it cannot represent surrounding valleys, ridges, or neighboring grid cells in complex Himalayan terrain.

## What qualifies as a valid spatial overlay

A gridded overlay is rendered **only** when `build_spatial_overlay()` receives records that pass all of the following checks:

1. **Valid geometry:** Each record must be a `PointCoordinate(lat, lon)` within WGS84 bounds (`lat` in `[-90, 90]`, `lon` in `[-180, 180]`) or a `CellBounds(south, west, north, east)` with `south < north` and `west < east`. Mixed geometry types and duplicate cells are rejected.
2. **Finite numeric values:** `value` must be a finite number (rejecting `NaN`, `±inf`, booleans, and non-numeric values).
3. **Explicit data classification:** `record_kind` must be either `"grid_observation"` (genuine gridded measurement) or `"grid_prediction"` (independently computed grid prediction).
4. **Meaningful grid structure:** At least 4 distinct spatial cells (`MIN_GRID_CELLS = 4`) are required. For point grids, coordinates must span at least 2 distinct latitudes and 2 distinct longitudes with uniform grid spacing; arbitrary or collinear points are rejected.
5. **Consistent provenance metadata:** All records in an overlay must share non-empty provenance metadata.

## Required provenance fields

Every spatial record and rendered overlay must carry:

- `source`: Originating dataset, provider, or independent spatial model name.
- `timestamp`: Valid ISO-8601 timestamp string.
- `unit`: Measurement or index unit (e.g., `mm/hr`, `0-100 risk index`).
- `spatial_resolution`: Cell size or grid spacing (e.g., `0.1 deg (~11 km)`).

## Layer separation & fallback behavior

The map keeps four data types separate:

- **Selected-location weather observation** (`ProviderObservationPoint`): Point weather values from the active provider or preset scenario.
- **Model-derived point score** (`ModelScorePoint`): Uncalibrated `0–100` heuristic/ensemble index for the selected point only.
- **Historical event observations** (`HistoricalEventPoint`): Optional markers from `uttarakhand_cloudburst_detected.csv` when present and toggled on.
- **Data-backed spatial overlay** (`SpatialOverlay`): Rendered only when validated grid records are supplied.

When spatial grid data is empty, invalid, single-point, or missing provenance metadata, no heatmap or distance-decay cells are rendered, and the dashboard displays a point-only fallback notice.

## Spatial limitations & advisory-only status

- **Advisory only — not an official warning system.** Neither the point model score nor any spatial overlay constitutes an official IMD warning, evacuation order, or verified hazard boundary.
- Gridded precipitation estimates and point weather APIs do not capture street-level conditions, local drainage, river stage, or slope stability.
- The `5 km` and `12 km` concentric circles previously drawn around the selected location have been removed so they are not interpreted as hazard footprints.
