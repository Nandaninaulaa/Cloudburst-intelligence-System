"""NASA GPM IMERG HDF5 ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlparse

import h5py
import numpy as np
import pandas as pd
import requests


OUTPUT_COLUMNS = [
    "timestamp_utc",
    "latitude",
    "longitude",
    "precip_rate_mm_per_hr",
    "interval_precip_mm",
    "source",
    "product",
    "version",
    "source_file",
]


@dataclass(frozen=True)
class IMERGConfig:
    bbox: tuple[float, float, float, float]
    start: datetime
    end: datetime
    product: str = "GPM_3IMERGHH"
    version: str | None = None
    temporal_minutes: int = 30

    def __post_init__(self):
        west, south, east, north = self.bbox

        if not (
            -180 <= west < east <= 180
            and -90 <= south < north <= 90
        ):
            raise ValueError("Invalid WGS84 bounding box")

        if (
            self.start.tzinfo is None
            or self.end.tzinfo is None
            or self.start >= self.end
        ):
            raise ValueError("Dates must be timezone-aware and start < end")

        if self.temporal_minutes != 30:
            raise ValueError("IMERG HH uses 30-minute granules")


def timestamp_from_name(path: Path) -> datetime:
    match = re.search(
        r"3IMERG\.(\d{8})-S(\d{6})-E",
        path.name,
    )

    if not match:
        raise ValueError(f"Invalid IMERG filename: {path.name}")

    return datetime.strptime(
        match.group(1) + match.group(2),
        "%Y%m%d%H%M%S",
    ).replace(tzinfo=timezone.utc)


def version_from_name(path: Path) -> str:
    match = re.search(r"\.(V\d{2}[A-Z]?)\.HDF5$", path.name, re.IGNORECASE)

    if not match:
        raise ValueError(f"Cannot determine IMERG version from filename: {path.name}")

    return match.group(1).upper()


def is_hdf5(path: Path) -> bool:
    try:
        with h5py.File(path, "r"):
            return True
    except (OSError, ValueError):
        return False


def download_granule(url: str, destination: Path, session=requests) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and is_hdf5(destination):
        return destination

    response = session.get(url, stream=True, timeout=90)
    response.raise_for_status()

    fd, temp_name = tempfile.mkstemp(
        prefix=destination.name + ".",
        suffix=".part",
        dir=destination.parent,
    )

    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk)

        if not is_hdf5(Path(temp_name)):
            raise ValueError("Downloaded file is not valid HDF5")

        os.replace(temp_name, destination)

    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    return destination


def process_granule(path: Path, config: IMERGConfig) -> pd.DataFrame:
    path = Path(path)
    timestamp = timestamp_from_name(path)

    if not (config.start <= timestamp < config.end):
        raise ValueError("Granule timestamp outside configured window")

    with h5py.File(path, "r") as handle:
        if "Grid" not in handle:
            raise ValueError("Missing Grid group")

        grid = handle["Grid"]

        for key in ("precipitation", "lat", "lon"):
            if key not in grid:
                raise ValueError(f"Missing Grid/{key}")

        rain = np.asarray(grid["precipitation"])
        lat = np.atleast_1d(np.asarray(grid["lat"]).squeeze())
        lon = np.atleast_1d(np.asarray(grid["lon"]).squeeze())

        if lat.ndim != 1 or lon.ndim != 1:
            raise ValueError("Latitude and longitude must be 1D")

        # Remove extra singleton dimensions without collapsing a 1x1 grid.
        while rain.ndim > 2:
            singleton_axes = [
                axis for axis, size in enumerate(rain.shape) if size == 1
            ]
            if not singleton_axes:
                raise ValueError("Unexpected precipitation array dimensions")
            rain = np.squeeze(rain, axis=singleton_axes[0])

        if rain.ndim != 2:
            raise ValueError("Precipitation data must be a 2D grid")

        if rain.shape == (len(lat), len(lon)):
            pass
        elif rain.shape == (len(lon), len(lat)):
            rain = rain.T
        else:
            raise ValueError("Unexpected precipitation array shape")

        dataset = grid["precipitation"]
        units = dataset.attrs.get("units")
        if units is None:
            raise ValueError("Missing precipitation units metadata")

        if isinstance(units, bytes):
            units = units.decode("ascii", "replace")

        normalized_units = str(units).lower().replace(" ", "")

        if normalized_units not in ("mm/hr", "mmh-1", "mm/hour"):
            raise ValueError(f"Unsupported units: {units}")

        fill = dataset.attrs.get(
            "_FillValue",
            dataset.attrs.get("missing_value", -9999),
        )

        rain = rain.astype(float)
        rain[
            (rain == fill)
            | ~np.isfinite(rain)
            | (rain < 0)
        ] = np.nan

    west, south, east, north = config.bbox

    lat_idx = np.flatnonzero((lat >= south) & (lat <= north))
    lon_idx = np.flatnonzero((lon >= west) & (lon <= east))

    if not len(lat_idx) or not len(lon_idx):
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    sub = rain[np.ix_(lat_idx, lon_idx)]

    lat_grid, lon_grid = np.meshgrid(
        lat[lat_idx],
        lon[lon_idx],
        indexing="ij",
    )

    valid = np.isfinite(sub)

    granule_version = version_from_name(path)

    return pd.DataFrame({
        "timestamp_utc": np.repeat(
            timestamp.isoformat(),
            int(valid.sum()),
        ),
        "latitude": lat_grid[valid],
        "longitude": lon_grid[valid],
        "precip_rate_mm_per_hr": sub[valid],
        "interval_precip_mm": (
            sub[valid] * config.temporal_minutes / 60
        ),
        "source": "NASA_GPM_IMERG",
        "product": config.product,
        "version": granule_version,
        "source_file": path.name,
    }, columns=OUTPUT_COLUMNS)


def ingest(urls, config: IMERGConfig, raw_dir: Path, output_csv: Path):
    raw_dir = Path(raw_dir)
    output_csv = Path(output_csv)

    frames = []

    for url in urls:
        name = Path(urlparse(url).path).name

        if not name:
            raise ValueError("URL has no filename")

        local = download_granule(url, raw_dir / name)
        frames.append(process_granule(local, config))

    result = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=OUTPUT_COLUMNS)
    )

    if not result.empty:
        result = result.drop_duplicates(
            ["timestamp_utc", "latitude", "longitude", "source_file"]
        )
        result = result.sort_values(
            ["timestamp_utc", "latitude", "longitude"]
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fd, temp_name = tempfile.mkstemp(
        prefix=output_csv.name + ".",
        suffix=".tmp",
        dir=output_csv.parent,
    )
    os.close(fd)

    try:
        result.to_csv(temp_name, index=False)
        os.replace(temp_name, output_csv)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)

    metadata = {
        "source": "NASA GPM IMERG",
        "product": config.product,
        "version": (
            sorted(result["version"].dropna().unique().tolist())
            if not result.empty
            else []
        ),
        "bbox": list(config.bbox),
        "start_utc": config.start.isoformat(),
        "end_utc": config.end.isoformat(),
        "temporal_resolution_minutes": 30,
        "rate_units": "mm/hr",
        "interval_depth_units": "mm",
        "aggregation": "native half-hour granules",
        "coordinates": "WGS84 latitude/longitude",
        "output_columns": OUTPUT_COLUMNS,
    }

    meta_path = output_csv.with_suffix(".metadata.json")
    meta_tmp = meta_path.with_suffix(".json.tmp")

    meta_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(meta_tmp, meta_path)

    return result
