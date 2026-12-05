from datetime import datetime, timezone

import h5py
import numpy as np
import pandas as pd
import pytest

from src.ingestion.imerg import IMERGConfig, process_granule


@pytest.fixture
def config():
    return IMERGConfig(
        bbox=(76.5, 27.5, 82.5, 32.5),
        start=datetime(2021, 1, 1, tzinfo=timezone.utc),
        end=datetime(2021, 1, 2, tzinfo=timezone.utc),
    )


@pytest.fixture
def granule(tmp_path):
    path = tmp_path / (
        "3B-HHR.MS.MRG.3IMERG."
        "20210101-S000000-E002959.0000.V07B.HDF5"
    )

    with h5py.File(path, "w") as handle:
        grid = handle.create_group("Grid")

        grid.create_dataset(
            "lat",
            data=np.array([27.0, 28.0, 30.0, 33.0]),
        )

        grid.create_dataset(
            "lon",
            data=np.array([76.0, 78.0, 80.0, 83.0]),
        )

        dataset = grid.create_dataset(
            "precipitation",
            data=np.full((4, 4), 2.0),
        )

        dataset.attrs["units"] = "mm/hr"
        dataset.attrs["_FillValue"] = -9999.0

    return path


def test_process_clips_bbox_and_converts_half_hour_depth(config, granule):
    result = process_granule(granule, config)

    assert len(result) == 4
    assert set(result["precip_rate_mm_per_hr"]) == {2.0}
    assert set(result["interval_precip_mm"]) == {1.0}
    assert set(result["source"]) == {"NASA_GPM_IMERG"}


def test_rejects_missing_dataset(config, tmp_path):
    path = tmp_path / "3IMERG.20210101-S000000-E002959.bad.HDF5"

    with h5py.File(path, "w") as handle:
        handle.create_group("Grid")

    with pytest.raises(ValueError, match="precipitation"):
        process_granule(path, config)


def test_rejects_timestamp_outside_window(config, tmp_path):
    path = tmp_path / "3IMERG.20210103-S000000-E002959.bad.HDF5"

    with h5py.File(path, "w") as handle:
        grid = handle.create_group("Grid")
        grid.create_dataset("lat", data=[28.0])
        grid.create_dataset("lon", data=[78.0])
        grid.create_dataset("precipitation", data=[[1.0]])

    with pytest.raises(ValueError, match="outside"):
        process_granule(path, config)

from unittest.mock import Mock

from src.ingestion.imerg import download_granule


def test_download_granule_saves_valid_hdf5(granule, tmp_path):
    response = Mock()
    response.iter_content.return_value = [granule.read_bytes()]

    session = Mock()
    session.get.return_value = response

    destination = tmp_path / "downloaded.h5"
    result = download_granule(
        "https://example.test/sample.h5",
        destination,
        session=session,
    )

    assert result == destination
    assert destination.exists()
    assert h5py.is_hdf5(destination)


def test_download_granule_rejects_partial_download(tmp_path):
    response = Mock()
    response.iter_content.return_value = [b"partial invalid data"]

    session = Mock()
    session.get.return_value = response

    destination = tmp_path / "broken.h5"

    with pytest.raises(ValueError, match="valid HDF5"):
        download_granule(
            "https://example.test/broken.h5",
            destination,
            session=session,
        )

    assert not destination.exists()
    assert list(tmp_path.glob("*.part")) == []

def test_rejects_missing_precipitation_units(config, tmp_path):
    path = tmp_path / "3IMERG.20210101-S000000-E002959.bad.HDF5"

    with h5py.File(path, "w") as handle:
        grid = handle.create_group("Grid")
        grid.create_dataset("lat", data=[27.0, 28.0])
        grid.create_dataset("lon", data=[77.0, 78.0])
        grid.create_dataset(
            "precipitation",
            data=[[2.0, 2.0], [2.0, 2.0]],
        )

    with pytest.raises(ValueError, match="Missing precipitation units"):
        process_granule(path, config)
# Additional regression and integration coverage

import json

from src.ingestion import imerg as imerg_module
from src.ingestion.imerg import ingest


def _write_test_granule(
    path,
    rain,
    lat,
    lon,
    units="mm/hr",
    fill_value=-9999.0,
):
    with h5py.File(path, "w") as handle:
        grid = handle.create_group("Grid")
        grid.create_dataset("lat", data=lat)
        grid.create_dataset("lon", data=lon)

        dataset = grid.create_dataset("precipitation", data=rain)

        if units is not None:
            dataset.attrs["units"] = units

        if fill_value is not None:
            dataset.attrs["_FillValue"] = fill_value

    return path


def _named_granule(tmp_path, timestamp, version="V07B"):
    return tmp_path / (
        f"3B-HHR.MS.MRG.3IMERG.{timestamp}"
        f"-E002959.0000.{version}.HDF5"
    )


def test_granule_version_is_extracted_from_filename(config, granule):
    result = process_granule(granule, config)

    assert set(result["version"]) == {"V07B"}


def test_one_by_one_precipitation_grid(config, tmp_path):
    path = _named_granule(tmp_path, "20210101-S000000")

    _write_test_granule(
        path,
        rain=[[4.0]],
        lat=[28.0],
        lon=[78.0],
    )

    result = process_granule(path, config)

    assert len(result) == 1
    assert result.iloc[0]["precip_rate_mm_per_hr"] == 4.0
    assert result.iloc[0]["interval_precip_mm"] == 2.0


def test_transposed_precipitation_dimensions(config, tmp_path):
    path = _named_granule(tmp_path, "20210101-S000000")

    _write_test_granule(
        path,
        rain=[[1.0, 2.0, 3.0]],
        lat=[28.0, 30.0, 31.0],
        lon=[78.0],
    )

    result = process_granule(path, config)

    assert len(result) == 3
    assert list(result["latitude"]) == [28.0, 30.0, 31.0]
    assert list(result["longitude"]) == [78.0, 78.0, 78.0]
    assert list(result["precip_rate_mm_per_hr"]) == [1.0, 2.0, 3.0]


def test_fill_nan_and_negative_values_are_excluded(config, tmp_path):
    path = _named_granule(tmp_path, "20210101-S000000")

    _write_test_granule(
        path,
        rain=[[-9999.0, np.nan], [-1.0, 2.0]],
        lat=[28.0, 30.0],
        lon=[78.0, 80.0],
    )

    result = process_granule(path, config)

    assert len(result) == 1
    assert result.iloc[0]["precip_rate_mm_per_hr"] == 2.0


@pytest.mark.parametrize(
    "units",
    ["mm", "cm/hr", "m/hr", "in/hr", "kg m-2 s-1"],
)
def test_rejects_unsupported_precipitation_units(config, tmp_path, units):
    path = _named_granule(tmp_path, "20210101-S000000")

    _write_test_granule(
        path,
        rain=[[2.0]],
        lat=[28.0],
        lon=[78.0],
        units=units,
    )

    with pytest.raises(ValueError, match="Unsupported units"):
        process_granule(path, config)


@pytest.mark.parametrize("units", ["mm/hr", "mmh-1", "mm/hour"])
def test_accepts_supported_rainfall_rate_units(config, tmp_path, units):
    path = _named_granule(tmp_path, "20210101-S000000")

    _write_test_granule(
        path,
        rain=[[2.0]],
        lat=[28.0],
        lon=[78.0],
        units=units,
    )

    result = process_granule(path, config)

    assert result.iloc[0]["precip_rate_mm_per_hr"] == 2.0
    assert result.iloc[0]["interval_precip_mm"] == 1.0


def test_bounding_box_includes_boundary_coordinates(config, tmp_path):
    path = _named_granule(tmp_path, "20210101-S000000")

    _write_test_granule(
        path,
        rain=np.ones((2, 2)),
        lat=[27.5, 32.5],
        lon=[76.5, 82.5],
    )

    result = process_granule(path, config)

    assert len(result) == 4
    assert set(result["latitude"]) == {27.5, 32.5}
    assert set(result["longitude"]) == {76.5, 82.5}


def test_ingest_handles_multiple_and_duplicate_granules(
    config, tmp_path, monkeypatch
):
    first = _named_granule(tmp_path, "20210101-S000000", "V07B")
    second = _named_granule(tmp_path, "20210101-S003000", "V07B")

    _write_test_granule(first, [[2.0]], [28.0], [78.0])
    _write_test_granule(second, [[4.0]], [28.0], [78.0])

    sources = {
        first.name: first,
        second.name: second,
    }

    def fake_download(url, destination):
        return sources[Path(urlparse(url).path).name]

    from urllib.parse import urlparse
    from pathlib import Path

    monkeypatch.setattr(imerg_module, "download_granule", fake_download)

    output = tmp_path / "processed" / "rainfall.csv"

    result = ingest(
        [
            f"https://example.test/{first.name}",
            f"https://example.test/{first.name}",
            f"https://example.test/{second.name}",
        ],
        config,
        tmp_path / "raw",
        output,
    )

    assert len(result) == 2
    assert set(result["version"]) == {"V07B"}
    assert output.exists()

    saved = pd.read_csv(output)
    assert len(saved) == 2

    metadata_path = output.with_suffix(".metadata.json")
    assert metadata_path.exists()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["version"] == ["V07B"]
    assert metadata["rate_units"] == "mm/hr"
    assert metadata["interval_depth_units"] == "mm"


def test_ingest_empty_input_writes_empty_csv_and_metadata(config, tmp_path):
    output = tmp_path / "empty" / "rainfall.csv"

    result = ingest([], config, tmp_path / "raw", output)

    assert result.empty
    assert output.exists()
    assert list(pd.read_csv(output).columns) == imerg_module.OUTPUT_COLUMNS

    metadata_path = output.with_suffix(".metadata.json")
    assert metadata_path.exists()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["version"] == []
    assert metadata["product"] == config.product
