from datetime import datetime, timezone

import h5py
import numpy as np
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