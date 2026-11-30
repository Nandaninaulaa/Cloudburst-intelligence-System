"""Tests for the versioned model artifact manifest (issue #33)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.prediction.model_manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestValidationError,
    compute_sha256,
    load_manifest,
    validate_manifest,
)


def _write_manifest(tmp_path: Path, payload: dict) -> Path:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return manifest_path


def _make_artifact(tmp_path: Path, filename: str, content: bytes = b"dummy-model") -> str:
    p = tmp_path / filename
    p.write_bytes(content)
    return compute_sha256(p)


def test_committed_model_manifest_is_valid():
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "model" / "manifest.json"
    report = validate_manifest(manifest_path, model_dir=repo_root / "model")
    assert report.manifest_version == MANIFEST_SCHEMA_VERSION
    assert not report.has_required_failures
    for artifact_id, result in report.results.items():
        assert result.status == "ok", f"{artifact_id} failed: {result.detail}"
        # Legacy committed artifacts must honestly report unknown metadata
        assert any(m.startswith("training_metadata.") for m in result.unknown_metadata)


def test_valid_temporary_manifest_all_ok(tmp_path: Path):
    rf_sha = _make_artifact(tmp_path, "rf.pkl", b"rf-bytes")
    xgb_sha = _make_artifact(tmp_path, "xgb.pkl", b"xgb-bytes")

    manifest_path = _write_manifest(tmp_path, {
        "manifest_version": "1.0",
        "artifacts": [
            {
                "id": "rf",
                "filename": "rf.pkl",
                "model_family": "random_forest",
                "artifact_format": "joblib_pkl",
                "feature_schema_version": "TABULAR_V1",
                "required": True,
                "sha256": rf_sha,
                "training_metadata": {"trained_at": "2026-01-01T00:00:00Z"},
                "library_versions": {"scikit-learn": "1.5.0"},
            },
            {
                "id": "xgb",
                "filename": "xgb.pkl",
                "model_family": "xgboost",
                "artifact_format": "joblib_pkl",
                "feature_schema_version": "TABULAR_V1",
                "required": False,
                "sha256": xgb_sha,
                "training_metadata": {"trained_at": None},
                "library_versions": {"xgboost": None},
            },
        ],
    })

    report = validate_manifest(manifest_path)
    assert report.is_usable("rf")
    assert report.is_usable("xgb")
    assert not report.has_required_failures
    assert report.blocking_errors == []
    assert report.results["rf"].unknown_metadata == []
    assert "training_metadata.trained_at" in report.results["xgb"].unknown_metadata
    assert "library_versions.xgboost" in report.results["xgb"].unknown_metadata


def test_missing_required_fields_flagged_invalid_entry(tmp_path: Path):
    manifest_path = _write_manifest(tmp_path, {
        "manifest_version": "1.0",
        "artifacts": [
            {
                "id": "rf",
                "filename": "rf.pkl",
                # missing model_family, artifact_format, feature_schema_version, sha256
                "required": True,
            }
        ],
    })

    report = validate_manifest(manifest_path)
    res = report.results["rf"]
    assert res.status == "invalid_entry"
    assert not res.usable
    assert report.has_required_failures


def test_missing_required_vs_missing_optional_are_distinguishable(tmp_path: Path):
    manifest_path = _write_manifest(tmp_path, {
        "manifest_version": "1.0",
        "artifacts": [
            {
                "id": "rf",
                "filename": "missing_rf.pkl",
                "model_family": "random_forest",
                "artifact_format": "joblib_pkl",
                "feature_schema_version": "TABULAR_V1",
                "required": True,
                "sha256": "0" * 64,
            },
            {
                "id": "xgb",
                "filename": "missing_xgb.pkl",
                "model_family": "xgboost",
                "artifact_format": "joblib_pkl",
                "feature_schema_version": "TABULAR_V1",
                "required": False,
                "sha256": "0" * 64,
            },
        ],
    })

    report = validate_manifest(manifest_path)
    assert report.results["rf"].status == "missing_required"
    assert report.results["xgb"].status == "missing_optional"
    assert report.has_required_failures


def test_checksum_mismatch_reported_before_use(tmp_path: Path):
    _make_artifact(tmp_path, "rf.pkl", b"actual-modified-bytes")
    manifest_path = _write_manifest(tmp_path, {
        "manifest_version": "1.0",
        "artifacts": [
            {
                "id": "rf",
                "filename": "rf.pkl",
                "model_family": "random_forest",
                "artifact_format": "joblib_pkl",
                "feature_schema_version": "TABULAR_V1",
                "required": True,
                "sha256": "a" * 64,
            }
        ],
    })

    report = validate_manifest(manifest_path)
    assert report.results["rf"].status == "checksum_mismatch"
    assert not report.is_usable("rf")
    assert report.has_required_failures


def test_unsupported_feature_schema_version_reported(tmp_path: Path):
    sha = _make_artifact(tmp_path, "xgb.pkl", b"xgb")
    manifest_path = _write_manifest(tmp_path, {
        "manifest_version": "1.0",
        "artifacts": [
            {
                "id": "xgb",
                "filename": "xgb.pkl",
                "model_family": "xgboost",
                "artifact_format": "joblib_pkl",
                "feature_schema_version": "TABULAR_V99",
                "required": False,
                "sha256": sha,
            }
        ],
    })

    report = validate_manifest(manifest_path)
    assert report.results["xgb"].status == "unsupported_schema"
    assert not report.is_usable("xgb")
    assert len(report.blocking_errors) == 1


@pytest.mark.parametrize("bad_version", ["2.0", "0.1", ""])
def test_unsupported_manifest_version_raises(tmp_path: Path, bad_version: str):
    manifest_path = _write_manifest(tmp_path, {
        "manifest_version": bad_version,
        "artifacts": [],
    })
    with pytest.raises(ManifestValidationError):
        load_manifest(manifest_path)
