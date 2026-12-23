"""Unit tests for secure model-artifact loading and trust boundaries (#65)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.prediction.artifact_trust import (
    ArtifactTrustError,
    TrustedArtifactPolicy,
    compute_sha256,
    default_policy_for_dir,
    load_policy_from_manifest,
    load_trusted_artifact,
    resolve_and_verify_artifact,
)


def _write_artifact(directory: Path, name: str, content: bytes) -> tuple[Path, str]:
    path = directory / name
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def test_valid_approved_artifact_loads_after_verification(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    artifact, digest = _write_artifact(model_dir, "rf_cloudburst_model.pkl", b"safe-dummy-bytes")
    policy = TrustedArtifactPolicy(
        approved_dirs=(model_dir,),
        trusted_hashes={"rf_cloudburst_model.pkl": digest},
    )
    loader = MagicMock(return_value="sentinel-model")
    loaded = load_trusted_artifact(artifact, loader, policy)
    assert loaded == "sentinel-model"
    loader.assert_called_once_with(artifact.resolve())
    assert compute_sha256(artifact) == digest


def test_hash_mismatch_rejects_and_never_invokes_loader(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    artifact, digest = _write_artifact(model_dir, "rf_cloudburst_model.pkl", b"original")
    artifact.write_bytes(b"tampered")
    policy = TrustedArtifactPolicy(
        approved_dirs=(model_dir,),
        trusted_hashes={"rf_cloudburst_model.pkl": digest},
    )
    loader = MagicMock()
    with pytest.raises(ArtifactTrustError, match="SHA-256 mismatch"):
        load_trusted_artifact(artifact, loader, policy)
    loader.assert_not_called()


def test_unlisted_artifact_is_rejected(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    artifact, _ = _write_artifact(model_dir, "uploaded.pkl", b"untrusted")
    policy = TrustedArtifactPolicy(
        approved_dirs=(model_dir,),
        trusted_hashes={"rf_cloudburst_model.pkl": "a" * 64},
    )
    loader = MagicMock()
    with pytest.raises(ArtifactTrustError, match="not listed"):
        load_trusted_artifact(artifact, loader, policy)
    loader.assert_not_called()


def test_path_traversal_and_outside_dir_rejected(tmp_path: Path):
    model_dir = tmp_path / "model"
    outside_dir = tmp_path / "outside"
    model_dir.mkdir()
    outside_dir.mkdir()
    outside_file, digest = _write_artifact(outside_dir, "evil.pkl", b"outside")
    policy = TrustedArtifactPolicy(
        approved_dirs=(model_dir,),
        trusted_hashes={"evil.pkl": digest},
    )
    loader = MagicMock()
    with pytest.raises(ArtifactTrustError, match="traversal"):
        load_trusted_artifact("../outside/evil.pkl", loader, policy)
    with pytest.raises(ArtifactTrustError, match="outside approved directories"):
        load_trusted_artifact(outside_file, loader, policy)
    loader.assert_not_called()


def test_symlink_escape_rejected_and_never_loaded(tmp_path: Path):
    model_dir = tmp_path / "model"
    outside_dir = tmp_path / "outside"
    model_dir.mkdir()
    outside_dir.mkdir()
    target, digest = _write_artifact(outside_dir, "rf_cloudburst_model.pkl", b"outside-data")
    link = model_dir / "rf_cloudburst_model.pkl"
    link.symlink_to(target)

    policy = TrustedArtifactPolicy(
        approved_dirs=(model_dir,),
        trusted_hashes={"rf_cloudburst_model.pkl": digest},
    )
    loader = MagicMock()
    with pytest.raises(ArtifactTrustError, match="symlink|outside approved"):
        load_trusted_artifact(link, loader, policy)
    loader.assert_not_called()


def test_load_policy_from_manifest_supports_list_and_mapping_schemas(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    artifact, digest = _write_artifact(model_dir, "xgb_cloudburst_model.pkl", b"xgb-bytes")

    list_manifest = tmp_path / "manifest_list.json"
    list_manifest.write_text(
        json.dumps({
            "schema_version": 1,
            "artifacts": [{"filename": "xgb_cloudburst_model.pkl", "sha256": f"sha256:{digest}"}],
        }),
        encoding="utf-8",
    )
    p1 = load_policy_from_manifest(list_manifest, approved_dirs=(model_dir,))
    assert resolve_and_verify_artifact(artifact, p1) == artifact.resolve()

    map_manifest = tmp_path / "manifest_map.json"
    map_manifest.write_text(
        json.dumps({"artifacts": {"xgb_cloudburst_model.pkl": {"checksum": digest}}}),
        encoding="utf-8",
    )
    p2 = load_policy_from_manifest(map_manifest, approved_dirs=(model_dir,))
    assert resolve_and_verify_artifact(artifact, p2) == artifact.resolve()


def test_default_policy_prefers_env_manifest(tmp_path: Path, monkeypatch):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _, digest = _write_artifact(model_dir, "custom.pkl", b"custom")
    manifest = tmp_path / "trusted.json"
    manifest.write_text(json.dumps({"custom.pkl": digest}), encoding="utf-8")
    monkeypatch.setenv("CLOUDBURST_TRUSTED_MANIFEST", str(manifest))
    policy = default_policy_for_dir(model_dir)
    assert policy.trusted_hashes == {"custom.pkl": digest}


def test_policy_rejects_bad_names_and_bad_digests(tmp_path: Path):
    with pytest.raises(ArtifactTrustError, match="plain filename"):
        TrustedArtifactPolicy(approved_dirs=(tmp_path,), trusted_hashes={"../x.pkl": "a" * 64})
    with pytest.raises(ArtifactTrustError, match="64-character"):
        TrustedArtifactPolicy(approved_dirs=(tmp_path,), trusted_hashes={"x.pkl": "not-a-hash"})
