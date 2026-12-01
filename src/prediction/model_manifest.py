"""Versioned manifest validation for model artifacts (issue #33).

Validates ``model/manifest.json`` structure, manifest version, feature-schema
compatibility, artifact file presence, and SHA-256 checksums before artifacts
are loaded into inference.

Legacy artifacts whose training date, dataset, or library versions were not
recorded at training time represent those fields as ``null``; this module
reports them honestly as unknown provenance rather than inventing values.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

MANIFEST_SCHEMA_VERSION = "1.0"
SUPPORTED_MANIFEST_VERSIONS: Set[str] = {"1.0"}
SUPPORTED_FEATURE_SCHEMAS: Set[str] = {"TABULAR_V1", "RAINFALL_SEQUENCE_V1"}

REQUIRED_ARTIFACT_FIELDS = (
    "id",
    "filename",
    "model_family",
    "artifact_format",
    "feature_schema_version",
    "sha256",
)


class ManifestValidationError(ValueError):
    """Raised when the manifest itself is missing, unreadable, or unsupported."""


@dataclass(frozen=True)
class ArtifactCheckResult:
    """Validation outcome for a single artifact entry in the manifest."""

    artifact_id: str
    filename: str
    model_family: str
    required: bool
    status: str  # "ok", "missing_required", "missing_optional", "checksum_mismatch", "unsupported_schema", "invalid_entry"
    detail: str
    unknown_metadata: List[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.status == "ok"


@dataclass
class ManifestReport:
    """Aggregated validation report for a model manifest."""

    manifest_version: str
    results: Dict[str, ArtifactCheckResult]

    @property
    def blocking_errors(self) -> List[ArtifactCheckResult]:
        """Errors that prevent required artifacts from being used safely."""
        return [
            r for r in self.results.values()
            if (r.required and not r.usable)
            or r.status in ("checksum_mismatch", "unsupported_schema", "invalid_entry")
        ]

    @property
    def has_required_failures(self) -> bool:
        return any(r.required and not r.usable for r in self.results.values())

    def is_usable(self, artifact_id: str) -> bool:
        result = self.results.get(artifact_id)
        return bool(result and result.usable)


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for *file_path*."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_unknown_metadata(entry: Dict[str, Any]) -> List[str]:
    unknown: List[str] = []
    tm = entry.get("training_metadata")
    if not isinstance(tm, dict):
        unknown.append("training_metadata")
    else:
        for key, value in tm.items():
            if value is None or value == "":
                unknown.append(f"training_metadata.{key}")

    lv = entry.get("library_versions")
    if not isinstance(lv, dict):
        unknown.append("library_versions")
    else:
        for key, value in lv.items():
            if value is None or value == "":
                unknown.append(f"library_versions.{key}")
    return unknown


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Load and validate the top-level structure and version of *manifest_path*."""
    if not manifest_path.exists():
        raise ManifestValidationError(f"Manifest file not found: {manifest_path}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestValidationError(f"Failed to parse manifest JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ManifestValidationError("Manifest root must be a JSON object.")

    version = data.get("manifest_version")
    if not isinstance(version, str) or not version:
        raise ManifestValidationError("Manifest is missing 'manifest_version'.")
    if version not in SUPPORTED_MANIFEST_VERSIONS:
        raise ManifestValidationError(
            f"Unsupported manifest_version {version!r}; "
            f"supported versions: {sorted(SUPPORTED_MANIFEST_VERSIONS)}"
        )

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ManifestValidationError("Manifest must contain a non-empty 'artifacts' list.")

    return data


def validate_manifest(
    manifest_path: Path,
    model_dir: Optional[Path] = None,
    supported_schemas: Optional[Set[str]] = None,
) -> ManifestReport:
    """Validate manifest entries, file presence, schemas, and SHA-256 checksums."""
    data = load_manifest(manifest_path)
    base_dir = model_dir if model_dir is not None else manifest_path.parent
    schemas = supported_schemas if supported_schemas is not None else SUPPORTED_FEATURE_SCHEMAS

    results: Dict[str, ArtifactCheckResult] = {}

    for idx, entry in enumerate(data["artifacts"]):
        if not isinstance(entry, dict):
            key = f"entry_{idx}"
            results[key] = ArtifactCheckResult(
                artifact_id=key,
                filename="",
                model_family="",
                required=False,
                status="invalid_entry",
                detail="Artifact entry must be a JSON object.",
            )
            continue

        artifact_id = str(entry.get("id") or f"entry_{idx}")
        filename = str(entry.get("filename") or "")
        model_family = str(entry.get("model_family") or "")
        required = bool(entry.get("required", False))
        unknown_meta = _collect_unknown_metadata(entry)

        missing_fields = [
            f for f in REQUIRED_ARTIFACT_FIELDS
            if not isinstance(entry.get(f), str) or not entry.get(f, "").strip()
        ]
        if missing_fields:
            results[artifact_id] = ArtifactCheckResult(
                artifact_id=artifact_id,
                filename=filename,
                model_family=model_family,
                required=required,
                status="invalid_entry",
                detail=f"Missing required manifest fields: {', '.join(missing_fields)}",
                unknown_metadata=unknown_meta,
            )
            continue

        schema_version = entry["feature_schema_version"]
        if schema_version not in schemas:
            results[artifact_id] = ArtifactCheckResult(
                artifact_id=artifact_id,
                filename=filename,
                model_family=model_family,
                required=required,
                status="unsupported_schema",
                detail=(
                    f"Unsupported feature_schema_version {schema_version!r}; "
                    f"supported: {sorted(schemas)}"
                ),
                unknown_metadata=unknown_meta,
            )
            continue

        artifact_path = base_dir / filename
        if not artifact_path.exists():
            status = "missing_required" if required else "missing_optional"
            results[artifact_id] = ArtifactCheckResult(
                artifact_id=artifact_id,
                filename=filename,
                model_family=model_family,
                required=required,
                status=status,
                detail=f"Artifact file not found at {artifact_path}",
                unknown_metadata=unknown_meta,
            )
            continue

        expected_sha = entry["sha256"].lower()
        actual_sha = compute_sha256(artifact_path)
        if actual_sha != expected_sha:
            results[artifact_id] = ArtifactCheckResult(
                artifact_id=artifact_id,
                filename=filename,
                model_family=model_family,
                required=required,
                status="checksum_mismatch",
                detail=(
                    f"SHA-256 mismatch for {filename}: "
                    f"expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                ),
                unknown_metadata=unknown_meta,
            )
            continue

        results[artifact_id] = ArtifactCheckResult(
            artifact_id=artifact_id,
            filename=filename,
            model_family=model_family,
            required=required,
            status="ok",
            detail="Verified",
            unknown_metadata=unknown_meta,
        )

    return ManifestReport(
        manifest_version=data["manifest_version"],
        results=results,
    )
