"""Secure local model-artifact loading and trust-boundary enforcement (#65).

Joblib/pickle artifacts can execute arbitrary Python code during
deserialization. This module verifies directory containment, symlink rejection,
regular-file checks, allowlist membership, and SHA-256 digests on an opened
``O_NOFOLLOW`` file descriptor *before* any deserializer is invoked.

Manifest integration
--------------------
To avoid duplicating the manifest schema proposed in #33, ``load_policy_from_manifest``
reads an existing JSON manifest directly (supporting ``artifacts`` as either a
list of entries or a mapping keyed by filename). It does not define a second
competing manifest schema on disk.

Residual risks
--------------
- SHA-256 verification confirms integrity against a trusted digest; it does not
  sandbox pickle execution once an approved file is passed to ``joblib.load``.
- If an attacker can modify both the artifact *and* the local trusted manifest
  or source tree, hash verification alone cannot stop them.
- Between closing the verified descriptor and calling a path-based loader
  (e.g. ``joblib.load(path)``), a local attacker with write access to the
  model directory could attempt a TOCTOU swap; keep model directories
  read-only for the serving user.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")

_CHUNK_BYTES = 64 * 1024
_HEX64 = frozenset("0123456789abcdef")

# Fallback pinned SHA-256 digests for the bundled prototype artifacts in model/.
# Used only when no manifest JSON (#33) is present yet.
PINNED_MODEL_SHA256: Dict[str, str] = {
    "rf_cloudburst_model.pkl": "7ae424e4b0a61819e9b24c07049bba8432f42cc9aeba5c2f4f95828fdba7b2a2",
    "xgb_cloudburst_model.pkl": "8e72b75f16574df2ab7b95b0a9f8c62637cffb651c1c466c17528626189f5dec",
    "stacking_cloudburst_model.pkl": "ef7939980cade132fba31fa5c07b778c89b9925f6d00402bf6935a66904fa8e6",
    "cloudburst_lstm_model.keras": "3ca77b371f82de95eebc94da99e94ac7bee17c6b0ca213771ca873704b102268",
    "lstm_scaler.pkl": "752c72acff27234c164c7711c349b69f8963868dc70b0a518b94c17f4da0324e",
    "cloudburst_model.pkl": "a5715f6f5ef29d741fc931c056bc5cc74c278c3babdb8bef5c03b4cc0ff3fa21",
    "best_cloudburst_lstm.keras": "65d7dc74330c865255ff86e25777ea3033d53af96fc58b817334a8e3c4d2b034",
}


class ArtifactTrustError(ValueError):
    """Raised when an artifact fails trust-boundary verification prior to loading."""


@dataclass(frozen=True)
class TrustedArtifactPolicy:
    """Approved directories and expected SHA-256 digests for local artifacts."""

    approved_dirs: Tuple[Path, ...]
    trusted_hashes: Mapping[str, str]

    def __post_init__(self) -> None:
        resolved_dirs = tuple(Path(os.path.realpath(d)) for d in self.approved_dirs)
        if not resolved_dirs:
            raise ArtifactTrustError("At least one approved artifact directory must be configured.")
        normalised: Dict[str, str] = {}
        for name, digest in self.trusted_hashes.items():
            clean_name = _normalise_artifact_key(name)
            clean_digest = _normalise_sha256(digest, clean_name)
            normalised[clean_name] = clean_digest
        object.__setattr__(self, "approved_dirs", resolved_dirs)
        object.__setattr__(self, "trusted_hashes", normalised)


def _normalise_artifact_key(name: str) -> str:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ArtifactTrustError("Artifact name must be a non-empty string without null bytes.")
    if Path(name).is_absolute() or ".." in Path(name).parts or "/" in name or "\\" in name:
        raise ArtifactTrustError(f"Artifact policy entry must be a plain filename: {name!r}")
    return name


def _normalise_sha256(digest: str, label: str) -> str:
    if not isinstance(digest, str):
        raise ArtifactTrustError(f"Trusted digest for {label!r} must be a 64-character hex string.")
    lower = digest.strip().lower()
    if len(lower) != 64 or any(ch not in _HEX64 for ch in lower):
        raise ArtifactTrustError(f"Trusted digest for {label!r} must be a 64-character hex string.")
    return lower


def _extract_hash_from_entry(entry: Mapping[str, Any]) -> Optional[str]:
    for key in ("sha256", "checksum", "digest"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            raw = val.strip()
            if raw.lower().startswith("sha256:"):
                raw = raw.split(":", 1)[1].strip()
            return raw
    return None


def load_policy_from_manifest(
    manifest_path: Path | str,
    *,
    approved_dirs: Sequence[Path | str],
) -> TrustedArtifactPolicy:
    """Build a ``TrustedArtifactPolicy`` from a #33-style JSON manifest.

    Accepts ``{"artifacts": [{"filename": ..., "sha256": ...}]}``,
    ``{"artifacts": {"name.pkl": {"sha256": ...}}}``, or a flat
    ``{"name.pkl": "<sha256>"}`` mapping.
    """
    mpath = Path(manifest_path)
    try:
        raw = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactTrustError(f"Unable to read trusted artifact manifest {mpath.name}: {exc}") from exc

    if not isinstance(raw, Mapping):
        raise ArtifactTrustError("Trusted artifact manifest must be a JSON object.")

    hashes: Dict[str, str] = {}
    artifacts = raw.get("artifacts", raw)
    if isinstance(artifacts, list):
        for item in artifacts:
            if not isinstance(item, Mapping):
                raise ArtifactTrustError("Manifest artifact entries must be JSON objects.")
            filename = item.get("filename") or item.get("name") or item.get("path")
            digest = _extract_hash_from_entry(item)
            if not isinstance(filename, str) or not digest:
                raise ArtifactTrustError("Manifest artifact entry is missing filename or SHA-256 digest.")
            hashes[filename] = digest
    elif isinstance(artifacts, Mapping):
        for key, value in artifacts.items():
            if isinstance(value, str):
                hashes[str(key)] = value
            elif isinstance(value, Mapping):
                digest = _extract_hash_from_entry(value)
                if not digest:
                    raise ArtifactTrustError(f"Manifest entry {key!r} is missing a SHA-256 digest.")
                hashes[str(key)] = digest
            else:
                raise ArtifactTrustError(f"Invalid manifest entry for {key!r}.")
    else:
        raise ArtifactTrustError("Manifest 'artifacts' field must be a list or object.")

    if not hashes:
        raise ArtifactTrustError("Trusted artifact manifest contains no artifact digests.")
    return TrustedArtifactPolicy(approved_dirs=tuple(Path(d) for d in approved_dirs), trusted_hashes=hashes)


def default_policy_for_dir(
    model_dir: Path | str,
    *,
    manifest_env_var: str = "CLOUDBURST_TRUSTED_MANIFEST",
    fallback_hashes: Mapping[str, str] = PINNED_MODEL_SHA256,
) -> TrustedArtifactPolicy:
    """Resolve the active trust policy for ``model_dir``.

    Precedence:
    1. Explicit manifest path in ``CLOUDBURST_TRUSTED_MANIFEST`` env var.
    2. ``<model_dir>/manifest.json`` (manifest #33).
    3. ``PINNED_MODEL_SHA256`` fallback for bundled repository artifacts.
    """
    base = Path(model_dir)
    env_manifest = os.environ.get(manifest_env_var, "").strip()
    if env_manifest:
        return load_policy_from_manifest(env_manifest, approved_dirs=(base,))
    manifest_path = base / "manifest.json"
    if manifest_path.exists():
        return load_policy_from_manifest(manifest_path, approved_dirs=(base,))
    return TrustedArtifactPolicy(approved_dirs=(base,), trusted_hashes=fallback_hashes)


def compute_sha256_fd(fd: int) -> str:
    """Stream an already-opened file descriptor and return its SHA-256 hex digest."""
    digest = hashlib.sha256()
    while True:
        chunk = os.read(fd, _CHUNK_BYTES)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def compute_sha256(path: Path | str) -> str:
    """Return the lowercase SHA-256 hex digest of a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _check_no_symlink_components(candidate: Path, approved_dir: Path) -> None:
    """Reject any symlink at or beneath ``approved_dir`` leading to ``candidate``."""
    try:
        rel = candidate.relative_to(approved_dir)
    except ValueError:
        return
    current = approved_dir
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ArtifactTrustError(f"Refusing to load symlinked artifact path: {candidate.name}")


def resolve_and_verify_artifact(
    artifact_path: Path | str,
    policy: TrustedArtifactPolicy,
) -> Path:
    """Validate path containment, symlink safety, allowlist, and SHA-256 digest.

    Raises ``ArtifactTrustError`` before any deserialization can occur.
    """
    raw = str(artifact_path)
    if not raw or "\x00" in raw:
        raise ArtifactTrustError("Invalid artifact path.")

    candidate = Path(raw)
    if ".." in candidate.parts:
        raise ArtifactTrustError(f"Path traversal rejected for artifact: {candidate.name or raw}")

    matched_dir: Optional[Path] = None
    if candidate.is_absolute():
        abs_lexical = Path(os.path.abspath(raw))
        resolved = Path(os.path.realpath(raw))
        for approved in policy.approved_dirs:
            if resolved.is_relative_to(approved):
                matched_dir = approved
                if abs_lexical.is_relative_to(approved):
                    _check_no_symlink_components(abs_lexical, approved)
                break
        if matched_dir is None:
            raise ArtifactTrustError(f"Artifact is outside approved directories: {candidate.name}")
        target = resolved
    else:
        for approved in policy.approved_dirs:
            attempt = approved / candidate
            _check_no_symlink_components(attempt, approved)
            resolved = Path(os.path.realpath(attempt))
            if not resolved.is_relative_to(approved):
                raise ArtifactTrustError(f"Artifact escapes approved directory: {candidate.name}")
            if resolved.exists():
                matched_dir = approved
                target = resolved
                break
        if matched_dir is None:
            raise ArtifactTrustError(f"Artifact not found in approved directories: {candidate.name}")

    # Double-check the filename itself is not a symlink even on absolute paths.
    if candidate.is_symlink() or target.is_symlink():
        raise ArtifactTrustError(f"Refusing to load symlinked artifact: {target.name}")

    artifact_key = target.name
    expected_sha256 = policy.trusted_hashes.get(artifact_key)
    if expected_sha256 is None:
        raise ArtifactTrustError(f"Artifact is not listed in the trusted allowlist: {artifact_key}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(target), flags)
    except OSError as exc:
        raise ArtifactTrustError(f"Cannot safely open artifact {artifact_key}: {exc.strerror or exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ArtifactTrustError(f"Artifact must be a regular file: {artifact_key}")
        actual_sha256 = compute_sha256_fd(fd)
    finally:
        os.close(fd)

    if not hmac.compare_digest(actual_sha256, expected_sha256):
        raise ArtifactTrustError(
            f"SHA-256 mismatch for artifact {artifact_key}: "
            f"expected {expected_sha256[:12]}…, got {actual_sha256[:12]}…"
        )
    return target


def load_trusted_artifact(
    artifact_path: Path | str,
    loader: Callable[[Path], T],
    policy: TrustedArtifactPolicy,
) -> T:
    """Verify ``artifact_path`` against ``policy`` before invoking ``loader``."""
    verified_path = resolve_and_verify_artifact(artifact_path, policy)
    return loader(verified_path)


def list_trusted_artifacts(policy: TrustedArtifactPolicy) -> Iterable[str]:
    """Return sorted trusted artifact filenames in ``policy``."""
    return sorted(policy.trusted_hashes)
