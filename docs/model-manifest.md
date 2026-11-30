# Model Artifact Manifest (`model/manifest.json`)

The model artifact manifest provides a versioned, checksum-verified inventory of all trained ML artifacts used by the CloudBurst Intelligence System (`src/prediction/model_manifest.py`).

## Schema (`manifest_version: "1.0"`)

Top-level fields:

- `manifest_version` (string): Schema version (`"1.0"`). Unsupported versions fail validation before any artifact is loaded.
- `artifacts` (list): Array of artifact descriptors. Each entry requires:
  - `id` (string): Logical identifier (`rf`, `xgb`, `stacking`, `lstm`, `lstm_scaler`).
  - `filename` (string): Filename relative to the model directory.
  - `model_family` (string): Model family (`random_forest`, `xgboost`, `stacking_ensemble`, `attention_lstm`, `minmax_scaler`).
  - `artifact_format` (string): Serialization format (`joblib_pkl`, `keras`).
  - `feature_schema_version` (string): Expected input contract (`TABULAR_V1`, `RAINFALL_SEQUENCE_V1`).
  - `required` (boolean): Whether the application requires this artifact to start (`true` for `rf`, `false` for optional estimators).
  - `sha256` (string): Expected lowercase SHA-256 hex digest of the artifact file.
  - `training_metadata` (object, optional): Provenance such as `provenance`, `trained_at`, `training_script`, `dataset`. Unknown fields are set to `null` rather than invented.
  - `library_versions` (object, optional): Library versions used during training (`scikit-learn`, `xgboost`, `tensorflow`, `joblib`). Unknown versions are set to `null`.

## Validation Behavior

`validate_manifest(manifest_path, model_dir)` checks:

1. **Manifest structure & version**: Rejects missing/malformed JSON or unsupported `manifest_version`.
2. **Entry completeness**: Flags entries missing required fields as `invalid_entry`.
3. **Feature-schema compatibility**: Flags entries with unknown `feature_schema_version` as `unsupported_schema`.
4. **File presence**: Distinguishes `missing_required` from `missing_optional` so missing optional models are not confused with corrupted or incompatible files.
5. **Checksum integrity**: Computes SHA-256 before loading and flags mismatches as `checksum_mismatch`.

## Legacy Artifacts & Migration Path

For pre-manifest or legacy committed artifacts:

- Unknown training dates, datasets, and library versions are recorded as `null` with `provenance: "legacy_committed_artifact"`.
- If a checkout has no `manifest.json`, `load_models()` logs a legacy-compatibility notice and falls back to filename discovery.
- To migrate a newly trained or re-exported model into the manifest:
  1. Compute its SHA-256 digest (`shasum -a 256 model/<filename>`).
  2. Update the corresponding entry in `model/manifest.json` with the new `sha256`, `trained_at` ISO timestamp, `dataset`, and exact `library_versions`.
  3. Run `pytest tests/test_model_manifest.py` to verify manifest structure and checksums.
