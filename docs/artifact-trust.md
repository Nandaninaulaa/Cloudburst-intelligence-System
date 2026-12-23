# Trusted Model Artifact Loading

`joblib` / `pickle` files can execute arbitrary code when deserialized. Before
CloudBurst calls any deserializer (`joblib.load`, `keras.models.load_model`),
`src/prediction/artifact_trust.py` enforces:

1. **Approved directory containment** — rejects absolute paths outside approved
   directories and rejects `..` path traversal.
2. **Symlink rejection** — rejects symlinked files or directory components and
   opens the artifact with `O_NOFOLLOW`.
3. **Regular-file check** — verifies `stat.S_ISREG` on the opened descriptor.
4. **Explicit allowlist + SHA-256** — streams the file descriptor and checks the
   digest with `hmac.compare_digest` *before* deserialization.

Never pass uploaded or downloaded untrusted `.pkl` files to `joblib.load`.

## Approval Workflow

1. Train or obtain a reviewed artifact locally inside `model/`.
2. Compute its SHA-256 digest:
   ```bash
   sha256sum model/<artifact>.pkl
   ```
3. Record the filename and digest in `model/manifest.json` (the versioned
   manifest tracked in #33), or point `CLOUDBURST_TRUSTED_MANIFEST` at a
   manifest file in a read-only location.
4. If no manifest JSON is present yet, `default_policy_for_dir` falls back to
   `PINNED_MODEL_SHA256` for the bundled prototype artifacts.
5. Optional models that fail trust verification are disabled with a diagnostic
   log message; the required Random Forest model fails closed.

## Residual Trust Risks

- SHA-256 verification confirms file integrity against a trusted digest; it
  **does not sandbox** code execution inside an approved pickle artifact.
- An attacker who can modify both an artifact *and* the trusted manifest (or
  source code) bypasses local hash verification.
- Keep `model/` and any manifest file read-only for the runtime user to limit
  local TOCTOU swaps between verification and path-based loading.
