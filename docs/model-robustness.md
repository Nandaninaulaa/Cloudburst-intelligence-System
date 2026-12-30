# Offline model robustness and feature-sensitivity experiments (#69)

This reproducible **synthetic sensitivity study** is separate from temporal
regression/drift baselines (#57) and probability calibration (#56). It is not
a holdout evaluation, measured forecast skill, calibration, causal effect,
official weather warning, or proof that changes must be monotonic.

## Run

From the repository root (after installing project requirements):

```bash
python scripts/stress_test_models.py --seed 17 --scenarios 5 --output artifacts/model_stress
python -m pytest -q
```

The default uses **deterministic fake estimators**, not fitted weights; it can
be run without saved model files, network access, environment variables, or
Streamlit. It reports each fake estimator and the combined dashboard-style
heuristic score separately.

To evaluate a local set of **trusted** artifacts instead:

```bash
python scripts/stress_test_models.py --model-dir model --scenarios 8 --seed 42 --output artifacts/model_stress_saved
```

Warning: scikit-learn/joblib model files are pickle-based and may execute code
when loaded; only use artifacts you trust. Missing or incompatible optional
estimators are reported as unavailable instead of being replaced with fake
models. A missing Random Forest leaves the combined score unavailable.
No model is trained, recalibrated, downloaded or persisted by the harness.

Options: `--scale` multiplies the perturbation steps,
`--jump-tolerance` flags absolute output differences
in **score points**, `--boundary-epsilon` controls how
close threshold probes are to each heuristic threshold, and `--no-plots`
disables SVG generation.

## Experiment design

- Builds validated 16-feature tabular inputs with `tabular_features`,
  plus historical rainfall sequences with `rainfall_sequence` and,
  when present, a scaler and `lstm_input`. The feature and
  sequence contracts are not modified.
- Uses a fixed timestamp and seeded synthetic meteorological scenarios; varies
  current rainfall, humidity, pressure, and each of the three rainfall lags,
  one at a time in both directions. Joint probes adjust rainfall with humidity,
  pressure, and the newest lag.
- Applies bounded perturbations without exceeding the contract's humidity
  (0–100%), pressure (300–1100 hPa), or nonnegative rainfall ranges. A `clipped`
  flag discloses when the requested step was curtailed.
- Probes both sides of existing heuristic thresholds: rainfall 50, 100 and
  150 mm/h, humidity 85 and 95%, pressure 1000 hPa. **A flagged jump** means
  the absolute score change between two probes exceeded the configured
  tolerance; it does *not* prove a mathematical discontinuity or bug.
- Separately checks invalid inputs (negative rainfall/lag, impossible
  humidity/pressure, NaN pressure) before any model inference.
- Reproduces the hybrid combination in `predict_for_watchlist` for
  synthetic inputs **with no elevation**. The model-specific scores are always
  reported independently and optional estimators are never silently replaced
  with fabricated fitted-model results.
- No monotonicity assertions are made. Perturbation results depend on the chosen
  scenarios and are not representative empirical performance estimates.

## Outputs

```text
artifacts/model_stress/
  stress_results.json      # metadata, availability, invalid-input results, probes
  stress_results.csv       # one row per perturbation, per-model deltas/status
  sensitivity_rf.svg       # max abs score change per feature on seeded cases
  sensitivity_xgb.svg
  sensitivity_stacking.svg
  sensitivity_lstm.svg
  sensitivity_combined.svg
```

The generated artifacts are local outputs; no live alerts, email, SMS,
external requests, emergency recommendations or automatic decision-making
are involved. Remove local artifact folders when they are no longer needed.

## Interpretation and limitations

- A fitted classifier may be non-monotone and can respond sharply to otherwise
  valid inputs; the harness reports changes instead of assigning correctness.
- Combined scores are **uncalibrated 0–100 prototype display scores**, not
  well-calibrated event probabilities or validated disaster-warning accuracy.
- The local scorer intentionally excludes live weather, location elevation,
  Streamlit, notifications, and real observations. It checks feature contracts
  and isolated sensitivity behavior only.
- The JSON explicitly marks missing models; `model_source` indicates
  whether the run used deterministic fakes or trusted saved artifacts.
- For real-world accuracy, use a separately designed temporally independent
  evaluation with appropriate positive cases and documented labels; do not
  infer it from these stress results.
