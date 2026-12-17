# Enterprise AIOps — Proactive Incident Early Warning (`incident_next_30m`)

## Overview
- **Goal:** Predict whether a currently normal server (`is_anomaly == 0`) will experience a new incident within the next 30 minutes (`incident_next_30m`).
- **Dataset:** Synthetic AIOps telemetry (200,000 raw rows, 50 columns, 100 servers, 5-minute UTC intervals).

## Methodology
1. **Data Cleaning:** Removed 2,000 exact duplicates, dropped 300 invalid timestamps, normalized categoricals, coerced numeric telemetry, cleaned out-of-range values, and flagged extreme latency/response spikes without erasing genuine stress signals.
2. **Leakage-Safe Feature Engineering & Split:** Filtered to currently normal rows (`is_anomaly == 0`), excluded all four target columns from `X`, split chronologically with a 30-minute boundary gap, and created past-only per-server lag and rolling features.
3. **Model & Evaluation:** Trained a `HistGradientBoostingClassifier` (`class_weight="balanced"`) and evaluated on unseen future test rows:
   - **Baseline PR-AUC (test positive rate):** 0.0891
   - **Model Test PR-AUC:** 0.1954

## Files Included
- `*.ipynb`: Full Jupyter Notebook with code, metrics, and plots.
- `README.md`: Project overview and results summary.
- `demo_metrics.json`: Saved evaluation metrics.
- `pr_and_features.png`: Precision-Recall curve and top feature importances.
- `aiops_early_warning_model.joblib`: Trained scikit-learn pipeline.

## Note on Synthetic Data
This dataset comes from a simplified synthetic generator with weak pre-incident signals; results demonstrate AIOps workflow and leakage-safe evaluation rather than production readiness.
