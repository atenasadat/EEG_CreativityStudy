# Analysis excluding P11 and P20 — 21 October 2026

Both participants are excluded entirely from EEG session inputs, behavioral coding, creativity scores, and aha-event JSON. The remaining data are unchanged. This leaves **17 participants / 68 sessions**, and **13 participants for paired ERP/TFR analyses**. The original and full updated results are preserved. This is an exclusion sensitivity analysis; it does not establish participant-exclusion criteria.

| Test | Excluding P11/P20: p | At .05 |
|---|---:|---|
| Parietal Theta, 0–4 s (FDR) | 0.0795898 | not significant |
| Parietal Theta, 1–2 s (FDR) | 0.0942383 | not significant |
| Parietal Theta, 2–3 s (FDR) | 0.0908203 | not significant |
| Frontal Alpha, 0–1 s (FDR) | 0.0185547 | significant |
| Posterior alpha ROI, 35-45%, Idea generation (FDR) | 0.125 | not significant |
| Posterior alpha ROI, 35-45%, Implementation (FDR) | 0.0585938 | not significant |
| Posterior alpha ROI, 65-75%, Implementation (FDR) | 0.0585938 | not significant |
| Posterior alpha temporal cluster, bin centers 35–45% (FDR) | 0.011976 | significant |
| Late posterior-alpha temporal cluster, 60–80% session window | No cluster above forming threshold | not significant |
| Smallest whole-scalp ERP cluster p (C3,F3; -0.430 to -0.297 s) | 0.0864258 | not significant |
| Behavior: aha | 0.0027544 | significant |
| Behavior: original_seconds | 0.0983734 | not significant |
| Behavior: rate_per_10min | 0.00972552 | significant |

The ERP row is the smallest cluster-level p from the 19-scalp-channel search; its electrodes and temporal support can change when participants are removed. The fixed original Cluster51 window is separately tested in `tables/erp_condition_comparison/`. Posterior-alpha temporal clusters and the fixed-window Implementation ROI tests are distinct analyses. Cluster bin centers 35–45% correspond to a 30–50% session window, and centers 65–75% correspond to 60–80%.

All existing statistical analysis entry points from the preceding full rerun are repeated: ERP cluster searches, fixed ERP window and trial-count sensitivity, brain/behavior correlations, aha counts, event TFR and relative PSD, whole-session PSD/rPSD/coherence/dDTF, Wallas Q1/Q2 tests and follow-ups, behavioral mapping, and legacy spectral/connectivity notebook statistics. The separate manuscript-TFR-settings diagnostic is retained separately. The non-insight control remains excluded because its source is unavailable, as previously requested. Figure-only utilities and classifier training are outside these p-value tests.

Existing windows, baseline definitions, test types, seeds, and correction procedures are preserved. Participant numbers, permutation nulls, FDR families, and data-driven MVAR order selection are recalculated for the reduced sample. The manuscript/current-script TFR discrepancy and legacy undefined edge-connectivity FDR values documented in the preceding report remain unchanged.

`pvalue_comparison.csv` compares every result with both the original full sample (`reference=original`) and the full postcleaning5 sample (`reference=updated`). Unmatched clusters and gated post-hocs retain explicit merge-status labels rather than being treated as fixed matched tests. `significance_changes.csv` lists matched threshold crossings. These tables include raw/adjusted entries and sensitivity draws, which are not independent discoveries.

`input_manifest.json`, `validation.json`, and `run_status.json` record inputs, exclusion checks, and completion. Every retained participant's ERP array is bit-for-bit identical to the preceding full run before recomputing statistics. Full logs, regenerated script figures, and tables are stored under this directory.
