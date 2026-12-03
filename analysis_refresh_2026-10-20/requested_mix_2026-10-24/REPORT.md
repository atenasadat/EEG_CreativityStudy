# Full analysis rerun — 24 October 2026

Completed 76 task recordings from 19 participants, with 15 participants in paired ERP/TFR tests.

Input selection: original postcleaning1/postcleaning4 for all sessions except all four P20 sessions and P11 control A2 (postcleaning5), and P13 control B3 and P6 treatment B3 (postcleaning6). P11 control B1, treatment A3 and treatment B3 use their original postcleaning1 versions. The P13 source SET/FDT files were renamed from treatment to control, as confirmed and requested by the user; their signal samples are preserved.

Four old headers reference incorrect signal filenames: P11 treatment A3, P4 control B4, P5 treatment B4 and P9 treatment A4. Rerun-only header copies point to each recording's matching FDT; source headers remain intact. In particular, the previous original P11 treatment A3 header pointed to the existing P11 treatment B3 FDT, which MNE would load instead of its matching A3 signal. Therefore comparisons with the saved original/updated results reflect both the requested cleaning selection and this corrected input reference for original P11 treatment A3. The input manifest records each repair.

| Analysis | Original p | Requested mix p |
|---|---:|---:|
| Aha count, N=19 | 0.0016959 | 0.0016959 |
| Time on task, N=19 | 0.0798759 | 0.0798759 |
| Aha rate per 10 minutes, N=19 | 0.00328584 | 0.00328584 |
| Fixed pre-insight ERP window | 0.000427246 | 0.000305176 |
| Parietal theta, 0–4 s (FDR) | 0.0301514 | 0.330261 |
| Frontal alpha, 0–1 s (FDR) | 0.0301514 | 0.00805664 |
| Early Implementation posterior alpha (FDR) | 0.0292969 | 0.0585938 |
| Late Implementation posterior alpha (FDR) | 0.0292969 | 0.147461 |
| DAT vs pre-insight gamma, Kendall (uncorrected) | 0.0462925 | 0.239459 |

## ERP clusters, 19 scalp channels (ten smallest p-values)

| cluster_id | p | time_start | time_end | channels |
| --- | --- | --- | --- | --- |
| 33 | 0.0341187 | -0.45 | -0.296667 | P3,C3,F3 |
| 36 | 0.168396 | -0.4 | -0.296667 | F4,C4 |
| 2 | 0.719604 | -0.353333 | -0.31 | O2 |
| 45 | 0.847168 | -0.26 | -0.233333 | C3 |
| 35 | 0.901062 | -0.406667 | -0.383333 | Cz |
| 0 | 0.923279 | -0.4 | -0.38 | O2 |
| 49 | 0.980469 | -0.233333 | -0.22 | F8 |
| 42 | 0.986389 | -0.286667 | -0.276667 | F4,C4 |
| 12 | 0.986389 | -0.103333 | -0.0933333 | P8,T8 |
| 23 | 0.999084 | 0.1 | 0.103333 | C4,P4 |

All clusters are saved in `scalp19_cluster_tests.csv`. Cluster electrodes and temporal supports can change. The smallest cluster p is not automatically a replication of the original F3/C3/P3 cluster. The fixed-window follow-up uses the original selected window and is not an independent confirmatory test.

## Posterior-alpha temporal clusters

| Unnamed: 0 | feature | cluster_id | start_progress_pct | end_progress_pct | cluster_stat_sum_abs_t | cluster_p | max_abs_t_in_cluster | mean_AI_minus_NoAI_in_cluster | min_n_subjects_in_cluster | cluster_p_fdr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Posterior alpha (rel. power) vs baseline | 1 | 25 | 35 | 5.81479 | 0.00998004 | 3.58648 | 0.0105933 | 9 | 0.0299401 |
| 2 | Posterior alpha (rel. power) vs baseline | 2 | 75 | 75 | 2.16255 | 0.487026 | 2.16255 | -0.00700599 | 14 | 0.487026 |

Temporal-cluster tests and fixed Implementation ROI follow-ups are distinct tests. Bin centers 35–45% and 65–75% correspond to 30–50% and 60–80% session windows.

All 15 established entry points were rerun: ERP cluster searches and 19-channel follow-up, fixed ERP window and trial-count sensitivity, brain/behavior correlations, aha counts, current event TFR, event-relative PSD, whole-session PSD/rPSD/coherence/dDTF, Wallas Q1/Q2 and follow-ups, mapping workbook, legacy spectral/connectivity, and the separately labeled manuscript-settings TFR diagnostic. Figure-only notebook cells and classifier training remain outside the established analysis scope; the unavailable non-insight control is unchanged from previous reruns.

Statistical windows, baseline definitions, tests, correction families, seeds and permutation counts follow the previous full rerun. The existing TFR script/manuscript-settings discrepancy is retained as a separate diagnostic. Undefined legacy edge-connectivity p/FDR values remain NaN. Data-driven clusters, gated post-hoc families and model orders are recomputed.

`pvalue_comparison.csv` compares this selection with both the original recordings (`reference=original`) and the prior eight-session P11/P20 postcleaning5 run (`reference=updated`). Changed cluster supports and gated post-hocs are explicitly unmatched. Raw/adjusted p-values and sensitivity draws should not be counted as independent discoveries. `significance_changes.csv` lists threshold crossings and disappeared significant tests. Full logs, tables and script-generated figures are retained here. `input_manifest.json`, `selection.json`, `run_status.json` and `validation.json` document selection, hashes and completion. Previous outputs remain intact.
