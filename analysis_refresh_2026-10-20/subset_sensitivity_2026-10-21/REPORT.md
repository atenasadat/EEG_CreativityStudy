# Ordered old/new file sensitivity search — 21 October 2026

**The first combination recovering significance and the original direction for all 18 available manuscript claims uses 6 old files and 2 postcleaning5 files.** No combination using fewer old files can recover all those claims under the current scripts. This concerns significance/direction, not exact reproduction of every original p-value, amplitude, or count.

Old files in that exploratory combination:

- `P11_control_A2_postcleaning1.set`
- `P11_control_B1_postcleaning1.set`
- `P11_treatment_A3_postcleaning1.set`
- `P11_treatment_B3_postcleaning1.set`
- `P20_control_B1_postcleaning1.set`
- `P20_treatment_A4_postcleaning1.set`

New files in that combination:

- `P20_control_A2_postcleaning5.set`
- `P20_treatment_B2_postcleaning5.set`

Every other input is held fixed. There are still 76 sessions / 19 participants, with 15 participants in paired ERP/TFR analyses. Postcleaning6 is not used. Input files are linked in a separate case directory; source data and `main.tex` were not edited.

Search order and coverage:

| Old-file replacements | Combinations | Pass all six necessary theta/alpha tests |
|---:|---:|---:|
| 0 | 1 | 0 |
| 1 | 8 | 0 |
| 2 | 28 | 0 |
| 3 | 56 | 0 |
| 4 | 70 | 0 |
| 5 | 56 | 1 |
| 6 | 28 | 2 |
| 7 | 8 | 2 |
| 8 | 1 | 1 |

The eight input choices are binary, so there are 256 combinations, including all-new and all-old. File order does not create a different dataset. All 256 received the four band/window Wilcoxon tests with their original FDR family, posterior-alpha temporal-cluster checks, and Implementation alpha follow-ups. Previously validated per-session measurements were recombined, with endpoint reproduction and a fresh winning-case check. Six necessary manuscript claims (theta, frontal alpha, two posterior-alpha clusters, two Implementation follow-ups) ruled out 250 combinations. Such combinations cannot recover all 18 claims, so their remaining main/ancillary tests were not run.

The six surviving combinations were considered in increasing replacement count. The search stopped at the first full match, as requested. 3 candidate combinations received all remaining main manuscript tests. The winning combination then received all 15 existing statistical analysis entry points from the preceding full run, including the ancillary whole-session and legacy notebook analyses. Their full logs and result tables are in `subset_sensitivity_2026-10-21/case_06_old_mask_111`. Candidate-level 18-claim results are in `candidate_manuscript_claims.csv`; untested later candidates remain explicitly labeled in the screen table.

The five-old-file candidate recovered 17/18 claims but missed theta occipital→parietal dDTF (FDR p=.068649). The first six-old-file candidate also missed this pathway (FDR p=.063154). Exact values and the selected-case results are saved in the CSV tables.

Behavioral counts and rate tests are invariant across these replacements: every original/new pair has identical aha-marker counts and reconstructed original recording duration. This was verified from all eight EEG headers. Their existing p-values can therefore be reused exactly. All other qualifying main tests, including the entire mixed-model dDTF family and 19-channel ERP permutation search, were freshly computed for the tested candidate cases. MVAR order selection, correction families, and null distributions were recomputed by the existing scripts.

**Interpretation:** this is a search over preprocessing variants selected by their p-values. The original within-analysis corrections do not correct for searching 256 variants. The recovered values are exploratory sensitivity results, not independent confirmation or a quality-based justification for choosing these files. No manuscript conclusions or p-values have been rewritten.

The 18 targets were recorded before running the candidate tests in `manuscript_targets.json`. They include the manuscript's uncorrected exploratory DAT/gamma association; not every target uses an FDR p-value. The non-insight control remains unavailable and excluded at your earlier request. The known mismatch between manuscript and current-script TFR settings remains documented; this search preserves the script settings that reproduced the prior results.

Files: `all_256_combination_screen.csv`, `screen_counts_by_replacements.csv`, `candidate_manuscript_claims.csv`, `first_recovered_combination_claims.csv`, `all_analysis_pvalue_comparison.csv`, `all_analysis_coverage.csv`, `winner.json`, `validation.json`, and case-specific full analysis outputs. Missing temporal clusters are kept as missing, not assigned p=1.
