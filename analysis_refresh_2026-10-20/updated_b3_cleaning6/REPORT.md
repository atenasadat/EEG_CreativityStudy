# P11 treatment B3 postcleaning6 rerun

Only P11 treatment B3 was replaced, using `Data/P11_treatmetn_B3_postcleaning6.set` and its matching `.fdt`. The source spelling `treatmetn` is preserved; a correctly spelled input symlink ensures that the existing analyses recognize the treatment session. All other 75 sessions are identical to the preceding updated-data run.

| Result | B3 postcleaning5 | B3 postcleaning6 |
|---|---:|---:|
| Parietal theta, 0–4 s, FDR p | .120544 | .120544 |
| Frontal alpha, 0–1 s, FDR p | .006104 | .006104 |
| Early posterior-alpha temporal cluster, FDR p | .209581 | .203593 |
| Late posterior-alpha temporal cluster | No cluster above forming threshold | No cluster above forming threshold |
| Early Implementation posterior-alpha ROI, FDR p | .029297 | .029297 |
| Late Implementation posterior-alpha ROI, FDR p | .147461 | .147461 |

**Postcleaning6 does not restore the late posterior-alpha temporal cluster or the parietal-theta significance.** Early Implementation alpha and event-locked frontal alpha remain significant; these are distinct from the temporal-cluster test.

The new file retains 79.493 s, compared with 224.283 s in postcleaning5. It contains zero confirmed aha markers in both versions, which explains why all four aha-locked TFR test statistics and p-values are identical. Reconstructed original recording duration remains 724 s. The whole-session alpha contrast can change because retained samples and their normalized progress change. Its permutation null spans all session bins, so a small change in the cluster p-value is possible even when the observed early-cluster statistic is unchanged.

Rerun scope: the current script's four aha-locked TFR band/window tests, all four Wallas temporal-cluster features, posterior-alpha stage/Implementation ROI follow-ups, and Implementation sub-window cluster tests. Settings, baseline definitions, correction families, and seeds were preserved. Other analysis families were not rerun in this focused check.

`comparison_to_postcleaning5.csv` contains raw and FDR-adjusted values. Full result tables and logs are under this directory; `replacement_manifest.json` records source hashes, and `validation.json` records input and result checks. Previous results are preserved.
