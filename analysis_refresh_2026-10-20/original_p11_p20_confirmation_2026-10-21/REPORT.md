# Independent confirmation with the original P11/P20 files

All original EEG headers were checked against the earlier input hashes. All 76 original task recordings are linked in this separate run, including the eight P11/P20 postcleaning1 files. Morlet power was freshly computed from the recordings; cached powers or prior p-values were not used as inputs. The current-script baseline, windows, and four-test FDR family were unchanged.

**The original parietal-theta result reproduces exactly:** W=17, raw p=.012451171875, FDR p=.0301513671875, paired N=15. All four original event-TFR raw/FDR p-values and statistics match the preceding original-data run exactly. The original posterior-alpha temporal cluster and Implementation ROI tables also reproduce in a fresh raw-data rerun.

| Dataset | Paired N | Raw p | FDR p |
|---|---:|---:|---:|
| Original P11/P20 included — fresh rerun | 15 | 0.01245117 | 0.03015137 |
| Updated P11/P20 included — preceding run | 15 | 0.12054443 | 0.12054443 |
| P11/P20 excluded — same fresh computation | 13 | 0.03979492 | 0.07958984 |

Why exclusion changes significance: in the original data, P11 and P20 both support higher parietal theta in the assisted condition. Their paired differences are +.682666 dB and +1.236366 dB. Removing them reduces the paired sample from 15 to 13 and the number of positive differences from 11 to 9. The mean difference remains positive (+.555158 to +.492950 dB), but the Wilcoxon evidence weakens: raw p rises from .012451 to .039795. FDR correction across the same four tests then gives .079590, above .05.

As a direct control, P11/P20 were dropped from the very same fresh participant arrays, without rerunning or changing preprocessing. This reproduced all four exclusion-run test statistics and raw/FDR p-values exactly. Thus the old-data versus exclusion difference is reproducible as a sample-composition effect. The full updated-data result is a separate comparison: it keeps N=15 but changes the two participants' measured EEG contrasts.

Fresh confirmation scope: the four current-script event-TFR theta/alpha tests, the Wallas temporal-cluster tests, and posterior-alpha stage/Implementation follow-ups. Other analysis families were not repeated in this confirmation. The previously documented mismatch between manuscript and current-script TFR settings remains; this check uses the same script settings that produced the earlier .030151 result.

Files: theta_comparison.csv, subject_band_power.csv, same_fresh_data_without_p11_p20.csv, trial_counts.csv, theta_validation.json, confirmation.json, input_manifest.json, and the fresh result tables/logs. Previous results are preserved.
