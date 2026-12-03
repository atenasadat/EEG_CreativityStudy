from pathlib import Path
import json
import pandas as pd

OUT=Path(__file__).resolve().parent
df=pd.read_csv(OUT/'pvalue_comparison.csv')
def value(analysis,term,ptype):
    d=df[(df.analysis==analysis)&df.test.str.contains(term,regex=False)&(df.p_type==ptype)&(df.match=='both')]
    if len(d)!=1:raise ValueError((analysis,term,ptype,len(d)))
    r=d.iloc[0]
    return float(r.p_old),float(r.p_new)
def line(label,analysis,term,ptype):
    a,b=value(analysis,term,ptype)
    result='remains significant' if a<.05 and b<.05 else 'loses significance' if a<.05<=b else 'becomes significant' if b<.05<=a else 'remains nonsignificant'
    return f'| {label} | {a:.6g} | {b:.6g} | {result} |'
lines=[
 line('Aha count, N=19','behavior','aha','p'),
 line('Time on task, N=19','behavior','original_seconds','p'),
 line('Aha rate per 10 minutes, N=19','behavior','rate_per_10min','p'),
 line('Pre-insight ERP cluster, 19 scalp channels','primary_scalp19_cluster','channels=P3,C3,F3','p'),
 line('Fixed ERP window follow-up (selected cluster)','fixed_erp','marker=Cluster51','p_unc'),
 line('Post-insight parietal theta, 0–4 s (FDR)','event_tfr_current','roi=Parietal | band=Theta | window=Post_0_4','p_fdr'),
 line('Post-insight frontal alpha, 0–1 s (FDR)','event_tfr_current','roi=Frontal | band=Alpha | window=Post_0_1','p_fdr'),
 line('AI-use posterior alpha, early Implementation (FDR)','wallas_q2_alpha_roi','window=35-45% | step=Implementation','p_fdr'),
 line('AI-use posterior alpha, late Implementation (FDR)','wallas_q2_alpha_roi','window=65-75% | step=Implementation','p_fdr'),
 line('DAT vs pre-insight gamma, Kendall (uncorrected)','brain_behavior','behavior=DAT_Score | marker=PreparatoryFrontalTemporalGamma_AhaLocked','tau_p'),
]
report='''# P11/P20 cleaned-data refresh — 20 October 2026

**Yes: EEG p-values and several significance conclusions change.** The three behavioral p-values are unchanged.

The original and updated runs each include 76 task recordings from 19 participants. Only the eight P11/P20 sessions were replaced with `Data/*_postcleaning5.set` and their matching `.fdt` files. Original recordings, analysis sources, and saved results were preserved. Updated results are under `updated/`; the controlled original rerun is under `original/`.

All requested reruns completed successfully. The main comparisons are below. “FDR” means the correction family in the current script. Other entries are uncorrected test p-values or the ERP cluster-level permutation p-value.

| Analysis | Original | Updated | Conclusion at .05 |
|---|---:|---:|---|
'''+ '\n'.join(lines)+'''

The pre-insight ERP cluster retains exactly the same F3/C3/P3 channels and −450 to −296.7 ms interval. The original 19-channel rerun reproduces the manuscript's approximately .037 cluster result. The fixed-window follow-up summarizes that selected cluster; it is not an independent confirmatory test.

Across the fixed ERP window's 5,000 trial-count-matched sensitivity draws, the fraction with p<.05 changes from 96.68% to 93.28%; median p changes from .00262451 to .00201416. These draws assess sensitivity and are not independent hypothesis tests.

The posterior-alpha temporal clusters during AI interaction change more substantially: the original 30–50% and 60–80% session windows each had cluster FDR p=.0399202. Neither is significant after replacing P11/P20. The updated analysis detects only a single-bin posterior-alpha cluster at 35% (cluster p=.197605; FDR p=.209581); no late posterior-alpha cluster passes the cluster-forming threshold. These are changed cluster supports, so a direct matched-cluster p-value is not assigned to the disappeared clusters. The Implementation follow-ups retain the original fixed windows.

Wallas Q1 directed connectivity retains significant parietal→occipital differences in theta and alpha, and occipital→frontal in alpha. Alpha occipital→parietal and theta occipital→parietal / occipital→frontal no longer survive FDR. Alpha occipital→frontal during Verification becomes significant in the script's gated post-hoc tests (FDR p=.023163). The post-hoc family changes from 24 to 12 tests because only FDR-significant parent pathways are followed up. The dDTF order-selection procedure still chooses AIC order 5 and BIC order 3 in both runs. Wallas Q1 power/wPLI tests and Q2 dDTF tests have no globally FDR-significant results in either run. Whole-session condition PSD, ROI coherence, and dDTF also remain nonsignificant after their respective FDR corrections. Event-relative PSD retains the baseline-versus-task alpha findings, with unchanged adjusted alpha p-values (.0302124 and .00183105).

**TFR reproducibility issue:** the current script uses epochs −2.5 to +5 s, a −2.5 to −2 s power baseline, and four FDR-corrected band/window tests. The manuscript describes epochs −5 to +5 s, a −.2 to 0 s baseline, and two tests. The principal TFR comparisons above reproduce the existing script, whose original results match the current draft's W and FDR values. A separate diagnostic rerun using the manuscript's stated settings is saved under `tables/tfr_paper/` and included separately in the comparison CSV: neither test survives FDR in either dataset. This discrepancy already exists with the original data and cannot be attributed to the new cleaning.

Completed coverage: ERP cluster tests with montage-order and spatial adjacency, the 19-scalp-channel manuscript cluster test, fixed ERP window and trial-count sensitivity, creativity correlations, aha counts, event-relative PSD, event TFR, whole-session PSD/rPSD/coherence/dDTF, Wallas Q1/Q2 analyses and alpha follow-ups, the EEG/behavior mapping workbook, and legacy spectral/connectivity notebook statistics. Figures are regenerated where the scripts save them; notebook-only visualization cells are omitted when they do not compute statistics. The non-insight control is excluded as requested because its source is unavailable. Classifier training and figure-only utilities do not supply the p-value comparisons requested here.

Execution repairs are confined to the isolated rerun: replacing obsolete paths, fixing overescaped filename regexes in the mapping workbook, and providing the Wallas notebook's missing baseline-channel-mean helper using its existing baseline loader. Statistical tests, participant-level pairing, analysis windows, and correction families are preserved for the current-script comparisons. The manuscript-settings diagnostic is explicitly separate.

The legacy connectivity notebook has zero-variance edges with undefined p-values; its resulting undefined FDR values are retained as NaN and should not be interpreted as evidence of nonsignificance. The separate current ROI-coherence script has finite FDR results.

Validation: all 16 replacement files are paired correctly; aha counts and original recording durations are unchanged; both ERP arrays have shape 15×301×21 before scalp-channel selection; every unchanged participant's ERP array is bit-for-bit identical across runs. Only P11 and P20 change. Runs use Python 3.9.6, MNE 1.8.0, NumPy 1.26.4, SciPy 1.13.1, pandas 2.3.3, and statsmodels 0.14.6. Random seeds and permutation counts are retained; the primary ERP permutation is exhaustive.

Files:

- `pvalue_comparison.csv`: all corresponding tests, raw/adjusted p-values, differences, and significance flags. Unmatched clusters and gated post-hocs are explicitly identified.
- `significance_changes.csv`: threshold crossings and significant results no longer returned by the analysis.
- `comparison_summary.csv` and `comparison_coverage.csv`: coverage and counts by analysis and p-value type. Raw and adjusted entries refer to the same tests and should not be counted as independent discoveries.
- `behavior_tests.csv`, `changed_recording_audit.csv`, `input_manifest.json`, and `validation.json`: input and pairing checks.
- `original/` and `updated/`: source snapshots, data links, full logs, extracted result tables, and script-generated figures.
- `rerun.py`, `launch.py`, `scalp_cluster.py`, and `compare.py`: rerun and comparison code.
'''
(OUT/'REPORT.md').write_text(report)
print(OUT/'REPORT.md')
