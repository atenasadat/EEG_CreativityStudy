"""Validate and report the 24 October full rerun without changing prior results."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats

OUT = Path(__file__).resolve().parent
STAGE = OUT / 'requested_mix_2026-10-24'


def markdown_table(frame):
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f'{value:.6g}' if np.isfinite(value) else 'NaN'
        return str(value).replace('|', '\\|')
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines.extend('| ' + ' | '.join(cell(v) for v in row) + ' |'
                 for row in frame.itertuples(index=False, name=None))
    return '\n'.join(lines)


def supplements():
    inputs = json.loads((STAGE / 'input_manifest.json').read_text())
    records = []
    for r in inputs:
        pid, condition, task = r['session'].split('_')
        records.append(dict(Pid=pid, condition=condition, task=task,
                            aha=r['aha'], clean_seconds=r['clean_seconds'], original_seconds=r['original_seconds']))
    records = pd.DataFrame(records)
    records.to_csv(STAGE / 'behavior_recordings.csv', index=False)
    unit = records.groupby(['Pid', 'condition'])[['aha', 'clean_seconds', 'original_seconds']].sum().reset_index()
    unit['rate_per_10min'] = unit.aha / unit.original_seconds * 600
    unit.to_csv(STAGE / 'behavior_subjects.csv', index=False)
    tests = []
    for col in ['aha', 'original_seconds', 'rate_per_10min']:
        wide = unit.pivot(index='Pid', columns='condition', values=col)
        result = stats.wilcoxon(wide.control, wide.treatment)
        tests.append(dict(measure=col, n=len(wide), mean_control=wide.control.mean(),
                          mean_treatment=wide.treatment.mean(), W=result.statistic, p=result.pvalue))
    pd.DataFrame(tests).to_csv(STAGE / 'behavior_tests.csv', index=False)
    d = pd.read_csv(STAGE / 'tables/erp_behavior_correlations/main__df.csv')
    k = stats.kendalltau(d.DAT_Score, d.Aha_Total)
    s = stats.spearmanr(d.DAT_Score, d.Aha_Total)
    pd.DataFrame([dict(behavior='DAT_Score', marker='Aha_Total', n_subjects=len(d), tau=k.statistic,
                       tau_p=k.pvalue, tau_p_fdr=k.pvalue, rho=s.statistic, rho_p=s.pvalue,
                       rho_p_fdr=s.pvalue)]).to_csv(STAGE / 'dat_aha_correlation.csv', index=False)
    d = pd.read_csv(STAGE / 'tables/ahaMoment_count/main__matched.csv')
    tests = []
    for alt in ['less', 'greater', 'two-sided']:
        r = stats.wilcoxon(d.treatment, d.control, alternative=alt, zero_method='wilcox')
        tests.append(dict(alternative=alt, n=len(d), W=r.statistic, p=r.pvalue))
    pd.DataFrame(tests).to_csv(STAGE / 'aha_count_tests_paired15.csv', index=False)


def compare():
    tree = ast.parse((OUT / 'compare.py').read_text())
    constants = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                 and n.targets[0].id in ['SPECS', 'PCOLS']}
    rows, coverage = [], []
    for analysis, path, keys in constants['SPECS']:
        try:
            new = pd.read_csv(STAGE / path)
        except pd.errors.EmptyDataError:
            coverage.append(dict(analysis=analysis, status='empty_table', path=path))
            continue
        assert not new.duplicated(keys).any(), analysis
        coverage.append(dict(analysis=analysis, status='compared', rows=len(new), path=path))
        for reference in ['original', 'updated']:
            old = pd.read_csv(OUT / reference / path)
            assert not old.duplicated(keys).any(), analysis
            merged = old.merge(new, on=keys, suffixes=('_old', '_new'), how='outer', indicator=True)
            for _, r in merged.iterrows():
                for col in constants['PCOLS']:
                    if col not in old or col not in new:
                        continue
                    a = pd.to_numeric(r.get(col + '_old'), errors='coerce')
                    b = pd.to_numeric(r.get(col + '_new'), errors='coerce')
                    finite = np.isfinite(a) and np.isfinite(b)
                    rows.append(dict(analysis=analysis, reference=reference,
                                     test=' | '.join(f'{k}={r[k]}' for k in keys), p_type=col,
                                     p_old=a, p_new=b, delta=b-a if finite else np.nan,
                                     changed=bool(not np.isclose(a, b, rtol=0, atol=1e-12)) if finite else None,
                                     significance_changed=bool((a < .05) != (b < .05)) if finite else None,
                                     significant_old=bool(a < .05) if np.isfinite(a) else None,
                                     significant_new=bool(b < .05) if np.isfinite(b) else None,
                                     significant_result_disappeared=bool(np.isfinite(a) and a < .05 and r['_merge'] == 'left_only'),
                                     match=r['_merge'], source=path))
    old_behavior = pd.read_csv(OUT / 'behavior_tests.csv')
    new_behavior = pd.read_csv(STAGE / 'behavior_tests.csv')
    for reference in ['original', 'updated']:
        for _, r in old_behavior[old_behavior.version == reference].merge(new_behavior, on='measure', suffixes=('_old', '_new')).iterrows():
            rows.append(dict(analysis='behavior', reference=reference, test=r.measure, p_type='p',
                             p_old=r.p_old, p_new=r.p_new, delta=r.p_new-r.p_old,
                             changed=not np.isclose(r.p_old, r.p_new, rtol=0, atol=1e-12),
                             significance_changed=(r.p_old < .05) != (r.p_new < .05),
                             significant_old=r.p_old < .05, significant_new=r.p_new < .05,
                             significant_result_disappeared=False, match='both', source='behavior_tests.csv'))
    result = pd.DataFrame(rows)
    result.to_csv(STAGE / 'pvalue_comparison.csv', index=False)
    result[result.significance_changed.eq(True) | result.significant_result_disappeared.eq(True)].to_csv(STAGE / 'significance_changes.csv', index=False)
    pd.DataFrame(coverage).to_csv(STAGE / 'comparison_coverage.csv', index=False)
    counts = result.assign(changed=result.changed.eq(True).astype(int), significance_changed=result.significance_changed.eq(True).astype(int))
    counts.groupby(['analysis', 'reference', 'p_type'], as_index=False).agg(
        n_comparisons=('test', 'size'), n_changed=('changed', 'sum'),
        n_significance_changes=('significance_changed', 'sum')).to_csv(STAGE / 'comparison_summary.csv', index=False)
    assert all(r['status'] == 'compared' for r in coverage), coverage
    return result


def validate():
    statuses = {p.parent.name: json.loads(p.read_text())['status'] for p in (STAGE / 'tables').glob('*/status.json')}
    assert len(statuses) == 15 and set(statuses.values()) == {'complete'}, statuses
    runs = json.loads((STAGE / 'run_status.json').read_text())
    assert len(runs) == 15 and not any(runs.values()), runs
    inputs = json.loads((STAGE / 'input_manifest.json').read_text())
    selection = json.loads((STAGE / 'selection.json').read_text())
    assert len(inputs) == 76 and sum(r['replacement'] for r in inputs) == len(selection['overrides'])
    for r in inputs:
        assert hashlib.sha256(Path(r['source']).read_bytes()).hexdigest() == r['sha256']
        assert hashlib.sha256(Path(r['fdt_source']).read_bytes()).hexdigest() == r['fdt_sha256']
        assert hashlib.sha256((STAGE / 'clean' / r['file']).read_bytes()).hexdigest() == r['staged_sha256']
    for name in ['q1_model_tests', 'q1_ddtf_tests', 'q2_ddtf_tests']:
        models = pd.read_csv(STAGE / 'tables/wallas' / (name + '.csv'))
        assert models.status.eq('ok').all(), (name, models.status.tolist())
    original = np.load(OUT / 'original/tables/erp_cluster/no_adjacency.npz')
    current = np.load(STAGE / 'tables/erp_cluster/no_adjacency.npz')
    assert current['X'].shape == original['X'].shape == (15, 301, 21)
    old_pids = sorted(set(pd.read_csv(OUT / 'original/tables/erp_condition_comparison/main__df.csv').Pid))
    new_pids = sorted(set(pd.read_csv(STAGE / 'tables/erp_condition_comparison/main__df.csv').Pid))
    assert old_pids == new_pids
    changed = [pid for i, pid in enumerate(old_pids) if not np.array_equal(original['X'][i], current['X'][i])]
    assert set(changed) <= {'P6', 'P11', 'P13', 'P20'}, changed
    validation = dict(n_sessions=76, n_participants=19, n_paired_erp_participants=15,
                      completed_analysis_runs=len(statuses), all_run_statuses_complete=True,
                      source_and_signal_hashes_unchanged=True, all_comparison_tables_present=True,
                      changed_erp_subjects=changed, unchanged_subject_arrays_identical=True,
                      corrected_header_references=[r['session'] for r in inputs if r['header_reference_corrected']],
                      erp_array_shape=list(current['X'].shape))
    (STAGE / 'validation.json').write_text(json.dumps(validation, indent=2))
    return validation


def report():
    comparisons = pd.read_csv(STAGE / 'pvalue_comparison.csv')
    original = comparisons[comparisons.reference == 'original']
    rows = []
    def add(label, analysis, term, ptype):
        d = original[(original.analysis == analysis) & original.test.str.contains(term, regex=False)
                     & (original.p_type == ptype) & (original.match == 'both')]
        assert len(d) == 1, (analysis, term, len(d))
        r = d.iloc[0]
        rows.append(f'| {label} | {r.p_old:.6g} | {r.p_new:.6g} |')
    add('Aha count, N=19', 'behavior', 'aha', 'p')
    add('Time on task, N=19', 'behavior', 'original_seconds', 'p')
    add('Aha rate per 10 minutes, N=19', 'behavior', 'rate_per_10min', 'p')
    add('Fixed pre-insight ERP window', 'fixed_erp', 'marker=Cluster51', 'p_unc')
    add('Parietal theta, 0–4 s (FDR)', 'event_tfr_current', 'roi=Parietal | band=Theta | window=Post_0_4', 'p_fdr')
    add('Frontal alpha, 0–1 s (FDR)', 'event_tfr_current', 'roi=Frontal | band=Alpha | window=Post_0_1', 'p_fdr')
    add('Early Implementation posterior alpha (FDR)', 'wallas_q2_alpha_roi', 'window=35-45% | step=Implementation', 'p_fdr')
    add('Late Implementation posterior alpha (FDR)', 'wallas_q2_alpha_roi', 'window=65-75% | step=Implementation', 'p_fdr')
    add('DAT vs pre-insight gamma, Kendall (uncorrected)', 'brain_behavior', 'behavior=DAT_Score | marker=PreparatoryFrontalTemporalGamma_AhaLocked', 'tau_p')
    clusters = pd.read_csv(STAGE / 'scalp19_cluster_tests.csv').sort_values('p')
    cluster_rows = markdown_table(clusters.head(10)) if len(clusters) else 'No ERP clusters above the forming threshold.'
    temporal = pd.read_csv(STAGE / 'tables/wallas/q2_cluster_tests.csv')
    posterior = temporal[temporal.feature.str.startswith('Posterior alpha')]
    posterior_text = markdown_table(posterior) if len(posterior) else 'No posterior-alpha temporal clusters above the forming threshold.'
    report_text = '''# Full analysis rerun — 24 October 2026

Completed 76 task recordings from 19 participants, with 15 participants in paired ERP/TFR tests.

Input selection: original postcleaning1/postcleaning4 for all sessions except all four P20 sessions and P11 control A2 (postcleaning5), and P13 control B3 and P6 treatment B3 (postcleaning6). P11 control B1, treatment A3 and treatment B3 use their original postcleaning1 versions. The P13 source SET/FDT files were renamed from treatment to control, as confirmed and requested by the user; their signal samples are preserved.

Four old headers reference incorrect signal filenames: P11 treatment A3, P4 control B4, P5 treatment B4 and P9 treatment A4. Rerun-only header copies point to each recording's matching FDT; source headers remain intact. In particular, the previous original P11 treatment A3 header pointed to the existing P11 treatment B3 FDT, which MNE would load instead of its matching A3 signal. Therefore comparisons with the saved original/updated results reflect both the requested cleaning selection and this corrected input reference for original P11 treatment A3. The input manifest records each repair.

| Analysis | Original p | Requested mix p |
|---|---:|---:|
''' + '\n'.join(rows) + '''

## ERP clusters, 19 scalp channels (ten smallest p-values)

''' + cluster_rows + '''

All clusters are saved in `scalp19_cluster_tests.csv`. Cluster electrodes and temporal supports can change. The smallest cluster p is not automatically a replication of the original F3/C3/P3 cluster. The fixed-window follow-up uses the original selected window and is not an independent confirmatory test.

## Posterior-alpha temporal clusters

''' + posterior_text + '''

Temporal-cluster tests and fixed Implementation ROI follow-ups are distinct tests. Bin centers 35–45% and 65–75% correspond to 30–50% and 60–80% session windows.

All 15 established entry points were rerun: ERP cluster searches and 19-channel follow-up, fixed ERP window and trial-count sensitivity, brain/behavior correlations, aha counts, current event TFR, event-relative PSD, whole-session PSD/rPSD/coherence/dDTF, Wallas Q1/Q2 and follow-ups, mapping workbook, legacy spectral/connectivity, and the separately labeled manuscript-settings TFR diagnostic. Figure-only notebook cells and classifier training remain outside the established analysis scope; the unavailable non-insight control is unchanged from previous reruns.

Statistical windows, baseline definitions, tests, correction families, seeds and permutation counts follow the previous full rerun. The existing TFR script/manuscript-settings discrepancy is retained as a separate diagnostic. Undefined legacy edge-connectivity p/FDR values remain NaN. Data-driven clusters, gated post-hoc families and model orders are recomputed.

`pvalue_comparison.csv` compares this selection with both the original recordings (`reference=original`) and the prior eight-session P11/P20 postcleaning5 run (`reference=updated`). Changed cluster supports and gated post-hocs are explicitly unmatched. Raw/adjusted p-values and sensitivity draws should not be counted as independent discoveries. `significance_changes.csv` lists threshold crossings and disappeared significant tests. Full logs, tables and script-generated figures are retained here. `input_manifest.json`, `selection.json`, `run_status.json` and `validation.json` document selection, hashes and completion. Previous outputs remain intact.
'''
    (STAGE / 'REPORT.md').write_text(report_text)
    print(report_text[:7000])


if __name__ == '__main__':
    supplements()
    compare()
    print(validate())
    report()
