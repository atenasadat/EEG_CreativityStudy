"""Validate the exclusion run and compare it with the preserved full samples."""
from pathlib import Path
import ast,json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import loadmat

OUT=Path(__file__).resolve().parent
STAGE=OUT/'excluded_p11_p20_2026-10-21'
EXCLUDED={'P11','P20'}

def supplements():
    recordings=[]
    for p in (STAGE/'clean').glob('*.set'):
        e=loadmat(p,simplify_cells=True);e=e.get('EEG',e)
        ev=e['event'];ev=[ev] if isinstance(ev,dict) else list(ev)
        removed=sum(float(x.get('duration',0)) for x in ev if str(x['type'])=='boundary')
        pid,cond,task=p.name.split('_')[:3]
        recordings.append(dict(Pid=pid,condition=cond,task=task,
            aha=sum(str(x['type']) in ['100','100.0'] for x in ev),
            clean_seconds=float(e['pnts']/e['srate']),original_seconds=float((e['pnts']+removed)/e['srate'])))
    recording=pd.DataFrame(recordings)
    recording.to_csv(STAGE/'behavior_recordings.csv',index=False)
    unit=recording.groupby(['Pid','condition'])[['aha','clean_seconds','original_seconds']].sum().reset_index()
    unit['rate_per_10min']=unit.aha/unit.original_seconds*600
    unit.to_csv(STAGE/'behavior_subjects.csv',index=False)
    rows=[]
    for col in ['aha','original_seconds','rate_per_10min']:
        w=unit.pivot(index='Pid',columns='condition',values=col)
        r=stats.wilcoxon(w.control,w.treatment)
        rows.append(dict(measure=col,n=len(w),mean_control=w.control.mean(),mean_treatment=w.treatment.mean(),W=r.statistic,p=r.pvalue))
    pd.DataFrame(rows).to_csv(STAGE/'behavior_tests.csv',index=False)
    d=pd.read_csv(STAGE/'tables/erp_behavior_correlations/main__df.csv')
    k=stats.kendalltau(d.DAT_Score,d.Aha_Total);s=stats.spearmanr(d.DAT_Score,d.Aha_Total)
    pd.DataFrame([dict(behavior='DAT_Score',marker='Aha_Total',n_subjects=len(d),tau=k.statistic,tau_p=k.pvalue,
        tau_p_fdr=k.pvalue,rho=s.statistic,rho_p=s.pvalue,rho_p_fdr=s.pvalue)]).to_csv(STAGE/'dat_aha_correlation.csv',index=False)
    d=pd.read_csv(STAGE/'tables/ahaMoment_count/main__matched.csv');rows=[]
    for alt in ['less','greater','two-sided']:
        r=stats.wilcoxon(d.treatment,d.control,alternative=alt,zero_method='wilcox')
        rows.append(dict(alternative=alt,n=len(d),W=r.statistic,p=r.pvalue))
    pd.DataFrame(rows).to_csv(STAGE/'aha_count_tests_paired_erp.csv',index=False)

def compare():
    tree=ast.parse((OUT/'compare.py').read_text())
    constants={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['SPECS','PCOLS']}
    rows=[];coverage=[]
    for analysis,path,keys in constants['SPECS']:
        current_path=path.replace('aha_count_tests_paired15.csv','aha_count_tests_paired_erp.csv')
        current=STAGE/current_path
        if not current.exists():
            coverage.append(dict(analysis=analysis,status='missing',path=current_path));continue
        try:subset=pd.read_csv(current)
        except pd.errors.EmptyDataError:
            coverage.append(dict(analysis=analysis,status='empty',path=current_path));continue
        if analysis=='primary_scalp19_cluster':
            # Include all clusters. Supports may change after exclusions.
            pass
        assert not subset.duplicated(keys).any(),analysis
        coverage.append(dict(analysis=analysis,status='compared',rows=len(subset),path=current_path))
        for baseline in ['original','updated']:
            full=pd.read_csv(OUT/baseline/path)
            assert not full.duplicated(keys).any(),analysis
            merged=full.merge(subset,on=keys,suffixes=('_full','_excluded'),how='outer',indicator=True)
            for _,r in merged.iterrows():
                for p in constants['PCOLS']:
                    if p not in full or p not in subset:continue
                    a,b=pd.to_numeric(r.get(p+'_full'),errors='coerce'),pd.to_numeric(r.get(p+'_excluded'),errors='coerce')
                    finite=np.isfinite(a) and np.isfinite(b)
                    rows.append(dict(analysis=analysis,reference=baseline,test=' | '.join(f'{k}={r[k]}' for k in keys),
                        p_type=p,p_full=a,p_excluded=b,delta=b-a if finite else np.nan,
                        significance_changed=bool((a<.05)!=(b<.05)) if finite else None,
                        significant_full=bool(a<.05) if np.isfinite(a) else None,
                        significant_excluded=bool(b<.05) if np.isfinite(b) else None,
                        match=r['_merge'],source=current_path))
    old=pd.read_csv(OUT/'behavior_tests.csv');new=pd.read_csv(STAGE/'behavior_tests.csv')
    for baseline in ['original','updated']:
        full=old[old.version==baseline]
        for _,r in full.merge(new,on='measure',suffixes=('_full','_excluded')).iterrows():
            rows.append(dict(analysis='behavior',reference=baseline,test=r.measure,p_type='p',p_full=r.p_full,p_excluded=r.p_excluded,
                delta=r.p_excluded-r.p_full,significance_changed=(r.p_full<.05)!=(r.p_excluded<.05),
                significant_full=r.p_full<.05,significant_excluded=r.p_excluded<.05,match='both',source='behavior_tests.csv'))
    d=pd.DataFrame(rows);d.to_csv(STAGE/'pvalue_comparison.csv',index=False)
    d[d.significance_changed.eq(True)].to_csv(STAGE/'significance_changes.csv',index=False)
    c=pd.DataFrame(coverage);c.to_csv(STAGE/'comparison_coverage.csv',index=False)
    assert c.status.eq('compared').all(),c[c.status!='compared']
    return d

def validate():
    statuses={p.parent.name:json.loads(p.read_text())['status'] for p in (STAGE/'tables').glob('*/status.json')}
    assert len(statuses)==15 and set(statuses.values())=={'complete'},statuses
    runs=json.loads((STAGE/'run_status.json').read_text())
    assert len(runs)==15 and not any(runs.values()),runs
    checked=0
    for p in (STAGE/'tables').glob('*/*.csv'):
        try:d=pd.read_csv(p)
        except pd.errors.EmptyDataError:continue
        for col in ['Pid','subject','subject_id']:
            if col in d:
                assert not set(d[col].dropna().astype(str).str.replace(' ','',regex=False))&EXCLUDED,(p,col)
                checked+=1
    for file in ['AUTScores.csv','DATScores.csv','creativitycodings.csv','Data/creativitycodings.csv']:
        d=pd.read_csv(STAGE/file);assert not set(d.Pid.astype(str).str.replace(' ','',regex=False))&EXCLUDED,file
    assert not set(json.loads((STAGE/'aha_events.json').read_text()))&EXCLUDED
    cuts=json.loads((STAGE/'rejected_segments_by_file.json').read_text())
    assert not any(set(Path(row['file']).name.split('_')) & EXCLUDED for row in cuts)
    for name in ['q1_model_tests','q1_ddtf_tests','q2_ddtf_tests']:
        models=pd.read_csv(STAGE/'tables/wallas'/(name+'.csv'))
        assert models.status.eq('ok').all(),(name,models.status.tolist())
    eeg=np.load(STAGE/'tables/erp_cluster/no_adjacency.npz')
    assert eeg['X'].shape==(13,301,21),eeg['X'].shape
    pid=set(pd.read_csv(STAGE/'tables/erp_condition_comparison/main__df.csv').Pid)
    original=sorted(set(pd.read_csv(OUT/'updated/tables/erp_condition_comparison/main__df.csv').Pid))
    source=np.load(OUT/'updated/tables/erp_cluster/no_adjacency.npz')
    keep=[i for i,p in enumerate(original) if p not in EXCLUDED]
    # utils orders participant IDs lexicographically in both full and subset runs.
    assert np.array_equal(eeg['X'],source['X'][keep]),'Retained participant ERP arrays changed'
    validation=dict(excluded=sorted(EXCLUDED),n_participants=17,n_paired_erp_participants=13,n_sessions=68,
        completed_analysis_runs=len(statuses),validated_participant_columns=checked,
        retained_erp_arrays_identical=True,erp_array_shape=list(eeg['X'].shape))
    (STAGE/'validation.json').write_text(json.dumps(validation,indent=2))
    return validation

def report():
    t=pd.read_csv(STAGE/'tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv')
    roi=pd.read_csv(STAGE/'tables/wallas/roi_tests.csv')
    cl=pd.read_csv(STAGE/'tables/wallas/q2_cluster_tests.csv')
    erp=pd.read_csv(STAGE/'scalp19_cluster_tests.csv').sort_values('p')
    beh=pd.read_csv(STAGE/'behavior_tests.csv')
    lines=[]
    def row(label,p,corrected=False):
        return f'| {label} | {p:.6g} | '+('significant' if p<.05 else 'not significant')+' |'
    for _,r in t.iterrows():lines.append(row(f'{r.roi} {r.band}, {r.time_start:g}–{r.time_end:g} s (FDR)',r.p_fdr))
    for _,r in roi.iterrows():lines.append(row(f'Posterior alpha ROI, {r.window}, {r.step} (FDR)',r.p_fdr))
    for _,r in cl[cl.feature.str.startswith('Posterior alpha')].iterrows():
        lines.append(row(f'Posterior alpha temporal cluster, bin centers {r.start_progress_pct:g}–{r.end_progress_pct:g}% (FDR)',r.cluster_p_fdr))
    late=cl[cl.feature.str.startswith('Posterior alpha') & (cl.start_progress_pct<=75) & (cl.end_progress_pct>=65)]
    if late.empty:
        lines.append('| Late posterior-alpha temporal cluster, 60–80% session window | No cluster above forming threshold | not significant |')
    if not erp.empty:
        r=erp.iloc[0];lines.append(row(f'Smallest whole-scalp ERP cluster p ({r.channels}; {r.time_start:.3f} to {r.time_end:.3f} s)',r.p))
    for _,r in beh.iterrows():lines.append(row('Behavior: '+r.measure,r.p))
    text='''# Analysis excluding P11 and P20 — 21 October 2026

Both participants are excluded entirely from EEG session inputs, behavioral coding, creativity scores, and aha-event JSON. The remaining data are unchanged. This leaves **17 participants / 68 sessions**, and **13 participants for paired ERP/TFR analyses**. The original and full updated results are preserved. This is an exclusion sensitivity analysis; it does not establish participant-exclusion criteria.

| Test | Excluding P11/P20: p | At .05 |
|---|---:|---|
'''+ '\n'.join(lines)+'''

The ERP row is the smallest cluster-level p from the 19-scalp-channel search; its electrodes and temporal support can change when participants are removed. The fixed original Cluster51 window is separately tested in `tables/erp_condition_comparison/`. Posterior-alpha temporal clusters and the fixed-window Implementation ROI tests are distinct analyses. Cluster bin centers 35–45% correspond to a 30–50% session window, and centers 65–75% correspond to 60–80%.

All existing statistical analysis entry points from the preceding full rerun are repeated: ERP cluster searches, fixed ERP window and trial-count sensitivity, brain/behavior correlations, aha counts, event TFR and relative PSD, whole-session PSD/rPSD/coherence/dDTF, Wallas Q1/Q2 tests and follow-ups, behavioral mapping, and legacy spectral/connectivity notebook statistics. The separate manuscript-TFR-settings diagnostic is retained separately. The non-insight control remains excluded because its source is unavailable, as previously requested. Figure-only utilities and classifier training are outside these p-value tests.

Existing windows, baseline definitions, test types, seeds, and correction procedures are preserved. Participant numbers, permutation nulls, FDR families, and data-driven MVAR order selection are recalculated for the reduced sample. The manuscript/current-script TFR discrepancy and legacy undefined edge-connectivity FDR values documented in the preceding report remain unchanged.

`pvalue_comparison.csv` compares every result with both the original full sample (`reference=original`) and the full postcleaning5 sample (`reference=updated`). Unmatched clusters and gated post-hocs retain explicit merge-status labels rather than being treated as fixed matched tests. `significance_changes.csv` lists matched threshold crossings. These tables include raw/adjusted entries and sensitivity draws, which are not independent discoveries.

`input_manifest.json`, `validation.json`, and `run_status.json` record inputs, exclusion checks, and completion. Every retained participant's ERP array is bit-for-bit identical to the preceding full run before recomputing statistics. Full logs, regenerated script figures, and tables are stored under this directory.
'''
    (STAGE/'REPORT.md').write_text(text)
    print(text[:6000])

if __name__=='__main__':
    supplements();compare();print(validate());report()
