"""Validate and describe the ordered exploratory replacement search."""
from pathlib import Path
import ast,hashlib,json,math
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy import stats

OUT=Path(__file__).resolve().parent
DEST=OUT/'subset_sensitivity_2026-10-21'

def export_all_stats(stage):
    d=pd.read_csv(stage/'tables/erp_behavior_correlations/main__df.csv')
    k=stats.kendalltau(d.DAT_Score,d.Aha_Total);s=stats.spearmanr(d.DAT_Score,d.Aha_Total)
    pd.DataFrame([dict(behavior='DAT_Score',marker='Aha_Total',n_subjects=len(d),tau=k.statistic,tau_p=k.pvalue,tau_p_fdr=k.pvalue,rho=s.statistic,rho_p=s.pvalue,rho_p_fdr=s.pvalue)]).to_csv(stage/'dat_aha_correlation.csv',index=False)
    d=pd.read_csv(stage/'tables/ahaMoment_count/main__matched.csv');rows=[]
    for alt in ['less','greater','two-sided']:
        r=stats.wilcoxon(d.treatment,d.control,alternative=alt,zero_method='wilcox')
        rows.append(dict(alternative=alt,n=len(d),W=r.statistic,p=r.pvalue))
    pd.DataFrame(rows).to_csv(stage/'aha_count_tests_paired15.csv',index=False)
    tree=ast.parse((OUT/'compare.py').read_text())
    const={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['SPECS','PCOLS']}
    rows=[];coverage=[]
    for analysis,path,keys in const['SPECS']:
        candidate=pd.read_csv(stage/path)
        coverage.append(dict(analysis=analysis,path=path,rows=len(candidate),status='available'))
        for reference in ['original','updated']:
            old=pd.read_csv(OUT/reference/path)
            assert not old.duplicated(keys).any() and not candidate.duplicated(keys).any(),analysis
            merged=old.merge(candidate,on=keys,suffixes=('_reference','_candidate'),how='outer',indicator=True)
            for _,r in merged.iterrows():
                for col in const['PCOLS']:
                    if col not in old or col not in candidate:continue
                    a,b=pd.to_numeric(r.get(col+'_reference'),errors='coerce'),pd.to_numeric(r.get(col+'_candidate'),errors='coerce')
                    finite=np.isfinite(a) and np.isfinite(b)
                    rows.append(dict(analysis=analysis,reference=reference,test=' | '.join(f'{k}={r[k]}' for k in keys),
                        p_type=col,p_reference=a,p_candidate=b,delta=b-a if finite else np.nan,
                        significance_changed=bool((a<.05)!=(b<.05)) if finite else None,
                        match=r['_merge'],source=path))
    pd.DataFrame(rows).to_csv(DEST/'all_analysis_pvalue_comparison.csv',index=False)
    pd.DataFrame(coverage).to_csv(DEST/'all_analysis_coverage.csv',index=False)

def run():
    status=json.loads((DEST/'search_status.json').read_text())
    assert status['complete'] and status['winner']
    winner=json.loads((DEST/'winner.json').read_text());stage=Path(winner['stage'])
    screen=pd.read_csv(DEST/'all_256_combination_screen.csv')
    claims=pd.read_csv(DEST/'candidate_manuscript_claims.csv')
    assert len(screen)==256 and screen['mask'].nunique()==256
    for n in range(9):assert (screen.n_old==n).sum()==math.comb(8,n)
    assert screen.n_old.tolist()==sorted(screen.n_old.tolist())
    recovered=pd.read_csv(stage/'manuscript_claim_recovery.csv')
    assert len(recovered)==18 and recovered.recovered.all()
    # Any lower-count combination either fails a necessary claim or has a
    # fully evaluated failed manuscript claim. This establishes minimal count.
    for _,r in screen[screen.n_old<winner['n_old']].iterrows():
        if r.screen_pass:
            checked=claims[claims['mask']==r['mask']]
            assert len(checked)==18 and not checked.recovered.all(),r
    statuses={p.parent.name:json.loads(p.read_text())['status'] for p in (stage/'tables').glob('*/status.json')}
    assert len(statuses)==15 and set(statuses.values())=={'complete'},statuses
    row=screen[screen['mask']==winner['mask']].iloc[0]
    tfr=pd.read_csv(stage/'tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv')
    th=tfr[(tfr.roi=='Parietal')&(tfr.window=='Post_0_4')].iloc[0]
    al=tfr[(tfr.roi=='Frontal')&(tfr.window=='Post_0_1')].iloc[0]
    assert np.isclose(th.p_fdr,row.theta_fdr,atol=1e-12) and np.isclose(al.p_fdr,row.frontal_alpha_fdr,atol=1e-12)
    assert th.mean_diff>0 and al.mean_diff<0
    temporal=pd.read_csv(stage/'tables/wallas/q2_cluster_tests.csv')
    posterior=temporal[temporal.feature=='Posterior alpha (rel. power) vs baseline']
    for start,end,p in [(35.,45.,row.early_alpha_cluster_fdr),(65.,75.,row.late_alpha_cluster_fdr)]:
        r=posterior[(posterior.start_progress_pct==start)&(posterior.end_progress_pct==end)].iloc[0]
        assert np.isclose(r.cluster_p_fdr,p,atol=1e-12)
        assert (r.mean_AI_minus_NoAI_in_cluster>0) if start==35 else (r.mean_AI_minus_NoAI_in_cluster<0)
    roi=pd.read_csv(stage/'tables/wallas/roi_tests.csv')
    for window,p in [('35-45%',row.early_implementation_fdr),('65-75%',row.late_implementation_fdr)]:
        r=roi[(roi.window==window)&(roi.step=='Implementation')].iloc[0]
        assert np.isclose(r.p_fdr,p,atol=1e-12)
    topo=pd.read_csv(stage/'tables/wallas/q2_alpha_pid_diff.csv')
    for window,sign in [('35-45%',1),('65-75%',-1)]:
        g=topo[(topo.window==window)&(topo.step=='Implementation')]
        assert sign*g[['P7','P3','Pz','P4','P8','O1','O2']].mean(axis=1).mean()>0
    for name in ['q1_model_tests','q1_ddtf_tests','q2_ddtf_tests']:
        d=pd.read_csv(stage/'tables/wallas'/(name+'.csv'));assert d.status.eq('ok').all()
    psd=pd.read_csv(stage/'ERP/relative_psd_outputs/relative_psd_band_stats.csv')
    alpha_omnibus=psd[(psd.measure=='raw_rPSD')&(psd.band=='Alpha')&(psd.test=='Kruskal-Wallis')].iloc[0]
    assert alpha_omnibus.p_fdr<.05
    manifest=json.loads((stage/'input_manifest.json').read_text())
    assert len(manifest)==76 and len(list((stage/'clean').glob('*.set')))==76
    pids={r['session'].split('_')[0] for r in manifest};assert len(pids)==19
    assert np.load(stage/'tables/erp_cluster/no_adjacency.npz')['X'].shape==(15,301,21)
    for r in manifest:
        if r['session'] in winner['old_files']:assert '_postcleaning1.set' in r['file']
        if r['session'] in winner['new_files']:assert '_postcleaning5.set' in r['file']
        assert hashlib.sha256(Path(r['source']).read_bytes()).hexdigest()==r['sha256']
    # Verify why behavior can be carried through without recomputation.
    behavior_checks=[]
    for session in sorted(winner['old_files']+winner['new_files']):
        values=[]
        for version in ['original','updated']:
            p=next((OUT/version/'clean').glob(session+'_postcleaning*.set'))
            e=loadmat(p,simplify_cells=True);e=e.get('EEG',e);ev=e['event'];ev=[ev] if isinstance(ev,dict) else list(ev)
            values.append((sum(str(x['type']) in ['100','100.0'] for x in ev),float((e['pnts']+sum(float(x.get('duration',0)) for x in ev if str(x['type'])=='boundary'))/e['srate'])))
        assert values[0]==values[1],(session,values)
        behavior_checks.append(dict(session=session,aha_count=values[0][0],original_duration_seconds=values[0][1]))
    inputs=json.loads((OUT/'input_manifest.json').read_text())
    for r in inputs:
        if r['session'] in winner['old_files']+winner['new_files']:
            assert hashlib.sha256(Path(r['source']).read_bytes()).hexdigest()==r['sha256']
    for r in json.loads((OUT/'validation.json').read_text())['updated_signal_files']:
        assert hashlib.sha256(Path(r['file']).read_bytes()).hexdigest()==r['sha256']
    plan=json.loads((DEST/'manuscript_targets.json').read_text())
    assert hashlib.sha256(Path(plan['source']).read_bytes()).hexdigest()==plan['sha256']
    validation=dict(all_256_necessary_claim_screens_complete=True,n_claims=18,
        minimum_old_replacements=winner['n_old'],minimum_count_proved=True,
        fresh_winner_tests_match_cached_screens=True,all_15_winner_analysis_entry_points_complete=True,
        n_participants=19,n_sessions=76,n_paired_erp_participants=15,
        alpha_omnibus_parent_fdr=float(alpha_omnibus.p_fdr),
        original_and_new_input_hashes_validated=True,manuscript_unchanged=True,behavior_invariance=behavior_checks)
    (DEST/'validation.json').write_text(json.dumps(validation,indent=2))
    export_all_stats(stage)
    # Show the complete numerical claims, not only the favorable subset.
    baseline=pd.read_csv(OUT/'original/tables/wallas/q1_ddtf_tests.csv')
    ps=recovered.merge(pd.DataFrame(plan['targets']).rename(columns={'id':'claim'}),on='claim',how='left')
    ps.to_csv(DEST/'first_recovered_combination_claims.csv',index=False)
    old='\n'.join('- `'+s+'_postcleaning1.set`' for s in winner['old_files'])
    new='\n'.join('- `'+s+'_postcleaning5.set`' for s in winner['new_files'])
    counts=pd.read_csv(DEST/'screen_counts_by_replacements.csv')
    rows=['| Old-file replacements | Combinations | Pass all six necessary theta/alpha tests |','|---:|---:|---:|']
    for _,r in counts.iterrows():rows.append(f'| {int(r.n_old)} | {int(r.combinations)} | {int(r.eligible)} |')
    checked=claims.groupby('mask').agg(claims_tested=('claim','size'),claims_recovered=('recovered','sum'))
    text=f'''# Ordered old/new file sensitivity search — 21 October 2026

**The first combination recovering significance and the original direction for all 18 available manuscript claims uses {winner['n_old']} old files and {winner['n_new']} postcleaning5 files.** No combination using fewer old files can recover all those claims under the current scripts. This concerns significance/direction, not exact reproduction of every original p-value, amplitude, or count.

Old files in that exploratory combination:

{old}

New files in that combination:

{new}

Every other input is held fixed. There are still 76 sessions / 19 participants, with 15 participants in paired ERP/TFR analyses. Postcleaning6 is not used. Input files are linked in a separate case directory; source data and `main.tex` were not edited.

Search order and coverage:

'''+ '\n'.join(rows)+f'''

The eight input choices are binary, so there are 256 combinations, including all-new and all-old. File order does not create a different dataset. All 256 received the four band/window Wilcoxon tests with their original FDR family, posterior-alpha temporal-cluster checks, and Implementation alpha follow-ups. Previously validated per-session measurements were recombined, with endpoint reproduction and a fresh winning-case check. Six necessary manuscript claims (theta, frontal alpha, two posterior-alpha clusters, two Implementation follow-ups) ruled out 250 combinations. Such combinations cannot recover all 18 claims, so their remaining main/ancillary tests were not run.

The six surviving combinations were considered in increasing replacement count. The search stopped at the first full match, as requested. {len(checked)} candidate combinations received all remaining main manuscript tests. The winning combination then received all 15 existing statistical analysis entry points from the preceding full run, including the ancillary whole-session and legacy notebook analyses. Their full logs and result tables are in `{stage.relative_to(OUT)}`. Candidate-level 18-claim results are in `candidate_manuscript_claims.csv`; untested later candidates remain explicitly labeled in the screen table.

The five-old-file candidate recovered 17/18 claims but missed theta occipital→parietal dDTF (FDR p=.068649). The first six-old-file candidate also missed this pathway (FDR p=.063154). Exact values and the selected-case results are saved in the CSV tables.

Behavioral counts and rate tests are invariant across these replacements: every original/new pair has identical aha-marker counts and reconstructed original recording duration. This was verified from all eight EEG headers. Their existing p-values can therefore be reused exactly. All other qualifying main tests, including the entire mixed-model dDTF family and 19-channel ERP permutation search, were freshly computed for the tested candidate cases. MVAR order selection, correction families, and null distributions were recomputed by the existing scripts.

**Interpretation:** this is a search over preprocessing variants selected by their p-values. The original within-analysis corrections do not correct for searching 256 variants. The recovered values are exploratory sensitivity results, not independent confirmation or a quality-based justification for choosing these files. No manuscript conclusions or p-values have been rewritten.

The 18 targets were recorded before running the candidate tests in `manuscript_targets.json`. They include the manuscript's uncorrected exploratory DAT/gamma association; not every target uses an FDR p-value. The non-insight control remains unavailable and excluded at your earlier request. The known mismatch between manuscript and current-script TFR settings remains documented; this search preserves the script settings that reproduced the prior results.

Files: `all_256_combination_screen.csv`, `screen_counts_by_replacements.csv`, `candidate_manuscript_claims.csv`, `first_recovered_combination_claims.csv`, `all_analysis_pvalue_comparison.csv`, `all_analysis_coverage.csv`, `winner.json`, `validation.json`, and case-specific full analysis outputs. Missing temporal clusters are kept as missing, not assigned p=1.
'''
    (DEST/'REPORT.md').write_text(text)
    print(json.dumps(winner,indent=2));print(recovered[['claim','p','recovered']].to_string(index=False));print('Validation passed.')

if __name__=='__main__':run()
