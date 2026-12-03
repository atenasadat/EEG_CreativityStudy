"""Compare corresponding statistical tables without treating rounded values as equal."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
SPECS=[
 ('fixed_erp','tables/erp_condition_comparison/main__all_rows.csv',['marker']),
 ('erp_trial_count_sensitivity','tables/erp_condition_comparison/run_cluster51_trial_count_control.csv',['Unnamed: 0']),
 ('erp_cluster_spatial','tables/erp_cluster/adjacency.csv',['time_start','time_end','channels']),
 ('erp_cluster_legacy21','tables/erp_cluster/no_adjacency.csv',['time_start','time_end','channels']),
 ('brain_behavior','tables/erp_behavior_correlations/print_single_correlations__out.csv',['behavior','marker']),
 ('dat_aha_correlation','dat_aha_correlation.csv',['behavior','marker']),
 ('aha_counts_paired15','aha_count_tests_paired15.csv',['alternative']),
 ('event_tfr_current','tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv',['roi','band','window']),
 ('event_tfr_manuscript_settings','tables/tfr_paper/run_band_window_wilcoxon__rows.csv',['roi','band','window']),
 ('event_rpsd','ERP/relative_psd_outputs/relative_psd_band_stats.csv',['measure','band','test','comparison']),
 ('session_psd','Whole Session/wholesession_psd_stats/PSD_band_power_stats.csv',['band']),
 ('session_rpsd_omnibus','Whole Session/wholesession_rpsd_stats/rPSD_kruskal_stats.csv',['band','test']),
 ('session_rpsd_pairwise','Whole Session/wholesession_rpsd_stats/rPSD_pairwise_wilcoxon_stats.csv',['band','comparison']),
 ('session_rpsd_normality','Whole Session/wholesession_rpsd_stats/rPSD_shapiro_normality.csv',['band','condition']),
 ('session_coherence','tables/wholesession_connectivity/roi_pair_stats.csv',['band','roi_pair']),
 ('session_ddtf','Whole Session/wholesession_ddtf_stats/whole_session_ddtf_stats.csv',['band','direction']),
 ('wallas_q1_all_steps','tables/wallas/q1_all_steps_tests.csv',['feature']),
 ('wallas_q1_models','tables/wallas/q1_model_tests.csv',['feature','effect']),
 ('wallas_q1_steps','tables/wallas/q1_step_tests.csv',['feature','step']),
 ('wallas_q1_ddtf','tables/wallas/q1_ddtf_tests.csv',['feature']),
 ('wallas_q1_ddtf_steps','tables/wallas/q1_ddtf_posthoc.csv',['feature','step']),
 ('wallas_q2_time_clusters','tables/wallas/q2_cluster_tests.csv',['feature','start_progress_pct','end_progress_pct']),
 ('wallas_q2_ddtf','tables/wallas/q2_ddtf_tests.csv',['feature']),
 ('wallas_q2_alpha_roi','tables/wallas/roi_tests.csv',['window','step']),
 ('wallas_q2_subclusters','tables/wallas/sub_clusters.csv',['window','sub_window']),
 ('legacy_spectral','tables/legacy_spectral/stats_df.csv',['band','channel']),
 ('legacy_asymmetry_timecourse','tables/legacy_spectral/asymmetry_timecourse_tests.csv',['family','label']),
 ('legacy_coherence_key_pairs','tables/legacy_connectivity/coh_stats.csv',['group','pair','band']),
 ('legacy_coherence_all_edges','tables/legacy_connectivity/all_edge_tests.csv',['band','pair']),
 ('primary_scalp19_cluster','scalp19_cluster_tests.csv',['time_start','time_end','channels']),
]
PCOLS=['p','p_unc','p_uncorrected','p_val','p_value','p_fdr','q_fdr','p_fdr_all','p_fdr_within_feature',
       'cluster_p','cluster_p_fdr','tau_p','tau_p_fdr','rho_p','rho_p_fdr','shapiro_p','q_fdr_within_band','q_fdr_all']
rows=[];coverage=[]
for analysis,path,keys in SPECS:
    a,b=OUT/'original'/path,OUT/'updated'/path
    if not a.exists() or not b.exists():
        coverage.append(dict(analysis=analysis,status='missing_table',path=path));continue
    try:old,new=pd.read_csv(a),pd.read_csv(b)
    except pd.errors.EmptyDataError:
        coverage.append(dict(analysis=analysis,status='empty_table',path=path));continue
    if analysis=='primary_scalp19_cluster':
        old=old[old.channels=='P3,C3,F3'];new=new[new.channels=='P3,C3,F3']
    absent=[k for k in keys if k not in old or k not in new]
    if absent:
        coverage.append(dict(analysis=analysis,status='invalid_keys',detail=str(absent),path=path));continue
    if old.duplicated(keys).any() or new.duplicated(keys).any():
        raise ValueError(f'Duplicate result identities: {analysis}')
    merged=old.merge(new,on=keys,suffixes=('_old','_new'),how='outer',indicator=True)
    coverage.append(dict(analysis=analysis,status='compared',old_rows=len(old),new_rows=len(new),path=path))
    for _,r in merged.iterrows():
        identity=' | '.join(f'{k}={r[k]}' for k in keys)
        for col in PCOLS:
            if col not in old or col not in new:continue
            p,q=pd.to_numeric(r.get(col+'_old'),errors='coerce'),pd.to_numeric(r.get(col+'_new'),errors='coerce')
            finite=np.isfinite(p) and np.isfinite(q)
            rows.append(dict(analysis=analysis,test=identity,p_type=col,p_old=p,p_new=q,
                             delta=q-p if finite else np.nan,
                             changed=bool(not np.isclose(p,q,rtol=0,atol=1e-12)) if finite else None,
                             significant_old=bool(p<.05) if np.isfinite(p) else None,
                             significant_new=bool(q<.05) if np.isfinite(q) else None,
                             significance_changed=bool((p<.05)!=(q<.05)) if finite else None,
                             significant_result_disappeared=bool(np.isfinite(p) and p<.05 and r['_merge']=='left_only'),
                             match=r['_merge'],source=path))
behavior=pd.read_csv(OUT/'behavior_tests.csv')
for measure,d in behavior.groupby('measure'):
    a=d.set_index('version').loc['original'];b=d.set_index('version').loc['updated']
    rows.append(dict(analysis='behavior',test=measure,p_type='p',p_old=a.p,p_new=b.p,delta=b.p-a.p,
                     changed=not np.isclose(a.p,b.p,rtol=0,atol=1e-12),significant_old=a.p<.05,
                     significant_new=b.p<.05,significance_changed=(a.p<.05)!=(b.p<.05),match='both',source='behavior_tests.csv'))
df=pd.DataFrame(rows)
df.to_csv(OUT/'pvalue_comparison.csv',index=False)
df[(df.significance_changed==True)|(df.significant_result_disappeared==True)].to_csv(OUT/'significance_changes.csv',index=False)
pd.DataFrame(coverage).to_csv(OUT/'comparison_coverage.csv',index=False)
counts=df.assign(changed=df.changed.eq(True).astype(int),significance_changed=df.significance_changed.eq(True).astype(int))
summary=counts.groupby(['analysis','p_type'],as_index=False).agg(n_comparisons=('test','size'),n_changed=('changed','sum'),n_significance_changes=('significance_changed','sum'))
summary.to_csv(OUT/'comparison_summary.csv',index=False)
print(pd.DataFrame(coverage).to_string(index=False))
print('\n',summary.to_string(index=False))
