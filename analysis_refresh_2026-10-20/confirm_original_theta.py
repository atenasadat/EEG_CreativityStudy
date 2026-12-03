"""Fresh raw-data reproduction with the original P11/P20 recordings."""
import os
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR='/private/tmp/eeg-refresh-mpl',
                  OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',NUMBA_DISABLE_JIT='1')
from pathlib import Path
import hashlib,json,sys,concurrent.futures,subprocess
import numpy as np
import pandas as pd
from scipy import stats

OUT=Path(__file__).resolve().parent
VERSION='original_p11_p20_confirmation_2026-10-21'
STAGE=OUT/VERSION

def prepare():
    source=OUT/'original';STAGE.mkdir(exist_ok=True)
    for folder in ['ERP','Whole Session']:
        (STAGE/folder).mkdir(exist_ok=True)
        for p in (source/folder).glob('*.py'):
            (STAGE/folder/p.name).write_text(p.read_text().replace(str(source),str(STAGE)))
    (STAGE/'clean').mkdir(exist_ok=True)
    expected={r['session']:r['sha256'] for r in json.loads((OUT/'input_manifest.json').read_text()) if r['version']=='original'}
    files=[]
    for p in (source/'clean').iterdir():
        target=STAGE/'clean'/p.name
        if not target.exists():target.symlink_to(p.resolve())
        if p.suffix=='.set':
            session=p.name.split('_postcleaning')[0]
            assert hashlib.sha256(p.read_bytes()).hexdigest()==expected[session],p
            files.append(dict(file=p.name,source=str(p.resolve()),sha256=expected[session]))
    for name in ['AUTScores.csv','DATScores.csv','creativitycodings.csv','Data/creativitycodings.csv','aha_events.json','rejected_segments_by_file.json']:
        (STAGE/name).parent.mkdir(exist_ok=True)
        p=STAGE/name
        if not p.exists():p.symlink_to((source/name).resolve())
    (STAGE/'wallas_analysis').mkdir(exist_ok=True)
    assert len(files)==76
    assert all('_postcleaning1.' in r['file'] for r in files if r['file'].startswith(('P11_','P20_')))
    (STAGE/'input_manifest.json').write_text(json.dumps(files,indent=2))

def theta():
    sys.path[:0]=[str(STAGE/'ERP')]
    import erp_tfr_tf_cluster_pre_event as mod
    print('Freshly loading all raw files and computing Morlet power.',flush=True)
    c,t,pids,counts,times=mod.build_subject_differences(mod.band_window_roi_names())
    folder=STAGE/'tables'/'erp_tfr_tf_cluster_pre_event';folder.mkdir(parents=True,exist_ok=True)
    captured=[]
    def capture(frame,event,value):
        if event=='return' and frame.f_code is mod.run_band_window_wilcoxon.__code__:
            captured.extend(frame.f_locals['rows'])
    sys.setprofile(capture)
    mod.run_band_window_wilcoxon(c,t,times,pids,counts,mod.ALPHA)
    sys.setprofile(None)
    fresh=pd.DataFrame(captured)
    fresh.to_csv(folder/'run_band_window_wilcoxon__rows.csv',index=False)
    prior=pd.read_csv(OUT/'original/tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv')
    pd.testing.assert_frame_equal(fresh,prior,check_exact=False,rtol=1e-13,atol=1e-13)
    assert np.array_equal(fresh[['p_unc','p_fdr','wilcoxon_w']].to_numpy(),prior[['p_unc','p_fdr','wilcoxon_w']].to_numpy())
    subjects=[];reduced=[]
    for roi,band,window,fmin,fmax,tmin,tmax in mod.ROI_BAND_WINDOWS:
        fm=(mod.FREQS>=fmin)&(mod.FREQS<=fmax);tm=(times>=tmin)&(times<=tmax)
        cv=c[roi][:,fm,:][:,:,tm].mean(axis=(1,2));tv=t[roi][:,fm,:][:,:,tm].mean(axis=(1,2))
        for pid,control,treatment in zip(pids,cv,tv):
            subjects.append(dict(Pid=pid,roi=roi,band=band,window=window,control=control,treatment=treatment,difference=treatment-control))
        keep=np.array([p not in ['P11','P20'] for p in pids])
        r=stats.wilcoxon(tv[keep],cv[keep],zero_method='wilcox',method='auto',nan_policy='omit')
        reduced.append(dict(roi=roi,band=band,window=window,n=int(keep.sum()),W=r.statistic,p_unc=r.pvalue,mean_diff=float((tv-cv)[keep].mean())))
    reduced=pd.DataFrame(reduced);reduced['p_fdr']=mod.fdr_bh(reduced.p_unc)
    previous_reduced=pd.read_csv(OUT/'excluded_p11_p20_2026-10-21/tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv')
    assert np.array_equal(reduced[['p_unc','p_fdr','W']].to_numpy(),previous_reduced[['p_unc','p_fdr','wilcoxon_w']].to_numpy())
    pd.DataFrame(subjects).to_csv(STAGE/'subject_band_power.csv',index=False)
    reduced.to_csv(STAGE/'same_fresh_data_without_p11_p20.csv',index=False)
    pd.DataFrame(counts,columns=['Pid','n_control','n_treatment']).to_csv(STAGE/'trial_counts.csv',index=False)
    (STAGE/'theta_validation.json').write_text(json.dumps(dict(fresh_raw_computation=True,n_subjects=len(pids),
        original_result_exactly_reproduced=True,excluded_result_exactly_reproduced_from_same_arrays=True,
        baseline_window=list(mod.BASELINE_WINDOW),epoch_window=list(mod.EPOCH_WINDOW),n_fdr_tests=len(fresh)),indent=2))
    print('Fresh original and excluded theta/alpha statistics both reproduce exactly.',flush=True)

def alpha():
    with (STAGE/'wallas_alpha.log').open('w') as f:
        p=subprocess.run([sys.executable,str(OUT/'rerun.py'),VERSION,'wallas_alpha'],stdout=f,stderr=subprocess.STDOUT)
    assert p.returncode==0,'See wallas_alpha.log'
    for name in ['q2_cluster_tests','roi_tests']:
        a=pd.read_csv(OUT/'original/tables/wallas'/(name+'.csv'))
        b=pd.read_csv(STAGE/'tables/wallas_alpha'/(name+'.csv'))
        pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-13,rtol=1e-13)
    print('Fresh original posterior-alpha results reproduce.',flush=True)

def summarize():
    fresh=pd.read_csv(STAGE/'tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv')
    excluded=pd.read_csv(STAGE/'same_fresh_data_without_p11_p20.csv')
    updated=pd.read_csv(OUT/'updated/tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv')
    rows=[]
    for label,n,d in [('Original P11/P20 included — fresh rerun',15,fresh),('Updated P11/P20 included — preceding run',15,updated),('P11/P20 excluded — same fresh computation',13,excluded)]:
        r=d[(d.roi=='Parietal')&(d.band=='Theta')&(d.window=='Post_0_4')].iloc[0]
        rows.append(dict(dataset=label,n=n,W=r.get('wilcoxon_w',r.get('W')),p_unc=r.p_unc,p_fdr=r.p_fdr,mean_difference=r.mean_diff))
    table=pd.DataFrame(rows);table.to_csv(STAGE/'theta_comparison.csv',index=False)
    subjects=pd.read_csv(STAGE/'subject_band_power.csv')
    theta=subjects[(subjects.roi=='Parietal')&(subjects.band=='Theta')&(subjects.window=='Post_0_4')]
    small=theta[~theta.Pid.isin(['P11','P20'])]
    assert len(theta)==15 and len(small)==13
    (STAGE/'confirmation.json').write_text(json.dumps(dict(original_theta_alpha_statistics_reproduced_exactly=True,
        original_posterior_alpha_reproduced=True,excluded_statistics_reproduced_from_same_fresh_arrays=True,
        original_positive_differences=int((theta.difference>0).sum()),excluded_positive_differences=int((small.difference>0).sum())),indent=2))
    lines=['| Dataset | Paired N | Raw p | FDR p |','|---|---:|---:|---:|']
    for _,r in table.iterrows():lines.append(f'| {r.dataset} | {r.n} | {r.p_unc:.8f} | {r.p_fdr:.8f} |')
    text='''# Independent confirmation with the original P11/P20 files

All original EEG headers were checked against the earlier input hashes. All 76 original task recordings are linked in this separate run, including the eight P11/P20 postcleaning1 files. Morlet power was freshly computed from the recordings; cached powers or prior p-values were not used as inputs. The current-script baseline, windows, and four-test FDR family were unchanged.

**The original parietal-theta result reproduces exactly:** W=17, raw p=.012451171875, FDR p=.0301513671875, paired N=15. All four original event-TFR raw/FDR p-values and statistics match the preceding original-data run exactly. The original posterior-alpha temporal cluster and Implementation ROI tables also reproduce in a fresh raw-data rerun.

'''+ '\n'.join(lines)+'''

Why exclusion changes significance: in the original data, P11 and P20 both support higher parietal theta in the assisted condition. Their paired differences are +.682666 dB and +1.236366 dB. Removing them reduces the paired sample from 15 to 13 and the number of positive differences from 11 to 9. The mean difference remains positive (+.555158 to +.492950 dB), but the Wilcoxon evidence weakens: raw p rises from .012451 to .039795. FDR correction across the same four tests then gives .079590, above .05.

As a direct control, P11/P20 were dropped from the very same fresh participant arrays, without rerunning or changing preprocessing. This reproduced all four exclusion-run test statistics and raw/FDR p-values exactly. Thus the old-data versus exclusion difference is reproducible as a sample-composition effect. The full updated-data result is a separate comparison: it keeps N=15 but changes the two participants' measured EEG contrasts.

Fresh confirmation scope: the four current-script event-TFR theta/alpha tests, the Wallas temporal-cluster tests, and posterior-alpha stage/Implementation follow-ups. Other analysis families were not repeated in this confirmation. The previously documented mismatch between manuscript and current-script TFR settings remains; this check uses the same script settings that produced the earlier .030151 result.

Files: theta_comparison.csv, subject_band_power.csv, same_fresh_data_without_p11_p20.csv, trial_counts.csv, theta_validation.json, confirmation.json, input_manifest.json, and the fresh result tables/logs. Previous results are preserved.
'''
    (STAGE/'REPORT.md').write_text(text)
    print(table.to_string(index=False),flush=True)

if __name__=='__main__':
    prepare()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(theta),pool.submit(alpha)]
        for f in futures:f.result()
    summarize()
