"""File-level replacement and reversion checks for theta and alpha results."""
import os
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR='/private/tmp/eeg-refresh-mpl',
                  NUMBA_DISABLE_JIT='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys,json,itertools,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
warnings.filterwarnings('ignore')
OUT=Path(__file__).resolve().parent
DEST=OUT/'file_attribution';DEST.mkdir(exist_ok=True)
sys.path[:0]=[str(OUT/'original'/'ERP')]
import erp_tfr_tf_cluster_pre_event as tfr
from erp_shared import get_trigger_file_groups,load_aha_epochs_from_files

updated=sorted((OUT/'updated'/'clean').glob('P11_*.set'))+sorted((OUT/'updated'/'clean').glob('P20_*.set'))
sessions=[p.name.split('_postcleaning')[0] for p in updated]
replacements=dict(zip(sessions,updated))
oldfiles={p.name.split('_postcleaning')[0]:p for p in (OUT/'original'/'clean').glob('*.set')}
windows=tfr.ROI_BAND_WINDOWS

def file_values(path):
    ep=load_aha_epochs_from_files([str(path)],tmin=tfr.EPOCH_WINDOW[0],tmax=tfr.EPOCH_WINDOW[1],baseline=None)
    if ep is None or not len(ep):return None
    power,times,ch=tfr.compute_subject_tfr_db(ep)
    vals=[]
    for roi,band,win,lo,hi,start,end in windows:
        p=tfr.roi_average(power,ch,tfr.ROIS[roi])
        vals.append(float(p[(tfr.FREQS>=lo)&(tfr.FREQS<=hi)][:,(times>=start)&(times<=end)].mean()))
    return dict(n=len(ep),values=vals)

cache=DEST/'file_tfr_features.json'
if cache.exists():features=json.loads(cache.read_text())
else:
    features={'original':{},'updated':{}}
    for i,(session,path) in enumerate(oldfiles.items()):
        print('TFR',i+1,'/',len(oldfiles),session,flush=True)
        f=file_values(path)
        if f:features['original'][session]=f
    for session,path in replacements.items():
        print('TFR updated',session,flush=True)
        f=file_values(path)
        if f:features['updated'][session]=f
    cache.write_text(json.dumps(features,indent=2))

pids=sorted({s.split('_')[0] for s in features['original'] if '_control_' in s}&{s.split('_')[0] for s in features['original'] if '_treatment_' in s},key=lambda x:int(x[1:]))

def theta_test(changed):
    by={}
    for pid in pids:
        for cond in ['control','treatment']:
            found=[(features['updated'] if s in changed else features['original'])[s]
                   for s in features['original'] if s.startswith(pid+'_'+cond+'_')]
            by[pid,cond]=np.average(np.array([f['values'] for f in found]),axis=0,weights=[f['n'] for f in found])
    c=np.array([by[p,'control'] for p in pids]);t=np.array([by[p,'treatment'] for p in pids])
    res=[stats.wilcoxon(t[:,i],c[:,i],zero_method='wilcox',method='auto',nan_policy='omit') for i in range(len(windows))]
    q=tfr.fdr_bh([r.pvalue for r in res])
    return dict(p=res[0].pvalue,p_fdr=q[0],W=res[0].statistic,mean_diff=float((t[:,0]-c[:,0]).mean()))

theta=[]
for bits in itertools.product([False,True],repeat=8):
    selected=[s for s,b in zip(sessions,bits) if b]
    theta.append(dict(updated_files=';'.join(selected),n_updated=len(selected),**theta_test(set(selected))))
pd.DataFrame(theta).to_csv(DEST/'theta_all_256_combinations.csv',index=False)

# Q2 per-session contrasts are sufficient statistics for the temporal tests.
# Resting-baseline offsets cancel between AI and No-AI within a session/bin.
units={v:pd.read_csv(OUT/v/'tables/wallas/unit_time.csv') for v in ['original','updated']}
feature_names=[c for c in units['original'] if c.endswith(' vs baseline')]
paired={}
for v,d in units.items():
    w=d.pivot_table(index=['Pid','session','progress_bin_pct'],columns='interaction_state',values=feature_names,aggfunc='mean')
    paired[v]=pd.concat([(w[(f,'AI interaction')]-w[(f,'No AI interaction')]).dropna().reset_index(name='AI_minus_NoAI').assign(feature=f) for f in feature_names],ignore_index=True)

def clusters(tv,threshold):
    runs=[];start=None
    for i,t in enumerate(tv):
        active=np.isfinite(t) and abs(t)>=threshold
        if active and start is None:start=i
        if start is not None and (not active or i==len(tv)-1):
            end=i if active and i==len(tv)-1 else i-1
            runs.append((start,end,float(np.nansum(np.abs(tv[start:end+1])))));start=None
    return runs

def alpha_test(selected):
    chosen={s.split('_')[0]+'_'+s.split('_')[2] for s in selected if '_treatment_' in s}
    d=pd.concat([paired['original'][~paired['original'].session.isin(chosen)],paired['updated'][paired['updated'].session.isin(chosen)]])
    d=d.groupby(['Pid','progress_bin_pct','feature'],as_index=False).AI_minus_NoAI.mean()
    rows=[]
    for f,g in d.groupby('feature',sort=False):
        pids=sorted(g.Pid.unique(),key=lambda p:int(p[1:]));progress=np.sort(g.progress_bin_pct.unique())
        a=g.pivot(index='Pid',columns='progress_bin_pct',values='AI_minus_NoAI').reindex(index=pids,columns=progress).to_numpy(float)
        n=np.isfinite(a).sum(axis=0)
        threshold=stats.t.ppf(.975,df=max(int(n.max())-1,1))
        def tvals(x):
            vals=np.nanmean(x,axis=-2)/(np.nanstd(x,axis=-2,ddof=1)/np.sqrt(n))
            return np.where(n>=3,vals,np.nan)
        obs=tvals(a)
        rng=np.random.default_rng(42)
        signs=np.array([rng.choice([-1.,1.],size=len(a)) for _ in range(500)])
        null_t=tvals(a[None,:,:]*signs[:,:,None])
        null=np.array([max([c[2] for c in clusters(tv,threshold)],default=0.) for tv in null_t])
        for start,end,mass in clusters(obs,threshold):
            rows.append(dict(feature=f,start_progress_pct=progress[start],end_progress_pct=progress[end],cluster_p=(1+np.sum(null>=mass))/501))
    if rows:
        q=stats.false_discovery_control([r['cluster_p'] for r in rows])
        for r,p in zip(rows,q):r['cluster_p_fdr']=p
    return rows

treatment=[s for s in sessions if '_treatment_' in s]
alpha=[]
for bits in itertools.product([False,True],repeat=4):
    selected=[s for s,b in zip(treatment,bits) if b]
    print('ALPHA',selected,flush=True)
    rows=alpha_test(selected)
    pd.DataFrame(rows).to_csv(DEST/('alpha_clusters_'+str(sum((1<<i) for i,b in enumerate(bits) if b))+'.csv'),index=False)
    post=[r for r in rows if r['feature']=='Posterior alpha (rel. power) vs baseline']
    early=[r for r in post if r['start_progress_pct']<=45 and r['end_progress_pct']>=35]
    late=[r for r in post if r['start_progress_pct']<=75 and r['end_progress_pct']>=65]
    alpha.append(dict(updated_files=';'.join(selected),n_updated=len(selected),
        early_p=min([r['cluster_p'] for r in early],default=np.nan),early_fdr=min([r['cluster_p_fdr'] for r in early],default=np.nan),
        late_p=min([r['cluster_p'] for r in late],default=np.nan),late_fdr=min([r['cluster_p_fdr'] for r in late],default=np.nan),
        early_support=';'.join(f"{r['start_progress_pct']}-{r['end_progress_pct']}" for r in early),
        late_support=';'.join(f"{r['start_progress_pct']}-{r['end_progress_pct']}" for r in late)))
pd.DataFrame(alpha).to_csv(DEST/'alpha_all_16_treatment_combinations.csv',index=False)

# Validate the decomposed pipeline against both completed full-data reruns.
validation=[]
for v,selected in [('original',set()),('updated',set(sessions))]:
    expected=pd.read_csv(OUT/v/'tables/erp_tfr_tf_cluster_pre_event/run_band_window_wilcoxon__rows.csv').iloc[0]
    actual=theta_test(selected)
    assert np.isclose(actual['p_fdr'],expected.p_fdr,atol=1e-12),(v,actual,expected)
    actual_alpha=pd.DataFrame(alpha_test(selected))
    expected_alpha=pd.read_csv(OUT/v/'tables/wallas/q2_cluster_tests.csv')
    keys=['feature','start_progress_pct','end_progress_pct']
    merged=expected_alpha.merge(actual_alpha,on=keys,suffixes=('_expected','_actual'),how='outer',indicator=True)
    assert merged['_merge'].eq('both').all(),merged
    assert np.allclose(merged.cluster_p_expected,merged.cluster_p_actual,atol=1e-12),merged
    assert np.allclose(merged.cluster_p_fdr_expected,merged.cluster_p_fdr_actual,atol=1e-12),merged
    validation.append(dict(version=v,theta_p_fdr=actual['p_fdr'],alpha_clusters_reproduced=len(merged)))
(DEST/'validation.json').write_text(json.dumps(validation,indent=2))
print('VALIDATED',validation,flush=True)
