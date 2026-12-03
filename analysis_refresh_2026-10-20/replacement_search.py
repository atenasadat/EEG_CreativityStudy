"""Ordered, fully recorded exploratory search over old/new file replacements.

Necessary-condition screening rules out combinations that cannot reproduce all
manuscript claims; every surviving combination receives the remaining main tests.
The first complete recovery then receives all ancillary statistical entry points.
"""
from pathlib import Path
import concurrent.futures,hashlib,itertools,json,subprocess,sys,time
import numpy as np
import pandas as pd
from scipy import stats

OUT=Path(__file__).resolve().parent
DEST=OUT/'subset_sensitivity_2026-10-21'
SESSIONS=sorted(p.name.split('_postcleaning')[0] for p in (OUT/'updated/clean').glob('*.set') if p.name.startswith(('P11_','P20_')))
TREATMENT={s for s in SESSIONS if '_treatment_' in s}
ROI=['P7','P3','Pz','P4','P8','O1','O2']

def fdr(p):return stats.false_discovery_control(np.asarray(p,float))
def selected(mask):return {s for i,s in enumerate(SESSIONS) if mask&(1<<i)}
def mask_for(items):return sum(1<<i for i,s in enumerate(SESSIONS) if s in items)

def screen():
    DEST.mkdir(exist_ok=True)
    config=json.loads((DEST/'manuscript_targets.json').read_text())
    config['file_removal_definition']='Replace selected postcleaning5 recordings with their original postcleaning1 versions; never exclude recordings or participants.'
    config['search_order']='0 replacements (baseline), then 1 through 8 old-file replacements; combinations, not order-dependent permutations.'
    config['screening']='All 256 combinations receive the six necessary theta/alpha tests. Combinations failing these cannot recover all 18 manuscript claims. Remaining main tests are run on surviving combinations in order.'
    (DEST/'manuscript_targets.json').write_text(json.dumps(config,indent=2))
    feat=json.loads((OUT/'file_attribution/file_tfr_features.json').read_text())
    pids=sorted({s.split('_')[0] for s in feat['original'] if '_control_' in s}&{s.split('_')[0] for s in feat['original'] if '_treatment_' in s},key=lambda x:int(x[1:]))
    temporal=pd.read_csv(OUT/'file_attribution/alpha_all_16_treatment_combinations.csv').fillna({'updated_files':''})
    epochs={v:pd.read_csv(OUT/v/'tables/wallas/q2_alpha_epochs.csv') for v in ['original','updated']}
    roi_cache={}
    for flags in itertools.product([False,True],repeat=4):
        old={s for s,b in zip(sorted(TREATMENT),flags) if b}
        names={s.split('_')[0]+'_'+s.split('_')[2] for s in old}
        d=pd.concat([epochs['original'][epochs['original'].session.isin(names)],epochs['updated'][~epochs['updated'].session.isin(names)]],ignore_index=True)
        cells=d.groupby(['Pid','session','window','progress_bin','step','state'])[ROI].mean().unstack('state')
        diff=(cells.xs('AI interaction',level='state',axis=1)-cells.xs('No AI interaction',level='state',axis=1)).dropna().groupby(['Pid','window','step']).mean().reset_index()
        diff['value']=diff[ROI].mean(axis=1)
        rows=[]
        for (window,step),g in diff.groupby(['window','step']):
            if len(g)<3:continue
            rows.append(dict(window=window,step=step,n=len(g),p=stats.wilcoxon(g.value).pvalue,mean_diff=g.value.mean()))
        df=pd.DataFrame(rows);df['p_fdr']=fdr(df.p)
        roi_cache[frozenset(old)]=df
        df.to_csv(DEST/f'roi_tests_treatment_mask_{mask_for(old):03d}.csv',index=False)
    # Validate exact endpoint p-values against the complete, earlier raw reruns.
    for old,v in [(set(),'updated'),(TREATMENT,'original')]:
        expected=pd.read_csv(OUT/v/'tables/wallas/roi_tests.csv')
        got=roi_cache[frozenset(old)].merge(expected,on=['window','step'],suffixes=('_actual','_expected'))
        assert len(got)==len(expected) and np.array_equal(got.p_fdr_actual.to_numpy(),got.p_fdr_expected.to_numpy())
    rows=[]
    ordered=[tuple()] + [c for n in range(1,9) for c in itertools.combinations(SESSIONS,n)]
    for order,old_tuple in enumerate(ordered):
        old=set(old_tuple);new=set(SESSIONS)-old
        cv=[];tv=[]
        for pid in pids:
            for cond,target in [('control',cv),('treatment',tv)]:
                ff=[(feat['original'] if s not in SESSIONS or s in old else feat['updated'])[s] for s in feat['original'] if s.startswith(pid+'_'+cond+'_')]
                target.append(np.average(np.array([x['values'] for x in ff]),axis=0,weights=[x['n'] for x in ff]))
        c,t=np.asarray(cv),np.asarray(tv)
        pp=[stats.wilcoxon(t[:,i],c[:,i],zero_method='wilcox',method='auto',nan_policy='omit').pvalue for i in range(4)]
        qq=fdr(pp);difference=(t-c).mean(axis=0)
        tr_new=new&TREATMENT
        ar=temporal[temporal.updated_files.apply(lambda x:set(filter(None,x.split(';')))==tr_new)].iloc[0]
        rr=roi_cache[frozenset(old&TREATMENT)]
        er=rr[(rr.window=='35-45%')&(rr.step=='Implementation')].iloc[0]
        lr=rr[(rr.window=='65-75%')&(rr.step=='Implementation')].iloc[0]
        passed=[qq[0]<.05 and difference[0]>0,qq[3]<.05 and difference[3]<0,
                ar.early_fdr<.05,ar.late_fdr<.05,er.p_fdr<.05 and er.mean_diff>0,lr.p_fdr<.05 and lr.mean_diff<0]
        rows.append(dict(order=order,mask=mask_for(old),n_old=len(old),n_new=8-len(old),old_files=';'.join(sorted(old)),new_files=';'.join(sorted(new)),
            theta_p=pp[0],theta_fdr=qq[0],theta_mean_diff=difference[0],frontal_alpha_fdr=qq[3],frontal_alpha_mean_diff=difference[3],
            early_alpha_cluster_fdr=ar.early_fdr,late_alpha_cluster_fdr=ar.late_fdr,
            early_implementation_fdr=er.p_fdr,late_implementation_fdr=lr.p_fdr,
            necessary_claims_passed=sum(passed),screen_pass=all(passed),status='eligible_for_remaining_main_tests' if all(passed) else 'ruled_out_by_necessary_claim'))
    d=pd.DataFrame(rows);d.to_csv(DEST/'all_256_combination_screen.csv',index=False)
    d.groupby('n_old').agg(combinations=('mask','size'),eligible=('screen_pass','sum')).to_csv(DEST/'screen_counts_by_replacements.csv')
    assert len(d)==256 and d['mask'].nunique()==256
    print('SCREEN COMPLETE',d.groupby('n_old').screen_pass.agg(['size','sum']).to_string(),flush=True)
    print('ELIGIBLE',d[d.screen_pass][['mask','n_old','old_files']].to_string(index=False),flush=True)
    return d

def prepare(mask):
    stage=DEST/f'case_{len(selected(mask)):02d}_old_mask_{mask:03d}'
    stage.mkdir(exist_ok=True)
    for folder in ['ERP','Whole Session']:
        (stage/folder).mkdir(exist_ok=True)
        for p in (OUT/'updated'/folder).glob('*.py'):
            (stage/folder/p.name).write_text(p.read_text().replace(str(OUT/'updated'),str(stage)))
    (stage/'clean').mkdir(exist_ok=True)
    manifest=[]
    for p in (OUT/'updated/clean').glob('*.set'):
        session=p.name.split('_postcleaning')[0]
        source=next((OUT/'original/clean').glob(session+'_postcleaning*.set')) if session in selected(mask) else p
        for q in [source,source.with_suffix('.fdt')]:
            target=stage/'clean'/q.name
            if not target.exists():target.symlink_to(q.resolve())
        manifest.append(dict(session=session,version='old' if session in selected(mask) else 'postcleaning5_or_unchanged',file=source.name,source=str(source.resolve()),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    assert len(list((stage/'clean').glob('*.set')))==76
    for name in ['AUTScores.csv','DATScores.csv','creativitycodings.csv','Data/creativitycodings.csv','aha_events.json','rejected_segments_by_file.json']:
        (stage/name).parent.mkdir(exist_ok=True)
        p=stage/name
        if not p.exists():p.symlink_to((OUT/'original'/name).resolve())
    (stage/'wallas_analysis').mkdir(exist_ok=True)
    (stage/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    return stage

def run_task(stage,task):
    start=time.time();print('START',stage.name,task,flush=True)
    with (stage/(task+'.log')).open('w') as f:
        p=subprocess.run([sys.executable,str(OUT/'rerun.py'),str(stage.relative_to(OUT)),task],stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f'{stage.name} {task} failed; see log')
    if task=='erp_cluster':
        with (stage/'scalp19_cluster.log').open('w') as f:
            p=subprocess.run([sys.executable,str(OUT/'scalp_cluster.py'),str(stage.relative_to(OUT))],stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError('scalp19_cluster failed')
    print('DONE',stage.name,task,round(time.time()-start),'seconds',flush=True)

def evaluate(stage,screen_row):
    claims=[]
    def put(name,p,direction=True,detail=''):
        claims.append(dict(claim=name,p=float(p),direction_matches=bool(direction),recovered=bool(np.isfinite(p) and p<.05 and direction),detail=detail))
    behavior=pd.read_csv(OUT/'behavior_tests.csv');behavior=behavior[behavior.version=='original']
    for name,measure in [('aha_count','aha'),('aha_rate','rate_per_10min')]:
        put(name,behavior[behavior.measure==measure].iloc[0].p,True,'Invariant: marker counts and original durations unchanged in all eight replacements')
    for name,p,direction in [('parietal_theta',screen_row.theta_fdr,screen_row.theta_mean_diff>0),('frontal_alpha',screen_row.frontal_alpha_fdr,screen_row.frontal_alpha_mean_diff<0),
        ('posterior_alpha_early',screen_row.early_alpha_cluster_fdr,True),('posterior_alpha_late',screen_row.late_alpha_cluster_fdr,True),
        ('implementation_alpha_early',screen_row.early_implementation_fdr,True),('implementation_alpha_late',screen_row.late_implementation_fdr,True)]:put(name,p,direction)
    corr=pd.read_csv(stage/'tables/erp_behavior_correlations/print_single_correlations__out.csv')
    r=corr[(corr.behavior=='DAT_Score')&(corr.marker=='PreparatoryFrontalTemporalGamma_AhaLocked')].iloc[0]
    put('dat_gamma',r.tau_p,r.tau>0)
    clusters=pd.read_csv(stage/'scalp19_cluster_tests.csv')
    matches=clusters[clusters.channels.apply(lambda c:{'F3','C3','P3'}<=set(c.split(',')))&(clusters.time_start<=-.297)&(clusters.time_end>=-.450)&(clusters.time_end<0)]
    x=np.load(stage/'tables/erp_cluster/no_adjacency.npz')
    direction=x['X'][:,(x['t']>=-.450)&(x['t']<=-.297),:][:,:,[0,1,2]].mean()<0
    put('erp_cluster',matches.p.min() if len(matches) else np.nan,direction,'Requires all F3/C3/P3, pre-event, overlapping original interval')
    dd=pd.read_csv(stage/'tables/wallas/q1_ddtf_tests.csv')
    for band,source,target in [('Alpha','Parietal','Occipital'),('Theta','Parietal','Occipital'),('Alpha','Occipital','Frontal'),('Alpha','Occipital','Parietal'),('Theta','Occipital','Parietal'),('Theta','Occipital','Frontal')]:
        r=dd[dd.feature==f'{band} {source}->{target} dDTF'].iloc[0]
        put(f'ddtf_{band}_{source}_{target}',r.p_fdr_all,r.mean_treatment_minus_control<0)
    ps=pd.read_csv(stage/'ERP/relative_psd_outputs/relative_psd_band_stats.csv')
    subject=pd.read_csv(stage/'tables/relative_psd_analysis/main__subject_df.csv')
    wide=subject[subject.Band=='Alpha'].pivot(index='Pid',columns='Condition',values='rPSD')
    for name,condition in [('rest_alpha_control','Unassisted'),('rest_alpha_treatment','LLM-assisted')]:
        r=ps[(ps.measure=='raw_rPSD')&(ps.band=='Alpha')&(ps.test=='Wilcoxon signed-rank')&(ps.comparison==f'Baseline vs {condition}')].iloc[0]
        put(name,r.p_fdr,(wide.Baseline-wide[condition]).mean()>0)
    df=pd.DataFrame(claims);assert len(df)==18
    df.to_csv(stage/'manuscript_claim_recovery.csv',index=False)
    return df

def search():
    d=screen();all_claims=[];winner=None
    for _,r in d[d.screen_pass].iterrows():
        mask=int(r['mask']);stage=prepare(mask)
        # These families determine all remaining significant manuscript claims.
        tasks=['erp_behavior_correlations','wallas','erp_cluster','relative_psd_analysis']
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda task:run_task(stage,task),tasks))
        result=evaluate(stage,r);result.insert(0,'mask',mask);all_claims.append(result)
        d.loc[d['mask']==mask,'status']='full_manuscript_claims_checked'
        d.loc[d['mask']==mask,'claims_recovered']=int(result.recovered.sum())
        pd.concat(all_claims).to_csv(DEST/'candidate_manuscript_claims.csv',index=False)
        d.to_csv(DEST/'all_256_combination_screen.csv',index=False)
        print('CLAIMS',stage.name,int(result.recovered.sum()),'/18; failed:',result.loc[~result.recovered,'claim'].tolist(),flush=True)
        if result.recovered.all():
            winner=stage
            remaining=['erp_tfr_tf_cluster_pre_event','erp_condition_comparison','ahaMoment_count','wholesession_psd','wholesession_rpsd','wholesession_connectivity','wholesession_ddtf','mapping','legacy_spectral','legacy_connectivity','tfr_paper']
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda task:run_task(stage,task),remaining))
            d.loc[d['mask']==mask,'status']='all_18_claims_recovered_and_all_analysis_entry_points_run'
            d.to_csv(DEST/'all_256_combination_screen.csv',index=False)
            (DEST/'winner.json').write_text(json.dumps(dict(mask=mask,n_old=int(r.n_old),n_new=int(r.n_new),old_files=sorted(selected(mask)),new_files=sorted(set(SESSIONS)-selected(mask)),stage=str(stage),interpretation='Exploratory, selected after testing alternative preprocessing inputs; not confirmatory evidence.'),indent=2))
            break
    (DEST/'search_status.json').write_text(json.dumps(dict(screened_combinations=256,winner=str(winner) if winner else None,candidates_fully_checked=len(all_claims),complete=True),indent=2))

if __name__=='__main__':search()
