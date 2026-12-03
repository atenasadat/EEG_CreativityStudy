"""Prepare and run the existing analyses with both participants excluded."""
from pathlib import Path
import concurrent.futures,hashlib,json,subprocess,sys,time
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
VERSION='excluded_p11_p20_2026-10-21'
STAGE=OUT/VERSION
EXCLUDED={'P11','P20'}

def prepare():
    source=OUT/'updated'
    STAGE.mkdir(exist_ok=True)
    for folder in ['ERP','Whole Session']:
        (STAGE/folder).mkdir(exist_ok=True)
        for p in (source/folder).glob('*.py'):
            (STAGE/folder/p.name).write_text(p.read_text().replace(str(source),str(STAGE)))
    (STAGE/'clean').mkdir(exist_ok=True)
    inputs=[]
    for p in (source/'clean').iterdir():
        if p.name.split('_')[0] in EXCLUDED:continue
        target=STAGE/'clean'/p.name
        if not target.exists():target.symlink_to(p.resolve())
        if p.suffix=='.set':inputs.append(dict(file=p.name,source=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    for name in ['AUTScores.csv','DATScores.csv','creativitycodings.csv','Data/creativitycodings.csv']:
        d=pd.read_csv(ROOT/name)
        pid=d.Pid.astype(str).str.replace(' ','',regex=False)
        d=d[~pid.isin(EXCLUDED)]
        (STAGE/name).parent.mkdir(exist_ok=True)
        d.to_csv(STAGE/name,index=False)
    for name in ['aha_events.json','rejected_segments_by_file.json']:
        d=json.loads((ROOT/name).read_text())
        if isinstance(d,dict):
            d={k:v for k,v in d.items() if k.split('_')[0] not in EXCLUDED}
        else:
            d=[row for row in d if not any(set(Path(v).name.split('_')) & EXCLUDED for v in row.values() if isinstance(v,str))]
        (STAGE/name).write_text(json.dumps(d,indent=2))
    (STAGE/'wallas_analysis').mkdir(exist_ok=True)
    pids={p.name.split('_')[0] for p in (STAGE/'clean').glob('*.set')}
    assert not pids&EXCLUDED and len(pids)==17 and len(inputs)==68
    (STAGE/'input_manifest.json').write_text(json.dumps(dict(excluded=sorted(EXCLUDED),subjects=sorted(pids,key=lambda x:int(x[1:])),n_subjects=len(pids),n_sessions=len(inputs),files=inputs),indent=2))
    print('Prepared 68 sessions / 17 participants; both participants removed from EEG, coding, scores and aha JSON.',flush=True)

TASKS=['erp_tfr_tf_cluster_pre_event','wallas','erp_cluster','erp_condition_comparison',
       'erp_behavior_correlations','ahaMoment_count','relative_psd_analysis',
       'wholesession_psd','wholesession_rpsd','wholesession_connectivity','wholesession_ddtf',
       'mapping','legacy_spectral','legacy_connectivity','tfr_paper']
def run(task):
    start=time.time();print('START',task,flush=True)
    with (STAGE/(task+'.log')).open('w') as f:
        p=subprocess.run([sys.executable,str(OUT/'rerun.py'),VERSION,task],stdout=f,stderr=subprocess.STDOUT)
    print('DONE',task,'exit',p.returncode,'seconds',round(time.time()-start),flush=True)
    if task=='erp_cluster' and p.returncode==0:
        with (STAGE/'scalp19_cluster.log').open('w') as f:
            p=subprocess.run([sys.executable,str(OUT/'scalp_cluster.py'),VERSION],stdout=f,stderr=subprocess.STDOUT)
        print('DONE scalp19_cluster exit',p.returncode,flush=True)
    return task,p.returncode

if __name__=='__main__':
    prepare()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=dict(pool.map(run,TASKS))
    (STAGE/'run_status.json').write_text(json.dumps(results,indent=2))
    sys.exit(int(any(results.values())))
