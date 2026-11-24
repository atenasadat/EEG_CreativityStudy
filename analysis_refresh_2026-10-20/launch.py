import concurrent.futures, subprocess, sys, time
from pathlib import Path
OUT=Path(__file__).resolve().parent
TASKS=['erp_cluster','erp_condition_comparison','erp_behavior_correlations',
       'erp_tfr_tf_cluster_pre_event','ahaMoment_count','relative_psd_analysis',
       'wholesession_psd','wholesession_rpsd','wholesession_connectivity',
       'wholesession_ddtf','mapping','wallas']
def run(job):
    version,task=job
    log=OUT/version/(task+'.log')
    start=time.time()
    print('START',version,task,flush=True)
    with log.open('w') as f:
        p=subprocess.run([sys.executable,str(OUT/'rerun.py'),version,task],stdout=f,stderr=subprocess.STDOUT)
    print('DONE',version,task,'exit',p.returncode,'seconds',round(time.time()-start),flush=True)
    return p.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    selected = TASKS[:-1] if '--skip-wallas' in sys.argv else TASKS
    list(pool.map(run,[(v,t) for t in selected for v in ['original','updated']]))
