"""Reproduce analyses in isolated original/updated source and data snapshots."""
import os
os.environ.update(MPLBACKEND='Agg', MPLCONFIGDIR='/private/tmp/eeg-refresh-mpl',
                  XDG_CACHE_HOME='/private/tmp/eeg-refresh-cache',
                  OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
import sys, json, runpy, traceback, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'analysis_refresh_2026-10-20'
version, task = sys.argv[1:3]
stage = OUT / version
sys.path[:0] = [str(stage/'ERP'), str(stage/'Whole Session')]
os.chdir(stage)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
mne.set_log_level('ERROR')
np.random.seed(42)
tables = stage/'tables'/task
tables.mkdir(parents=True, exist_ok=True)

def save(name, value):
    name = re.sub(r'[^A-Za-z0-9_.-]', '_', name)
    if isinstance(value, pd.DataFrame):
        value.to_csv(tables/(name+'.csv'), index=True)
    elif isinstance(value, list) and value and isinstance(value[0], dict):
        pd.DataFrame(value).to_csv(tables/(name+'.csv'), index=False)
    elif isinstance(value, list) and value and isinstance(value[0], pd.DataFrame):
        pd.concat(value, ignore_index=True).to_csv(tables/(name+'.csv'), index=False)

def profile(frame, event, result):
    if event != 'return' or not frame.f_code.co_filename.startswith(str(stage)):
        return
    name = frame.f_code.co_name
    if isinstance(result, pd.DataFrame) and any('p' == str(c) or str(c).startswith(('p_', 'q_','cluster_p')) for c in result.columns):
        save(name, result)
    if name in ['main', 'run', 'print_single_correlations', 'run_band_window_wilcoxon',
                'run_cluster51_trial_count_control', 'print_wilcoxon', 'print_count_summary']:
        for key, val in frame.f_locals.items():
            save(name+'__'+key, val)

def notebook(path, indices):
    ns = {'__name__':'__main__', 'display': lambda *args: [print(x) for x in args if isinstance(x, (str,pd.DataFrame))]}
    nb = json.loads((ROOT/path).read_text())
    for i in indices:
        source = ''.join(nb['cells'][i].get('source',[]))
        if nb['cells'][i]['cell_type'] != 'code': continue
        source = source.replace(str(ROOT),str(stage)).replace('/Users/athenasaghi/Desktop/CleanDATA/clean',str(stage/'clean'))
        source = source.replace('/Users/agastyabassi/Library/CloudStorage/OneDrive-SharedLibraries-UniversityofSouthernCalifornia/Athena Saghi - EEG Cleaning/clean',str(stage/'clean'))
        if str(path) == 'eeg_analysis_workbook.ipynb':
            source = source.replace(r'\\d', r'\d').replace(r'\\.', r'\.')
        source = '\n'.join(line for line in source.splitlines() if not line.startswith('%'))
        print(f'CELL {i} START',flush=True)
        if str(path) == 'wallas_analysis/wallas_mapping.ipynb' and i == 36:
            # The notebook refers to this helper without defining it. Match the
            # channel-mean baseline correction used by wholesession_shared.py.
            ns['baseline_offsets_for_pid'] = lambda pid: np.nanmean(ns['load_subject_baseline_raw'](pid)[0].get_data(), axis=1)
        if str(path) == 'wallas_analysis/wallas_mapping.ipynb' and i == 38 and 'segment_action' not in ns:
            ns['segment_action'] = ns['coding_actions'].set_index('coding_row')['action']
        if str(path) == 'wallas_analysis/wallas_mapping.ipynb' and i == 31:
            # No significant parent pathways legitimately means no post-hocs.
            # Keep the empty result schema so the notebook can continue.
            source = source.replace('q1_ddtf_posthoc = pd.DataFrame(rows)',
                "q1_ddtf_posthoc = pd.DataFrame(rows, columns=['feature','step','n_subjects',"
                "'mean_control','mean_treatment','mean_treatment_minus_control','p'])")
        exec(compile(source,str(ROOT/path)+f':cell{i}','exec'), ns)
        for key,val in list(ns.items()):
            if isinstance(val,pd.DataFrame):save(key,val)
        plt.close('all')
        print(f'CELL {i} DONE',flush=True)
    return ns

try:
    if task in ['wallas', 'wallas_alpha']:
        indices = [2,4,6,8,10,12,14,15,17,19,20,21,23,34,38] if task == 'wallas_alpha' else [2,4,6,8,10,12,14,15,17,19,20,21,23,25,26,28,30,31,34,36,38]
        ns = notebook('wallas_analysis/wallas_mapping.ipynb', indices)
        ns['POSTERIOR_ROI'] = ['P7','P3','Pz','P4','P8','O1','O2']
        exec("roi = q2_alpha_pid_diff.assign(roi=q2_alpha_pid_diff[POSTERIOR_ROI].mean(axis=1))\nroi_tests = roi.groupby(['window', 'step']).roi.agg(n='count', p=lambda v: stats.wilcoxon(v).pvalue if len(v) >= 3 else np.nan).dropna()\nroi_tests['p_fdr'] = stats.false_discovery_control(roi_tests.p)",ns)
        save('roi_tests',ns['roi_tests'])
        cell = ''.join(json.loads((ROOT/'wallas_analysis/wallas_mapping.ipynb').read_text())['cells'][42]['source'])
        exec(compile(cell,'wallas:cell42','exec'),ns)
        save('sub_bins',ns['sub_bins'])
        save('sub_clusters',pd.DataFrame(ns['sub_clusters'],columns=['window','sub_window','min_n','mean_ai_minus_no_ai','cluster_p']))
    elif task == 'mapping':
        notebook('eeg_analysis_workbook.ipynb',range(7))
    elif task == 'legacy_spectral':
        ns = notebook('Whole Session/session_analysis.ipynb',[2,4,6,7,9,11,13,17,20,22,24,25])
        from scipy import stats
        rows=[]
        for family, c, t, labels in [('asymmetry',ns['asym_ctrl'],ns['asym_trt'],[f'{r}-{l}' for r,l in ns['ASYM_PAIRS']]),
                                     ('timecourse',ns['tc_ctrl'],ns['tc_trt'],['early','middle','late'])]:
            for label in labels:
                w=c.groupby('subject')[label].mean().to_frame('c').join(t.groupby('subject')[label].mean().to_frame('t')).dropna()
                test=stats.ttest_rel(w.c,w.t)
                rows.append(dict(family=family,label=label,n=len(w),t=test.statistic,p=test.pvalue))
        save('asymmetry_timecourse_tests',rows)
    elif task == 'legacy_connectivity':
        ns=notebook('Whole Session/connectivity_analysis.ipynb',[2,4,6,8,10,12,14,22,26])
        from scipy import stats
        from mne.stats import fdr_correction
        rows=[]
        for band,arr in ns['subj_diffs'].items():
            arr=np.asarray(arr); ch=ns['common_chs']; br=[]
            for i in range(len(ch)):
                for j in range(i+1,len(ch)):
                    r=stats.ttest_1samp(arr[:,i,j],0)
                    br.append(dict(band=band,pair=ch[i]+'-'+ch[j],n=len(arr),t=r.statistic,p=r.pvalue))
            q=fdr_correction(np.array([r['p'] for r in br]))[1]
            for r,p in zip(br,q):r['p_fdr']=p
            rows.extend(br)
        save('all_edge_tests',rows)
    elif task == 'tfr_paper':
        import erp_tfr_tf_cluster_pre_event as mod
        mod.EPOCH_WINDOW=(-5.,5.)
        mod.BASELINE_WINDOW=(-.2,0.)
        mod.ROI_BAND_WINDOWS=[row for row in mod.ROI_BAND_WINDOWS if row[2] in ['Post_0_4','Post_0_1']]
        sys.setprofile(profile)
        sys.argv=['tfr_paper']
        mod.main()
        sys.setprofile(None)
    elif task == 'erp_cluster':
        import utils
        c,t = utils.get_files_with_event_100(str(stage/'clean'))
        for adjacency in [False,True]:
            r=utils.run_cluster_permutation_test(c,t,utils.get_subject_erp,utils.standard_chans,
                n_permutations=32768,plot_topomap=False,use_adjacency=adjacency)
            channels=[ch for ch in utils.standard_chans if ch not in ['A1','A2']] if adjacency else utils.standard_chans
            rows=[]
            for i,(cl,p) in enumerate(zip(r['clusters'],r['cluster_p_values'])):
                ti,ci = np.where(cl) if isinstance(cl,np.ndarray) and cl.dtype==bool else cl
                rows.append(dict(cluster_id=i,p=float(p),time_start=float(r['times_vector'][np.min(ti)]),time_end=float(r['times_vector'][np.max(ti)]),channels=','.join(channels[j] for j in sorted(set(ci)))))
            save('adjacency' if adjacency else 'no_adjacency',rows)
            np.savez_compressed(tables/('adjacency.npz' if adjacency else 'no_adjacency.npz'),X=r['X'],t=r['times_vector'],p=r['cluster_p_values'])
    else:
        file, *args = task.split(':')
        paths={p.stem:p for folder in ['ERP','Whole Session'] for p in (stage/folder).glob('*.py')}
        sys.argv=[str(paths[file])]+args
        sys.setprofile(profile)
        runpy.run_path(str(paths[file]),run_name='__main__')
        sys.setprofile(None)
    (tables/'status.json').write_text(json.dumps({'status':'complete','version':version,'task':task}))
except Exception:
    sys.setprofile(None)
    (tables/'status.json').write_text(json.dumps({'status':'failed','traceback':traceback.format_exc()}))
    traceback.print_exc()
    sys.exit(1)
