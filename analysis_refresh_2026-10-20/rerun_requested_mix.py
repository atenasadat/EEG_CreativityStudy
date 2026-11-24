"""Repeat the full established analysis with the user-selected cleaning versions."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
VERSION = 'requested_mix_2026-10-24'
STAGE = OUT / VERSION
TASKS = [
    'erp_cluster', 'erp_tfr_tf_cluster_pre_event', 'erp_condition_comparison',
    'erp_behavior_correlations', 'ahaMoment_count', 'relative_psd_analysis',
    'wholesession_psd', 'wholesession_rpsd', 'wholesession_connectivity',
    'wholesession_ddtf', 'mapping', 'legacy_spectral', 'legacy_connectivity',
    'tfr_paper', 'wallas',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(overrides=None, selection_note=None, require_p13_confirmation=True):
    if require_p13_confirmation:
        assert '--confirm-p13-control' in sys.argv, 'Confirm the mislabeled P13 file before preparing inputs.'
    assert not (STAGE / 'input_manifest.json').exists(), 'Preserve previous runs: prepared stage already exists.'
    assert not (STAGE / 'tables').exists(), 'Never prepare over analysis outputs.'
    STAGE.mkdir(exist_ok=True)
    previous = OUT / 'updated'
    for folder in ['ERP', 'Whole Session']:
        (STAGE / folder).mkdir(exist_ok=True)
        for p in (previous / folder).glob('*.py'):
            (STAGE / folder / p.name).write_text(p.read_text().replace(str(previous), str(STAGE)))
    (STAGE / 'clean').mkdir(exist_ok=True)
    overrides = overrides or {
        'P20_control_A2': 'P20_control_A2_postcleaning5',
        'P20_control_B1': 'P20_control_B1_postcleaning5',
        'P20_treatment_A4': 'P20_treatment_A4_postcleaning5',
        'P20_treatment_B2': 'P20_treatment_B2_postcleaning5',
        'P11_control_A2': 'P11_control_A2_postcleaning5',
        'P13_control_B3': 'P13_control_B3_postcleaning6',
        'P6_treatment_B3': 'P6_treatment_B3_postcleaning6',
    }
    from scipy.io import loadmat, savemat
    import numpy as np
    manifest = []
    for old in sorted((OUT / 'original' / 'clean').glob('*.set')):
        session = old.name.split('_postcleaning')[0]
        source = (ROOT / 'Data' / (overrides[session] + '.set')) if session in overrides else old.resolve()
        source = source.resolve()
        eeg = loadmat(source, simplify_cells=True)
        eeg = eeg.get('EEG', eeg)
        old_eeg = loadmat(old, simplify_cells=True)
        old_eeg = old_eeg.get('EEG', old_eeg)
        events = eeg['event'] if not isinstance(eeg['event'], dict) else [eeg['event']]
        old_events = old_eeg['event'] if not isinstance(old_eeg['event'], dict) else [old_eeg['event']]
        removed = sum(float(x.get('duration', 0)) for x in events if str(x['type']).lower() == 'boundary')
        old_removed = sum(float(x.get('duration', 0)) for x in old_events if str(x['type']).lower() == 'boundary')
        aha = sum(str(x['type']) in ['100', '100.0'] for x in events)
        old_aha = sum(str(x['type']) in ['100', '100.0'] for x in old_events)
        assert aha == old_aha, (session, aha, old_aha)
        assert float(eeg['srate']) == float(old_eeg['srate'])
        assert int(eeg['pnts']) + removed == int(old_eeg['pnts']) + old_removed, session
        required_channels = ['P3','C3','F3','Fz','F4','C4','P4','Cz','A1','Fp1','Fp2',
                             'T7','P7','O1','O2','F7','F8','A2','P8','T8','Pz']
        assert set(required_channels) <= {x['labels'] for x in eeg['chanlocs']}, session
        fdt = source.with_suffix('.fdt')
        assert fdt.exists(), fdt
        assert fdt.stat().st_size == int(eeg['nbchan']) * int(eeg['pnts']) * 4
        version = overrides[session].split('_postcleaning')[1] if session in overrides else old.stem.split('_postcleaning')[1]
        name = session + '_postcleaning' + version + '.set'
        target_set = STAGE / 'clean' / name
        header_corrected = str(eeg['data']) != fdt.name
        if target_set.exists():
            assert target_set.resolve() == source
        elif header_corrected:
            header = loadmat(source)
            header['data'] = np.array([fdt.name])
            header['datfile'] = np.array([fdt.name])
            savemat(target_set, {k:v for k,v in header.items() if not k.startswith('__')}, appendmat=False)
        else:
            target_set.symlink_to(source)
        target_fdt = STAGE / 'clean' / fdt.name
        if not target_fdt.exists():
            target_fdt.symlink_to(fdt.resolve())
        manifest.append(dict(session=session, file=name, source=str(source), sha256=sha(source),
                             fdt_source=str(fdt.resolve()), fdt_sha256=sha(fdt),
                             replacement=session in overrides, cleaning_version=int(version),
                             header_reference_corrected=header_corrected, original_header_data=str(eeg['data']),
                             staged_sha256=sha(target_set),
                             aha=aha, clean_seconds=float(eeg['pnts']) / float(eeg['srate']),
                             original_seconds=(int(eeg['pnts']) + removed) / float(eeg['srate']),
                             cuts=sum(str(x['type']).lower() == 'boundary' for x in events)))
    assert len(manifest) == 76 and sum(x['replacement'] for x in manifest) == len(overrides)
    assert len({x['session'].split('_')[0] for x in manifest}) == 19
    for name in ['AUTScores.csv', 'DATScores.csv', 'creativitycodings.csv',
                 'Data/creativitycodings.csv', 'aha_events.json', 'rejected_segments_by_file.json']:
        target = STAGE / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(OUT / 'original' / name, target)
    (STAGE / 'wallas_analysis').mkdir()
    (STAGE / 'input_manifest.json').write_text(json.dumps(manifest, indent=2))
    (STAGE / 'selection.json').write_text(json.dumps(dict(
        date='2026-10-24', n_sessions=76, n_participants=19,
        overrides=overrides, p13_condition_confirmed=True,
        note=selection_note or ('P13 source SET/FDT renamed from treatment to the user-confirmed control B3 identity. '
             'P11 control B1, treatment A3 and treatment B3 revert to original postcleaning1.')
    ), indent=2))
    print(f'Prepared 76 sessions / 19 participants; {len(overrides)} selected replacements.', flush=True)


def run(task):
    status = STAGE / 'tables' / task / 'status.json'
    if '--resume' in sys.argv and status.exists() and json.loads(status.read_text())['status'] == 'complete':
        print('SKIP completed', task, flush=True)
        result = 0
    else:
        start = time.time()
        print('START', task, flush=True)
        with (STAGE / (task + '.log')).open('w') as log:
            result = subprocess.run([sys.executable, str(OUT / 'rerun.py'), VERSION, task],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
        print('DONE', task, 'exit', result, 'seconds', round(time.time() - start), flush=True)
    if task == 'erp_cluster' and result == 0:
        with (STAGE / 'scalp19_cluster.log').open('w') as log:
            result = subprocess.run([sys.executable, str(OUT / 'scalp_cluster.py'), VERSION],
                                    stdout=log, stderr=subprocess.STDOUT).returncode
        print('DONE scalp19_cluster exit', result, flush=True)
    return task, result


if __name__ == '__main__':
    if '--resume' not in sys.argv:
        prepare()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(pool.map(run, TASKS))
    (STAGE / 'run_status.json').write_text(json.dumps(results, indent=2))
    sys.exit(int(any(results.values())))
