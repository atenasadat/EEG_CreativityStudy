"""Compare postcleaning1 and postcleaning5 rejection intervals on the raw clock."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from scipy.io import loadmat

OUT=Path(__file__).resolve().parent
DEST=OUT/'segment_comparison_2026-10-21'
DEST.mkdir(exist_ok=True)
manifest=json.loads((OUT/'input_manifest.json').read_text())
expected={(r['version'],r['session']):r['sha256'] for r in manifest}

def intervals(path):
    e=loadmat(path,simplify_cells=True);e=e.get('EEG',e)
    sf=float(e['srate']);events=e.get('event',[])
    if isinstance(events,dict):events=[events]
    boundaries=sorted([x for x in events if str(x['type']).lower()=='boundary'],key=lambda x:float(x['latency']))
    removed=0;cuts=[]
    for b in boundaries:
        # EEGLAB boundary n+.5 denotes a cut after n retained samples.
        edge=float(b['latency'])-.5;duration=float(b.get('duration',0))
        assert np.isfinite(edge) and np.isfinite(duration) and duration>0,(path,b)
        assert abs(edge-round(edge))<1e-5 and abs(duration-round(duration))<1e-5,(path,b)
        start=int(round(edge))+removed;end=start+int(round(duration))
        cuts.append((start,end));removed+=int(round(duration))
    raw_samples=int(e['pnts'])+removed
    assert all(0<=a<b<=raw_samples for a,b in cuts),(path,cuts,raw_samples)
    return cuts,sf,raw_samples

def merge(items):
    result=[]
    for a,b in sorted(items):
        if result and a<=result[-1][1]:result[-1]=(result[-1][0],max(result[-1][1],b))
        else:result.append((a,b))
    return result

def subtract(a,b):
    result=[]
    for start,end in a:
        pos=start
        for lo,hi in b:
            if hi<=pos:continue
            if lo>=end:break
            if lo>pos:result.append((pos,min(lo,end)))
            pos=max(pos,hi)
            if pos>=end:break
        if pos<end:result.append((pos,end))
    return merge(result)

summary=[];detail=[];changes=[]
for new in sorted((OUT/'updated/clean').glob('*.set')):
    session=new.name.split('_postcleaning')[0]
    if not session.startswith(('P11_','P20_')):continue
    old=next((OUT/'original/clean').glob(session+'_postcleaning*.set'))
    for version,path in [('original',old),('updated',new)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[version,session],('Input changed since original comparison',path)
    old_c,sf,n=intervals(old);new_c,sf2,n2=intervals(new)
    assert sf==sf2 and n==n2,(session,sf,sf2,n,n2)
    old_m,new_m=merge(old_c),merge(new_c)
    identical=set(old_c)&set(new_c)
    newly_removed=subtract(new_m,old_m);restored=subtract(old_m,new_m)
    old_dur=sum(b-a for a,b in old_m)/sf;new_dur=sum(b-a for a,b in new_m)/sf
    removed_dur=sum(b-a for a,b in newly_removed)/sf;restored_dur=sum(b-a for a,b in restored)/sf
    assert np.isclose(new_dur-old_dur,removed_dur-restored_dur,atol=1e-10)
    row=dict(session=session,prior_file=old.name,new_file=new.name,
        prior_boundary_segments=len(old_c),new_boundary_segments=len(new_c),exactly_identical_segments=len(identical),
        new_segments_not_identical=len(new_c)-len(identical),prior_segments_not_identical=len(old_c)-len(identical),
        prior_merged_intervals=len(old_m),new_merged_intervals=len(new_m),
        newly_removed_intervals=len(newly_removed),restored_intervals=len(restored),
        newly_removed_seconds=removed_dur,restored_seconds=restored_dur,
        net_additional_removed_seconds=removed_dur-restored_dur,
        prior_total_removed_seconds=old_dur,new_total_removed_seconds=new_dur,original_duration_seconds=n/sf)
    summary.append(row)
    for version,items,other in [('prior',old_c,new_c),('postcleaning5',new_c,old_c)]:
        other=set(other)
        for i,(a,b) in enumerate(items,1):
            detail.append(dict(session=session,version=version,segment=i,start_raw_sample=a,end_raw_sample_exclusive=b,
                start_raw_seconds=a/sf,end_raw_seconds=b/sf,duration_seconds=(b-a)/sf,exact_match_in_other_version=(a,b) in other))
    for kind,items in [('newly_removed',newly_removed),('restored',restored)]:
        for i,(a,b) in enumerate(items,1):
            changes.append(dict(session=session,change=kind,interval=i,start_raw_sample=a,end_raw_sample_exclusive=b,
                start_raw_seconds=a/sf,end_raw_seconds=b/sf,duration_seconds=(b-a)/sf))

s=pd.DataFrame(summary);s.to_csv(DEST/'segment_comparison.csv',index=False)
pd.DataFrame(detail).to_csv(DEST/'all_rejected_segments.csv',index=False)
pd.DataFrame(changes).to_csv(DEST/'changed_time_intervals.csv',index=False)
(DEST/'METHOD.md').write_text('''Compared the eight P11/P20 postcleaning5 files against the postcleaning1 versions used in the original analysis. Postcleaning6 is excluded. Header hashes match the preceding analysis snapshot.

Segments mean removed/rejected EEG time intervals, not ICA components or analysis epochs. EEGLAB boundary latency n+.5 marks the cut after n retained samples. Cumulative durations of earlier cuts are added to recover the original sample clock. Intervals are half-open [start,end). All files use 300 Hz and have equal reconstructed original durations across versions.

Exactly identical segments have both original-clock endpoints identical to the sample. New segments not identical include newly rejected cuts and cuts with moved, split, or extended boundaries. Prior segments not identical can have been restored or replaced by a differently bounded cut. These counts do not imply that all samples inside those segments differ.

To quantify actual changed time, overlapping/adjacent rejections are merged and interval-set differences are computed. Newly removed = rejected in postcleaning5 but retained previously; restored = retained in postcleaning5 but rejected previously. An extended prior cut may count as a different boundary segment but only its added portion counts as newly removed time. These comparisons do not assess signal-amplitude changes from ICA, interpolation, or filtering.

segment_comparison.csv: per-file counts and durations. all_rejected_segments.csv: every cut and its exact-match flag. changed_time_intervals.csv: the precise newly removed/restored time intervals on the original recording clock.
''')
print(s[['session','prior_boundary_segments','new_boundary_segments','exactly_identical_segments','new_segments_not_identical','prior_segments_not_identical','newly_removed_intervals','restored_intervals','newly_removed_seconds','restored_seconds']].to_string(index=False))
