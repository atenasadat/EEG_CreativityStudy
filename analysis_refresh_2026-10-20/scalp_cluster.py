"""Manuscript's 19-scalp-channel lattice permutation, from cached ERPs."""
import os
os.environ.update(MPLCONFIGDIR='/private/tmp/eeg-refresh-mpl',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from mne.stats import permutation_cluster_1samp_test
out=Path(__file__).resolve().parent
v=sys.argv[1]
d=np.load(out/v/'tables/erp_cluster/no_adjacency.npz')
channels=['P3','C3','F3','Fz','F4','C4','P4','Cz','A1','Fp1','Fp2','T7','P7','O1','O2','F7','F8','A2','P8','T8','Pz']
picks=[i for i,c in enumerate(channels) if c not in ['A1','A2']]
ch=[channels[i] for i in picks]
t,clusters,p,h=permutation_cluster_1samp_test(d['X'][:,:,picks],n_permutations=32768,seed=42,verbose=False)
rows=[]
for i,(cl,pv) in enumerate(zip(clusters,p)):
    ti,ci=cl
    rows.append(dict(cluster_id=i,p=pv,time_start=d['t'][min(ti)],time_end=d['t'][max(ti)],channels=','.join(ch[j] for j in sorted(set(ci)))))
pd.DataFrame(rows).to_csv(out/v/'scalp19_cluster_tests.csv',index=False)
print(pd.DataFrame(rows).sort_values('p').head(),flush=True)
