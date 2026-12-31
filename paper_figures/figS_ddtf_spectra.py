"""Supplementary figure: dDTF from 1 to 50 Hz for the six pathways, mean +- SEM over participants. Stages are matched per
participant (a stage is used only if the participant has it in both conditions).

Usage: python figS_ddtf_spectra.py CELL_SPECTRA_NPZ OUT.pdf      (input: see README.md)"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

D = np.load(sys.argv[1], allow_pickle=True)
OUT = sys.argv[2]
F = D['freqs']
keys = [tuple(k) for k in D['keys']]
BLUE, ORANGE, INK, MUTED, GRID = '#2A4180', '#E64B35', '#222222', '#6b6b6b', '#e4e4e2'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.8, 'figure.facecolor': 'white', 'axes.facecolor': 'white', 'pdf.fonttype': 42})


def matched(arr):
    idx = {k: i for i, k in enumerate(keys)}
    pids = sorted({k[0] for k in keys}, key=lambda p: int(str(p).lstrip('P')))
    a_, b_ = [], []
    for p in pids:
        steps = [k[2] for k in keys if k[0] == p and k[1] == 'control' and (p, 'treatment', k[2]) in idx]
        if not steps:
            continue
        a_.append(np.stack([arr[idx[(p, 'control', s)]] for s in steps]).mean(0))
        b_.append(np.stack([arr[idx[(p, 'treatment', s)]] for s in steps]).mean(0))
    return np.array(a_), np.array(b_)


paths = list(D['paths'])
order = ['Parietal->Occipital', 'Occipital->Parietal', 'Occipital->Frontal', 'Parietal->Frontal', 'Frontal->Parietal',
         'Frontal->Occipital']
a, b = matched(D['ddtf'])
print('N =', len(a))
fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True)
for ax, pth in zip(axes.ravel(), order):
    k = paths.index(pth)
    for arr, col, lab in [(a[:, :, k], BLUE, 'Unassisted'), (b[:, :, k], ORANGE, 'LLM-assisted')]:
        m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
        ax.fill_between(F, m - se, m + se, color=col, alpha=.18, lw=0)
        ax.plot(F, m, color=col, lw=2, label=lab)
    for f in (4, 8, 13, 30):
        ax.axvline(f, color=GRID, lw=.8, zorder=0)
    ax.set_title(pth.replace('->', ' → '), fontsize=10, color=INK, loc='left')
    ax.set_xlim(1, F[-1])
    ax.set_xticks([4, 8, 13, 30, 50])
    if ax in axes[:, 0]:
        ax.set_ylabel('dDTF')
for ax in axes[1]:
    ax.set_xlabel('Frequency (Hz)')
axes[0, 0].legend(frameon=False, loc='upper right')
fig.tight_layout()
fig.savefig(OUT)
print('saved', OUT)
