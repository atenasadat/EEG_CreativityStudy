"""Supplementary figure: power after insight, parietal theta (0 to 4 s) and frontal alpha (0 to 1 s), mean +- SEM.

Usage: python figS_tfr_power_profiles.py TFR_NPZ OUT_DIR      (input: see README.md)"""
import sys, os, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import paper_colors as pc
pc.apply('DejaVu Sans')
plt.rcParams.update({'font.size': 6.5, 'axes.labelsize': 6.5, 'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
                     'legend.fontsize': 6, 'axes.spines.top': True, 'axes.spines.right': True, 'savefig.bbox': 'tight'})
d = np.load(sys.argv[1]); OUT = sys.argv[2]
t, f = d['times'], d['freqs']; N = len(d['pids'])

def prof(r, tag, fb, tw):
    x = d[f'{r}_{tag}']; wt = (t >= tw[0]) & (t <= tw[1]); bi = (f >= fb[0]) & (f <= fb[1])
    return x[:, :, wt].mean(2), x[:, bi][:, :, wt].mean(1), t[wt]
def band(ax, x, y, col, tint, lab):
    m = y.mean(0); se = y.std(0, ddof=1) / np.sqrt(len(y))
    ax.fill_between(x, m - se, m + se, color=col, alpha=0.2, lw=0); ax.plot(x, m, color=col, lw=1.2, label=lab)
fig, axs = plt.subplots(2, 2, figsize=(4.13, 2.5))
for i, (r, fb, tw, title) in enumerate([('parietal', (4, 8), (0, 4), 'Parietal theta'), ('frontal', (8, 13), (0, 1), 'Frontal alpha')]):
    for tag, col, tint, lab in [('U', pc.UNASSISTED, pc.UNASSISTED_TINT, 'Unassisted'), ('L', pc.LLM, pc.LLM_TINT, 'LLM-assisted')]:
        pf, pt, _ = prof(r, tag, fb, tw)
        band(axs[i, 0], f, pf, col, tint, lab)
        x = d[f'{r}_{tag}']; bi = (f >= fb[0]) & (f <= fb[1]); w4 = (t >= 0) & (t <= 4)
        band(axs[i, 1], t[w4], x[:, bi][:, :, w4].mean(1), col, tint, lab)
    for fv in fb: axs[i, 0].axvline(fv, color=pc.MUTED, lw=0.7, ls='--')
    if r == 'frontal': axs[i, 1].axvline(1.0, color=pc.MUTED, lw=0.7, ls='--')
    axs[i, 0].set_xlim(0, 51.5); axs[i, 1].set_xlim(0, 4)
    axs[i, 0].set_xlabel('Frequency (Hz)'); axs[i, 1].set_xlabel('Time (s)')
    for a in axs[i]: a.set_ylabel("Power (dB)")
    axs[i, 0].set_title(title, loc='left', fontsize=7)
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
fig.tight_layout(h_pad=0.9, w_pad=0.8, rect=(0, 0, 1, 0.95))
for e in ('png', 'pdf'): fig.savefig(f'{OUT}/tfr_power_profiles.{e}', dpi=300)
