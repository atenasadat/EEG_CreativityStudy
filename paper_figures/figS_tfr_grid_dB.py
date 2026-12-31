"""Supplementary figure: time-frequency maps after insight, drawn from ERP/timefreq_plots/tfr_condition_roi_grid_cache.npz
(made by ERP/make_tfr_condition_roi_grid.py). The cache holds log10(task / rest). The paper shows it in dB (x 10).

Usage: python figS_tfr_grid_dB.py CACHE_NPZ OUT_DIR"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

cache, outdir = sys.argv[1], sys.argv[2]
d = dict(np.load(cache, allow_pickle=False))
ROIS = ["Frontal", "Central", "Parietal", "Occipital", "Temporal"]
BOXES = {"Frontal": (8, 13, 0.0, 1.0), "Parietal": (4, 8, 0.0, 4.0)}
CONDS = [("Unassisted", "control"), ("LLM-assisted", "treatment")]
times, freqs = d["times"], d["freqs"]

allv = np.concatenate([d[f"{c}__{r}"].ravel() for _, c in CONDS for r in ROIS])
print("log10 range", allv.min().round(3), allv.max().round(3), "median", np.median(allv).round(3))
print("shape", d["control__Frontal"].shape, "times", times[0], times[-1], "freqs", freqs[0], freqs[-1])


def draw(scale, label, out):
    vmax = max(np.percentile(np.abs(scale * d[f"{c}__{r}"]), 98) for _, c in CONDS for r in ROIS)
    fig, axes = plt.subplots(2, len(ROIS), figsize=(16, 6))
    fig.subplots_adjust(left=0.05, right=0.88, top=0.95, bottom=0.10, wspace=0.12, hspace=0.30)
    for i, (lab, c) in enumerate(CONDS):
        for j, r in enumerate(ROIS):
            ax = axes[i, j]
            im = ax.imshow(scale * d[f"{c}__{r}"], origin="lower", aspect="auto", cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax, interpolation="bilinear",
                           extent=[times[0], times[-1], freqs[0], freqs[-1]])
            if r in BOXES:
                f0, f1, t0, t1 = BOXES[r]
                ax.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False, edgecolor="magenta", linewidth=3))
            ax.set_xlabel("Time (s)", fontsize=13)
            if i == 0:
                ax.set_title(r, fontsize=14)
            if j == 0:
                ax.set_ylabel(f"{lab}\nFrequency (Hz)", fontsize=13)
    cax = fig.add_axes([0.93, 0.10, 0.012, 0.82])
    fig.colorbar(im, cax=cax).set_label(label, fontsize=11)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", out, "vmax", round(vmax, 3))


draw(10.0, "Power relative to rest (dB)", f"{outdir}/TFR_condition_ROI_grid_dB.png")
