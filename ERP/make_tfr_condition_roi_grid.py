"""Reconstruction of ERP/timefreq_plots/TFR_condition_ROI_grid.png (paper Fig. ROI_TFR).

The original generating code was never committed (PNGs are gitignored). Found by trial against
the image: the colour scale (+-0.46) and the steady ~11 Hz trough only appear when task power is
expressed RELATIVE TO EACH PERSON'S RESTING-STATE SPECTRUM, not to a pre-event window.

  epochs      : trigger 100, -5..+5 s, no baseline subtraction, 19 scalp channels
  per person  : Morlet TFR (1..49 Hz, 1 Hz steps, n_cycles = f/2, decim 3) averaged over that
                person's epochs in a condition (tasks merged)
  reference   : same TFR on the person's resting file (CLEAN_BASELINES/ICA, 2-s epochs),
                averaged over epochs and time -> one log10 power per channel x frequency
  value       : log10(task power) - log10(resting power), ROI-averaged, then mean over people
                who have a resting file and aha epochs in BOTH conditions (N = 14)
  colour      : RdBu_r, symmetric, limit = 98th percentile of |value| over all panels
  layout      : rows Unassisted / LLM-assisted, columns Frontal Central Parietal Occipital Temporal
  boxes       : magenta = tested windows (frontal alpha 8-13 Hz, 0-1 s; parietal theta 4-8 Hz, 0-4 s)

NOTE: this contradicts Paper/main.tex, which says the TFR is in dB relative to -2.5..-2.0 s.
The values are log10 ratios (labelled "dB" in the figure), not 10*log10.

Run:  python make_tfr_condition_roi_grid.py [--recompute] [--out PATH]
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from erp_shared import load_aha_epochs_from_files, load_resting_baseline_epochs  # noqa: E402
from utils import get_files_with_event_100  # noqa: E402

BASE_PATH = "/Users/athenasaghi/Desktop/CleanDATA/clean/"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "timefreq_plots")
CACHE = os.path.join(OUT_DIR, "tfr_condition_roi_grid_cache.npz")
DEFAULT_OUT = os.path.join(OUT_DIR, "TFR_condition_ROI_grid_reproduced.png")

TRIGGER = "100"
FREQS_RANGE = (1.0, 50.0, 1.0)
CHANNELS = ["P3", "C3", "F3", "Fz", "F4", "C4", "P4", "Cz", "Fp1", "Fp2",
            "T7", "P7", "O1", "O2", "F7", "F8", "P8", "T8", "Pz"]
ROIS = {
    "Frontal": ["Fp1", "Fp2", "F3", "Fz", "F4", "F7", "F8"],
    "Central": ["C3", "Cz", "C4"],
    "Parietal": ["P3", "Pz", "P4", "P7", "P8"],
    "Occipital": ["O1", "O2"],
    "Temporal": ["T7", "T8"],
}
# (roi, fmin, fmax, tmin, tmax) -- the paper's tested windows
BOXES = {
    "Frontal": (8, 13, 0.0, 1.0),
    "Parietal": (4, 8, 0.0, 4.0),
}
CONDITIONS = [("Unassisted", "control"), ("LLM-assisted", "treatment")]


def tfr_power(epochs, freqs):
    return epochs.compute_tfr(method="morlet", freqs=freqs, n_cycles=freqs / 2.0,
                              return_itc=False, average=True, decim=3)


def compute():
    mne.set_log_level("ERROR")
    freqs = np.arange(*FREQS_RANGE)
    control_files, treatment_files = get_files_with_event_100(BASE_PATH)
    pid = lambda f: f.split("_")[0]  # noqa: E731
    per_person = {"control": [], "treatment": []}
    times = None
    for p in sorted({pid(f) for f in control_files + treatment_files}):
        rest_ep, _ = load_resting_baseline_epochs(p, channels=CHANNELS, epoch_duration=2.0)
        if rest_ep is None or not len(rest_ep):
            print(f"skip {p}: no resting file")
            continue
        rt = rest_ep.compute_tfr(method="morlet", freqs=freqs, n_cycles=freqs / 2.0,
                                 return_itc=False, average=False, decim=3)
        rest = np.log10(np.maximum(rt.data.mean(axis=(0, 3)), 1e-30))  # channel x freq
        rest = {ch: rest[i] for i, ch in enumerate(rt.ch_names)}
        got = {}
        for cond, files in (("control", control_files), ("treatment", treatment_files)):
            mine = [f for f in files if pid(f) == p]
            if not mine:
                break
            ep = load_aha_epochs_from_files(mine, tmin=-5, tmax=5, baseline=None)
            tfr = tfr_power(ep, freqs)
            lp = np.log10(np.maximum(tfr.data, 1e-30)) - np.stack([rest[c] for c in tfr.ch_names])[:, :, None]
            got[cond] = {roi: lp[[tfr.ch_names.index(c) for c in chans]].mean(axis=0)
                         for roi, chans in ROIS.items()}
            times = tfr.times
        if len(got) == 2:
            for cond in got:
                per_person[cond].append(got[cond])
    print({k: len(v) for k, v in per_person.items()}, "people")
    data = {f"{cond}__{roi}": np.mean([pp[roi] for pp in per_person[cond]], axis=0)
            for cond in per_person for roi in ROIS}
    data["times"], data["freqs"] = times, freqs
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(CACHE, **data)
    return data


def draw(data, out_path):
    times, freqs = data["times"], data["freqs"]
    vmax = max(
        np.percentile(np.abs(data[f"{cond}__{roi}"]), 98)
        for _, cond in CONDITIONS for roi in ROIS
    )
    fig, axes = plt.subplots(2, len(ROIS), figsize=(16, 6))
    fig.subplots_adjust(left=0.05, right=0.88, top=0.95, bottom=0.10, wspace=0.12, hspace=0.30)
    im = None
    for r, (cond_label, cond) in enumerate(CONDITIONS):
        for c, roi in enumerate(ROIS):
            ax = axes[r, c]
            im = ax.imshow(
                data[f"{cond}__{roi}"], origin="lower", aspect="auto", cmap="RdBu_r",
                vmin=-vmax, vmax=vmax, interpolation="bilinear",
                extent=[times[0], times[-1], freqs[0], freqs[-1]],
            )
            if roi in BOXES:
                f0, f1, t0, t1 = BOXES[roi]
                ax.add_patch(Rectangle((t0, f0), t1 - t0, f1 - f0, fill=False,
                                       edgecolor="magenta", linewidth=3))
            ax.set_xlim(times[0], times[-1])
            ax.set_xlabel("Time (s)", fontsize=13)
            if r == 0:
                ax.set_title(roi, fontsize=14)
            if c == 0:
                ax.set_ylabel(f"{cond_label}\nFrequency (Hz)", fontsize=13)
    cax = fig.add_axes([0.93, 0.10, 0.012, 0.82])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Power (dB)", fontsize=11)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"saved={out_path}  vmax={vmax:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    if os.path.exists(CACHE) and not args.recompute:
        data = dict(np.load(CACHE))
    else:
        data = compute()
    draw(data, args.out)


if __name__ == "__main__":
    main()
