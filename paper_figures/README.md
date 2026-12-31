# Figures of the paper

Scripts for the figures in the current draft. New files only: nothing else in this repo was changed.

| Figure | File in Overleaf | Script |
|---|---|---|
| Fig. 1, study design | `fig1_story.pdf` | `fig1_study_design.py` |
| Fig. 2, behavior | `fig_behaviour_aha_time.png` | `fig2_behaviour.py`, then `fig2_large_text.py` |
| Fig. 3, directed connectivity | `q1_ddtf_brain_networks.pdf` | `../wallas_analysis/wallas_mapping.ipynb` |
| Fig. 4, ERP | `fig1_erp_cluster_participant_level.png` | `../robustness_checks/04_fig_erp.py` with `TMAX=0` and `ROI_CH=F3,T7,C3,Cz,C4,P7,P3,Pz` |
| Fig. 5, random moments | `fig_noninsight_control.png` | `../robustness_checks/08_fig_noninsight.py` with the same settings, then `fig5_large_text.py` |
| Supp., relative power | `relative_psd_bands_topomap_violin.png` | `../ERP/relative_psd_analysis.py` |
| Supp., power before insight | `fig_pre_aha_power.png` | `../robustness_checks/v8_fig_pre_aha_power.py` |
| Supp., connectivity arrows | `fig_ddtf_wallas_schematic.png` | `../robustness_checks/v8_ddtf_schematic.py` |
| Supp., dDTF spectra | `fig_ddtf_spectra.pdf` | `figS_ddtf_spectra.py` |
| Supp., time-frequency maps | `TFR_condition_ROI_grid_dB.png` | `figS_tfr_grid_dB.py` |
| Supp., power after insight | `tfr_power_profiles.pdf` | `figS_tfr_power_profiles.py` |

The scripts in this folder were run again on 2026-12-31 and gave the same images as the paper. The scripts in the other folders were not rerun, and the paper versions of Figs. 4 and 5 use slightly different colors (`paper_colors.py`).

## Inputs

Participant data are not in this repo. Each script lists its inputs at the top.

| Input | Content |
|---|---|
| `SEGMENTS_CSV`, `WINDOW_LABELS_CSV`, `AHA_EPOCHS_PKL`, `SETUP_PHOTO` | Coded segments, action labels, aha times, and the setup photo (Fig. 1) |
| `EEG_DATA` | Folder with the cleaned `.set`/`.fdt` files (Fig. 1) |
| `BEHAV_DIR` | Outputs of `../robustness_checks/02_counts_time.py` (Fig. 2) |
| `ACTION_SHARES_DIR` | Time share per action and participant, and its tests (Fig. 2) |
| `CELL_SPECTRA_NPZ` | Mean dDTF spectrum per participant, condition, and stage |
| `TFR_NPZ` | Power per participant, condition, and region |

`../ERP/timefreq_plots/tfr_condition_roi_grid_cache.npz` is already in the repo.

Python 3.12, matplotlib 3.11.2, numpy, pandas, mne, Pillow, PyMuPDF. Fig. 1 uses the Lato font (set `LATO_DIR`). The `*_large_text.py` scripts use Nimbus Roman (URW base35).
