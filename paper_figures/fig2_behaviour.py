"""Fig. 2 of the paper (behavior): (A) aha counts, (B) time on task, (C) share of time editing and reading, (D) time budget.
The insight rate per unit of time is tested with the Poisson model in the text, so it has no panel here.

Usage: python fig2_behaviour.py OUT_PREFIX      (writes OUT_PREFIX.png and .pdf, then run fig2_large_text.py on the png)
Inputs (environment variables, see README.md):
  BEHAV_DIR          folder with the 02_*.csv / .json outputs of robustness_checks/02_counts_time.py
  ACTION_SHARES_DIR  folder with action_shares_per_person_fixed.csv and f1_results.json"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
B, A = os.environ['BEHAV_DIR'], os.environ['ACTION_SHARES_DIR']
OUTP = sys.argv[1]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
                     'mathtext.fontset': 'stix', 'font.size': 10, 'pdf.fonttype': 42})
CU, CL = '#2A4180', '#E64B35'
rng = np.random.default_rng(0)
cnt = pd.read_csv(f'{B}/02_aha_counts_per_participant.csv', index_col=0)
tim = pd.read_csv(f'{B}/02_time_on_task_per_participant.csv', index_col=0).loc[cnt.index]
S = json.load(open(f'{B}/02_counts_time_summary.json'))
w_cnt = S['wilcoxon_counts_all19']['wilcox|two-sided|auto|corr=False']
w_min = S['wilcoxon_minutes_orig_all19']
sh = pd.read_csv(f'{A}/action_shares_per_person_fixed.csv')
F1 = json.load(open(f'{A}/f1_results.json'))['action_share']
shU = sh[sh.condition == 'control'].set_index('Pid').loc[cnt.index]
shL = sh[sh.condition == 'treatment'].set_index('Pid').loc[cnt.index]
in15 = cnt.in_N15.values.astype(bool)


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def bracket(ax, x0, x1, y, h, p, label=None):
    ax.plot([x0, x0, x1, x1], [y, y + h, y + h, y], color='k', lw=0.9, clip_on=False)
    s = stars(p)
    ax.text((x0 + x1) / 2, y + h * 1.3, s if label is None else label, ha='center', va='bottom',
            fontsize=12 if s != 'n.s.' else 9.5)


def pair(ax, xu, xl, u, l, integer, box=True):
    n = len(u)
    jit = rng.uniform(-0.06, 0.06, n) if integer else np.zeros(n)
    for i in range(n):
        ax.plot([xu + jit[i], xl + jit[i]], [u[i], l[i]], color='0.6', lw=0.7,
                ls='-' if in15[i] else (0, (3, 2)), zorder=2)
    ax.scatter(xu + jit, u, s=18, color=CU, edgecolor='white', lw=0.5, zorder=3)
    ax.scatter(xl + jit, l, s=18, color=CL, marker='s', edgecolor='white', lw=0.5, zorder=3)
    if box:
        bp = ax.boxplot([u, l], positions=[xu - 0.3, xl + 0.3], widths=0.16, patch_artist=True, showfliers=False,
                        medianprops=dict(color='k', lw=1.1), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
        for patch, col in zip(bp['boxes'], [CU, CL]):
            patch.set_facecolor(col); patch.set_alpha(0.35); patch.set_edgecolor(col)
        for xp, v in [(xu - 0.3, u), (xl + 0.3, l)]:
            ax.scatter([xp], [np.mean(v)], marker='D', s=28, color='white', edgecolor='k', lw=0.9, zorder=4)


def style(ax, ylabel):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color='0.92', lw=0.6); ax.set_axisbelow(True); ax.set_ylabel(ylabel)


fig = plt.figure(figsize=(12.0, 6.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.35], height_ratios=[1, 0.30], hspace=1.05)
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
axD = fig.add_subplot(gs[1, :])
ax = axs[0]
pair(ax, 0, 1, cnt.control.values, cnt.treatment.values, True)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Unassisted', 'LLM-assisted']); ax.set_xlim(-0.6, 1.6)
style(ax, 'Confirmed aha moments per participant'); ax.set_ylim(-0.8, 16.5)
bracket(ax, 0, 1, 14.0, 0.5, w_cnt[1])
ax = axs[1]
pair(ax, 0, 1, tim.control_min_orig.values, tim.treatment_min_orig.values, False)
ax.set_xticks([0, 1]); ax.set_xticklabels(['Unassisted', 'LLM-assisted']); ax.set_xlim(-0.6, 1.6)
style(ax, 'Time on task per participant (min, 2 tasks)'); ax.set_ylim(10, 68)
bracket(ax, 0, 1, 62.0, 1.2, w_min['p'])
ax = axs[2]
for k, (key, lab) in enumerate([('edit', 'Edit code'), ('read', 'Read')]):
    x0 = k * 2.3
    pair(ax, x0, x0 + 1, shU[key].values * 100, shL[key].values * 100, False, box=False)
    for xp, v, col in [(x0, shU[key].values * 100, CU), (x0 + 1, shL[key].values * 100, CL)]:
        ax.plot([xp - 0.22, xp + 0.22], [v.mean()] * 2, color=col, lw=2.2, zorder=4)
    top = max((shU[key] * 100).max(), (shL[key] * 100).max())
    bracket(ax, x0, x0 + 1, top + 4, 2.5, F1[key]['q6'])
    ax.text(x0 + 0.5, -14, lab, ha='center', va='top', fontsize=10.5)
ax.set_xticks([0, 1, 2.3, 3.3]); ax.set_xticklabels(['Unassisted', 'LLM-assisted', 'Unassisted', 'LLM-assisted'], fontsize=8.5)
ax.set_xlim(-0.5, 3.8); ax.set_ylim(0, 112)
style(ax, 'Share of coded task time (%)')
for ax, lab, ttl in zip(axs, 'ABC', ['Insights', 'Time on task', 'Time use']):
    ax.text(-0.17, 1.04, lab, transform=ax.transAxes, fontsize=15, fontweight='bold')
    ax.text(0.5, 1.04, ttl, transform=ax.transAxes, fontsize=12, ha='center')
# ---- D: full time budget, 0 to 100% per condition (means over 19 participants)
SEG = [('edit', 'Edit code', '#1b6f6a'), ('read', 'Read', '#7cc4bb'), ('ideate', 'Ideate', '#e9c46a'),
       ('AI', 'Prompt or accept Copilot', '#8e6bb0'), ('autocomplete', 'Edit with Copilot help', '#c9b6de'),
       ('execute', 'Run code', '#9aa3ad'), ('other', 'Other or uncoded', '#d9dde1')]
for yi, (cond, lab) in enumerate([('control', 'Unassisted'), ('treatment', 'LLM-assisted')]):
    rows = sh[sh.condition == cond]
    left = 0.0
    for key, name, col in SEG:
        v = rows[key].fillna(0).mean() * 100
        if v <= 0: continue
        axD.barh(1 - yi, v, left=left, color=col, edgecolor='white', lw=0.8, height=0.62)
        if v >= 4:
            axD.text(left + v / 2, 1 - yi, f'{v:.0f}%', ha='center', va='center', fontsize=9.5,
                     color='white' if key in ('edit', 'AI') else 'k')
        left += v
axD.set_yticks([1, 0]); axD.set_yticklabels(['Unassisted', 'LLM-assisted'])
for t, c in zip(axD.get_yticklabels(), [CU, CL]): t.set_color(c)
axD.set_xlim(0, 100); axD.set_xlabel('Share of coded task time (%), mean of 19 participants')
for sp in ['top', 'right', 'left']: axD.spines[sp].set_visible(False)
axD.tick_params(axis='y', length=0)
axD.text(-0.075, 1.12, 'D', transform=axD.transAxes, fontsize=15, fontweight='bold')
axD.text(0.5, 1.12, 'Time budget', transform=axD.transAxes, fontsize=12, ha='center')
from matplotlib.patches import Patch
axD.legend(handles=[Patch(color=c, label=n) for _, n, c in SEG], loc='upper center', bbox_to_anchor=(0.5, -0.55),
           ncol=7, frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.0)
handles = [Line2D([], [], color='0.6', lw=0.8, label='In the main ERP sample (N = 15)'),
           Line2D([], [], color='0.6', lw=0.8, ls=(0, (3, 2)), label='No aha moment in one condition'),
           Line2D([], [], marker='D', color='white', markeredgecolor='k', ls='', label='Mean (A, B), box = median and IQR'),
           Line2D([], [], color='0.3', lw=2.2, label='Mean (C)'),
           Line2D([], [], ls='', label='Paired Wilcoxon: ** p < 0.01, *** p < 0.001, n.s. not significant')]
_p0 = axs[0].get_position(); _pd = axD.get_position()
fig.legend(handles=handles, loc='center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, (_p0.y0 + _pd.y1) / 2 - 0.035), handlelength=1.6, columnspacing=1.2)
for ext in ['png', 'pdf']:
    fig.savefig(f'{OUTP}.{ext}', dpi=300, bbox_inches='tight')
print('counts', w_cnt, 'min', w_min['p'], 'edit q', F1['edit']['q6'], 'read q', F1['read']['q6'])
