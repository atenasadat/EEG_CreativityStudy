"""Fig. 1 of the paper (study design): (A) setup photo and the two editor conditions, (B) one LLM-assisted session
(EEG, confirmed ahas, coded stage, AI use). Drawn at 160 mm wide.

Usage: python fig1_study_design.py OUT_PREFIX      (writes OUT_PREFIX.pdf and .png)
Inputs (environment variables, none of them is in this repo, see README.md):
  SEGMENTS_CSV, WINDOW_LABELS_CSV, AHA_EPOCHS_PKL, EEG_DATA, SETUP_PHOTO, LATO_DIR (folder with the Lato .ttf files)"""
import os, sys, pickle, re
import numpy as np, pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, Rectangle, Polygon, FancyArrowPatch, Wedge
from matplotlib.lines import Line2D

OUTP = sys.argv[1]

# ---------------------------------------------------------------- style
FD = os.environ['LATO_DIR']
for f in ['Lato-Regular', 'Lato-Bold', 'Lato-Semibold', 'Lato-Italic', 'Lato-Medium', 'Lato-BoldItalic']:
    fm.fontManager.addfont(f'{FD}/{f}.ttf')
plt.rcParams.update({'font.family': 'Lato', 'font.size': 6.2, 'pdf.fonttype': 42, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Lato', 'mathtext.it': 'Lato:italic', 'mathtext.bf': 'Lato:bold',
                     'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 1.6, 'ytick.major.size': 1.6, 'xtick.major.pad': 1.0, 'ytick.major.pad': 1.0,
                     'xtick.labelsize': 5.4, 'ytick.labelsize': 5.4, 'axes.labelsize': 5.6, 'axes.labelpad': 1.2})
INK, INK2, MUTED = '#1d1f23', '#4f545c', '#8b9098'
ARR = '#9aa0a8'
COL_U, COL_L = '#2A4180', '#E64B35'          # paper colour code (paper_colors.py)
TINT_U, TINT_L = '#E4E8F2', '#FCE6E2'
AHA, AHA_D = '#f2b705', '#a87b00'
# coded stages: one ordered teal ramp (process order), uncoded left white
STAGE = {'Preparation': '#0f5a54', 'Idea generation': '#2b8a7e', 'Implementation': '#6fbcae', 'Verification': '#c3e4dc'}
OTHER = '#e1e3e7'
F_LET, F_HEAD, F_BOLD, F_BODY, F_SMALL = 9.0, 7.6, 6.4, 6.1, 5.6
MONO = 'DejaVu Sans Mono'

W, H, YB = 160.0, 131.0, 80.0
fig = plt.figure(figsize=(W / 25.4, (H - YB) / 25.4))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(YB, H); bg.axis('off')
REN = fig.canvas.get_renderer()


def axat(x, y, w, h):
    return fig.add_axes([x / W, (y - YB) / (H - YB), w / W, h / (H - YB)])


def rbox(x, y, w, h, fc, ec='none', r=1.6, lw=0.6, z=1, ls='-', ax=None, alpha=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z,
                       ls=ls, alpha=alpha)
    (ax or bg).add_patch(p); return p


def T(x, y, s, size=F_BODY, c=INK, w='normal', ha='left', va='center', z=10, ax=None, style='normal', **k):
    return (ax or bg).text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z, style=style, **k)


def width_mm(t):
    return t.get_window_extent(REN).width / fig.dpi * 25.4


def fit(t, maxw, minsize=5.0):
    while width_mm(t) > maxw and t.get_fontsize() > minsize:
        t.set_fontsize(t.get_fontsize() - 0.1)
    return t


def arrow(p0, p1, c=ARR, lw=0.8, ms=5, z=5, cs='arc3,rad=0', st='-|>', ax=None):
    a = FancyArrowPatch(p0, p1, arrowstyle=st, mutation_scale=ms, color=c, lw=lw, zorder=z, connectionstyle=cs,
                        shrinkA=0, shrinkB=0, joinstyle='round', capstyle='round')
    (ax or bg).add_patch(a); return a


def line(xs, ys, c=INK, lw=0.6, z=3, ax=None, **k):
    (ax or bg).add_line(Line2D(xs, ys, color=c, lw=lw, zorder=z, solid_capstyle='round', **k))


def bulb(x, y, s=1.0, z=8, ax=None, frac=1.0):
    """Light bulb; frac < 1 fills only the left part (for 126 / 10 = 12.6 bulbs)."""
    a = ax or bg
    if frac < 1:
        a.add_patch(Circle((x, y), 1.0 * s, fc='#fbf1cf', ec='#e3cf8c', lw=0.35, zorder=z))
        part = Circle((x, y), 1.0 * s, fc=AHA, ec='none', zorder=z + 0.05)
        a.add_patch(part)
        clip = Rectangle((x - 1.0 * s, y - 1.2 * s), 2.0 * s * frac, 2.4 * s, transform=a.transData)
        part.set_clip_path(clip)
    else:
        a.add_patch(Circle((x, y), 1.0 * s, fc=AHA, ec=AHA_D, lw=0.35, zorder=z))
        a.add_patch(Circle((x - 0.32 * s, y + 0.3 * s), 0.25 * s, fc='white', ec='none', alpha=0.85, zorder=z + 0.1))
    a.add_patch(Rectangle((x - 0.45 * s, y - 1.55 * s), 0.9 * s, 0.62 * s, fc='#9aa0a8', ec='none', zorder=z))


def panel_label(x, y, letter, title, sub=None):
    T(x, y, letter, F_LET, INK, 'bold', va='baseline')
    t = T(x + 4.4, y, title, F_HEAD, INK, 'bold', va='baseline')
    if sub:
        T(x + 4.4 + width_mm(t) + 2.0, y, sub, F_SMALL, INK2, va='baseline', style='italic')


def head(cx, cy, r, ax=None, lw=0.6, fc='white', ec='#6b7079', z=2):
    a = ax or bg
    a.add_patch(Polygon([[cx - 0.18 * r, cy + 0.97 * r], [cx, cy + 1.16 * r], [cx + 0.18 * r, cy + 0.97 * r]],
                        closed=True, fc=fc, ec=ec, lw=lw, zorder=z - 0.1, joinstyle='round'))
    for sgn in (-1, 1):
        a.add_patch(Ellipse((cx + sgn * 1.02 * r, cy), 0.16 * r, 0.36 * r, fc=fc, ec=ec, lw=lw, zorder=z - 0.1))
    c = Circle((cx, cy), r, fc=fc, ec=ec, lw=lw, zorder=z)
    a.add_patch(c)
    return c


def glow(cx, cy, r, col, clip, z=2.5, n=14, amax=0.55):
    """Soft radial glow (concentric discs with rising alpha), clipped to the head."""
    for k in range(n):
        rr = r * (1 - k / n)
        p = Circle((cx, cy), rr, fc=col, ec='none', alpha=amax / n * 1.6 if k else amax / n, zorder=z)
        bg.add_patch(p); p.set_clip_path(clip)


def style(ax):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(ARR)
    ax.tick_params(colors=INK2)
    ax.set_facecolor('none')


POS = {'Fp1': (-0.25, 0.78), 'Fp2': (0.25, 0.78), 'F7': (-0.64, 0.47), 'F3': (-0.32, 0.4), 'Fz': (0, 0.39),
       'F4': (0.32, 0.4), 'F8': (0.64, 0.47), 'T7': (-0.8, 0), 'C3': (-0.4, 0), 'Cz': (0, 0), 'C4': (0.4, 0),
       'T8': (0.8, 0), 'P7': (-0.64, -0.47), 'P3': (-0.32, -0.4), 'Pz': (0, -0.39), 'P4': (0.32, -0.4),
       'P8': (0.64, -0.47), 'O1': (-0.25, -0.78), 'O2': (0.25, -0.78)}

# ================================================================ panel a: study design
TOP = H - 4.6
panel_label(4, TOP, 'A', 'Study design', '19 programmers, 4 Python tasks, think-aloud')
PHOTO = os.environ['SETUP_PHOTO']
CROP = (66, 120, 410, 547)
PX0, PW, PTOP = 4.0, 30.6, 121.6
PH = PW * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]); PY0 = PTOP - PH
img = np.asarray(Image.open(PHOTO).convert('RGB').crop(CROP))
pim = bg.imshow(img, extent=[PX0, PX0 + PW, PY0, PTOP], interpolation='none', aspect='auto', zorder=1)
pim.set_clip_path(FancyBboxPatch((PX0, PY0), PW, PH, boxstyle='round,pad=0,rounding_size=1.6', transform=bg.transData))
bg.set_xlim(0, W); bg.set_ylim(YB, H)


def P(px, py):
    return (PX0 + (px - CROP[0]) / (CROP[2] - CROP[0]) * PW, PTOP - (py - CROP[1]) / (CROP[3] - CROP[1]) * PH)


cpx, cpy = P(186, 292)
LY = PTOP - 3.2
t = T(PX0 + 1.5, LY, 'DSI-24 dry EEG', F_SMALL, INK, 'bold', z=6.6)
rbox(PX0 + 0.7, LY - 1.45, width_mm(t) + 1.6, 2.9, 'white', r=1.0, z=6.4, alpha=0.92)
line([cpx, cpx], [LY - 1.45, cpy + 0.45], 'white', 0.6, z=6.5)
bg.add_patch(Circle((cpx, cpy), 0.45, fc='white', ec=INK2, lw=0.3, zorder=6.6))
hx_, hy_ = P(214, 246)
bx, by, bw, bh = PX0 + PW - 11.6, PTOP - 7.6, 10.4, 5.4
bg.add_patch(Polygon([[bx + 1.6, by + 0.3], [bx + 3.8, by + 0.3], [hx_, hy_]], closed=True, fc='white', ec='#b9bec6',
                     lw=0.4, zorder=6, joinstyle='round'))
rbox(bx, by, bw, bh, 'white', ec='#b9bec6', r=2.2, lw=0.4, z=6.05)
bg.add_patch(Rectangle((bx + 1.7, by + 0.05), 2.0, 0.8, fc='white', ec='none', zorder=6.1))
bulb(bx + 2.6, by + 2.95, 0.95, z=6.3)
T(bx + 4.3, by + 2.7, 'aha!', 6.6, INK, 'bold', z=6.4)
mrx, mry = P(268, 290)

# ---- the two conditions as small dark code editors (syntax colours of a common dark theme)
SYN = {'kw': '#c678dd', 'fn': '#61afef', 'str': '#98c379', 'num': '#d19a66', 'com': '#7f848e', 'txt': '#d7dae0',
       'bi': '#56b6c2'}
KW = {'def', 'return', 'while', 'if', 'for', 'in', 'import', 'from', 'False', 'True', 'not', 'and'}
BI = {'len', 'range', 'sorted', 'Counter', 'max'}


def tokens(s):
    if s.lstrip().startswith('#'):
        return [(s, 'com')]
    out, prev = [], ''
    for tok in re.findall(r"\s+|\w+|'[^']*'|\"[^\"]*\"|[^\w\s]", s):
        if tok in KW:
            k = 'kw'
        elif tok in BI:
            k = 'bi'
        elif tok[0] in '\'"':
            k = 'str'
        elif tok.isdigit():
            k = 'num'
        elif prev == 'def':
            k = 'fn'
        else:
            k = 'txt'
        out.append((tok, k))
        if tok.strip():
            prev = tok
    return out


CODE_U = ['def is_pal(s):', "    s = s.lower()", '    i, j = 0, len(s) - 1', '    while i < j:',
          '        if s[i] != s[j]:', '            return False']
CODE_L = ['# count the words', 'def top_words(text, k):']
GHOST = ['    words = text.split()', '    c = Counter(words)', '    return c.most_common(k)']


def editor(x, y, w, h, cond, llm, fs=4.05):
    rbox(x, y, w, h, '#22262d', ec='#3a404a', r=1.5, lw=0.5, z=5)
    rbox(x, y + h - 3.5, w, 3.5, '#30353e', r=1.5, z=5.1)
    bg.add_patch(Rectangle((x + 0.05, y + h - 3.5), w - 0.1, 1.6, fc='#30353e', ec='none', zorder=5.15))
    for i, cc in enumerate(['#ff5f57', '#febc2e', '#28c840']):
        bg.add_patch(Circle((x + 1.7 + 1.35 * i, y + h - 1.75), 0.42, fc=cc, ec='none', zorder=5.2))
    col = COL_L if llm else COL_U
    t = T(0, 0, cond, F_SMALL, 'white', 'bold', z=5.5); tw = width_mm(t); t.remove()
    pw = tw + 3.4
    rbox(x + w - pw - 0.8, y + h - 3.0, pw, 2.5, col, r=1.25, z=5.3)
    T(x + w - pw - 0.8 + pw / 2, y + h - 1.73, cond, F_SMALL, 'white', 'bold', ha='center', z=5.5)
    cw = fs * 0.602 / 72 * 25.4                 # monospace advance (mm)
    lh = 2.05
    yy = y + h - 5.3
    lines = (CODE_L if llm else CODE_U)
    for k, s in enumerate(lines):
        T(x + 1.0, yy, str(k + 1), fs, '#5c6370', z=5.4, family=MONO)
        xx = x + 2.9
        for tok, kind in tokens(s):
            if tok.strip():
                T(xx, yy, tok, fs, SYN[kind], z=5.4, family=MONO, style='italic' if kind == 'com' else 'normal')
            xx += cw * len(tok)
        yy -= lh
    if llm:
        # Copilot's grey ghost suggestion, with a cursor where the participant stopped typing
        gx0 = x + 2.9
        line([gx0 + 4 * cw, gx0 + 4 * cw], [yy - 0.75, yy + 0.75], '#d7dae0', 0.45, z=5.6)
        gy0 = yy
        for k, s in enumerate(GHOST):
            T(x + 1.0, yy, str(len(lines) + k + 1), fs, '#5c6370', z=5.4, family=MONO)
            T(gx0, yy, s, fs, '#8a909a', z=5.4, family=MONO, style='italic')
            yy -= lh
        rbox(x + 2.45, yy + lh - 0.95, w - 3.2, gy0 - yy + 0.0, 'none', ec=COL_L, r=0.8, lw=0.45, ls=(0, (2.0, 1.2)),
             z=5.35)
        sp, sy = x + w - 4.6, yy - 0.1
        star = [(sp, sy + 0.95), (sp + 0.25, sy + 0.25), (sp + 0.95, sy), (sp + 0.25, sy - 0.25),
                (sp, sy - 0.95), (sp - 0.25, sy - 0.25), (sp - 0.95, sy), (sp - 0.25, sy + 0.25)]
        bg.add_patch(Polygon(star, closed=True, fc='#ff8a8a', ec='none', zorder=5.6))
        T(sp - 1.3, sy, 'Copilot', fs + 0.3, '#ffb3b3', ha='right', z=5.6, style='italic')


CX0, CWID, CGAP = PX0 + PW + 3.2, 27.8, 1.8
CH = (PH - CGAP) / 2
YU, YL = PTOP - CH, PY0
editor(CX0, YU, CWID, CH, 'Unassisted', False)
editor(CX0, YL, CWID, CH, 'LLM-assisted', True)
BXK = CX0 - 1.4
line([mrx, BXK], [mry, mry], 'white', 1.1, z=4.9)
line([mrx, BXK], [mry, mry], '#8b9098', 0.5, z=4.95)
bg.add_patch(Circle((mrx, mry), 0.4, fc='white', ec='#8b9098', lw=0.35, zorder=4.96))
line([BXK, BXK], [YL + CH / 2, YU + CH / 2], '#8b9098', 0.5, z=4.95)
for yc in (YU + CH / 2, YL + CH / 2):
    arrow((BXK, yc), (CX0 - 0.2, yc), '#8b9098', 0.5, 3.5, z=4.95)

# ================================================================ panel b: one real session
BX = 70.0
panel_label(BX, TOP, 'B', 'One LLM-assisted session', 'coded from audio and screen')
KEY = ('P13', 'treatment', 'A4')
seg = pd.read_csv(os.environ['SEGMENTS_CSV'])
seg = seg[(seg.Pid == KEY[0]) & (seg.condition == KEY[1]) & (seg.task == KEY[2])].copy()
act = pd.read_csv(os.environ['WINDOW_LABELS_CSV']).drop_duplicates('coding_row').set_index('coding_row').action
seg['action'] = seg.coding_row.map(act)
ep = pickle.load(open(os.environ['AHA_EPOCHS_PKL'], 'rb'))
ahas = ep[(ep.kind == 'aha') & ep.file.str.startswith('_'.join(KEY))].t.values
TMAX = seg.clean_end_sec.max() / 60
X0, XW = 86.0, 71.0
LX = X0 - 2.6


def tx(tmin):
    return X0 + XW * tmin / TMAX


import mne
mne.set_log_level('ERROR')
raw = mne.io.read_raw_eeglab(os.path.join(os.environ['EEG_DATA'], seg.eeg_file.iloc[0]), preload=True)
chs = ['Fp1', 'Fz', 'Cz', 'Pz', 'O1']
raw.pick(chs).filter(1.0, 30, verbose=False)
dat, sf = raw.get_data(), raw.info['sfreq']
nb = int(sf * 1.0)
EY0, EH = 99.6, 15.6
ax = axat(X0, EY0, XW, EH)
for i, ch in enumerate(chs):
    y = dat[i]; n = len(y) // nb
    yb = y[:n * nb].reshape(n, nb)
    lo, hi = np.percentile(yb, 3, axis=1), np.percentile(yb, 97, axis=1)
    k3 = np.ones(3) / 3
    lo, hi = np.convolve(lo, k3, mode='same'), np.convolve(hi, k3, mode='same')
    sc = np.median(hi - lo)
    tb = (np.arange(n) + 0.5) / 60
    ax.fill_between(tb, -i + np.clip(lo / sc, -0.9, 0) * 0.5, -i + np.clip(hi / sc, 0, 0.9) * 0.5,
                    color='#7f8a9b', lw=0, alpha=0.8)
    ax.text(-0.25, -i, ch, fontsize=F_SMALL - 0.2, color=MUTED, ha='right', va='center')
ax.set_xlim(0, TMAX); ax.set_ylim(-len(chs) + 0.42, 0.58); ax.axis('off')
YS, HS = 94.6, 3.4
YA, HA = 90.2, 2.4
for a in ahas / 60:
    xa = tx(a)
    line([xa, xa], [YA - 0.4, 116.4], AHA_D, 0.55, z=2, ls=(0, (1.6, 1.2)))
    bulb(xa, 118.6, 1.05, z=8)
T(LX - 6.0, 118.6, 'Aha', F_BOLD, INK, 'bold', ha='right')
T(LX - 6.0, 108.6, 'EEG', F_BOLD, INK, 'bold', ha='right')
T(LX - 6.0, 105.8, '19 ch', F_SMALL, INK2, ha='right')
bg.add_patch(Rectangle((X0, YS), XW, HS, fc='white', ec='#c3c8cf', lw=0.4, zorder=2.9))
for _, r in seg.iterrows():
    c = STAGE.get(r.wallas_step)
    if c is None:
        continue
    x0, x1 = tx(r.clean_start_sec / 60), tx(r.clean_end_sec / 60)
    bg.add_patch(Rectangle((x0, YS), max(x1 - x0 - 0.2, 0.05), HS, fc=c, ec='none', zorder=3))
T(LX - 6.0, YS + HS / 2, 'Stage', F_BOLD, INK, 'bold', ha='right')
bg.add_patch(Rectangle((X0, YA + HA / 2 - 0.13), XW, 0.26, fc=OTHER, ec='none', zorder=2.5))
for _, r in seg[seg.action.isin(['inquire', 'adoptCopilot'])].iterrows():
    x0, x1 = tx(r.clean_start_sec / 60), tx(r.clean_end_sec / 60)
    rbox(x0, YA, max(x1 - x0 - 0.2, 0.5), HA, COL_L, r=0.55, z=3)
T(LX - 6.0, YA + HA / 2, 'AI use', F_BOLD, INK, 'bold', ha='right')
line([X0, X0 + XW], [88.0, 88.0], ARR, 0.5)
for m in range(0, int(TMAX) + 1, 5):
    line([tx(m), tx(m)], [88.0, 87.4], ARR, 0.5)
    T(tx(m), 86.1, f'{m} min' if m == 15 else f'{m}', F_SMALL, INK2, ha='center')
lx, ly = BX + 0.6, 82.6
for name, c in list(STAGE.items()) + [('uncoded', 'white')]:
    rbox(lx, ly - 0.95, 2.4, 1.9, c, ec='#c3c8cf' if c == 'white' else 'none', lw=0.4, r=0.5, z=3)
    t = T(lx + 3.0, ly, name, F_SMALL, INK2)
    lx += 3.0 + width_mm(t) + 2.4
print('B legend ends at', round(lx - 2.4, 1))

fig.savefig(OUTP + '.pdf', dpi=600)
fig.savefig(OUTP + '.png', dpi=450)
print('saved', OUTP)
