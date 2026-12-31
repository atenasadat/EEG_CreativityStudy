"""Colour code for the EEG creativity paper (Unassisted vs LLM-assisted, aha moments).

One colour per role, used the same way in every figure.
Base: NPG (Nature Publishing Group) palette, two hues darkened/desaturated for
greyscale and colour-blind separation.

Usage:
    import paper_colors as pc
    pc.apply()                       # matplotlib rcParams
    ax.plot(t, y, color=pc.UNASSISTED); ax.fill_between(t, lo, hi, color=pc.UNASSISTED, alpha=pc.BAND_ALPHA, lw=0)
    im = ax.pcolormesh(..., cmap=pc.CMAP_DIV, vmin=-v, vmax=v)
"""
from matplotlib.colors import LinearSegmentedColormap, to_rgb
import matplotlib as mpl

# ---- conditions (keep the existing meaning: blue = Unassisted, red = LLM-assisted) ----
UNASSISTED = '#2A4180'   # NPG navy (#3C5488) darkened so blue/red differ in greyscale (dL* 25)
LLM        = '#E64B35'   # NPG red-orange
UNASSISTED_TINT = '#DCE1EE'   # light fills, panel backgrounds (Fig. 1 rows)
LLM_TINT        = '#FBE3DF'
# redundant, non-colour coding: Unassisted = circle, solid; LLM-assisted = square, solid (add hatch '//' on bars)
MARK = {'Unassisted': 'o', 'LLM-assisted': 's'}

# ---- events ----
AHA      = '#F2B705'     # aha / insight marker, bulb, insight-locked time window (use with dark outline)
AHA_EDGE = '#A87B00'
AHA_TINT = '#F3E7C3'     # shading of the pre-/post-aha analysis window
NONINSIGHT = '#8B9098'   # non-insight / random control (dashed grey line)
BASELINE   = '#B09C85'   # resting baseline (NPG sand); never a condition colour

# ---- significance ----
SIG    = '#1D1F23'       # significant: ink, filled marker, asterisks, solid outline
NONSIG = '#9AA0A8'       # not significant: grey, hollow marker, dashed outline
CLUSTER = '#D9DADD'      # cluster window shading (grey), cluster outline = SIG ink

# ---- frequency bands (never use the condition colours; add line style as redundancy) ----
THETA = '#00A087'        # NPG green-teal        solid
ALPHA = '#6A3D9A'        # purple                dashed
BETA  = '#C9A66B'        # desaturated sand      dotted
DELTA = '#8491B4'        # NPG slate (only when delta/gamma are shown)
GAMMA = '#7E6148'        # NPG brown
BANDS = {'delta': DELTA, 'theta': THETA, 'alpha': ALPHA, 'beta': BETA, 'gamma': GAMMA}
BAND_LS = {'delta': '-', 'theta': '-', 'alpha': '--', 'beta': ':', 'gamma': '-.'}

# ---- regions (labels, nodes, ROI outlines only; muted, light/mid/dark so they differ in greyscale) ----
FRONTAL   = '#8491B4'
PARIETAL  = '#7E6148'
OCCIPITAL = '#91D1C2'
CENTRAL   = '#B8BCC4'
TEMPORAL  = '#DADDE2'
REGIONS = {'frontal': FRONTAL, 'central': CENTRAL, 'parietal': PARIETAL, 'occipital': OCCIPITAL, 'temporal': TEMPORAL}

# ---- neutrals ----
INK, INK2, MUTED, GRID, PANEL = '#1D1F23', '#4F545C', '#8B9098', '#E4E5E8', '#F4F5F7'
BAND_ALPHA = 0.20        # SEM ribbons

# ---- continuous maps ----
DIV_NEG, DIV_MID, DIV_POS = '#3AA6B0', '#F7F7F7', '#6E1A55'
# Diverging (amplitude, power change, difference maps, topomaps, TFR):
#   increase / positive = plum, decrease / negative = teal, zero = near-white.
#   Always symmetric limits (vmin=-v, vmax=v) and always state the subtraction order in the title.
#   Deliberately NOT blue/red, so a map is never read as a condition.
CMAP_DIV = LinearSegmentedColormap.from_list('paper_div', [DIV_NEG, '#9ACFD4', DIV_MID, '#C98BB0', DIV_POS], N=256)
CMAP_SEQ = 'cividis'     # one-directional magnitudes (dDTF, rPSD, p-value strength); colour-blind safe, monotone grey


def tint(hex_color, a=0.2):
    """Colour blended with white (use instead of alpha when a solid fill is needed)."""
    r = to_rgb(hex_color)
    return tuple(1 - a * (1 - c) for c in r)


def apply(font='Arial'):
    """Nature-like rcParams: 7 pt sans, thin axes, no top/right spines, 300 dpi, editable PDF text."""
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [font, 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'legend.fontsize': 6.5, 'legend.frameon': False,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
        'lines.linewidth': 1.2, 'lines.markersize': 4,
        'axes.prop_cycle': mpl.cycler(color=[UNASSISTED, LLM, AHA, NONINSIGHT]),
        'image.cmap': CMAP_SEQ if isinstance(CMAP_SEQ, str) else 'cividis',
        'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })
