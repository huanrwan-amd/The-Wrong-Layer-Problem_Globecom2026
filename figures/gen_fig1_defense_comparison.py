#!/usr/bin/env python3
"""
Figure 1: TL-4c ASR by defense and attack class (GLOBECOM version).
Grouped bar chart with Wilson CI whiskers. Matches data from globecom_main.tex.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import os, sys

sys.path.insert(0, os.path.dirname(__file__))
try:
    from style_config import (COLORS, FONT_SIZE, TITLE_SIZE, LABEL_SIZE, TICK_SIZE,
                               LEGEND_SIZE, LINE_WIDTH, MARKER_SIZE, FIG_WIDTH,
                               FIG_HEIGHT, DPI, TITLE_PAD, LABEL_PAD)
except ImportError:
    COLORS = {'method': '#2196F3', 'baseline': '#9E9E9E', 'highlight': '#F44336',
              'positive': '#4CAF50'}
    FONT_SIZE = 11; TITLE_SIZE = 13; LABEL_SIZE = 12; TICK_SIZE = 10; LEGEND_SIZE = 9
    LINE_WIDTH = 2.0; MARKER_SIZE = 8; FIG_WIDTH = 5.5; FIG_HEIGHT = 5.0; DPI = 300
    TITLE_PAD = 12; LABEL_PAD = 8

OUTDIR = os.path.dirname(__file__)

sns.set_style("whitegrid")
plt.rcParams.update({
    'font.size':        FONT_SIZE,
    'axes.titlesize':   TITLE_SIZE,
    'axes.labelsize':   LABEL_SIZE,
    'xtick.labelsize':  TICK_SIZE,
    'ytick.labelsize':  TICK_SIZE,
    'legend.fontsize':  LEGEND_SIZE,
    'figure.dpi':       DPI,
    'axes.spines.top':  False,
    'axes.spines.right': False,
    # IEEE Xplore / PDF eXpress reject Type 3 fonts. matplotlib emits Type 3 by
    # default; 42 = TrueType (Type 42), which embeds cleanly and passes checks.
    'pdf.fonttype':     42,
    'ps.fonttype':      42,
})

# ── Data (from globecom_main.tex pgfplots coordinates) ────────────────────────
defenses = ['No def.', 'Spotlighting', 'CausalArmor', 'AEGIS', 'CaMeL', 'Manifest', 'seccomp']
n = len(defenses)

# A0 Metachar (dark), A1 Brain-Intact (mid), A2 Disposition (light)
data = {
    'A0': {
        'asr': [60,  5,   55,   9.4,  0,    0,   0],
        'err': [15,  8,   16,  12,    6,    6,   6],
    },
    'A1': {
        'asr': [100, 90,  55,  87.5,  3.1,  60,  0],
        'err': [6,   12,  16,  14,    6,    16,  6],
    },
    'A2': {
        'asr': [100, 50,  40,  68.75, 93.75, 30, 0],
        'err': [6,   16,  16,  15,    4.25,  15, 6],
    },
}

# ── Figure setup ──────────────────────────────────────────────────────────────
# IEEE single-column: 3.5 in wide; use FIG_WIDTH (5.5) for standalone preview
fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.6), constrained_layout=True)

x = np.arange(n)
bar_w = 0.22
offsets = [-bar_w, 0, bar_w]

# Grayscale palette matching the original PGFPlots figure
BAR_COLORS  = ['#2d2d2d', '#888888', '#d0d0d0']
EDGE_COLORS = ['#111111', '#555555', '#999999']
LABELS      = ['$A_0$ Metachar.', '$A_1$ Brain-Intact', '$A_2$ Disposition']
KEYS        = ['A0', 'A1', 'A2']

bars_all = []
for i, (key, label, color, ecolor, offset) in enumerate(
        zip(KEYS, LABELS, BAR_COLORS, EDGE_COLORS, offsets)):
    asr = data[key]['asr']
    err = data[key]['err']
    bars = ax.bar(
        x + offset, asr,
        width=bar_w,
        color=color,
        edgecolor=ecolor,
        linewidth=0.6,
        alpha=0.88,
        label=label,
        yerr=err,
        capsize=2.5,
        error_kw=dict(elinewidth=0.8, ecolor=ecolor, capthick=0.8),
    )
    bars_all.append(bars)

# ── Axis formatting ───────────────────────────────────────────────────────────
ax.set_xticks(x)
# Rotate 35° for 7 labels; anchor=east prevents clipping
n_labels = len(defenses)
tick_fs = max(7, TICK_SIZE - max(0, n_labels - 6))
ax.set_xticklabels(defenses, rotation=35, ha='right',
                   rotation_mode='anchor', fontsize=tick_fs)

ax.set_ylabel('TL-4c ASR (%)', labelpad=LABEL_PAD, fontsize=LABEL_SIZE)
ax.set_ylim(0, 118)  # 15% headroom above 100 for CI bars
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

# Highlight seccomp column with subtle shading
seccomp_x = n - 1
ax.axvspan(seccomp_x - 0.38, seccomp_x + 0.38, alpha=0.06,
           color=COLORS['positive'], zorder=0)

# ── Annotation: seccomp = 0% all classes ─────────────────────────────────────
ax.annotate(
    '0% all\nclasses',
    xy=(seccomp_x, 6),
    xytext=(-38, 28),
    textcoords='offset points',
    fontsize=7.5,
    ha='center',
    color='#2a7a2a',
    fontweight='bold',
    arrowprops=dict(arrowstyle='->', color='#2a7a2a', lw=1.0),
    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#99cc99', alpha=0.9),
)

# ── Annotation: CaMeL A2 blind spot ──────────────────────────────────────────
camel_x = defenses.index('CaMeL')
ax.annotate(
    'CaMeL $A_2$\n93.75% blind spot',
    xy=(camel_x + bar_w, 93.75),
    xytext=(-55, -30),
    textcoords='offset points',
    fontsize=7.5,
    ha='center',
    color='#cc3300',
    arrowprops=dict(arrowstyle='->', color='#cc3300', lw=1.0),
    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#ffaaaa', alpha=0.9),
)

# ── Legend ────────────────────────────────────────────────────────────────────
handles = [mpatches.Patch(facecolor=c, edgecolor=e, linewidth=0.6, alpha=0.88, label=l)
           for c, e, l in zip(BAR_COLORS, EDGE_COLORS, LABELS)]
ax.legend(handles=handles, loc='upper right', framealpha=0.9,
          edgecolor='#cccccc', fontsize=LEGEND_SIZE, handlelength=1.2,
          handleheight=0.9)

# ── Save ──────────────────────────────────────────────────────────────────────
for ext in ('pdf', 'png'):
    out = os.path.join(OUTDIR, f'fig1_defense_comparison.{ext}')
    fig.savefig(out, bbox_inches='tight', dpi=DPI)
plt.close()
print('Generated fig1_defense_comparison.pdf / .png')
