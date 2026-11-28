"""Plot period-wise cropland loss, gain, and net change by province and for the study area."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, C_PROVINCE, savefig_all

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import numpy as np

with open(f"{EXP}/e2e3_results.json") as f:
    E = json.load(f)
pc = E["E2"]["period_change_fixed"]["CACDv1"]

PROV_ORDER = ["Hainan", "Guangdong", "Jiangxi", "Guangxi"]
PROV_ZH = {"Hainan":'Hainan', "Guangdong":'Guangdong', "Jiangxi":'Jiangxi', "Guangxi":'Guangxi'}
PERIODS = ["1990-2000", "2000-2010", "2010-2020", "2020-2021"]
PERIOD_LABEL = ["1990–2000", "2000–2010", "2010–2020", "2020–2021"]

fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.4), sharey=False)
for ax, prov in zip(axes, PROV_ORDER):
    x = np.arange(len(PERIODS))
    losses = [-pc[prov][p]["gross_loss_km2"] for p in PERIODS]
    gains = [pc[prov][p]["gross_gain_km2"] for p in PERIODS]
    nets = [pc[prov][p]["net_change_km2"] for p in PERIODS]
    ax.bar(x, losses, color='#D55E00', label='Gross loss', width=0.55, zorder=2)
    ax.bar(x, gains, color='#009E73', label='Gross gain', width=0.55, zorder=2)
    ax.axhline(0, color='#333333', lw=0.8, zorder=3)
    span = max(abs(l) for l in losses+gains)
    for xi, n in zip(x, nets):
        va = 'bottom' if n >= 0 else 'top'
        yoff = span * 0.09
        ax.plot([xi-0.32, xi+0.32], [n, n], color='black', lw=2.4, zorder=6,
                 solid_capstyle='butt')
        ax.annotate(f"{n:+.0f}", (xi, n), xytext=(xi, n + (yoff if n>=0 else -yoff)),
                    ha='center', va=va, fontsize=7.3, fontweight='bold', color='black',
                    zorder=7, bbox=dict(boxstyle='round,pad=0.12', facecolor='white',
                                         edgecolor='none', alpha=0.82))
    ylo, yhi = ax.get_ylim()
    pad = span * 0.15
    ax.set_ylim(ylo - pad, yhi + pad)
    ax.set_title(PROV_ZH[prov], fontsize=10.5, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(PERIOD_LABEL, rotation=40, ha='right', fontsize=7.5)
    if prov == "Hainan":
        ax.set_ylabel('Area (km²)')
from matplotlib.lines import Line2D
handles, labels_ = axes[0].get_legend_handles_labels()
handles.append(Line2D([0],[0], color='black', lw=2.4))
labels_.append('Net change')
axes[0].legend(handles, labels_, loc='lower left', fontsize=7.3, frameon=True, framealpha=0.9)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_change_composition")
plt.close(fig)
print("saved e2_change_composition")
