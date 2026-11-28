"""Plot CLCD land-cover transitions between 2010 and 2020 for the four provinces."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

with open(f"{EXP}/e2e3_results.json") as f:
    E = json.load(f)
trans = E["E2"]["transition_CLCD"]

PROV_ORDER = ["Hainan", "Guangdong", "Jiangxi", "Guangxi"]
PROV_ZH = {"Hainan":'Hainan', "Guangdong":'Guangdong', "Jiangxi":'Jiangxi', "Guangxi":'Guangxi'}
CLS_ZH = {"cropland":'Cropland',"forest":'Forest',"shrub":'Shrubland',"grass":'Grassland',"water":'Water',
          "snow/ice":'Snow/ice',"barren":'Barren land',"impervious":'Built-up land',"wetland":'Wetland'}
# drop snow/ice and wetland (all zero for south China) to declutter
KEEP_IDX = [0,1,2,3,4,6,7]  # 0-indexed classes 1,2,3,4,5,7,8 (skip 6 snow, 9 wetland)
CLASSES = trans["Hainan"]["classes"]
ORDER_KEYS = [str(i+1) for i in KEEP_IDX]
LABELS = [CLS_ZH[CLASSES[k]] for k in ORDER_KEYS]

fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.8))
vmax_global = 0
mats = {}
for prov in PROV_ORDER:
    M = np.array(trans[prov]["matrix_km2"])
    Msub = M[np.ix_(KEEP_IDX, KEEP_IDX)]
    mats[prov] = Msub
    vmax_global = max(vmax_global, Msub.max())

norm = mcolors.LogNorm(vmin=0.5, vmax=vmax_global)
cmap = plt.get_cmap('YlOrRd')
def text_color_for(v):
    r,g,b,a = cmap(norm(v))
    lum = 0.299*r + 0.587*g + 0.114*b
    return 'white' if lum < 0.62 else '#222222'
im = None
for ax, prov in zip(axes.flat, PROV_ORDER):
    Msub = mats[prov]
    im = ax.imshow(Msub, cmap=cmap, norm=norm, aspect='auto')
    ax.set_xticks(range(len(LABELS))); ax.set_xticklabels(LABELS, rotation=45, ha='right', fontsize=7.5)
    ax.set_yticks(range(len(LABELS))); ax.set_yticklabels(LABELS, fontsize=7.5)
    ax.set_title(PROV_ZH[prov], fontsize=10.5, fontweight='bold')
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            v = Msub[i,j]
            if v < 1: continue
            txt_color = text_color_for(v)
            lbl = f"{v:,.0f}"
            ax.text(j, i, lbl, ha='center', va='center', fontsize=6.0, color=txt_color)
    if ax in (axes[1,0], axes[1,1]):
        ax.set_xlabel('Land cover in 2020')
    if ax in (axes[0,0], axes[1,0]):
        ax.set_ylabel('Land cover in 2010')
fig.subplots_adjust(hspace=0.55, wspace=0.45, right=0.86, left=0.08, top=0.92, bottom=0.08)
cbar = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.03, label='Transition area (km²)')
fig.suptitle('CLCD land-cover transitions (2010–2020)', fontsize=11, y=0.98)
savefig_all(fig, f"{OUT}/e2_landcover_transition")
plt.close(fig)
print("saved e2_landcover_transition")
