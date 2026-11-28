"""Plot cropland area over time for the three products and four provinces."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, C_PRODUCT, savefig_all

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt

with open(f"{EXP}/e2e3_results.json") as f:
    E = json.load(f)
pa = E["E2"]["province_area"]
clcd21 = E["E2"]["clcd2021"]

PROV_ORDER = ["Hainan", "Guangdong", "Jiangxi", "Guangxi"]
PROV_ZH = {"Hainan":'Hainan', "Guangdong":'Guangdong', "Jiangxi":'Jiangxi', "Guangxi":'Guangxi'}
PROD_ORDER = ["CACDv1", "CACDorig", "CLCD"]
PROD_ZH = {"CACDv1":"CACD-v1", "CACDorig":'Original CACD', "CLCD":"CLCD"}
YEARS = [1990, 2000, 2010, 2020, 2021]

# Equivalence classification coordinates (rather than true calendar ratios), avoiding 2020/2011 tic congestion; labeling the actual year on the axis
XPOS = {1990: 0, 2000: 1, 2010: 2, 2020: 3, 2021: 3.6}
fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=False)
for ax, prov in zip(axes.flat, PROV_ORDER):
    for prod in PROD_ORDER:
        xs, vs = [], []
        for y in YEARS:
            key = str(y)
            rec = pa[prod][prov].get(key)
            if rec is None and prod == "CLCD" and y == 2021:
                v = clcd21[prov]["crop_km2"]
            elif rec is None:
                continue
            else:
                v = rec["crop_km2"]
            xs.append(XPOS[y]); vs.append(v)
        ax.plot(xs, vs, marker='o', color=C_PRODUCT[prod], label=PROD_ZH[prod], lw=1.8, ms=5)
    ax.set_title(PROV_ZH[prov], fontsize=10.5, fontweight='bold')
    ax.set_xticks([0, 1, 2, 3, 3.6])
    ax.set_xticklabels(["1990", "2000", "2010", "2020", "2021"], fontsize=8.5)
    ax.set_xlim(-0.3, 3.9)
    ax.set_ylabel('Cropland area (km²)')
axes[0,0].legend(loc='upper right', fontsize=8, frameon=True, framealpha=0.92,
                  bbox_to_anchor=(1.0, 0.82))
fig.supxlabel('Year', fontsize=10)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_annual_trend")
plt.close(fig)
print("saved e2_annual_trend")
