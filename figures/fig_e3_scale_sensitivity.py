"""E3: 尺度敏感性折线图 (250m/1km/5km, Moran's I 和 热点面积, 三产品; 另附县域排名相关性)."""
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
scale = E["E3"]["scale"]
rankscale = E["E3"]["county_rank_scale"]

PROD_ORDER = ["CACDv1","CACDorig","CLCD"]
PROD_ZH = {"CACDv1":"CACD-v1","CACDorig":"CACD原版","CLCD":"CLCD"}
SCALES = ["250m","1km","5km"]
XPOS = {"250m":0, "1km":1, "5km":2}

fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))

ax = axes[0]
for prod in PROD_ORDER:
    ys = [scale[prod][s]["moran_I"] for s in SCALES]
    ax.plot(list(XPOS.values()), ys, marker='o', color=C_PRODUCT[prod], label=PROD_ZH[prod], lw=1.8)
ax.set_xticks(list(XPOS.values())); ax.set_xticklabels(SCALES)
ax.set_ylabel("Moran's I")
ax.set_title("(a) 空间自相关 vs 尺度", fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False)

ax = axes[1]
for prod in PROD_ORDER:
    ys = []
    for s in SCALES:
        v = scale[prod][s]["hotspot_area_km2"]
        ys.append(v)
    xs = [XPOS[s] for s,v in zip(SCALES,ys) if v is not None]
    ysv = [v for v in ys if v is not None]
    ax.plot(xs, ysv, marker='o', color=C_PRODUCT[prod], label=PROD_ZH[prod], lw=1.8)
ax.set_xticks(list(XPOS.values())); ax.set_xticklabels(SCALES)
ax.set_ylabel("显著 HH 热点面积 (km²)")
ax.set_title("(b) 热点面积 vs 尺度\n(250m 计算代价过高, 未报)", fontsize=9.0)
ax.legend(fontsize=7.5, frameon=False)

ax = axes[2]
for prod in PROD_ORDER:
    ys = [rankscale[prod][s]["ranking_corr_vs_direct_county"] for s in SCALES]
    ax.plot(list(XPOS.values()), ys, marker='o', color=C_PRODUCT[prod], label=PROD_ZH[prod], lw=1.8)
ax.set_xticks(list(XPOS.values())); ax.set_xticklabels(SCALES)
ax.set_ylabel("与直接县域计算的排名相关性")
ax.set_ylim(0.98, 1.002)
ax.set_title("(c) 县域排名稳健性 vs 尺度", fontsize=9.5)
ax.legend(fontsize=7.5, frameon=False, loc='lower left')

fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_scale_sensitivity")
plt.close(fig)
print("saved e3_scale_sensitivity")
