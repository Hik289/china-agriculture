"""Map significant Local Moran's I classes for county cropland loss rates."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; BND = f"{BASE}/boundary"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd
import numpy as np
from libpysal.weights import Queen
from esda.moran import Moran_Local

with open(f"{EXP}/county_loss_CACDv1.json") as f:
    county = json.load(f)
rec_by_gid = {r["GID_3"]: r for r in county}

counties = gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg", engine="pyogrio")
counties = counties[counties["GID_3"].isin(rec_by_gid.keys())].reset_index(drop=True)
counties["loss_rate"] = counties["GID_3"].map(lambda g: rec_by_gid[g]["loss_rate_pct"])
counties = counties.dropna(subset=["loss_rate"]).reset_index(drop=True)
prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio")

W = Queen.from_dataframe(counties, use_index=False); W.transform = 'r'
x = counties["loss_rate"].values
np.random.seed(42)
ml = Moran_Local(x, W, permutations=999, seed=42)
sig = ml.p_sim < 0.05
q = ml.q  # 1=HH, 2=LH, 3=LL, 4=HL
cls = np.where(~sig, 0, q)
LABELS = {0:'Not significant', 1:'High–high (HH)', 2:'Low–high (LH)', 3:'Low–low (LL)', 4:'High–low (HL)'}
COLORS = {0:'#E8E8E8', 1:'#D55E00', 2:'#56B4E9', 3:'#0072B2', 4:'#CC79A7'}
counties["lisa_cls"] = cls

fig, ax = plt.subplots(figsize=(7.4, 6.6))
legend_handles = []
for c in [0,1,2,3,4]:
    sub = counties[counties["lisa_cls"] == c]
    if len(sub) == 0: continue
    sub.plot(ax=ax, color=COLORS[c], edgecolor='#666666', linewidth=0.25)
    legend_handles.append(plt.Rectangle((0,0),1,1, facecolor=COLORS[c], edgecolor='#666666',
                                          label=f"{LABELS[c]} (n={len(sub)})"))
prov.boundary.plot(ax=ax, color='#222222', linewidth=1.0, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
ax.legend(handles=legend_handles, loc='upper right', fontsize=8, frameon=True, framealpha=0.92,
          title='LISA clusters (p < 0.05)', title_fontsize=8.5, bbox_to_anchor=(0.99, 0.90))
add_north_arrow(ax, location=(0.92, 0.95))
add_scalebar(ax, length_km=150, location=(0.05, 0.05))
data_year_note(ax, 'Data: CACD-v1 county loss rates (2010–2020); queen neighbors and 999 permutations.')
basemap_note(ax, location=(0.02, 0.98))
ax.set_title('Local clusters of county cropland loss (2010–2020)', fontsize=11.5)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_lisa_map")
plt.close(fig)
print("saved e3_lisa_map; counts:", {LABELS[c]: int((cls==c).sum()) for c in [0,1,2,3,4]})
