"""Plot standardized county cropland loss rates against their spatial lags."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, C_PROVINCE, savefig_all
import numpy as np

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; BND = f"{BASE}/boundary"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import geopandas as gpd
import libpysal
from libpysal.weights import Queen

with open(f"{EXP}/county_loss_CACDv1.json") as f:
    county = json.load(f)
rec_by_gid = {r["GID_3"]: r for r in county}

counties = gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg", engine="pyogrio")
counties = counties[counties["GID_3"].isin(rec_by_gid.keys())].reset_index(drop=True)
counties["loss_rate"] = counties["GID_3"].map(lambda g: rec_by_gid[g]["loss_rate_pct"])
counties["NAME_1"] = counties["GID_3"].map(lambda g: rec_by_gid[g]["NAME_1"])
counties = counties.dropna(subset=["loss_rate"]).reset_index(drop=True)

W = Queen.from_dataframe(counties, use_index=False)
W.transform = 'r'
x = counties["loss_rate"].values
z = (x - x.mean()) / x.std()
wz = libpysal.weights.lag_spatial(W, z)

PROV_ZH = {"Hainan":'Hainan', "Guangdong":'Guangdong', "Jiangxi":'Jiangxi', "Guangxi":'Guangxi'}

fig, ax = plt.subplots(figsize=(5.4, 5.0))
for prov in ["Hainan","Guangdong","Jiangxi","Guangxi"]:
    m = counties["NAME_1"] == prov
    ax.scatter(z[m.values], wz[m.values], s=22, color=C_PROVINCE[prov], label=PROV_ZH[prov],
               alpha=0.8, edgecolor='#333333', linewidth=0.3)
ax.axhline(0, color='#333333', lw=0.7)
ax.axvline(0, color='#333333', lw=0.7)
lims = max(abs(z).max(), abs(wz).max()) * 1.1
ax.set_xlim(-lims, lims); ax.set_ylim(-lims, lims)
# quadrant labels
ax.text(0.97, 0.97, 'HH', transform=ax.transAxes, ha='right', va='top', fontsize=11, color='#888888', fontweight='bold')
ax.text(0.03, 0.97, 'LH', transform=ax.transAxes, ha='left', va='top', fontsize=11, color='#888888', fontweight='bold')
ax.text(0.03, 0.03, 'LL', transform=ax.transAxes, ha='left', va='bottom', fontsize=11, color='#888888', fontweight='bold')
ax.text(0.97, 0.03, 'HL', transform=ax.transAxes, ha='right', va='bottom', fontsize=11, color='#888888', fontweight='bold')
ax.set_xlabel('Standardized county loss rate (z)')
ax.set_ylabel('Spatial lag of the standardized loss rate (Wz)')
ax.legend(loc='upper left', fontsize=8, frameon=True, framealpha=0.9, bbox_to_anchor=(0.02, 0.85))
I = (z @ wz) / (z @ z)
ax.set_title(f"Moran scatterplot (CACD-v1 county loss, 2010–2020, I={I:.3f})", fontsize=9.8)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_moran_scatter")
plt.close(fig)
print("saved e3_moran_scatter, Moran I (recomputed)=", I)
