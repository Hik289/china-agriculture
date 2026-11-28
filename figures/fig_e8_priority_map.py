"""Map the top 5% of cells in the change-verification and disagreement-survey rankings."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import rasterio
import geopandas as gpd

d = np.load(f"{CFG.E8_DIR}/e8_grids.npz")
P = d["P"]; Q = d["Q"]; common = d["common"]

with rasterio.open(f"{BASE}/out/disagreement_2020_1km.tif") as s:
    bounds = s.bounds
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
prov = gpd.read_file(f"{BASE}/boundary/prov_4_adm1.gpkg", engine="pyogrio")

def topk_mask(arr, mask, pct):
    vals = arr[mask]
    if len(vals) == 0: return np.zeros_like(arr, dtype=bool)
    thresh = np.percentile(vals, 100 - pct)
    out = np.zeros_like(arr, dtype=bool)
    out[mask] = arr[mask] >= thresh
    return out

P_top = topk_mask(P, common, 5)
Q_top = topk_mask(Q, common, 5)

fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.2))

# (a) P priority continuous + top5% outline
ax = axes[0]
disp_p = np.where(common, P, np.nan)
im = ax.imshow(disp_p, extent=extent, origin='upper', cmap='YlOrRd', vmin=0, vmax=1)
prov.boundary.plot(ax=ax, color='#00BFFF', linewidth=0.7, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02, label='Change-verification priority (P)')
ax.set_title('(a) Change verification (P)', fontsize=10.5)

# (b) Q priority
ax = axes[1]
disp_q = np.where(common, Q, np.nan)
im = ax.imshow(disp_q, extent=extent, origin='upper', cmap='PuBu', vmin=0, vmax=1)
prov.boundary.plot(ax=ax, color='#D55E00', linewidth=0.7, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02, label='Disagreement-investigation priority (Q = U)')
ax.set_title('(b) Disagreement investigation (Q)', fontsize=10.5)

# (c) overlay top5% P vs top5% Q vs both
ax = axes[2]
overlay = np.full(P.shape, 0, dtype=np.uint8)  # 0=other
overlay[common & ~P_top & ~Q_top] = 0
overlay[P_top & ~Q_top] = 1
overlay[Q_top & ~P_top] = 2
overlay[P_top & Q_top] = 3
overlay_disp = np.where(common, overlay, 4)
COLORS = {0:'#F0F0F0', 1:'#D55E00', 2:'#0072B2', 3:'#8E44AD', 4:'#FFFFFF'}
cmap = mcolors.ListedColormap([COLORS[i] for i in range(5)])
norm = mcolors.BoundaryNorm([-.5,.5,1.5,2.5,3.5,4.5], cmap.N)
ax.imshow(overlay_disp, extent=extent, origin='upper', cmap=cmap, norm=norm)
prov.boundary.plot(ax=ax, color='#222222', linewidth=0.7, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
legend_elems = [plt.Rectangle((0,0),1,1, color=COLORS[1], label='Top 5% for P only'),
                plt.Rectangle((0,0),1,1, color=COLORS[2], label='Top 5% for Q only'),
                plt.Rectangle((0,0),1,1, color=COLORS[3], label='P∩Q top5%'),
                plt.Rectangle((0,0),1,1, color=COLORS[0], edgecolor='#999999', label='Other cells')]
ax.legend(handles=legend_elems, loc='upper right', fontsize=7.5, frameon=True, framealpha=0.92,
          bbox_to_anchor=(0.99, 0.90))
ax.set_title(f"(c) Top 5% for P and Q (IoU={np.sum(P_top&Q_top)/max(np.sum(P_top|Q_top),1):.3f})", fontsize=10.2)

for ax in axes:
    add_north_arrow(ax, location=(0.90, 0.90), size=0.07)
    add_scalebar(ax, length_km=150, location=(0.05, 0.05))
data_year_note(axes[0], '1 km grid, 669,527 shared valid cells')
basemap_note(axes[0], location=(0.02, 0.95))
fig.suptitle('Cropland verification priorities: stable change and product disagreement', fontsize=12.5, y=1.0)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e8_priority_map")
plt.close(fig)
print("saved e8_priority_map")
