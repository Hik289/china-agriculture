"""Map 2010–2020 cropland change across the four provinces using the revised CACD product."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; CROP = f"{BASE}/crop"; BND=f"{BASE}/boundary"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import rasterio
from rasterio.enums import Resampling
import geopandas as gpd

SCALE = 15  # downsample for full-extent display
with rasterio.open(f"{CROP}/CACDv1_2010_region.tif") as s:
    H, Wd = s.height//SCALE, s.width//SCALE
    a0 = s.read(1, out_shape=(H, Wd), resampling=Resampling.nearest)
    bounds = s.bounds
with rasterio.open(f"{CROP}/CACDv1_2020_region.tif") as s:
    a1 = s.read(1, out_shape=(H, Wd), resampling=Resampling.nearest)

nd = 3
crop0 = (a0 == 1); crop1 = (a1 == 1)
valid = (a0 != nd) & (a1 != nd)
cls = np.full(a0.shape, 4, dtype=np.uint8)  # 4 = no-observation
cls[valid & crop0 & crop1] = 0   # stable cropland
cls[valid & crop0 & ~crop1] = 1  # loss
cls[valid & ~crop0 & crop1] = 2  # gain
cls[valid & ~crop0 & ~crop1] = 3 # stable non-cropland

COLORS = {0:'#2E7D32', 1:'#D55E00', 2:'#56B4E9', 3:'#EDEDED', 4:'#FFFFFF'}
LABELS = {0:'Persistent cropland', 1:'Cropland losses', 2:'Cropland gains', 3:'Persistent non-cropland', 4:'Unobserved'}
cmap = mcolors.ListedColormap([COLORS[i] for i in range(5)])
norm = mcolors.BoundaryNorm([-.5,.5,1.5,2.5,3.5,4.5], cmap.N)

prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio")
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

fig, ax = plt.subplots(figsize=(7.6, 6.8))
ax.imshow(cls, extent=extent, origin='upper', cmap=cmap, norm=norm)
prov.boundary.plot(ax=ax, color='#222222', linewidth=0.9, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
legend_elems = [plt.Rectangle((0,0),1,1, facecolor=COLORS[i], edgecolor='#999999', label=LABELS[i]) for i in range(5)]
ax.legend(handles=legend_elems, loc='upper right', fontsize=8.5, frameon=True, framealpha=0.92,
          bbox_to_anchor=(0.99, 0.88))
add_north_arrow(ax, location=(0.92, 0.95))
add_scalebar(ax, length_km=150, location=(0.05, 0.05))
data_year_note(ax, 'CACD-v1, 2010–2020. Display grid is approximately 450 m (native 30 m).')
basemap_note(ax, location=(0.02, 0.98))
ax.set_title('Cropland change (2010–2020, CACD-v1)', fontsize=11.5)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_change_map")
plt.close(fig)
print("saved e2_change_map")
print({LABELS[i]: int((cls==i).sum()) for i in range(5)})
