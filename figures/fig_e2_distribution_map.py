"""Plot cropland extent across mapped years and products with consistent symbols."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; OUT = CFG.FIG_DIR; CROP = f"{BASE}/crop"; BND = f"{BASE}/boundary"
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import rasterio
from rasterio.enums import Resampling
import geopandas as gpd

PRODUCTS = {"CACDv1":{"cv":[1],"nd":3}, "CACDorig":{"cv":[1],"nd":255}, "CLCD":{"cv":[1],"nd":0}}
PROD_ORDER = ["CACDv1","CACDorig","CLCD"]
PROD_ZH = {"CACDv1":"CACD-v1","CACDorig":'Original CACD',"CLCD":"CLCD"}
YEARS = [1990,2000,2010,2020,2021]
SCALE = 20  # downsample factor -> ~5.4km equiv for display (fast, full-extent legible)

prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio")

def load_ds(prod, year):
    fp = f"{CROP}/{prod}_{year}_region.tif"
    with rasterio.open(fp) as s:
        h2, w2 = s.height//SCALE, s.width//SCALE
        arr = s.read(1, out_shape=(h2, w2), resampling=Resampling.nearest)
        bounds = s.bounds
    return arr, bounds

# color scheme: 0=non-crop(light gray), 1=crop(green), 2=nodata(white)
cmap = mcolors.ListedColormap(['#EDEDED', '#2E7D32', '#FFFFFF'])
bounds_cmap = [-0.5, 0.5, 1.5, 2.5]
norm = mcolors.BoundaryNorm(bounds_cmap, cmap.N)

fig, axes = plt.subplots(3, 5, figsize=(13.5, 8.2))
for i, prod in enumerate(PROD_ORDER):
    meta = PRODUCTS[prod]
    for j, year in enumerate(YEARS):
        ax = axes[i, j]
        if prod == "CLCD" and year == 2021:
            ax.set_facecolor('#f7f7f7')
            ax.text(0.5, 0.5, 'No data\nNo CLCD observations for 2021', ha='center', va='center', fontsize=8, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0: ax.set_ylabel(PROD_ZH[prod], fontsize=10, fontweight='bold')
            continue
        arr, bnd = load_ds(prod, year)
        disp = np.full(arr.shape, 0, dtype=np.uint8)
        disp[np.isin(arr, meta["cv"])] = 1
        disp[arr == meta["nd"]] = 2
        extent = [bnd.left, bnd.right, bnd.bottom, bnd.top]
        ax.imshow(disp, cmap=cmap, norm=norm, extent=extent, origin='upper')
        prov.boundary.plot(ax=ax, color='#555555', linewidth=0.4)
        ax.set_xlim(bnd.left, bnd.right); ax.set_ylim(bnd.bottom, bnd.top)
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0: ax.set_title(str(year), fontsize=10, fontweight='bold')
        if j == 0: ax.set_ylabel(PROD_ZH[prod], fontsize=10, fontweight='bold')
        if i == 0 and j == 0:
            add_north_arrow(ax, location=(0.90, 0.88), size=0.06)
        if i == 2 and j == 0:
            add_scalebar(ax, length_km=200, location=(0.05, 0.05))

legend_elems = [plt.Rectangle((0,0),1,1, color='#2E7D32', label='Cropland'),
                plt.Rectangle((0,0),1,1, color='#EDEDED', label='Non-cropland'),
                plt.Rectangle((0,0),1,1, color='#FFFFFF', edgecolor='#999999', label='Unobserved')]
fig.legend(handles=legend_elems, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.015), frameon=False, fontsize=9)
fig.suptitle('Cropland distribution by product and year (1990–2021)', fontsize=12, y=0.995)
fig.text(0.5, -0.025, 'Boundaries: GADM 4.1. EPSG:4326 coordinates. Approximate 6 km display grid (native 30 m).',
         ha='center', fontsize=7, color='#555555')
fig.tight_layout(rect=[0, 0.06, 1, 0.97])
savefig_all(fig, f"{OUT}/e2_cropland_distribution_map")
plt.close(fig)
print("saved e2_cropland_distribution_map")
