"""Map differences between the two CACD releases and between the revised CACD release and CLCD."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; CROP = f"{BASE}/crop"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
import geopandas as gpd

PRODUCTS = {"CACDv1":{"cv":[1],"nd":3}, "CACDorig":{"cv":[1],"nd":255}, "CLCD":{"cv":[1],"nd":0}}
BBOX = (104.3, 18.0, 118.6, 30.2); RES = 1/111.32
left, bottom, right, top = BBOX
w = int(np.ceil((right-left)/RES)); h = int(np.ceil((top-bottom)/RES))
tr = from_origin(left, top, RES, RES)

def frac_on_grid(prod, year):
    meta = PRODUCTS[prod]
    fp = f"{CROP}/{prod}_{year}_region.tif"
    with rasterio.open(fp) as s:
        a = s.read(1)
        cf = np.zeros((h, w), "float32"); vf = np.zeros((h, w), "float32")
        reproject(np.isin(a, meta["cv"]).astype("float32"), cf, src_transform=s.transform, src_crs=s.crs,
                  dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average)
        reproject((a != meta["nd"]).astype("float32"), vf, src_transform=s.transform, src_crs=s.crs,
                  dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average)
    return cf, vf

print("computing CACDv1 2020...")
cf_v1, vf_v1 = frac_on_grid("CACDv1", 2020)
print("computing CACDorig 2020...")
cf_orig, vf_orig = frac_on_grid("CACDorig", 2020)
print("computing CLCD 2020...")
cf_clcd, vf_clcd = frac_on_grid("CLCD", 2020)

valid_vo = (vf_v1 > 0.5) & (vf_orig > 0.5)
valid_vc = (vf_v1 > 0.5) & (vf_clcd > 0.5)
diff_vo = np.where(valid_vo, np.abs(cf_v1 - cf_orig) * 100, np.nan)
diff_vc = np.where(valid_vc, np.abs(cf_v1 - cf_clcd) * 100, np.nan)

prov = gpd.read_file(f"{BASE}/boundary/prov_4_adm1.gpkg", engine="pyogrio")
extent = [left, right, bottom, top]

fig, axes = plt.subplots(1, 2, figsize=(12.0, 6.2))
titles = ['(a) Updated vs. original CACD', '(b) Updated CACD vs. CLCD']
for ax, diff, title in zip(axes, [diff_vo, diff_vc], titles):
    im = ax.imshow(diff, extent=extent, origin='upper', cmap='magma_r', vmin=0, vmax=90)
    prov.boundary.plot(ax=ax, color='#00BFFF', linewidth=0.8, zorder=5)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.65, pad=0.02, label='Absolute difference (percentage points)')
    ax.set_title(title, fontsize=10.5)
for ax in axes:
    add_north_arrow(ax, location=(0.90, 0.90), size=0.07)
    add_scalebar(ax, length_km=150, location=(0.05, 0.05))
data_year_note(axes[0], '2020, 1 km grid')
basemap_note(axes[0], location=(0.02, 0.95))
fig.suptitle('Pairwise cropland fraction differences (2020)', fontsize=12, y=1.0)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_pairwise_disagreement_map")
plt.close(fig)
print("saved e2_pairwise_disagreement_map")
