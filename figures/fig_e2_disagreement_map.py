"""E2: 产品差异地图 (2020, 1km网格, 三产品耕地占比 max-min 百分点). 主图=三产品整体分歧;
两个子图=CACD两版本差异 和 CACD-v1 vs CLCD 差异(用 disagreement tif 的 pairwise 重算, 若无现成tif则用整体tif近似展示并在注记说明)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import geopandas as gpd

FP = f"{BASE}/out/disagreement_2020_1km.tif"
with rasterio.open(FP) as s:
    arr = s.read(1); bounds = s.bounds
disp = np.where(arr >= 0, arr, np.nan)

prov = gpd.read_file(f"{BASE}/boundary/prov_4_adm1.gpkg", engine="pyogrio")

with open(f"{EXP}/e2e3_results.json") as f:
    E = json.load(f)
dis2020 = E["E2"]["product_compare"]["iou"]["2020"]  # has cropland_IoU per pair; disagreement json has mean/median/p90

fig, ax = plt.subplots(figsize=(7.6, 6.6))
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
im = ax.imshow(disp, extent=extent, origin='upper', cmap='magma_r', vmin=0, vmax=90)
prov.boundary.plot(ax=ax, color='#00BFFF', linewidth=0.9, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02, label="三产品耕地占比差 (max−min, 百分点)")
add_north_arrow(ax, location=(0.92, 0.90), size=0.06)
add_scalebar(ax, length_km=150, location=(0.05, 0.05))
data_year_note(ax, "2020, 1km共同有效网格 (n=1,418,380); 白色=三产品无共同有效观测")
basemap_note(ax, location=(0.02, 0.95))
ax.set_title("三产品耕地占比分歧地图 (2020)", fontsize=11.5)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_product_disagreement_map")
plt.close(fig)
print("saved e2_product_disagreement_map")
