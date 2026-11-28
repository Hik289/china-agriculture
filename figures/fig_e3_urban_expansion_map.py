"""Compare CLCD cropland-to-built-up conversion in the Pearl River Delta and elsewhere in the study area."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; CROP = f"{BASE}/crop"; BND = f"{BASE}/boundary"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds, calculate_default_transform, reproject
import geopandas as gpd

# CLCD native CRS is a custom Albers equal-area projection (meters), unlike CACD (EPSG:4326).
# Reproject to EPSG:4326 for display so this map is consistent with all other figures
# (GADM boundaries in degrees, shared scalebar/north-arrow helpers assume lon/lat axes).
DST_CRS = "EPSG:4326"
SCALE = 12
def load_reprojected(fp):
    with rasterio.open(fp) as s:
        H, Wd = s.height//SCALE, s.width//SCALE
        src_arr = s.read(1, out_shape=(H, Wd), resampling=Resampling.nearest)
        src_transform = rasterio.transform.Affine(s.transform.a*SCALE, 0, s.transform.c,
                                                    0, s.transform.e*SCALE, s.transform.f)
        dst_transform, dst_w, dst_h = calculate_default_transform(
            s.crs, DST_CRS, Wd, H, *rasterio.transform.array_bounds(H, Wd, src_transform))
        dst_arr = np.zeros((dst_h, dst_w), dtype=src_arr.dtype)
        reproject(src_arr, dst_arr, src_transform=src_transform, src_crs=s.crs,
                  dst_transform=dst_transform, dst_crs=DST_CRS, resampling=Resampling.nearest)
        dst_bounds = rasterio.transform.array_bounds(dst_h, dst_w, dst_transform)  # (left,bottom,right,top)
    return dst_arr, dst_bounds

a0, b0 = load_reprojected(f"{CROP}/CLCD_2010_region.tif")
a1, b1 = load_reprojected(f"{CROP}/CLCD_2020_region.tif")
# crop to common overlap (shapes may differ by a row/col due to reprojection)
H = min(a0.shape[0], a1.shape[0]); Wd = min(a0.shape[1], a1.shape[1])
a0 = a0[:H, :Wd]; a1 = a1[:H, :Wd]
bounds = type('B', (), {'left': b0[0], 'bottom': b0[1], 'right': b0[2], 'top': b0[3]})()
clcd_crs = DST_CRS

# CLCD classes: 1=cropland, 8=impervious, nodata=0
crop0 = (a0 == 1); built1 = (a1 == 8)
valid = (a0 != 0) & (a1 != 0)
transition = valid & crop0 & built1  # cropland -> built-up

cls = np.zeros(a0.shape, dtype=np.uint8)  # 0=other valid, 1=transition, 2=no-data
cls[valid] = 0
cls[transition] = 1
cls[~valid] = 2

COLORS = {0:'#EDEDED', 1:'#D55E00', 2:'#FFFFFF'}
cmap = mcolors.ListedColormap([COLORS[i] for i in range(3)])
norm = mcolors.BoundaryNorm([-.5,.5,1.5,2.5], cmap.N)

prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio")  # already EPSG:4326
extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

# Pearl River Delta (Bead Triangle) approx finding box for Guydong core cities (lon/lat, WGS84)
PRD_BOX = (112.7, 22.3, 114.6, 23.7)  # lon_min, lat_min, lon_max, lat_max

fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.0))
ax1 = axes[0]
ax1.imshow(cls, extent=extent, origin='upper', cmap=cmap, norm=norm, interpolation='nearest')
prov.boundary.plot(ax=ax1, color='#222222', linewidth=0.8, zorder=5)
# PRD outline box (lon/lat, matches reprojected display CRS now)
from matplotlib.patches import Rectangle
px0, py0, px1, py1 = PRD_BOX
ax1.add_patch(Rectangle((px0, py0), px1-px0, py1-py0,
                          fill=False, edgecolor='#0072B2', linewidth=1.8, zorder=6, linestyle='--'))
ax1.text(px1 + 0.02*(extent[1]-extent[0]), (py0+py1)/2, 'Pearl River Delta\n(comparison area)', fontsize=8, color='#0072B2',
          fontweight='bold', va='center')
ax1.set_xticks([]); ax1.set_yticks([])
legend_elems = [plt.Rectangle((0,0),1,1, facecolor=COLORS[1], label='Cropland to built-up land (2010–2020)'),
                plt.Rectangle((0,0),1,1, facecolor=COLORS[0], edgecolor='#999999', label='Other valid cells')]
ax1.legend(handles=legend_elems, loc='upper right', fontsize=7.8, frameon=True, framealpha=0.92,
           bbox_to_anchor=(0.99, 0.90))
add_north_arrow(ax1, location=(0.90, 0.96), size=0.06)
add_scalebar(ax1, length_km=150, location=(0.05, 0.05))
data_year_note(ax1, 'CLCD, 2010–2020. Reprojected from Albers to WGS84 and downsampled for display.')
basemap_note(ax1, location=(0.02, 0.98))
ax1.set_title('(a) Cropland converted to built-up land', fontsize=10.5)

# (b) zoomed PRD detail: crop directly from already-reprojected (EPSG:4326) display arrays
# (full-res would need separate high-res reprojection; for a locator-style zoom this
#  downsampled crop is sufficient — labelled as such, not claimed as 30m detail here).
res_lon = (bounds.right - bounds.left) / Wd
res_lat = (bounds.top - bounds.bottom) / H
col0 = int((PRD_BOX[0] - bounds.left) / res_lon); col1 = int((PRD_BOX[2] - bounds.left) / res_lon)
row0 = int((bounds.top - PRD_BOX[3]) / res_lat); row1 = int((bounds.top - PRD_BOX[1]) / res_lat)
clsl = cls[max(row0,0):row1, max(col0,0):col1]
ax2 = axes[1]
ext2 = [PRD_BOX[0], PRD_BOX[2], PRD_BOX[1], PRD_BOX[3]]
ax2.imshow(clsl, extent=ext2, origin='upper', cmap=cmap, norm=norm, interpolation='nearest')
ax2.set_xticks([]); ax2.set_yticks([])
add_scalebar(ax2, length_km=30, location=(0.05, 0.05))
add_north_arrow(ax2, location=(0.90, 0.90), size=0.07)
ax2.set_title('(b) Detail of the Pearl River Delta', fontsize=10.5)

fig.suptitle('Urban expansion and cropland conversion', fontsize=12, y=1.0)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_urban_expansion_map")
plt.close(fig)
print("saved e3_urban_expansion_map")
print("PRD-window transition cells:", int((cls[max(row0,0):row1, max(col0,0):col1]==1).sum()),
      "/ full transition cells:", int(transition.sum()))
