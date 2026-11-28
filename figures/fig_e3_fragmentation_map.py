"""Map cropland patch density from resampled 2020 revised CACD data."""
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
from scipy import ndimage
import geopandas as gpd

FP = f"{CROP}/CACDv1_2020_region.tif"
with rasterio.open(FP) as s:
    full_transform = s.transform; full_bounds = s.bounds; full_crs = s.crs
    H0, W0 = s.height, s.width
    scale = 8  # 30m*8 ~= 240m (close to 250m) for CCL feasibility
    H, Wd = H0 // scale, W0 // scale
    arr = s.read(1, out_shape=(H, Wd), resampling=Resampling.nearest)
    nd = 3
crop_mask = (arr == 1)

# Connected-component labeling at ~240m resolution (8-connectivity)
structure = np.ones((3,3), dtype=int)
labels, n_patches = ndimage.label(crop_mask, structure=structure)
print(f"n_patches (240m CCL) = {n_patches}")

# pixel area at this resolution (equirectangular approx, lat-dependent)
res_deg = full_transform.a * scale
lat_top = full_bounds.top
# approximate per-row km2; use mean latitude for simplicity in this summary map
lat_mid = (full_bounds.top + full_bounds.bottom) / 2
km_per_deg_lat = 111.32
km_per_deg_lon = 111.32 * np.cos(np.radians(lat_mid))
pix_area_km2 = res_deg * km_per_deg_lat * res_deg * km_per_deg_lon

# patch sizes
patch_sizes = ndimage.sum(crop_mask, labels, index=np.arange(1, n_patches+1)) * pix_area_km2
centroids = ndimage.center_of_mass(crop_mask, labels, index=np.arange(1, n_patches+1))  # (row,col)

# Aggregate to 1km grid for patch density map
RES_1KM_DEG = 1/111.32
left, bottom, right, top = full_bounds.left, full_bounds.bottom, full_bounds.right, full_bounds.top
gw = int(np.ceil((right-left)/RES_1KM_DEG)); gh = int(np.ceil((top-bottom)/RES_1KM_DEG))
grid_count = np.zeros((gh, gw), dtype=np.float64)
grid_area = np.zeros((gh, gw), dtype=np.float64)

# downsampled-raster transform at `scale`
ds_transform = rasterio.transform.Affine(full_transform.a*scale, 0, full_transform.c,
                                          0, full_transform.e*scale, full_transform.f)
for idx, (r, c) in enumerate(centroids):
    lon = ds_transform.c + c * ds_transform.a
    lat = ds_transform.f + r * ds_transform.e
    gx = int((lon - left) / RES_1KM_DEG)
    gy = int((top - lat) / RES_1KM_DEG)
    if 0 <= gy < gh and 0 <= gx < gw:
        grid_count[gy, gx] += 1
        grid_area[gy, gx] += patch_sizes[idx]

# patch density per km2 of cell-area (1km grid cell ~1km2 near equator-adj by lat, approx constant for display)
density = grid_count  # patches per ~1km2 cell (already per unit cell)
density_masked = np.where(grid_count > 0, density, np.nan)

fig = plt.figure(figsize=(12.5, 6.0))
ax1 = fig.add_subplot(1, 2, 1)
prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio")
extent = [left, right, bottom, top]
vmax = np.nanpercentile(density_masked, 95)
im = ax1.imshow(density_masked, extent=extent, origin='upper', cmap='YlGnBu', vmin=0, vmax=vmax,
                 interpolation='nearest')
prov.boundary.plot(ax=ax1, color='#222222', linewidth=0.9)
ax1.set_xticks([]); ax1.set_yticks([])
cbar = fig.colorbar(im, ax=ax1, shrink=0.7, pad=0.02, label='Patches per approximately 1 km grid cell')
add_north_arrow(ax1, location=(0.92, 0.90))
add_scalebar(ax1, length_km=150, location=(0.05, 0.05))
data_year_note(ax1, 'CACD-v1 2020. Components from a 240 m grid, aggregated to 1 km.')
basemap_note(ax1, location=(0.02, 0.95))
ax1.set_title('(a) Cropland patch density (1 km)', fontsize=10.5)

# ---------------- (b) zoomed 30m local detail: Jiangxi hilly area ----------------
jx_window_lonlat = (115.0, 116.0, 26.5, 27.5)  # Hill region (Jiangxi, approximate)
with rasterio.open(FP) as s:
    win = rasterio.windows.from_bounds(jx_window_lonlat[0], jx_window_lonlat[2],
                                        jx_window_lonlat[1], jx_window_lonlat[3], s.transform)
    local = s.read(1, window=win)
    local_transform = s.window_transform(win)
disp = np.where(local == 1, 1, np.where(local == nd, 2, 0))
cmap2 = mcolors.ListedColormap(['#EDEDED', '#2E7D32', '#FFFFFF'])
norm2 = mcolors.BoundaryNorm([-0.5,0.5,1.5,2.5], cmap2.N)
ax2 = fig.add_subplot(1, 2, 2)
ext2 = [jx_window_lonlat[0], jx_window_lonlat[1], jx_window_lonlat[2], jx_window_lonlat[3]]
ax2.imshow(disp, extent=ext2, origin='upper', cmap=cmap2, norm=norm2, interpolation='nearest')
ax2.set_xticks([]); ax2.set_yticks([])
add_scalebar(ax2, length_km=20, location=(0.05, 0.05))
add_north_arrow(ax2, location=(0.90, 0.88), size=0.07)
ax2.set_title("(b) Detail of Jiangxi's hills (native 30 m)", fontsize=10.5)
legend_elems = [plt.Rectangle((0,0),1,1, color='#2E7D32', label='Cropland'),
                plt.Rectangle((0,0),1,1, color='#EDEDED', label='Non-cropland')]
ax2.legend(handles=legend_elems, loc='lower right', fontsize=8, frameon=True, framealpha=0.9)

fig.suptitle('Cropland fragmentation: provincial overview and local detail', fontsize=12, y=1.0)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_fragmentation_map")
plt.close(fig)
print("saved e3_fragmentation_map")
