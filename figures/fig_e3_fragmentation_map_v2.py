"""Map 2020 cropland fragmentation using the density of connected cropland patches."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage

FP = f"{M.CROP}/CACDv1_2020_region.tif"
GRID = 10000.0
tr, shape, ext = M.make_grid(GRID)


def _density():
    with rasterio.open(FP) as s:
        ft = s.transform; H0, W0 = s.height, s.width; H, W = H0 // 8, W0 // 8
        arr = s.read(1, out_shape=(H, W), resampling=Resampling.nearest)
    crop = arr == 1; del arr
    lab, n = ndimage.label(crop, structure=np.ones((3, 3), int))
    cen = np.array(ndimage.center_of_mass(crop, lab, index=np.arange(1, n + 1)))
    del lab
    a = ft.a * (W0 / W); e = ft.e * (H0 / H)
    lon = ft.c + (cen[:, 1] + 0.5) * a; lat = ft.f + (cen[:, 0] + 0.5) * e
    x, y = M.fwd(lon, lat)
    gx = ((x - ext[0]) / GRID).astype(int); gy = ((ext[3] - y) / GRID).astype(int)
    ok = (gx >= 0) & (gx < shape[1]) & (gy >= 0) & (gy < shape[0])
    cnt = np.zeros(shape, np.float32); np.add.at(cnt, (gy[ok], gx[ok]), 1)
    # Land area ratio in four provinces of the grid (determine), used for margin area correction
    fine = 20
    from rasterio.transform import from_origin
    ftr = from_origin(tr.c, tr.f, GRID / fine, GRID / fine)
    fm = M.prov_mask(ftr, (shape[0] * fine, shape[1] * fine))
    land = fm.reshape(shape[0], fine, shape[1], fine).mean(axis=(1, 3)).astype(np.float32)
    return {"cnt": cnt, "land": land, "n": np.array(n)}


d = M.cache_npz("frag_density_10km", _density)
cnt, land = d["cnt"], d["land"]
valid = land >= 0.25           # Four provinces in the grid > = 25% show only to avoid a small densities of the coastal margin.
dens = np.where(valid, cnt / (land * GRID * GRID / 1e8), np.nan)   # Number of specks / 100 km2
v = dens[np.isfinite(dens) & (dens > 0)]
print("n_patches", int(d["n"]), "cells", np.isfinite(dens).sum(), "zero-share", (dens[np.isfinite(dens)] == 0).mean().round(3),
      "pcts", np.percentile(v, [10, 25, 50, 75, 90, 99]).round(1), "max", v.max().round(1))
qs = np.percentile(v, [20, 40, 60, 80])
qs = np.unique(np.round(qs, 0))
bounds = np.r_[0, qs, np.ceil(v.max())]
print("class bounds", bounds)
NCL = len(bounds) - 1
cols = plt.get_cmap("viridis_r")(np.linspace(0.05, 0.92, NCL))
cmap = mcolors.ListedColormap(cols); cmap.set_bad(alpha=0)
norm = mcolors.BoundaryNorm(bounds, NCL)
# Display: 10 km statistical value spreads to 1 km grid and hides on the four provincial boundaries (avoids the edge grid from reaching four provinces)
UP = 10
dens_up = np.kron(np.nan_to_num(dens, nan=-1), np.ones((UP, UP), np.float32))
tr1 = rasterio.transform.from_origin(tr.c, tr.f, GRID / UP, GRID / UP)
m1 = M.prov_mask(tr1, dens_up.shape)
dens_up = np.where(m1 & (dens_up >= 0), dens_up, np.nan)
disp = np.where(dens_up > 0, dens_up, np.nan)
zero = np.where(m1 & ~(dens_up > 0), 1, np.nan)    # No spots in the four governorates (with less than 25% of the coast's edge)

ZOOM = (115.0, 116.0, 26.5, 27.5)
zext, _ = M.lonlat_box_extent(*ZOOM)
zpad = 0.0
ztr, zshape, zext2 = M.make_grid(30.0, ext=zext)


def _zoom():
    out = M.warp_file(FP, ztr, zshape, Resampling.nearest, src_nodata=3, dst_nodata=3, dtype="uint8")
    cls = np.full(zshape, 2, np.uint8); cls[out == 1] = 1; cls[out == 3] = 3
    cls[~M.prov_mask(ztr, zshape)] = 0
    return {"cls": cls}


zc = M.cache_npz("frag_zoom_jx_30m", _zoom)["cls"]

W = M.FULL_W_CM
aw = 8.4; ah = aw / M.extent_aspect(ext)
bw = ah * (zext2[1] - zext2[0]) / (zext2[3] - zext2[2])
L = 1.0; G = 0.9
H = 2.5 + ah + 0.55
fig = M.new_fig(W, H)
ax = M.add_ax_cm(fig, L, 2.5, aw, ah)
M.base_map(ax, ext)
M.imshow_grid(ax, zero, ext, cmap=mcolors.ListedColormap(["#F2F2F2"]), vmin=0, vmax=2)
M.imshow_grid(ax, disp, ext, cmap=cmap, norm=norm)
M.draw_bounds(ax, county=False, prov_lw=0.6)
M.add_graticule(ax, step=2)
M.add_prov_labels(ax, override={"Jiangxi": (116.0, 28.75)})
M.add_north(ax)
M.add_scalebar(ax, km=200)
M.add_scs_inset(ax)
M.add_lonlat_box(ax, *ZOOM, color="#FFFFFF", lw=3.0)
M.add_lonlat_box(ax, *ZOOM, color=M.OKABE["vermillion"], lw=1.6, label="(b)", label_lonlat=(116.12, 27.0), fs=M.FS_BODY, ha="left", va="center")
M.panel_label(ax, '(a) Patch density (10 km grid)')

bx = M.add_ax_cm(fig, L + aw + G, 2.5, min(bw, W - L - aw - G - 0.25), ah)
M.base_map(bx, zext2, land4=False)
COLS2 = [M.OKABE["green"], M.C["nonCrop"], "#FFFFFF"]
M.imshow_grid(bx, np.ma.masked_equal(zc, 0), zext2, cmap=mcolors.ListedColormap(COLS2),
              norm=mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3))
M.draw_bounds(bx, county=True, prov_lw=0.8, county_lw=0.4)
M.add_graticule(bx, step=0.5, lon_range=(114, 117), lat_range=(26, 28), decimals=1)
M.add_north(bx, loc=(0.08, 0.80), size=0.09)
M.add_scalebar(bx, km=20, loc=(0.05, 0.05), h_frac=0.015)
M.panel_label(bx, '(b) Jiangxi hills (30 m)')
bx.text(0.97, 0.96, 'Jiangxi', transform=bx.transAxes, ha="right", va="top", fontsize=M.FS_BODY, fontweight="bold", zorder=14,
        path_effects=[__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2.2, foreground="white")])
bx.legend(handles=M.legend_patches([('Cropland', COLS2[0]), ('Non-cropland', COLS2[1])]), loc="lower right",
          frameon=True, framealpha=0.9, edgecolor="#999999", handlelength=1.2, borderpad=0.4)

tl = [f"{b:g}" for b in bounds[:-1]] + [f"{bounds[-1]:g} (max)"]
M.add_cbar(fig, [L / W, 1.25 / H, aw / W, 0.28 / H], plt.cm.ScalarMappable(norm=norm, cmap=cmap),
           'Patches per 100 km² (quintiles)', ticks=bounds, ticklabels=tl)
fig.legend(handles=M.legend_patches([('No cropland patches', "#F2F2F2")]), loc="center left",
           bbox_to_anchor=((L + aw + G) / W, 1.42 / H), frameon=False, handlelength=1.2)
M.data_note(fig, 'Data: CACD-v1 (2020). (a) Centroids of 8-connected components on a ~240 m grid; (b) native 30 m.', y_cm=0.12)
M.save(fig, "e3_fragmentation_map")
