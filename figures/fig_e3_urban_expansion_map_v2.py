"""E3 v2: 城镇扩张 — CLCD 耕地(1)→不透水面(8) 2010→2020. 规范见 mapstyle_v2.
(a) 四省全图 (CLCD 原生 Albers lon_0=105 -> 统一 Albers lon_0=110, 最近邻), 珠三角框 (112.7–114.6°E, 22.3–23.7°N);
    为在全省尺度可见, 显示网格 1 km: 网格内若有转化像元即标为"转化" (由 30 m 最近邻抽样至 ~250 m 后取 max 聚合).
(b) 珠三角局部 (100 m 显示网格, 由 30 m 最近邻抽样), 标出广州、深圳, 加经纬网.
南海诸岛附图仅为示意, 投稿时替换为国家标准地图服务带审图号的底图。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import rasterio
from rasterio.enums import Resampling

PRD = (112.7, 114.6, 22.3, 23.7)
FINE = 250.0
tr, shape, ext = M.make_grid(FINE)
AGG = 4                                # 250 m -> 1 km
pext, _ = M.lonlat_box_extent(*PRD)
ztr, zshape, zext = M.make_grid(100.0, ext=pext)


def _cls(trx, shx, res):
    out = []
    for yr in (2010, 2020):
        raw, stt, scrs = M.read_decimated(f"{M.CROP}/CLCD_{yr}_region.tif", res)
        out.append(M.warp_array(raw, stt, scrs, trx, shx, Resampling.nearest, dst_nodata=0)); del raw
    a0, a1 = out
    m = M.prov_mask(trx, shx)
    cls = np.zeros(shx, np.uint8)
    valid = m & (a0 != 0) & (a1 != 0)
    cls[valid] = 1
    cls[valid & (a0 == 1) & (a1 == 8)] = 2
    cls[m & ~valid] = 3
    return cls


def _full():
    c = _cls(tr, shape, FINE)
    h, w = (shape[0] // AGG) * AGG, (shape[1] // AGG) * AGG
    c = c[:h, :w].reshape(h // AGG, AGG, w // AGG, AGG)
    tr_any = (c == 2).any(axis=(1, 3)); val = (c == 1).any(axis=(1, 3)) | tr_any
    nod = (c == 3).all(axis=(1, 3))
    out = np.zeros(tr_any.shape, np.uint8)
    out[val] = 1; out[tr_any] = 2; out[nod] = 3
    from rasterio.transform import from_origin
    out[~M.prov_mask(from_origin(tr.c, tr.f, FINE * AGG, FINE * AGG), out.shape)] = 0   # 1 km 格中心不在四省内 -> 不显示
    return {"cls": out}


def _zoom():
    return {"cls": _cls(ztr, zshape, 100.0)}


full = M.cache_npz("urban_clcd_full_1km_m", _full)["cls"]
x0, _, _, y1 = ext
fext = (x0, x0 + full.shape[1] * FINE * AGG, y1 - full.shape[0] * FINE * AGG, y1)
zc = M.cache_npz("urban_clcd_prd_100m", _zoom)["cls"]
print("full transition cells(1km)", int((full == 2).sum()), "zoom transition cells(100m)", int((zc == 2).sum()))

COL = ["#FAFAF7", M.OKABE["vermillion"], "#BDBDBD"]
cmap = mcolors.ListedColormap(COL); norm = mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3)

W = M.FULL_W_CM
aw = 8.3; ah = aw / M.extent_aspect(ext)
bw = W - 1.0 - aw - 0.9 - 0.25
bh = bw * (zext[3] - zext[2]) / (zext[1] - zext[0])
BOT = 1.0
H = BOT + ah + 0.55
fig = M.new_fig(W, H)
ax = M.add_ax_cm(fig, 1.0, BOT, aw, ah)
M.base_map(ax, ext)
M.imshow_grid(ax, np.ma.masked_equal(full, 0), fext, cmap=cmap, norm=norm)
M.draw_bounds(ax, county=False, prov_lw=0.6)
M.add_graticule(ax, step=2)
M.add_prov_labels(ax, override={"Guangdong": (115.5, 24.0)})
M.add_north(ax)
M.add_scalebar(ax, km=200)
M.add_scs_inset(ax)
# 珠三角框; 标签放在框外上方 (不压框线)
M.add_lonlat_box(ax, *PRD, color=M.OKABE["blue"], lw=1.2, label="珠三角", label_lonlat=(113.65, 24.15),
                 fs=M.FS_BODY, ha="center", va="bottom")
M.panel_label(ax, "(a) 四省耕地转建设用地（1 km 网格）")

bx = M.add_ax_cm(fig, 1.0 + aw + 0.9, BOT + ah - bh, bw, bh)
M.base_map(bx, zext, land4=False)
M.imshow_grid(bx, np.ma.masked_equal(zc, 0), zext, cmap=cmap, norm=norm)
M.draw_bounds(bx, county=True, prov_lw=0.8, county_lw=0.3)
M.add_graticule(bx, step=0.5, lon_range=(112, 115.5), lat_range=(21.5, 24.5), decimals=1)
for name, lon, lat, dx, dy in [("广州", 113.264, 23.129, 0, 0.12), ("深圳", 114.058, 22.543, 0.05, 0.12)]:
    px, py = M.fwd(lon, lat); tx, ty = M.fwd(lon + dx, lat + dy)
    bx.plot(px, py, marker="o", ms=4.5, mfc="white", mec="black", mew=1.0, zorder=13)
    bx.text(tx, ty, name, fontsize=M.FS_BODY, fontweight="bold", ha="center", va="bottom", zorder=13,
            path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
M.add_north(bx, loc=(0.92, 0.72), size=0.12)
M.add_scalebar(bx, km=40, loc=(0.05, 0.06), h_frac=0.02)
for s in bx.spines.values():
    s.set_color(M.OKABE["blue"]); s.set_linewidth(1.2)
M.panel_label(bx, "(b) 珠三角局部（100 m 网格）")

fig.legend(handles=M.legend_patches([("耕地→建设用地", COL[1]), ("其他有效区域", COL[0]), ("无观测", COL[2])]),
           loc="upper left", bbox_to_anchor=((1.0 + aw + 0.9) / W, (BOT + ah - bh - 0.5) / H), ncol=1,
           frameon=False, handlelength=1.3)
M.data_note(fig, "数据：CLCD，2010→2020 年（耕地 → 不透水面）；(a) 1 km 网格内含转化即标注；(b) 100 m 最近邻抽样", y_cm=0.12)
M.save(fig, "e3_urban_expansion_map")
