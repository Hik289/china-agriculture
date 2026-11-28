"""E2 v2: 耕地变化地图 (CACD-v1, 2010→2020), 掩膜到四省, 五类图例. 规范见 mapstyle_v2.
南海诸岛附图仅为示意, 投稿时替换为国家标准地图服务带审图号的底图。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.colors as mcolors
from rasterio.warp import Resampling

RES = 500.0
tr, shape, ext = M.make_grid(RES)
ND = M.PRODUCTS["CACDv1"]["nd"]


def _build():
    out = []
    for yr in (2010, 2020):
        raw, stt, scrs = M.read_decimated(f"{M.CROP}/CACDv1_{yr}_region.tif", RES)
        out.append(M.warp_array(raw, stt, scrs, tr, shape, Resampling.nearest, dst_nodata=ND))
        del raw
    a0, a1 = out
    m = M.prov_mask(tr, shape)
    valid = (a0 != ND) & (a1 != ND)
    c0, c1 = a0 == 1, a1 == 1
    cls = np.zeros(shape, np.uint8)               # 0 = 四省外
    cls[m & valid & c0 & c1] = 1                  # 稳定耕地
    cls[m & valid & ~c0 & c1] = 2                 # 新增
    cls[m & valid & c0 & ~c1] = 3                 # 退出
    cls[m & valid & ~c0 & ~c1] = 4                # 稳定非耕地
    cls[m & ~valid] = 5                           # 无观测
    return {"cls": cls}


cls = M.cache_npz(f"chg_CACDv1_2010_2020_{int(RES)}m", _build)["cls"]
LAB = ["稳定耕地", "新增耕地", "退出耕地", "稳定非耕地", "无观测"]
COL = [M.OKABE["green"], M.OKABE["blue"], M.OKABE["vermillion"], M.C["nonCrop"], "#FFFFFF"]
print({LAB[k - 1]: int((cls == k).sum()) for k in range(1, 6)})
cmap = mcolors.ListedColormap(COL)
norm = mcolors.BoundaryNorm(np.arange(0.5, 6.5), 5)

W = 11.5
aw = 10.2; ah = aw / M.extent_aspect(ext)
H = 1.9 + ah + 0.25
fig = M.new_fig(W, H)
ax = M.add_ax_cm(fig, 1.0, 1.9, aw, ah)
M.base_map(ax, ext)
M.imshow_grid(ax, np.ma.masked_equal(cls, 0), ext, cmap=cmap, norm=norm)
M.draw_bounds(ax, county=True, county_lw=0.15)
M.add_graticule(ax, step=2)
M.add_prov_labels(ax)
M.add_north(ax)
M.add_scalebar(ax, km=200)
M.add_scs_inset(ax)
fig.legend(handles=M.legend_patches(list(zip(LAB, COL))), loc="center", bbox_to_anchor=(0.5, 0.95 / H),
           ncol=5, frameon=False, handlelength=1.3, columnspacing=1.0, title=None)
M.data_note(fig, "数据：CACD-v1，2010→2020 年；显示网格 500 m（30 m 产品最近邻抽样）", y_cm=0.12)
M.save(fig, "e2_change_map")
