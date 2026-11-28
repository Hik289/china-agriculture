"""E8 v2: 核查优先级地图. (a) 变化核查优先级 P; (b) 分歧调查优先级 Q; (c) P / Q 前 5% 叠加. 规范见 mapstyle_v2.
- 三个面板显示范围一致 = 四省全范围 (含海南), 边界样式统一 (省界深灰), 均有比例尺/指北针/经纬网.
- P、Q 为 0–1 无量纲指数, (a)(b) 共用一条感知均匀色带 (viridis_r), 双线性重投影至 Albers 1 km.
- top5% 在原 1 km 经纬度网格的共同有效格上计算 (与 v1 一致), 叠加类别最近邻重投影.
南海诸岛附图仅为示意, 投稿时替换为国家标准地图服务带审图号的底图。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
from rasterio.warp import Resampling

d = np.load(f"{M.BASE}/e8_out/e8_grids.npz")
P = d["P"].astype("float32"); Q = d["Q"].astype("float32"); common = d["common"]
with rasterio.open(f"{M.BASE}/out/disagreement_2020_1km.tif") as s:
    src_tr, src_crs = s.transform, s.crs


def topk_mask(arr, mask, pct):
    """Exactly K = round(pct% of common cells), same definition as e8_governance/build_e8.py (stable sort on ties)."""
    idx = np.flatnonzero(mask.ravel())
    k = int(round(idx.size * pct / 100))
    sel = idx[np.argsort(-arr.ravel()[idx], kind="stable")[:k]]
    out = np.zeros(arr.size, dtype=bool); out[sel] = True
    return out.reshape(arr.shape)


P_top = topk_mask(P, common, 5); Q_top = topk_mask(Q, common, 5)
ov = np.zeros(P.shape, np.uint8)
ov[common] = 1
ov[P_top & ~Q_top] = 2; ov[Q_top & ~P_top] = 3; ov[P_top & Q_top] = 4
iou = (P_top & Q_top).sum() / max((P_top | Q_top).sum(), 1)
print("common", int(common.sum()), "Ptop", int(P_top.sum()), "Qtop", int(Q_top.sum()), "IoU", round(float(iou), 4))
assert round(float(iou), 3) == 0.024, iou   # paper reports 0.024 (e8_results.json 0.0242; difference = tie handling at the 5% cutoff)

tr, shape, ext = M.make_grid(1000.0)
m4 = M.prov_mask(tr, shape)


def warp_cont(a):
    src = np.where(common, a, np.nan).astype("float32")
    out = M.warp_array(src, src_tr, src_crs, tr, shape, Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
    out[~m4] = np.nan
    return out


Pd, Qd = warp_cont(P), warp_cont(Q)
ovd = M.warp_array(ov, src_tr, src_crs, tr, shape, Resampling.nearest, src_nodata=None, dst_nodata=0)
ovd[~m4] = 0

CM = mcolors.LinearSegmentedColormap.from_list("magma_r_t", plt.get_cmap("magma_r")(np.linspace(0.03, 0.80, 256)))
CM.set_bad(alpha=0)
NORM = mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=1)   # P 高度右偏 (中位数 0, P90=0.09): 平方根拉伸, 色带注明
COL = ["#E8E8E8", M.OKABE["vermillion"], M.OKABE["blue"], M.OKABE["yellow"]]
LAB = ["其余有效格", "仅 P 前 5%", "仅 Q 前 5%", "P、Q 均前 5%"]
ocmap = mcolors.ListedColormap(COL); onorm = mcolors.BoundaryNorm(np.arange(0.5, 5.5), 4)

W = M.FULL_W_CM; L = 0.95; G = 0.62; R = 0.15
aw = (W - L - R - 2 * G) / 3; ah = aw / M.extent_aspect(ext)
BOT = 2.6
H = BOT + ah + 0.5
fig = M.new_fig(W, H)
axs = [M.add_ax_cm(fig, L + k * (aw + G), BOT, aw, ah) for k in range(3)]
titles = ["(a) 变化核查优先级 P", "(b) 分歧调查优先级 Q", f"(c) P、Q 前 5% 叠加（IoU={iou:.3f}）"]
for k, ax in enumerate(axs):
    M.base_map(ax, ext)
    if k == 0:
        im = M.imshow_grid(ax, Pd, ext, cmap=CM, norm=NORM)
    elif k == 1:
        M.imshow_grid(ax, Qd, ext, cmap=CM, norm=NORM)
    else:
        M.imshow_grid(ax, np.ma.masked_equal(ovd, 0), ext, cmap=ocmap, norm=onorm)
    M.draw_bounds(ax, county=False, prov_lw=0.6)
    M.add_graticule(ax, step=4, lat_labels=True, lw=0.3)
    M.add_north(ax, loc=(0.09, 0.73), size=0.13, fs=M.FS_NOTE)
    M.add_scalebar(ax, km=200, loc=(0.05, 0.05), compact=True, h_frac=0.018)
    M.add_scs_inset(ax, width_frac=0.30)
    M.add_prov_labels(ax, fs=M.FS_NOTE, override={"Guangdong": (113.3, 24.3), "Hainan": (112.4, 19.0)})
    M.panel_label(ax, titles[k], fs=M.FS_BODY)

M.add_cbar(fig, [(L + 0.3) / W, 1.45 / H, (2 * aw + G - 0.6) / W, 0.25 / H], im,
           "优先级指数（无量纲，0–1；刻度为原始值，色彩按平方根拉伸；(a)(b) 共用）", ticks=[0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0],  # tick labels are raw index values (square-root display stretch)
           ticklabels=["0", "0.05", "0.1", "0.2", "0.4", "0.6", "0.8", "1"])
fig.legend(handles=M.legend_patches(list(zip(LAB, COL))), loc="lower left",
           bbox_to_anchor=((L + 2 * (aw + G)) / W, 0.55 / H), ncol=2, columnspacing=0.6, frameon=False, handlelength=1.2,
           labelspacing=0.25, fontsize=M.FS_BODY)
M.data_note(fig, f"数据：E8 优先级网格（2020 年，1 km，共同有效格 n={int(common.sum()):,}）", y_cm=0.12)
M.save(fig, "e8_priority_map")
