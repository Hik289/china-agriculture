"""E2 v2: (1) e2_product_disagreement_map — 三产品耕地占比 max−min (2020, 1 km);
          (2) e2_pairwise_disagreement_map — |CACD-v1 − CACD原版| 与 |CACD-v1 − CLCD| (2020, 1 km).
连续变量 -> 双线性重投影到 Albers; 四省掩膜; 共用色带 0–60, ≥60 用 extend 表示.
两两差异: 30 m 产品 -> 1 km Albers 网格 (Resampling.average 计算耕地占比/有效占比, 有效占比 >0.5 才计入),
原生网格先 10×10 块聚合 (~300 m) 再按面积平均重投影至 1 km Albers; 有效占比 >0.5 判定与 v1 一致.
南海诸岛附图仅为示意, 投稿时替换为国家标准地图服务带审图号的底图。"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
from rasterio.warp import Resampling, reproject

WHICH = sys.argv[1] if len(sys.argv) > 1 else "both"
VMAX = 60
CMAP = mcolors.LinearSegmentedColormap.from_list("magma_r_t", plt.get_cmap("magma_r")(np.linspace(0.03, 0.92, 256)))  # 感知均匀; 高值深色
CMAP.set_over(plt.get_cmap("magma_r")(0.97))
CMAP.set_bad(alpha=0)
NORM = mcolors.Normalize(0, VMAX)
TICKS = np.arange(0, VMAX + 1, 10)
TL = [str(t) for t in TICKS[:-1]] + [f"≥{VMAX}"]
tr, shape, ext = M.make_grid(1000.0)
mask4 = M.prov_mask(tr, shape)


def three_prod():
    arr = M.warp_file(f"{M.BASE}/out/disagreement_2020_1km.tif", tr, shape, Resampling.bilinear,
                      src_nodata=-1, dst_nodata=-1, dtype="float32")
    return np.where(mask4 & (arr >= 0), arr, np.nan)


def frac(prod, year=2020):
    """30 m 产品 -> 原生网格 10x10 块聚合 (~300 m 耕地/有效占比, numpy) -> Resampling.average 重投影到 1 km Albers."""
    def _f():
        meta = M.PRODUCTS[prod]; B = 10
        with rasterio.open(f"{M.CROP}/{prod}_{year}_region.tif") as s:
            Hh, Ww = (s.height // B) * B, (s.width // B) * B
            cc = np.zeros((Hh // B, Ww // B), "float32"); vv = np.zeros_like(cc)
            step = 500 * B
            for r0 in range(0, Hh, step):
                nr = min(step, Hh - r0)
                a = s.read(1, window=rasterio.windows.Window(0, r0, Ww, nr))
                cc[r0 // B:(r0 + nr) // B] = (a == meta["cv"]).reshape(nr // B, B, Ww // B, B).mean(axis=(1, 3))
                vv[r0 // B:(r0 + nr) // B] = (a != meta["nd"]).reshape(nr // B, B, Ww // B, B).mean(axis=(1, 3))
                del a
            ctr = s.transform * s.transform.scale(B, B); crs = s.crs
        cf = M.warp_array(cc, ctr, crs, tr, shape, Resampling.average, src_nodata=None, dst_nodata=np.nan)
        vf = M.warp_array(vv, ctr, crs, tr, shape, Resampling.average, src_nodata=None, dst_nodata=np.nan)
        print(prod, "frac done", flush=True)
        return {"cf": cf, "vf": vf}
    return M.cache_npz(f"frac_{prod}_{year}_1km", _f)


NOOBS = "#BDBDBD"


def frame(ax):
    M.base_map(ax, ext)
    M.prov4_lines().plot(ax=ax, color=NOOBS, edgecolor="none", zorder=1.6)   # 四省内无共同观测 = 灰


def deco(ax, lat_labels=True, scs=True, labels_override=None):
    M.draw_bounds(ax, county=False, prov_lw=0.6)
    M.add_graticule(ax, step=2, lat_labels=lat_labels)
    M.add_prov_labels(ax, override=labels_override)
    M.add_north(ax)
    M.add_scalebar(ax, km=200)
    if scs:
        M.add_scs_inset(ax)


CB_LABEL = f"耕地占比差（百分点），上限 ≥{VMAX}"

if WHICH in ("both", "three"):
    d = three_prod()
    v = d[np.isfinite(d)]
    print("three-prod: n", v.size, "p50/p90/p98", np.percentile(v, [50, 90, 98]).round(1), ">=60 share", (v >= 60).mean().round(3))
    W = 11.5; aw = 10.2; ah = aw / M.extent_aspect(ext); H = 2.35 + ah + 0.25
    fig = M.new_fig(W, H)
    ax = M.add_ax_cm(fig, 1.0, 2.35, aw, ah)
    frame(ax)
    im = M.imshow_grid(ax, d, ext, cmap=CMAP, norm=NORM)
    deco(ax)
    M.add_cbar(fig, [1.3 / W, 1.25 / H, 7.0 / W, 0.28 / H], im, "三产品耕地占比差（max − min，百分点），上限 ≥60",
               extend="max", ticks=TICKS, ticklabels=TL)
    fig.legend(handles=M.legend_patches([("无共同观测", NOOBS)]), loc="center left", bbox_to_anchor=(8.75 / W, 1.39 / H),
               frameon=False, handlelength=1.2)
    M.data_note(fig, "数据：CACD-v1、CACD 原版、CLCD，2020 年；1 km 网格，仅三产品共同有效格", y_cm=0.12)
    M.save(fig, "e2_product_disagreement_map")

if WHICH in ("both", "pair"):
    F = {p: frac(p) for p in ("CACDv1", "CACDorig", "CLCD")}
    def pdiff(a, b):
        ok = mask4 & (F[a]["vf"] > 0.5) & (F[b]["vf"] > 0.5)
        return np.where(ok, np.abs(F[a]["cf"] - F[b]["cf"]) * 100, np.nan)
    dvo, dvc = pdiff("CACDv1", "CACDorig"), pdiff("CACDv1", "CLCD")
    for nm, dd in (("v1-orig", dvo), ("v1-clcd", dvc)):
        v = dd[np.isfinite(dd)]
        print(nm, "n", v.size, "mean", v.mean().round(2), "p50/p90", np.percentile(v, [50, 90]).round(1), ">=60", (v >= 60).mean().round(3))
    W = M.FULL_W_CM; aw = 7.85; ah = aw / M.extent_aspect(ext); g = 0.35; L = 1.0
    H = 2.25 + ah + 0.6
    fig = M.new_fig(W, H)
    axs = [M.add_ax_cm(fig, L, 2.25, aw, ah), M.add_ax_cm(fig, L + aw + g, 2.25, aw, ah)]
    titles = ["(a) |CACD-v1 − CACD 原版|", "(b) |CACD-v1 − CLCD|"]
    for k, (ax, dd, t) in enumerate(zip(axs, (dvo, dvc), titles)):
        frame(ax)
        im = M.imshow_grid(ax, dd, ext, cmap=CMAP, norm=NORM)
        deco(ax, lat_labels=(k == 0), scs=True)
        M.panel_label(ax, t)
    M.add_cbar(fig, [(W / 2 - 4.0) / W, 1.2 / H, 8.0 / W, 0.28 / H], im, CB_LABEL, extend="max", ticks=TICKS, ticklabels=TL)
    fig.legend(handles=M.legend_patches([("无共同观测", NOOBS)]), loc="center left", bbox_to_anchor=((W / 2 + 4.6) / W, 1.34 / H),
               frameon=False, handlelength=1.2)
    M.data_note(fig, "数据：CACD-v1、CACD 原版、CLCD，2020 年；1 km 网格，仅两产品均有效（有效占比 >50%）的格", y_cm=0.12)
    M.save(fig, "e2_pairwise_disagreement_map")
