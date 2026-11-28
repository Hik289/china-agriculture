"""E3 v2 (v4 口径): 1 km LISA HH 热点, CACD 家族(均值退出率) vs CLCD, BH-FDR q<0.05 (p_sim). 规范见 mapstyle_v2.
数据: out/lisa1km_{CACDfam,CLCD}.npz; 数字以 out/supp_lisa_fdr.json 为准, 并与 out/supp_lineage_family.json 交叉核对
(FDR: 交 1313 / 并 22362 / IoU 0.059; 未校正 IoU 0.080). 保留原脚本 assert.
分类栅格在原 1 km 经纬度网格 (EPSG:4326) 上计算并计数, 仅显示时最近邻重投影至 Albers.
南海诸岛附图仅为示意, 投稿时替换为国家标准地图服务带审图号的底图。"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
BASE = M.BASE; OUTD = f"{BASE}/out"
sys.path.insert(0, BASE)
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from rasterio.transform import from_origin
from rasterio.warp import Resampling
from supp_lisa_fdr import bh

RES = 1/111.32; LEFT, BOTTOM, RIGHT, TOP = (104.3, 18.0, 118.6, 30.2)
J = json.load(open(f"{OUTD}/supp_lisa_fdr.json"))
LF = json.load(open(f"{OUTD}/supp_lineage_family.json"))["family_HH_IoU"]
KF, KU = "BH_FDR_q<0.05_p_sim", "uncorrected_p_sim<0.05"


def load(prod):
    d = np.load(f"{OUTD}/lisa1km_{prod}.npz")
    h, w = d["shape"]; idx = d["idx"]; p = d["p_sim"]; q = d["q"]
    valid = np.zeros(h*w, bool); valid[idx] = True
    out = {}
    for k, s in [(KU, p < 0.05), (KF, bh(p))]:
        g = np.zeros(h*w, bool); g[idx[s & (q == 1)]] = True
        out[k] = g.reshape(h, w)
    return out, valid.reshape(h, w), (h, w)


F, vF, (h, w) = load("CACDfam")
C, vC, _ = load("CLCD")
valid_any = vF | vC


def classify(k):
    f, c = F[k], C[k]
    cls = np.zeros((h, w), np.uint8)       # 0 = outside
    cls[valid_any] = 1                     # 1 = valid, not HH
    cls[f & ~c] = 2; cls[c & ~f] = 3; cls[f & c] = 4
    inter = int((f & c).sum()); uni = int((f | c).sum())
    return cls, int(f.sum()), int(c.sum()), inter, uni


# sanity vs json (原脚本 assert, 保留)
fam_json = {k: J["criteria"][k]["family"] for k in (KF, KU)}
res = {}
for k in (KF, KU):
    cls, nf, nc, inter, uni = classify(k)
    assert nf == fam_json[k]["CACDfam_HH_cells"], (k, nf)
    assert nc == J["criteria"][k]["HH_cells"]["CLCD"], (k, nc)
    assert inter == fam_json[k]["(b)famMean|CLCD_intersection"], (k, inter)
    assert uni == fam_json[k]["(b)famMean|CLCD_union"], (k, uni)
    res[k] = dict(cls=cls, nf=nf, nc=nc, inter=inter, uni=uni, iou=fam_json[k]["(b)famMean|CLCD_IoU"])
# v2 新增: 与 supp_lineage_family.json 交叉核对 + 任务书给定数字
for k in (KF, KU):
    assert res[k]["iou"] == LF[k]["(b)famMean|CLCD_IoU"], k
    assert res[k]["inter"] == LF[k]["(b)famMean|CLCD_intersection"], k
    assert res[k]["uni"] == LF[k]["(b)famMean|CLCD_union"], k
assert (res[KF]["inter"], res[KF]["uni"]) == (1313, 22362)
assert f"{res[KF]['iou']:.3f}" == "0.059" and f"{res[KU]['iou']:.3f}" == "0.080"
assert abs(res[KF]["inter"] / res[KF]["uni"] - res[KF]["iou"]) < 5e-4
print({k: {kk: v for kk, v in r.items() if kk != 'cls'} for k, r in res.items()})

# 显示: 最近邻重投影至 Albers 1 km 网格 + 四省掩膜
src_tr = from_origin(LEFT, TOP, RES, RES)
tr, shape, ext = M.make_grid(1000.0)
m4 = M.prov_mask(tr, shape)
for k in (KF, KU):
    a = M.warp_array(res[k]["cls"], src_tr, "EPSG:4326", tr, shape, Resampling.nearest, src_nodata=None, dst_nodata=0)
    a[~m4] = 0
    res[k]["disp"] = a

COL = {1: '#E3E3E3', 2: M.OKABE["blue"], 3: M.OKABE["orange"], 4: '#000000'}
cmap = mcolors.ListedColormap([COL[1], COL[2], COL[3], COL[4]])
norm = mcolors.BoundaryNorm(np.arange(0.5, 5.5, 1), 4)


def draw_map(ax, r, small=False):
    M.base_map(ax, ext)
    M.imshow_grid(ax, np.ma.masked_equal(r["disp"], 0), ext, cmap=cmap, norm=norm)
    M.draw_bounds(ax, county=False, prov_lw=0.6 if not small else 0.45)


W = M.FULL_W_CM
aw = 10.3; ah = aw / M.extent_aspect(ext)
L = 1.0; G = 0.55
sw = W - L - aw - G - 0.2; sh = sw / M.extent_aspect(ext)
BOT = 2.9
H = BOT + ah + 0.55
fig = M.new_fig(W, H)
axM = M.add_ax_cm(fig, L, BOT, aw, ah)
axU = M.add_ax_cm(fig, L + aw + G, BOT + ah - sh, sw, sh)
axB = M.add_ax_cm(fig, L + aw + G + 0.85, BOT, sw - 0.85, ah - sh - 1.05)

rF, rU = res[KF], res[KU]
draw_map(axM, rF)
M.add_graticule(axM, step=2)
M.add_prov_labels(axM, override={"Guangdong": (113.0, 24.35)})
M.add_north(axM)
M.add_scalebar(axM, km=200)
M.add_scs_inset(axM)
axM.text(0.17, 0.975, f"HH 交并比 IoU = {rF['iou']:.3f}\n（交 {rF['inter']:,} / 并 {rF['uni']:,} 格）",
         transform=axM.transAxes, fontsize=M.FS_BODY, fontweight="bold", va="top", ha="left", zorder=25,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#555555", lw=0.5))
M.panel_label(axM, "(a) LISA 高-高热点：CACD 家族 vs CLCD（BH-FDR q<0.05）")

draw_map(axU, rU, small=True)
M.add_graticule(axU, step=4, lat_labels=True)
M.add_north(axU, loc=(0.09, 0.72), size=0.14, fs=M.FS_NOTE)
M.add_scalebar(axU, km=200, loc=(0.05, 0.06), compact=True, h_frac=0.02)
M.add_scs_inset(axU, width_frac=0.30)
M.add_prov_labels(axU, fs=M.FS_NOTE, override={"Guangdong": (113.3, 24.3), "Hainan": (112.4, 19.0)})
axU.text(0.22, 0.975, f"IoU = {rU['iou']:.3f}\n交 {rU['inter']:,} / 并 {rU['uni']:,}", transform=axU.transAxes,
         fontsize=M.FS_NOTE, fontweight="bold", va="top", ha="left", zorder=25,
         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#555555", lw=0.5))
M.panel_label(axU, "(b) 对照：未校正 p<0.05")

crit = [(KU, "未校正\np<0.05"), (KF, "BH-FDR\nq<0.05"), ("BH_FDR_q<0.05_p_zsim", "BH-FDR\n(z 近似)"),
        ("Bonferroni_p_zsim<0.05/n", "Bonferroni\n(z 近似)")]
x = np.arange(len(crit)); bwid = 0.38
fam = [J["criteria"][k]["family"]["(b)famMean|CLCD_IoU"] for k, _ in crit]
rep = [J["criteria"][k]["family"]["(a)rep_CACDv1|CLCD_IoU"] for k, _ in crit]
b1 = axB.bar(x - bwid/2, fam, bwid, color=M.OKABE["blue"], label="CACD 家族均值")
b2 = axB.bar(x + bwid/2, rep, bwid, color=M.OKABE["sky"], label="CACD-v1 单产品")
for bars in (b1, b2):
    for b in bars:
        axB.text(b.get_x() + b.get_width()/2, b.get_height() + 0.002, f"{b.get_height():.3f}", ha="center",
                 va="bottom", fontsize=M.FS_NOTE, rotation=90)
axB.set_xticks(x); axB.set_xticklabels([c for _, c in crit], fontsize=M.FS_NOTE)
axB.set_ylabel("HH 交并比 IoU（vs CLCD）", fontsize=M.FS_BODY)
axB.tick_params(axis="y", labelsize=M.FS_NOTE)
axB.set_ylim(0, max(fam + rep) * 1.75)
axB.spines["top"].set_visible(False); axB.spines["right"].set_visible(False)
axB.legend(fontsize=M.FS_NOTE, frameon=False, loc="upper right", handlelength=1.0)
M.panel_label(axB, "(c) 各显著性口径下 IoU")

handles = M.legend_patches([(f"仅 CACD 家族 HH（n={rF['nf']-rF['inter']:,}）", COL[2]),
                            (f"仅 CLCD HH（n={rF['nc']-rF['inter']:,}）", COL[3]),
                            (f"两者重合 HH（n={rF['inter']:,}）", COL[4]),
                            ("有效格，非显著 HH", COL[1])])
fig.legend(handles=handles, loc="center left", bbox_to_anchor=(L / W, 1.35 / H), ncol=2, frameon=False,
           handlelength=1.3, columnspacing=1.2, title="图 (a) 1 km HH 热点（BH-FDR q<0.05；n 为格数）",
           title_fontsize=M.FS_BODY, alignment="left")
M.data_note(fig, "数据：CACD 家族（v1 与原版退出率均值）与 CLCD，2010—2020 年；1 km 格网，Rook 邻接，999 次置换", y_cm=0.12)
M.save(fig, "e3_lisa_map_fdr")
