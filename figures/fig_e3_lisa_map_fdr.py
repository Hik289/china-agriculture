"""Compare 1 km cropland-loss hotspots after Benjamini–Hochberg adjustment at q < 0.05."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; OUTD = f"{BASE}/out"; BND = f"{BASE}/boundary"; FIG = CFG.FIG_DIR
apply_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import geopandas as gpd
from supp_lisa_fdr import bh

RES = 1/111.32; LEFT, BOTTOM, RIGHT, TOP = (104.3, 18.0, 118.6, 30.2)
J = json.load(open(f"{OUTD}/supp_lisa_fdr.json"))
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
    cls = np.zeros((h, w), np.int8)       # 0 = outside
    cls[valid_any] = 1                    # 1 = valid, not HH
    cls[f & ~c] = 2; cls[c & ~f] = 3; cls[f & c] = 4
    inter = int((f & c).sum()); uni = int((f | c).sum())
    return cls, int(f.sum()), int(c.sum()), inter, uni

# sanity vs json
fam_json = {k: J["criteria"][k]["family"] for k in (KF, KU)}
res = {}
for k in (KF, KU):
    cls, nf, nc, inter, uni = classify(k)
    assert nf == fam_json[k]["CACDfam_HH_cells"], (k, nf)
    assert nc == J["criteria"][k]["HH_cells"]["CLCD"], (k, nc)
    assert inter == fam_json[k]["(b)famMean|CLCD_intersection"], (k, inter)
    assert uni == fam_json[k]["(b)famMean|CLCD_union"], (k, uni)
    res[k] = dict(cls=cls, nf=nf, nc=nc, inter=inter, uni=uni, iou=fam_json[k]["(b)famMean|CLCD_IoU"])
print({k: {kk: v for kk, v in r.items() if kk != 'cls'} for k, r in res.items()})

# Okabe-Ito: CAD family = blue, CLCD = orange, recombinant = black; effective light grey; transparency outside the area
COL = {1: '#E6E6E6', 2: '#0072B2', 3: '#E69F00', 4: '#000000'}
cmap = mcolors.ListedColormap(['#FFFFFF00', COL[1], COL[2], COL[3], COL[4]])
norm = mcolors.BoundaryNorm(np.arange(-0.5, 5.5, 1), cmap.N)
ext = (LEFT, LEFT + w*RES, TOP - h*RES, TOP)

prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio").to_crs("EPSG:4326")
PROV_ZH = {"Hainan": 'Hainan', "Guangdong": 'Guangdong', "Jiangxi": 'Jiangxi', "Guangxi": 'Guangxi'}

def draw_map(ax, r):
    cls = np.ma.masked_equal(r["cls"], 0)
    ax.imshow(cls, extent=ext, cmap=cmap, norm=norm, interpolation='nearest', zorder=2)
    prov.boundary.plot(ax=ax, color='#222222', linewidth=0.8, zorder=5)
    xmin, ymin, xmax, ymax = prov.total_bounds
    ax.set_xlim(xmin - 0.2, xmax + 0.2); ax.set_ylim(ymin - 0.2, ymax + 0.2)
    ax.set_aspect(1/np.cos(np.radians(24)))
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(True); s.set_color('#888888')

fig = plt.figure(figsize=(11.2, 7.4))
gs = gridspec.GridSpec(2, 2, width_ratios=[2.25, 1], height_ratios=[1.15, 1], wspace=0.16, hspace=0.18)
axM = fig.add_subplot(gs[:, 0]); axU = fig.add_subplot(gs[0, 1]); axB = fig.add_subplot(gs[1, 1])

rF = res[KF]; rU = res[KU]
draw_map(axM, rF)
# province labels (white halo for legibility)
import matplotlib.patheffects as pe
LBL = {"Guangxi": (108.3, 23.9), "Guangdong": (113.4, 23.6), "Jiangxi": (115.6, 27.6), "Hainan": (109.75, 19.2)}
for k, (x, y) in LBL.items():
    axM.text(x, y, PROV_ZH[k], fontsize=10, color='#222222', ha='center', va='center', zorder=8,
             path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
handles = [plt.Rectangle((0, 0), 1, 1, fc=COL[2], ec='#555555', lw=0.4, label=f"CACD family only (n={rF['nf']-rF['inter']:,})"),
           plt.Rectangle((0, 0), 1, 1, fc=COL[3], ec='#555555', lw=0.4, label=f"CLCD only (n={rF['nc']-rF['inter']:,})"),
           plt.Rectangle((0, 0), 1, 1, fc=COL[4], ec='#555555', lw=0.4, label=f"Shared hotspots (n={rF['inter']:,})"),
           plt.Rectangle((0, 0), 1, 1, fc=COL[1], ec='#555555', lw=0.4, label='Other valid cells')]
axM.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.30, 0.985), fontsize=8, frameon=True, framealpha=0.95,
           title='1 km hotspots (BH-FDR q < 0.05)', title_fontsize=8.5)
axM.text(0.02, 0.905, f"CACD family vs. CLCD\nHotspot IoU = {rF['iou']:.3f}\n({rF['inter']:,} shared / {rF['uni']:,} distinct cells)",
         transform=axM.transAxes, fontsize=9, fontweight='bold', va='top', ha='left', zorder=25,
         bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#555555', alpha=0.95))
add_north_arrow(axM, location=(0.95, 0.90))
add_scalebar(axM, length_km=200, location=(0.62, 0.06))
data_year_note(axM, 'Data: mean CACD family and CLCD (2010–2020), 1 km grid and rook neighbors.\n'
                    '999 permutations, Benjamini–Hochberg q < 0.05; p threshold 0.008 for the CACD family and 0.005 for CLCD.',
               location=(0.02, 0.012))
basemap_note(axM, location=(0.02, 0.985))
axM.set_title('(a) High–high loss hotspots (BH-FDR q < 0.05)', fontsize=11)

draw_map(axU, rU)
axU.text(0.03, 0.97, f"IoU = {rU['iou']:.3f}\n{rU['inter']:,} shared / {rU['uni']:,} distinct", transform=axU.transAxes,
         fontsize=8, fontweight='bold', va='top', ha='left', zorder=25,
         bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#555555', alpha=0.95))
add_north_arrow(axU, location=(0.91, 0.20), size=0.06)
add_scalebar(axU, length_km=200, location=(0.50, 0.06))
axU.set_title('(b) Unadjusted p < 0.05', fontsize=9.5)

# (c) IoU across criteria: family-mean vs CLCD and v1 representative vs CLCD
crit = [(KU, 'Unadjusted\np<0.05'), (KF, "BH-FDR\nq<0.05"), ("BH_FDR_q<0.05_p_zsim", 'BH-FDR\n(normal approx.)'), ("Bonferroni_p_zsim<0.05/n", 'Bonferroni\n(normal approx.)')]
x = np.arange(len(crit)); bw = 0.38
fam = [J["criteria"][k]["family"]["(b)famMean|CLCD_IoU"] for k, _ in crit]
rep = [J["criteria"][k]["family"]["(a)rep_CACDv1|CLCD_IoU"] for k, _ in crit]
b1 = axB.bar(x - bw/2, fam, bw, color='#0072B2', label='CACD family mean vs. CLCD')
b2 = axB.bar(x + bw/2, rep, bw, color='#56B4E9', label='CACD-v1 vs. CLCD')
for bars in (b1, b2):
    for b in bars:
        axB.text(b.get_x() + b.get_width()/2, b.get_height() + 0.002, f"{b.get_height():.3f}",
                 ha='center', va='bottom', fontsize=6.8)
axB.set_xticks(x); axB.set_xticklabels([c for _, c in crit], fontsize=7.5)
axB.set_ylabel('Hotspot overlap (IoU)', fontsize=9, labelpad=4)
axB.tick_params(axis="y", labelsize=7.5)
axB.set_ylim(0, max(fam + rep) * 1.35)
axB.legend(fontsize=7.2, frameon=False, loc='upper right')
axB.set_title('(c) Hotspot overlap by significance rule', fontsize=9.5)
axB.grid(axis='x', visible=False)

savefig_all(fig, f"{FIG}/e3_lisa_map_fdr")
plt.close(fig)
print("saved e3_lisa_map_fdr")
