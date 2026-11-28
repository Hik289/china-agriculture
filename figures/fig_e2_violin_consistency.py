"""Plot cropland-area distributions and pairwise agreement in county loss rates."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, C_PRODUCT, savefig_all

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; CROP=f"{BASE}/crop"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
import geopandas as gpd

PRODUCTS = {"CACDv1":{"cv":[1],"nd":3}, "CACDorig":{"cv":[1],"nd":255}, "CLCD":{"cv":[1],"nd":0}}
PROD_ORDER = ["CACDv1","CACDorig","CLCD"]
PROD_ZH = {"CACDv1":"CACD-v1","CACDorig":'Original CACD',"CLCD":"CLCD"}
PROV_ORDER = ["Hainan","Guangdong","Jiangxi","Guangxi"]
PROV_ZH = {"Hainan":'Hainan',"Guangdong":'Guangdong',"Jiangxi":'Jiangxi',"Guangxi":'Guangxi'}
YEARS = [1990, 2020]

BBOX = (104.3,18.0,118.6,30.2); RES=1/111.32
left,bottom,right,top = BBOX
w = int(np.ceil((right-left)/RES)); h = int(np.ceil((top-bottom)/RES))
tr = from_origin(left, top, RES, RES)

CACHE_DIR = f"{CFG.FIG_DIR}/.cache"
os.makedirs(CACHE_DIR, exist_ok=True)
def frac_on_grid(prod, year):
    cache_fp = f"{CACHE_DIR}/frac_{prod}_{year}.npz"
    if os.path.exists(cache_fp):
        d = np.load(cache_fp)
        return d["cf"], d["vf"]
    meta = PRODUCTS[prod]; fp = f"{CROP}/{prod}_{year}_region.tif"
    with rasterio.open(fp) as s:
        a = s.read(1)
        cf = np.zeros((h,w), "float32"); vf = np.zeros((h,w), "float32")
        reproject(np.isin(a, meta["cv"]).astype("float32"), cf, src_transform=s.transform, src_crs=s.crs,
                  dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average)
        reproject((a != meta["nd"]).astype("float32"), vf, src_transform=s.transform, src_crs=s.crs,
                  dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average)
    np.savez_compressed(cache_fp, cf=cf, vf=vf)
    return cf, vf

prov_gdf = gpd.read_file(f"{BASE}/boundary/prov_4_adm1.gpkg", engine="pyogrio")
from rasterio.features import rasterize
prov_labels = np.zeros((h,w), dtype=np.uint8)
for i, pr in enumerate(PROV_ORDER):
    g = prov_gdf[prov_gdf.NAME_1 == pr]
    m = rasterize([(geom,1) for geom in g.geometry], out_shape=(h,w), transform=tr, fill=0, dtype="uint8")
    prov_labels[m.astype(bool)] = i+1

# ---------------- violin plot ----------------
fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
for ax, year in zip(axes, YEARS):
    data_by_prod = {}
    for prod in PROD_ORDER:
        cf, vf = frac_on_grid(prod, year)
        valid = vf > 0.5
        data_by_prod[prod] = (cf, valid)
    positions = []
    all_data = []
    all_colors = []
    width_prov = 1.0
    xticks = []
    xticklabels = []
    pos = 0
    for pi, prov in enumerate(PROV_ORDER):
        prov_mask = (prov_labels == pi+1)
        group_center = pos + 1.0
        for pj, prod in enumerate(PROD_ORDER):
            cf, valid = data_by_prod[prod]
            m = prov_mask & valid
            vals = cf[m] * 100
            # subsample for KDE speed (full population too large for violinplot's gaussian_kde)
            if len(vals) > 20000:
                rng = np.random.default_rng(0)
                vals = rng.choice(vals, size=20000, replace=False)
            # Data is heavily right-skewed (1km grid cropland-fraction: most cells near 0%,
            # long real tail to ~97%; verified via percentiles, not an artifact). A standard
            # violin's gaussian_kde produces a thin-but-real tail here. To keep the plot readable
            # we show a clipped-body violin (5th-95th pct, captures the bulk shape) + explicit
            # whisker lines to the full 5/95/99th percentiles so the tail is honestly represented
            # without a visually dominating needle.
            if len(vals) > 0:
                p5, p95, p99 = np.percentile(vals, [5, 95, 99])
                vals_body = vals[(vals >= p5) & (vals <= p95)]
                if len(vals_body) < 10: vals_body = vals
            if len(vals_body) > 0:
                vp = ax.violinplot([vals_body], positions=[pos], widths=0.8, showmedians=False,
                                     showextrema=False, points=200, bw_method=0.25)
                for b in vp['bodies']:
                    b.set_facecolor(C_PRODUCT[prod]); b.set_alpha(0.7); b.set_edgecolor('#333333')
                q25, q50, q75 = np.percentile(vals, [25, 50, 75])
                ax.plot([pos-0.3, pos+0.3], [q50, q50], color='#111111', lw=1.8, zorder=6)
                ax.plot([pos-0.18, pos+0.18], [q25, q25], color='#111111', lw=1.0, zorder=6)
                ax.plot([pos-0.18, pos+0.18], [q75, q75], color='#111111', lw=1.0, zorder=6)
                # thin whisker line + cap marking 95th-99th pct tail (explicit, not KDE-smeared)
                ax.plot([pos, pos], [p95, p99], color='#666666', lw=0.9, zorder=5)
                ax.plot([pos-0.08, pos+0.08], [p99, p99], color='#666666', lw=0.9, zorder=5)
            pos += 1
        xticks.append(group_center)
        xticklabels.append(PROV_ZH[prov])
        pos += 0.6
    ax.set_xticks(xticks); ax.set_xticklabels(xticklabels)
    ax.set_title(str(year), fontsize=10.5)
    ax.set_ylabel('Cropland fraction per 1 km cell (%)')
legend_elems = [plt.Rectangle((0,0),1,1, facecolor=C_PRODUCT[p], alpha=0.65, label=PROD_ZH[p]) for p in PROD_ORDER]
for ax in axes:
    ax.legend(handles=legend_elems, loc='upper right', fontsize=8, frameon=True, framealpha=0.9)
fig.suptitle('Cropland fractions by product and province (1990 and 2020)', fontsize=11.5, y=1.02)
fig.text(0.5, -0.02, 'Violin density covers the 5th to 95th percentiles. Thin gray lines extend to the 99th percentile; black lines mark the full-data median and quartiles.',
         ha='center', fontsize=7.3, color='#555555')
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_cropland_fraction_violin")
plt.close(fig)
print("saved e2_cropland_fraction_violin")

# ---------------- pairwise product consistency scatter (county loss rate) ----------------
with open(f"{EXP}/county_loss_CACDv1.json") as f: cv1 = json.load(f)
with open(f"{EXP}/county_loss_CACDorig.json") as f: corig = json.load(f)
with open(f"{EXP}/county_loss_CLCD.json") as f: cclcd = json.load(f)

def to_map(lst): return {r["GID_3"]: r["loss_rate_pct"] for r in lst}
m1, m2, m3 = to_map(cv1), to_map(corig), to_map(cclcd)
gids = set(m1) & set(m2) & set(m3)
prov_by_gid = {r["GID_3"]: r["NAME_1"] for r in cv1}

pairs = [("CACDv1", "CACDorig", m1, m2), ("CACDv1", "CLCD", m1, m3), ("CACDorig", "CLCD", m2, m3)]
# shared axis limits across all 3 panels for fair cross-panel comparison
all_vals = []
for na, nb, ma, mb in pairs:
    for g in gids:
        if ma[g] is not None and mb[g] is not None:
            all_vals.append(ma[g]); all_vals.append(mb[g])
shared_lims = [0, max(all_vals)*1.05]

fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharex=True, sharey=True)
for ax, (na, nb, ma, mb) in zip(axes, pairs):
    xs = np.array([ma[g] for g in gids if ma[g] is not None and mb[g] is not None])
    ys = np.array([mb[g] for g in gids if ma[g] is not None and mb[g] is not None])
    # hexbin density (robust, no KDE overshoot artifacts) underneath, scatter points on top for outliers
    hb = ax.hexbin(xs, ys, gridsize=22, cmap='Blues', mincnt=1, extent=[shared_lims[0], shared_lims[1], shared_lims[0], shared_lims[1]],
                    alpha=0.85, zorder=2, linewidths=0.1)
    ax.scatter(xs, ys, s=7, alpha=0.3, color='#333333', edgecolor='none', zorder=3)
    ax.plot(shared_lims, shared_lims, color='#D55E00', lw=1.4, ls='--', label='y=x', zorder=4)
    corr = np.corrcoef(xs, ys)[0,1]
    ax.set_xlabel(f"{PROD_ZH[na]} county loss rate (%)")
    ax.set_ylabel(f"{PROD_ZH[nb]} county loss rate (%)")
    ax.set_title(f"r={corr:.2f}", fontsize=9.5)
    ax.set_xlim(shared_lims); ax.set_ylim(shared_lims)
    ax.legend(fontsize=7.5, frameon=False, loc='upper left')
fig.suptitle('Pairwise agreement in county cropland loss rates (2010–2020, shared axis limits)', fontsize=11.5, y=1.03)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e2_product_consistency_scatter")
plt.close(fig)
print("saved e2_product_consistency_scatter")
