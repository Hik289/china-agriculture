"""Shared cartographic settings for the study-area maps.

The Albers equal-area projection uses 110°E as its central meridian and 20°N and
30°N as standard parallels. GADM 4.1 marks the provincial boundaries, and Natural
Earth 1:50m supplies the background land layer. Categorical and continuous rasters
use nearest-neighbor and bilinear resampling, respectively, unless a script specifies
otherwise. The optional illustrative inset uses the public DataV boundary file.
"""
import os, json, shutil, urllib.request
from functools import lru_cache
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import geopandas as gpd
from pyproj import CRS, Transformer
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from rasterio import features
from shapely.geometry import box, LineString, Polygon

import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402
CFG.setup_paths()
BASE = CFG.DATA_DIR
BND = f"{BASE}/boundary"
FIG = CFG.FIG_DIR
CACHE = f"{FIG}/cache_v2"
FONT_DIR = os.environ.get("GCD_FONT_DIR") or f"{FIG}/fonts"   # NotoSansCJKsc-{Regular,Bold}.otf
os.makedirs(FIG, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

ALB = CRS.from_proj4("+proj=aea +lat_0=0 +lon_0=110 +lat_1=20 +lat_2=30 +x_0=0 +y_0=0 "
                     "+datum=WGS84 +units=m +no_defs")
WGS = CRS.from_epsg(4326)
_FWD = Transformer.from_crs(WGS, ALB, always_xy=True)
_INV = Transformer.from_crs(ALB, WGS, always_xy=True)


def fwd(lon, lat):
    return _FWD.transform(lon, lat)


def inv(x, y):
    return _INV.transform(x, y)


CM = 1 / 2.54
FULL_W_CM = 17.5
FS_BODY = 8.0   # Text (title/typographical/colour band title)
FS_NOTE = 7.0   # Note (latitude/scale/charted)

# - - - - Colours - - -
C = dict(ocean="#D6E2EB", neighbor="#E1E1E1", foreign="#EEEEEE", land4="#FFFFFF",
         prov_edge="#404040", county_edge="#ADADAD", neighbor_edge="#FFFFFF",
         grat="#B0B0B0", frame="#333333", nodata="#FFFFFF", nonCrop="#EAE4CF",
         nodata_panel="#C9C9C9")
OKABE = dict(orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
             blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", black="#000000", grey="#999999")

PROV_ZH = {"Guangdong": 'Guangdong', "Guangxi": 'Guangxi', "Hainan": 'Hainan', "Jiangxi": 'Jiangxi'}
PROV_LBL = {"Guangxi": (108.3, 23.75), "Guangdong": (113.6, 24.15),
            "Jiangxi": (115.75, 27.75), "Hainan": (109.8, 19.15)}


# - - - - Fonts - - -
def setup_style():
    for f in ("NotoSansCJKsc-Regular.otf", "NotoSansCJKsc-Bold.otf"):
        p = f"{FONT_DIR}/{f}"
        if os.path.exists(p):
            fm.fontManager.addfont(p)
    # Chinese labels need a CJK font. Prefer Noto Sans CJK SC (put the .otf files in GCD_FONT_DIR, or install the
    # system package, e.g. `apt install fonts-noto-cjk`); otherwise fall back to any installed CJK sans font.
    installed = {f.name for f in fm.fontManager.ttflist}
    family = next((n for n in ("Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "Noto Sans CJK JP",
                               "Microsoft YaHei", "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if n in installed), None)
    if family is None:
        import warnings
        warnings.warn("No CJK font found; Chinese map labels will not render. See README (fonts).")
        family = "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": family,
        "font.size": FS_BODY,
        "axes.titlesize": FS_BODY + 0.5,
        "axes.labelsize": FS_BODY,
        "xtick.labelsize": FS_NOTE,
        "ytick.labelsize": FS_NOTE,
        "legend.fontsize": FS_BODY,
        "legend.title_fontsize": FS_BODY,
        "axes.grid": False,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    })


# - - - Border data - - -
@lru_cache(None)
def prov4():
    g = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio").to_crs(ALB)
    return g


@lru_cache(None)
def prov4_union():
    return prov4().geometry.union_all()


@lru_cache(None)
def prov4_lines():
    g = prov4().copy()
    g["geometry"] = g.geometry.simplify(60)
    return g


@lru_cache(None)
def counties():
    g = gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg", engine="pyogrio").to_crs(ALB)
    return g


@lru_cache(None)
def counties_lines():
    g = counties().copy()
    g["geometry"] = g.geometry.simplify(80)
    return g


@lru_cache(None)
def neighbors():
    cp = f"{CACHE}/neighbors_alb.gpkg"
    if os.path.exists(cp):
        return gpd.read_file(cp, engine="pyogrio")
    g = gpd.read_file(f"{BND}/gadm41_CHN.gpkg", layer="ADM_ADM_1", engine="pyogrio",
                      bbox=(96, 12, 128, 36))
    g = g[~g["NAME_1"].isin(list(PROV_ZH))][["NAME_1", "geometry"]]
    g["geometry"] = g.geometry.make_valid()
    g = gpd.clip(g, box(96, 12, 128, 36)).to_crs(ALB)
    g["geometry"] = g.geometry.simplify(300)
    g.to_file(cp, engine="pyogrio")
    return g


def _ne():
    return gpd.read_file(f"/vsizip/{BND}/ne_50m_admin_0_countries.zip/ne_50m_admin_0_countries.shp",
                         engine="pyogrio")


@lru_cache(None)
def foreign():
    """(b) Hong Kong Ado-Tai is painted in Chinese land colours (see cn_extra)."""
    cp = f"{CACHE}/foreign_alb.gpkg"
    if os.path.exists(cp):
        return gpd.read_file(cp, engine="pyogrio")
    g = _ne()[["ADM0_A3", "geometry"]]
    g["geometry"] = g.geometry.make_valid()
    g = gpd.clip(g, box(90, -8, 140, 40))
    g = g.to_crs(ALB)
    g["geometry"] = g.geometry.simplify(300)
    g.to_file(cp, engine="pyogrio")
    return g


def ensure_datav():
    dst = f"{BND}/china_full_datav.json"
    if not os.path.exists(dst):
        urllib.request.urlretrieve("https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json", dst)
    return dst


@lru_cache(None)
def datav():
    """Return (China Provincial Land, 9 Lines 100,000_JD) — Alberts."""
    g = gpd.read_file(ensure_datav(), engine="pyogrio")
    g["adcode"] = g["adcode"].astype(str)
    jd = g[g["adcode"] == "100000_JD"].to_crs(ALB)
    land = g[g["adcode"] != "100000_JD"].copy()
    land["geometry"] = land.geometry.make_valid().buffer(0)
    land = land.to_crs(ALB)
    land["geometry"] = land.geometry.simplify(800)
    return land, jd


# - - - Scope and grids - - -
@lru_cache(None)
def map_extent(pad=0.03):
    xmin, ymin, xmax, ymax = prov4().total_bounds
    dx, dy = (xmax - xmin) * pad, (ymax - ymin) * pad
    return (xmin - dx, xmax + dx, ymin - dy, ymax + dy)   # (x0, x1, y0, y1)


def extent_aspect(ext=None):
    x0, x1, y0, y1 = ext or map_extent()
    return (x1 - x0) / (y1 - y0)


def lonlat_box_extent(lon0, lon1, lat0, lat1, n=100):
    lons = np.r_[np.linspace(lon0, lon1, n), np.full(n, lon1), np.linspace(lon1, lon0, n), np.full(n, lon0)]
    lats = np.r_[np.full(n, lat0), np.linspace(lat0, lat1, n), np.full(n, lat1), np.linspace(lat1, lat0, n)]
    x, y = fwd(lons, lats)
    return (x.min(), x.max(), y.min(), y.max()), (x, y)


def make_grid(res, ext=None):
    """returns (transform, (h, w), extant) - an Albers rule grid that covers extras (resm)."""
    x0, x1, y0, y1 = ext or map_extent()
    x0 = np.floor(x0 / res) * res; y1 = np.ceil(y1 / res) * res
    w = int(np.ceil((x1 - x0) / res)); h = int(np.ceil((y1 - y0) / res))
    tr = from_origin(x0, y1, res, res)
    return tr, (h, w), (x0, x0 + w * res, y1 - h * res, y1)


def prov_mask(tr, shape):
    """True = Four Provinces."""
    return features.geometry_mask([prov4_union()], out_shape=shape, transform=tr, invert=True)


def warp_file(path, tr, shape, resampling, src_nodata=None, dst_nodata=None, dtype=None):
    """Re-project directly from file to Albers grid. Category data for Resampling.nearest, continuous data for Resampling.bilinear."""
    with rasterio.open(path) as s:
        nd = s.nodata if src_nodata is None else src_nodata
        dt = dtype or s.dtypes[0]
        dn = nd if dst_nodata is None else dst_nodata
        out = np.full(shape, dn if dn is not None else 0, dtype=dt)
        reproject(rasterio.band(s, 1), out, src_nodata=nd, dst_transform=tr, dst_crs=ALB,
                  dst_nodata=dn, resampling=resampling, num_threads=8, warp_mem_limit=4096)
    return out


def warp_array(arr, src_tr, src_crs, tr, shape, resampling, src_nodata=None, dst_nodata=None):
    out = np.full(shape, dst_nodata if dst_nodata is not None else 0, dtype=arr.dtype)
    reproject(arr, out, src_transform=src_tr, src_crs=src_crs, src_nodata=src_nodata,
              dst_transform=tr, dst_crs=ALB, dst_nodata=dst_nodata, resampling=resampling, num_threads=8)
    return out


# - - - - - The base chart and super-layer - - -
def base_map(ax, ext=None, land4=True):
    ext = ext or map_extent()
    ax.set_facecolor(C["ocean"])
    fo = foreign()
    cn_like = fo["ADM0_A3"].isin(["TWN", "HKG", "MAC"])
    fo[~cn_like & (fo["ADM0_A3"] != "CHN")].plot(ax=ax, color=C["foreign"], edgecolor="#FFFFFF",
                                                 linewidth=0.3, zorder=1)
    fo[cn_like].plot(ax=ax, color=C["neighbor"], edgecolor=C["neighbor_edge"], linewidth=0.3, zorder=1)
    neighbors().plot(ax=ax, color=C["neighbor"], edgecolor=C["neighbor_edge"], linewidth=0.35, zorder=1.1)
    if land4:
        prov4_lines().plot(ax=ax, color=C["land4"], edgecolor="none", zorder=1.5)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(C["frame"]); s.set_linewidth(0.6)
    return ext


def draw_bounds(ax, county=True, prov_lw=0.7, county_lw=0.18):
    if county:
        counties_lines().boundary.plot(ax=ax, color=C["county_edge"], linewidth=county_lw, zorder=4)
    prov4_lines().boundary.plot(ax=ax, color=C["prov_edge"], linewidth=prov_lw, zorder=5)


def imshow_grid(ax, arr, ext, **kw):
    kw.setdefault("interpolation", "nearest")
    kw.setdefault("zorder", 2)
    return ax.imshow(arr, extent=ext, origin="upper", **kw)


def add_prov_labels(ax, fs=FS_BODY, which=None, override=None):
    pos = dict(PROV_LBL); pos.update(override or {})
    for k, (lon, lat) in pos.items():
        if which and k not in which:
            continue
        x, y = fwd(lon, lat)
        ax.text(x, y, PROV_ZH[k], fontsize=fs, color="#1A1A1A", ha="center", va="center", zorder=9,
                fontweight="bold", path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])


def add_graticule(ax, step=2, lon_labels=True, lat_labels=True, lon_range=(96, 128), lat_range=(10, 36),
                  fs=FS_NOTE, lw=0.35, decimals=0):
    """Pyproj generates longitude grids; longitude marks are in the following frame, latitudes are in the left frame."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    lats_d = np.linspace(lat_range[0], lat_range[1], 400)
    lons_d = np.linspace(lon_range[0], lon_range[1], 400)
    xt, xl, yt, yl = [], [], [], []
    fmt = (lambda v: f"{v:.{decimals}f}") if decimals else (lambda v: f"{int(round(v))}")
    for lon in np.arange(np.ceil(lon_range[0] / step) * step, lon_range[1] + 1e-9, step):
        x, y = fwd(np.full_like(lats_d, lon), lats_d)
        ax.plot(x, y, color=C["grat"], lw=lw, zorder=3, solid_capstyle="butt")
        if y.min() <= y0 <= y.max():
            xb = np.interp(y0, y, x)
            if x0 < xb < x1:
                xt.append(xb); xl.append(f"{fmt(lon)}°E")
    for lat in np.arange(np.ceil(lat_range[0] / step) * step, lat_range[1] + 1e-9, step):
        x, y = fwd(lons_d, np.full_like(lons_d, lat))
        ax.plot(x, y, color=C["grat"], lw=lw, zorder=3, solid_capstyle="butt")
        if x.min() <= x0 <= x.max():
            yb = np.interp(x0, x, y)
            if y0 < yb < y1:
                yt.append(yb); yl.append(f"{fmt(lat)}°N")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    if lon_labels:
        ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=fs)
    else:
        ax.set_xticks(xt); ax.set_xticklabels([])
    if lat_labels:
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=fs, rotation=90, va="center")
    else:
        ax.set_yticks(yt); ax.set_yticklabels([])
    ax.tick_params(direction="out", length=2, width=0.5, colors="#333333")


def add_scalebar(ax, km=200, loc=(0.04, 0.045), fs=FS_NOTE, h_frac=0.012, compact=False):
    """Part scale (Albers, etc., < 1% error in the standard latitude scale). Compact=True for small panel (single + "N km"."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    L = km * 1000.0
    bx = x0 + loc[0] * (x1 - x0); by = y0 + loc[1] * (y1 - y0)
    hh = h_frac * (y1 - y0)
    if compact:
        ax.add_patch(Rectangle((bx, by), L, hh, facecolor="#000000", edgecolor="#000000", linewidth=0.5, zorder=12))
        ax.text(bx + L / 2, by + hh * 1.8, f"{km:g} km", ha="center", va="bottom", fontsize=fs, zorder=12,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
        return
    for i, col in enumerate(["#000000", "#FFFFFF"]):
        ax.add_patch(Rectangle((bx + i * L / 2, by), L / 2, hh, facecolor=col, edgecolor="#000000",
                               linewidth=0.5, zorder=12))
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    for v, xx in [(0, bx), (km // 2, bx + L / 2), (km, bx + L)]:
        ax.text(xx, by + hh * 1.6, f"{v}", ha="center", va="bottom", fontsize=fs, zorder=12, path_effects=halo)
    ax.text(bx + L + 0.012 * (x1 - x0), by + hh / 2, "km", ha="left", va="center", fontsize=fs, zorder=12,
            path_effects=halo)


def add_north(ax, loc=(0.065, 0.80), size=0.085, fs=FS_BODY):
    """Point the northerly needle, rotated in the direction of the sub-middle at the location."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    px = x0 + loc[0] * (x1 - x0); py = y0 + loc[1] * (y1 - y0)
    lon, lat = inv(px, py)
    qx, qy = fwd(lon, lat + 0.2)
    d = np.array([qx - px, qy - py]); d /= np.linalg.norm(d)
    L = size * (y1 - y0)
    tip = (px + d[0] * L, py + d[1] * L)
    ax.annotate("", xy=tip, xytext=(px, py), zorder=12,
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color="black", lw=1.0,
                                shrinkA=0, shrinkB=0))
    ax.text(tip[0] + d[0] * 0.02 * (y1 - y0), tip[1] + d[1] * 0.02 * (y1 - y0), "N", ha="center",
            va="bottom", fontsize=fs, fontweight="bold", zorder=12,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])


SCS_BOX = (105, 125, 3, 25)


def add_scs_inset(ax, width_frac=0.22, pad=0.012, corner="lr", fs=FS_NOTE, rect=None):
    """The islands of the South China Sea at the lower right corner are shown with maps (DataV; nine lines adcode=100,000_JD).
    The South China Sea inset is illustrative. Use an approved official basemap for publication."""
    ext, _ = lonlat_box_extent(*SCS_BOX)
    ar = (ext[1] - ext[0]) / (ext[3] - ext[2])
    fig = ax.figure
    pos = ax.get_position()
    ax_w_in = pos.width * fig.get_figwidth(); ax_h_in = pos.height * fig.get_figheight()
    if rect is None:
        w = width_frac
        h = w * ax_w_in / ax_h_in / ar
        rect = (1 - pad * ax_h_in / ax_w_in - w, pad, w, h) if corner == "lr" else rect
    iax = ax.inset_axes(rect, transform=ax.transAxes, zorder=20)
    land, jd = datav()
    iax.set_facecolor(C["ocean"])
    fo = foreign()
    fo[~fo["ADM0_A3"].isin(["CHN", "TWN", "HKG", "MAC"])].plot(ax=iax, color=C["foreign"], edgecolor="#FFFFFF",
                                                               linewidth=0.2)
    land.plot(ax=iax, color=C["neighbor"], edgecolor="none")
    prov4_lines().plot(ax=iax, color="#9A9A9A", edgecolor="none")
    jd.plot(ax=iax, color="#333333", edgecolor="#333333", linewidth=0.5)
    iax.set_xlim(ext[0], ext[1]); iax.set_ylim(ext[2], ext[3])
    iax.set_xticks([]); iax.set_yticks([])
    for s in iax.spines.values():
        s.set_visible(True); s.set_linewidth(0.6); s.set_color("#333333")
    iax.text(0.95, 0.04, 'South China Sea inset', transform=iax.transAxes, ha="right", va="bottom", fontsize=fs, zorder=5,
             path_effects=[pe.withStroke(linewidth=1.6, foreground=C["ocean"])])
    return iax


def add_lonlat_box(ax, lon0, lon1, lat0, lat1, color="#000000", lw=1.0, ls="-", label=None,
                   label_lonlat=None, fs=FS_BODY, ha="center", va="bottom"):
    _, (x, y) = lonlat_box_extent(lon0, lon1, lat0, lat1)
    ax.plot(x, y, color=color, lw=lw, ls=ls, zorder=11)
    if label:
        lx, ly = fwd(*label_lonlat)
        ax.text(lx, ly, label, color=color, fontsize=fs, fontweight="bold", ha=ha, va=va, zorder=11,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])


def panel_label(ax, text, fs=FS_BODY + 0.5):
    ax.set_title(text, fontsize=fs, loc="left", pad=3, fontweight="bold")


def add_cbar(fig, rect, mappable, label, extend="neither", ticks=None, ticklabels=None,
             orientation="horizontal", fs_label=FS_BODY, fs_tick=FS_NOTE, extendfrac=0.04):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, extend=extend, ticks=ticks,
                      extendfrac=extendfrac)
    if ticklabels is not None:
        cb.set_ticklabels(ticklabels)
    cb.set_label(label, fontsize=fs_label, labelpad=2)
    cb.ax.tick_params(labelsize=fs_tick, length=2, width=0.5, pad=1.5)
    cb.outline.set_linewidth(0.5)
    return cb


def legend_patches(items, edge="#7F7F7F"):
    return [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=edge, linewidth=0.4, label=l) for l, c in items]


def data_note(fig, text, y_cm=0.15, x_cm=0.3, fs=FS_NOTE):
    fig.text(x_cm / (fig.get_figwidth() / CM), y_cm / (fig.get_figheight() / CM), text, fontsize=fs,
             ha="left", va="bottom", color="#333333")


def new_fig(w_cm, h_cm):
    return plt.figure(figsize=(w_cm * CM, h_cm * CM))


def add_ax_cm(fig, l, b, w, h):
    W = fig.get_figwidth() / CM; H = fig.get_figheight() / CM
    return fig.add_axes([l / W, b / H, w / W, h / H])


def check_fonts(fig, minimum=FS_NOTE):
    small = []
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < minimum - 1e-6:
            small.append((t.get_text()[:20], t.get_fontsize()))
    if small:
        print("WARNING font < %.1f pt:" % minimum, small[:10])
    return small


def save(fig, name):
    check_fonts(fig)
    out = f"{FIG}/{name}_v2"
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=300)
    plt.close(fig)
    print("saved", out + ".pdf/.png")


def cache_npz(name, fn):
    p = f"{CACHE}/{name}.npz"
    if os.path.exists(p):
        return dict(np.load(p, allow_pickle=False))
    d = fn()
    np.savez_compressed(p, **d)
    return d


# - - - - The farm product category grid (demonstrated) - - -
PRODUCTS = {"CACDv1": {"cv": 1, "nd": 3}, "CACDorig": {"cv": 1, "nd": 255}, "CLCD": {"cv": 1, "nd": 0}}
PROD_ZH = {"CACDv1": "CACD-v1", "CACDorig": 'Original CACD', "CLCD": "CLCD"}
CROP = f"{BASE}/crop"


def read_decimated(path, target_res_m):
    """Read it in GDAL's nearest neighbourhood (with a rare resolution of about 1/2 of the target grid), returns (arr, transform, crs)."""
    with rasterio.open(path) as s:
        src_m = s.res[0] * (111320.0 if s.crs.is_geographic else 1.0)
        f = max(1, int(target_res_m / 2.0 / src_m))
        h, w = s.height // f, s.width // f
        arr = s.read(1, out_shape=(h, w), resampling=Resampling.nearest)
        tr = s.transform * s.transform.scale(s.width / w, s.height / h)
        return arr, tr, s.crs


def class_grid(raw, nd, cv, tr, shape, src_tr, src_crs):
    """Recent re-projected classification: 0 = outside four provinces, 1 = arable land, 2 = non-arable land, 3 = no observations. 4 voivodship masked by metacent centre."""
    out = warp_array(raw, src_tr, src_crs, tr, shape, Resampling.nearest, src_nodata=None, dst_nodata=nd)
    m = prov_mask(tr, shape)
    cls = np.zeros(shape, np.uint8)
    cls[m & (out == cv)] = 1
    cls[m & (out != cv) & (out != nd)] = 2
    cls[m & (out == nd)] = 3
    return cls


def crop_class(prod, year, res):
    name = f"cls_{prod}_{year}_{int(res)}m"
    def _f():
        tr, shape, ext = make_grid(res)
        raw, stt, scrs = read_decimated(f"{CROP}/{prod}_{year}_region.tif", res)
        meta = PRODUCTS[prod]
        return {"cls": class_grid(raw, meta["nd"], meta["cv"], tr, shape, stt, scrs)}
    return cache_npz(name, _f)["cls"]


def small_label_kw():
    return dict(fs=FS_NOTE)
