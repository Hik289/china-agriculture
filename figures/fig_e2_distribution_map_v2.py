"""Render the cropland distribution by year and product with the shared map style."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

RES = 1500.0
PRODS = ["CACDv1", "CACDorig", "CLCD"]
YEARS = [1990, 2000, 2010, 2020, 2021]
COLS = {1: M.OKABE["green"], 2: M.C["nonCrop"], 3: "#FFFFFF"}
cmap = mcolors.ListedColormap([COLS[1], COLS[2], COLS[3]])
norm = mcolors.BoundaryNorm([0.5, 1.5, 2.5, 3.5], 3)
tr, shape, ext = M.make_grid(RES)

W = M.FULL_W_CM
L, R, G = 1.25, 0.25, 0.14
pw = (W - L - R - 4 * G) / 5
ph = pw / M.extent_aspect(ext)
B0, TOPM, VG = 3.35, 0.55, 0.16
H = B0 + 3 * ph + 2 * VG + TOPM
fig = M.new_fig(W, H)
stats = {}
for i, prod in enumerate(PRODS):
    for j, yr in enumerate(YEARS):
        ax = M.add_ax_cm(fig, L + j * (pw + G), B0 + (2 - i) * (ph + VG), pw, ph)
        M.base_map(ax, ext)
        if prod == "CLCD" and yr == 2021:
            M.prov4_lines().plot(ax=ax, color=M.C["nodata_panel"], edgecolor="none", zorder=2)
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes, ha="center", va="center", fontsize=M.FS_BODY,
                    fontweight="bold", zorder=15, path_effects=[M.pe.withStroke(linewidth=2, foreground="white")])
            ax.text(0.5, 0.36, 'No CLCD observations for 2021', transform=ax.transAxes, ha="center", va="center",
                    fontsize=M.FS_NOTE, zorder=15, path_effects=[M.pe.withStroke(linewidth=2, foreground="white")])
        else:
            cls = M.crop_class(prod, yr, RES)
            stats[(prod, yr)] = [int((cls == k).sum()) for k in (1, 2, 3)]
            M.imshow_grid(ax, np.ma.masked_equal(cls, 0), ext, cmap=cmap, norm=norm)
        M.draw_bounds(ax, county=False, prov_lw=0.45)
        M.add_graticule(ax, step=4, lon_labels=(i == 2), lat_labels=(j == 0), lw=0.3)
        M.add_north(ax, loc=(0.10, 0.70), size=0.16, fs=M.FS_NOTE)
        M.add_scalebar(ax, km=300, loc=(0.06, 0.06), compact=True, h_frac=0.02)
        if i == 0:
            ax.set_title(str(yr), fontsize=M.FS_BODY + 1, fontweight="bold", pad=3)
        if j == 0:
            fig.text(0.22 / W, (B0 + (2 - i) * (ph + VG) + ph / 2) / H, M.PROD_ZH[prod], rotation=90,
                     ha="left", va="center", fontsize=M.FS_BODY + 1, fontweight="bold")
        if i == 0 and j == 0:
            M.add_prov_labels(ax, fs=M.FS_NOTE, override={"Guangdong": (113.3, 24.3), "Hainan": (112.2, 19.2)})
print(stats)

# The only islands in the South Sea with a map: the lower right corner.
_, scs_xy = M.lonlat_box_extent(*M.SCS_BOX)
iw = 2.35; ih = iw / ((scs_xy[0].max() - scs_xy[0].min()) / (scs_xy[1].max() - scs_xy[1].min()))
iax_host = M.add_ax_cm(fig, W - R - iw, 0.5, iw, ih)
iax_host.set_axis_off()
M.add_scs_inset(iax_host, rect=(0, 0, 1, 1))

fig.legend(handles=M.legend_patches([('Cropland', COLS[1]), ('Non-cropland', COLS[2]), ('Unobserved', COLS[3]),
                                     ('Product unavailable', M.C["nodata_panel"])]),
           loc="center left", bbox_to_anchor=(L / W, 1.85 / H), ncol=4, frameon=False, handlelength=1.3,
           columnspacing=1.2)
M.data_note(fig, 'Data: CACD-v1, original CACD, and CLCD (1990–2021). 1.5 km display grid using nearest-neighbor sampling.',
            y_cm=0.75, x_cm=L)
M.save(fig, "e2_cropland_distribution_map")
