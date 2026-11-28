"""Render a county-level map of 2010–2020 cropland loss rates."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mapstyle_v2 as M
M.setup_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

county = json.load(open(f"{M.BASE}/out/county_loss_CACDv1.json"))
rate = {r["GID_3"]: r.get("loss_rate_pct") for r in county}
g = M.counties().copy()
g["loss"] = g["GID_3"].map(rate)
print("counties", len(g), "with value", g["loss"].notna().sum(), "max", g["loss"].max())

VMAX = 60
bounds = np.arange(0, VMAX + 1, 10)
base = plt.get_cmap("magma_r")
cmap = mcolors.ListedColormap(base(np.linspace(0.08, 0.80, len(bounds))))   # 6 classes + over
cols = cmap.colors
cmap = mcolors.ListedColormap(cols[:-1]); cmap.set_over(cols[-1])
norm = mcolors.BoundaryNorm(bounds, cmap.N)

W, H = 11.5, 12.6
fig = M.new_fig(W, H)
ax = M.add_ax_cm(fig, 1.0, 2.6, 10.2, 10.2 / M.extent_aspect())
M.base_map(ax)
g[g["loss"].notna()].plot(ax=ax, column="loss", cmap=cmap, norm=norm, edgecolor="none", zorder=2)
g[g["loss"].isna()].plot(ax=ax, color="#BDBDBD", hatch="////", edgecolor="#8A8A8A", linewidth=0, zorder=2)
M.draw_bounds(ax, county=True, county_lw=0.2)
M.add_graticule(ax, step=2)
M.add_prov_labels(ax)
M.add_north(ax)
M.add_scalebar(ax, km=200)
M.add_scs_inset(ax)

sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
M.add_cbar(fig, [1.6 / W, 1.25 / H, 6.4 / W, 0.28 / H], sm, 'Cropland loss rate (%, capped at 60)',
           extend="max", ticks=bounds, ticklabels=[str(b) for b in bounds[:-1]] + ["≥60"])
if g["loss"].isna().any():
    fig.legend(handles=M.legend_patches([('No data', "#BDBDBD")]), loc="lower left",
               bbox_to_anchor=(8.6 / W, 1.05 / H), frameon=False, handlelength=1.2)
M.data_note(fig, 'Data: CACD-v1 (2010–2020); 297 GADM 4.1 ADM3 units.')
M.save(fig, "e3_county_lossrate_choropleth")
