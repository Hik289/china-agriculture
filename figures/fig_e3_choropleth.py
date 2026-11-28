"""E3: 县域分级设色地图 (2010-2020 退出率%, CACD-v1 主产品, 四省统一色阶)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all
from mapstyle import add_scalebar, add_north_arrow, data_year_note, basemap_note

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; BND = f"{BASE}/boundary"; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import geopandas as gpd

with open(f"{EXP}/county_loss_CACDv1.json") as f:
    county = json.load(f)
rec_by_gid = {r["GID_3"]: r for r in county}

counties = gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg", engine="pyogrio")
counties["loss_rate"] = counties["GID_3"].map(lambda g: rec_by_gid.get(g, {}).get("loss_rate_pct"))
prov = gpd.read_file(f"{BND}/prov_4_adm1.gpkg", engine="pyogrio")

fig, ax = plt.subplots(figsize=(7.4, 6.6))
vmin, vmax = 0, counties["loss_rate"].quantile(0.98)
counties.plot(column="loss_rate", ax=ax, cmap="YlOrRd", vmin=vmin, vmax=vmax,
              edgecolor='#666666', linewidth=0.25, legend=True,
              legend_kwds={'label': "2010-2020 耕地退出率 (%)", 'shrink': 0.65, 'pad': 0.02},
              missing_kwds={'color': '#DDDDDD', 'label': '无数据/样本不足'})
prov.boundary.plot(ax=ax, color='#222222', linewidth=1.0, zorder=5)
ax.set_xticks([]); ax.set_yticks([])
add_north_arrow(ax, location=(0.92, 0.90))
add_scalebar(ax, length_km=150, location=(0.05, 0.05))
data_year_note(ax, "数据: CACD-v1, 2010-2020; 单位: 县(GADM ADM3)")
basemap_note(ax)
ax.set_title("南方四省县域耕地退出率 (2010-2020)", fontsize=11.5)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_county_lossrate_choropleth")
plt.close(fig)
print("saved e3_county_lossrate_choropleth")
