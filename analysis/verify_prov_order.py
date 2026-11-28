"""Check the province-order issue by recalculating 2010–2020 CACD net change with named masks."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import numpy as np, rasterio, geopandas as gpd, json, sys
from rasterio.features import rasterize
from metrics_lib import pixel_area_km2_lat
PROV=['Hainan','Guangdong','Jiangxi','Guangxi']
s0=rasterio.open(f'{CFG.DATA_DIR}/crop/CACDv1_2010_region.tif')
s1=rasterio.open(f'{CFG.DATA_DIR}/crop/CACDv1_2020_region.tif')
a0=s0.read(1); a1=s1.read(1); tr=s0.transform; H,W=s0.height,s0.width
ra=pixel_area_km2_lat(tr,H,W)[:,None]
c0=np.isin(a0,[1]); c1=np.isin(a1,[1]); v=(a0!=3)&(a1!=3)
loss=c0&~c1&v; gain=~c0&c1&v
prov=gpd.read_file(f'{CFG.DATA_DIR}/boundary/prov_4_adm1.gpkg').to_crs(s0.crs)
print("=== NAME-EXPLICIT CACDv1 2010-2020 net change ===")
res={}
for pr in PROV:
    g=prov[prov.NAME_1==pr]
    m=rasterize([(gg,1) for gg in g.geometry],out_shape=(H,W),transform=tr,fill=0,dtype='uint8').astype(bool)
    L=float(((loss&m)*np.broadcast_to(ra,m.shape)).sum())
    G=float(((gain&m)*np.broadcast_to(ra,m.shape)).sum())
    res[pr]={"loss":round(L,1),"gain":round(G,1),"net":round(G-L,1)}
    print(f"  {pr}: loss={L:.1f} gain={G:.1f} net={G-L:.1f}")
s0.close(); s1.close()
# Compare EDA period_change.json
d=json.load(open(f'{CFG.DATA_DIR}/out/period_change.json'))
print("=== EDA period_change.json CACDv1 2010-2020 ===")
for pr in PROV:
    e=d['CACDv1'][pr]['2010-2020']
    mism="" if abs(e['net_change_km2']-res[pr]['net'])<1 else "  <<< MISMATCH"
    print(f"  {pr}: net={e['net_change_km2']} (name-explicit {res[pr]['net']}){mism}")
