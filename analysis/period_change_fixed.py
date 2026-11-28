"""Calculate gross loss, gross gain, net change, and annualized rates for each period.

Province masks are selected by name to avoid relying on boundary feature order.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from metrics_lib import pixel_area_km2_lat
BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
PRODUCTS={"CACDv1":{"cv":[1],"nd":3},"CACDorig":{"cv":[1],"nd":255},"CLCD":{"cv":[1],"nd":0}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]

def load(prod,y):
    s=rasterio.open(f"{CROP}/{prod}_{y}_region.tif"); return s,s.read(1)

def prov_masks(prod):
    """Press NAME_1 to make (native grid)."""
    s,_=load(prod,1990); crs=s.crs; H,W=s.height,s.width; tr=s.transform; s.close()
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg").to_crs(crs)
    masks={}
    for pr in PROV:
        g=prov[prov.NAME_1==pr]
        masks[pr]=rasterize([(gg,1) for gg in g.geometry],out_shape=(H,W),transform=tr,fill=0,dtype="uint8").astype(bool)
    isproj=crs.is_projected
    if not isproj: areahelp=pixel_area_km2_lat(tr,H,W)[:,None]
    else: areahelp=abs(tr.a*tr.e)/1e6
    return masks,isproj,areahelp

def area_in(mask,isproj,areahelp):
    if not isproj: return float((mask*np.broadcast_to(areahelp,mask.shape)).sum())
    return float(mask.sum()*areahelp)

def main():
    res={}
    for prod,meta in PRODUCTS.items():
        res[prod]={pr:{} for pr in PROV}
        masks,isproj,ah=prov_masks(prod)
        periods=[(1990,2000),(2000,2010),(2010,2020)]
        if os.path.exists(f"{CROP}/{prod}_2021_region.tif"): periods.append((2020,2021))
        for (ya,yb) in periods:
            sa,aa=load(prod,ya); sb,ab=load(prod,yb); sa.close(); sb.close()
            ca=np.isin(aa,meta["cv"]); cb=np.isin(ab,meta["cv"]); v=(aa!=meta["nd"])&(ab!=meta["nd"])
            loss=ca&~cb&v; gain=~ca&cb&v; base=ca&v
            for pr in PROV:
                m=masks[pr]
                L=area_in(loss&m,isproj,ah); G=area_in(gain&m,isproj,ah); B=area_in(base&m,isproj,ah)
                res[prod][pr][f"{ya}-{yb}"]={"gross_loss_km2":round(L,1),"gross_gain_km2":round(G,1),
                    "net_change_km2":round(G-L,1),"annualized_loss_rate_pct":round(L/B/(yb-ya)*100,4) if B>0 else None}
            print(f"  {prod} {ya}-{yb} done",flush=True)
    json.dump(res,open(f"{OUT}/period_change_fixed.json","w"),indent=2,ensure_ascii=False)
    print("PERIOD_CHANGE_FIXED written",flush=True)
    # Key comparison printing: Three products Hainan 2010-2020 net change (former H_G3 evidence)
    print('=== Corrected Hainan net change, three products, 2010–2020 ===',flush=True)
    for prod in PRODUCTS:
        print(f"  {prod}: {res[prod]['Hainan']['2010-2020']}",flush=True)
    print('=== Corrected cumulative Hainan net change, three products, 1990–2020 ===',flush=True)
    for prod in PRODUCTS:
        n9000=res[prod]['Hainan']['1990-2000']['net_change_km2']
        n0010=res[prod]['Hainan']['2000-2010']['net_change_km2']
        n1020=res[prod]['Hainan']['2010-2020']['net_change_km2']
        print(f"  {prod}: 1990-2020 net = {round(n9000+n0010+n1020,1)}",flush=True)

if __name__=="__main__": main()
