"""E2 period change decomposition: gross loss/gain/net + annualized loss rate
per province per product for consecutive common years. Main regions emphasized."""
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
PERIODS=[(1990,2000),(2000,2010),(2010,2020)]

def load(prod,y):
    s=rasterio.open(f"{CROP}/{prod}_{y}_region.tif"); return s,s.read(1)

def main():
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    res={}
    for prod,meta in PRODUCTS.items():
        res[prod]={}
        # precompute province label grid per product CRS (same grid all years of product)
        s0,_=load(prod,1990); crs=s0.crs; H,W=s0.height,s0.width; tr=s0.transform; s0.close()
        isproj=crs.is_projected
        if not isproj: ra=pixel_area_km2_lat(tr,H,W)
        else: pa=abs(tr.a*tr.e)/1e6
        gp=prov.to_crs(crs)
        labels=rasterize([(g,i+1) for i,g in enumerate(gp.geometry)],out_shape=(H,W),transform=tr,fill=0,dtype="int32")
        for pr in PROV:
            res[prod][pr]={}
        for (ya,yb) in PERIODS:
            sa,aa=load(prod,ya); sb,ab=load(prod,yb)
            ca=np.isin(aa,meta["cv"]); cb=np.isin(ab,meta["cv"]); v=(aa!=meta["nd"])&(ab!=meta["nd"])
            loss=ca&~cb&v; gain=~ca&cb&v; base=ca&v
            sa.close(); sb.close()
            lab=labels.ravel()
            if not isproj:
                areaimg=np.broadcast_to(ra[:,None],labels.shape).ravel()
                Lc=np.bincount(lab,weights=(loss.ravel()*areaimg),minlength=len(PROV)+1)[1:]
                Gc=np.bincount(lab,weights=(gain.ravel()*areaimg),minlength=len(PROV)+1)[1:]
                Bc=np.bincount(lab,weights=(base.ravel()*areaimg),minlength=len(PROV)+1)[1:]
            else:
                Lc=np.bincount(lab,weights=loss.ravel().astype('f8'),minlength=len(PROV)+1)[1:]*pa
                Gc=np.bincount(lab,weights=gain.ravel().astype('f8'),minlength=len(PROV)+1)[1:]*pa
                Bc=np.bincount(lab,weights=base.ravel().astype('f8'),minlength=len(PROV)+1)[1:]*pa
            for i,pr in enumerate(PROV):
                L=float(Lc[i]); G=float(Gc[i]); B=float(Bc[i]); net=G-L
                ann=(L/B/(yb-ya)*100) if B>0 else None
                res[prod][pr][f"{ya}-{yb}"]={"gross_loss_km2":round(L,1),"gross_gain_km2":round(G,1),
                    "net_change_km2":round(net,1),"annualized_loss_rate_pct":round(ann,4) if ann else None}
            print(f"  {prod} {ya}-{yb} done",flush=True)
    json.dump(res,open(f"{OUT}/period_change.json","w"),indent=2,ensure_ascii=False)
    print("PERIOD_CHANGE written",flush=True)

if __name__=="__main__": main()
