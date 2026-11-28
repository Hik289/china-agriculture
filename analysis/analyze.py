"""EDA analysis: inventory + per-product per-province cropland area (native grid)
+ cross-product disagreement on common 1km EPSG:4326 grid.
Writes JSON intermediates into out/ for the EDA report."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, glob
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling, transform_bounds, calculate_default_transform
import geopandas as gpd
from metrics_lib import pixel_area_km2_lat

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
os.makedirs(OUT, exist_ok=True)

PRODUCTS = {
 "CACDv1":   {"crop_vals":[1], "nodata":3,   "crs":"ll"},
 "CACDorig": {"crop_vals":[1], "nodata":255, "crs":"ll"},
 "CLCD":     {"crop_vals":[1], "nodata":0,   "crs":"albers"},  # 1=cropland
}
YEARS=[1990,2000,2010,2020,2021]
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]

def inventory():
    inv={}
    for prod in PRODUCTS:
        inv[prod]={}
        for y in YEARS:
            fp=f"{CROP}/{prod}_{y}_region.tif"
            if not os.path.exists(fp): 
                inv[prod][y]={"status":"missing"}; continue
            with rasterio.open(fp) as s:
                arr=s.read(1)
                v,c=np.unique(arr,return_counts=True)
                hist={int(a):int(b) for a,b in zip(v,c)}
                nd=PRODUCTS[prod]["nodata"]
                tot=arr.size; miss=hist.get(nd,0)
                inv[prod][y]={"status":"ok","crs":str(s.crs),"res":list(s.res),
                   "size":[s.width,s.height],"bounds":list(s.bounds),
                   "dtype":str(arr.dtype),"nodata":nd,
                   "hist":hist,"missing_frac":round(miss/tot,5),
                   "file_mb":round(os.path.getsize(fp)/1e6,1)}
    json.dump(inv, open(f"{OUT}/inventory.json","w"), indent=2, ensure_ascii=False)
    print("INVENTORY written", flush=True)
    return inv

def province_area():
    """Per product/province/year cropland area (km^2) in native grid."""
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    res={}
    for prod,meta in PRODUCTS.items():
        res[prod]={}
        for pr in PROV:
            geom=prov[prov.NAME_1==pr].geometry
            res[prod][pr]={}
            for y in YEARS:
                fp=f"{CROP}/{prod}_{y}_region.tif"
                if not os.path.exists(fp): res[prod][pr][y]=None; continue
                with rasterio.open(fp) as s:
                    g=geom.to_crs(s.crs)
                    mask=rasterize([(gg,1) for gg in g.geometry], out_shape=(s.height,s.width),
                                   transform=s.transform, fill=0, dtype="uint8").astype(bool)
                    arr=s.read(1)
                    iscrop=np.isin(arr, meta["crop_vals"]) & mask
                    valid=(arr!=meta["nodata"]) & mask
                    if meta["crs"]=="ll":
                        ra=pixel_area_km2_lat(s.transform, s.height, s.width)
                        area=float((iscrop.sum(axis=1)*ra).sum())
                        varea=float((valid.sum(axis=1)*ra).sum())
                        parea=float((mask.sum(axis=1)*ra).sum())
                    else:  # albers 30m => constant 0.0009 km^2/px
                        pa=abs(s.res[0]*s.res[1])/1e6
                        area=float(iscrop.sum()*pa); varea=float(valid.sum()*pa); parea=float(mask.sum()*pa)
                    res[prod][pr][y]={"crop_km2":round(area,1),"valid_km2":round(varea,1),
                                      "prov_km2":round(parea,1),"cover_frac":round(varea/parea,4) if parea else None}
                print(f"  area {prod} {pr} {y}: {area:.0f} km2", flush=True)
    json.dump(res, open(f"{OUT}/province_area.json","w"), indent=2, ensure_ascii=False)
    print("PROVINCE_AREA written", flush=True)
    return res

if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "all"
    if mode in ("inv","all"): inventory()
    if mode in ("area","all"): province_area()
    print("ANALYZE_DONE", flush=True)
