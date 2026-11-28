"""E2/E3 cross-product analysis on a COMMON 1km EPSG:4326 grid.
- Resample each product's cropland mask to 1km fractional cropland (mean of 30m crop pixels).
- Compute per-product cropland area agreement, IoU, and disagreement (max-min of crop fraction).
- County-level loss rate (2010-2020), Moran's I, LISA on 1km grid.
Outputs JSON + a disagreement GeoTIFF for later maps.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time
import numpy as np, rasterio, geopandas as gpd
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.features import rasterize

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
PRODUCTS={"CACDv1":{"cv":[1],"nd":3,"crs":"ll"},
          "CACDorig":{"cv":[1],"nd":255,"crs":"ll"},
          "CLCD":{"cv":[1],"nd":0,"crs":"albers"}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
# common 1km grid in EPSG:4326 over study bbox
BBOX=(104.3,18.0,118.6,30.2)
DEG=1/111.32  # ~1km in degrees (approx; grid is analysis unit, not area source)

def build_grid(res_deg=DEG):
    left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/res_deg)); h=int(np.ceil((top-bottom)/res_deg))
    tr=from_origin(left, top, res_deg, res_deg)
    return tr,w,h

def crop_fraction_on_grid(prod, year, tr, w, h):
    """Resample product cropland (binary) & valid mask to the 1km grid as fractions."""
    meta=PRODUCTS[prod]; fp=f"{CROP}/{prod}_{year}_region.tif"
    if not os.path.exists(fp): return None,None
    with rasterio.open(fp) as s:
        arr=s.read(1)
        iscrop=np.isin(arr,meta["cv"]).astype("float32")
        isvalid=(arr!=meta["nd"]).astype("float32")
        dst_crop=np.zeros((h,w),"float32"); dst_val=np.zeros((h,w),"float32")
        reproject(iscrop,dst_crop,src_transform=s.transform,src_crs=s.crs,
                  dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
        reproject(isvalid,dst_val,src_transform=s.transform,src_crs=s.crs,
                  dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    return dst_crop,dst_val

def disagreement(year=2020):
    tr,w,h=build_grid()
    fracs={}; vals={}
    for prod in PRODUCTS:
        cf,vf=crop_fraction_on_grid(prod,year,tr,w,h)
        if cf is None: print(f"  skip {prod} {year}"); continue
        fracs[prod]=cf; vals[prod]=vf
        print(f"  gridded {prod} {year}",flush=True)
    if len(fracs)<2: return None
    common=np.ones((h,w),bool)
    for prod in vals: common &= (vals[prod]>0.5)
    stack=np.stack([fracs[p] for p in fracs],0)
    dis=(stack.max(0)-stack.min(0))  # 0..1 fraction disagreement
    dis_pp=dis*100.0
    out={}
    out["year"]=year; out["grid_cells_common"]=int(common.sum())
    out["disagreement_mean_pp"]=round(float(dis_pp[common].mean()),3)
    out["disagreement_median_pp"]=round(float(np.median(dis_pp[common])),3)
    out["disagreement_p90_pp"]=round(float(np.percentile(dis_pp[common],90)),3)
    out["disagreement_p99_pp"]=round(float(np.percentile(dis_pp[common],99)),3)
    # binary IoU per pair at 0.5 threshold on common cells
    pr=list(fracs.keys())
    out["pairwise"]={}
    for i in range(len(pr)):
        for j in range(i+1,len(pr)):
            a=fracs[pr[i]]>=0.5; b=fracs[pr[j]]>=0.5
            inter=np.count_nonzero(a&b&common); union=np.count_nonzero((a|b)&common)
            # area-ish: crop fraction sums
            ai=float(fracs[pr[i]][common].sum()); aj=float(fracs[pr[j]][common].sum())
            out["pairwise"][f"{pr[i]}|{pr[j]}"]={
                "cropland_IoU":round(inter/union,4) if union else None,
                "mean_frac_i":round(ai/common.sum(),4),"mean_frac_j":round(aj/common.sum(),4)}
    # save disagreement raster
    prof={"driver":"GTiff","height":h,"width":w,"count":1,"dtype":"float32",
          "crs":"EPSG:4326","transform":tr,"compress":"deflate","nodata":-1}
    disout=dis_pp.copy(); disout[~common]=-1
    with rasterio.open(f"{OUT}/disagreement_{year}_1km.tif","w",**prof) as d: d.write(disout,1)
    json.dump(out,open(f"{OUT}/disagreement_{year}.json","w"),indent=2,ensure_ascii=False)
    print(f"DISAGREEMENT {year} written: mean {out['disagreement_mean_pp']}pp",flush=True)
    return out

if __name__=="__main__":
    y=int(sys.argv[1]) if len(sys.argv)>1 else 2020
    disagreement(y)
    print("ANALYZE2_DONE",flush=True)
