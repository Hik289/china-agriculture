"""E3: county-level loss rate (2010-2020) per province + global Moran's I & LISA
on 1km grid of loss rate, per product. Also slope stratification stub (needs DEM).
Outputs out/county_metrics.json, out/moran_lisa.json."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json
import numpy as np, rasterio, geopandas as gpd
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.features import rasterize
from metrics_lib import pixel_area_km2_lat

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
PRODUCTS={"CACDv1":{"cv":[1],"nd":3,"crs":"ll"},
          "CACDorig":{"cv":[1],"nd":255,"crs":"ll"},
          "CLCD":{"cv":[1],"nd":0,"crs":"albers"}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
T0,T1=2010,2020

def masks(prod,year):
    meta=PRODUCTS[prod]; fp=f"{CROP}/{prod}_{year}_region.tif"
    s=rasterio.open(fp); arr=s.read(1)
    return s,arr,meta

def county_loss(product="CACDv1"):
    cty=gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg")
    s0,a0,meta=masks(product,T0); s1,a1,_=masks(product,T1)
    # assume same grid (same product/region crop) -> verify shape
    assert a0.shape==a1.shape, (a0.shape,a1.shape)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"])
    valid=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=crop0&~crop1&valid
    if meta["crs"]=="ll":
        ra=pixel_area_km2_lat(s0.transform,s0.height,s0.width)
    else:
        pa=abs(s0.res[0]*s0.res[1])/1e6
    recs=[]
    cty_p=cty.to_crs(s0.crs)
    for idx,row in cty_p.iterrows():
        m=rasterize([(row.geometry,1)],out_shape=(s0.height,s0.width),
                    transform=s0.transform,fill=0,dtype="uint8").astype(bool)
        if meta["crs"]=="ll":
            A0=float((( crop0&valid&m).sum(axis=1)*ra).sum())
            L =float((( loss&m).sum(axis=1)*ra).sum())
        else:
            A0=float((crop0&valid&m).sum()*pa); L=float((loss&m).sum()*pa)
        lr=(L/A0*100) if A0>0 else None
        recs.append({"GID_3":row.GID_3,"NAME_1":row.NAME_1,"NAME_3":row.NAME_3,
                     "A0_km2":round(A0,2),"loss_km2":round(L,2),
                     "loss_rate_pct":round(lr,3) if lr is not None else None})
    s0.close(); s1.close()
    json.dump(recs,open(f"{OUT}/county_loss_{product}.json","w"),indent=2,ensure_ascii=False)
    # per-province summary
    summ={}
    for pr in PROV:
        vals=[r["loss_rate_pct"] for r in recs if r["NAME_1"]==pr and r["loss_rate_pct"] is not None]
        if vals: summ[pr]={"n_county":len(vals),"loss_rate_mean":round(float(np.mean(vals)),3),
                           "loss_rate_median":round(float(np.median(vals)),3),
                           "loss_rate_min":round(min(vals),3),"loss_rate_max":round(max(vals),3)}
    print(f"COUNTY_LOSS {product}:",json.dumps(summ,ensure_ascii=False),flush=True)
    return recs,summ

def moran_lisa(product="CACDv1",res_deg=1/111.32):
    """Global Moran's I + LISA on 1km grid of loss fraction per province."""
    from libpysal.weights import lat2W
    from esda.moran import Moran
    s0,a0,meta=masks(product,T0); s1,a1,_=masks(product,T1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"]); valid=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=(crop0&~crop1&valid).astype("float32"); base=(crop0&valid).astype("float32")
    # grid to ~1km
    BBOX=(104.3,18.0,118.6,30.2); left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/res_deg)); h=int(np.ceil((top-bottom)/res_deg))
    tr=from_origin(left,top,res_deg,res_deg)
    dl=np.zeros((h,w),"float32"); db=np.zeros((h,w),"float32")
    reproject(loss,dl,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    reproject(base,db,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    s0.close(); s1.close()
    lr=np.where(db>0.01, dl/np.maximum(db,1e-6), np.nan)  # loss rate per cell
    out={}
    # per-province Moran using province mask
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    for pr in PROV:
        g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
        m=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
        valcell=m&np.isfinite(lr)&(db>0.05)
        if valcell.sum()<50: out[pr]={"status":"too_few_cells","n":int(valcell.sum())}; continue
        # build rook weight on full grid, subset
        W=lat2W(h,w,rook=True)
        idx=np.where(valcell.ravel())[0]
        from libpysal.weights import w_subset
        Ws=w_subset(W,idx.tolist()); Ws.transform='r'
        x=lr.ravel()[idx]
        mi=Moran(x,Ws,permutations=999)
        out[pr]={"n_cells":int(len(idx)),"moran_I":round(float(mi.I),4),
                 "p_sim":round(float(mi.p_sim),4),"loss_rate_mean_pct":round(float(np.nanmean(x)*100),3)}
        print(f"  MORAN {product} {pr}: I={mi.I:.3f} p={mi.p_sim:.3f} n={len(idx)}",flush=True)
    json.dump(out,open(f"{OUT}/moran_{product}.json","w"),indent=2,ensure_ascii=False)
    return out

if __name__=="__main__":
    prod=sys.argv[1] if len(sys.argv)>1 else "CACDv1"
    what=sys.argv[2] if len(sys.argv)>2 else "all"
    if what in ("county","all"): county_loss(prod)
    if what in ("moran","all"): moran_lisa(prod)
    print("ANALYZE3_DONE",flush=True)
