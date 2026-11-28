"""E3 FAST: county-level loss rate (2010-2020) + global Moran's I & LISA on 1km grid.
Rasterize all counties ONCE into a label grid, then bincount per-county areas.
Outputs out/county_loss_{prod}.json, out/moran_{prod}.json, out/lisa_{prod}.json."""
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

def county_loss(product):
    meta=PRODUCTS[product]
    cty=gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg").reset_index(drop=True)
    s0=rasterio.open(f"{CROP}/{product}_{T0}_region.tif")
    s1=rasterio.open(f"{CROP}/{product}_{T1}_region.tif")
    a0=s0.read(1); a1=s1.read(1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"])
    valid=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=crop0&~crop1&valid
    base=crop0&valid
    # label grid: county index+1 (0=background)
    g=cty.to_crs(s0.crs)
    shapes=[(geom,i+1) for i,geom in enumerate(g.geometry)]
    labels=rasterize(shapes,out_shape=(s0.height,s0.width),transform=s0.transform,fill=0,dtype="int32")
    nC=len(cty)
    if meta["crs"]=="ll":
        ra=pixel_area_km2_lat(s0.transform,s0.height,s0.width)  # (H,)
        areaimg=np.broadcast_to(ra[:,None],labels.shape)
        # weighted bincount
        w_base=(base*areaimg).ravel(); w_loss=(loss*areaimg).ravel()
        lab=labels.ravel()
        A0=np.bincount(lab,weights=w_base,minlength=nC+1)[1:]
        L =np.bincount(lab,weights=w_loss,minlength=nC+1)[1:]
    else:
        pa=abs(s0.res[0]*s0.res[1])/1e6
        lab=labels.ravel()
        A0=np.bincount(lab,weights=base.ravel().astype("float64"),minlength=nC+1)[1:]*pa
        L =np.bincount(lab,weights=loss.ravel().astype("float64"),minlength=nC+1)[1:]*pa
    s0.close(); s1.close()
    recs=[]
    for i,row in cty.iterrows():
        a=float(A0[i]); l=float(L[i]); lr=(l/a*100) if a>0 else None
        recs.append({"GID_3":row.GID_3,"NAME_1":row.NAME_1,"NAME_3":row.NAME_3,
                     "A0_km2":round(a,2),"loss_km2":round(l,2),
                     "loss_rate_pct":round(lr,3) if lr is not None else None})
    json.dump(recs,open(f"{OUT}/county_loss_{product}.json","w"),indent=2,ensure_ascii=False)
    summ={}
    for pr in PROV:
        vals=[r["loss_rate_pct"] for r in recs if r["NAME_1"]==pr and r["loss_rate_pct"] is not None]
        if vals: summ[pr]={"n_county":len(vals),"loss_rate_mean":round(float(np.mean(vals)),3),
                           "loss_rate_median":round(float(np.median(vals)),3),
                           "loss_rate_min":round(min(vals),3),"loss_rate_max":round(max(vals),3)}
    print(f"COUNTY_LOSS {product}: "+json.dumps(summ,ensure_ascii=False),flush=True)
    return recs,summ

def moran_lisa(product,res_deg=1/111.32):
    from libpysal.weights import lat2W, w_subset
    from esda.moran import Moran, Moran_Local
    meta=PRODUCTS[product]
    s0=rasterio.open(f"{CROP}/{product}_{T0}_region.tif")
    s1=rasterio.open(f"{CROP}/{product}_{T1}_region.tif")
    a0=s0.read(1); a1=s1.read(1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"]); valid=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=(crop0&~crop1&valid).astype("float32"); base=(crop0&valid).astype("float32")
    BBOX=(104.3,18.0,118.6,30.2); left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/res_deg)); h=int(np.ceil((top-bottom)/res_deg))
    tr=from_origin(left,top,res_deg,res_deg)
    dl=np.zeros((h,w),"float32"); db=np.zeros((h,w),"float32")
    reproject(loss,dl,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    reproject(base,db,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    s0.close(); s1.close()
    lr=np.where(db>1e-6, dl/np.maximum(db,1e-6), np.nan)
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    out={}; W=lat2W(h,w,rook=True)
    for pr in PROV:
        g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
        m=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
        valcell=m&np.isfinite(lr)&(db>0.05)
        if valcell.sum()<50: out[pr]={"status":"too_few","n":int(valcell.sum())}; continue
        idx=np.where(valcell.ravel())[0]
        Ws=w_subset(W,idx.tolist()); Ws.transform='r'
        x=lr.ravel()[idx]
        mi=Moran(x,Ws,permutations=999)
        ml=Moran_Local(x,Ws,permutations=999,seed=42)
        sig=ml.p_sim<0.05
        hh=int(np.sum(sig&(ml.q==1))); ll=int(np.sum(sig&(ml.q==3)))
        hl=int(np.sum(sig&(ml.q==4))); lh=int(np.sum(sig&(ml.q==2)))
        out[pr]={"n_cells":int(len(idx)),"moran_I":round(float(mi.I),4),"p_sim":round(float(mi.p_sim),4),
                 "loss_rate_mean_pct":round(float(np.nanmean(x)*100),3),
                 "LISA_HH_cells":hh,"LISA_LL_cells":ll,"LISA_HL_cells":hl,"LISA_LH_cells":lh,
                 "HH_area_km2_approx":round(hh*(res_deg*111.32)**2,1)}
        print(f"  MORAN {product} {pr}: I={mi.I:.3f} p={mi.p_sim:.3f} HH={hh} n={len(idx)}",flush=True)
    json.dump(out,open(f"{OUT}/moran_{product}.json","w"),indent=2,ensure_ascii=False)
    return out

if __name__=="__main__":
    prod=sys.argv[1] if len(sys.argv)>1 else "CACDv1"
    what=sys.argv[2] if len(sys.argv)>2 else "all"
    if what in ("county","all"): county_loss(prod)
    if what in ("moran","all"): moran_lisa(prod)
    print(f"ANALYZE3B_DONE {prod}",flush=True)
