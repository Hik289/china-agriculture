"""E3 stratified disagreement structure:
 (A) by land-cover class (CLCD classes) -> where product disagreement concentrates
 (B) by slope band (from Copernicus DEM GLO-90) -> terrain dependence
 (C) by distance-to-built-up (urban fringe) -> cropland loss vs urban proxy
All on the common 1km EPSG:4326 analysis grid for year 2020 (and 2010 for change).
Outputs out/strat_*.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, glob
import numpy as np, rasterio, geopandas as gpd
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin
from rasterio.features import rasterize
from rasterio.merge import merge

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
os.environ['AWS_NO_SIGN_REQUEST']='YES'
PRODUCTS={"CACDv1":{"cv":[1],"nd":3,"crs":"ll"},
          "CACDorig":{"cv":[1],"nd":255,"crs":"ll"},
          "CLCD":{"cv":[1],"nd":0,"crs":"albers"}}
BBOX=(104.3,18.0,118.6,30.2)
RES=1/111.32

def grid():
    left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/RES)); h=int(np.ceil((top-bottom)/RES))
    return from_origin(left,top,RES,RES),w,h

def product_frac(prod,year,tr,w,h):
    meta=PRODUCTS[prod]; fp=f"{CROP}/{prod}_{year}_region.tif"
    if not os.path.exists(fp): return None,None
    with rasterio.open(fp) as s:
        arr=s.read(1)
        cf=np.zeros((h,w),"float32"); vf=np.zeros((h,w),"float32")
        reproject(np.isin(arr,meta["cv"]).astype("float32"),cf,src_transform=s.transform,src_crs=s.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
        reproject((arr!=meta["nd"]).astype("float32"),vf,src_transform=s.transform,src_crs=s.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    return cf,vf

def clcd_class_grid(year,tr,w,h,cls):
    """fraction of a given CLCD class on grid."""
    fp=f"{CROP}/CLCD_{year}_region.tif"
    with rasterio.open(fp) as s:
        arr=s.read(1)
        out=np.zeros((h,w),"float32")
        reproject((arr==cls).astype("float32"),out,src_transform=s.transform,src_crs=s.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    return out

def common_and_dis(year,tr,w,h):
    fr={}; vl={}
    for p in PRODUCTS:
        cf,vf=product_frac(p,year,tr,w,h)
        if cf is None: continue
        fr[p]=cf; vl[p]=vf
    common=np.ones((h,w),bool)
    for p in vl: common&=(vl[p]>0.5)
    st=np.stack([fr[p] for p in fr],0)
    dis=(st.max(0)-st.min(0))*100.0
    return fr,common,dis

def build_slope(tr,w,h):
    """Mosaic Copernicus DEM GLO-90 over bbox, reproject to grid, compute slope(deg)."""
    left,bottom,right,top=BBOX
    tiles=[]
    for lat in range(int(np.floor(bottom)), int(np.ceil(top))):
        for lon in range(int(np.floor(left)), int(np.ceil(right))):
            ns='N' if lat>=0 else 'S'; ew='E' if lon>=0 else 'W'
            name=f"Copernicus_DSM_COG_30_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00_DEM"
            tiles.append(f"/vsis3/copernicus-dem-90m/{name}/{name}.tif")
    srcs=[]
    for t in tiles:
        try:
            srcs.append(rasterio.open(t))
        except Exception:
            pass
    print(f"  DEM tiles open: {len(srcs)}/{len(tiles)}",flush=True)
    mos,mtr=merge(srcs, bounds=BBOX)
    dem=mos[0].astype("float32")
    for s in srcs: s.close()
    # reproject DEM to analysis grid
    demg=np.full((h,w),np.nan,"float32")
    reproject(dem,demg,src_transform=mtr,src_crs="EPSG:4326",dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.bilinear)
    # slope via gradient (grid ~1km); convert dz/dx to degrees
    px_m=RES*111320.0
    gy,gx=np.gradient(demg, px_m, px_m)
    slope=np.degrees(np.arctan(np.sqrt(gx**2+gy**2)))
    return demg,slope

def main(year=2020):
    tr,w,h=grid()
    fr,common,dis=common_and_dis(year,tr,w,h)
    res={"year":year,"n_common":int(common.sum())}

    # (A) by CLCD class (use the class with max fraction as the dominant class per cell)
    classes={1:"cropland",2:"forest",3:"shrub",4:"grass",5:"water",7:"barren",8:"impervious",9:"wetland"}
    cstack=[]; cids=[]
    for c in classes:
        cstack.append(clcd_class_grid(year,tr,w,h,c)); cids.append(c)
    cstack=np.stack(cstack,0); dom=np.array(cids)[cstack.argmax(0)]
    byclass={}
    for c,nm in classes.items():
        m=common&(dom==c)
        if m.sum()>20:
            byclass[nm]={"n_cells":int(m.sum()),"dis_mean_pp":round(float(dis[m].mean()),2),"dis_median_pp":round(float(np.median(dis[m])),2)}
    res["by_landcover"]=byclass
    print("  by_landcover done",flush=True)

    # (B) slope bands
    try:
        dem,slope=build_slope(tr,w,h)
        bands=[(0,5),(5,15),(15,25),(25,90)]
        bylab=["0-5","5-15","15-25",">25"]
        bb={}
        for (lo,hi),lab in zip(bands,bylab):
            m=common&(slope>=lo)&(slope<hi)&np.isfinite(slope)
            if m.sum()>20:
                # cropland area proxy = mean CACDv1 fraction
                cr=fr.get("CACDv1")
                bb[lab]={"n_cells":int(m.sum()),"dis_mean_pp":round(float(dis[m].mean()),2),
                         "cropland_frac_mean":round(float(cr[m].mean()),4) if cr is not None else None}
        res["by_slope"]=bb
        # save slope grid for maps
        prof={"driver":"GTiff","height":h,"width":w,"count":1,"dtype":"float32","crs":"EPSG:4326","transform":tr,"compress":"deflate","nodata":-9999}
        sg=slope.copy(); sg[~np.isfinite(sg)]=-9999
        with rasterio.open(f"{OUT}/slope_1km.tif","w",**prof) as d: d.write(sg,1)
        print("  by_slope done",flush=True)
    except Exception as e:
        res["by_slope"]={"error":str(e)[:200]}
        print("  slope ERR",str(e)[:200],flush=True)

    # (C) distance to built-up (CLCD impervious=8), urban fringe bands
    try:
        from scipy.ndimage import distance_transform_edt
        imp=clcd_class_grid(year,tr,w,h,8)>=0.5
        # distance in km (cells ~1km)
        dist=distance_transform_edt(~imp).astype("float32")*(RES*111.32)
        bands=[(0,1),(1,3),(3,5),(5,10),(10,9999)]
        labs=["0-1","1-3","3-5","5-10",">10"]
        # loss rate 2010-2020 (CACDv1)
        cf10,vf10=product_frac("CACDv1",2010,tr,w,h)
        cf20,vf20=product_frac("CACDv1",2020,tr,w,h)
        bc={}
        for (lo,hi),lab in zip(bands,labs):
            m=common&(dist>=lo)&(dist<hi)
            if m.sum()>20 and cf10 is not None:
                base=cf10[m].sum(); loss=np.clip(cf10[m]-cf20[m],0,None).sum()
                bc[lab]={"n_cells":int(m.sum()),"dis_mean_pp":round(float(dis[m].mean()),2),
                         "loss_rate_pct":round(float(loss/base*100),3) if base>0 else None}
        res["by_urban_distance"]=bc
        print("  by_urban_distance done",flush=True)
    except Exception as e:
        res["by_urban_distance"]={"error":str(e)[:200]}
        print("  urbandist ERR",str(e)[:200],flush=True)

    json.dump(res,open(f"{OUT}/strat_{year}.json","w"),indent=2,ensure_ascii=False)
    print(f"STRAT {year} written",flush=True)

if __name__=="__main__":
    y=int(sys.argv[1]) if len(sys.argv)>1 else 2020
    main(y); print("ANALYZE4_DONE",flush=True)
