"""预计算: 把每个 product/year 栅格转成紧凑 mask npy (cropland + valid), 供工具快速 memmap 加载.
消除评测时反复读 60-90MB deflate BIGTIFF 的 ~26s 冷读开销.
同时预存 province/county label 栅格 (native grid per product CRS).
产出 $GCD_DATA_DIR/fast/ 下:
  {prod}_{year}_crop.npy (uint8 0/1 cropland)  +  _valid.npy (uint8 0/1 valid)
  {prod}_meta.json (transform/crs/HW/area-helper)
  {prod}_provlabel.npy (int8 1-4 province, name-explicit)
  CLCD_{year}_class.npy (uint8 1-9 class, 仅CLCD, 转移矩阵用)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
BASE=os.environ.get("AGRI_BASE", CFG.DATA_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics_lib import pixel_area_km2_lat

CROP=f"{BASE}/crop"; BND=f"{BASE}/boundary"; FAST=f"{BASE}/fast"
os.makedirs(FAST, exist_ok=True)
PRODUCTS={"CACDv1":{"cv":[1],"nd":3},"CACDorig":{"cv":[1],"nd":255},"CLCD":{"cv":[1],"nd":0}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
YEARS=[1990,2000,2010,2020,2021]

def main():
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    cty=gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg").reset_index(drop=True)
    for prod,meta in PRODUCTS.items():
        s0=rasterio.open(f"{CROP}/{prod}_1990_region.tif")
        crs=s0.crs; H,W=s0.height,s0.width; tr=s0.transform; s0.close()
        # province label (name-explicit)
        gp=prov.to_crs(crs)
        shapes=[]
        for i,pr in enumerate(PROV):
            g=gp[gp.NAME_1==pr]
            for geom in g.geometry: shapes.append((geom,i+1))
        plab=rasterize(shapes,out_shape=(H,W),transform=tr,fill=0,dtype="uint8")
        np.save(f"{FAST}/{prod}_provlabel.npy", plab)
        # county label (index+1 into cty order; store mapping)
        gc=cty.to_crs(crs)
        cshapes=[(geom,i+1) for i,geom in enumerate(gc.geometry)]
        clab=rasterize(cshapes,out_shape=(H,W),transform=tr,fill=0,dtype="int32")
        np.save(f"{FAST}/{prod}_countylabel.npy", clab)
        # area helper
        if crs.is_projected:
            ah={"kind":"const","val":abs(tr.a*tr.e)/1e6}
        else:
            ra=pixel_area_km2_lat(tr,H,W)  # (H,)
            np.save(f"{FAST}/{prod}_rowarea.npy", ra.astype("float64"))
            ah={"kind":"lat","file":f"{prod}_rowarea.npy"}
        meta_out={"crs":str(crs),"is_projected":bool(crs.is_projected),"H":H,"W":W,
                  "transform":list(tr)[:6],"area_helper":ah,"nodata":meta["nd"],"crop_vals":meta["cv"],
                  "mask_shape":[H,W]}
        json.dump(meta_out,open(f"{FAST}/{prod}_meta.json","w"))
        # per-year crop/valid masks -> packbits (8x smaller, fast load+unpack)
        for y in YEARS:
            fp=f"{CROP}/{prod}_{y}_region.tif"
            if not os.path.exists(fp): continue
            t=time.time()
            with rasterio.open(fp) as s:
                a=s.read(1)
            crop=np.isin(a,meta["cv"])
            valid=(a!=meta["nd"])
            np.save(f"{FAST}/{prod}_{y}_crop.npy", np.packbits(crop))
            np.save(f"{FAST}/{prod}_{y}_valid.npy", np.packbits(valid))
            if prod=="CLCD":
                # class 1-9 fits in 4 bits but keep uint8 compressed via savez
                np.savez_compressed(f"{FAST}/CLCD_{y}_class.npz", cls=a.astype("uint8"))
            print(f"  {prod} {y}: masks saved ({time.time()-t:.1f}s)", flush=True)
    # county order mapping (GID_3, NAME_1, NAME_3) in rasterize index order
    cmap=[{"idx":i+1,"GID_3":r.GID_3,"NAME_1":r.NAME_1,"NAME_3":r.NAME_3} for i,r in cty.iterrows()]
    json.dump(cmap,open(f"{FAST}/county_order.json","w"),ensure_ascii=False)
    print("PRECOMPUTE_DONE",flush=True)

if __name__=="__main__": main()
