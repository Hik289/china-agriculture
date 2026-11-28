"""预计算 per-(product,year,province) 窗口裁剪的 crop/valid 掩膜 (packbits) + 行面积.
把 2.4Gpx 全域问题降到每省 ~50-200Mpx, 使工具调用 <1s.
产出 $GCD_DATA_DIR/pfast/:
  {prod}_{prov}_meta.json  (window transform/HW/area-helper/crop_vals/nodata)
  {prod}_{prov}_{year}_crop.npy / _valid.npy  (packbits)
  {prod}_{prov}_county_label.npy (int32, 县 idx+1, 窗口内)
  {prod}_{prov}_county_order.json ([(NAME_3,GID_3),...])
使用 rasterio window 只读该省 bbox, 不读全域.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from rasterio.transform import array_bounds
BASE=os.environ.get("AGRI_BASE", CFG.DATA_DIR)
CFG.setup_paths(); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from metrics_lib import pixel_area_km2_lat
CROP=f"{BASE}/crop"; BND=f"{BASE}/boundary"; PF=f"{BASE}/pfast"
os.makedirs(PF,exist_ok=True)
PRODUCTS={"CACDv1":{"cv":[1],"nd":3},"CACDorig":{"cv":[1],"nd":255},"CLCD":{"cv":[1],"nd":0}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
YEARS=[1990,2000,2010,2020,2021]

def main():
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    cty=gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg").reset_index(drop=True)
    for prod,meta in PRODUCTS.items():
        # reference grid from 1990
        with rasterio.open(f"{CROP}/{prod}_1990_region.tif") as s0:
            crs=s0.crs; full_tr=s0.transform
        gp=prov.to_crs(crs); gc=cty.to_crs(crs)
        for pr in PROV:
            geom=gp[gp.NAME_1==pr]
            minx,miny,maxx,maxy=geom.total_bounds
            # window from bounds on the full grid
            with rasterio.open(f"{CROP}/{prod}_1990_region.tif") as s0:
                win=from_bounds(minx,miny,maxx,maxy,s0.transform).round_offsets().round_lengths()
                wtr=s0.window_transform(win)
                H=int(win.height); W=int(win.width)
            # province mask in window
            pmask=rasterize([(g,1) for g in geom.geometry],out_shape=(H,W),transform=wtr,fill=0,dtype="uint8").astype(bool)
            # county label in window (only this prov's counties)
            sub=gc[gc.NAME_1==pr].reset_index(drop=True)
            cshapes=[(g,i+1) for i,g in enumerate(sub.geometry)]
            clab=rasterize(cshapes,out_shape=(H,W),transform=wtr,fill=0,dtype="int32")
            np.save(f"{PF}/{prod}_{pr}_countylabel.npy",clab)
            json.dump([[r.NAME_3,r.GID_3] for _,r in sub.iterrows()],
                      open(f"{PF}/{prod}_{pr}_countyorder.json","w"),ensure_ascii=False)
            np.save(f"{PF}/{prod}_{pr}_provmask.npy",np.packbits(pmask))
            # area helper
            if crs.is_projected:
                ah={"kind":"const","val":abs(wtr.a*wtr.e)/1e6}
            else:
                ra=pixel_area_km2_lat(wtr,H,W); np.save(f"{PF}/{prod}_{pr}_rowarea.npy",ra.astype("float64"))
                ah={"kind":"lat"}
            meta_out={"crs":str(crs),"is_projected":bool(crs.is_projected),"H":H,"W":W,
                      "window":[int(win.col_off),int(win.row_off),W,H],"transform":list(wtr)[:6],
                      "area_helper":ah,"nodata":meta["nd"],"crop_vals":meta["cv"]}
            json.dump(meta_out,open(f"{PF}/{prod}_{pr}_meta.json","w"))
            # per-year crop/valid in window
            for y in YEARS:
                fp=f"{CROP}/{prod}_{y}_region.tif"
                if not os.path.exists(fp): continue
                t=time.time()
                with rasterio.open(fp) as s:
                    a=s.read(1,window=win)
                crop=np.isin(a,meta["cv"]); valid=(a!=meta["nd"])
                np.save(f"{PF}/{prod}_{pr}_{y}_crop.npy",np.packbits(crop))
                np.save(f"{PF}/{prod}_{pr}_{y}_valid.npy",np.packbits(valid))
                if prod=="CLCD":
                    np.save(f"{PF}/{prod}_{pr}_{y}_class.npy",a.astype("uint8"))
                print(f"  {prod} {pr} {y}: {H}x{W} ({time.time()-t:.1f}s)",flush=True)
    print("PRECOMPUTE_PROV_DONE",flush=True)

if __name__=="__main__": main()
