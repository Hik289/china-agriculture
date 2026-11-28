"""H_anchor_1: validate my rasterize-based cropland area against an INDEPENDENT
zonal-stats engine (exactextract, fractional pixel coverage) for single county
single period. Also validate loss computation. Relative error must be <1%.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from exactextract import exact_extract
from metrics_lib import pixel_area_km2_lat

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; BND=f"{BASE}/boundary"

def my_area(fp, geom_gdf, crop_vals, nd):
    with rasterio.open(fp) as s:
        g=geom_gdf.to_crs(s.crs)
        m=rasterize([(gg,1) for gg in g.geometry],out_shape=(s.height,s.width),transform=s.transform,fill=0,dtype="uint8").astype(bool)
        arr=s.read(1)
        crop=np.isin(arr,crop_vals)&m
        if s.crs.is_projected:
            pa=abs(s.res[0]*s.res[1])/1e6
            area=float(crop.sum()*pa)
        else:
            ra=pixel_area_km2_lat(s.transform,s.height,s.width)
            area=float((crop.sum(axis=1)*ra).sum())
        pxcount=int(crop.sum())
    return area, pxcount

def indep_area(fp, geom_gdf, crop_vals, nd):
    """exactextract: fraction of each pixel inside polygon * is_crop, summed.
    Convert px count (fractional) to km2 using mean pixel area in county lat band."""
    with rasterio.open(fp) as s:
        g=geom_gdf.to_crs(s.crs)
        # make a binary crop raster in-RAM path: use exact_extract on original, with custom op
        # exact_extract supports 'sum' of values weighted by coverage fraction.
        # Build crop-indicator by reading then writing a temp? Instead use rasterio dataset + ops on masked values.
        arr=s.read(1)
        crop=np.isin(arr,crop_vals).astype("float32")
        prof=s.profile.copy(); prof.update(dtype="float32",count=1,nodata=None)
        os.makedirs(CFG.TMP_DIR, exist_ok=True); tmp=f"{CFG.TMP_DIR}/_anchor_crop.tif"
        with rasterio.open(tmp,"w",**prof) as d: d.write(crop,1)
    # coverage-weighted sum of crop indicator = effective crop pixel count (fractional)
    res=exact_extract(tmp, g, ["sum","count"], output="pandas")
    frac_px=float(res["sum"].iloc[0])
    with rasterio.open(fp) as s:
        is_proj = s.crs.is_projected
        dlon=abs(s.transform.a); dlat=abs(s.transform.e)
    if is_proj:
        # projected (CLCD Albers, meters): constant pixel area
        cell_km2 = (dlon*dlat)/1e6
    else:
        # geographic: pixel area varies by lat; use county mean lat
        b=g.total_bounds; latc=(b[1]+b[3])/2
        import math; R=6371.0088
        cell_km2=abs((R**2)*math.radians(dlon)*(math.sin(math.radians(latc+dlat/2))-math.sin(math.radians(latc-dlat/2))))
    return frac_px*cell_km2, frac_px

def main():
    cty=gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg")
    # pick a mid-size Hainan county for the check
    hai=cty[cty.NAME_1=="Hainan"].copy()
    # choose one county (e.g. by name) - use the 3rd
    target=hai.iloc[[3]]
    name=target.iloc[0]["NAME_3"]
    results={}
    for prod,(cv,nd) in {"CACDv1":([1],3),"CACDorig":([1],255),"CLCD":([1],0)}.items():
        fp=f"{CROP}/{prod}_2020_region.tif"
        a_mine,px_mine=my_area(fp,target,cv,nd)
        a_ind,px_ind=indep_area(fp,target,cv,nd)
        rel=abs(a_mine-a_ind)/a_ind*100 if a_ind else None
        results[prod]={"county":name,"my_km2":round(a_mine,3),"indep_km2":round(a_ind,3),
                       "rel_err_pct":round(rel,4) if rel is not None else None,
                       "my_px":px_mine,"indep_frac_px":round(px_ind,1)}
        print(f"{prod} {name}: mine={a_mine:.2f} indep={a_ind:.2f} rel_err={rel:.3f}%",flush=True)
    json.dump(results,open(f"{BASE}/out/anchor1_crosscheck.json","w"),indent=2,ensure_ascii=False)
    allok=all(v["rel_err_pct"] is not None and v["rel_err_pct"]<1.0 for v in results.values())
    print("ANCHOR1_PASS" if allok else "ANCHOR1_FAIL",flush=True)

if __name__=="__main__":
    main()
