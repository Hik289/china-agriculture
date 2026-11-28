"""Build and evaluate the two field-verification rankings on an approximately 1 km grid.

S is the fraction of products that indicate 2010–2020 cropland loss. B is the CLCD
impervious fraction in cells where CLCD indicates loss. H is the 3-by-3 neighborhood
mean of S. U is the range of cropland fractions across products.

The change-verification ranking is P = 0.5S + 0.3B + 0.2H after normalization.
The disagreement-survey ranking is Q = U after normalization. The script saves the
grids and budget-coverage results in e8_grids.npz and e8_results.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json
import numpy as np, rasterio, geopandas as gpd
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.features import rasterize
BASE=os.environ.get("AGRI_BASE", CFG.DATA_DIR)
from metrics_lib import pixel_area_km2_lat
CROP=f"{BASE}/crop"; BND=f"{BASE}/boundary"; OUT=CFG.E8_DIR
os.makedirs(OUT,exist_ok=True)
PRODUCTS={"CACDv1":{"cv":[1],"nd":3},"CACDorig":{"cv":[1],"nd":255},"CLCD":{"cv":[1],"nd":0}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
BBOX=(104.3,18.0,118.6,30.2); RES=1/111.32; T0,T1=2010,2020

def grid():
    left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/RES)); h=int(np.ceil((top-bottom)/RES))
    return from_origin(left,top,RES,RES),w,h

def frac_on_grid(prod,year,tr,w,h,what="crop"):
    meta=PRODUCTS[prod]
    with rasterio.open(f"{CROP}/{prod}_{year}_region.tif") as s:
        a=s.read(1)
        if what=="crop": src=np.isin(a,meta["cv"]).astype("float32")
        elif what=="valid": src=(a!=meta["nd"]).astype("float32")
        elif what=="imperv": src=(a==8).astype("float32")  # CLCD only
        dst=np.zeros((h,w),"float32")
        reproject(src,dst,src_transform=s.transform,src_crs=s.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    return dst

def main():
    tr,w,h=grid()
    # Load cropland and valid-data fractions at both endpoints.
    data={}
    for p in PRODUCTS:
        data[p]={"c0":frac_on_grid(p,T0,tr,w,h,"crop"),"c1":frac_on_grid(p,T1,tr,w,h,"crop"),
                 "v0":frac_on_grid(p,T0,tr,w,h,"valid"),"v1":frac_on_grid(p,T1,tr,w,h,"valid")}
        print(f"  gridded {p}",flush=True)
    # Require majority coverage for every product at both dates.
    common=np.ones((h,w),bool)
    for p in PRODUCTS: common &= (data[p]["v0"]>0.5)&(data[p]["v1"]>0.5)
    # Restrict the analysis to the four provinces.
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    provmask=np.zeros((h,w),bool)
    for pr in PROV:
        g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
        m=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
        provmask|=m
    common &= provmask
    print(f"  common cells: {common.sum()}",flush=True)

    # S is the fraction of products with a majority-cropland to minority-cropland transition.
    loss_votes=np.zeros((h,w),"float32")
    for p in PRODUCTS:
        lossp=(data[p]["c0"]>=0.5)&(data[p]["c1"]<0.5)
        loss_votes += lossp.astype("float32")
    S = loss_votes/3.0  # Possible values are 0, 1/3, 2/3, and 1.

    # B is the impervious fraction at the second date in CLCD loss cells.
    imperv1=frac_on_grid("CLCD",T1,tr,w,h,"imperv")
    clcd_loss=(data["CLCD"]["c0"]>=0.5)&(data["CLCD"]["c1"]<0.5)
    B = imperv1 * clcd_loss.astype("float32")  # Built-up intensity in loss cells.

    # U is the range of cropland fractions across products at the second date.
    stack=np.stack([data[p]["c1"] for p in PRODUCTS],0)
    U = stack.max(0)-stack.min(0)  # 0..1

    # ----------------------------------------------------------------------------------------------------------------------------------------------------------------
    # H is the neighborhood mean of S over a 3-by-3 window.
    from scipy.ndimage import uniform_filter
    H = uniform_filter(S, size=3, mode="constant")

    # Normalize to [0,1] (on common)
    def norm(x):
        xc=x.copy(); v=xc[common]
        lo,hi=np.percentile(v,1),np.percentile(v,99)
        if hi<=lo: return np.clip((xc-lo),0,1)
        return np.clip((xc-lo)/(hi-lo),0,1)
    Sn,Bn,Hn,Un = norm(S),norm(B),norm(H),norm(U)
    P = 0.5*Sn + 0.3*Bn + 0.2*Hn
    Q = Un
    # Store the grid.
    np.savez_compressed(f"{OUT}/e8_grids.npz", S=Sn,B=Bn,H=Hn,U=Un,P=P,Q=Q,common=common)

    # Compare target coverage under a fixed verification budget.
    idx=np.where(common.ravel())[0]
    Sv,Bv,Hv,Uv,Pv,Qv = [x.ravel()[idx] for x in (Sn,Bn,Hn,Un,P,Q)]
    # Coverage targets are loss in at least two products and built-up intensity above 5%.
    stable_loss = (S.ravel()[idx]>=0.66)
    builtup = (B.ravel()[idx]>0.05)
    N=len(idx)
    def coverage(rank_scores, budget_frac):
        k=int(N*budget_frac)
        sel=np.argsort(-rank_scores)[:k]
        selmask=np.zeros(N,bool); selmask[sel]=True
        sl_cov = (stable_loss&selmask).sum()/max(stable_loss.sum(),1)
        bu_cov = (builtup&selmask).sum()/max(builtup.sum(),1)
        return sl_cov,bu_cov,sel
    # Sort fractions by method
    methods={
      "random": np.random.RandomState(42).rand(N),
      "single_product_loss": (data["CACDv1"]["c0"].ravel()[idx]>=0.5)&(data["CACDv1"]["c1"].ravel()[idx]<0.5),  # Loss in revised CACD.
      "equal_weight": (Sv+Bv+Hv)/3.0,
      "geospatial_P": Pv,  # GeoSpatialAgent Evidence Weighting P
    }
    methods["single_product_loss"]=methods["single_product_loss"].astype("float32")+np.random.RandomState(1).rand(N)*1e-3
    res={"n_common_cells":int(N),"stable_loss_cells":int(stable_loss.sum()),"builtup_cells":int(builtup.sum()),
         "methods":{},"budget_curve":{}}
    # Main table (5 per cent budget)
    for m,sc in methods.items():
        sl,bu,sel=coverage(sc,0.05)
        res["methods"][m]={"selected_pct":5,"stable_loss_coverage":round(float(sl),4),"builtup_coverage":round(float(bu),4)}
    # Compare top-k overlap with the default P ranking.
    ref_sel=set(np.argsort(-Pv)[:int(N*0.05)].tolist())
    for m,sc in methods.items():
        msel=set(np.argsort(-sc)[:int(N*0.05)].tolist())
        inter=len(ref_sel&msel); union=len(ref_sel|msel)
        res["methods"][m]["topK_overlap_IoU_vs_P"]=round(inter/union,4) if union else None
    # Budget curve 1/5/10/20 per cent
    for bf in [0.01,0.05,0.10,0.20]:
        res["budget_curve"][f"{int(bf*100)}pct"]={}
        for m,sc in methods.items():
            sl,bu,_=coverage(sc,bf)
            res["budget_curve"][f"{int(bf*100)}pct"][m]={"stable_loss_cov":round(float(sl),4),"builtup_cov":round(float(bu),4)}
        # Measure loss coverage and share of disagreement captured by Q.
        slq,_,_=coverage(Qv,bf)
        dis_cov=coverage(Qv,bf);
        qsel=np.argsort(-Qv)[:int(N*bf)]
        res["budget_curve"][f"{int(bf*100)}pct"]["Q_disagreement_coverage"]=round(float(Uv[qsel].sum()/Uv.sum()),4)

    # ----------------------------------------------------------------------------------------------------------------------------------------------------------------
    default_topk=set(np.argsort(-Pv)[:int(N*0.05)].tolist())
    wsens={}
    for ws in [0.0,0.25,0.5,0.75,1.0]:
        rem=1-ws
        Pw=ws*Sv + rem*0.6*Bv + rem*0.4*Hv  # The remaining weight is B:H=0.6:0.4 minutes
        tk=set(np.argsort(-Pw)[:int(N*0.05)].tolist())
        inter=len(default_topk&tk); union=len(default_topk|tk)
        wsens[f"S_weight_{ws}"]=round(inter/union,4) if union else None
    res["weight_sensitivity_topK_IoU"]=wsens

    # ----------------------------------------------------------------------------------------------------------------------------------------------------------------
    # Compare the highest-priority cells under P and Q.
    q_topk=set(np.argsort(-Qv)[:int(N*0.05)].tolist())
    p_topk=set(np.argsort(-Pv)[:int(N*0.05)].tolist())
    inter=len(q_topk&p_topk); union=len(q_topk|p_topk)
    res["intervene_Q_vs_P_topK_IoU"]=round(inter/union,4) if union else None
    res["intervene_note"]='Low top-k IoU means disagreement and stable-change scores nominate different cells. High IoU means the shortlists largely overlap.'

    json.dump(res,open(f"{OUT}/e8_results.json","w"),indent=2,ensure_ascii=False)
    print("E8 RESULTS:",json.dumps(res,ensure_ascii=False,indent=1)[:1500],flush=True)
    print("E8_DONE",flush=True)

if __name__=="__main__": main()
