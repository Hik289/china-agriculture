"""Robustness check: LISA multiple-testing correction (BH-FDR, Bonferroni) for 1km HH hotspots.
Reuses supp_e3 (lossrate_grid, rook_W_from_valid, same provmask/valcell, perms=999, seed=42, n_jobs=1)
so that uncorrected p<0.05 reproduces out/supp_hh_product_iou.json.
Usage: python supp_lisa_fdr.py run <CACDv1|CACDorig|CLCD|CACDfam>   -> out/lisa1km_<prod>.npz
       python supp_lisa_fdr.py combine                             -> out/supp_lisa_fdr.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import sys, json, itertools, time
import numpy as np, geopandas as gpd
from rasterio.features import rasterize
import supp_e3 as E
from scipy.stats import norm
OUT=E.OUT; RES=1/111.32

def provmask_for(tr,w,h):
    prov=gpd.read_file(f"{E.BND}/prov_4_adm1.gpkg")
    pm=np.zeros((h,w),bool)
    for pr in E.PROV:
        g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
        pm|=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
    return pm

def run(prod):
    from esda.moran import Moran_Local
    t=time.time()
    if prod=="CACDfam":
        lr1,db1,tr,w,h=E.lossrate_grid("CACDv1",RES)
        lr2,db2,_,_,_=E.lossrate_grid("CACDorig",RES)
        lr=(lr1+lr2)/2.0   # NaN if either NaN
        valcell=provmask_for(tr,w,h)&np.isfinite(lr)&(db1>0.05)&(db2>0.05)
    else:
        lr,db,tr,w,h=E.lossrate_grid(prod,RES)
        valcell=provmask_for(tr,w,h)&np.isfinite(lr)&(db>0.05)
    Ws,idx=E.rook_W_from_valid(valcell); Ws.transform='r'
    x=lr.ravel()[idx]
    print(f"[{prod}] n={len(idx)} start LISA",flush=True)
    ml=Moran_Local(x,Ws,permutations=999,seed=42)
    np.savez_compressed(f"{OUT}/lisa1km_{prod}.npz",idx=idx,shape=np.array([h,w]),p_sim=ml.p_sim,
        z_sim=np.asarray(ml.z_sim,dtype="float64"),q=ml.q,Is=ml.Is,
        islands=np.array(list(Ws.islands),dtype=np.int64))
    print(f"[{prod}] done {time.time()-t:.0f}s HH_uncorr={int(((ml.p_sim<0.05)&(ml.q==1)).sum())}",flush=True)

def bh(p,alpha=0.05):
    p=np.asarray(p,float); n=len(p); o=np.argsort(p)
    thr=alpha*np.arange(1,n+1)/n
    ok=p[o]<=thr
    rej=np.zeros(n,bool)
    if ok.any():
        k=np.max(np.where(ok)[0]); rej[o[:k+1]]=True
    return rej

def masks(prod):
    d=np.load(f"{OUT}/lisa1km_{prod}.npz")
    idx=d["idx"]; h,w=d["shape"]; p=d["p_sim"]; q=d["q"]; z=d["z_sim"]; n=len(p)
    pz=2*norm.sf(np.abs(np.nan_to_num(z,nan=0.0)))   # two-sided normal approx from permutation moments
    crit={
      "uncorrected_p_sim<0.05": p<0.05,
      "BH_FDR_q<0.05_p_sim": bh(p),
      "Bonferroni_p_sim<0.05/n": p<0.05/n,
      "BH_FDR_q<0.05_p_zsim": bh(pz),
      "Bonferroni_p_zsim<0.05/n": pz<0.05/n,
    }
    out={}; info={"n_cells":int(n),"min_p_sim":float(p.min()),"n_p_sim_at_floor_0.001":int((p<=0.0011).sum()),
                  "bonferroni_threshold":0.05/n}
    for k,s in crit.items():
        hh=s&(q==1); g=np.zeros(h*w,bool); g[idx[hh]]=True
        out[k]=g; info[f"HH_{k}"]=int(hh.sum()); info[f"sig_all_quads_{k}"]=int(s.sum())
        if "BH" in k:
            pp = p if "p_sim" in k else pz
            info[f"BH_max_rejected_p_{k}"]=float(pp[s].max()) if s.any() else None
    return out,info

def iou(a,b):
    u=np.count_nonzero(a|b); return round(np.count_nonzero(a&b)/u,4) if u else None

def combine():
    prods=["CACDv1","CACDorig","CLCD"]
    M={}; INFO={}
    for p in prods+["CACDfam"]:
        try: M[p],INFO[p]=masks(p)
        except FileNotFoundError: print("missing",p)
    res={"setup":{"grid":"1km (1/111.32 deg), EPSG:4326, BBOX "+str(E.BBOX),"period":"2010-2020",
                  "weights":"rook on valid cells, row-standardised","valid":"in 4 provinces & base cropland frac>0.05",
                  "permutations":999,"seed":42,"hotspot":"HH = significant & quadrant 1"},
         "per_product":INFO,"criteria":{}}
    orig=json.load(open(f"{OUT}/supp_hh_product_iou.json"))
    for k in M[prods[0]]:
        r={"HH_cells":{p:int(M[p][k].sum()) for p in prods},"pairwise_HH_IoU":{},
           "pairwise_intersection":{}}
        for a,b in itertools.combinations(prods,2):
            r["pairwise_HH_IoU"][f"{a}|{b}"]=iou(M[a][k],M[b][k])
            r["pairwise_intersection"][f"{a}|{b}"]=int(np.count_nonzero(M[a][k]&M[b][k]))
        I=M[prods[0]][k]&M[prods[1]][k]&M[prods[2]][k]; U=M[prods[0]][k]|M[prods[1]][k]|M[prods[2]][k]
        r["threeway"]={"intersection_cells":int(I.sum()),"union_cells":int(U.sum()),
                       "threeway_IoU":round(float(I.sum()/U.sum()),4) if U.sum() else None}
        # share of each product's HH retained vs uncorrected
        r["retained_frac_vs_uncorrected"]={p:(round(float(M[p][k].sum()/M[p]["uncorrected_p_sim<0.05"].sum()),4)) for p in prods}
        # precision-type overlap: share of product HH confirmed by both others
        r["share_of_HH_in_threeway"]={p:(round(float(I.sum()/M[p][k].sum()),4) if M[p][k].sum() else None) for p in prods}
        if "CACDfam" in M:
            f=M["CACDfam"][k]; c=M["CLCD"][k]; v=M["CACDv1"][k]
            r["family"]={"CACDfam_HH_cells":int(f.sum()),
                "(a)rep_CACDv1|CLCD_IoU":iou(v,c),"(b)famMean|CLCD_IoU":iou(f,c),
                "(b)famMean|CLCD_intersection":int(np.count_nonzero(f&c)),"(b)famMean|CLCD_union":int(np.count_nonzero(f|c)),
                "(c)famUnionHH(v1 or orig)|CLCD_IoU":iou(M["CACDv1"][k]|M["CACDorig"][k],c),
                "(d)famIntersectHH(v1 and orig)|CLCD_IoU":iou(M["CACDv1"][k]&M["CACDorig"][k],c)}
        res["criteria"][k]=r
    u=res["criteria"]["uncorrected_p_sim<0.05"]
    res["reproduction_check"]={"original":orig,"recomputed_pairwise":u["pairwise_HH_IoU"],"recomputed_threeway":u["threeway"],
        "exact_match": (u["pairwise_HH_IoU"]==orig["pairwise_HH_IoU"] and u["threeway"]==orig["threeway"])}
    json.dump(res,open(f"{OUT}/supp_lisa_fdr.json","w"),indent=2,ensure_ascii=False)
    print(json.dumps(res,indent=1,ensure_ascii=False))

if __name__=="__main__":
    if sys.argv[1]=="run": run(sys.argv[2])
    else: combine()
