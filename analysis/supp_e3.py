"""Batch1 E3 补算:
 (1) built-up share of loss: CACD 退出耕地中转为 CLCD 建设(impervious=8)的占比, 按省
 (2) patch density: 8邻接耕地斑块数 / 耕地面积, 按省 (2020)
 (3) 尺度敏感性: 250m / 1km / 5km / County 的 Moran's I, 热点面积, HH-IoU(跨尺度转共同网格), 县域排名相关
 (4) 坡度带 loss/gain rate (补 analyze4 已有 area/disagreement)
 (5) H_G4 核心: 三产品 LISA HH 热点空间重合度 IoU (验 <0.6 => 聚集真实/定位不确定)
复用 metrics_lib + libpysal/esda + scipy.ndimage。
输出 out/supp_e3_*.json
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, itertools
import numpy as np, rasterio, geopandas as gpd
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from scipy.ndimage import label as nd_label
from metrics_lib import pixel_area_km2_lat

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
PRODUCTS={"CACDv1":{"cv":[1],"nd":3},"CACDorig":{"cv":[1],"nd":255},"CLCD":{"cv":[1],"nd":0}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
T0,T1=2010,2020
BBOX=(104.3,18.0,118.6,30.2)

def load(prod,y):
    s=rasterio.open(f"{CROP}/{prod}_{y}_region.tif"); return s,s.read(1)

def prov_labels_native(prod):
    """name-explicit: label i+1 对应 PROV[i] (不依赖 gpkg 行序!)"""
    s,_=load(prod,1990); crs=s.crs; H,W=s.height,s.width; tr=s.transform; s.close()
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg").to_crs(crs)
    shapes=[]
    for i,pr in enumerate(PROV):
        g=prov[prov.NAME_1==pr]
        for gg in g.geometry: shapes.append((gg,i+1))
    labels=rasterize(shapes,out_shape=(H,W),transform=tr,fill=0,dtype="int32")
    isproj=crs.is_projected
    return labels,isproj,(tr,H,W,crs)

# ---------- (1) built-up share of loss ----------
def builtup_share_of_loss(prod="CACDv1"):
    meta=PRODUCTS[prod]
    s0,a0=load(prod,T0); s1,a1=load(prod,T1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"]); v=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=crop0&~crop1&v
    H,W=s0.height,s0.width; tr=s0.transform; crs=s0.crs
    ra=pixel_area_km2_lat(tr,H,W)[:,None]
    # CLCD impervious t1 resampled to CACD grid
    with rasterio.open(f"{CROP}/CLCD_{T1}_region.tif") as sc:
        clcd=sc.read(1); imp=np.zeros((H,W),"uint8")
        reproject((clcd==8).astype("uint8"),imp,src_transform=sc.transform,src_crs=sc.crs,
                  dst_transform=tr,dst_crs=crs,resampling=Resampling.nearest)
    labels,isproj,_=prov_labels_native(prod)
    s0.close(); s1.close()
    out={}
    for pi,pr in enumerate(PROV):
        pm=labels==pi+1
        lossm=pm&loss
        loss_area=float((lossm*np.broadcast_to(ra,lossm.shape)).sum())
        bu=lossm&(imp>0)
        bu_area=float((bu*np.broadcast_to(ra,bu.shape)).sum())
        out[pr]={"loss_km2":round(loss_area,1),"loss_to_builtup_km2":round(bu_area,1),
                 "builtup_share_of_loss_pct":round(bu_area/loss_area*100,2) if loss_area>0 else None}
        print(f"  builtup_share {prod} {pr}: {out[pr]['builtup_share_of_loss_pct']}%",flush=True)
    json.dump(out,open(f"{OUT}/supp_builtup_share_{prod}.json","w"),indent=2,ensure_ascii=False)
    return out

# ---------- (2) patch density (8-connectivity) ----------
def patch_density(prod="CACDv1",year=2020):
    meta=PRODUCTS[prod]
    s,a=load(prod,year)
    crop=np.isin(a,meta["cv"]); v=(a!=meta["nd"])
    cropv=crop&v
    H,W=s.height,s.width; tr=s.transform; crs=s.crs
    ra=pixel_area_km2_lat(tr,H,W)[:,None] if not crs.is_projected else None
    pa=abs(tr.a*tr.e)/1e6 if crs.is_projected else None
    labels,isproj,_=prov_labels_native(prod)
    s.close()
    struct=np.ones((3,3),int)  # 8-connectivity
    out={}
    for pi,pr in enumerate(PROV):
        pm=(labels==pi+1)&cropv
        lab,n=nd_label(pm,structure=struct)
        if not crs.is_projected:
            area=float((pm*np.broadcast_to(ra,pm.shape)).sum())
        else:
            area=float(pm.sum()*pa)
        # mean patch area
        if n>0:
            sizes=np.bincount(lab.ravel())[1:]
            mean_px=float(sizes.mean())
            mean_patch_km2=mean_px*(pa if crs.is_projected else float(ra.mean()))
        else:
            mean_patch_km2=None
        out[pr]={"n_patches":int(n),"cropland_km2":round(area,1),
                 "patch_density_per_km2":round(n/area,4) if area>0 else None,
                 "mean_patch_area_km2":round(mean_patch_km2,4) if mean_patch_km2 else None}
        print(f"  patch_density {prod} {pr}: {out[pr]['patch_density_per_km2']}/km2 ({n} patches)",flush=True)
    json.dump(out,open(f"{OUT}/supp_patch_density_{prod}_{year}.json","w"),indent=2,ensure_ascii=False)
    return out

# ---------- (3) scale sensitivity: Moran + hotspot area + HH masks per scale ----------
def grid_for_res(res_deg):
    left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/res_deg)); h=int(np.ceil((top-bottom)/res_deg))
    return from_origin(left,top,res_deg,res_deg),w,h

def rook_W_from_valid(valcell):
    """直接在 valid 单元上建 rook 邻接 W (稀疏), 不用 full-grid lat2W.
    valcell: (h,w) bool. 返回 libpysal W (id = 0..n-1 顺序同 np.where(valcell.ravel())).
    只连接"两个都 valid 且在网格上相邻"的单元, 避免对 14M 全网格建权重。"""
    from scipy.sparse import coo_matrix
    from libpysal.weights import WSP
    h,wd=valcell.shape
    n=valcell.size
    flat=valcell.ravel()
    idx=np.where(flat)[0]                 # global flat indices of valid cells
    nloc=len(idx)
    loc=np.full(n,-1,dtype=np.int64); loc[idx]=np.arange(nloc)
    rows=idx//wd; cols=idx%wd
    src=[]; dst=[]
    for dr,dc in [(0,1),(0,-1),(1,0),(-1,0)]:
        nr=rows+dr; nc=cols+dc
        ok=(nr>=0)&(nr<h)&(nc>=0)&(nc<wd)
        gnb=np.full(nloc,-1,dtype=np.int64)
        gnb[ok]=nr[ok]*wd+nc[ok]
        lnb=np.where(gnb>=0,loc[np.clip(gnb,0,n-1)],-1)
        vp=np.where(lnb>=0)[0]
        src.append(vp); dst.append(lnb[vp])
    si=np.concatenate(src); di=np.concatenate(dst)
    data=np.ones(len(si),dtype="float64")
    sp=coo_matrix((data,(si,di)),shape=(nloc,nloc)).tocsr()
    Ws=WSP(sp).to_W(silence_warnings=True)
    return Ws,idx

def lossrate_grid(prod,res_deg):
    meta=PRODUCTS[prod]
    s0,a0=load(prod,T0); s1,a1=load(prod,T1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"]); v=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=(crop0&~crop1&v).astype("float32"); base=(crop0&v).astype("float32")
    tr,w,h=grid_for_res(res_deg)
    dl=np.zeros((h,w),"float32"); db=np.zeros((h,w),"float32")
    reproject(loss,dl,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    reproject(base,db,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    s0.close(); s1.close()
    lr=np.where(db>1e-6,dl/np.maximum(db,1e-6),np.nan)
    return lr,db,tr,w,h

def scale_sensitivity(prod="CACDv1"):
    from esda.moran import Moran, Moran_Local
    scales={"250m":1/445.28,"1km":1/111.32,"5km":1/22.264}  # approx deg per cell
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    out={}
    hh_masks={}  # for cross-scale IoU: store (tr,w,h,HH bool) and project to 1km common
    for sc,res_deg in scales.items():
        lr,db,tr,w,h=lossrate_grid(prod,res_deg)
        # pool all 4 provinces cells (study-area-wide Moran per scale)
        provmask=np.zeros((h,w),bool)
        for pr in PROV:
            g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
            m=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
            provmask|=m
        valcell=provmask&np.isfinite(lr)&(db>0.05)
        Ws,idx=rook_W_from_valid(valcell); Ws.transform='r'
        x=lr.ravel()[idx]
        print(f"  [{sc}] n_valid={len(idx)} W built, computing Moran...",flush=True)
        cell_km2=(res_deg*111.32)**2
        if sc=="250m":
            # 250m 全域 3.4M cell: global Moran I 用 permutations=0 (I 值确定, 瞬时);
            # LISA 999-perm 置换推断在 3.4M cell 上计算代价过高 (CPU>1.8h 未返回) -> 跳过, 标注.
            mi=Moran(x,Ws,permutations=0)
            out[sc]={"res_deg":res_deg,"n_cells":int(len(idx)),"moran_I":round(float(mi.I),4),
                     "p_sim":None,"HH_cells":None,"hotspot_area_km2":None,
                     "note":"LISA/hotspot at 250m skipped: study-area-wide LISA on 3.4M cells computationally prohibitive; Moran I value (perms=0) reported for scale trend"}
            hh_masks[sc]=None
            print(f"  scale {prod} {sc}: I={mi.I:.3f} (LISA skipped, n={len(idx)})",flush=True)
        else:
            nperm_local = 199 if sc=="5km" else 999
            mi=Moran(x,Ws,permutations=999)
            ml=Moran_Local(x,Ws,permutations=nperm_local,seed=42)
            sig=ml.p_sim<0.05; hh=sig&(ml.q==1)
            hh_area=float(hh.sum()*cell_km2)
            hhgrid=np.zeros((h,w),bool); hhgrid.ravel()[idx[hh]]=True
            hh_masks[sc]=(tr,w,h,hhgrid)
            out[sc]={"res_deg":res_deg,"n_cells":int(len(idx)),"moran_I":round(float(mi.I),4),
                     "p_sim":round(float(mi.p_sim),4),"HH_cells":int(hh.sum()),"hotspot_area_km2":round(hh_area,1)}
            print(f"  scale {prod} {sc}: I={mi.I:.3f} HH_area={hh_area:.0f}km2 n={len(idx)}",flush=True)
    # cross-scale HH overlap: reproject each scale's HH to 1km common grid, compute IoU vs 1km
    tr1,w1,h1=grid_for_res(1/111.32)
    def to1km(tr,w,h,mask):
        dst=np.zeros((h1,w1),"float32")
        reproject(mask.astype("float32"),dst,src_transform=tr,src_crs="EPSG:4326",dst_transform=tr1,dst_crs="EPSG:4326",resampling=Resampling.average)
        return dst>=0.5
    base1=to1km(*hh_masks["1km"])
    out["hotspot_overlap_with_1km"]={}
    for sc in scales:
        if hh_masks.get(sc) is None:   # 250m skipped
            out["hotspot_overlap_with_1km"][sc]=None; continue
        mk=to1km(*hh_masks[sc])
        inter=np.count_nonzero(mk&base1); union=np.count_nonzero(mk|base1)
        out["hotspot_overlap_with_1km"][sc]=round(inter/union,4) if union else None
    json.dump(out,open(f"{OUT}/supp_scale_{prod}.json","w"),indent=2,ensure_ascii=False)
    print(f"SCALE {prod} written",flush=True)
    return out

# county ranking correlation across scales: aggregate 1km loss-rate to county vs direct county
def county_rank_vs_scale(prod="CACDv1"):
    from scipy.stats import spearmanr
    # direct county loss rate
    cl=json.load(open(f"{OUT}/county_loss_{prod}.json"))
    direct={r["GID_3"]:r["loss_rate_pct"] for r in cl if r["loss_rate_pct"] is not None}
    cty=gpd.read_file(f"{BND}/counties_4prov_adm3.gpkg").reset_index(drop=True)
    out={}
    for sc,res_deg in {"250m":1/445.28,"1km":1/111.32,"5km":1/22.264}.items():
        lr,db,tr,w,h=lossrate_grid(prod,res_deg)
        shapes=[(geom,i+1) for i,geom in enumerate(cty.to_crs("EPSG:4326").geometry)]
        clab=rasterize(shapes,out_shape=(h,w),transform=tr,fill=0,dtype="int32")
        agg={}
        lab=clab.ravel(); lrv=lr.ravel(); dbv=db.ravel()
        valid=np.isfinite(lrv)&(dbv>0.05)
        # weighted mean loss rate per county (weight by base)
        wnum=np.bincount(lab[valid],weights=(lrv[valid]*dbv[valid]),minlength=len(cty)+1)[1:]
        wden=np.bincount(lab[valid],weights=dbv[valid],minlength=len(cty)+1)[1:]
        xa=[]; xb=[]
        for i,row in cty.iterrows():
            g=row.GID_3
            if g in direct and wden[i]>0:
                xa.append(direct[g]); xb.append(wnum[i]/wden[i]*100)
        rho,_=spearmanr(xa,xb) if len(xa)>5 else (None,None)
        out[sc]={"n_county":len(xa),"ranking_corr_vs_direct_county":round(float(rho),4) if rho is not None else None}
        print(f"  county_rank {prod} {sc}: rho={rho}",flush=True)
    json.dump(out,open(f"{OUT}/supp_county_rank_scale_{prod}.json","w"),indent=2,ensure_ascii=False)
    return out

# ---------- (4) slope-band loss/gain rate ----------
def slope_band_rates(prod="CACDv1"):
    """复用 analyze4 的 slope_1km.tif (已存), 叠加 loss/gain rate on 1km grid."""
    if not os.path.exists(f"{OUT}/slope_1km.tif"):
        print("  slope_1km.tif missing, skip"); return {}
    with rasterio.open(f"{OUT}/slope_1km.tif") as s:
        slope=s.read(1); tr=s.transform; w=s.width; h=s.height
    lr,db,tr2,w2,h2=lossrate_grid(prod,1/111.32)
    # gain
    meta=PRODUCTS[prod]
    s0,a0=load(prod,T0); s1,a1=load(prod,T1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"]); v=(a0!=meta["nd"])&(a1!=meta["nd"])
    gain=(~crop0&crop1&v).astype("float32"); base0=(crop0&v).astype("float32"); noncrop0=((~crop0)&v).astype("float32")
    dg=np.zeros((h2,w2),"float32"); dnc=np.zeros((h2,w2),"float32")
    reproject(gain,dg,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr2,dst_crs="EPSG:4326",resampling=Resampling.average)
    reproject(noncrop0,dnc,src_transform=s0.transform,src_crs=s0.crs,dst_transform=tr2,dst_crs="EPSG:4326",resampling=Resampling.average)
    s0.close(); s1.close()
    gr=np.where(dnc>1e-6,dg/np.maximum(dnc,1e-6),np.nan)
    bands=[(0,5),(5,15),(15,25),(25,90)]; labs=["0-5","5-15","15-25",">25"]
    out={}
    sl=slope if slope.shape==lr.shape else None
    if sl is None:
        # resample slope to lr grid
        sl=np.full((h2,w2),np.nan,"float32")
        reproject(slope,sl,src_transform=tr,src_crs="EPSG:4326",dst_transform=tr2,dst_crs="EPSG:4326",resampling=Resampling.bilinear)
    for (lo,hi),lab in zip(bands,labs):
        m=np.isfinite(sl)&(sl>=lo)&(sl<hi)&(db>0.05)
        mlr=m&np.isfinite(lr); mgr=m&np.isfinite(gr)
        out[lab]={"n_cells":int(m.sum()),
                  "loss_rate_pct":round(float(np.nanmean(lr[mlr])*100),3) if mlr.sum()>5 else None,
                  "gain_rate_pct":round(float(np.nanmean(gr[mgr])*100),3) if mgr.sum()>5 else None}
        print(f"  slope_rate {prod} {lab}: loss={out[lab]['loss_rate_pct']} gain={out[lab]['gain_rate_pct']}",flush=True)
    json.dump(out,open(f"{OUT}/supp_slope_rates_{prod}.json","w"),indent=2,ensure_ascii=False)
    return out

# ---------- (5) H_G4: three-product LISA HH spatial overlap IoU on 1km ----------
def hh_product_iou():
    from esda.moran import Moran_Local
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    res_deg=1/111.32
    hh={}
    for prod in PRODUCTS:
        lr,db,tr,w,h=lossrate_grid(prod,res_deg)
        provmask=np.zeros((h,w),bool)
        for pr in PROV:
            g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
            m=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
            provmask|=m
        valcell=provmask&np.isfinite(lr)&(db>0.05)
        Ws,idx=rook_W_from_valid(valcell); Ws.transform='r'
        x=lr.ravel()[idx]
        ml=Moran_Local(x,Ws,permutations=999,seed=42)
        sig=ml.p_sim<0.05; hhm=sig&(ml.q==1)
        grid=np.zeros((h,w),bool); grid.ravel()[idx[hhm]]=True
        hh[prod]=grid
        print(f"  HH {prod}: {hhm.sum()} cells",flush=True)
    out={"pairwise_HH_IoU":{},"threeway":{}}
    prods=list(PRODUCTS.keys())
    for a,b in itertools.combinations(prods,2):
        inter=np.count_nonzero(hh[a]&hh[b]); union=np.count_nonzero(hh[a]|hh[b])
        out["pairwise_HH_IoU"][f"{a}|{b}"]=round(inter/union,4) if union else None
    allhh=hh[prods[0]]&hh[prods[1]]&hh[prods[2]]
    anyhh=hh[prods[0]]|hh[prods[1]]|hh[prods[2]]
    out["threeway"]={"intersection_cells":int(allhh.sum()),"union_cells":int(anyhh.sum()),
                     "threeway_IoU":round(float(allhh.sum()/anyhh.sum()),4) if anyhh.sum() else None}
    json.dump(out,open(f"{OUT}/supp_hh_product_iou.json","w"),indent=2,ensure_ascii=False)
    print(f"HH_PRODUCT_IOU: {out}",flush=True)
    return out

if __name__=="__main__":
    task=sys.argv[1] if len(sys.argv)>1 else "all"
    if task in ("builtup","all"):
        for p in PRODUCTS: builtup_share_of_loss(p)
    if task in ("patch","all"):
        for p in PRODUCTS: patch_density(p,2020)
    if task in ("scale","all"):
        for p in PRODUCTS: scale_sensitivity(p)
    if task in ("countyrank","all"):
        for p in PRODUCTS: county_rank_vs_scale(p)
    if task in ("sloperate","all"):
        for p in PRODUCTS: slope_band_rates(p)
    if task in ("hhiou","all"): hh_product_iou()
    print("SUPP_E3_DONE",flush=True)
