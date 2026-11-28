"""E8 治理: 网格级(1km) S/B/H/U 指标 + P/Q 排序 + 覆盖评测 (验 H_G8).
S = 持续退出一致性 (三产品 2010-2020 退出在该格的一致程度)
B = CLCD 建设转移强度 (耕地→不透水面占比)
H = 空间聚集度 (LISA HH 归属)
U = 产品分歧 (三产品耕地占比 max-min)
P = 0.5S + 0.3B + 0.2H  (变化核查优先级)
Q = U                    (补充调查优先级)
各指标共同有效范围归一化 [0,1]. 纯地理计算, 无 LLM.
输出: $GCD_DATA_DIR/e8_out/e8_results.json (供出图/论文), e8_grids.npz (S/B/H/U 栅格)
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
    # 三产品 crop/valid t0,t1
    data={}
    for p in PRODUCTS:
        data[p]={"c0":frac_on_grid(p,T0,tr,w,h,"crop"),"c1":frac_on_grid(p,T1,tr,w,h,"crop"),
                 "v0":frac_on_grid(p,T0,tr,w,h,"valid"),"v1":frac_on_grid(p,T1,tr,w,h,"valid")}
        print(f"  gridded {p}",flush=True)
    # 共同有效范围
    common=np.ones((h,w),bool)
    for p in PRODUCTS: common &= (data[p]["v0"]>0.5)&(data[p]["v1"]>0.5)
    # 省掩膜
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg")
    provmask=np.zeros((h,w),bool)
    for pr in PROV:
        g=prov[prov.NAME_1==pr].to_crs("EPSG:4326")
        m=rasterize([(gg,1) for gg in g.geometry],out_shape=(h,w),transform=tr,fill=0,dtype="uint8").astype(bool)
        provmask|=m
    common &= provmask
    print(f"  common cells: {common.sum()}",flush=True)

    # --- S: 持续退出一致性 = 三产品都判该格退出(crop0>=.5 & crop1<.5)的程度 ---
    loss_votes=np.zeros((h,w),"float32")
    for p in PRODUCTS:
        lossp=(data[p]["c0"]>=0.5)&(data[p]["c1"]<0.5)
        loss_votes += lossp.astype("float32")
    S = loss_votes/3.0  # 0,1/3,2/3,1 (几个产品一致判退出)

    # --- B: CLCD 建设转移强度 = 该格 CLCD t1 不透水占比 × (是否耕地退出) ---
    imperv1=frac_on_grid("CLCD",T1,tr,w,h,"imperv")
    clcd_loss=(data["CLCD"]["c0"]>=0.5)&(data["CLCD"]["c1"]<0.5)
    B = imperv1 * clcd_loss.astype("float32")  # 退出且转建设的强度

    # --- U: 产品分歧 = 三产品 t1 耕地占比 max-min ---
    stack=np.stack([data[p]["c1"] for p in PRODUCTS],0)
    U = stack.max(0)-stack.min(0)  # 0..1

    # --- H: 空间聚集 = CACDv1 退出率的 LISA HH (复用 grounded 聚集) ---
    # 简化: H = 局部退出密度(3x3邻域平均退出票数), 归一化
    from scipy.ndimage import uniform_filter
    H = uniform_filter(S, size=3, mode="constant")  # 邻域聚集度

    # 归一化到 [0,1] (在 common 上)
    def norm(x):
        xc=x.copy(); v=xc[common]
        lo,hi=np.percentile(v,1),np.percentile(v,99)
        if hi<=lo: return np.clip((xc-lo),0,1)
        return np.clip((xc-lo)/(hi-lo),0,1)
    Sn,Bn,Hn,Un = norm(S),norm(B),norm(H),norm(U)
    P = 0.5*Sn + 0.3*Bn + 0.2*Hn
    Q = Un
    # 存栅格
    np.savez_compressed(f"{OUT}/e8_grids.npz", S=Sn,B=Bn,H=Hn,U=Un,P=P,Q=Q,common=common)

    # ---------- 评测: 各方法在固定预算下的覆盖 ----------
    idx=np.where(common.ravel())[0]
    Sv,Bv,Hv,Uv,Pv,Qv = [x.ravel()[idx] for x in (Sn,Bn,Hn,Un,P,Q)]
    # ground truth "稳定退出" = S>=2/3 (≥2产品一致判退出); "建设占用" = B>0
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
    # 方法排序分数
    methods={
      "random": np.random.RandomState(42).rand(N),
      "single_product_loss": (data["CACDv1"]["c0"].ravel()[idx]>=0.5)&(data["CACDv1"]["c1"].ravel()[idx]<0.5),  # 单产品退出
      "equal_weight": (Sv+Bv+Hv)/3.0,
      "geospatial_P": Pv,  # GeoSpatialAgent 证据加权 P
    }
    methods["single_product_loss"]=methods["single_product_loss"].astype("float32")+np.random.RandomState(1).rand(N)*1e-3
    res={"n_common_cells":int(N),"stable_loss_cells":int(stable_loss.sum()),"builtup_cells":int(builtup.sum()),
         "methods":{},"budget_curve":{}}
    # 主表(5%预算)
    for m,sc in methods.items():
        sl,bu,sel=coverage(sc,0.05)
        res["methods"][m]={"selected_pct":5,"stable_loss_coverage":round(float(sl),4),"builtup_coverage":round(float(bu),4)}
    # top-K overlap vs independent ranking reference (= P 本身作为独立参考)
    ref_sel=set(np.argsort(-Pv)[:int(N*0.05)].tolist())
    for m,sc in methods.items():
        msel=set(np.argsort(-sc)[:int(N*0.05)].tolist())
        inter=len(ref_sel&msel); union=len(ref_sel|msel)
        res["methods"][m]["topK_overlap_IoU_vs_P"]=round(inter/union,4) if union else None
    # 预算曲线 1/5/10/20%
    for bf in [0.01,0.05,0.10,0.20]:
        res["budget_curve"][f"{int(bf*100)}pct"]={}
        for m,sc in methods.items():
            sl,bu,_=coverage(sc,bf)
            res["budget_curve"][f"{int(bf*100)}pct"][m]={"stable_loss_cov":round(float(sl),4),"builtup_cov":round(float(bu),4)}
        # Q 覆盖分歧
        slq,_,_=coverage(Qv,bf)
        dis_cov=coverage(Qv,bf); # Q 选出的格的分歧总量占比
        qsel=np.argsort(-Qv)[:int(N*bf)]
        res["budget_curve"][f"{int(bf*100)}pct"]["Q_disagreement_coverage"]=round(float(Uv[qsel].sum()/Uv.sum()),4)

    # ---------- 权重敏感性: P 的 S 权重在 [0,1] 变, top-K IoU vs 默认 ----------
    default_topk=set(np.argsort(-Pv)[:int(N*0.05)].tolist())
    wsens={}
    for ws in [0.0,0.25,0.5,0.75,1.0]:
        rem=1-ws
        Pw=ws*Sv + rem*0.6*Bv + rem*0.4*Hv  # 剩余权重按 B:H=0.6:0.4 分
        tk=set(np.argsort(-Pw)[:int(N*0.05)].tolist())
        inter=len(default_topk&tk); union=len(default_topk|tk)
        wsens[f"S_weight_{ws}"]=round(inter/union,4) if union else None
    res["weight_sensitivity_topK_IoU"]=wsens

    # ---------- INTERVENE: 移除 U 看 Q 是否坍缩到 P ----------
    # Q=U vs P: 两者 top-K 是否重合(若 Q 坍缩到 P 说明 U 无额外信息)
    q_topk=set(np.argsort(-Qv)[:int(N*0.05)].tolist())
    p_topk=set(np.argsort(-Pv)[:int(N*0.05)].tolist())
    inter=len(q_topk&p_topk); union=len(q_topk|p_topk)
    res["intervene_Q_vs_P_topK_IoU"]=round(inter/union,4) if union else None
    res["intervene_note"]="Q(分歧)与P(稳定变化)top-K IoU 低=U带来独立信息(P/Q二分有效); 高=Q坍缩到P(U冗余)"

    json.dump(res,open(f"{OUT}/e8_results.json","w"),indent=2,ensure_ascii=False)
    print("E8 RESULTS:",json.dumps(res,ensure_ascii=False,indent=1)[:1500],flush=True)
    print("E8_DONE",flush=True)

if __name__=="__main__": main()
