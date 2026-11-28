"""Calculate companion E2 results on land transitions and product agreement.

The outputs cover common observation coverage, CLCD area in 2021, loss and gain
intersection over union, persistence of loss in 2021, the 2020–2021 change window,
and transitions among the nine CLCD classes.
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
from metrics_lib import pixel_area_km2_lat

BASE=CFG.DATA_DIR; CROP=f"{BASE}/crop"; OUT=f"{BASE}/out"; BND=f"{BASE}/boundary"
PRODUCTS={"CACDv1":{"cv":[1],"nd":3},"CACDorig":{"cv":[1],"nd":255},"CLCD":{"cv":[1],"nd":0}}
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
YEARS=[1990,2000,2010,2020,2021]

def load(prod,y):
    s=rasterio.open(f"{CROP}/{prod}_{y}_region.tif"); return s,s.read(1)

def prov_labels(prod):
    """Name-explicit: label i+1 corresponds to PROV[i] (not dependent on gpkg sequence!)"""
    s,_=load(prod,1990); crs=s.crs; H,W=s.height,s.width; tr=s.transform; s.close()
    prov=gpd.read_file(f"{BND}/prov_4_adm1.gpkg").to_crs(crs)
    shapes=[]
    for i,pr in enumerate(PROV):
        g=prov[prov.NAME_1==pr]
        for gg in g.geometry: shapes.append((gg,i+1))
    labels=rasterize(shapes,out_shape=(H,W),transform=tr,fill=0,dtype="int32")
    isproj=crs.is_projected
    if not isproj: areaimg=pixel_area_km2_lat(tr,H,W)[:,None]  # (H,1) broadcast
    else: areaimg=None; pa=abs(tr.a*tr.e)/1e6
    return labels, isproj, (areaimg if not isproj else pa)

def wsum_by_prov(mask, labels, isproj, areahelp):
    """weighted area sum per province (km2). Returns array len(PROV)."""
    lab=labels.ravel()
    if not isproj:
        w=(mask*np.broadcast_to(areahelp,mask.shape)).ravel()
    else:
        w=mask.ravel().astype('f8')*areahelp
    return np.bincount(lab,weights=w,minlength=len(PROV)+1)[1:]

# ---------- (1) CLCD 2021 area ----------
def clcd2021_area():
    labels,isproj,ah=prov_labels("CLCD")
    s,a=load("CLCD",2021)
    crop=np.isin(a,[1]); valid=(a!=0)
    Ac=wsum_by_prov(crop&valid, labels, isproj, ah)
    Av=wsum_by_prov(valid, labels, isproj, ah)
    s.close()
    out={PROV[i]:{"crop_km2":round(float(Ac[i]),1),"valid_km2":round(float(Av[i]),1)} for i in range(len(PROV))}
    json.dump(out,open(f"{OUT}/supp_clcd2021_area.json","w"),indent=2,ensure_ascii=False)
    print("CLCD2021 area:",json.dumps(out,ensure_ascii=False),flush=True)
    return out

# ---------- (2) loss/gain IoU + area diff on common 1km grid ----------
BBOX=(104.3,18.0,118.6,30.2); RES=1/111.32
def grid():
    left,bottom,right,top=BBOX
    w=int(np.ceil((right-left)/RES)); h=int(np.ceil((top-bottom)/RES))
    return from_origin(left,top,RES,RES),w,h

def frac_on_grid(prod,year,tr,w,h):
    meta=PRODUCTS[prod]; fp=f"{CROP}/{prod}_{year}_region.tif"
    with rasterio.open(fp) as s:
        a=s.read(1)
        cf=np.zeros((h,w),"float32"); vf=np.zeros((h,w),"float32")
        reproject(np.isin(a,meta["cv"]).astype("float32"),cf,src_transform=s.transform,src_crs=s.crs,
                  dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
        reproject((a!=meta["nd"]).astype("float32"),vf,src_transform=s.transform,src_crs=s.crs,
                  dst_transform=tr,dst_crs="EPSG:4326",resampling=Resampling.average)
    return cf,vf

def loss_gain_iou(t0=2010,t1=2020):
    tr,w,h=grid()
    # per product: crop fraction t0,t1 + valid; loss mask = crop0>=.5 & crop1<.5 ; gain opposite
    data={}
    for p in PRODUCTS:
        c0,v0=frac_on_grid(p,t0,tr,w,h); c1,v1=frac_on_grid(p,t1,tr,w,h)
        data[p]={"c0":c0,"c1":c1,"v":(v0>0.5)&(v1>0.5)}
        print(f"  gridded {p}",flush=True)
    prods=list(PRODUCTS.keys())
    out={"period":f"{t0}-{t1}","pairwise":{}}
    for a,b in itertools.combinations(prods,2):
        common=data[a]["v"]&data[b]["v"]
        la=(data[a]["c0"]>=0.5)&(data[a]["c1"]<0.5)
        lb=(data[b]["c0"]>=0.5)&(data[b]["c1"]<0.5)
        ga=(data[a]["c0"]<0.5)&(data[a]["c1"]>=0.5)
        gb=(data[b]["c0"]<0.5)&(data[b]["c1"]>=0.5)
        def iou(x,y):
            inter=np.count_nonzero(x&y&common); union=np.count_nonzero((x|y)&common)
            return round(inter/union,4) if union else None
        # area difference: crop area proxy at t1 (sum of fractions * cell area ~1km^2 but use deg-area); use mean frac diff
        # for area diff in km2 approximate cell area by latitude
        out["pairwise"][f"{a}|{b}"]={"loss_IoU":iou(la,lb),"gain_IoU":iou(ga,gb)}
        print(f"  {a}|{b}: lossIoU={out['pairwise'][f'{a}|{b}']['loss_IoU']} gainIoU={out['pairwise'][f'{a}|{b}']['gain_IoU']}",flush=True)
    json.dump(out,open(f"{OUT}/supp_lossgain_iou.json","w"),indent=2,ensure_ascii=False)
    print("LOSSGAIN_IOU written",flush=True)
    return out

# area difference (native-grid province-summed cropland area diff per product pair, per year)
def area_diff():
    # reuse province_area.json
    pa=json.load(open(f"{OUT}/province_area.json"))
    cl21=json.load(open(f"{OUT}/supp_clcd2021_area.json")) if os.path.exists(f"{OUT}/supp_clcd2021_area.json") else {}
    out={}
    prods=["CACDv1","CACDorig","CLCD"]
    for yr in [1990,2000,2010,2020]:
        out[yr]={}
        for a,b in itertools.combinations(prods,2):
            tot={}
            for p in (a,b):
                s=0.0
                for pr in PROV:
                    v=pa[p][pr].get(str(yr)) or pa[p][pr].get(yr)
                    if v and v.get("crop_km2"): s+=v["crop_km2"]
                tot[p]=s
            out[yr][f"{a}|{b}"]={"area_diff_km2":round(tot[a]-tot[b],1),"abs_diff_km2":round(abs(tot[a]-tot[b]),1)}
    json.dump(out,open(f"{OUT}/supp_area_diff.json","w"),indent=2,ensure_ascii=False)
    print("AREA_DIFF written",flush=True)
    return out

# ---------- (3) persistent loss approx: crop at t0, non-crop at ALL later observed years ----------
def persistent_loss():
    """Measure loss that persists across the available observations.

    Compare the 1990 baseline with later observed years and check whether loss in
    the 2010–2020 interval persists in 2021 where that year is available.
    """
    out={}
    for prod,meta in PRODUCTS.items():
        labels,isproj,ah=prov_labels(prod)
        yrs=[1990,2000,2010,2020] if prod=="CLCD" else [1990,2000,2010,2020,2021]
        arrs={}
        for y in yrs:
            s,a=load(prod,y); arrs[y]=a; s.close()
        valid=np.ones_like(arrs[yrs[0]],bool)
        for y in yrs: valid&=(arrs[y]!=meta["nd"])
        crop={y:np.isin(arrs[y],meta["cv"]) for y in yrs}
        # persistent loss since 1990: crop1990 & non-crop in all later years
        later=[y for y in yrs if y>1990]
        noncrop_all_later=np.ones_like(valid,bool)
        for y in later: noncrop_all_later&=(~crop[y])
        ploss=crop[1990]&noncrop_all_later&valid
        Pc=wsum_by_prov(ploss,labels,isproj,ah)
        base=wsum_by_prov(crop[1990]&valid,labels,isproj,ah)
        # 2010-2020 persistent (with 2021 confirm for CACD)
        if 2021 in crop:
            ploss2=crop[2010]&(~crop[2020])&(~crop[2021])&valid
        else:
            ploss2=crop[2010]&(~crop[2020])&valid
        Pc2=wsum_by_prov(ploss2,labels,isproj,ah)
        base2=wsum_by_prov(crop[2010]&valid,labels,isproj,ah)
        out[prod]={}
        for i,pr in enumerate(PROV):
            out[prod][pr]={
              "persistent_loss_since1990_km2":round(float(Pc[i]),1),
              "base1990_km2":round(float(base[i]),1),
              "persistent_loss_rate_pct":round(float(Pc[i]/base[i]*100),3) if base[i]>0 else None,
              "persistent_loss_2010_2020_km2":round(float(Pc2[i]),1),
              "base2010_km2":round(float(base2[i]),1)}
        print(f"  persistent {prod} done",flush=True)
    json.dump(out,open(f"{OUT}/supp_persistent_loss.json","w"),indent=2,ensure_ascii=False)
    print("PERSISTENT_LOSS written",flush=True)
    return out

# ---------- (4) 2020-2021 period (CACD only, CLCD no 2021 here) ----------
def period_2021():
    out={}
    for prod,meta in PRODUCTS.items():
        if not os.path.exists(f"{CROP}/{prod}_2021_region.tif"): continue
        labels,isproj,ah=prov_labels(prod)
        s0,a0=load(prod,2020); s1,a1=load(prod,2021); s0.close(); s1.close()
        c0=np.isin(a0,meta["cv"]); c1=np.isin(a1,meta["cv"]); v=(a0!=meta["nd"])&(a1!=meta["nd"])
        loss=c0&~c1&v; gain=~c0&c1&v; base=c0&v
        Lc=wsum_by_prov(loss,labels,isproj,ah); Gc=wsum_by_prov(gain,labels,isproj,ah); Bc=wsum_by_prov(base,labels,isproj,ah)
        out[prod]={}
        for i,pr in enumerate(PROV):
            L=float(Lc[i]); G=float(Gc[i]); B=float(Bc[i])
            out[prod][pr]={"gross_loss_km2":round(L,1),"gross_gain_km2":round(G,1),
                "net_change_km2":round(G-L,1),"annualized_loss_rate_pct":round(L/B*100,4) if B>0 else None}
        print(f"  period2021 {prod} done",flush=True)
    json.dump(out,open(f"{OUT}/supp_period_2020_2021.json","w"),indent=2,ensure_ascii=False)
    print("PERIOD_2020_2021 written",flush=True)
    return out

# ---------- (5) CLCD transition matrix T_ab (9 classes) per province, 2010-2020 ----------
CLCD_CLASSES={1:"cropland",2:"forest",3:"shrub",4:"grass",5:"water",6:"snow/ice",7:"barren",8:"impervious",9:"wetland"}
def transition_matrix(t0=2010,t1=2020):
    labels,isproj,ah=prov_labels("CLCD")  # CLCD albers -> isproj True, ah=pa
    s0,a0=load("CLCD",t0); s1,a1=load("CLCD",t1); s0.close(); s1.close()
    valid=(a0!=0)&(a1!=0)
    pa=ah  # albers constant km2/px
    out={}
    for pi,pr in enumerate(PROV):
        pm=(labels==pi+1)&valid
        T=np.zeros((9,9))
        aa=a0[pm]; bb=a1[pm]
        for ci in range(1,10):
            sel=aa==ci
            if not sel.any(): continue
            vb,cb=np.unique(bb[sel],return_counts=True)
            for b,c in zip(vb,cb):
                if 1<=b<=9: T[ci-1,b-1]=c*pa
        out[pr]={"classes":CLCD_CLASSES,
                 "matrix_km2":[[round(float(T[i,j]),1) for j in range(9)] for i in range(9)],
                 "cropland_to_impervious_km2":round(float(T[0,7]),1),
                 "cropland_to_forest_km2":round(float(T[0,1]),1),
                 "cropland_stable_km2":round(float(T[0,0]),1)}
        print(f"  transition {pr}: crop->imperv {T[0,7]:.0f} crop->forest {T[0,1]:.0f}",flush=True)
    json.dump(out,open(f"{OUT}/supp_transition_CLCD_{t0}_{t1}.json","w"),indent=2,ensure_ascii=False)
    print("TRANSITION written",flush=True)
    return out

# ---------- (5b) CACD loss region overlaid on CLCD -> where did cropland go ----------
def cacd_loss_destination(prod="CACDv1",t0=2010,t1=2020):
    """CAD exits arable image, distribution of classes in CLCD t1 (go)"""
    # need CLCD t1 resampled to CACD grid (nearest, categorical)
    meta=PRODUCTS[prod]
    s0,a0=load(prod,t0); s1,a1=load(prod,t1)
    crop0=np.isin(a0,meta["cv"]); crop1=np.isin(a1,meta["cv"]); v=(a0!=meta["nd"])&(a1!=meta["nd"])
    loss=crop0&~crop1&v
    H,W=s0.height,s0.width; tr=s0.transform; crs=s0.crs
    ra=pixel_area_km2_lat(tr,H,W)[:,None]
    # resample CLCD t1 categorical to CACD grid
    with rasterio.open(f"{CROP}/CLCD_{t1}_region.tif") as sc:
        clcd=sc.read(1)
        dst=np.zeros((H,W),"int16")
        reproject(clcd.astype("int16"),dst,src_transform=sc.transform,src_crs=sc.crs,
                  dst_transform=tr,dst_crs=crs,resampling=Resampling.nearest)
    labels,isproj,ah=prov_labels(prod)
    s0.close(); s1.close()
    out={}
    for pi,pr in enumerate(PROV):
        pm=(labels==pi+1)&loss
        dest={}
        for c,nm in CLCD_CLASSES.items():
            sel=pm&(dst==c)
            area=float((sel*np.broadcast_to(ra,sel.shape)).sum())
            if area>0.5: dest[nm]=round(area,1)
        out[pr]=dest
        print(f"  {prod} loss dest {pr}: {dest}",flush=True)
    json.dump(out,open(f"{OUT}/supp_{prod}_lossdest_{t0}_{t1}.json","w"),indent=2,ensure_ascii=False)
    print("LOSS_DEST written",flush=True)
    return out

if __name__=="__main__":
    task=sys.argv[1] if len(sys.argv)>1 else "all"
    if task in ("clcd2021","all"): clcd2021_area()
    if task in ("lossgainiou","all"): loss_gain_iou()
    if task in ("areadiff","all"): area_diff()
    if task in ("persistent","all"): persistent_loss()
    if task in ("period2021","all"): period_2021()
    if task in ("transition","all"): transition_matrix()
    if task in ("lossdest","all"):
        cacd_loss_destination("CACDv1"); cacd_loss_destination("CACDorig")
    print("SUPP_E2_DONE",flush=True)
