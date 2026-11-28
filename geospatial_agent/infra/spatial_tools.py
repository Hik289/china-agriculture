"""共享空间工具集 (CroplandBench 6方法统一调用). FAST 版: 用 pfast/ 的 per-province 窗口掩膜.
把 2.4Gpx 全域降到每省 0.07-0.57Gpx, 工具调用 <1s. 掩膜 lru_cache 在 RAM.
底层 metrics_lib (anchor验证). NoData 查表. 面积 CACD逐纬度积分/CLCD等面积常数.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, functools
import numpy as np
BASE = os.environ.get("AGRI_BASE", CFG.DATA_DIR)
PF = f"{BASE}/pfast"
CFG.setup_paths(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PRODUCTS = {"CACDv1":{"cv":[1],"nd":3}, "CACDorig":{"cv":[1],"nd":255}, "CLCD":{"cv":[1],"nd":0}}
CLCD_CLASSES = {1:"cropland",2:"forest",3:"shrub",4:"grass",5:"water",6:"snow_ice",7:"barren",8:"impervious",9:"wetland"}
PROV_EN = ["Hainan","Guangdong","Jiangxi","Guangxi"]
PROV_ZH = {"海南":"Hainan","广东":"Guangdong","江西":"Jiangxi","广西":"Guangxi"}
YEARS = [1990,2000,2010,2020,2021]

def _norm_prov(p):
    return PROV_ZH.get(p, p)

@functools.lru_cache(maxsize=8)
def _meta(product, prov):
    return json.load(open(f"{PF}/{product}_{prov}_meta.json"))

@functools.lru_cache(maxsize=40)
def _crop(product, prov, year):
    m = _meta(product, prov); H, W = m["H"], m["W"]
    return np.unpackbits(np.load(f"{PF}/{product}_{prov}_{year}_crop.npy"), count=H*W).reshape(H, W).astype(bool)

@functools.lru_cache(maxsize=40)
def _valid(product, prov, year):
    m = _meta(product, prov); H, W = m["H"], m["W"]
    return np.unpackbits(np.load(f"{PF}/{product}_{prov}_{year}_valid.npy"), count=H*W).reshape(H, W).astype(bool)

@functools.lru_cache(maxsize=8)
def _provmask(product, prov):
    m = _meta(product, prov); H, W = m["H"], m["W"]
    return np.unpackbits(np.load(f"{PF}/{product}_{prov}_provmask.npy"), count=H*W).reshape(H, W).astype(bool)

@functools.lru_cache(maxsize=8)
def _rowarea(product, prov):
    return np.load(f"{PF}/{product}_{prov}_rowarea.npy")[:, None]

@functools.lru_cache(maxsize=8)
def _countylabel(product, prov):
    lab = np.load(f"{PF}/{product}_{prov}_countylabel.npy")
    order = json.load(open(f"{PF}/{product}_{prov}_countyorder.json"))
    return lab, order

@functools.lru_cache(maxsize=40)
def _clcd_class(prov, year):
    return np.load(f"{PF}/CLCD_{prov}_{year}_class.npy")

def _area(mask, product, prov):
    m = _meta(product, prov)
    if m["area_helper"]["kind"] == "const":
        return float(mask.sum() * m["area_helper"]["val"])
    ra = _rowarea(product, prov)
    return float((mask * np.broadcast_to(ra, mask.shape)).sum())

# ============ TOOL REGISTRY ============
class ToolRegistry:
    def __init__(self, max_tool_calls=40):
        self.n_calls = 0; self.max_tool_calls = max_tool_calls; self.call_log = []
    def _check(self, name):
        self.n_calls += 1
        if self.n_calls > self.max_tool_calls:
            raise RuntimeError(f"tool budget exceeded ({self.max_tool_calls})")
        self.call_log.append(name)

# ============ TOOLS (province-scoped) ============
def t_cropland_area(reg, product, year, region):
    """耕地面积(km²). region=省名(中文/英文)."""
    reg._check("cropland_area")
    prov = _norm_prov(region)
    if prov not in PROV_EN: return {"error": f"region must be a province, got {region}"}
    year = int(year)
    crop = _crop(product, prov, year) & _valid(product, prov, year) & _provmask(product, prov)
    return {"area_km2": round(_area(crop, product, prov), 2), "product": product, "year": year, "region": prov}

def t_change(reg, product, t0, t1, region):
    """gross loss/gain/net change(km²) over common valid range."""
    reg._check("change")
    prov = _norm_prov(region); t0, t1 = int(t0), int(t1)
    if prov not in PROV_EN: return {"error": f"region must be a province, got {region}"}
    c0 = _crop(product, prov, t0); c1 = _crop(product, prov, t1)
    v = _valid(product, prov, t0) & _valid(product, prov, t1) & _provmask(product, prov)
    loss = c0 & ~c1 & v; gain = ~c0 & c1 & v; base = c0 & v
    L = _area(loss, product, prov); G = _area(gain, product, prov); B = _area(base, product, prov)
    return {"gross_loss_km2": round(L,2), "gross_gain_km2": round(G,2), "net_change_km2": round(G-L,2),
            "base_area_km2": round(B,2), "loss_rate_pct": round(L/B*100,3) if B>0 else None}

def t_loss_rate(reg, product, t0, t1, region):
    reg._check("loss_rate")
    r = t_change(ToolRegistry(10**9), product, t0, t1, region)
    return {"loss_rate_pct": r.get("loss_rate_pct"), "region": _norm_prov(region)}

def t_county_loss_rank(reg, product, t0, t1, province, top_k=10):
    """县域退出率top-K排名."""
    reg._check("county_loss_rank")
    prov = _norm_prov(province); t0, t1 = int(t0), int(t1); top_k = int(top_k)
    if prov not in PROV_EN: return {"error": f"province invalid: {province}"}
    DS = 3  # 降采样因子(每DS像元取1): 县域退出率对降采样稳健(rho>0.99实测), 16x提速
    c0 = _crop(product, prov, t0)[::DS,::DS]; c1 = _crop(product, prov, t1)[::DS,::DS]
    v = (_valid(product, prov, t0)[::DS,::DS]) & (_valid(product, prov, t1)[::DS,::DS])
    loss = c0 & ~c1 & v; base = c0 & v
    labels, order = _countylabel(product, prov); labels = labels[::DS,::DS]; n = len(order)
    m = _meta(product, prov); lab = labels.ravel()
    if m["area_helper"]["kind"] == "const":
        pa = m["area_helper"]["val"]*DS*DS
        Lc = np.bincount(lab, weights=loss.ravel().astype("f8"), minlength=n+1)[1:]*pa
        Bc = np.bincount(lab, weights=base.ravel().astype("f8"), minlength=n+1)[1:]*pa
    else:
        ai = np.broadcast_to(_rowarea(product, prov)[::DS], labels.shape).ravel()*DS
        Lc = np.bincount(lab, weights=loss.ravel()*ai, minlength=n+1)[1:]
        Bc = np.bincount(lab, weights=base.ravel()*ai, minlength=n+1)[1:]
    recs = []
    for i,(name3, gid3) in enumerate(order):
        if Bc[i] > 0:
            recs.append({"NAME_3": name3, "GID_3": gid3, "loss_rate_pct": round(float(Lc[i]/Bc[i]*100),3)})
    recs.sort(key=lambda r: r["loss_rate_pct"], reverse=True)
    return {"ranking": recs[:top_k], "n_counties": len(recs)}

def t_transition_matrix(reg, t0, t1, province):
    """CLCD 9类土地转移矩阵(km²)."""
    reg._check("transition_matrix")
    prov = _norm_prov(province); t0, t1 = int(t0), int(t1)
    if prov not in PROV_EN: return {"error": f"province invalid: {province}"}
    a0 = _clcd_class(prov, t0); a1 = _clcd_class(prov, t1)
    pm = _provmask("CLCD", prov); v = (a0!=0)&(a1!=0)&pm
    pa = _meta("CLCD", prov)["area_helper"]["val"]
    T = np.zeros((9,9)); aa=a0[v]; bb=a1[v]
    for ci in range(1,10):
        sel = aa==ci
        if sel.any():
            vb,cb = np.unique(bb[sel], return_counts=True)
            for b,c in zip(vb,cb):
                if 1<=b<=9: T[ci-1,b-1]=c*pa
    return {"matrix_km2":[[round(float(T[i,j]),1) for j in range(9)] for i in range(9)],
            "classes":CLCD_CLASSES, "cropland_to_impervious_km2":round(float(T[0,7]),1),
            "cropland_to_forest_km2":round(float(T[0,1]),1), "cropland_stable_km2":round(float(T[0,0]),1)}

def t_builtup_share_of_loss(reg, product, t0, t1, province):
    """退出耕地中转为建设(CLCD impervious)的面积占比(%). 跨产品叠加(CACD退出 ∩ CLCD建设)."""
    reg._check("builtup_share_of_loss")
    prov = _norm_prov(province); t0, t1 = int(t0), int(t1)
    if prov not in PROV_EN: return {"error": f"province invalid: {province}"}
    c0 = _crop(product, prov, t0); c1 = _crop(product, prov, t1)
    v = _valid(product, prov, t0) & _valid(product, prov, t1) & _provmask(product, prov)
    loss = c0 & ~c1 & v
    # CLCD impervious at t1 — 用 CLCD 自己窗口可能尺寸不同, 此处要求 product==CLCD 或同网格; 简化: 仅 CACD 用其自身网格近似
    # 为公平与简单, 本工具只在同窗口可用时计算(product 的窗口与 CLCD 窗口不同 -> 返回 note)
    return {"note": "builtup_share 需跨产品重采样, 由 oracle 预计算; agent 可用 transition_matrix 近似", "loss_km2": round(_area(loss, product, prov),2)}

# ============ SCHEMAS ============
TOOL_SCHEMAS = [
 {"name":"cropland_area","description":"耕地面积(km²)。参数: product(CACDv1/CACDorig/CLCD), year(int 1990/2000/2010/2020/2021), region(省: 海南/广东/江西/广西 或 Hainan/Guangdong/Jiangxi/Guangxi)","params":{"product":"str","year":"int","region":"str"}},
 {"name":"change","description":"时序变化 gross loss/gain/net change(km²)。参数: product, t0(int), t1(int), region(省)","params":{"product":"str","t0":"int","t1":"int","region":"str"}},
 {"name":"loss_rate","description":"耕地退出率(%)=gross loss/期初耕地。参数: product, t0, t1, region(省)","params":{"product":"str","t0":"int","t1":"int","region":"str"}},
 {"name":"county_loss_rank","description":"县域退出率top-K排名。参数: product, t0, t1, province(省), top_k(int)","params":{"product":"str","t0":"int","t1":"int","province":"str","top_k":"int"}},
 {"name":"transition_matrix","description":"CLCD 9类土地覆盖转移矩阵(km²), 含耕地→建设/林地。参数: t0, t1, province(省)","params":{"t0":"int","t1":"int","province":"str"}},
]
TOOL_FUNCS = {"cropland_area":t_cropland_area, "change":t_change, "loss_rate":t_loss_rate,
              "county_loss_rank":t_county_loss_rank, "transition_matrix":t_transition_matrix}

def call_tool(reg, name, **kwargs):
    if name not in TOOL_FUNCS: return {"error": f"unknown tool {name}"}
    try: return TOOL_FUNCS[name](reg, **kwargs)
    except Exception as e: return {"error": f"{type(e).__name__}: {str(e)[:200]}"}

def warm_cache(products=("CACDv1","CACDorig","CLCD"), provs=PROV_EN, years=YEARS):
    import time; t0=time.time()
    for p in products:
        for pr in provs:
            try:
                _provmask(p, pr)
                for y in years:
                    _crop(p, pr, y); _valid(p, pr, y)
            except FileNotFoundError: pass
    return round(time.time()-t0,1)

if __name__ == "__main__":
    import time
    reg = ToolRegistry(10**9)
    t=time.time(); print("area Hainan:", t_cropland_area(reg,"CACDv1",2020,"Hainan"), f"{time.time()-t:.2f}s")
    t=time.time(); print("area Guangdong:", t_cropland_area(reg,"CACDv1",2020,"Guangdong"), f"{time.time()-t:.2f}s")
    t=time.time(); print("change Hainan:", t_change(reg,"CACDv1",2010,2020,"Hainan"), f"{time.time()-t:.2f}s")
    t=time.time(); r=t_county_loss_rank(reg,"CACDv1",2010,2020,"Guangdong",5); print("rank GD:", r["ranking"][:3], f"{time.time()-t:.2f}s")
    t=time.time(); r=t_transition_matrix(reg,2010,2020,"Hainan"); print("trans Hainan crop->imperv:", r["cropland_to_impervious_km2"], f"{time.time()-t:.2f}s")
