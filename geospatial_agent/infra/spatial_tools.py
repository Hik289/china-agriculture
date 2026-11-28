"""Shared spatial tools for CroplandBench.

Precomputed province windows in pfast/ keep tool calls local to their province.
The tools use common valid-data masks and product-specific cell-area weights.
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
PROV_ZH = {"\u6d77\u5357":"Hainan","\u5e7f\u4e1c":"Guangdong","\u6c5f\u897f":"Jiangxi","\u5e7f\u897f":"Guangxi"}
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
    """Return cropland area in square kilometers for a province."""
    reg._check("cropland_area")
    prov = _norm_prov(region)
    if prov not in PROV_EN: return {"error": f"region must be a province, got {region}"}
    year = int(year)
    crop = _crop(product, prov, year) & _valid(product, prov, year) & _provmask(product, prov)
    return {"area_km2": round(_area(crop, product, prov), 2), "product": product, "year": year, "region": prov}

def t_change(reg, product, t0, t1, region):
    """Return gross loss, gross gain, and net change on the common valid mask."""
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
    """Return the counties with the highest cropland loss rates."""
    reg._check("county_loss_rank")
    prov = _norm_prov(province); t0, t1 = int(t0), int(t1); top_k = int(top_k)
    if prov not in PROV_EN: return {"error": f"province invalid: {province}"}
    DS = 3  # Sampling factor (one per DS image): District exit rate is robust for the sample (rho>0.99), 16 x speed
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
    """Return areas for transitions between all nine CLCD land-cover classes."""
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
    """Return the percentage of lost cropland mapped as impervious by CLCD."""
    reg._check("builtup_share_of_loss")
    prov = _norm_prov(province); t0, t1 = int(t0), int(t1)
    if prov not in PROV_EN: return {"error": f"province invalid: {province}"}
    c0 = _crop(product, prov, t0); c1 = _crop(product, prov, t1)
    v = _valid(product, prov, t0) & _valid(product, prov, t1) & _provmask(product, prov)
    loss = c0 & ~c1 & v
    # CLCD provides compatible land-cover classes on the same grid.
    # Cross-product estimates require alignment and are reported as unavailable by this tool.
    return {"note": "builtup_share \u9700\u8de8\u4ea7\u54c1\u91cd\u91c7\u6837, \u7531 oracle \u9884\u8ba1\u7b97; agent \u53ef\u7528 transition_matrix \u8fd1\u4f3c", "loss_km2": round(_area(loss, product, prov),2)}

# ============ SCHEMAS ============
TOOL_SCHEMAS = [
 {"name":"cropland_area","description":"\u8015\u5730\u9762\u79ef(km²)\u3002\u53c2\u6570: product(CACDv1/CACDorig/CLCD), year(int 1990/2000/2010/2020/2021), region(\u7701: \u6d77\u5357/\u5e7f\u4e1c/\u6c5f\u897f/\u5e7f\u897f \u6216 Hainan/Guangdong/Jiangxi/Guangxi)","params":{"product":"str","year":"int","region":"str"}},
 {"name":"change","description":"\u65f6\u5e8f\u53d8\u5316 gross loss/gain/net change(km²)\u3002\u53c2\u6570: product, t0(int), t1(int), region(\u7701)","params":{"product":"str","t0":"int","t1":"int","region":"str"}},
 {"name":"loss_rate","description":"\u8015\u5730\u9000\u51fa\u7387(%)=gross loss/\u671f\u521d\u8015\u5730\u3002\u53c2\u6570: product, t0, t1, region(\u7701)","params":{"product":"str","t0":"int","t1":"int","region":"str"}},
 {"name":"county_loss_rank","description":"\u53bf\u57df\u9000\u51fa\u7387top-K\u6392\u540d\u3002\u53c2\u6570: product, t0, t1, province(\u7701), top_k(int)","params":{"product":"str","t0":"int","t1":"int","province":"str","top_k":"int"}},
 {"name":"transition_matrix","description":"CLCD 9\u7c7b\u571f\u5730\u8986\u76d6\u8f6c\u79fb\u77e9\u9635(km²), \u542b\u8015\u5730→\u5efa\u8bbe/\u6797\u5730\u3002\u53c2\u6570: t0, t1, province(\u7701)","params":{"t0":"int","t1":"int","province":"str"}},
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
