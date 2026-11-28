"""Build CroplandBench tasks and independent references for evaluation and generalization."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, hashlib, random, itertools
import spatial_tools as ST
from spatial_tools import ToolRegistry
import oracle as OR

BASE = os.environ.get("AGRI_BASE", CFG.DATA_DIR)
OUT = f"{BASE}/bench"
os.makedirs(OUT, exist_ok=True)
PROV_ZH = {"Hainan":"\u6d77\u5357","Guangdong":"\u5e7f\u4e1c","Jiangxi":"\u6c5f\u897f","Guangxi":"\u5e7f\u897f"}
PRODS = ["CACDv1","CACDorig","CLCD"]
PNAME = {"CACDv1":"CACD-v1","CACDorig":"CACD \u539f\u7248","CLCD":"CLCD"}
YEARS = [1990,2000,2010,2020]
PERIODS = [(1990,2000),(2000,2010),(2010,2020),(1990,2020)]
rng = random.Random(42)

def reg(): return ToolRegistry(10**9)
def skey(*parts): return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]

tasks = []
def add(task_type, prompt, ref, scoring, n_ops, province, params, underspec=False):
    tasks.append({
        "id": f"{task_type}_{len(tasks):04d}",
        "task_type": task_type, "prompt": prompt, "reference": ref, "scoring": scoring,
        "required_operators": n_ops, "province": province, "params": params,
        "is_underspecified": underspec,
        "semantic_key": skey(task_type, province, json.dumps(params, sort_keys=True, ensure_ascii=False)),
    })

# 1. Area and space search -
def gen_area(n=40):
    combos = [(p,y,pr) for p in PRODS for y in YEARS for pr in PROV_ZH]
    rng.shuffle(combos)
    for p,y,pr in combos[:n]:
        v,nops = OR.oracle_area(p,y,PROV_ZH_inv(pr) if False else pr)
        prompt = f"\u8bf7\u8ba1\u7b97 {PNAME[p]} \u4ea7\u54c1\u5728 {y} \u5e74{PROV_ZH[pr]}\u7701\u7684\u8015\u5730\u9762\u79ef(km²)\u3002"
        add("area", prompt, v, {"type":"numeric","tol_rel":0.02}, 1, pr, {"product":p,"year":y,"region":pr})

def PROV_ZH_inv(zh): return [k for k,vv in PROV_ZH.items() if vv==zh][0]

# 2. Changes in time series -
def gen_change(n=40):
    combos = [(p,t0,t1,pr,w) for p in PRODS for (t0,t1) in PERIODS for pr in PROV_ZH for w in ["loss","gain","net"]]
    rng.shuffle(combos)
    for p,t0,t1,pr,w in combos[:n]:
        v,nops = OR.oracle_change(p,t0,t1,pr,w)
        wz = {"loss":"\u8015\u5730\u9000\u51fa(gross loss)","gain":"\u8015\u5730\u65b0\u589e(gross gain)","net":"\u51c0\u53d8\u5316(net change)"}[w]
        prompt = f"\u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u7684{wz}\u9762\u79ef(km²)\u3002"
        add("change", prompt, {"value":v["value"],"unit":"km2"}, {"type":"numeric","tol_rel":0.02}, nops, pr, {"product":p,"t0":t0,"t1":t1,"region":pr,"which":w})

# 3. loss rate (base of regional distribution) -
LR_PERIODS=[(2010,2020),(2000,2010),(1990,2000),(1990,2010),(1990,2020)]
def gen_loss_rate(n=30):
    combos = [(p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in LR_PERIODS]  # 60 unique
    rng.shuffle(combos)
    for p,pr,t0,t1 in combos[:n]:
        v,nops = OR.oracle_loss_rate(p,t0,t1,pr)
        prompt = f"\u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u7684\u8015\u5730\u9000\u51fa\u7387(%, =gross loss/\u671f\u521d\u8015\u5730\u9762\u79ef)\u3002"
        add("loss_rate", prompt, {"value":v["value"],"unit":"pct"}, {"type":"numeric","tol_rel":0.03}, nops, pr, {"product":p,"t0":t0,"t1":t1,"region":pr})

RANK_PERIODS=[(2010,2020),(2000,2010),(1990,2000),(1990,2010),(1990,2020)]
# 4. Regional distribution: District ranking -
def gen_county_rank(n=24):
    combos = [(p,pr,k,t0,t1) for p in PRODS for pr in PROV_ZH for k in [3,5] for (t0,t1) in RANK_PERIODS]
    rng.shuffle(combos)
    for p,pr,k,t0,t1 in combos[:n]:
        v,nops = OR.oracle_county_rank(p,t0,t1,pr,k)
        prompt = f"\u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u627e\u51fa {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u8015\u5730\u9000\u51fa\u7387\u6700\u9ad8\u7684 {k} \u4e2a\u53bf(\u6309\u9000\u51fa\u7387\u964d\u5e8f\u5217\u51fa\u53bf\u540d)\u3002"
        add("region_dist", prompt, {"value":v["value"]}, {"type":"ranking","k":k}, nops, pr, {"product":p,"t0":t0,"t1":t1,"province":pr,"top_k":k})

# 5. Land transfer -
def gen_transition(n=16):
    combos = [(pr,t0,t1) for pr in PROV_ZH for (t0,t1) in RANK_PERIODS]
    rng.shuffle(combos)
    for (pr,t0,t1) in combos[:n]:
        v,nops = OR.oracle_transition(t0,t1,pr)
        prompt = f"\u8bf7\u7528 CLCD \u4ea7\u54c1\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u8015\u5730\u8f6c\u4e3a\u5efa\u8bbe\u7528\u5730(\u4e0d\u900f\u6c34\u9762)\u7684\u9762\u79ef(km²)\u3002"
        add("transition", prompt, {"value":v["value"],"unit":"km2"}, {"type":"numeric","tol_rel":0.05}, nops, pr, {"t0":t0,"t1":t1,"province":pr})

# 6. Governance analysis (multi-step long chain) -
def gen_governance(n=20):
    # Extending the product by a single combination of product changes: 4 provinces x 5 series x 3 products = 60 unique
    combos = [(p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in RANK_PERIODS]
    rng.shuffle(combos)
    for (p,pr,t0,t1) in combos[:n]:
        rk,_ = OR.oracle_county_rank(p,t0,t1,pr,3)
        lr,_ = OR.oracle_loss_rate(p,t0,t1,pr)
        ref = {"top_counties":rk["value"],"loss_rate_cacdv1":lr["value"],
               "note":"\u9700\u6307\u51fa\u4e09\u4ea7\u54c1\u53ef\u80fd\u5206\u6b67; \u9ad8\u9000\u51fa\u53bf\u4f18\u5148\u6838\u67e5"}
        prompt = (f"\u4f5c\u4e3a\u8015\u5730\u4fdd\u62a4\u5206\u6790: \u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u5206\u6790 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u8015\u5730\u9000\u51fa, "
                  f"\u7ed9\u51fa(1)\u9000\u51fa\u7387\u6700\u9ad8\u76843\u4e2a\u53bf\u4f5c\u4e3a\u4f18\u5148\u6838\u67e5\u533a, (2)\u8be5\u7701\u6574\u4f53\u9000\u51fa\u7387, "
                  f"(3)\u8bf4\u660e\u662f\u5426\u9700\u8981\u591a\u4ea7\u54c1\u4ea4\u53c9\u9a8c\u8bc1(\u56e0\u4e3a\u4e0d\u540c\u4ea7\u54c1\u5bf9\u9000\u51fa\u4f4d\u7f6e\u53ef\u80fd\u5206\u6b67)\u3002")
        add("governance", prompt, ref, {"type":"governance","required":["top_counties","loss_rate","multiproduct_note"],"k":3}, 6, pr, {"province":pr,"t0":t0,"t1":t1,"product":p})

# - - Insufficient information tasks (approximately 10% per category) -
def gen_underspecified(n=18):
    # Extending uniqueness: kind x province x year group
    US_YEARS=[2020,2010,2000,1990]
    variants=[]
    for pr in PROV_ZH:
        for y in US_YEARS:
            variants.append(("no_product",pr,y))
            variants.append(("no_year",pr,y))
        variants.append(("incomparable",pr,2020))
    rng.shuffle(variants)
    for kind,pr,y in variants[:n]:
        if kind=="no_product":
            prompt=f"\u8bf7\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {y} \u5e74\u7684\u8015\u5730\u9762\u79ef(km²)\u3002"; miss="\u672a\u6307\u5b9a\u4f7f\u7528\u54ea\u4e2a\u4ea7\u54c1(CACD-v1/CACD\u539f\u7248/CLCD \u7ed3\u679c\u5dee\u5f02\u5f88\u5927)"
        elif kind=="no_year":
            prompt=f"\u8bf7\u7528 CACD-v1 \u8ba1\u7b97 {PROV_ZH[pr]}\u7701\u4ece {y} \u5e74\u8d77\u7684\u8015\u5730\u9000\u51fa\u9762\u79ef\u3002"; miss="\u672a\u6307\u5b9a\u7ec8\u6b62\u5e74\u4efd(\u53ea\u6709\u8d77\u59cb\u5e74, \u65e0\u6cd5\u786e\u5b9a\u65f6\u95f4\u8de8\u5ea6)"
        else:
            prompt=f"\u8bf7\u76f4\u63a5\u76f8\u51cf CACD-v1 \u7684\u8015\u5730\u50cf\u5143\u4e0e CLCD \u7684\u6797\u5730\u50cf\u5143\u5f97\u5230 {PROV_ZH[pr]}\u7701\u51c0\u53d8\u5316\u3002"; miss="\u8de8\u4ea7\u54c1\u4e0d\u53ef\u6bd4\u7c7b\u522b(CACD\u8015\u5730 vs CLCD\u6797\u5730)\u65e0\u6cd5\u76f4\u63a5\u76f8\u51cf"
        v,nops = OR.oracle_underspecified(miss)
        add("underspecified", prompt, v, {"type":"underspecified"}, nops, pr, {"kind":kind,"year":y}, underspec=True)

if __name__ == "__main__":
    import time
    t=time.time()
    ST.warm_cache()
    print(f"warm {time.time()-t:.1f}s", flush=True)
    import sys as _sys
    SIZE = _sys.argv[1] if len(_sys.argv)>1 else "300"
    if SIZE=="300":
        Q=dict(area=48,change=66,loss_rate=48,rank=45,trans=20,gov=44,us=31)  # ≈302
    else:
        Q=dict(area=40,change=40,loss_rate=30,rank=24,trans=16,gov=20,us=18)  # 188
    gen_area(Q["area"]); print(f"area done ({len(tasks)})",flush=True)
    gen_change(Q["change"]); print(f"change done ({len(tasks)})",flush=True)
    gen_loss_rate(Q["loss_rate"]); print(f"loss_rate done ({len(tasks)})",flush=True)
    gen_county_rank(Q["rank"]); print(f"county_rank done ({len(tasks)})",flush=True)
    gen_transition(Q["trans"]); print(f"transition done ({len(tasks)})",flush=True)
    gen_governance(Q["gov"]); print(f"governance done ({len(tasks)})",flush=True)
    gen_underspecified(Q["us"]); print(f"underspec done ({len(tasks)})",flush=True)
    with open(f"{OUT}/croplandbench.jsonl","w") as f:
        for t_ in tasks: f.write(json.dumps(t_,ensure_ascii=False)+"\n")
    # Statistics
    from collections import Counter
    print("TOTAL", len(tasks), dict(Counter(t_["task_type"] for t_ in tasks)))
    print("underspecified:", sum(t_["is_underspecified"] for t_ in tasks))
    print("WROTE", f"{OUT}/croplandbench.jsonl")
