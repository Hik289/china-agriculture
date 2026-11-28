"""Blind frozen test set (blind_frozen.jsonl). Built AFTER freezing methods/diagnose/scorer/spatial_tools.
Same prompt templates / oracle / scoring as bench/build_bench.py, but ONLY unseen periods/combos:
  periods never used in any prior set: (2000,2020), (1990,2021), (2000,2021), (2010,2021)
  (prior sets used 1990-2000, 2000-2010, 2010-2020, 1990-2010, 1990-2020, 2020-2021)
Any candidate whose (task_type, params) signature or params signature or semantic_key appears in
croplandbench / _188 / _e7 / snapshot copy is dropped (hard exclusion), then a post-hoc audit re-checks.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, hashlib, random
import spatial_tools as ST
import oracle as OR

BASE = CFG.DATA_DIR
OUT = f"{BASE}/bench/blind_frozen.jsonl"
PROV_ZH = {"Hainan":"\u6d77\u5357","Guangdong":"\u5e7f\u4e1c","Jiangxi":"\u6c5f\u897f","Guangxi":"\u5e7f\u897f"}
PRODS = ["CACDv1","CACDorig","CLCD"]
PNAME = {"CACDv1":"CACD-v1","CACDorig":"CACD \u539f\u7248","CLCD":"CLCD"}
YEARS = [1990,2000,2010,2020,2021]
NEW_PERIODS = [(2000,2020),(1990,2021),(2000,2021),(2010,2021)]
rng = random.Random(20261127)

PRIOR = [f"{BASE}/bench/croplandbench.jsonl", f"{BASE}/bench/croplandbench_188.jsonl",
         f"{BASE}/bench/croplandbench_e7.jsonl", f"{BASE}/bench/croplandbench_snapshot.jsonl"]
used_tp, used_p, used_sk = set(), set(), set()
PRIOR = [fp for fp in PRIOR if os.path.exists(fp) or print(f"[warn] prior set not found, skipped: {os.path.relpath(fp, BASE)}")]
for fp in PRIOR:
    for l in open(fp):
        t = json.loads(l)
        ps = json.dumps(t["params"], sort_keys=True, ensure_ascii=False)
        used_tp.add((t["task_type"], ps)); used_p.add(ps); used_sk.add(t["semantic_key"])

def skey(*parts): return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]
tasks = []; dropped = 0
def fresh(task_type, province, params):
    ps = json.dumps(params, sort_keys=True, ensure_ascii=False)
    sk = skey(task_type, province, ps)
    return (task_type, ps) not in used_tp and ps not in used_p and sk not in used_sk
def add(task_type, prompt, ref, scoring, n_ops, province, params, underspec=False):
    tasks.append({"id": f"blind_{task_type}_{len(tasks):04d}", "task_type": task_type, "prompt": prompt,
        "reference": ref, "scoring": scoring, "required_operators": n_ops, "province": province,
        "params": params, "is_underspecified": underspec,
        "semantic_key": skey(task_type, province, json.dumps(params, sort_keys=True, ensure_ascii=False))})

def pick(combos, n, mk_params, prov_of):
    global dropped
    rng.shuffle(combos); out = []
    for c in combos:
        if len(out) >= n: break
        if fresh(c[0], prov_of(c), mk_params(c)): out.append(c)
        else: dropped += 1
    return out

# 1. area: only leftover (product,year,province) combos
def gen_area(n):
    combos = [("area",p,y,pr) for p in PRODS for y in YEARS for pr in PROV_ZH]
    for _,p,y,pr in pick(combos, n, lambda c: {"product":c[1],"year":c[2],"region":c[3]}, lambda c: c[3]):
        v,_ = OR.oracle_area(p,y,pr)
        add("area", f"\u8bf7\u8ba1\u7b97 {PNAME[p]} \u4ea7\u54c1\u5728 {y} \u5e74{PROV_ZH[pr]}\u7701\u7684\u8015\u5730\u9762\u79ef(km²)\u3002", v,
            {"type":"numeric","tol_rel":0.02}, 1, pr, {"product":p,"year":y,"region":pr})

def gen_change(n):
    combos = [("change",p,t0,t1,pr,w) for p in PRODS for (t0,t1) in NEW_PERIODS for pr in PROV_ZH for w in ["loss","gain","net"]]
    for _,p,t0,t1,pr,w in pick(combos, n, lambda c: {"product":c[1],"t0":c[2],"t1":c[3],"region":c[4],"which":c[5]}, lambda c: c[4]):
        v,nops = OR.oracle_change(p,t0,t1,pr,w)
        wz = {"loss":"\u8015\u5730\u9000\u51fa(gross loss)","gain":"\u8015\u5730\u65b0\u589e(gross gain)","net":"\u51c0\u53d8\u5316(net change)"}[w]
        add("change", f"\u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u7684{wz}\u9762\u79ef(km²)\u3002",
            {"value":v["value"],"unit":"km2"}, {"type":"numeric","tol_rel":0.02}, nops, pr,
            {"product":p,"t0":t0,"t1":t1,"region":pr,"which":w})

def gen_loss_rate(n):
    combos = [("loss_rate",p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in NEW_PERIODS]
    for _,p,pr,t0,t1 in pick(combos, n, lambda c: {"product":c[1],"t0":c[3],"t1":c[4],"region":c[2]}, lambda c: c[2]):
        v,nops = OR.oracle_loss_rate(p,t0,t1,pr)
        add("loss_rate", f"\u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u7684\u8015\u5730\u9000\u51fa\u7387(%, =gross loss/\u671f\u521d\u8015\u5730\u9762\u79ef)\u3002",
            {"value":v["value"],"unit":"pct"}, {"type":"numeric","tol_rel":0.03}, nops, pr, {"product":p,"t0":t0,"t1":t1,"region":pr})

def gen_rank(n):
    combos = [("region_dist",p,pr,k,t0,t1) for p in PRODS for pr in PROV_ZH for k in [3,5] for (t0,t1) in NEW_PERIODS]
    for _,p,pr,k,t0,t1 in pick(combos, n, lambda c: {"product":c[1],"t0":c[4],"t1":c[5],"province":c[2],"top_k":c[3]}, lambda c: c[2]):
        v,nops = OR.oracle_county_rank(p,t0,t1,pr,k)
        add("region_dist", f"\u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u627e\u51fa {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u8015\u5730\u9000\u51fa\u7387\u6700\u9ad8\u7684 {k} \u4e2a\u53bf(\u6309\u9000\u51fa\u7387\u964d\u5e8f\u5217\u51fa\u53bf\u540d)\u3002",
            {"value":v["value"]}, {"type":"ranking","k":k}, nops, pr, {"product":p,"t0":t0,"t1":t1,"province":pr,"top_k":k})

def gen_transition(n):
    combos = [("transition",pr,t0,t1) for pr in PROV_ZH for (t0,t1) in NEW_PERIODS]
    for _,pr,t0,t1 in pick(combos, n, lambda c: {"t0":c[2],"t1":c[3],"province":c[1]}, lambda c: c[1]):
        v,nops = OR.oracle_transition(t0,t1,pr)
        add("transition", f"\u8bf7\u7528 CLCD \u4ea7\u54c1\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u8015\u5730\u8f6c\u4e3a\u5efa\u8bbe\u7528\u5730(\u4e0d\u900f\u6c34\u9762)\u7684\u9762\u79ef(km²)\u3002",
            {"value":v["value"],"unit":"km2"}, {"type":"numeric","tol_rel":0.05}, nops, pr, {"t0":t0,"t1":t1,"province":pr})

def gen_governance(n):
    combos = [("governance",p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in NEW_PERIODS]
    for _,p,pr,t0,t1 in pick(combos, n, lambda c: {"province":c[2],"t0":c[3],"t1":c[4],"product":c[1]}, lambda c: c[2]):
        rk,_ = OR.oracle_county_rank(p,t0,t1,pr,3); lr,_ = OR.oracle_loss_rate(p,t0,t1,pr)
        ref = {"top_counties":rk["value"],"loss_rate_cacdv1":lr["value"],"note":"\u9700\u6307\u51fa\u4e09\u4ea7\u54c1\u53ef\u80fd\u5206\u6b67; \u9ad8\u9000\u51fa\u53bf\u4f18\u5148\u6838\u67e5"}
        prompt = (f"\u4f5c\u4e3a\u8015\u5730\u4fdd\u62a4\u5206\u6790: \u8bf7\u7528 {PNAME[p]} \u4ea7\u54c1\u5206\u6790 {PROV_ZH[pr]}\u7701 {t0}-{t1} \u5e74\u8015\u5730\u9000\u51fa, "
                  f"\u7ed9\u51fa(1)\u9000\u51fa\u7387\u6700\u9ad8\u76843\u4e2a\u53bf\u4f5c\u4e3a\u4f18\u5148\u6838\u67e5\u533a, (2)\u8be5\u7701\u6574\u4f53\u9000\u51fa\u7387, "
                  f"(3)\u8bf4\u660e\u662f\u5426\u9700\u8981\u591a\u4ea7\u54c1\u4ea4\u53c9\u9a8c\u8bc1(\u56e0\u4e3a\u4e0d\u540c\u4ea7\u54c1\u5bf9\u9000\u51fa\u4f4d\u7f6e\u53ef\u80fd\u5206\u6b67)\u3002")
        add("governance", prompt, ref, {"type":"governance","required":["top_counties","loss_rate","multiproduct_note"],"k":3},
            6, pr, {"province":pr,"t0":t0,"t1":t1,"product":p})

def gen_underspecified():
    # only year 2021 is new; province included in params to keep per-province items distinct
    for pr in PROV_ZH:
        for kind in ["no_product","no_year"]:
            y = 2021; params = {"kind":kind,"year":y,"province":pr}
            if not fresh("underspecified", pr, params): continue
            if kind=="no_product":
                prompt=f"\u8bf7\u8ba1\u7b97 {PROV_ZH[pr]}\u7701 {y} \u5e74\u7684\u8015\u5730\u9762\u79ef(km²)\u3002"; miss="\u672a\u6307\u5b9a\u4f7f\u7528\u54ea\u4e2a\u4ea7\u54c1(CACD-v1/CACD\u539f\u7248/CLCD \u7ed3\u679c\u5dee\u5f02\u5f88\u5927)"
            else:
                prompt=f"\u8bf7\u7528 CACD-v1 \u8ba1\u7b97 {PROV_ZH[pr]}\u7701\u4ece {y} \u5e74\u8d77\u7684\u8015\u5730\u9000\u51fa\u9762\u79ef\u3002"; miss="\u672a\u6307\u5b9a\u7ec8\u6b62\u5e74\u4efd(\u53ea\u6709\u8d77\u59cb\u5e74, \u65e0\u6cd5\u786e\u5b9a\u65f6\u95f4\u8de8\u5ea6)"
            v,nops = OR.oracle_underspecified(miss)
            add("underspecified", prompt, v, {"type":"underspecified"}, nops, pr, params, underspec=True)

if __name__ == "__main__":
    print("warm", ST.warm_cache(), flush=True)
    gen_area(10); print("area", len(tasks), flush=True)
    gen_change(44); print("change", len(tasks), flush=True)
    gen_loss_rate(25); print("loss_rate", len(tasks), flush=True)
    gen_rank(25); print("rank", len(tasks), flush=True)
    gen_transition(16); print("transition", len(tasks), flush=True)
    gen_governance(28); print("gov", len(tasks), flush=True)
    gen_underspecified(); print("us", len(tasks), flush=True)
    with open(OUT, "w") as f:
        for t in tasks: f.write(json.dumps(t, ensure_ascii=False) + "\n")
    from collections import Counter
    print("TOTAL", len(tasks), dict(Counter(t["task_type"] for t in tasks)), "dropped_as_used", dropped)
    # ---- post-hoc leak audit ----
    sk_hit = sum(1 for t in tasks if t["semantic_key"] in used_sk)
    tp_hit = sum(1 for t in tasks if (t["task_type"], json.dumps(t["params"],sort_keys=True,ensure_ascii=False)) in used_tp)
    p_hit = sum(1 for t in tasks if json.dumps(t["params"],sort_keys=True,ensure_ascii=False) in used_p)
    prompt_used = set()
    for fp in PRIOR:
        for l in open(fp): prompt_used.add(json.loads(l)["prompt"])
    pr_hit = sum(1 for t in tasks if t["prompt"] in prompt_used)
    internal_dup = len(tasks) - len(set(t["semantic_key"] for t in tasks))
    audit = {"n":len(tasks),"semantic_key_overlap":sk_hit,"tasktype_params_overlap":tp_hit,"params_overlap":p_hit,
             "exact_prompt_overlap":pr_hit,"internal_dup_semantic_key":internal_dup,
             "prior_sets":[os.path.relpath(x, BASE) for x in PRIOR],"prior_sizes":{"used_tp":len(used_tp),"used_p":len(used_p),"used_sk":len(used_sk)}}
    json.dump(audit, open(f"{BASE}/bench/blind_frozen_leak_audit.json","w"), indent=2, ensure_ascii=False)
    print("AUDIT", json.dumps(audit, ensure_ascii=False))
    print("BLIND_BUILD_DONE", flush=True)
