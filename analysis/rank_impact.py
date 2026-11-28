"""Cross-product governance impact: county loss-rate ranking correlation + top-K overlap.
This quantifies how much product disagreement changes inspection-priority conclusions."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import json, itertools, sys
import numpy as np
from scipy.stats import spearmanr, kendalltau
OUT=CFG.OUT_DIR
prods=['CACDv1','CACDorig','CLCD']
cl={p:{r['GID_3']:(r['loss_rate_pct'],r['NAME_1'],r['NAME_3']) for r in json.load(open(f'{OUT}/county_loss_{p}.json'))} for p in prods}
common=set(cl['CACDv1'])
for p in prods: common&={g for g in cl[p] if cl[p][g][0] is not None}
common=sorted(common)
res={"n_common_counties":len(common),"pairwise_rank_corr":{},"topK_overlap":{}}
for a,b in itertools.combinations(prods,2):
    xa=[cl[a][g][0] for g in common]; xb=[cl[b][g][0] for g in common]
    rho,_=spearmanr(xa,xb); tau,_=kendalltau(xa,xb)
    res["pairwise_rank_corr"][f"{a}|{b}"]={"spearman":round(float(rho),4),"kendall":round(float(tau),4)}
def top(p,k): return set(sorted(common,key=lambda g:cl[p][g][0],reverse=True)[:k])
for k in [10,20,30,50]:
    res["topK_overlap"][f"top{k}"]={}
    for a,b in itertools.combinations(prods,2):
        res["topK_overlap"][f"top{k}"][f"{a}|{b}"]=len(top(a,k)&top(b,k))
    # 3-way intersection
    inter=top(prods[0],k)&top(prods[1],k)&top(prods[2],k)
    res["topK_overlap"][f"top{k}"]["all3"]=len(inter)
# per-province mean loss rate per product (for E3 table)
res["province_loss_rate_pct"]={}
for p in prods:
    res["province_loss_rate_pct"][p]={}
    for prov in ['Hainan','Guangdong','Jiangxi','Guangxi']:
        vals=[cl[p][g][0] for g in common if cl[p][g][1]==prov]
        if vals: res["province_loss_rate_pct"][p][prov]={"mean":round(float(np.mean(vals)),3),"median":round(float(np.median(vals)),3),"n":len(vals)}
json.dump(res,open(f"{OUT}/rank_impact.json","w"),indent=2,ensure_ascii=False)
print(json.dumps(res,ensure_ascii=False,indent=1))
