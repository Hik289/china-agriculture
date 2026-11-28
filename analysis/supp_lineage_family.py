"""Lineage-aware family comparison: CACD family (CACDv1 + CACDorig) vs CLCD on 296 common counties.
(a) representative = CACDv1 ; (b) family = mean of the two CACD versions' county loss rate.
Also (a') representative = CACDorig for completeness. HH IoU pulled from out/supp_lisa_fdr.json.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import json, itertools
import numpy as np
from scipy.stats import spearmanr, kendalltau
OUT=CFG.OUT_DIR
prods=['CACDv1','CACDorig','CLCD']
cl={p:{r['GID_3']:(r['loss_rate_pct'],r['NAME_1'],r['NAME_3']) for r in json.load(open(f'{OUT}/county_loss_{p}.json'))} for p in prods}
common=set(cl['CACDv1'])
for p in prods: common&={g for g in cl[p] if cl[p][g][0] is not None}
common=sorted(common)
V={p:np.array([cl[p][g][0] for g in common]) for p in prods}
V['CACDfam_mean']=(V['CACDv1']+V['CACDorig'])/2
# rank-mean variant (robust to level offset between versions)
from scipy.stats import rankdata
V['CACDfam_rankmean']=(rankdata(V['CACDv1'])+rankdata(V['CACDorig']))/2
def top(v,k): return set(np.argsort(-v,kind='stable')[:k])
def cmp(a,b):
    rho,pr=spearmanr(V[a],V[b]); tau,pt=kendalltau(V[a],V[b])
    r={"spearman":round(float(rho),4),"spearman_p":float(pr),"kendall":round(float(tau),4),"kendall_p":float(pt),"topK_overlap":{}}
    for k in [10,20,30,50]: r["topK_overlap"][f"top{k}"]=len(top(V[a],k)&top(V[b],k))
    # bootstrap 95% CI for spearman
    rng=np.random.default_rng(42); bs=[]
    n=len(common)
    for _ in range(2000):
        i=rng.integers(0,n,n); bs.append(spearmanr(V[a][i],V[b][i])[0])
    r["spearman_boot95"]=[round(float(np.percentile(bs,2.5)),4),round(float(np.percentile(bs,97.5)),4)]
    return r
res={"n_common_counties":len(common),"family_vs_CLCD":{
      "(a)rep=CACDv1":cmp('CACDv1','CLCD'),
      "(a')rep=CACDorig":cmp('CACDorig','CLCD'),
      "(b)family_mean_lossrate":cmp('CACDfam_mean','CLCD'),
      "(b')family_rankmean":cmp('CACDfam_rankmean','CLCD')},
     "within_family":cmp('CACDv1','CACDorig')}
# random-expectation of top-K overlap among 296: k^2/296
res["random_expected_topK_overlap"]={f"top{k}":round(k*k/len(common),2) for k in [10,20,30,50]}
# top10 lists
names=lambda idxs:[f"{cl['CLCD'][common[i]][2]}({cl['CLCD'][common[i]][1]})" for i in sorted(idxs)]
res["top10_lists"]={k:names(top(V[k],10)) for k in ['CACDv1','CACDorig','CACDfam_mean','CLCD']}
res["top10_family_CLCD_shared"]=names(top(V['CACDfam_mean'],10)&top(V['CLCD'],10))
res["original_three_product"]=json.load(open(f"{OUT}/rank_impact.json"))["pairwise_rank_corr"]
res["original_three_product_topK"]=json.load(open(f"{OUT}/rank_impact.json"))["topK_overlap"]
try:
    L=json.load(open(f"{OUT}/supp_lisa_fdr.json"))
    res["family_HH_IoU"]={k:L["criteria"][k].get("family") for k in ["uncorrected_p_sim<0.05","BH_FDR_q<0.05_p_sim","Bonferroni_p_sim<0.05/n","BH_FDR_q<0.05_p_zsim","Bonferroni_p_zsim<0.05/n"]}
    res["family_HH_IoU_original_threeprod_reference"]={k:{"pairwise":L["criteria"][k]["pairwise_HH_IoU"],"threeway":L["criteria"][k]["threeway"]} for k in L["criteria"]}
except FileNotFoundError:
    res["family_HH_IoU"]="pending"
json.dump(res,open(f"{OUT}/supp_lineage_family.json","w"),indent=2,ensure_ascii=False)
print(json.dumps(res,indent=1,ensure_ascii=False))
