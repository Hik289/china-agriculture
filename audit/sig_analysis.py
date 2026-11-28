"""Numeric-trace / identifiability analysis on e4_cases_nolabel.json (no LLM).
For each anomaly: ratios of each observable node output to the independent tool recompute (gt for the declared product/t0/t1/prov),
internal-consistency checks, and for n4-conflict cases a tool hypothesis search over alternative year pairs (tests whether n1/n2
wrong-year can explain the numbers exactly)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import sys, json
import spatial_tools as ST
from spatial_tools import ToolRegistry, call_tool
from collections import defaultdict
ST.warm_cache()
cases=json.load(open(f"{CFG.DATA_DIR}/eval/results/e4_cases_nolabel.json"))
reg=ToolRegistry(10**12)
YEARS=[1990,2000,2010,2020]
def ch(p,t0,t1,prov):
    try: return call_tool(reg,"change",product=p,t0=t0,t1=t1,region=prov)
    except Exception as e: return None
def r(a,b): return None if (a is None or b in (None,0)) else round(a/b,4)
rows=[]
for c in cases:
    gt=ch(c["product"],c["t0"],c["t1"],c["province"])
    o={n["id"]:n.get("output",{}) for n in c["chain"]}
    L=o["n4_change"].get("gross_loss_km2"); G=o["n4_change"].get("gross_gain_km2"); B=o["n5_aggregate"].get("base_area_km2")
    R6=o["n6_loss_rate"].get("loss_rate_pct"); RF=c["final_result"].get("loss_rate_pct"); LF=c["final_result"].get("gross_loss_km2")
    row={"case_id":c["case_id"],"kind":c["kind"],"et":c["error_type"],
         "loss_r":r(L,gt["gross_loss_km2"]),"gain_r":r(G,gt["gross_gain_km2"]),"base_r":r(B,gt["base_area_km2"]),
         "n6_r":r(R6,gt["loss_rate_pct"]),"final_r":r(RF,gt["loss_rate_pct"]),
         "n6_eq_final": (R6 is not None and RF is not None and abs(R6-RF)<=max(1e-3,0.005*abs(RF))),
         "n6_eq_n4_over_n5": (R6 is not None and abs(R6-L/B*100)<=max(1e-3,0.005*abs(R6))),
         "final_eq_n4_over_n5": (RF is not None and abs(RF-L/B*100)<=max(1e-3,0.005*abs(RF))),
         "finalloss_eq_n4": (LF is not None and abs(LF-L)<=0.01*max(abs(L),1)),
         "interp_field": "interpretation_error" in c["final_result"]}
    # hypothesis search: which alternative (t0',t1') reproduce n4 (loss&gain within 0.5%)?
    if c["kind"]=="anomaly" and row["loss_r"] is not None and abs(row["loss_r"]-1)>0.05:
        m=[]
        for a in YEARS:
            for b in YEARS:
                if a==b or (a,b)==(c["t0"],c["t1"]): continue
                h=ch(c["product"],a,b,c["province"])
                if h and abs(h["gross_loss_km2"]-L)<=0.005*max(L,1) and abs(h["gross_gain_km2"]-G)<=0.005*max(G,1): m.append((a,b))
        row["year_matches"]=m
        row["year_match_src"]=sorted(set(("n2_load_t1" if a==c["t0"] else "n1_load_t0" if b==c["t1"] else "both") for a,b in m))
    rows.append(row)
json.dump(rows,open(f"{CFG.DATA_DIR}/eval/results_nolabel/signatures.json","w"),ensure_ascii=False,indent=1)
# summarize
agg=defaultdict(list)
for x in rows: agg[x["et"] or "CLEAN"].append(x)
def rng_(v):
    v=[a for a in v if a is not None]
    return f"[{min(v):.4g},{max(v):.4g}]" if v else "-"
for et,v in agg.items():
    print(f"== {et} n={len(v)}")
    for k in ["loss_r","gain_r","base_r","n6_r","final_r"]: print(f"   {k:8s} {rng_([x[k] for x in v])}")
    for k in ["n6_eq_final","n6_eq_n4_over_n5","final_eq_n4_over_n5","finalloss_eq_n4","interp_field"]:
        print(f"   {k:20s} {sum(1 for x in v if x[k])}/{len(v)}")
    if any("year_matches" in x for x in v):
        ym=[x for x in v if "year_matches" in x]
        print(f"   year-search done {len(ym)}: unique-match {sum(1 for x in ym if len(x['year_matches'])==1)}, any-match {sum(1 for x in ym if x['year_matches'])}, srcs {defaultdict(int,{s:sum(1 for x in ym if s in x['year_match_src']) for s in ['n1_load_t0','n2_load_t1','both']})}")
print("SIG_DONE")
