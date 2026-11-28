"""Build e4_cases_nolabel.json: restore every node's params to the clean template and strip bracketed note suffixes.
Outputs (numbers) are kept exactly as injected. Clean cases are kept verbatim."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import json, re, copy
BASE=CFG.EVAL_DIR + "/results"
cases=json.load(open(f"{BASE}/e4_cases.json"))
NOTE={"n1_load_t0":"载入期初栅格","n2_load_t1":"载入期末栅格","n3_valid":"两期有效观测范围求交",
      "n4_change":"变化识别","n5_aggregate":"面积聚合","n6_loss_rate":"退出率=loss/base"}
def clean_params(c,nid):
    p=c["product"]
    return {"n1_load_t0":{"product":p,"year":c["t0"],"region":c["province"]},
            "n2_load_t1":{"product":p,"year":c["t1"],"region":c["province"]},
            "n3_valid":{"mode":"intersect_t0_t1"},"n4_change":{},
            "n5_aggregate":{"unit":"km2","area_method":"lat_integral" if p!="CLCD" else "equal_area"},
            "n6_loss_rate":{}}[nid]
out=[]; changed=0; diffs={}
for c in cases:
    if c["kind"]=="normal":
        # sanity: clean cases must already equal the template
        for n in c["chain"]:
            assert n["params"]==clean_params(c,n["id"]), (c["case_id"],n["id"])
            assert n["note"]==NOTE[n["id"]], (c["case_id"],n["id"])
        out.append(c); continue
    d=copy.deepcopy(c)
    for n in d["chain"]:
        cp=clean_params(d,n["id"]); nn=re.sub(r"\s*\[[^\]]*\]\s*$","",n["note"])
        if n["params"]!=cp or n["note"]!=nn:
            changed+=1; diffs.setdefault(c["error_type"],set()).add(n["id"])
        n["params"]=cp; n["note"]=nn
        assert nn==NOTE[n["id"]], (c["case_id"],nn)
    out.append(d)
json.dump(out,open(f"{BASE}/e4_cases_nolabel.json","w"),ensure_ascii=False,indent=1)
print("n_cases",len(out),"nodes_modified",changed)
for k,v in sorted(diffs.items()): print(" ",k,sorted(v))
# also verify outputs/final_result unchanged
for a,b in zip(cases,out):
    assert a["case_id"]==b["case_id"] and a["final_result"]==b["final_result"]
    for x,y in zip(a["chain"],b["chain"]): assert x.get("output")==y.get("output")
print("outputs & final_result identical: OK")
