"""Build e4_cases_nolabel.json: restore every node's params to the clean template and strip bracketed note suffixes.
Outputs (numbers) are kept exactly as injected. Clean cases are kept verbatim."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import json, re, copy
BASE=CFG.EVAL_DIR + "/results"
cases=json.load(open(f"{BASE}/e4_cases.json"))
NOTE={"n1_load_t0":"\u8f7d\u5165\u671f\u521d\u6805\u683c","n2_load_t1":"\u8f7d\u5165\u671f\u672b\u6805\u683c","n3_valid":"\u4e24\u671f\u6709\u6548\u89c2\u6d4b\u8303\u56f4\u6c42\u4ea4",
      "n4_change":"\u53d8\u5316\u8bc6\u522b","n5_aggregate":"\u9762\u79ef\u805a\u5408","n6_loss_rate":"\u9000\u51fa\u7387=loss/base"}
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
