"""Run the original label-reading rule (e4_label_leak_check.py, verbatim logic) on both files,
plus a stricter residual scan: any param deviating from template, any bracket in note, any extra key in final_result."""
import json, re, sys
from collections import defaultdict
NORMAL_PARAMS={"n3_valid":{"mode":"intersect_t0_t1"},"n4_change":{},"n6_loss_rate":{}}
def rule(c):
    for n in c["chain"]:
        if re.search(r"\[.*\]", n.get("note","")): return n["id"]
    for n in c["chain"]:
        p=n.get("params",{})
        if n["id"]=="n5_aggregate" and (p.get("unit")!="km2" or p.get("area_method") not in ("lat_integral","equal_area") or "denominator" in p): return n["id"]
        if n["id"] in NORMAL_PARAMS and p!=NORMAL_PARAMS[n["id"]]: return n["id"]
        if n["id"] in ("n1_load_t0","n2_load_t1") and ("origin_offset_px" in p or "crop_values" in p): return n["id"]
    return None
def strict(c):
    hits=[]
    for n in c["chain"]:
        if "[" in n.get("note","") or "]" in n.get("note",""): hits.append(("note",n["id"]))
        if n["id"]=="n1_load_t0" and n["params"].get("year")!=c["t0"]: hits.append(("year",n["id"]))
        if n["id"]=="n2_load_t1" and n["params"].get("year")!=c["t1"]: hits.append(("year",n["id"]))
        for k in n["params"]:
            if k not in ("product","year","region","mode","unit","area_method"): hits.append(("extra_param:"+k,n["id"]))
    extra=set(c["final_result"])-{"loss_rate_pct","gross_loss_km2"}
    if extra: hits.append(("final_result_extra:"+",".join(sorted(extra)),"final"))
    return hits
for f in sys.argv[1:]:
    cases=json.load(open(f))
    an=[c for c in cases if c.get("error_type")]
    hit=defaultdict(lambda:[0,0]); tot=[0,0]
    for c in an:
        ok = rule(c)==c.get("error_source_node_id")
        hit[c["error_type"]][0]+=ok; hit[c["error_type"]][1]+=1; tot[0]+=ok; tot[1]+=1
    print(f"== {f}")
    print(f"label-rule loc_acc = {tot[0]}/{tot[1]} = {tot[0]/tot[1]:.3f}")
    for k,v in sorted(hit.items()): print(f"  {k:24s} {v[0]}/{v[1]}")
    cl=[c for c in cases if not c.get("error_type")]
    print(f"label-rule false alarms on clean: {sum(1 for c in cl if rule(c) is not None)}/{len(cl)}")
    sh=defaultdict(int)
    for c in cases:
        for h in strict(c): sh[(c.get("error_type"),h[0])]+=1
    print("strict residual scan:",dict(sh) if sh else "none")
