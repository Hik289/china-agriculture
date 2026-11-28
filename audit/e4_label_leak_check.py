"""Trivial label-reading rule on e4_cases.json: if a node note carries a bracketed suffix or a node's params
deviate from the clean template, predict that node as the error source. No LLM, no tools.
A high localisation accuracy here shows that the labelled E4 cases leak the injected-error label."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import json, re, sys
from collections import defaultdict
cases=json.load(open(sys.argv[1] if len(sys.argv) > 1 else f"{CFG.EVAL_DIR}/results/e4_cases.json"))
cases=cases if isinstance(cases,list) else cases.get("cases",cases)
NORMAL_PARAMS={"n3_valid":{"mode":"intersect_t0_t1"},"n4_change":{},"n6_loss_rate":{}}
def rule(c):
    # trivial rule: the node whose note has a bracketed suffix, or whose params deviate from the clean template
    for n in c["chain"]:
        if re.search(r"\[.*\]", n.get("note","")): return n["id"]
    for n in c["chain"]:
        p=n.get("params",{})
        if n["id"]=="n5_aggregate" and (p.get("unit")!="km2" or p.get("area_method") not in ("lat_integral","equal_area") or "denominator" in p): return n["id"]
        if n["id"] in NORMAL_PARAMS and p!=NORMAL_PARAMS[n["id"]]: return n["id"]
        if n["id"] in ("n1_load_t0","n2_load_t1") and ("origin_offset_px" in p or "crop_values" in p): return n["id"]
    return None
an=[c for c in cases if c.get("error_type")]
hit=defaultdict(lambda:[0,0]); tot=[0,0]
for c in an:
    ok = rule(c)==c.get("error_source_node_id")
    hit[c["error_type"]][0]+=ok; hit[c["error_type"]][1]+=1; tot[0]+=ok; tot[1]+=1
print(f"trivial label-reading rule loc_acc = {tot[0]}/{tot[1]} = {tot[0]/tot[1]:.3f}")
for k,v in sorted(hit.items()): print(f"  {k:24s} {v[0]}/{v[1]} = {v[0]/v[1]:.3f}")
cl=[c for c in cases if not c.get("error_type")]
fa=sum(1 for c in cl if rule(c) is not None)
print(f"false alarms on clean cases: {fa}/{len(cl)}")
