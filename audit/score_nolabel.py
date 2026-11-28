"""Score nolabel results with the exact metric definitions of run_e4_par.score() (invalid excluded),
plus invalid counts, error counts, and side-by-side with labeled results."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import json, os, sys
from collections import defaultdict, Counter
B=CFG.EVAL_DIR
M=["geospatial_agent","independent_recompute","validator_router","direct_recompute_program","diagnosis_no_upstream","generic_reflection"]
ETS=["spatial_ref_unit","raster_align","time_range","category_meaning","valid_range","numeric_consistency","spatial_aggregation","result_interpretation"]
def load(fp):
    d={}
    for l in open(fp):
        r=json.loads(l); d[r["case_id"]]=r
    return d
def score(d):
    allr=list(d.values()); inv=sum(1 for r in allr if r.get("status")=="invalid_environment")
    errs=sum(1 for r in allr if r.get("pred_anomaly") is None and r.get("status")!="invalid_environment")
    rows=[r for r in allr if r.get("status")!="invalid_environment"]
    an=[r for r in rows if r["kind"]=="anomaly"]; no=[r for r in rows if r["kind"]=="normal"]
    tp=sum(r["pred_anomaly"]==True for r in an); fn=len(an)-tp
    fp=sum(r["pred_anomaly"]==True for r in no); tn=len(no)-fp
    rec=tp/(tp+fn) if an else None; pre=tp/(tp+fp) if tp+fp else None
    f1=2*pre*rec/(pre+rec) if pre and rec else None
    loc=sum(1 for r in an if r["pred_anomaly"]==True and r["pred_source"]==r["gt_source"])
    bt={}
    pred_dist={}
    for et in ETS:
        a=[r for r in an if r["error_type"]==et]; det=[r for r in a if r["pred_anomaly"]==True]
        l=sum(1 for r in det if r["pred_source"]==r["gt_source"])
        bt[et]=(l,len(det),len(a))
        pred_dist[et]=dict(Counter(r["pred_source"] for r in det))
    return dict(n=len(allr),invalid=inv,parse_or_exc_none=errs,recall=rec,precision=pre,f1=f1,clean_fa=fp/(fp+tn) if no else None,
                loc=loc,tp=tp,loc_acc=loc/tp if tp else None,by=bt,pred_dist=pred_dist)
out={}
for m in M:
    o={}
    for tag,fp in [("label",f"{B}/results/e4_{m}.jsonl"),("nolabel",f"{B}/results_nolabel/e4_{m}.jsonl")]:
        if os.path.exists(fp): o[tag]=score(load(fp))
    out[m]=o
json.dump(out,open(f"{B}/results_nolabel/e4_nolabel_summary.json","w"),indent=1,ensure_ascii=False)
f=lambda x:"-" if x is None else f"{x:.3f}"
print("method | ver | n | invalid | none | P | R | F1 | cleanFA | loc_acc (loc/tp)")
for m,o in out.items():
    for t,s in o.items():
        print(f"{m} | {t} | {s['n']} | {s['invalid']} | {s['parse_or_exc_none']} | {f(s['precision'])} | {f(s['recall'])} | {f(s['f1'])} | {f(s['clean_fa'])} | {f(s['loc_acc'])} ({s['loc']}/{s['tp']})")
print()
for m,o in out.items():
    for t,s in o.items():
        print(m,t," ".join(f"{et[:10]}={s['by'][et][0]}/{s['by'][et][1]}" for et in ETS))
print()
for m,o in out.items():
    if "nolabel" in o: print(m,"PRED_DIST",json.dumps(o["nolabel"]["pred_dist"],ensure_ascii=False))
