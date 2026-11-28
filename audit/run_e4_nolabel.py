"""E4 no-label runner. Same per-case logic/row schema as eval/run_e4_par.py and eval/run_program.py (e4),
but input cases and output dir are given explicitly; frozen files are only imported.
Usage: python run_e4_nolabel.py <methods_comma> <workers> <cases_json> <out_dir> [--only-invalid]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import spatial_tools as ST
from diagnose import DIAG_METHODS
try:
    from diagnose_program import PROGRAM_METHODS   # deterministic program baselines (not shipped)
except ImportError:
    PROGRAM_METHODS = {}
BACKEND = os.environ.get("EVAL_BACKEND") or "claude"
MODEL = os.environ.get("EVAL_MODEL") or ("claude-sonnet-4-6" if BACKEND == "claude" else None)
if len(sys.argv) < 5:
    sys.exit(__doc__)
methods=sys.argv[1].split(","); workers=int(sys.argv[2]); cpath=sys.argv[3]; RES=sys.argv[4]
os.makedirs(RES,exist_ok=True)
_locks={}; _g=threading.Lock()
def _fl(m):
    with _g:
        if m not in _locks: _locks[m]=threading.Lock()
        return _locks[m]
def done_ids(fp):
    if not os.path.exists(fp): return set()
    s=set()
    for l in open(fp):
        try:
            r=json.loads(l)
            if r.get("status")!="invalid_environment": s.add(r["case_id"])
        except: pass
    return s
def work(m,c,ag):
    d=ag.diagnose(c)
    row={"case_id":c["case_id"],"kind":c["kind"],"error_type":c["error_type"],"gt_source":c["error_source_node_id"],
         "method":m,"pred_anomaly":d.get("is_anomaly"),"pred_source":d.get("error_source_node_id"),
         "status":d.get("status","ok"),"time":d.get("time",0)}
    if d.get("err"): row["err"]=d["err"]
    with _fl(m):
        with open(f"{RES}/e4_{m}.jsonl","a") as f: f.write(json.dumps(row,ensure_ascii=False)+"\n"); f.flush()
if __name__=="__main__":
    print("warm",ST.warm_cache(),flush=True)
    cases=json.load(open(cpath))
    ALL={**DIAG_METHODS,**PROGRAM_METHODS}
    agents={m:(ALL[m](name=m,backend=BACKEND,model=MODEL) if m in DIAG_METHODS else ALL[m](None,None)) for m in methods}
    units=[]
    for m in methods:
        dn=done_ids(f"{RES}/e4_{m}.jsonl")
        units+=[(m,c) for c in cases if c["case_id"] not in dn]
    print(f"cases={len(cases)} methods={methods} pending={len(units)} model={MODEL}",flush=True)
    t0=time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs=[ex.submit(work,m,c,agents[m]) for m,c in units]
        for i,fu in enumerate(as_completed(futs)):
            fu.result()
            if (i+1)%50==0: print(f"  [{i+1}/{len(units)}] {time.time()-t0:.0f}s",flush=True)
    print("E4_NOLABEL_DONE",flush=True)
