"""Blind frozen test harness (does NOT modify the frozen files agents/methods.py, agents/diagnose.py,
eval/scorer.py, infra/spatial_tools.py; md5s are asserted at start).

Usage: python run_blind.py <tag> <methods_comma> <tasks_file> <workers> [--only-invalid]
  results -> eval/results_blind/<tag>_<method>.jsonl  (one row per task, resume skips valid rows)

Condition geo_noparams (pre-registered option (b)) is implemented by a RUNTIME MONKEYPATCH of the
methods module, applied ONLY inside a process whose method list is exactly ["geo_noparams"]
(so it can never leak into the geospatial_agent condition, which always runs in a separate process):

    import methods as M
    M._independent_recompute = lambda task, reg: None          # repair layer gets no params-based recompute
    M._repair_governance     = lambda cur, gt: (cur, [])       # no fixed "多产品分歧" text injected
    class GeoNoParams(M.GeoSpatialAgent): name = "geo_noparams"  # otherwise identical to geo

GeoSpatialAgent.solve looks both functions up as module globals at call time, so the patch takes effect.
Because gt is always None, the repair branch is never entered; the _repair_governance patch is a
belt-and-braces guard. Everything else (prompt, GEO_GRAPH_INSTR, prompt-text-only underspecified
detection/handling, tool loop, budgets, model) is unchanged.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, threading, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
BASE = CFG.DATA_DIR

# Integrity guard. The original (pre-release) frozen md5s were: methods.py 9076517631ea1d4cf77c5a0a5a8c88ee,
# scorer.py 139923b131a0dbe729c1cc038ce78f0e, spatial_tools.py 1a3147b315482ea9418f7e8890e68009,
# diagnose.py 0bc570c13fe0ba57c800b172171a4f2f. The release copies differ ONLY by path/config plumbing,
# removed interpreter lines and (methods.py) the audit header; the md5s below are of the released files.
FROZEN = {"agents/methods.py": "2e3115602f59b08ae262319f866c5706",
          "../audit/diagnose.py": "f204d72cc99a148a9a1c200f2925cf1f",
          "eval/scorer.py": "428299f7fa81e2f65d8334e74981b71d",
          "infra/spatial_tools.py": "d6f4501d5f7d4be5f972cebddb162a6e"}
for f, h in FROZEN.items():
    got = hashlib.md5(open(f"{CFG.AGENT_PKG}/{f}","rb").read()).hexdigest()
    assert got == h, f"FROZEN FILE CHANGED: {f} {got} != {h}"

import spatial_tools as ST
import methods as M
# NOTE: agents/scorer.py (older lenient scorer) shadows eval/scorer.py on sys.path; load the FROZEN one by path.
import importlib.util
_spec = importlib.util.spec_from_file_location("frozen_scorer", f"{CFG.EVAL_SRC}/scorer.py")
SC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SC)
assert hashlib.md5(open(SC.__file__,"rb").read()).hexdigest()==FROZEN["eval/scorer.py"], SC.__file__

if len(sys.argv) < 5:
    sys.exit(__doc__)
tag = sys.argv[1]; methods = sys.argv[2].split(","); tpath = sys.argv[3]
workers = int(sys.argv[4]); only_invalid = "--only-invalid" in sys.argv
MODEL = "claude-sonnet-4-6"; BACKEND = "claude"
RES = f"{CFG.EVAL_DIR}/results_blind"; os.makedirs(RES, exist_ok=True)

ORIG_IR, ORIG_RG = M._independent_recompute, M._repair_governance
if "geo_noparams" in methods:
    assert methods == ["geo_noparams"], "geo_noparams must run in its own process (monkeypatch is module-global)"
    M._independent_recompute = lambda task, reg: None
    M._repair_governance = lambda cur, gt: (cur, [])
    class GeoNoParams(M.GeoSpatialAgent):
        name = "geo_noparams"
    REG = {"geo_noparams": GeoNoParams}
else:
    assert M._independent_recompute is ORIG_IR and M._repair_governance is ORIG_RG
    REG = dict(M.METHODS)
print("patched:", M._independent_recompute is not ORIG_IR, "scorer:", SC.__file__, flush=True)

INVALID_ST = {"invalid_environment", "error"}
def is_invalid(r):
    if r.get("status") in INVALID_ST: return True
    ex = str((r.get("answer") or {}).get("explanation", "")) if isinstance(r.get("answer"), dict) else ""
    return ex.startswith("llm_err") or ex.startswith("empty_llm")

def load_rows(fp):
    d = {}
    if os.path.exists(fp):
        for l in open(fp):
            try: r = json.loads(l); d[r["id"]] = r
            except Exception: pass
    return d

locks = {m: threading.Lock() for m in methods}
def work(m, task, agent):
    t0 = time.time()
    try:
        res = agent.solve(task)
    except Exception as e:
        res = {"answer":{"value":None,"explanation":f"llm_err:exc:{str(e)[:150]}"},"status":"error","n_llm":0,"n_tool":0,
               "time":round(time.time()-t0,1),"trace":[{"exc":str(e)[:200]}]}
    correct, detail = SC.score_task(task, res)
    if res.get("status") == "invalid_environment": correct = None
    row = {"id":task["id"],"task_type":task["task_type"],"method":m,"correct":correct,"rel_err":detail.get("rel_err"),
           "detail":detail,"status":res.get("status"),"n_llm":res.get("n_llm"),"n_tool":res.get("n_tool"),
           "time":res.get("time"),"answer":res.get("answer"),"repaired":res.get("repaired"),
           "trace":json.dumps(res.get("trace",[]),ensure_ascii=False,default=str)[:6000],
           "rerun_invalid": only_invalid, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with locks[m]:
        with open(f"{RES}/{tag}_{m}.jsonl","a") as f: f.write(json.dumps(row,ensure_ascii=False,default=str)+"\n")
    return m

if __name__ == "__main__":
    print("warm", ST.warm_cache(), flush=True)
    tasks = [json.loads(l) for l in open(tpath)]
    agents = {m: REG[m](backend=BACKEND, model=MODEL) for m in methods}
    units = []
    for m in methods:
        prev = load_rows(f"{RES}/{tag}_{m}.jsonl")
        for t in tasks:
            if only_invalid:
                if t["id"] in prev and is_invalid(prev[t["id"]]): units.append((m,t))
            elif t["id"] not in prev:
                units.append((m,t))
    print(f"tag={tag} methods={methods} tasks={len(tasks)} units={len(units)} workers={workers} only_invalid={only_invalid}", flush=True)
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, m, t, agents[m]) for (m,t) in units]
        for fu in as_completed(futs):
            n += 1
            if n % 20 == 0: print(f"  [{n}/{len(units)}] {time.time()-t0:.0f}s", flush=True)
    print("RUN_BLIND_DONE", tag, methods, f"{time.time()-t0:.0f}s", flush=True)
