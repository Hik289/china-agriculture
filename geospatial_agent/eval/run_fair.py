"""Fair-protocol runner for geo_v2 and baselines.

Usage: python run_fair.py <tag> <methods_comma> <tasks_file> <workers> [--only-invalid] [--limit N] [--ids a,b]
  results -> eval/results_fair/<tag>_<method>.jsonl (resume skips existing rows)

FAIRNESS: every agent (geo_v2 and all baselines) receives ONLY a stripped view {"id","prompt"}.
The full task (params/reference/scoring/...) is used exclusively by the frozen scorer AFTER solve() returns.
This includes the original geospatial_agent method -- with the stripped view its params-based recompute cannot run
(task["task_type"]/["params"] raise inside a try -> gt=None), i.e. it runs under the same fair protocol.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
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
          "eval/scorer.py": "428299f7fa81e2f65d8334e74981b71d",
          "infra/spatial_tools.py": "d6f4501d5f7d4be5f972cebddb162a6e"}
for f, h in FROZEN.items():
    got = hashlib.md5(open(f"{CFG.AGENT_PKG}/{f}", "rb").read()).hexdigest()
    assert got == h, f"FROZEN FILE CHANGED: {f} {got} != {h}"

import spatial_tools as ST
import methods as M
import geo_v2 as G
import importlib.util
_spec = importlib.util.spec_from_file_location("frozen_scorer", f"{CFG.EVAL_SRC}/scorer.py")
SC = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(SC)

FORBIDDEN = ("params", "reference", "scoring", "is_underspecified", "task_type", "semantic_key",
             "required_operators", "province", "gen_setting")

def strip_task(task):
    """The ONLY view of a task an agent ever gets."""
    view = {"id": task["id"], "prompt": task["prompt"]}
    assert set(view.keys()) == {"id", "prompt"}
    for k in FORBIDDEN:
        assert k not in view, f"leak: {k}"
    return view

REG = dict(M.METHODS); REG.update(G.GEO_V2_METHODS)
PRIVILEGED = set()   # no privileged condition is run by this harness

args = sys.argv[1:]
if len(args) < 4:
    sys.exit(__doc__)
tag, methods, tpath, workers = args[0], args[1].split(","), args[2], int(args[3])
only_invalid = "--only-invalid" in args
limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
ids = set(args[args.index("--ids") + 1].split(",")) if "--ids" in args else None
MODEL = "claude-sonnet-4-6"; BACKEND = "claude"
RES = f"{CFG.EVAL_DIR}/results_fair"; os.makedirs(RES, exist_ok=True)

INVALID_ST = {"invalid_environment", "error"}
def is_invalid(r):
    if r.get("status") in INVALID_ST: return True
    a = r.get("answer") if isinstance(r.get("answer"), dict) else {}
    ex = str(a.get("explanation", ""))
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
    view = task if m in PRIVILEGED else strip_task(task)
    if m not in PRIVILEGED:
        assert set(view.keys()) == {"id", "prompt"}
    try:
        res = agent.solve(view)
    except Exception as e:
        res = {"answer": {"value": None, "explanation": f"llm_err:exc:{type(e).__name__}:{str(e)[:150]}"}, "status": "error",
               "n_llm": 0, "n_tool": 0, "time": round(time.time() - t0, 1), "trace": [{"exc": str(e)[:200]}]}
    correct, detail = SC.score_task(task, res)          # scorer sees full task, agent never did
    if res.get("status") == "invalid_environment": correct = None
    row = {"id": task["id"], "task_type": task["task_type"], "method": m, "correct": correct, "rel_err": detail.get("rel_err"),
           "detail": detail, "status": res.get("status"), "n_llm": res.get("n_llm"), "n_tool": res.get("n_tool"),
           "time": res.get("time"), "answer": res.get("answer"), "repaired": res.get("repaired"),
           "agent_view_keys": sorted(view.keys()), "privileged": m in PRIVILEGED}
    for k in ("n_tool_solve", "n_tool_gate", "n_tool_verify", "forced_tool_nudges", "branch", "repair_actions", "final_ungrounded_numbers"):
        if k in res: row[k] = res[k]
    row["trace"] = json.dumps(res.get("trace", []), ensure_ascii=False, default=str)[:8000]
    row["rerun_invalid"] = only_invalid; row["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with locks[m]:
        with open(f"{RES}/{tag}_{m}.jsonl", "a") as f: f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    return m

if __name__ == "__main__":
    print("md5 geo_v2.py", hashlib.md5(open(G.__file__, "rb").read()).hexdigest(),
          "run_fair.py", hashlib.md5(open(__file__, "rb").read()).hexdigest(), flush=True)
    print("warm", ST.warm_cache(), flush=True)
    tasks = [json.loads(l) for l in open(tpath)]
    if ids: tasks = [t for t in tasks if t["id"] in ids]
    if limit: tasks = tasks[:limit]
    agents = {m: REG[m](backend=BACKEND, model=MODEL) for m in methods}
    units = []
    for m in methods:
        prev = load_rows(f"{RES}/{tag}_{m}.jsonl")
        for t in tasks:
            if only_invalid:
                if t["id"] in prev and is_invalid(prev[t["id"]]): units.append((m, t))
            elif t["id"] not in prev:
                units.append((m, t))
    print(f"tag={tag} methods={methods} tasks={len(tasks)} units={len(units)} workers={workers} only_invalid={only_invalid}", flush=True)
    t0 = time.time(); n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, m, t, agents[m]) for (m, t) in units]
        for fu in as_completed(futs):
            n += 1
            if n % 20 == 0: print(f"  [{n}/{len(units)}] {time.time() - t0:.0f}s", flush=True)
    print("RUN_FAIR_DONE", tag, methods, f"{time.time() - t0:.0f}s", flush=True)
