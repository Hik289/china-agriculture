"""Check CroplandBench for duplicate tasks, coverage gaps, and parameter overlap."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json
from collections import Counter, defaultdict
BASE=os.environ.get("AGRI_BASE", CFG.DATA_DIR)
FP=f"{BASE}/bench/croplandbench.jsonl"
tasks=[json.loads(l) for l in open(FP)]
print(f"=== CroplandBench LEAK AUDIT ({len(tasks)} tasks) ===")

# (1) double check
sk=Counter(t["semantic_key"] for t in tasks)
dups={k:v for k,v in sk.items() if v>1}
print(f"\n[1] semantic_key: {len(sk)} unique / {len(tasks)} total")
if dups:
    print(f"  ⚠️ {len(dups)} semantic_keys \u51fa\u73b0\u591a\u6b21 (\u540c\u9898\u6539\u5199\u98ce\u9669):")
    for k,v in list(dups.items())[:10]:
        exs=[t["id"] for t in tasks if t["semantic_key"]==k]
        print(f"    {k} x{v}: {exs}")
else:
    print("  ✅ \u65e0\u91cd\u590d semantic_key (\u65e0\u540c\u9898\u6539\u5199)")

# (2) Category x Province x Period Override
print("\n[2] \u7c7b\u522b\u5206\u5e03:")
bycat=Counter(t["task_type"] for t in tasks)
for tt,n in bycat.items(): print(f"    {tt}: {n}")
print(f"  \u4fe1\u606f\u4e0d\u8db3: {sum(t['is_underspecified'] for t in tasks)} ({sum(t['is_underspecified'] for t in tasks)/len(tasks)*100:.1f}%)")

print("\n[3] \u7701\u8986\u76d6(\u6bcf\u7c7b):")
for tt in bycat:
    prov=Counter(t["province"] for t in tasks if t["task_type"]==tt)
    print(f"    {tt}: {dict(prov)}")

# (4) Parameter signature uniqueness (restricted: full repetition with task_type+params)
print("\n[4] \u5b8c\u5168\u91cd\u590d\u53c2\u6570\u7b7e\u540d\u68c0\u67e5:")
psig=defaultdict(list)
for t in tasks:
    key=(t["task_type"], json.dumps(t["params"],sort_keys=True,ensure_ascii=False))
    psig[key].append(t["id"])
exact_dups={k:v for k,v in psig.items() if len(v)>1}
if exact_dups:
    print(f"  ⚠️ {len(exact_dups)} \u7ec4\u5b8c\u5168\u76f8\u540c\u53c2\u6570:")
    for k,v in list(exact_dups.items())[:8]: print(f"    {k[0]} {k[1][:60]}: {v}")
else:
    print("  ✅ \u65e0\u5b8c\u5168\u91cd\u590d\u53c2\u6570\u7b7e\u540d")

# (5) Space block allocation proposal (for E7 generalization: Guangxi to help-out)
print("\n[5] \u7a7a\u95f4\u5757(\u7701\u7ea7)\u5212\u5206 — \u7528\u4e8e E7 \u6cdb\u5316 held-out:")
print("    \u5f00\u53d1\u5757(dev/E1 train \u6982\u5ff5): \u6d77\u5357/\u5e7f\u4e1c/\u6c5f\u897f")
print("    held-out(E7 \u8de8\u533a\u57df): \u5e7f\u897f")
gx=sum(1 for t in tasks if t["province"]=="Guangxi")
print(f"    \u5f53\u524d test300 \u542b\u5e7f\u897f {gx} \u9898 (E1 \u4e3b\u6d4b\u8bd5\u5168\u7701\u901a\u7528; E7 \u53e6\u5efa\u72ec\u7acb\u5e7f\u897f-only \u6cdb\u5316\u96c6)")

print("\n=== AUDIT DONE ===")
ok = (not dups) and (not exact_dups)
print("RESULT:", "✅ PASS (\u65e0\u6cc4\u6f0f\u98ce\u9669)" if ok else "⚠️ CHECK (\u89c1\u4e0a)")
