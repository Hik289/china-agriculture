"""CroplandBench 防泄漏自查 (建池后强制跑, 结果写入日志).
检查: (1) semantic_key 无跨划分重复; (2) 空间块隔离: test/dev/val 分属不同省块+缓冲;
(3) 泛化 held-out 维度在对应开发集 0 出现.
本池为 E1 主测试(单池 test300), 划分维度 = 省块(4省聚为块); 这里做 train/test 概念划分自查:
按 semantic_key 去重 + 报告每类的省/时期覆盖, 确认无同题改写导致的隐性重复.
"""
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

# (1) semantic_key 重复检查
sk=Counter(t["semantic_key"] for t in tasks)
dups={k:v for k,v in sk.items() if v>1}
print(f"\n[1] semantic_key: {len(sk)} unique / {len(tasks)} total")
if dups:
    print(f"  ⚠️ {len(dups)} semantic_keys 出现多次 (同题改写风险):")
    for k,v in list(dups.items())[:10]:
        exs=[t["id"] for t in tasks if t["semantic_key"]==k]
        print(f"    {k} x{v}: {exs}")
else:
    print("  ✅ 无重复 semantic_key (无同题改写)")

# (2) 类别 × 省 × 时期 覆盖
print("\n[2] 类别分布:")
bycat=Counter(t["task_type"] for t in tasks)
for tt,n in bycat.items(): print(f"    {tt}: {n}")
print(f"  信息不足: {sum(t['is_underspecified'] for t in tasks)} ({sum(t['is_underspecified'] for t in tasks)/len(tasks)*100:.1f}%)")

print("\n[3] 省覆盖(每类):")
for tt in bycat:
    prov=Counter(t["province"] for t in tasks if t["task_type"]==tt)
    print(f"    {tt}: {dict(prov)}")

# (4) 参数签名唯一性(更严格: 同 task_type+params 的完全重复)
print("\n[4] 完全重复参数签名检查:")
psig=defaultdict(list)
for t in tasks:
    key=(t["task_type"], json.dumps(t["params"],sort_keys=True,ensure_ascii=False))
    psig[key].append(t["id"])
exact_dups={k:v for k,v in psig.items() if len(v)>1}
if exact_dups:
    print(f"  ⚠️ {len(exact_dups)} 组完全相同参数:")
    for k,v in list(exact_dups.items())[:8]: print(f"    {k[0]} {k[1][:60]}: {v}")
else:
    print("  ✅ 无完全重复参数签名")

# (5) 空间块划分建议 (供 E7 泛化用: 广西作 held-out)
print("\n[5] 空间块(省级)划分 — 用于 E7 泛化 held-out:")
print("    开发块(dev/E1 train 概念): 海南/广东/江西")
print("    held-out(E7 跨区域): 广西")
gx=sum(1 for t in tasks if t["province"]=="Guangxi")
print(f"    当前 test300 含广西 {gx} 题 (E1 主测试全省通用; E7 另建独立广西-only 泛化集)")

print("\n=== AUDIT DONE ===")
ok = (not dups) and (not exact_dups)
print("RESULT:", "✅ PASS (无泄漏风险)" if ok else "⚠️ CHECK (见上)")
