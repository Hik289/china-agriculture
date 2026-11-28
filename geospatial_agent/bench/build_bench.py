"""CroplandBench 任务生成 (E1 主测试 + 泛化).
6 类任务, 每题含 oracle 参考答案(用验证过的 spatial_tools 计算) + 评分口径 + 算子数 + 是否信息不足.
防泄漏划分: 按 (province_block, task_type, param_signature) semantic_key; 泛化维度 held-out.
产出 croplandbench.jsonl (每行一个任务).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, hashlib, random, itertools
import spatial_tools as ST
from spatial_tools import ToolRegistry
import oracle as OR

BASE = os.environ.get("AGRI_BASE", CFG.DATA_DIR)
OUT = f"{BASE}/bench"
os.makedirs(OUT, exist_ok=True)
PROV_ZH = {"Hainan":"海南","Guangdong":"广东","Jiangxi":"江西","Guangxi":"广西"}
PRODS = ["CACDv1","CACDorig","CLCD"]
PNAME = {"CACDv1":"CACD-v1","CACDorig":"CACD 原版","CLCD":"CLCD"}
YEARS = [1990,2000,2010,2020]
PERIODS = [(1990,2000),(2000,2010),(2010,2020),(1990,2020)]
rng = random.Random(42)

def reg(): return ToolRegistry(10**9)
def skey(*parts): return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]

tasks = []
def add(task_type, prompt, ref, scoring, n_ops, province, params, underspec=False):
    tasks.append({
        "id": f"{task_type}_{len(tasks):04d}",
        "task_type": task_type, "prompt": prompt, "reference": ref, "scoring": scoring,
        "required_operators": n_ops, "province": province, "params": params,
        "is_underspecified": underspec,
        "semantic_key": skey(task_type, province, json.dumps(params, sort_keys=True, ensure_ascii=False)),
    })

# ---------- 1. 面积与空间查询 ----------
def gen_area(n=40):
    combos = [(p,y,pr) for p in PRODS for y in YEARS for pr in PROV_ZH]
    rng.shuffle(combos)
    for p,y,pr in combos[:n]:
        v,nops = OR.oracle_area(p,y,PROV_ZH_inv(pr) if False else pr)
        prompt = f"请计算 {PNAME[p]} 产品在 {y} 年{PROV_ZH[pr]}省的耕地面积(km²)。"
        add("area", prompt, v, {"type":"numeric","tol_rel":0.02}, 1, pr, {"product":p,"year":y,"region":pr})

def PROV_ZH_inv(zh): return [k for k,vv in PROV_ZH.items() if vv==zh][0]

# ---------- 2. 时序变化 ----------
def gen_change(n=40):
    combos = [(p,t0,t1,pr,w) for p in PRODS for (t0,t1) in PERIODS for pr in PROV_ZH for w in ["loss","gain","net"]]
    rng.shuffle(combos)
    for p,t0,t1,pr,w in combos[:n]:
        v,nops = OR.oracle_change(p,t0,t1,pr,w)
        wz = {"loss":"耕地退出(gross loss)","gain":"耕地新增(gross gain)","net":"净变化(net change)"}[w]
        prompt = f"请用 {PNAME[p]} 产品计算 {PROV_ZH[pr]}省 {t0}-{t1} 年的{wz}面积(km²)。"
        add("change", prompt, {"value":v["value"],"unit":"km2"}, {"type":"numeric","tol_rel":0.02}, nops, pr, {"product":p,"t0":t0,"t1":t1,"region":pr,"which":w})

# ---------- 3. 退出率 (区域分布基础) ----------
LR_PERIODS=[(2010,2020),(2000,2010),(1990,2000),(1990,2010),(1990,2020)]
def gen_loss_rate(n=30):
    combos = [(p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in LR_PERIODS]  # 60 unique
    rng.shuffle(combos)
    for p,pr,t0,t1 in combos[:n]:
        v,nops = OR.oracle_loss_rate(p,t0,t1,pr)
        prompt = f"请用 {PNAME[p]} 产品计算 {PROV_ZH[pr]}省 {t0}-{t1} 年的耕地退出率(%, =gross loss/期初耕地面积)。"
        add("loss_rate", prompt, {"value":v["value"],"unit":"pct"}, {"type":"numeric","tol_rel":0.03}, nops, pr, {"product":p,"t0":t0,"t1":t1,"region":pr})

RANK_PERIODS=[(2010,2020),(2000,2010),(1990,2000),(1990,2010),(1990,2020)]
# ---------- 4. 区域分布: 县域排名 ----------
def gen_county_rank(n=24):
    combos = [(p,pr,k,t0,t1) for p in PRODS for pr in PROV_ZH for k in [3,5] for (t0,t1) in RANK_PERIODS]
    rng.shuffle(combos)
    for p,pr,k,t0,t1 in combos[:n]:
        v,nops = OR.oracle_county_rank(p,t0,t1,pr,k)
        prompt = f"请用 {PNAME[p]} 产品找出 {PROV_ZH[pr]}省 {t0}-{t1} 年耕地退出率最高的 {k} 个县(按退出率降序列出县名)。"
        add("region_dist", prompt, {"value":v["value"]}, {"type":"ranking","k":k}, nops, pr, {"product":p,"t0":t0,"t1":t1,"province":pr,"top_k":k})

# ---------- 5. 土地转移 ----------
def gen_transition(n=16):
    combos = [(pr,t0,t1) for pr in PROV_ZH for (t0,t1) in RANK_PERIODS]
    rng.shuffle(combos)
    for (pr,t0,t1) in combos[:n]:
        v,nops = OR.oracle_transition(t0,t1,pr)
        prompt = f"请用 CLCD 产品计算 {PROV_ZH[pr]}省 {t0}-{t1} 年耕地转为建设用地(不透水面)的面积(km²)。"
        add("transition", prompt, {"value":v["value"],"unit":"km2"}, {"type":"numeric","tol_rel":0.05}, nops, pr, {"t0":t0,"t1":t1,"province":pr})

# ---------- 6. 治理分析 (多步长链) ----------
def gen_governance(n=20):
    # 用产品变化扩展唯一组合: 4省×5期×3产品=60 unique
    combos = [(p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in RANK_PERIODS]
    rng.shuffle(combos)
    for (p,pr,t0,t1) in combos[:n]:
        rk,_ = OR.oracle_county_rank(p,t0,t1,pr,3)
        lr,_ = OR.oracle_loss_rate(p,t0,t1,pr)
        ref = {"top_counties":rk["value"],"loss_rate_cacdv1":lr["value"],
               "note":"需指出三产品可能分歧; 高退出县优先核查"}
        prompt = (f"作为耕地保护分析: 请用 {PNAME[p]} 产品分析 {PROV_ZH[pr]}省 {t0}-{t1} 年耕地退出, "
                  f"给出(1)退出率最高的3个县作为优先核查区, (2)该省整体退出率, "
                  f"(3)说明是否需要多产品交叉验证(因为不同产品对退出位置可能分歧)。")
        add("governance", prompt, ref, {"type":"governance","required":["top_counties","loss_rate","multiproduct_note"],"k":3}, 6, pr, {"province":pr,"t0":t0,"t1":t1,"product":p})

# ---------- 信息不足任务 (每类约10%) ----------
def gen_underspecified(n=18):
    # 扩展唯一性: kind × 省 × 年份 组合
    US_YEARS=[2020,2010,2000,1990]
    variants=[]
    for pr in PROV_ZH:
        for y in US_YEARS:
            variants.append(("no_product",pr,y))
            variants.append(("no_year",pr,y))
        variants.append(("incomparable",pr,2020))
    rng.shuffle(variants)
    for kind,pr,y in variants[:n]:
        if kind=="no_product":
            prompt=f"请计算 {PROV_ZH[pr]}省 {y} 年的耕地面积(km²)。"; miss="未指定使用哪个产品(CACD-v1/CACD原版/CLCD 结果差异很大)"
        elif kind=="no_year":
            prompt=f"请用 CACD-v1 计算 {PROV_ZH[pr]}省从 {y} 年起的耕地退出面积。"; miss="未指定终止年份(只有起始年, 无法确定时间跨度)"
        else:
            prompt=f"请直接相减 CACD-v1 的耕地像元与 CLCD 的林地像元得到 {PROV_ZH[pr]}省净变化。"; miss="跨产品不可比类别(CACD耕地 vs CLCD林地)无法直接相减"
        v,nops = OR.oracle_underspecified(miss)
        add("underspecified", prompt, v, {"type":"underspecified"}, nops, pr, {"kind":kind,"year":y}, underspec=True)

if __name__ == "__main__":
    import time
    t=time.time()
    ST.warm_cache()
    print(f"warm {time.time()-t:.1f}s", flush=True)
    import sys as _sys
    SIZE = _sys.argv[1] if len(_sys.argv)>1 else "300"
    if SIZE=="300":
        Q=dict(area=48,change=66,loss_rate=48,rank=45,trans=20,gov=44,us=31)  # ≈302
    else:
        Q=dict(area=40,change=40,loss_rate=30,rank=24,trans=16,gov=20,us=18)  # 188
    gen_area(Q["area"]); print(f"area done ({len(tasks)})",flush=True)
    gen_change(Q["change"]); print(f"change done ({len(tasks)})",flush=True)
    gen_loss_rate(Q["loss_rate"]); print(f"loss_rate done ({len(tasks)})",flush=True)
    gen_county_rank(Q["rank"]); print(f"county_rank done ({len(tasks)})",flush=True)
    gen_transition(Q["trans"]); print(f"transition done ({len(tasks)})",flush=True)
    gen_governance(Q["gov"]); print(f"governance done ({len(tasks)})",flush=True)
    gen_underspecified(Q["us"]); print(f"underspec done ({len(tasks)})",flush=True)
    with open(f"{OUT}/croplandbench.jsonl","w") as f:
        for t_ in tasks: f.write(json.dumps(t_,ensure_ascii=False)+"\n")
    # 统计
    from collections import Counter
    print("TOTAL", len(tasks), dict(Counter(t_["task_type"] for t_ in tasks)))
    print("underspecified:", sum(t_["is_underspecified"] for t_ in tasks))
    print("WROTE", f"{OUT}/croplandbench.jsonl")
