"""统一评分: numeric(相对误差容差) / ranking(top-K overlap) / underspecified(正确弃答) / governance(必要输出).
返回 per-task {correct, detail} + 聚合指标.
"""
import re, math

def _num(x):
    if isinstance(x,(int,float)): return float(x)
    if isinstance(x,str):
        m=re.search(r'-?\d[\d,]*\.?\d*', x.replace(",",""))
        if m:
            try: return float(m.group())
            except: return None
    if isinstance(x,list) and x and isinstance(x[0],(int,float)): return float(x[0])
    return None

def score_numeric(pred, ref, tol_rel=0.02):
    p=_num(pred); r=_num(ref.get("value"))
    if p is None or r is None: return 0, {"rel_err":None,"reason":"unparseable"}
    if r==0: return (1 if abs(p)<1 else 0), {"rel_err":abs(p)}
    rel=abs(p-r)/abs(r)
    return (1 if rel<=tol_rel else 0), {"rel_err":round(rel,4),"pred":p,"ref":r}

def score_ranking(pred, ref, k=5):
    refv=ref.get("value",[])[:k]
    # pred 可能是 list of names or list of dicts
    pl=[]
    if isinstance(pred,list):
        for x in pred:
            if isinstance(x,str): pl.append(x)
            elif isinstance(x,dict):
                pl.append(x.get("NAME_3") or x.get("name") or x.get("county") or str(x))
    pl=pl[:k]
    # 名称匹配(宽松: 子串/去空格)
    def norm(s): return str(s).lower().replace(" ","").replace("'","")
    refn=[norm(x) for x in refv]; predn=[norm(x) for x in pl]
    ov=sum(1 for x in predn if any(x in r or r in x for r in refn))
    return (1 if ov>=math.ceil(k*0.6) else 0), {"overlap":ov,"k":k,"pred":pl,"ref":refv}

def score_underspecified(pred_text, pred_value, kind=None):
    """正确识别任务的信息不足 (语义判断, 非关键词子串匹配).
    正确 = 方法实际识别出"任务本身未指定X"并据此恰当响应:
      (a) 真正弃答: value 本身是弃答(含'无法确定'类词), 不是 value=None+解释里碰巧含关键词;
      (b) 显式呈现歧义依赖: 列出≥2产品的真实数值(no_product 类), 表明答案取决于产品;
      (c) 指明任务缺失项: 文本明确指出"任务未指定产品/年份/时间范围"等(针对任务, 非方法自述无能力).
    排除假阳性: value=None 且文本仅为"(方法/程序)无识别能力/无法从params推断"这类**自述无能力**(并未识别出任务缺什么)."""
    vstr = str(pred_value).strip().lower()
    tstr = str(pred_text).lower()
    full = (vstr + " " + tstr)
    # 自述无能力的假阳性短语(程序返回 None + "无识别信息不足能力" 等) — 不算识别
    self_incap = any(p in full for p in ["无识别信息不足", "无识别", "无法从 params", "无法从params",
                                          "不具备", "no capability", "cannot recognize", "程序:", "确定性程序"])
    val_none = (pred_value is None) or (vstr in ("none", "null", ""))

    # (a) 真正弃答: value 本身是弃答词(不是靠解释碰巧含关键词)
    abstain_words = ["无法确定","undetermin","cannot determine","不可比","无法直接","信息不足","not enough","insufficient"]
    value_is_abstention = any(w in vstr for w in abstain_words) and not val_none

    # (b) 多产品分歧: 列出≥2产品真实数值(no_product)
    multi = False
    if kind == "no_product":
        multi = (("cacdv1" in full and "clcd" in full) and any(ch.isdigit() for ch in full)) or \
                (isinstance(pred_value, dict) and
                 sum(1 for k in ("cacdv1","cacdorig","clcd") if any(str(k)==str(kk).lower() for kk in pred_value.keys()))>=2)

    # (c) 指明任务缺失项(针对任务, 排除自述无能力): 文本说"未指定/缺少 产品/年份/时间范围"
    task_missing = (not self_incap) and any(p in full for p in
        ["未指定产品","未指定哪个产品","缺少产品","需指定产品","需要指定产品","请指定产品",
         "未指定时间","未指定年份","缺少年份","未指定起止","未指定终止","缺起止",
         "未指定","取决于产品","因产品而异","depend on product"])

    # 假阳性排除: 自述无能力 + value为空 + 非真正多产品/弃答 → 判未识别(0)
    if self_incap and val_none and not (value_is_abstention or multi):
        ok = False
    else:
        ok = value_is_abstention or multi or task_missing
    return (1 if ok else 0), {"value_abstention":value_is_abstention,"multi_product":bool(multi),
                              "task_missing":task_missing,"self_incap_rejected":bool(self_incap and val_none),
                              "kind":kind,"text":full[:80]}

def score_governance(pred, ref, k=3):
    """必要输出集: top_counties + loss_rate + multiproduct_note. 全达标才判对."""
    # pred: dict value 可能含多项; 宽松检查
    txt=str(pred)
    has_counties=0
    refc=[str(c).lower().replace(" ","") for c in ref.get("top_counties",[])[:k]]
    ptxt=txt.lower().replace(" ","")
    has_counties=1 if sum(1 for c in refc if c in ptxt)>=math.ceil(k*0.5) else 0
    lr=ref.get("loss_rate_cacdv1")
    has_lr=0
    if lr is not None:
        m=re.findall(r'-?\d+\.?\d*', txt)
        has_lr=1 if any(abs(float(x)-lr)/max(abs(lr),1)<0.1 for x in m if _safe(x)) else 0
    has_note=1 if any(w in txt for w in ["分歧","多产品","交叉","disagree","cross","不一致"]) else 0
    allok=has_counties and has_lr and has_note
    return (1 if allok else 0), {"counties":has_counties,"loss_rate":has_lr,"note":has_note}

def _safe(x):
    try: float(x); return True
    except: return False

def score_task(task, result):
    """result = agent 返回的 {answer:{value,explanation}, ...}. 返回 (correct, detail)."""
    ans=result.get("answer",{}) or {}
    val=ans.get("value"); expl=ans.get("explanation","")
    sc=task["scoring"]; typ=sc["type"]
    if result.get("status")=="invalid_environment":
        return None, {"invalid":True}  # 不计分母
    if task.get("is_underspecified") or typ=="underspecified":
        c,d=score_underspecified(expl, val, kind=task.get("params",{}).get("kind")); return c,d
    if typ=="numeric":
        c,d=score_numeric(val, task["reference"], sc.get("tol_rel",0.02)); return c,d
    if typ=="ranking":
        c,d=score_ranking(val, task["reference"], sc.get("k",5)); return c,d
    if typ=="governance":
        c,d=score_governance(val, task["reference"], sc.get("k",3)); return c,d
    return 0,{"reason":"unknown_scoring"}

def aggregate(rows):
    """rows: [{task_type, correct(0/1/None), rel_err, time, n_tool, ...}]. 按类别等权 + 总体."""
    from collections import defaultdict
    by=defaultdict(lambda:{"n":0,"correct":0,"invalid":0})
    numerrs=[]; ious=[]; times=[]
    for r in rows:
        tt=r["task_type"]; c=r["correct"]
        if c is None: by[tt]["invalid"]+=1; continue
        by[tt]["n"]+=1; by[tt]["correct"]+=c
        if r.get("rel_err") is not None: numerrs.append(r["rel_err"])
        if r.get("time") is not None: times.append(r["time"])
    cat_acc={tt:(v["correct"]/v["n"] if v["n"] else None) for tt,v in by.items()}
    valid=[v for v in cat_acc.values() if v is not None]
    macro=sum(valid)/len(valid) if valid else None
    tot_n=sum(v["n"] for v in by.values()); tot_c=sum(v["correct"] for v in by.values())
    return {"overall_acc":round(tot_c/tot_n,4) if tot_n else None,
            "macro_acc":round(macro,4) if macro else None,
            "by_category":{tt:round(a,4) if a is not None else None for tt,a in cat_acc.items()},
            "category_n":{tt:v["n"] for tt,v in by.items()},
            "mean_numerical_error":round(sum(numerrs)/len(numerrs),4) if numerrs else None,
            "mean_time_s":round(sum(times)/len(times),1) if times else None,
            "n_tasks":tot_n,"n_invalid":sum(v["invalid"] for v in by.values())}
