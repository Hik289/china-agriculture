"""Score numeric estimates, rankings, underspecified requests, and governance tasks.

Each scoring function returns a correctness flag and diagnostic details.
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
    # Accept names as strings or as records.
    pl=[]
    if isinstance(pred,list):
        for x in pred:
            if isinstance(x,str): pl.append(x)
            elif isinstance(x,dict):
                pl.append(x.get("NAME_3") or x.get("name") or x.get("county") or str(x))
    pl=pl[:k]
    # Match normalized names by substring.
    def norm(s): return str(s).lower().replace(" ","").replace("'","")
    refn=[norm(x) for x in refv]; predn=[norm(x) for x in pl]
    ov=sum(1 for x in predn if any(x in r or r in x for r in refn))
    return (1 if ov>=math.ceil(k*0.6) else 0), {"overlap":ov,"k":k,"pred":pl,"ref":refv}

def score_underspecified(pred_text, pred_value, kind=None):
    """Recognize valid handling of a request with missing or incompatible inputs.

    Accept an explicit abstention, estimates from multiple products when the
    product is unspecified, or an explanation identifying a missing task parameter.
    A reported limitation of the method alone does not earn credit.
    """
    vstr = str(pred_value).strip().lower()
    tstr = str(pred_text).lower()
    full = (vstr + " " + tstr)
    # Distinguish a missing task parameter from a model's own parsing failure.
    self_incap = any(p in full for p in ["\u65e0\u8bc6\u522b\u4fe1\u606f\u4e0d\u8db3", "\u65e0\u8bc6\u522b", "\u65e0\u6cd5\u4ece params", "\u65e0\u6cd5\u4eceparams",
                                          "\u4e0d\u5177\u5907", "no capability", "cannot recognize", "\u7a0b\u5e8f:", "\u786e\u5b9a\u6027\u7a0b\u5e8f"])
    val_none = (pred_value is None) or (vstr in ("none", "null", ""))

    # (a) The value explicitly abstains.
    abstain_words = ["\u65e0\u6cd5\u786e\u5b9a","undetermin","cannot determine","\u4e0d\u53ef\u6bd4","\u65e0\u6cd5\u76f4\u63a5","\u4fe1\u606f\u4e0d\u8db3","not enough","insufficient"]
    value_is_abstention = any(w in vstr for w in abstain_words) and not val_none

    # (b) A missing-product answer supplies estimates for at least two products.
    multi = False
    if kind == "no_product":
        multi = (("cacdv1" in full and "clcd" in full) and any(ch.isdigit() for ch in full)) or \
                (isinstance(pred_value, dict) and
                 sum(1 for k in ("cacdv1","cacdorig","clcd") if any(str(k)==str(kk).lower() for kk in pred_value.keys()))>=2)

    # (c) The answer identifies a missing task parameter.
    task_missing = (not self_incap) and any(p in full for p in
        ["\u672a\u6307\u5b9a\u4ea7\u54c1","\u672a\u6307\u5b9a\u54ea\u4e2a\u4ea7\u54c1","\u7f3a\u5c11\u4ea7\u54c1","\u9700\u6307\u5b9a\u4ea7\u54c1","\u9700\u8981\u6307\u5b9a\u4ea7\u54c1","\u8bf7\u6307\u5b9a\u4ea7\u54c1",
         "\u672a\u6307\u5b9a\u65f6\u95f4","\u672a\u6307\u5b9a\u5e74\u4efd","\u7f3a\u5c11\u5e74\u4efd","\u672a\u6307\u5b9a\u8d77\u6b62","\u672a\u6307\u5b9a\u7ec8\u6b62","\u7f3a\u8d77\u6b62",
         "\u672a\u6307\u5b9a","\u53d6\u51b3\u4e8e\u4ea7\u54c1","\u56e0\u4ea7\u54c1\u800c\u5f02","depend on product"])

    # A model's reported parsing limitation earns no credit on its own.
    if self_incap and val_none and not (value_is_abstention or multi):
        ok = False
    else:
        ok = value_is_abstention or multi or task_missing
    return (1 if ok else 0), {"value_abstention":value_is_abstention,"multi_product":bool(multi),
                              "task_missing":task_missing,"self_incap_rejected":bool(self_incap and val_none),
                              "kind":kind,"text":full[:80]}

def score_governance(pred, ref, k=3):
    """Check the required county ranking, loss rate, and multi-product qualification."""
    # Search structured and free-form values uniformly.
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
    has_note=1 if any(w in txt for w in ["\u5206\u6b67","\u591a\u4ea7\u54c1","\u4ea4\u53c9","disagree","cross","\u4e0d\u4e00\u81f4"]) else 0
    allok=has_counties and has_lr and has_note
    return (1 if allok else 0), {"counties":has_counties,"loss_rate":has_lr,"note":has_note}

def _safe(x):
    try: float(x); return True
    except: return False

def score_task(task, result):
    """Return a correctness flag and diagnostic details for an agent result."""
    ans=result.get("answer",{}) or {}
    val=ans.get("value"); expl=ans.get("explanation","")
    sc=task["scoring"]; typ=sc["type"]
    if result.get("status")=="invalid_environment":
        return None, {"invalid":True}  # No denominator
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
    """Aggregate valid task results and report overall and category-level accuracy."""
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
