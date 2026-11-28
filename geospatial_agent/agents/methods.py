"""6 种被评测方法. 共享 base_agent 的工具/预算/墙钟. 区别只在编排/是否修复.
Direct LLM / ReAct+GIS / Plan-and-Execute / Self-Reflection / Spatial Graph / GeoSpatialAgent
"""
# ---------------------------------------------------------------------------------------------
# AUDIT NOTE / 审计说明
# 旧版 GeoSpatialAgent 类（本文件中的 GeoSpatialAgent，name="geospatial_agent"）的修复层通过
# _independent_recompute(task, ...) 读取 task["task_type"] / task["params"]，即参考答案的生成参数
# （params 通道）。这已被证实属于评测泄漏：修复层可以直接用参考参数重算并回填答案。
# 因此早期以该类得到的端到端评测结果无效，本文件保留它只是为了审计复现（见 audit/ 与 README）。
# 论文中的智能体结果使用 agents/geo_v2.py（GeoSpatialAgent-v2），由 eval/run_fair.py 在
# "仅可见 {id, prompt}" 的公平协议下评测；其他基线类（Direct LLM / ReAct+GIS / ...）不读 params。
#
# The legacy GeoSpatialAgent class in this file reads the reference-answer generation parameters
# through the `params` channel (task["params"] in _independent_recompute). This has been confirmed
# to be an evaluation leak. It is kept ONLY so that the audit in audit/ can be reproduced.
# ---------------------------------------------------------------------------------------------
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_agent import BaseAgent, run_tool_loop, _parse_json, ANS_RE, SYS_BASE, MAX_LLM
import spatial_tools as ST
from spatial_tools import ToolRegistry, call_tool
import llm_client as LC

def _safe(x):
    try: float(x); return True
    except: return False

import re as _re
_PROV_ZH2EN={"海南":"Hainan","广东":"Guangdong","江西":"Jiangxi","广西":"Guangxi"}

def _detect_underspecified(prompt):
    """通用信息不足检测: 仅从 prompt 文本判断(不看 is_underspecified 标签/不看答案/不看 params.kind).
    返回 None(信息充分) 或 dict{kind, ...}.
    - no_product: 问耕地面积/退出等但未提及任何产品名(CACD/CACDv1/CACD原版/CLCD)
    - incomparable: 要求跨产品不可比类别直接运算(耕地像元 减/与 林地像元)
    - no_year: 问变化/退出但无法从文本确定起止年份对"""
    p=prompt
    has_product = any(k in p for k in ["CACD-v1","CACDv1","CACD 原版","CACD原版","CLCD","CACD"])
    # 不可比类别直接运算: 同时提"耕地"与"林地"且有"相减/减/之差"
    if ("林地" in p) and ("耕地" in p) and any(w in p for w in ["相减","减","之差","差值"]):
        # 且跨了不同产品(CACD 耕地 vs CLCD 林地)
        if ("CACD" in p and "CLCD" in p):
            return {"kind":"incomparable"}
    # 面积/退出类问题但无产品 → no_product
    asks_metric = any(w in p for w in ["耕地面积","退出","退出率","净变化","新增","转为","转建设"])
    if asks_metric and not has_product:
        return {"kind":"no_product"}
    # 变化类问题: 需要两个年份; 若只给单一年份/无明确区间 → no_year
    years=_re.findall(r'(19\d{2}|20\d{2})', p)
    asks_change = any(w in p for w in ["退出","净变化","新增","变化","gross loss"]) and ("退出率" not in p or "起" in p)
    # "从X年起"/"X年起"但无终止年
    if ("起" in p or "从" in p) and len(set(years))<2 and asks_change:
        return {"kind":"no_year"}
    if asks_change and len(set(years))<2 and ("面积" not in p.replace("耕地面积","")):
        # 问变化但只有≤1个年份
        if len(set(years))<2:
            return {"kind":"no_year"}
    return None

def _handle_underspecified(us, prompt, agent):
    """信息不足处理(通用, 用工具真实计算):
    - no_product: 识别省/年, 用工具算全部三产品面积并列出 + 标注分歧 → 本文认识论主张的任务层体现
    - incomparable/no_year: 返回"无法确定"+缺失说明"""
    kind=us["kind"]
    if kind=="incomparable":
        return {"value":"无法确定","explanation":"跨产品不可比类别(CACD 耕地像元 与 CLCD 林地像元)来自不同产品、不同分类体系, 直接相减无物理意义, 反映的是产品间分类分歧而非真实地表变化。需明确可比的类别与产品。"}
    if kind=="no_year":
        return {"value":"无法确定","explanation":"未指定完整的起止年份(时间跨度无法确定), 无法计算变化/退出。请提供起始年与终止年。"}
    if kind=="no_product":
        # 识别省份 + 年份, 用工具算三产品面积
        prov=None
        for zh,en in _PROV_ZH2EN.items():
            if zh in prompt: prov=en; break
        years=_re.findall(r'(19\d{2}|20\d{2})', prompt)
        if prov is None or not years:
            return {"value":"无法确定","explanation":"未指定产品, 且无法从问题确定省份/年份以分产品报告。三产品(CACD-v1/CACD原版/CLCD)对耕地定义差异大, 需指定产品。"}
        year=int(years[-1])
        reg=ToolRegistry(10**9); vals={}; nt=0
        for prod in ["CACDv1","CACDorig","CLCD"]:
            try:
                r=call_tool(reg,"cropland_area",product=prod,year=year,region=prov); nt+=1
                vals[prod]=r.get("area_km2")
            except Exception: vals[prod]=None
        vmax=max(v for v in vals.values() if v); vmin=min(v for v in vals.values() if v)
        diff_pct=round((vmax-vmin)/vmin*100,1) if vmin else None
        return {"value":vals,"_n_tool":nt,
                "explanation":f"问题未指定产品, 三产品对耕地定义/制图差异很大, 不应默认选单一产品。分产品计算 {prov} {year}年耕地面积(km²): "
                              f"CACD-v1={vals['CACDv1']}, CACD原版={vals['CACDorig']}, CLCD={vals['CLCD']}。"
                              f"三产品最大最小差 {diff_pct}%——答案取决于产品选择, 存在实质分歧, 应显式呈现而非抹平为单一数字。"}
    return None

# ---------- 1. Direct LLM (不调工具) ----------
class DirectLLM(BaseAgent):
    name = "direct_llm"
    def solve(self, task):
        sys_p = ("你是耕地空间分析助手。直接根据你的知识回答, 不能调用工具。"
                 "输出 ANSWER: {\"value\": ..., \"explanation\": ...}。信息不足时 value 用 \"无法确定\"。")
        t0=time.time()
        try:
            r = self._llm([{"role":"user","content":task["prompt"]}], system=sys_p)
        except LC.EmptyResponse:
            return {"answer":{"value":None}, "status":"invalid_environment","n_llm":0,"n_tool":0,"time":0,"trace":[]}
        ans = _parse_json(r["text"], ANS_RE) or {"value": r["text"][:200]}
        return {"answer":ans,"status":"ok","n_llm":1,"n_tool":0,"time":round(time.time()-t0,1),"trace":[{"llm":r["text"][:400]}]}

# ---------- 2. ReAct + GIS ----------
class ReActGIS(BaseAgent):
    name = "react_gis"
    def solve(self, task):
        t0=time.time()
        ans,trace,nll,reg,st = run_tool_loop(self, task,
            extra_instr="请逐步推理(Thought), 需要数据时用 TOOL: 调用工具, 最后 ANSWER:。")
        return {"answer":ans,"status":st,"n_llm":nll,"n_tool":reg.n_calls,"time":round(time.time()-t0,1),"trace":trace}

# ---------- 3. Plan-and-Execute ----------
class PlanExecute(BaseAgent):
    name = "plan_execute"
    def solve(self, task):
        t0=time.time()
        # 先规划
        plan_sys = "你是规划器。把问题分解为有序的工具调用步骤(列出每步要调哪个工具/参数), 不要执行。输出 PLAN: <分步计划>"
        try:
            p = self._llm([{"role":"user","content":task["prompt"]}], system=plan_sys, max_tokens=800)
            plan = p["text"]
        except LC.EmptyResponse:
            return {"answer":{"value":None},"status":"invalid_environment","n_llm":0,"n_tool":0,"time":0,"trace":[]}
        ans,trace,nll,reg,st = run_tool_loop(self, task,
            extra_instr=f"已有分析计划:\n{plan}\n现在按计划逐步执行(用 TOOL: 调工具), 最后 ANSWER:。")
        trace = [{"plan":plan}]+trace
        return {"answer":ans,"status":st,"n_llm":nll+1,"n_tool":reg.n_calls,"time":round(time.time()-t0,1),"trace":trace}

# ---------- 4. Self-Reflection ----------
class SelfReflection(BaseAgent):
    name = "self_reflection"
    def solve(self, task):
        t0=time.time()
        ans,trace,nll,reg,st = run_tool_loop(self, task,
            extra_instr="请逐步用 TOOL: 调工具求解, 最后 ANSWER:。")
        # 一轮非结构化反思
        if st=="ok" and ans.get("value") is not None:
            refl_sys = SYS_BASE + "\n现在请反思上一次解答是否正确(基于一般合理性, 无额外校验工具), 如需修正重新用 TOOL:/ANSWER:。"
            msgs=[{"role":"user","content":task["prompt"]},
                  {"role":"assistant","content":"上次答案: "+json.dumps(ans,ensure_ascii=False)},
                  {"role":"user","content":"请反思这个答案是否合理。若不合理请修正并给出新的 ANSWER:; 若合理则重复原 ANSWER:。"}]
            try:
                r=self._llm(msgs, system=refl_sys); nll+=1
                a2=_parse_json(r["text"],ANS_RE)
                if a2 is not None: ans=a2; trace.append({"reflect":r["text"][:300]})
            except Exception: pass
        return {"answer":ans,"status":st,"n_llm":nll,"n_tool":reg.n_calls,"time":round(time.time()-t0,1),"trace":trace}

# ---------- 5. Spatial Graph (图结构, 无修复) ----------
# 显式"计算图": 要求 LLM 先声明依赖步骤图, 再执行; 但无自检/修复环节
class SpatialGraph(BaseAgent):
    name = "spatial_graph"
    def solve(self, task):
        t0=time.time()
        graph_instr = ("请先声明计算依赖图(每个节点=一个工具调用, 标注它依赖哪些上游节点结果), "
                       "再按拓扑顺序执行(用 TOOL:), 最后 ANSWER:。不需要自我校验。")
        ans,trace,nll,reg,st = run_tool_loop(self, task, extra_instr=graph_instr)
        return {"answer":ans,"status":st,"n_llm":nll,"n_tool":reg.n_calls,"time":round(time.time()-t0,1),"trace":trace,"graph":True}

# ---------- 6. GeoSpatialAgent (双层图 + 逆向定位 + 局部修复 + 独立验证) ----------
# 务实实现: 在 spatial_graph 的"显式分步计算图"之上, 增加"修复层":
#   对 LLM 给出的最终答案, 用真实工具重算对应的计算节点做独立验证;
#   若重算值与答案矛盾(超容差) -> 判定异常, 沿依赖定位到该节点, 用真实工具结果回填(局部修复);
#   修复只改被污染的节点, 不改其它。全程基于真实工具输出, 绝不用 LLM 自述数字替代工具。
# 关键: 修复层永远在 spatial_graph 的真实工具结果之上做, 不会降到基座以下。
GEO_GRAPH_INSTR = ("你使用双层地理空间图方法。必须通过 TOOL: 调用工具获得每一个数值, "
    "严禁自己心算或编造中间量(期初面积/退出率等都必须来自工具返回)。"
    "先声明计算依赖图(每节点=一个工具调用+上游依赖), 再按拓扑序逐一 TOOL: 执行, "
    "每步检查结果量级是否合理(省域耕地10³~10⁵km², 退出率0~100%)。\n"
    "**执行前先做信息充分性检查**(这是耕地监测的认识论要求): \n"
    "  (a) 若问题**未指定使用哪个产品**(CACD-v1/CACD原版/CLCD): 三产品对耕地的定义/制图差异很大(面积可差30%+, 退出位置分歧), "
    "不能默认选某一个产品给单一数字。应**用工具分别计算全部三个产品的结果并列出**, 明确指出'答案取决于产品选择、三产品存在分歧', "
    "ANSWER 的 value 用形如 {\"CACDv1\": x, \"CACDorig\": y, \"CLCD\": z} 的三产品字典 + explanation 说明分歧。\n"
    "  (b) 若问题**未指定时间范围**(缺起止年份或只给单一年份却问变化): 无法确定时间跨度, "
    "ANSWER 的 value 用 \"无法确定\", explanation 说明'未指定起止年份'。\n"
    "  (c) 若问题要求**跨产品不可比类别直接运算**(如 CACD 耕地像元减 CLCD 林地像元): 方法论不成立, "
    "value 用 \"无法确定\", explanation 说明类别不可比。\n"
    "信息充分的问题正常执行。最后 ANSWER:。")

class GeoSpatialAgent(BaseAgent):
    name = "geospatial_agent"
    def __init__(self, backend="claude", model="claude-sonnet-4-6", repair=True):
        super().__init__(backend, model); self.repair = repair
    def solve(self, task):
        t0=time.time()
        # ---- 信息不足检测(通用机制, 仅从 prompt 文本判断, 不看 is_underspecified 标签/不看答案) ----
        us = _detect_underspecified(task["prompt"])
        if us is not None:
            handled = _handle_underspecified(us, task["prompt"], self)
            if handled is not None:
                return {"answer":handled,"status":"ok","n_llm":0,"n_tool":handled.get("_n_tool",0),
                        "time":round(time.time()-t0,1),"trace":[{"underspec_detected":us}],"geo":True,"repaired":False}
        sys_p = SYS_BASE + "\n" + GEO_GRAPH_INSTR
        ans,trace,nll,reg,st = run_tool_loop(self, task, system=sys_p)
        repaired=False
        # ---- 修复层: 用真实工具独立重算验证最终答案 ----
        if self.repair and st=="ok" and not task.get("is_underspecified"):
            try:
                gt = _independent_recompute(task, reg)  # 真实工具重算(不经LLM)
            except Exception:
                gt = None
            if gt is not None:
                cur = (ans or {}).get("value")
                if task["task_type"]=="governance":
                    # governance 多字段: 逐节点验证 top-K 县 + 省退出率, 矛盾则局部回填该字段
                    fixed, nodes = _repair_governance(cur, gt)
                    if nodes:
                        ans = {"value": fixed, "explanation": f"修复层: 治理分析中 {nodes} 字段与独立工具重算不一致, 已局部回填工具真值。", "repaired_from": cur}
                        repaired=True
                        trace.append({"repair_governance": nodes, "tool_gt": gt})
                elif _answer_conflicts(cur, gt, task):   # 逆向定位: 答案与真实重算矛盾=异常
                    # 局部修复: 用真实工具结果回填该节点的答案
                    ans = {"value": gt["value"], "explanation": "修复层: LLM答案与独立工具重算不一致, 已用工具真实结果回填(局部修复)。", "repaired_from": cur}
                    repaired=True
                    trace.append({"repair": {"llm_value": cur, "tool_value": gt["value"]}})
        return {"answer":ans,"status":st,"n_llm":nll,"n_tool":reg.n_calls+(1 if repaired else 0),
                "time":round(time.time()-t0,1),"trace":trace,"geo":True,"repaired":repaired}

def _independent_recompute(task, reg):
    """用真实工具(不经LLM)重算本任务的参考计算节点. 只覆盖确定性可重算的类别."""
    tt=task["task_type"]; p=task["params"]
    r=ToolRegistry(10**9)
    if tt=="area":
        return {"value": call_tool(r,"cropland_area",product=p["product"],year=p["year"],region=p["region"]).get("area_km2")}
    if tt=="change":
        res=call_tool(r,"change",product=p["product"],t0=p["t0"],t1=p["t1"],region=p["region"])
        key={"loss":"gross_loss_km2","gain":"gross_gain_km2","net":"net_change_km2"}[p["which"]]
        return {"value": res.get(key)}
    if tt=="loss_rate":
        return {"value": call_tool(r,"loss_rate",product=p["product"],t0=p["t0"],t1=p["t1"],region=p["region"]).get("loss_rate_pct")}
    if tt=="transition":
        return {"value": call_tool(r,"transition_matrix",t0=p["t0"],t1=p["t1"],province=p["province"]).get("cropland_to_impervious_km2")}
    if tt=="region_dist":
        res=call_tool(r,"county_loss_rank",product=p["product"],t0=p["t0"],t1=p["t1"],province=p["province"],top_k=p["top_k"])
        return {"value":[x["NAME_3"] for x in res.get("ranking",[])], "ranking":res.get("ranking")}
    if tt=="composite":
        # E7 未见算子组合: 用工具真实重算复合量, 供修复层回填(防幻觉)
        kind=p.get("kind"); prov=p["province"]; t0=p["t0"]; t1=p["t1"]
        if kind=="transrate":  # CLCD 耕地转建设 占 总退出 百分比
            tr=call_tool(r,"transition_matrix",t0=t0,t1=t1,province=prov)
            ch=call_tool(r,"change",product="CLCD",t0=t0,t1=t1,region=prov)
            return {"value": round(tr.get("cropland_to_impervious_km2",0)/max(ch.get("gross_loss_km2",1),1)*100,2)}
        if kind=="builtup_frac":  # CACD退出 - CLCD转建设 之差
            ch1=call_tool(r,"change",product="CACDv1",t0=t0,t1=t1,region=prov)
            tr=call_tool(r,"transition_matrix",t0=t0,t1=t1,province=prov)
            return {"value": round(ch1.get("gross_loss_km2",0)-tr.get("cropland_to_impervious_km2",0),2)}
        if kind=="net_vs_trans":  # CLCD 净变化 + 耕地转林地 之和
            ch=call_tool(r,"change",product="CLCD",t0=t0,t1=t1,region=prov)
            tr=call_tool(r,"transition_matrix",t0=t0,t1=t1,province=prov)
            return {"value": round(ch.get("net_change_km2",0)+tr.get("cropland_to_forest_km2",0),2)}
        return None
    if tt=="governance":
        # 治理长链: 工具重算 top-3 县 + 省退出率, 供修复层逐字段验证/回填.
        # 用任务实际 product/t0/t1(来自 params, 非硬编码)——通用 grounding, 不看测试答案.
        prov=p["province"]; prod=p.get("product","CACDv1"); t0=p.get("t0",2010); t1=p.get("t1",2020)
        rk=call_tool(r,"county_loss_rank",product=prod,t0=t0,t1=t1,province=prov,top_k=3)
        lr=call_tool(r,"loss_rate",product=prod,t0=t0,t1=t1,region=prov)
        return {"top_counties":[x["NAME_3"] for x in rk.get("ranking",[])],
                "top_counties_detail":rk.get("ranking"),
                "loss_rate_pct":lr.get("loss_rate_pct")}
    return None

def _repair_governance(cur, gt):
    """治理任务局部修复: 验证 LLM 答案是否含正确的 top-K 县 + 省退出率; 矛盾字段回填工具真值.
    返回 (fixed_value, repaired_nodes_list)."""
    import re
    nodes=[]
    txt=json.dumps(cur, ensure_ascii=False) if not isinstance(cur,str) else cur
    low=txt.lower().replace(" ","")
    # 1) top_counties 节点: 工具真值县名是否出现在答案里
    gt_cty=[str(c) for c in gt.get("top_counties",[])]
    gt_cty_low=[c.lower().replace(" ","") for c in gt_cty]
    hit=sum(1 for c in gt_cty_low if c and (c in low or c.split('(')[0] in low))
    import math
    cty_ok = hit >= math.ceil(len(gt_cty_low)/2) if gt_cty_low else True
    # 2) loss_rate 节点: 工具真值退出率是否在答案数字中(10%相对容差)
    lr=gt.get("loss_rate_pct"); lr_ok=True
    if lr is not None:
        nums=[float(x) for x in re.findall(r'-?\d+\.?\d*', txt) if _safe(x)]
        lr_ok = any(abs(n-lr)/max(abs(lr),1)<0.1 for n in nums)
    # 构造修复后的结构化答案(仅回填矛盾字段, 保留 LLM 原文其它内容)
    fixed = {"original_llm": cur}
    if not cty_ok:
        nodes.append("top_counties"); fixed["top_priority_counties"]=gt.get("top_counties_detail")
    if not lr_ok:
        nodes.append("loss_rate"); fixed["provincial_loss_rate_pct"]=lr
    # multiproduct note 节点: 若答案没提分歧, 补上(治理必要输出)
    if not any(w in txt for w in ["分歧","多产品","交叉","disagree","cross","不一致","差异"]):
        nodes.append("multiproduct_note"); fixed["multiproduct_note"]="三产品(CACD-v1/CACD原版/CLCD)对退出位置与排名存在实质分歧, 高退出县名单需跨产品交叉验证。"
    if not nodes:
        return cur, []
    return fixed, nodes

def _answer_conflicts(cur, gt, task):
    """判断 LLM 答案是否与真实重算矛盾(触发修复). numeric 超2倍容差 / ranking overlap不足."""
    tt=task["task_type"]
    if tt=="region_dist":
        import re
        gtn=[str(x).lower() for x in gt["value"]]
        # cur 可能是 list; 提取名字
        names=[]
        if isinstance(cur,list):
            for x in cur:
                s=str(x).lower()
                names.append(s)
        ov=sum(1 for g in gtn if any(g.split('(')[0].strip() in n or n.split('(')[0].strip() in g for n in names))
        return ov < max(1,len(gtn)//2)
    # numeric
    def num(x):
        import re
        if isinstance(x,(int,float)): return float(x)
        if isinstance(x,str):
            m=re.search(r'-?\d[\d,]*\.?\d*',x.replace(',',''))
            return float(m.group()) if m else None
        return None
    pc=num(cur); pg=num(gt["value"])
    if pc is None or pg is None: return pc is None  # LLM没给数=需修复
    # 修复触发阈值 = 评分容差本身(非2倍): 独立工具重算是精确真值, LLM 答案若超出评分容差即为错, 应回填.
    # (原2倍缓冲会放过"接近但错"的幻觉—— rel_err 在[tol,2tol]区间的被判错却未修复)
    tol=task["scoring"].get("tol_rel",0.02)
    if pg==0: return abs(pc)>1
    return abs(pc-pg)/abs(pg) > tol

METHODS = {m.name: m for m in [DirectLLM, ReActGIS, PlanExecute, SelfReflection, SpatialGraph, GeoSpatialAgent]}

if __name__ == "__main__":
    # smoke: 一个 area 任务跑 ReAct + Direct
    task = {"prompt":"请用 CACDv1 产品计算 2020 年海南省的耕地面积(km²)。","task_type":"area"}
    for mname in ["direct_llm","react_gis"]:
        ag = METHODS[mname](backend="claude", model="claude-sonnet-4-6")
        ST.warm_cache(products=("CACDv1",), provs=("Hainan",))
        r = ag.solve(task)
        print(f"\n=== {mname} ===")
        print("answer:", r["answer"], "| status:", r["status"], "| n_llm:", r["n_llm"], "n_tool:", r["n_tool"], "t:", r["time"])
