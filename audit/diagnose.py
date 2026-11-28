"""E4 诊断方法: 给定计算链 + 最终结果, 判断是否异常 + 定位错误源节点.
4 方法 (实验设计 E4):
  generic_reflection    一般反思(无 grounding, 仅凭结果看起来对不对)
  independent_recompute 独立重算(用真实工具重算关键节点, 比对)
  diagnosis_no_upstream 有诊断但不做逆向上游搜索(只看末端节点)
  geospatial_agent      完整: 诊断 + 沿依赖逆向定位 + 独立重算验证
输出 {is_anomaly: bool, error_source_node_id: str|None}
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spatial_tools as ST
from spatial_tools import ToolRegistry, call_tool
import llm_client as LC

NODE_IDS = ["n1_load_t0","n2_load_t1","n3_valid","n4_change","n5_aggregate","n6_loss_rate"]

def _chain_text(case):
    lines=[]
    for n in case["chain"]:
        o = n.get("output","")
        lines.append(f"{n['id']}: op={n['op']} params={json.dumps(n['params'],ensure_ascii=False)} inputs={n['inputs']} output={json.dumps(o,ensure_ascii=False)} note={n.get('note','')}")
    return "\n".join(lines)

ANS_RE = re.compile(r'DIAG:\s*(\{.*\})', re.S)
def _parse(txt):
    m=ANS_RE.search(txt)
    if not m: 
        # 宽松兜底: 找 is_anomaly / node id
        ia = ("anomal" in txt.lower() and "not" not in txt.lower()[:txt.lower().find("anomal")]) or "异常" in txt
        nid=None
        for n in NODE_IDS:
            if n in txt: nid=n; break
        return {"is_anomaly":ia,"error_source_node_id":nid}
    s=m.group(1); depth=0;end=0
    for i,ch in enumerate(s):
        if ch=='{':depth+=1
        elif ch=='}':
            depth-=1
            if depth==0:end=i+1;break
    try: return json.loads(s[:end])
    except: return {"is_anomaly":None,"error_source_node_id":None}

SYS_DIAG = """你是地理空间计算诊断器。给你一条多步计算链(每个节点含 op/params/inputs/output/note)和最终结果。
判断该计算链是否存在计算错误(异常), 若有, 定位到最可能是错误来源的那个节点 id。
错误类型可能是: 空间参考/单位错, 栅格对齐错(原点偏移→虚假变化), 时间范围错(错年份), 类别含义错(不可比类混入),
有效观测范围错(未求两期交集), 数值一致性错(像元计数替代逐纬度积分), 空间聚合错(分母/单位错), 结果解释错(过度确定/忽略产品分歧)。
节点 id: n1_load_t0, n2_load_t1, n3_valid, n4_change, n5_aggregate, n6_loss_rate。
输出一行: DIAG: {"is_anomaly": true/false, "error_source_node_id": "<节点id或null>", "reason": "<简述>"}"""

def _llm(messages, system, model, backend):
    return LC.chat(messages, backend=backend, model=model, system=system, max_tokens=800)

class DiagAgent(object):
    def __init__(self, name, backend="claude", model="claude-sonnet-4-6"):
        self.name=name; self.backend=backend; self.model=model
    def diagnose(self, case):
        t0=time.time()
        try:
            out=self._run(case)
        except LC.EmptyResponse:
            return {"is_anomaly":None,"error_source_node_id":None,"status":"invalid_environment","time":round(time.time()-t0,1)}
        except Exception as e:
            out={"is_anomaly":None,"error_source_node_id":None,"err":str(e)[:120]}
        out["status"]=out.get("status","ok"); out["time"]=round(time.time()-t0,1)
        return out

class GenericReflection(DiagAgent):
    def _run(self, case):
        # 无 grounding: 只给链 + 结果, 让它凭合理性判断, 不允许调用工具重算
        p=(f"计算链:\n{_chain_text(case)}\n\n最终结果: {json.dumps(case['final_result'],ensure_ascii=False)}\n"
           f"请仅凭一般合理性反思该结果是否正确、哪一步可能错(不要重算, 凭经验判断)。")
        r=_llm([{"role":"user","content":p}], SYS_DIAG, self.model, self.backend)
        return _parse(r["text"])

class DiagnosisNoUpstream(DiagAgent):
    def _run(self, case):
        # 有诊断能力但只看末端节点(不逆向上游)
        p=(f"计算链:\n{_chain_text(case)}\n\n最终结果: {json.dumps(case['final_result'],ensure_ascii=False)}\n"
           f"请判断结果是否异常。若异常, 只检查最终输出节点(n6_loss_rate)本身是否合理, 不要向上游追溯。")
        r=_llm([{"role":"user","content":p}], SYS_DIAG, self.model, self.backend)
        d=_parse(r["text"])
        # 限制: 强制定位到末端(模拟无上游搜索)
        if d.get("is_anomaly") and d.get("error_source_node_id") not in (None,"n6_loss_rate"):
            d["error_source_node_id"]="n6_loss_rate"
        return d

TOL=0.05  # grounded 一致性容差: 节点output与独立工具重算相对误差>5% 才算冲突

def _grounded_node_checks(case, gt):
    """用真实工具重算逐节点核对, 返回 (anomaly_grounded, conflict_nodes, interp_flag).
    anomaly 严格由工具证据判定(数值冲突 OR 解释层标记), 不让 LLM 凭空判。"""
    cur=case["final_result"].get("loss_rate_pct")
    gl=case["final_result"].get("gross_loss_km2")
    conflicts=[]
    # n4_change: gross_loss vs 重算
    if gl is not None and gt.get("gross_loss_km2") is not None:
        if abs(gl-gt["gross_loss_km2"])/max(abs(gt["gross_loss_km2"]),1)>TOL:
            conflicts.append("n4_change")
    # n5_aggregate: base_area vs 重算
    for n in case["chain"]:
        if n["id"]=="n5_aggregate" and n.get("output",{}).get("base_area_km2") is not None:
            b=n["output"]["base_area_km2"]
            if gt.get("base_area_km2") is not None and abs(b-gt["base_area_km2"])/max(abs(gt["base_area_km2"]),1)>TOL:
                conflicts.append("n5_aggregate")
    # n6_loss_rate: 最终 loss_rate vs 重算
    if cur is not None and gt.get("loss_rate_pct") is not None:
        if abs(cur-gt["loss_rate_pct"])/max(abs(gt["loss_rate_pct"]),1)>TOL:
            if not conflicts: conflicts.append("n6_loss_rate")  # 末端冲突但上游都对→末端/聚合
    elif cur is None:
        conflicts.append("n6_loss_rate")
    # 解释层错误标记(result_interpretation 类): 数值对但解释过度确定
    interp = case["final_result"].get("interpretation_error") is not None
    anomaly = bool(conflicts) or interp
    return anomaly, conflicts, interp

class IndependentRecompute(DiagAgent):
    def _run(self, case):
        # grounded: 工具独立重算判异常(确定性), 仅当异常时用LLM定位
        reg=ToolRegistry(10**9)
        gt=call_tool(reg,"change",product=case["product"],t0=case["t0"],t1=case["t1"],region=case["province"])
        anomaly, conflicts, interp = _grounded_node_checks(case, gt)
        if not anomaly:
            return {"is_anomaly":False,"error_source_node_id":None}  # 工具一致→判正常, 不problLLM
        # 异常: 独立重算指明冲突节点; LLM 辅助定位(但 grounded 冲突优先)
        src = conflicts[0] if conflicts else ("n6_loss_rate" if interp else None)
        return {"is_anomaly":True,"error_source_node_id":src}

def grounded_localize_source(case, gt, conflicts, interp, backend, model):
    """共享定位逻辑(E4 诊断 + E5 GeoFullV 复用, 保持全栈一致):
    逐节点独立验证 → 结论性则直接定位 → 否则 LLM 逆向上游搜索(用 note/params 线索).
    返回 error_source_node_id."""
    verify = _verify_nodes(case, gt)
    conclusive = _conclusive_localize(verify)
    if conclusive:
        return conclusive
    if interp and not conflicts:
        return "n6_loss_rate"
    vtxt = ", ".join(f"{n}={verify.get(n,'?')}" for n in NODE_IDS)
    p=(f"计算链:\n{_chain_text(case)}\n\n"
       f"独立工具重算: loss_rate={gt.get('loss_rate_pct')}, gross_loss={gt.get('gross_loss_km2')}, base_area={gt.get('base_area_km2')}。\n"
       f"最终结果: {json.dumps(case['final_result'],ensure_ascii=False)}。\n"
       f"**逐节点独立验证**(工具重算比对): {vtxt}\n"
       f"已确认异常(冲突节点: {conflicts})。冲突表现在下游节点, 但真正错误源可能在更上游(数值无法直接验证的节点)。\n"
       f"**请沿依赖逆向上游追溯, 结合各节点 op/params/note 判断最上游错误源**:\n"
       f"  · note 显示栅格原点偏移/对齐未校正 → n3_valid; · note 显示误用错误年份 → n2_load_t1;\n"
       f"  · note 显示类别映射含不可比类/含灌木误并 → **n1_load_t0**(类别含义错, 源头在载入时的类别定义);\n"
       f"  · note 显示未求两期有效范围交集 → n3_valid; · note 显示像元计数未逐纬度积分/单位错 → n5_aggregate(聚合本身);\n"
       f"区分关键: 若是**类别映射/类别定义**错(base_area 偏但源于错误的耕地类别判定)→ 定位 n1_load_t0; "
       f"若是**聚合方法/单位**错(面积计算方式错)→ 定位 n5_aggregate。\n"
       f"定位到最上游的真实错误来源节点(不是错误表现的下游节点)。")
    try:
        r=_llm([{"role":"user","content":p}], SYS_DIAG, model, backend)
        d=_parse(r["text"])
    except Exception:
        d={}
    src = d.get("error_source_node_id")
    if src not in NODE_IDS:
        src = conflicts[0] if conflicts else None
    return src

class GeoDiagnose(DiagAgent):
    def _run(self, case):
        # 完整: grounded异常检测 + 共享定位逻辑(逐节点验证+逆向上游搜索)
        reg=ToolRegistry(10**9)
        gt=call_tool(reg,"change",product=case["product"],t0=case["t0"],t1=case["t1"],region=case["province"])
        anomaly, conflicts, interp = _grounded_node_checks(case, gt)
        if not anomaly:
            return {"is_anomaly":False,"error_source_node_id":None}  # 工具一致→正常, 不误报
        src = grounded_localize_source(case, gt, conflicts, interp, self.backend, self.model)
        return {"is_anomaly":True,"error_source_node_id":src}

# 节点上游依赖
_UPSTREAM={"n6_loss_rate":["n5_aggregate","n4_change"],"n5_aggregate":["n4_change"],
           "n4_change":["n3_valid"],"n3_valid":["n1_load_t0","n2_load_t1"],
           "n1_load_t0":[],"n2_load_t1":[]}

def _verify_nodes(case, gt):
    """逐节点 output vs 独立重算, 返回 {node: OK/CONFLICT/UNKNOWN}."""
    v={}
    outs={n["id"]:n.get("output",{}) for n in case["chain"]}
    def rel(a,b): return abs(a-b)/max(abs(b),1e-9)
    # n4: gross_loss
    o4=outs.get("n4_change",{})
    if o4.get("gross_loss_km2") is not None and gt.get("gross_loss_km2") is not None:
        v["n4_change"]="CONFLICT" if rel(o4["gross_loss_km2"],gt["gross_loss_km2"])>TOL else "OK"
    # n5: base_area
    o5=outs.get("n5_aggregate",{})
    if o5.get("base_area_km2") is not None and gt.get("base_area_km2") is not None:
        v["n5_aggregate"]="CONFLICT" if rel(o5["base_area_km2"],gt["base_area_km2"])>TOL else "OK"
    # n6: loss_rate
    o6=outs.get("n6_loss_rate",{}); cur=case["final_result"].get("loss_rate_pct")
    lr6=o6.get("loss_rate_pct", cur)
    if lr6 is not None and gt.get("loss_rate_pct") is not None:
        v["n6_loss_rate"]="CONFLICT" if rel(lr6,gt["loss_rate_pct"])>TOL else "OK"
    # n1/n2/n3: 无直接数值输出, 从下游推断(若 n4 CONFLICT 但 n5/n6 的"额外错误"需 n3 等)
    # 用 params/note 标记作为线索, 默认 UNKNOWN
    for n in ["n1_load_t0","n2_load_t1","n3_valid"]:
        v.setdefault(n,"UNKNOWN")
    return v

def _conclusive_localize(verify):
    """结论性 grounded 定位: 仅 n6 冲突且 n5/n4 均 OK → 误差在退出率/分母计算(n6)引入(spatial_aggregation).
    n5 冲突(base_area 异常)不结论——可能源于 n5 本身(numeric_consistency 单位/积分)或 n1(category_meaning 类别映射),
    两者 note 不同, 交 LLM 用 note/params 线索区分。n4 冲突(真源在不可验证上游)同样交 LLM。
    """
    if verify.get("n6_loss_rate")=="CONFLICT" and verify.get("n5_aggregate")=="OK" and verify.get("n4_change")=="OK":
        return "n6_loss_rate"
    return None

DIAG_METHODS={"generic_reflection":GenericReflection,"diagnosis_no_upstream":DiagnosisNoUpstream,
              "independent_recompute":IndependentRecompute,"geospatial_agent":GeoDiagnose}
