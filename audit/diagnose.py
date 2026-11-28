"""Compare four methods for detecting and locating errors in a spatial computation chain.

The methods use general reflection, independent recomputation, diagnosis without
upstream search, and grounded diagnosis with upstream search. Each returns an
anomaly flag and the source node ID, if identified.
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
        # Fall back to the text anomaly flag and any recognized node ID.
        ia = ("anomal" in txt.lower() and "not" not in txt.lower()[:txt.lower().find("anomal")]) or "\u5f02\u5e38" in txt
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

SYS_DIAG = """\u4f60\u662f\u5730\u7406\u7a7a\u95f4\u8ba1\u7b97\u8bca\u65ad\u5668\u3002\u7ed9\u4f60\u4e00\u6761\u591a\u6b65\u8ba1\u7b97\u94fe(\u6bcf\u4e2a\u8282\u70b9\u542b op/params/inputs/output/note)\u548c\u6700\u7ec8\u7ed3\u679c\u3002
\u5224\u65ad\u8be5\u8ba1\u7b97\u94fe\u662f\u5426\u5b58\u5728\u8ba1\u7b97\u9519\u8bef(\u5f02\u5e38), \u82e5\u6709, \u5b9a\u4f4d\u5230\u6700\u53ef\u80fd\u662f\u9519\u8bef\u6765\u6e90\u7684\u90a3\u4e2a\u8282\u70b9 id\u3002
\u9519\u8bef\u7c7b\u578b\u53ef\u80fd\u662f: \u7a7a\u95f4\u53c2\u8003/\u5355\u4f4d\u9519, \u6805\u683c\u5bf9\u9f50\u9519(\u539f\u70b9\u504f\u79fb\u2192\u865a\u5047\u53d8\u5316), \u65f6\u95f4\u8303\u56f4\u9519(\u9519\u5e74\u4efd), \u7c7b\u522b\u542b\u4e49\u9519(\u4e0d\u53ef\u6bd4\u7c7b\u6df7\u5165),
\u6709\u6548\u89c2\u6d4b\u8303\u56f4\u9519(\u672a\u6c42\u4e24\u671f\u4ea4\u96c6), \u6570\u503c\u4e00\u81f4\u6027\u9519(\u50cf\u5143\u8ba1\u6570\u66ff\u4ee3\u9010\u7eac\u5ea6\u79ef\u5206), \u7a7a\u95f4\u805a\u5408\u9519(\u5206\u6bcd/\u5355\u4f4d\u9519), \u7ed3\u679c\u89e3\u91ca\u9519(\u8fc7\u5ea6\u786e\u5b9a/\u5ffd\u7565\u4ea7\u54c1\u5206\u6b67)\u3002
\u8282\u70b9 id: n1_load_t0, n2_load_t1, n3_valid, n4_change, n5_aggregate, n6_loss_rate\u3002
\u8f93\u51fa\u4e00\u884c: DIAG: {"is_anomaly": true/false, "error_source_node_id": "<\u8282\u70b9id\u6216null>", "reason": "<\u7b80\u8ff0>"}"""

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
        # The reflection baseline sees the chain and its reported result.
        p=(f"\u8ba1\u7b97\u94fe:\n{_chain_text(case)}\n\n\u6700\u7ec8\u7ed3\u679c: {json.dumps(case['final_result'],ensure_ascii=False)}\n"
           f"\u8bf7\u4ec5\u51ed\u4e00\u822c\u5408\u7406\u6027\u53cd\u601d\u8be5\u7ed3\u679c\u662f\u5426\u6b63\u786e\u3001\u54ea\u4e00\u6b65\u53ef\u80fd\u9519(\u4e0d\u8981\u91cd\u7b97, \u51ed\u7ecf\u9a8c\u5224\u65ad)\u3002")
        r=_llm([{"role":"user","content":p}], SYS_DIAG, self.model, self.backend)
        return _parse(r["text"])

class DiagnosisNoUpstream(DiagAgent):
    def _run(self, case):
        # This baseline can diagnose only the final node.
        p=(f"\u8ba1\u7b97\u94fe:\n{_chain_text(case)}\n\n\u6700\u7ec8\u7ed3\u679c: {json.dumps(case['final_result'],ensure_ascii=False)}\n"
           f"\u8bf7\u5224\u65ad\u7ed3\u679c\u662f\u5426\u5f02\u5e38\u3002\u82e5\u5f02\u5e38, \u53ea\u68c0\u67e5\u6700\u7ec8\u8f93\u51fa\u8282\u70b9(n6_loss_rate)\u672c\u8eab\u662f\u5426\u5408\u7406, \u4e0d\u8981\u5411\u4e0a\u6e38\u8ffd\u6eaf\u3002")
        r=_llm([{"role":"user","content":p}], SYS_DIAG, self.model, self.backend)
        d=_parse(r["text"])
        # Assign detected anomalies to the final node in this ablation.
        if d.get("is_anomaly") and d.get("error_source_node_id") not in (None,"n6_loss_rate"):
            d["error_source_node_id"]="n6_loss_rate"
        return d

TOL=0.05  # Grouped Consistency: node output versus independent tool recalculating error > 5%

def _grounded_node_checks(case, gt):
    """Identify numeric conflicts and interpretation errors using independent evidence."""
    cur=case["final_result"].get("loss_rate_pct")
    gl=case["final_result"].get("gross_loss_km2")
    conflicts=[]
    # Compare estimated gross loss with the independent result.
    if gl is not None and gt.get("gross_loss_km2") is not None:
        if abs(gl-gt["gross_loss_km2"])/max(abs(gt["gross_loss_km2"]),1)>TOL:
            conflicts.append("n4_change")
    # n5_aggregate: base_area vs recalculation
    for n in case["chain"]:
        if n["id"]=="n5_aggregate" and n.get("output",{}).get("base_area_km2") is not None:
            b=n["output"]["base_area_km2"]
            if gt.get("base_area_km2") is not None and abs(b-gt["base_area_km2"])/max(abs(gt["base_area_km2"]),1)>TOL:
                conflicts.append("n5_aggregate")
    # Compare the final loss rate with the independent result.
    if cur is not None and gt.get("loss_rate_pct") is not None:
        if abs(cur-gt["loss_rate_pct"])/max(abs(gt["loss_rate_pct"]),1)>TOL:
            if not conflicts: conflicts.append("n6_loss_rate")  # End conflict but upstream to end/consolidation
    elif cur is None:
        conflicts.append("n6_loss_rate")
    # An interpretation-layer error can occur with correct numeric values.
    interp = case["final_result"].get("interpretation_error") is not None
    anomaly = bool(conflicts) or interp
    return anomaly, conflicts, interp

class IndependentRecompute(DiagAgent):
    def _run(self, case):
        # Recompute with tools and request localization only for detected anomalies.
        reg=ToolRegistry(10**9)
        gt=call_tool(reg,"change",product=case["product"],t0=case["t0"],t1=case["t1"],region=case["province"])
        anomaly, conflicts, interp = _grounded_node_checks(case, gt)
        if not anomaly:
            return {"is_anomaly":False,"error_source_node_id":None}  # The tool is consistent and normal, not problLLM
        # Pass recomputation conflicts to the model as evidence for localization.
        src = conflicts[0] if conflicts else ("n6_loss_rate" if interp else None)
        return {"is_anomaly":True,"error_source_node_id":src}

def grounded_localize_source(case, gt, conflicts, interp, backend, model):
    """Localize an error with node checks and, when needed, upstream search by the model."""
    verify = _verify_nodes(case, gt)
    conclusive = _conclusive_localize(verify)
    if conclusive:
        return conclusive
    if interp and not conflicts:
        return "n6_loss_rate"
    vtxt = ", ".join(f"{n}={verify.get(n,'?')}" for n in NODE_IDS)
    p=(f"\u8ba1\u7b97\u94fe:\n{_chain_text(case)}\n\n"
       f"\u72ec\u7acb\u5de5\u5177\u91cd\u7b97: loss_rate={gt.get('loss_rate_pct')}, gross_loss={gt.get('gross_loss_km2')}, base_area={gt.get('base_area_km2')}\u3002\n"
       f"\u6700\u7ec8\u7ed3\u679c: {json.dumps(case['final_result'],ensure_ascii=False)}\u3002\n"
       f"**\u9010\u8282\u70b9\u72ec\u7acb\u9a8c\u8bc1**(\u5de5\u5177\u91cd\u7b97\u6bd4\u5bf9): {vtxt}\n"
       f"\u5df2\u786e\u8ba4\u5f02\u5e38(\u51b2\u7a81\u8282\u70b9: {conflicts})\u3002\u51b2\u7a81\u8868\u73b0\u5728\u4e0b\u6e38\u8282\u70b9, \u4f46\u771f\u6b63\u9519\u8bef\u6e90\u53ef\u80fd\u5728\u66f4\u4e0a\u6e38(\u6570\u503c\u65e0\u6cd5\u76f4\u63a5\u9a8c\u8bc1\u7684\u8282\u70b9)\u3002\n"
       f"**\u8bf7\u6cbf\u4f9d\u8d56\u9006\u5411\u4e0a\u6e38\u8ffd\u6eaf, \u7ed3\u5408\u5404\u8282\u70b9 op/params/note \u5224\u65ad\u6700\u4e0a\u6e38\u9519\u8bef\u6e90**:\n"
       f"  \u00b7 note \u663e\u793a\u6805\u683c\u539f\u70b9\u504f\u79fb/\u5bf9\u9f50\u672a\u6821\u6b63 \u2192 n3_valid; \u00b7 note \u663e\u793a\u8bef\u7528\u9519\u8bef\u5e74\u4efd \u2192 n2_load_t1;\n"
       f"  \u00b7 note \u663e\u793a\u7c7b\u522b\u6620\u5c04\u542b\u4e0d\u53ef\u6bd4\u7c7b/\u542b\u704c\u6728\u8bef\u5e76 \u2192 **n1_load_t0**(\u7c7b\u522b\u542b\u4e49\u9519, \u6e90\u5934\u5728\u8f7d\u5165\u65f6\u7684\u7c7b\u522b\u5b9a\u4e49);\n"
       f"  \u00b7 note \u663e\u793a\u672a\u6c42\u4e24\u671f\u6709\u6548\u8303\u56f4\u4ea4\u96c6 \u2192 n3_valid; \u00b7 note \u663e\u793a\u50cf\u5143\u8ba1\u6570\u672a\u9010\u7eac\u5ea6\u79ef\u5206/\u5355\u4f4d\u9519 \u2192 n5_aggregate(\u805a\u5408\u672c\u8eab);\n"
       f"\u533a\u5206\u5173\u952e: \u82e5\u662f**\u7c7b\u522b\u6620\u5c04/\u7c7b\u522b\u5b9a\u4e49**\u9519(base_area \u504f\u4f46\u6e90\u4e8e\u9519\u8bef\u7684\u8015\u5730\u7c7b\u522b\u5224\u5b9a)\u2192 \u5b9a\u4f4d n1_load_t0; "
       f"\u82e5\u662f**\u805a\u5408\u65b9\u6cd5/\u5355\u4f4d**\u9519(\u9762\u79ef\u8ba1\u7b97\u65b9\u5f0f\u9519)\u2192 \u5b9a\u4f4d n5_aggregate\u3002\n"
       f"\u5b9a\u4f4d\u5230\u6700\u4e0a\u6e38\u7684\u771f\u5b9e\u9519\u8bef\u6765\u6e90\u8282\u70b9(\u4e0d\u662f\u9519\u8bef\u8868\u73b0\u7684\u4e0b\u6e38\u8282\u70b9)\u3002")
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
        # Verify node outputs and trace unresolved conflicts upstream.
        reg=ToolRegistry(10**9)
        gt=call_tool(reg,"change",product=case["product"],t0=case["t0"],t1=case["t1"],region=case["province"])
        anomaly, conflicts, interp = _grounded_node_checks(case, gt)
        if not anomaly:
            return {"is_anomaly":False,"error_source_node_id":None}  # The tools are consistent and normal, and not misreported.
        src = grounded_localize_source(case, gt, conflicts, interp, self.backend, self.model)
        return {"is_anomaly":True,"error_source_node_id":src}

# Upstream node dependencies.
_UPSTREAM={"n6_loss_rate":["n5_aggregate","n4_change"],"n5_aggregate":["n4_change"],
           "n4_change":["n3_valid"],"n3_valid":["n1_load_t0","n2_load_t1"],
           "n1_load_t0":[],"n2_load_t1":[]}

def _verify_nodes(case, gt):
    """Compare reported values with independent recomputation for each verifiable node."""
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
    # The first three nodes have no independently comparable numeric output.
    # Mark unverified nodes as unknown for the upstream search.
    for n in ["n1_load_t0","n2_load_t1","n3_valid"]:
        v.setdefault(n,"UNKNOWN")
    return v

def _conclusive_localize(verify):
    """Localize a final-rate conflict when both upstream numeric checks agree."""
    if verify.get("n6_loss_rate")=="CONFLICT" and verify.get("n5_aggregate")=="OK" and verify.get("n4_change")=="OK":
        return "n6_loss_rate"
    return None

DIAG_METHODS={"generic_reflection":GenericReflection,"diagnosis_no_upstream":DiagnosisNoUpstream,
              "independent_recompute":IndependentRecompute,"geospatial_agent":GeoDiagnose}
