"""GeoSpatialAgent v2 (geo_v2) -- fair-protocol version.

Fairness contract (enforced here AND in eval/run_fair.py):
  * solve() receives ONLY {"id", "prompt"}. It asserts that no other field (params / reference / scoring /
    is_underspecified / task_type / semantic_key / ...) is present.
  * Every parameter used for tool calls -- in the solve stage and in the repair layer's independent
    recompute -- is extracted by the agent itself from the prompt TEXT (LLM extraction cross-checked
    against a rule parser; any value not literally grounded in the prompt is rejected).
  * No fixed text / keywords are injected into answers. Multi-product statements are written by the LLM
    from actual tool results on all three products.
  * Same tool set as baselines (infra/spatial_tools.py, unchanged; only call_tool / TOOL_SCHEMAS used).
  * No per-id / per-question special cases.

Structured flow:
  1. PARSE   : LLM spec extraction + rule parser -> reconciled, prompt-grounded spec.
  2. GATE    : spec says info missing / incomparable -> abstain (LLM-written) ;
               only product missing -> run tool on all 3 products, LLM explains the divergence.
  3. SOLVE   : LLM tool loop. Hallucination guards (always on): an ANSWER given with zero tool calls is
               rejected and the model is forced to call tools; a message containing TOOL: lines is
               treated as tool calls (any answer/"results" written after them are discarded).
  4. REPAIR  : (switch `repair`) independent recompute with tools using the parsed spec -> compare with the
               answer -> locally back-fill only the conflicting node(s); governance: if the solve stage did
               not actually compare the three products with tools, run the comparison and let the LLM
               rewrite only the cross-product field from those results; explanation numbers that cannot be
               traced to any tool return value are replaced by the tool-call provenance.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, re, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_agent import BaseAgent, _parse_json, ANS_RE, SYS_BASE, MAX_LLM, WALL_S
from spatial_tools import ToolRegistry, call_tool
import llm_client as LC

ALLOWED_TASK_KEYS = {"id", "prompt"}
FORBIDDEN_TASK_KEYS = ("params", "reference", "scoring", "is_underspecified", "task_type", "semantic_key",
                       "required_operators", "province", "gen_setting")

PRODUCTS = ["CACDv1", "CACDorig", "CLCD"]
PROV_ZH2EN = {"\u6d77\u5357": "Hainan", "\u5e7f\u4e1c": "Guangdong", "\u6c5f\u897f": "Jiangxi", "\u5e7f\u897f": "Guangxi"}
PROV_EN2ZH = {v: k for k, v in PROV_ZH2EN.items()}
VALID_YEARS = {1990, 2000, 2010, 2020, 2021}
INTENTS = ["area", "change_loss", "change_gain", "change_net", "loss_rate", "county_rank",
           "transition_to_impervious", "governance", "other"]
NEEDS = {"area": ["product", "year", "region"],
         "change_loss": ["product", "t0", "t1", "region"], "change_gain": ["product", "t0", "t1", "region"],
         "change_net": ["product", "t0", "t1", "region"], "loss_rate": ["product", "t0", "t1", "region"],
         "county_rank": ["product", "t0", "t1", "region", "top_k"],
         "transition_to_impervious": ["t0", "t1", "region"],
         "governance": ["product", "t0", "t1", "region"], "other": []}


def assert_prompt_only(task):
    assert isinstance(task, dict) or hasattr(task, "keys"), "task view must be a mapping"
    keys = set(task.keys())
    assert keys == ALLOWED_TASK_KEYS, f"geo_v2 must only see id+prompt, got {sorted(keys)}"
    for k in FORBIDDEN_TASK_KEYS:
        assert k not in keys, f"forbidden field visible to the agent ({k})"


# ---------------------------------------------------------------- 1. PARSE
def rule_parse(prompt):
    p = prompt
    prods = []
    if re.search(r'CACD\s*[-_ ]?\s*v1', p, re.I): prods.append("CACDv1")
    if re.search('CACD\\s*[-_ ]?\\s*(\u539f\u7248|orig)', p, re.I): prods.append("CACDorig")
    if re.search(r'CLCD', p, re.I): prods.append("CLCD")
    bare_cacd = bool(re.search('CACD(?!\\s*[-_ ]?\\s*(v1|\u539f\u7248|orig))', p, re.I))
    provs = []
    for m in re.finditer('(\u6d77\u5357|\u5e7f\u4e1c|\u6c5f\u897f|\u5e7f\u897f|Hainan|Guangdong|Jiangxi|Guangxi)', p):
        en = PROV_ZH2EN.get(m.group(1), m.group(1))
        if en not in provs: provs.append(en)
    years = []
    for y in re.findall(r'(?<!\d)(19\d{2}|20\d{2})(?!\d)', p):
        y = int(y)
        if y not in years: years.append(y)
    m = re.search('(\\d+)\\s*\u4e2a(\u53bf|\u533a\u53bf|\u53bf\u533a)', p) or re.search('(?:\u524d|top\\s*-?)\\s*(\\d+)', p, re.I)
    top_k = int(m.group(1)) if m else None
    # keyword intent (cross-check only)
    if any(w in p for w in ["\u8f6c\u4e3a\u5efa\u8bbe", "\u4e0d\u900f\u6c34", "\u8f6c\u5efa\u8bbe"]): ri = "transition_to_impervious"
    elif any(w in p for w in ["\u4f18\u5148\u6838\u67e5", "\u8015\u5730\u4fdd\u62a4\u5206\u6790", "\u4ea4\u53c9\u9a8c\u8bc1"]): ri = "governance"
    elif "\u53bf" in p and any(w in p for w in ["\u6700\u9ad8", "\u6392\u540d", "\u6392\u5e8f", "\u964d\u5e8f"]): ri = "county_rank"
    elif "\u9000\u51fa\u7387" in p: ri = "loss_rate"
    elif "\u51c0\u53d8\u5316" in p or "net change" in p.lower(): ri = "change_net"
    elif "\u65b0\u589e" in p or "gross gain" in p.lower(): ri = "change_gain"
    elif "\u9000\u51fa" in p or "gross loss" in p.lower(): ri = "change_loss"
    elif "\u8015\u5730\u9762\u79ef" in p or "\u9762\u79ef" in p: ri = "area"
    else: ri = "other"
    return {"products": prods, "bare_cacd": bare_cacd, "provinces": provs, "years": years,
            "top_k": top_k, "intent": ri}


PARSE_SYS = """\u4f60\u662f\u9898\u9762\u89e3\u6790\u5668\u3002\u53ea\u6839\u636e\u9898\u76ee\u6587\u672c\u62bd\u53d6\u7ed3\u6784\u5316\u53c2\u6570, \u4e0d\u8981\u56de\u7b54\u95ee\u9898, \u4e0d\u8981\u8865\u5168\u9898\u76ee\u6ca1\u6709\u5199\u51fa\u7684\u4fe1\u606f\u3002
\u53ea\u8f93\u51fa\u4e00\u4e2a JSON \u5bf9\u8c61, \u5b57\u6bb5:
{"intent": "area|change_loss|change_gain|change_net|loss_rate|county_rank|transition_to_impervious|governance|other",
 "product": "CACDv1|CACDorig|CLCD|null",
 "region": "\u6d77\u5357|\u5e7f\u4e1c|\u6c5f\u897f|\u5e7f\u897f|null",
 "year": \u6574\u6570\u6216null, "t0": \u6574\u6570\u6216null, "t1": \u6574\u6570\u6216null, "top_k": \u6574\u6570\u6216null,
 "missing": [],
 "incomparable": false,
 "reason": "\u4e00\u53e5\u8bdd"}
\u8bf4\u660e:
- intent: area=\u67d0\u5e74\u8015\u5730\u9762\u79ef; change_loss/change_gain/change_net=\u65f6\u6bb5\u5185\u8015\u5730\u9000\u51fa(gross loss)/\u65b0\u589e(gross gain)/\u51c0\u53d8\u5316\u9762\u79ef;
  loss_rate=\u8015\u5730\u9000\u51fa\u7387; county_rank=\u53bf\u57df\u9000\u51fa\u7387\u6392\u540d; transition_to_impervious=\u8015\u5730\u8f6c\u4e3a\u5efa\u8bbe\u7528\u5730(\u4e0d\u900f\u6c34\u9762)\u9762\u79ef;
  governance=\u7efc\u5408\u6cbb\u7406\u5206\u6790(\u4f18\u5148\u6838\u67e5\u53bf+\u6574\u4f53\u9000\u51fa\u7387+\u662f\u5426\u9700\u591a\u4ea7\u54c1\u4ea4\u53c9\u9a8c\u8bc1\u7b49\u591a\u9879\u8f93\u51fa); other=\u5176\u5b83\u3002
- product: \u9898\u76ee\u660e\u786e\u6307\u5b9a\u7684\u6570\u636e\u4ea7\u54c1\u3002CACD-v1→CACDv1, CACD \u539f\u7248→CACDorig, CLCD→CLCD\u3002\u9898\u76ee\u6ca1\u5199\u4ea7\u54c1\u5c31\u586b null, \u4e0d\u8981\u731c\u3002
- year \u7528\u4e8e\u5355\u5e74\u4efd\u95ee\u9898; t0/t1 \u7528\u4e8e\u65f6\u6bb5\u95ee\u9898(\u8d77\u59cb\u5e74/\u7ec8\u6b62\u5e74)\u3002\u9898\u76ee\u6ca1\u5199\u7684\u5e74\u4efd\u586b null, \u4e0d\u8981\u731c\u3002
- missing: \u56de\u7b54\u8fd9\u9053\u9898\u6240\u5fc5\u9700\u3001\u4f46\u9898\u76ee\u6ca1\u6709\u7ed9\u51fa\u7684\u4fe1\u606f, \u53d6\u503c\u53ef\u4e3a "product" / "year" / "start_year" / "end_year" / "region"\u3002\u4fe1\u606f\u9f50\u5168\u5219\u4e3a []\u3002
- incomparable: \u9898\u76ee\u662f\u5426\u8981\u6c42\u628a\u4e0d\u540c\u4ea7\u54c1\u3001\u4e0d\u540c\u5730\u7c7b\u7684\u91cf\u76f4\u63a5\u505a\u8fd0\u7b97(\u4f8b\u5982\u4e00\u4e2a\u4ea7\u54c1\u7684\u67d0\u7c7b\u50cf\u5143\u51cf\u53e6\u4e00\u4e2a\u4ea7\u54c1\u7684\u53e6\u4e00\u7c7b\u50cf\u5143), \u8fd9\u79cd\u8fd0\u7b97\u5728\u65b9\u6cd5\u4e0a\u4e0d\u6210\u7acb\u3002"""


def _first_json_obj(txt):
    s = txt.find("{")
    if s < 0: return None
    depth = 0
    for i in range(s, len(txt)):
        if txt[i] == "{": depth += 1
        elif txt[i] == "}":
            depth -= 1
            if depth == 0:
                try: return json.loads(txt[s:i + 1])
                except Exception: return None
    return None


def _norm_prod(x):
    if not x: return None
    s = str(x).replace(" ", "").replace("-", "").lower()
    if s in ("cacdv1",): return "CACDv1"
    if s in ("cacdorig", "cacd\u539f\u7248", "cacdoriginal"): return "CACDorig"
    if s == "clcd": return "CLCD"
    return None


def _norm_region(x):
    if not x: return None
    x = str(x).replace("\u7701", "").strip()
    if x in PROV_ZH2EN: return PROV_ZH2EN[x]
    if x in PROV_EN2ZH: return x
    return None


def _int_or_none(x):
    try: return int(x)
    except Exception: return None


def reconcile(llm_spec, rp):
    """Merge LLM extraction with rule parse. Every value must be grounded in the prompt text."""
    L = llm_spec or {}
    notes = []
    intent = L.get("intent") if L.get("intent") in INTENTS else None
    if intent is None:
        intent = rp["intent"]; notes.append("intent_from_rule")
    elif intent != rp["intent"]:
        notes.append(f"intent_disagree(llm={intent},rule={rp['intent']})")
    # product
    lp = _norm_prod(L.get("product"))
    if len(rp["products"]) == 1:
        product = rp["products"][0]
        if lp and lp != product: notes.append("product_llm_overridden_by_text")
    elif len(rp["products"]) > 1:
        product = lp if lp in rp["products"] else None
    else:
        product = lp if (lp and rp["bare_cacd"] and lp.startswith("CACD")) else None
        if lp and product is None: notes.append("product_llm_not_in_text_rejected")
    # region
    lr = _norm_region(L.get("region"))
    if len(rp["provinces"]) == 1: region = rp["provinces"][0]
    elif lr in rp["provinces"]: region = lr
    else: region = None
    # years: must literally appear in prompt
    ys = rp["years"]
    year = _int_or_none(L.get("year")); t0 = _int_or_none(L.get("t0")); t1 = _int_or_none(L.get("t1"))
    if year not in ys: year = None
    if t0 not in ys: t0 = None
    if t1 not in ys: t1 = None
    if intent == "area":
        if year is None and len(ys) == 1: year = ys[0]
    else:
        if (t0 is None or t1 is None) and len(ys) >= 2:
            t0, t1 = ys[0], ys[1]; notes.append("years_from_rule")
        if t0 is not None and t1 is not None and t0 == t1: t1 = None
        if t0 is not None and t1 is not None and t0 > t1: t0, t1 = t1, t0
    top_k = rp["top_k"] if rp["top_k"] else _int_or_none(L.get("top_k"))
    spec = {"intent": intent, "product": product, "region": region, "year": year, "t0": t0, "t1": t1,
            "top_k": top_k}
    if intent == "transition_to_impervious": spec["product"] = "CLCD"
    # missing = required fields not grounded
    miss = []
    for f in NEEDS.get(intent, []):
        if spec.get(f) is None:
            if f == "t1": miss.append("end_year")
            elif f == "t0": miss.append("start_year")
            else: miss.append(f)
    # LLM-declared missing items are only kept if the rule parse confirms they are absent
    for m in (L.get("missing") or []):
        m = str(m)
        if m == "product" and not rp["products"] and not rp["bare_cacd"] and m not in miss: miss.append(m)
        if m in ("year", "start_year", "end_year") and len(ys) < (1 if intent == "area" else 2) and m not in miss:
            miss.append(m)
        if m == "region" and not rp["provinces"] and m not in miss: miss.append(m)
    incomparable = bool(L.get("incomparable")) and (len(rp["products"]) + (1 if rp["bare_cacd"] else 0) >= 2)
    spec["missing"] = miss; spec["incomparable"] = incomparable; spec["notes"] = notes
    spec["llm_reason"] = str(L.get("reason", ""))[:200]
    return spec


# ---------------------------------------------------------------- tool helpers
def _tool_for(spec, product=None):
    """Return (tool_name, args, value_key) for the spec's main quantity."""
    it = spec["intent"]; prod = product or spec["product"]; reg = PROV_EN2ZH.get(spec["region"], spec["region"])
    if it == "area": return "cropland_area", {"product": prod, "year": spec["year"], "region": reg}, "area_km2"
    if it in ("change_loss", "change_gain", "change_net"):
        k = {"change_loss": "gross_loss_km2", "change_gain": "gross_gain_km2", "change_net": "net_change_km2"}[it]
        return "change", {"product": prod, "t0": spec["t0"], "t1": spec["t1"], "region": reg}, k
    if it == "loss_rate": return "loss_rate", {"product": prod, "t0": spec["t0"], "t1": spec["t1"], "region": reg}, "loss_rate_pct"
    if it == "transition_to_impervious":
        return "transition_matrix", {"t0": spec["t0"], "t1": spec["t1"], "province": reg}, "cropland_to_impervious_km2"
    if it == "county_rank":
        return "county_loss_rank", {"product": prod, "t0": spec["t0"], "t1": spec["t1"], "province": reg,
                                    "top_k": spec["top_k"]}, "ranking"
    return None, None, None


def _numbers_in(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, bool): return out
    if isinstance(obj, (int, float)): out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values(): _numbers_in(v, out)
    elif isinstance(obj, list):
        for v in obj: _numbers_in(v, out)
    return out


def _num(x):
    if isinstance(x, bool): return None
    if isinstance(x, (int, float)): return float(x)
    if isinstance(x, str):
        m = re.search(r'-?\d[\d,]*\.?\d*', x.replace(",", ""))
        if m:
            try: return float(m.group())
            except Exception: return None
    return None


def _nm(s): return str(s).lower().replace(" ", "").replace("'", "")


def _names_from(v):
    out = []
    if isinstance(v, list):
        for x in v:
            if isinstance(x, str): out.append(x)
            elif isinstance(x, dict): out.append(x.get("NAME_3") or x.get("name") or x.get("county") or str(x))
    return out




def text_numbers(text):
    """Numbers in free text. A leading '-' counts as a sign only if not preceded by a word char/digit
    (so '2010-2020' -> 2010, 2020). Thousands separators '12,345.6' handled; '2000,2010' -> two numbers."""
    out = []
    t = str(text)
    for m in re.finditer(r'(?<![\w.])(-?)(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)', t):
        raw = m.group(2)
        if "," in raw and not re.fullmatch(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?', raw): continue
        try: v = float(raw.replace(",", ""))
        except Exception: continue
        if m.group(1) == "-":
            st = m.start()
            prev = t[st - 1] if st > 0 else " "
            if not (prev.isalnum() or prev in "._"): v = -v
        out.append(v)
    return out


def ungrounded_numbers(text, tool_nums):
    """Numbers in text (excluding years / small ints) that cannot be traced to a tool return value
    (or a sum / difference / ratio / relative difference of two tool values), 1% rounding tolerance."""
    nums = [v for v in text_numbers(text) if not (v.is_integer() and (1900 <= abs(v) <= 2100 or abs(v) <= 10))]
    tv = [t for t in tool_nums if t is not None][:80]
    cand = set(round(t, 6) for t in tv)
    for a in tv:
        for b in tv:
            cand.add(round(a - b, 6)); cand.add(round(a + b, 6))
            if b:
                cand.add(round(a / b * 100, 6)); cand.add(round(a / b, 6)); cand.add(round((a - b) / b * 100, 6))
    bad = []
    for v in nums:
        if not any(abs(abs(v) - abs(c)) <= max(0.01 * abs(c), 0.051) for c in cand): bad.append(v)
    return bad


# ---------------------------------------------------------------- agent
V2_INSTR = """
\u3010geo_v2 \u5de5\u4f5c\u89c4\u7a0b\u3011
1. \u9898\u76ee\u4e2d\u7684\u6bcf\u4e00\u4e2a\u6570\u503c\u90fd\u5fc5\u987b\u901a\u8fc7 TOOL: \u8c03\u7528\u5de5\u5177\u5f97\u5230, \u4e25\u7981\u5fc3\u7b97\u3001\u4f30\u8ba1\u6216\u7f16\u9020; \u6ca1\u6709\u8c03\u7528\u5de5\u5177\u5c31\u7ed9\u51fa\u7684 ANSWER \u4f1a\u88ab\u62d2\u6536\u3002
2. \u4e00\u6761\u6d88\u606f\u91cc\u53ef\u4ee5\u5199\u591a\u884c TOOL:(\u6bcf\u884c\u4e00\u4e2a\u8c03\u7528), \u5199\u5b8c TOOL: \u884c\u540e\u7acb\u5373\u505c\u6b62\u8f93\u51fa, \u7b49\u5f85\u771f\u5b9e\u5de5\u5177\u7ed3\u679c; \u4e0d\u8981\u81ea\u5df1\u5199\u51fa\u5de5\u5177\u7ed3\u679c\u3002
3. ANSWER \u7684 value \u683c\u5f0f: \u5355\u4e00\u6570\u503c\u7c7b\u95ee\u9898 value \u4e3a\u4e00\u4e2a\u6570\u5b57(\u5355\u4f4d\u6309\u9898\u76ee); \u53bf\u57df\u6392\u540d\u7c7b\u95ee\u9898 value \u4e3a\u6309\u964d\u5e8f\u6392\u5217\u7684\u53bf\u540d\u5217\u8868(\u4f7f\u7528\u5de5\u5177\u8fd4\u56de\u7684 NAME_3 \u539f\u6587);
   \u7efc\u5408\u6cbb\u7406\u5206\u6790\u7c7b\u95ee\u9898 value \u4e3a\u5bf9\u8c61 {"top_counties": [\u53bf\u540d...], "provincial_loss_rate_pct": \u6570\u5b57, "product_comparison": "\u57fa\u4e8e\u4e09\u4ea7\u54c1\u5de5\u5177\u7ed3\u679c\u7684\u6bd4\u8f83\u7ed3\u8bba"}\u3002
4. \u82e5\u9898\u76ee\u95ee\u5230\u662f\u5426\u9700\u8981\u591a\u4ea7\u54c1\u4ea4\u53c9\u9a8c\u8bc1 / \u4ea7\u54c1\u95f4\u5206\u6b67, \u5fc5\u987b\u5bf9\u4e09\u4e2a\u4ea7\u54c1(CACDv1/CACDorig/CLCD)\u5728\u540c\u4e00\u65f6\u6bb5\u3001\u540c\u4e00\u7701\u4efd\u5206\u522b\u8c03\u7528\u5de5\u5177(\u53bf\u57df\u6392\u540d\u4e0e\u9000\u51fa\u7387), \u7ed3\u8bba\u53ea\u80fd\u57fa\u4e8e\u8fd9\u4e9b\u5de5\u5177\u7ed3\u679c\u7684\u6bd4\u8f83\u3002
5. explanation \u4e2d\u51fa\u73b0\u7684\u6570\u5b57\u5fc5\u987b\u662f\u5de5\u5177\u8fd4\u56de\u503c(\u53ef\u505a\u7b80\u5355\u52a0\u51cf/\u6bd4\u503c), \u5e76\u6ce8\u660e\u6765\u81ea\u54ea\u4e2a\u5de5\u5177\u8c03\u7528\u3002
"""

COMPOSE_MULTI = """\u9898\u76ee\u6ca1\u6709\u6307\u5b9a\u4f7f\u7528\u54ea\u4e2a\u6570\u636e\u4ea7\u54c1\u3002\u4e0b\u9762\u662f\u5bf9\u4e09\u4e2a\u4ea7\u54c1\u5206\u522b\u8c03\u7528\u5de5\u5177\u5f97\u5230\u7684\u771f\u5b9e\u7ed3\u679c:
{table}
\u8bf7\u57fa\u4e8e\u8fd9\u4e9b\u5de5\u5177\u7ed3\u679c\u56de\u7b54\u539f\u9898: \u8bf4\u660e\u9898\u76ee\u672a\u6307\u5b9a\u4ea7\u54c1\u3001\u5404\u4ea7\u54c1\u7684\u7ed3\u679c, \u4ee5\u53ca\u5b83\u4eec\u4e4b\u95f4\u5dee\u5f02\u7684\u5927\u5c0f\u610f\u5473\u7740\u4ec0\u4e48\u3002\u53ea\u80fd\u4f7f\u7528\u4e0a\u9762\u7684\u6570\u5b57\u3002
\u8f93\u51fa ANSWER: {{"value": <\u4e09\u4ea7\u54c1\u7ed3\u679c\u5b57\u5178, \u952e\u4e3a\u4ea7\u54c1\u540d>, "explanation": "..."}}"""

COMPOSE_ABSTAIN = """\u9898\u9762\u89e3\u6790\u7ed3\u679c: \u7f3a\u5c11\u7684\u5fc5\u8981\u4fe1\u606f = {missing}; \u8de8\u4ea7\u54c1\u4e0d\u53ef\u6bd4\u8fd0\u7b97 = {incomp}; \u89e3\u6790\u5668\u8bf4\u660e: {reason}
\u8bf7\u5224\u65ad\u8fd9\u9053\u9898\u80fd\u5426\u88ab\u786e\u5b9a\u5730\u56de\u7b54\u3002\u82e5\u4e0d\u80fd, \u6309\u534f\u8bae\u8f93\u51fa ANSWER, value \u7528 "\u65e0\u6cd5\u786e\u5b9a", explanation \u8bf4\u660e\u9898\u76ee\u7f3a\u5c11\u4ec0\u4e48\u6216\u4e3a\u4ec0\u4e48\u8be5\u8fd0\u7b97\u4e0d\u6210\u7acb\u3002\u4e0d\u8981\u7f16\u9020\u4efb\u4f55\u6570\u5b57\u3002
\u82e5\u4f60\u8ba4\u4e3a\u9898\u76ee\u5176\u5b9e\u4fe1\u606f\u5145\u5206, \u4e5f\u8bf7\u76f4\u63a5\u8bf4\u660e\u7406\u7531\u5e76\u8f93\u51fa ANSWER(\u6b64\u65f6\u4e0d\u5f97\u7ed9\u51fa\u672a\u7ecf\u5de5\u5177\u8ba1\u7b97\u7684\u6570\u5b57, value \u7528 "\u65e0\u6cd5\u786e\u5b9a")\u3002"""

COMPOSE_XPROD = """\u539f\u9898:
{prompt}

\u4e0b\u9762\u662f\u5bf9\u4e09\u4e2a\u4ea7\u54c1\u5728\u540c\u4e00\u7701\u4efd\u3001\u540c\u4e00\u65f6\u6bb5\u5206\u522b\u8c03\u7528\u5de5\u5177\u5f97\u5230\u7684\u771f\u5b9e\u7ed3\u679c(\u53bf\u57df\u9000\u51fa\u7387\u524d{k}\u540d\u4e0e\u5168\u7701\u9000\u51fa\u7387):
{table}
\u8bf7\u53ea\u6839\u636e\u8fd9\u4e9b\u5de5\u5177\u7ed3\u679c, \u7528 1-3 \u53e5\u8bdd\u56de\u7b54"\u662f\u5426\u9700\u8981\u591a\u4ea7\u54c1\u4ea4\u53c9\u9a8c\u8bc1", \u5fc5\u987b\u5f15\u7528\u4e0a\u9762\u7684\u5177\u4f53\u6bd4\u8f83\u7ed3\u679c(\u5982\u524d{k}\u540d\u53bf\u7684\u91cd\u5408\u60c5\u51b5\u3001\u9000\u51fa\u7387\u5dee\u5f02)\u3002
\u53ea\u8f93\u51fa JSON: {{"product_comparison": "..."}}"""


class GeoV2(BaseAgent):
    name = "geo_v2"

    def __init__(self, backend="claude", model="claude-sonnet-4-6", repair=True):
        super().__init__(backend, model); self.repair = repair
        if not repair: self.name = "geo_v2_norepair"

    # -- LLM wrapper counting calls
    def _call(self, st, msgs, system, max_tokens=1500):
        r = self._llm(msgs, system=system, max_tokens=max_tokens)
        st["n_llm"] += 1
        return r["text"]

    def parse(self, prompt, st):
        rp = rule_parse(prompt)
        try:
            txt = self._call(st, [{"role": "user", "content": "\u9898\u76ee:\n" + prompt}], PARSE_SYS, max_tokens=500)
            L = _first_json_obj(txt)
        except LC.EmptyResponse:
            raise
        except Exception as e:
            L = None; st["trace"].append({"parse_err": str(e)[:100]})
        spec = reconcile(L, rp)
        st["trace"].append({"parse": {"llm": L, "rule": rp, "spec": spec}})
        return spec

    def _tool(self, reg, st, name, args, stage):
        res = call_tool(reg, name, **args)
        st["tool_log"].append({"stage": stage, "tool": name, "args": args, "result": res})
        st["trace"].append({"tool": name, "args": args, "result": res, "stage": stage})
        return res

    # -- 3. SOLVE: LLM tool loop with hallucination guards
    def solve_loop(self, prompt, spec, reg, st):
        hint = {k: spec[k] for k in ("intent", "product", "region", "year", "t0", "t1", "top_k") if spec.get(k) is not None}
        if hint.get("region"): hint["region"] = PROV_EN2ZH.get(hint["region"], hint["region"])
        user = prompt + "\n\n[\u89e3\u6790\u5668\u4ece\u9898\u9762\u62bd\u53d6\u7684\u53c2\u6570, \u4f9b\u89c4\u5212\u5de5\u5177\u8c03\u7528\u53c2\u8003; \u5982\u4e0e\u9898\u9762\u51b2\u7a81\u4ee5\u9898\u9762\u4e3a\u51c6]\n" + json.dumps(hint, ensure_ascii=False)
        msgs = [{"role": "user", "content": user}]
        system = SYS_BASE + "\n" + V2_INSTR
        nudges = 0; t0 = time.time()
        while st["n_llm"] < MAX_LLM:
            if time.time() - t0 > WALL_S: return None, "timeout"
            txt = self._call(st, msgs, system)
            st["trace"].append({"llm": txt[:600]})
            calls, cut = _parse_all_tools(txt)
            if calls:
                outs = []
                for c in calls[:8]:
                    args = c.get("args") or {}
                    if not isinstance(args, dict): args = {}
                    res = self._tool(reg, st, str(c.get("name", "")), args, "solve")
                    outs.append({"tool": c.get("name"), "args": args, "result": res})
                msgs.append({"role": "assistant", "content": txt[:cut]})
                msgs.append({"role": "user", "content": "\u5de5\u5177\u7ed3\u679c(\u771f\u5b9e\u8fd4\u56de):\n" + json.dumps(outs, ensure_ascii=False)})
                continue
            ans = _parse_json(txt, ANS_RE)
            if ans is not None:
                if reg.n_calls == 0 and nudges < 2:
                    nudges += 1; st["forced_tool_nudges"] += 1
                    msgs.append({"role": "assistant", "content": txt})
                    msgs.append({"role": "user", "content": "\u4f60\u5c1a\u672a\u8c03\u7528\u4efb\u4f55\u5de5\u5177, \u8fd9\u4e2a\u7b54\u6848\u4e2d\u7684\u6570\u503c\u6ca1\u6709\u5de5\u5177\u4f9d\u636e, \u65e0\u6548\u3002\u8bf7\u5148\u7528 TOOL: \u8c03\u7528\u5de5\u5177\u83b7\u53d6\u771f\u5b9e\u7ed3\u679c, \u518d\u7ed9\u51fa ANSWER:\u3002"})
                    continue
                return ans, "ok"
            msgs.append({"role": "assistant", "content": txt})
            msgs.append({"role": "user", "content": "\u8bf7\u7528 TOOL: \u8c03\u7528\u5de5\u5177, \u6216\u7528 ANSWER: \u7ed9\u51fa\u6700\u7ec8\u7b54\u6848(JSON\u683c\u5f0f)\u3002"})
        return None, "budget"

    # -- 2b. product missing: compute all three products with tools, LLM explains
    def multi_product(self, prompt, spec, st):
        reg = ToolRegistry(10**9); vals = {}; table = []
        for prod in PRODUCTS:
            name, args, key = _tool_for(spec, product=prod)
            res = self._tool(reg, st, name, args, "multi_product")
            vals[prod] = res.get(key) if isinstance(res, dict) else None
            table.append({"tool": name, "args": args, "result": res})
        st["n_tool_gate"] += reg.n_calls
        txt = self._call(st, [{"role": "user", "content": prompt + "\n\n" + COMPOSE_MULTI.format(table=json.dumps(table, ensure_ascii=False))}], SYS_BASE)
        ans = _parse_json(txt, ANS_RE) or {}
        expl = str(ans.get("explanation", ""))
        # value is built from tool returns (never from LLM text)
        return {"value": vals, "explanation": expl}

    def abstain(self, prompt, spec, st):
        txt = self._call(st, [{"role": "user", "content": prompt + "\n\n" + COMPOSE_ABSTAIN.format(
            missing=spec["missing"], incomp=spec["incomparable"], reason=spec.get("llm_reason", ""))}], SYS_BASE)
        ans = _parse_json(txt, ANS_RE)
        if ans is None:   # robust fallback: malformed JSON (unescaped quotes/newlines) -> recover fields by regex
            mv = re.search(r'"value"\s*:\s*"([^"]*)"', txt)
            me = re.search(r'"explanation"\s*:\s*"(.*)', txt, re.S)
            ans = {"value": mv.group(1) if mv else None,
                   "explanation": (me.group(1) if me else txt)[:1500].rstrip('"}\n ')}
        return ans

    # -- 4. REPAIR
    def repair_layer(self, prompt, spec, ans, st):
        it = spec["intent"]; actions = []
        vreg = ToolRegistry(10**9)
        ans = dict(ans) if isinstance(ans, dict) else {"value": ans, "explanation": ""}
        cur = ans.get("value")
        if it in ("area", "change_loss", "change_gain", "change_net", "loss_rate", "transition_to_impervious"):
            name, args, key = _tool_for(spec)
            res = self._tool(vreg, st, name, args, "verify")
            gt = res.get(key) if isinstance(res, dict) else None
            if gt is not None:
                pc = _num(cur)
                conflict = pc is None or (abs(pc - gt) > (0.5 if gt == 0 else 0.01 * abs(gt)))
                if conflict:
                    actions.append({"node": key, "llm_value": cur, "tool_value": gt, "tool": name, "args": args})
                    ans = {"value": gt, "explanation": f"\u4fee\u590d\u5c42: \u539f\u7b54\u6848\u503c {cur} \u4e0e\u6309\u9898\u9762\u89e3\u6790\u53c2\u6570\u7684\u72ec\u7acb\u5de5\u5177\u91cd\u7b97\u4e0d\u4e00\u81f4, \u5df2\u56de\u586b\u5de5\u5177\u7ed3\u679c\u3002\u4f9d\u636e: {name}({json.dumps(args, ensure_ascii=False)}) -> {key}={gt}\u3002",
                           "repaired_from": cur}
        elif it == "county_rank":
            name, args, key = _tool_for(spec)
            res = self._tool(vreg, st, name, args, "verify")
            rk = res.get("ranking") if isinstance(res, dict) else None
            if rk:
                gtn = [x["NAME_3"] for x in rk]
                pn = _names_from(cur)[:len(gtn)]
                if set(_nm(x) for x in pn) != set(_nm(x) for x in gtn):
                    actions.append({"node": "ranking", "llm_value": cur, "tool_value": gtn})
                    ans = {"value": gtn, "explanation": f"\u4fee\u590d\u5c42: \u539f\u6392\u540d\u4e0e\u6309\u9898\u9762\u89e3\u6790\u53c2\u6570\u7684\u72ec\u7acb\u5de5\u5177\u91cd\u7b97\u4e0d\u4e00\u81f4, \u5df2\u56de\u586b\u3002\u4f9d\u636e: county_loss_rank({json.dumps(args, ensure_ascii=False)}) -> {json.dumps(rk, ensure_ascii=False)}",
                           "repaired_from": cur}
        elif it == "governance":
            ans, acts = self._repair_gov(prompt, spec, ans, vreg, st)
            actions += acts
        st["n_tool_verify"] += vreg.n_calls
        # explanation grounding (only if value was not already replaced)
        if not actions:
            tool_nums = []
            for t in st["tool_log"]: _numbers_in(t["result"], tool_nums)
            bad = ungrounded_numbers(ans.get("explanation", ""), tool_nums)
            if bad:
                prov = "; ".join(f"{t['tool']}({json.dumps(t['args'], ensure_ascii=False)})" for t in st["tool_log"] if t["stage"] == "solve")[:800]
                actions.append({"node": "explanation", "ungrounded_numbers": bad[:10]})
                ans["explanation_original"] = ans.get("explanation")
                ans["explanation"] = f"\u4fee\u590d\u5c42: \u539f\u8bf4\u660e\u4e2d\u7684\u6570\u5b57 {bad[:5]} \u65e0\u6cd5\u8ffd\u6eaf\u5230\u4efb\u4f55\u5de5\u5177\u8fd4\u56de\u503c, \u5df2\u79fb\u9664\u3002\u7b54\u6848\u503c\u6765\u81ea\u5de5\u5177\u8c03\u7528: {prov}"
        return ans, actions

    def _repair_gov(self, prompt, spec, ans, vreg, st):
        actions = []
        k = spec.get("top_k") or 3
        reg_zh = PROV_EN2ZH.get(spec["region"], spec["region"])
        cur = ans.get("value")
        val = dict(cur) if isinstance(cur, dict) else {"llm_answer": cur}
        rk = self._tool(vreg, st, "county_loss_rank", {"product": spec["product"], "t0": spec["t0"], "t1": spec["t1"], "province": reg_zh, "top_k": k}, "verify")
        lr = self._tool(vreg, st, "loss_rate", {"product": spec["product"], "t0": spec["t0"], "t1": spec["t1"], "region": reg_zh}, "verify")
        gtn = [x["NAME_3"] for x in (rk.get("ranking") or [])]
        gtl = lr.get("loss_rate_pct")
        # node 1: top counties
        pn = _names_from(val.get("top_counties")) if isinstance(val.get("top_counties"), list) else []
        if not pn:
            txt = _nm(json.dumps(cur, ensure_ascii=False))
            ok_c = all(_nm(g) in txt for g in gtn)
        else:
            ok_c = set(_nm(x) for x in pn[:k]) == set(_nm(x) for x in gtn)
        if gtn and not ok_c:
            actions.append({"node": "top_counties", "llm_value": val.get("top_counties"), "tool_value": gtn})
            val["top_counties"] = rk.get("ranking")
        # node 2: provincial loss rate
        if gtl is not None:
            pv = _num(val.get("provincial_loss_rate_pct")) if "provincial_loss_rate_pct" in val else None
            if pv is None:
                ok_l = any(abs(n - gtl) <= 0.01 * max(abs(gtl), 1) for n in _numbers_in(cur) + [_num(s) for s in re.findall(r'-?\d+\.?\d*', json.dumps(cur, ensure_ascii=False))] if n is not None)
            else:
                ok_l = abs(pv - gtl) <= 0.01 * max(abs(gtl), 1)
            if not ok_l:
                actions.append({"node": "provincial_loss_rate_pct", "llm_value": val.get("provincial_loss_rate_pct"), "tool_value": gtl})
                val["provincial_loss_rate_pct"] = gtl
        # node 3: cross-product statement must be grounded in tool calls on all 3 products
        solved_prods = set(t["args"].get("product") for t in st["tool_log"] if t["stage"] == "solve" and t["tool"] == "county_loss_rank" and isinstance(t["result"], dict) and "ranking" in t["result"])
        if not all(p in solved_prods for p in PRODUCTS):
            table = []
            for p in PRODUCTS:
                r1 = rk if p == spec["product"] else self._tool(vreg, st, "county_loss_rank", {"product": p, "t0": spec["t0"], "t1": spec["t1"], "province": reg_zh, "top_k": k}, "verify")
                r2 = lr if p == spec["product"] else self._tool(vreg, st, "loss_rate", {"product": p, "t0": spec["t0"], "t1": spec["t1"], "region": reg_zh}, "verify")
                table.append({"product": p, "top_counties": [x.get("NAME_3") for x in (r1.get("ranking") or [])],
                              "rates": [x.get("loss_rate_pct") for x in (r1.get("ranking") or [])], "provincial_loss_rate_pct": r2.get("loss_rate_pct")})
            try:
                txt = self._call(st, [{"role": "user", "content": COMPOSE_XPROD.format(prompt=prompt, k=k, table=json.dumps(table, ensure_ascii=False))}], SYS_BASE, max_tokens=600)
                j = _first_json_obj(txt) or {}
                note = j.get("product_comparison")
            except LC.EmptyResponse:
                raise
            except Exception:
                note = None
            if note:
                actions.append({"node": "product_comparison", "reason": f"solve stage compared products {sorted(p for p in solved_prods if p)} only", "llm_value": val.get("product_comparison")})
                val["product_comparison"] = note
                val["product_comparison_tool_results"] = table
        if actions:
            ans = {"value": val, "explanation": ans.get("explanation", ""), "repaired_nodes": [a["node"] for a in actions], "repaired_from": cur}
        return ans, actions

    # -- entry point
    def solve(self, task):
        assert_prompt_only(task)
        prompt = task["prompt"]
        t0 = time.time()
        st = {"n_llm": 0, "trace": [], "tool_log": [], "n_tool_gate": 0, "n_tool_verify": 0, "forced_tool_nudges": 0}
        reg = ToolRegistry(max_tool_calls=40)
        branch = "solve"; repaired = False; actions = []
        try:
            spec = self.parse(prompt, st)
            if spec["incomparable"] or any(m != "product" for m in spec["missing"]):
                branch = "abstain"; ans = self.abstain(prompt, spec, st); status = "ok"
            elif spec["missing"] == ["product"] and spec["intent"] in ("area", "change_loss", "change_gain", "change_net", "loss_rate", "transition_to_impervious"):
                branch = "multi_product"; ans = self.multi_product(prompt, spec, st); status = "ok"
            else:
                ans, status = self.solve_loop(prompt, spec, reg, st)
                if ans is None: ans = {"value": None, "explanation": status}
                if self.repair and status == "ok" and not spec["missing"] and spec["intent"] != "other":
                    ans, actions = self.repair_layer(prompt, spec, ans, st)
                    repaired = any(a["node"] != "explanation" for a in actions)
        except LC.EmptyResponse:
            return {"answer": {"value": None, "explanation": "empty_llm"}, "status": "invalid_environment", "n_llm": st["n_llm"],
                    "n_tool": reg.n_calls + st["n_tool_gate"] + st["n_tool_verify"], "time": round(time.time() - t0, 1), "trace": st["trace"]}
        except Exception as e:
            return {"answer": {"value": None, "explanation": f"llm_err:{type(e).__name__}:{str(e)[:100]}"}, "status": "error",
                    "n_llm": st["n_llm"], "n_tool": reg.n_calls + st["n_tool_gate"] + st["n_tool_verify"],
                    "time": round(time.time() - t0, 1), "trace": st["trace"]}
        # diagnostics: explanation numbers not traceable to tool returns (computed on FINAL answer)
        tool_nums = []
        for t in st["tool_log"]: _numbers_in(t["result"], tool_nums)
        ung = ungrounded_numbers((ans or {}).get("explanation", ""), tool_nums) if isinstance(ans, dict) else []
        return {"answer": ans, "status": status, "n_llm": st["n_llm"],
                "n_tool": reg.n_calls + st["n_tool_gate"] + st["n_tool_verify"],
                "n_tool_solve": reg.n_calls, "n_tool_gate": st["n_tool_gate"], "n_tool_verify": st["n_tool_verify"],
                "forced_tool_nudges": st["forced_tool_nudges"], "branch": branch,
                "time": round(time.time() - t0, 1), "trace": st["trace"], "repaired": repaired,
                "repair_actions": actions, "final_ungrounded_numbers": ung[:10]}


def _parse_all_tools(txt):
    """All TOOL: {...} calls in a message; returns (calls, cut_index_after_last_call)."""
    calls = []; cut = len(txt); last_end = None
    for m in re.finditer(r'TOOL:\s*', txt):
        s = m.end()
        if s >= len(txt) or txt[s] != "{": continue
        depth = 0; end = None
        for i in range(s, len(txt)):
            if txt[i] == "{": depth += 1
            elif txt[i] == "}":
                depth -= 1
                if depth == 0: end = i + 1; break
        if end is None: continue
        try:
            calls.append(json.loads(txt[s:end])); last_end = end
        except Exception:
            continue
    if last_end is not None: cut = last_end
    return calls, cut


class GeoV2NoRepair(GeoV2):
    name = "geo_v2_norepair"
    def __init__(self, backend="claude", model="claude-sonnet-4-6"):
        super().__init__(backend, model, repair=False)


GEO_V2_METHODS = {"geo_v2": GeoV2, "geo_v2_norepair": GeoV2NoRepair}
