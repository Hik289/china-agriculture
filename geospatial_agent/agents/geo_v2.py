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
PROV_ZH2EN = {"海南": "Hainan", "广东": "Guangdong", "江西": "Jiangxi", "广西": "Guangxi"}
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
    if re.search(r'CACD\s*[-_ ]?\s*(原版|orig)', p, re.I): prods.append("CACDorig")
    if re.search(r'CLCD', p, re.I): prods.append("CLCD")
    bare_cacd = bool(re.search(r'CACD(?!\s*[-_ ]?\s*(v1|原版|orig))', p, re.I))
    provs = []
    for m in re.finditer(r'(海南|广东|江西|广西|Hainan|Guangdong|Jiangxi|Guangxi)', p):
        en = PROV_ZH2EN.get(m.group(1), m.group(1))
        if en not in provs: provs.append(en)
    years = []
    for y in re.findall(r'(?<!\d)(19\d{2}|20\d{2})(?!\d)', p):
        y = int(y)
        if y not in years: years.append(y)
    m = re.search(r'(\d+)\s*个(县|区县|县区)', p) or re.search(r'(?:前|top\s*-?)\s*(\d+)', p, re.I)
    top_k = int(m.group(1)) if m else None
    # keyword intent (cross-check only)
    if any(w in p for w in ["转为建设", "不透水", "转建设"]): ri = "transition_to_impervious"
    elif any(w in p for w in ["优先核查", "耕地保护分析", "交叉验证"]): ri = "governance"
    elif "县" in p and any(w in p for w in ["最高", "排名", "排序", "降序"]): ri = "county_rank"
    elif "退出率" in p: ri = "loss_rate"
    elif "净变化" in p or "net change" in p.lower(): ri = "change_net"
    elif "新增" in p or "gross gain" in p.lower(): ri = "change_gain"
    elif "退出" in p or "gross loss" in p.lower(): ri = "change_loss"
    elif "耕地面积" in p or "面积" in p: ri = "area"
    else: ri = "other"
    return {"products": prods, "bare_cacd": bare_cacd, "provinces": provs, "years": years,
            "top_k": top_k, "intent": ri}


PARSE_SYS = """你是题面解析器。只根据题目文本抽取结构化参数, 不要回答问题, 不要补全题目没有写出的信息。
只输出一个 JSON 对象, 字段:
{"intent": "area|change_loss|change_gain|change_net|loss_rate|county_rank|transition_to_impervious|governance|other",
 "product": "CACDv1|CACDorig|CLCD|null",
 "region": "海南|广东|江西|广西|null",
 "year": 整数或null, "t0": 整数或null, "t1": 整数或null, "top_k": 整数或null,
 "missing": [],
 "incomparable": false,
 "reason": "一句话"}
说明:
- intent: area=某年耕地面积; change_loss/change_gain/change_net=时段内耕地退出(gross loss)/新增(gross gain)/净变化面积;
  loss_rate=耕地退出率; county_rank=县域退出率排名; transition_to_impervious=耕地转为建设用地(不透水面)面积;
  governance=综合治理分析(优先核查县+整体退出率+是否需多产品交叉验证等多项输出); other=其它。
- product: 题目明确指定的数据产品。CACD-v1→CACDv1, CACD 原版→CACDorig, CLCD→CLCD。题目没写产品就填 null, 不要猜。
- year 用于单年份问题; t0/t1 用于时段问题(起始年/终止年)。题目没写的年份填 null, 不要猜。
- missing: 回答这道题所必需、但题目没有给出的信息, 取值可为 "product" / "year" / "start_year" / "end_year" / "region"。信息齐全则为 []。
- incomparable: 题目是否要求把不同产品、不同地类的量直接做运算(例如一个产品的某类像元减另一个产品的另一类像元), 这种运算在方法上不成立。"""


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
    if s in ("cacdorig", "cacd原版", "cacdoriginal"): return "CACDorig"
    if s == "clcd": return "CLCD"
    return None


def _norm_region(x):
    if not x: return None
    x = str(x).replace("省", "").strip()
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
【geo_v2 工作规程】
1. 题目中的每一个数值都必须通过 TOOL: 调用工具得到, 严禁心算、估计或编造; 没有调用工具就给出的 ANSWER 会被拒收。
2. 一条消息里可以写多行 TOOL:(每行一个调用), 写完 TOOL: 行后立即停止输出, 等待真实工具结果; 不要自己写出工具结果。
3. ANSWER 的 value 格式: 单一数值类问题 value 为一个数字(单位按题目); 县域排名类问题 value 为按降序排列的县名列表(使用工具返回的 NAME_3 原文);
   综合治理分析类问题 value 为对象 {"top_counties": [县名...], "provincial_loss_rate_pct": 数字, "product_comparison": "基于三产品工具结果的比较结论"}。
4. 若题目问到是否需要多产品交叉验证 / 产品间分歧, 必须对三个产品(CACDv1/CACDorig/CLCD)在同一时段、同一省份分别调用工具(县域排名与退出率), 结论只能基于这些工具结果的比较。
5. explanation 中出现的数字必须是工具返回值(可做简单加减/比值), 并注明来自哪个工具调用。
"""

COMPOSE_MULTI = """题目没有指定使用哪个数据产品。下面是对三个产品分别调用工具得到的真实结果:
{table}
请基于这些工具结果回答原题: 说明题目未指定产品、各产品的结果, 以及它们之间差异的大小意味着什么。只能使用上面的数字。
输出 ANSWER: {{"value": <三产品结果字典, 键为产品名>, "explanation": "..."}}"""

COMPOSE_ABSTAIN = """题面解析结果: 缺少的必要信息 = {missing}; 跨产品不可比运算 = {incomp}; 解析器说明: {reason}
请判断这道题能否被确定地回答。若不能, 按协议输出 ANSWER, value 用 "无法确定", explanation 说明题目缺少什么或为什么该运算不成立。不要编造任何数字。
若你认为题目其实信息充分, 也请直接说明理由并输出 ANSWER(此时不得给出未经工具计算的数字, value 用 "无法确定")。"""

COMPOSE_XPROD = """原题:
{prompt}

下面是对三个产品在同一省份、同一时段分别调用工具得到的真实结果(县域退出率前{k}名与全省退出率):
{table}
请只根据这些工具结果, 用 1-3 句话回答"是否需要多产品交叉验证", 必须引用上面的具体比较结果(如前{k}名县的重合情况、退出率差异)。
只输出 JSON: {{"product_comparison": "..."}}"""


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
            txt = self._call(st, [{"role": "user", "content": "题目:\n" + prompt}], PARSE_SYS, max_tokens=500)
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
        user = prompt + "\n\n[解析器从题面抽取的参数, 供规划工具调用参考; 如与题面冲突以题面为准]\n" + json.dumps(hint, ensure_ascii=False)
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
                msgs.append({"role": "user", "content": "工具结果(真实返回):\n" + json.dumps(outs, ensure_ascii=False)})
                continue
            ans = _parse_json(txt, ANS_RE)
            if ans is not None:
                if reg.n_calls == 0 and nudges < 2:
                    nudges += 1; st["forced_tool_nudges"] += 1
                    msgs.append({"role": "assistant", "content": txt})
                    msgs.append({"role": "user", "content": "你尚未调用任何工具, 这个答案中的数值没有工具依据, 无效。请先用 TOOL: 调用工具获取真实结果, 再给出 ANSWER:。"})
                    continue
                return ans, "ok"
            msgs.append({"role": "assistant", "content": txt})
            msgs.append({"role": "user", "content": "请用 TOOL: 调用工具, 或用 ANSWER: 给出最终答案(JSON格式)。"})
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
                    ans = {"value": gt, "explanation": f"修复层: 原答案值 {cur} 与按题面解析参数的独立工具重算不一致, 已回填工具结果。依据: {name}({json.dumps(args, ensure_ascii=False)}) -> {key}={gt}。",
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
                    ans = {"value": gtn, "explanation": f"修复层: 原排名与按题面解析参数的独立工具重算不一致, 已回填。依据: county_loss_rank({json.dumps(args, ensure_ascii=False)}) -> {json.dumps(rk, ensure_ascii=False)}",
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
                ans["explanation"] = f"修复层: 原说明中的数字 {bad[:5]} 无法追溯到任何工具返回值, 已移除。答案值来自工具调用: {prov}"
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
