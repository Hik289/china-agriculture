"""Base agent -- 统一接口(预算/工具暴露/墙钟/日志). 6方法共享.
LLM 后端经 llm_client (Claude 为主评测后端). 工具经 spatial_tools.
每方法重写 solve(task) -> {answer, trace, n_llm_calls, n_tool_calls}.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
import os, sys, json, time, re
import spatial_tools as ST
from spatial_tools import ToolRegistry, TOOL_SCHEMAS, call_tool
import llm_client as LC

MAX_LLM = int(os.environ.get("MAX_LLM", "20"))
MAX_TOOL = int(os.environ.get("MAX_TOOL", "40"))
WALL_S = int(os.environ.get("WALL_S", "420"))

TOOLS_DOC = "\n".join(f"- {s['name']}({', '.join(s['params'].keys())}): {s['description']}" for s in TOOL_SCHEMAS)

SYS_BASE = f"""你是耕地空间分析助手。可用的空间计算工具(必须通过工具获得真实数据, 不要凭空编造数字):
{TOOLS_DOC}

调用工具的格式: 输出一行 JSON, 形如
TOOL: {{"name": "cropland_area", "args": {{"product": "CACDv1", "year": 2020, "region": "海南"}}}}
我会返回工具结果, 然后你继续。得到足够信息后, 输出最终答案, 形如
ANSWER: {{"value": <数值或列表或文本>, "explanation": "<简要依据>"}}
对于信息不足无法确定的问题, ANSWER 的 value 用字符串 "无法确定" 并在 explanation 说明缺什么。
产品名: CACDv1 / CACDorig / CLCD。省份: 海南/广东/江西/广西。年份: 1990/2000/2010/2020/2021。"""

TOOL_RE = re.compile(r'TOOL:\s*(\{.*\})', re.S)
ANS_RE = re.compile(r'ANSWER:\s*(\{.*\})', re.S)

def _parse_json(txt, pat):
    m = pat.search(txt)
    if not m: return None
    s = m.group(1)
    # 取第一个平衡的 {...}
    depth=0; end=0
    for i,ch in enumerate(s):
        if ch=='{': depth+=1
        elif ch=='}':
            depth-=1
            if depth==0: end=i+1; break
    try: return json.loads(s[:end])
    except Exception:
        try: return json.loads(s)
        except Exception: return None

class BaseAgent(object):
    name = "base"
    def __init__(self, backend="claude", model="claude-sonnet-4-6"):
        self.backend = backend; self.model = model
    def _llm(self, messages, system=None, max_tokens=1500):
        return LC.chat(messages, backend=self.backend, model=self.model, system=system or SYS_BASE, max_tokens=max_tokens)
    def solve(self, task):
        raise NotImplementedError

def run_tool_loop(agent, task, system=None, extra_instr="", max_llm=None):
    """通用 ReAct 风格 tool loop. 返回 (answer_dict, trace, n_llm, reg)."""
    max_llm = max_llm or MAX_LLM
    reg = ToolRegistry(max_tool_calls=MAX_TOOL)
    system = system or SYS_BASE
    msgs = [{"role":"user","content": task["prompt"] + ("\n"+extra_instr if extra_instr else "")}]
    trace = []; n_llm = 0; t0 = time.time()
    while n_llm < max_llm:
        if time.time()-t0 > WALL_S:
            return {"value": None, "explanation":"timeout"}, trace, n_llm, reg, "timeout"
        try:
            r = agent._llm(msgs, system=system)
        except LC.EmptyResponse:
            return {"value": None, "explanation":"empty_llm"}, trace, n_llm, reg, "invalid_environment"
        except Exception as e:
            return {"value": None, "explanation":f"llm_err:{str(e)[:80]}"}, trace, n_llm, reg, "error"
        n_llm += 1
        txt = r["text"]; trace.append({"llm": txt[:500]})
        ans = _parse_json(txt, ANS_RE)
        if ans is not None:
            return ans, trace, n_llm, reg, "ok"
        tc = _parse_json(txt, TOOL_RE)
        if tc is None:
            # 无工具无答案 -> 催一次
            msgs.append({"role":"assistant","content":txt})
            msgs.append({"role":"user","content":"请用 TOOL: 调用工具, 或用 ANSWER: 给出最终答案(JSON格式)。"})
            continue
        res = call_tool(reg, tc.get("name",""), **(tc.get("args",{}) or {}))
        trace.append({"tool": tc.get("name"), "args": tc.get("args"), "result": res})
        msgs.append({"role":"assistant","content":txt})
        msgs.append({"role":"user","content":"工具结果: "+json.dumps(res,ensure_ascii=False)})
    return {"value": None, "explanation":"max_llm_reached"}, trace, n_llm, reg, "budget"
