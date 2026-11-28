"""Provide the shared model, tool, logging, and budget interface for the benchmark agents."""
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

SYS_BASE = f"""\u4f60\u662f\u8015\u5730\u7a7a\u95f4\u5206\u6790\u52a9\u624b\u3002\u53ef\u7528\u7684\u7a7a\u95f4\u8ba1\u7b97\u5de5\u5177(\u5fc5\u987b\u901a\u8fc7\u5de5\u5177\u83b7\u5f97\u771f\u5b9e\u6570\u636e, \u4e0d\u8981\u51ed\u7a7a\u7f16\u9020\u6570\u5b57):
{TOOLS_DOC}

\u8c03\u7528\u5de5\u5177\u7684\u683c\u5f0f: \u8f93\u51fa\u4e00\u884c JSON, \u5f62\u5982
TOOL: {{"name": "cropland_area", "args": {{"product": "CACDv1", "year": 2020, "region": "\u6d77\u5357"}}}}
\u6211\u4f1a\u8fd4\u56de\u5de5\u5177\u7ed3\u679c, \u7136\u540e\u4f60\u7ee7\u7eed\u3002\u5f97\u5230\u8db3\u591f\u4fe1\u606f\u540e, \u8f93\u51fa\u6700\u7ec8\u7b54\u6848, \u5f62\u5982
ANSWER: {{"value": <\u6570\u503c\u6216\u5217\u8868\u6216\u6587\u672c>, "explanation": "<\u7b80\u8981\u4f9d\u636e>"}}
\u5bf9\u4e8e\u4fe1\u606f\u4e0d\u8db3\u65e0\u6cd5\u786e\u5b9a\u7684\u95ee\u9898, ANSWER \u7684 value \u7528\u5b57\u7b26\u4e32 "\u65e0\u6cd5\u786e\u5b9a" \u5e76\u5728 explanation \u8bf4\u660e\u7f3a\u4ec0\u4e48\u3002
\u4ea7\u54c1\u540d: CACDv1 / CACDorig / CLCD\u3002\u7701\u4efd: \u6d77\u5357/\u5e7f\u4e1c/\u6c5f\u897f/\u5e7f\u897f\u3002\u5e74\u4efd: 1990/2000/2010/2020/2021\u3002"""

TOOL_RE = re.compile(r'TOOL:\s*(\{.*\})', re.S)
ANS_RE = re.compile(r'ANSWER:\s*(\{.*\})', re.S)

def _parse_json(txt, pat):
    m = pat.search(txt)
    if not m: return None
    s = m.group(1)
    # Extract the first balanced JSON object.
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
    """Run the shared ReAct tool loop and return the answer, trace, call count, and tool registry."""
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
            # Require a tool call before accepting an answer.
            msgs.append({"role":"assistant","content":txt})
            msgs.append({"role":"user","content":"\u8bf7\u7528 TOOL: \u8c03\u7528\u5de5\u5177, \u6216\u7528 ANSWER: \u7ed9\u51fa\u6700\u7ec8\u7b54\u6848(JSON\u683c\u5f0f)\u3002"})
            continue
        res = call_tool(reg, tc.get("name",""), **(tc.get("args",{}) or {}))
        trace.append({"tool": tc.get("name"), "args": tc.get("args"), "result": res})
        msgs.append({"role":"assistant","content":txt})
        msgs.append({"role":"user","content":"\u5de5\u5177\u7ed3\u679c: "+json.dumps(res,ensure_ascii=False)})
    return {"value": None, "explanation":"max_llm_reached"}, trace, n_llm, reg, "budget"
