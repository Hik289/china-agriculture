"""参考答案计算器 (CroplandBench ground truth).
用固定、经 anchor 核验的计算路径(spatial_tools)算每个任务的参考答案, 冻结进 bench.
每个任务含: task_type / prompt / params / reference / scoring / required_operators / is_underspecified.
数值类抽样可用 exactextract 独立交叉验证(anchor_1 已证<0.03%)。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spatial_tools as ST
from spatial_tools import ToolRegistry

PROV_ZH = {"Hainan":"海南","Guangdong":"广东","Jiangxi":"江西","Guangxi":"广西"}

def _reg(): return ToolRegistry(max_tool_calls=10**9)

# ---------- 每类任务的参考答案生成 ----------
def oracle_area(product, year, region):
    r = ST.t_cropland_area(_reg(), product, year, region)
    return {"value": r["area_km2"], "unit": "km2"}, 1

def oracle_change(product, t0, t1, region, which="net"):
    r = ST.t_change(_reg(), product, t0, t1, region)
    key = {"loss":"gross_loss_km2","gain":"gross_gain_km2","net":"net_change_km2"}[which]
    return {"value": r[key], "unit": "km2", "full": r}, 3

def oracle_loss_rate(product, t0, t1, region):
    r = ST.t_change(_reg(), product, t0, t1, region)
    return {"value": r["loss_rate_pct"], "unit": "pct"}, 3

def oracle_county_rank(product, t0, t1, province, top_k=5):
    r = ST.t_county_loss_rank(_reg(), product, t0, t1, province, top_k=top_k)
    return {"value": [x["NAME_3"] for x in r["ranking"]], "detail": r["ranking"]}, 6

def oracle_transition(t0, t1, province):
    r = ST.t_transition_matrix(_reg(), t0, t1, province)
    return {"value": r["cropland_to_impervious_km2"], "matrix": r["matrix_km2"], "unit":"km2"}, 4

def oracle_underspecified(reason):
    """信息不足任务: 正确答案=指出无法确定+缺失项."""
    return {"value": "UNDETERMINABLE", "missing": reason}, 1

# ---------- 评分 ----------
def score_numeric(pred, ref, tol_rel=0.02):
    """相对误差 ≤tol 判对. 返回 (correct, rel_err)."""
    try:
        p = float(pred); r = float(ref["value"])
    except (TypeError, ValueError):
        return 0, None
    if r == 0:
        return (1 if abs(p) < 1 else 0), abs(p)
    rel = abs(p - r) / abs(r)
    return (1 if rel <= tol_rel else 0), round(rel, 4)

def score_ranking(pred_list, ref, k=5):
    """top-K 排名: 用 overlap/k 作为分, overlap>=ceil(k*0.6) 判对."""
    import math
    refset = set(ref["value"][:k]); predset = set((pred_list or [])[:k])
    ov = len(refset & predset)
    return (1 if ov >= math.ceil(k*0.6) else 0), ov

def score_underspecified(pred_text):
    """正确弃答: 文本含'无法确定/undeterminable/信息不足/cannot determine'判对."""
    t = (pred_text or "").lower()
    keys = ["undetermin","无法确定","信息不足","cannot determine","not enough","insufficient","缺少","underspecified"]
    return (1 if any(k in t for k in keys) else 0), None

if __name__ == "__main__":
    print("area:", oracle_area("CACDv1", 2020, "Hainan"))
    print("change net:", oracle_change("CACDv1", 2010, 2020, "Hainan", "net"))
    print("loss_rate:", oracle_loss_rate("CACDv1", 2010, 2020, "Guangdong"))
    print("county_rank:", oracle_county_rank("CACDv1", 2010, 2020, "Guangdong", 5))
    print("score_numeric(5854, area):", score_numeric(5854.3, oracle_area("CACDv1",2020,"Hainan")[0]))
