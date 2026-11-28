"""Compute reference answers for CroplandBench with the spatial tools."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spatial_tools as ST
from spatial_tools import ToolRegistry

PROV_ZH = {"Hainan":"\u6d77\u5357","Guangdong":"\u5e7f\u4e1c","Jiangxi":"\u6c5f\u897f","Guangxi":"\u5e7f\u897f"}

def _reg(): return ToolRegistry(max_tool_calls=10**9)

# -- --------------------------------------------------------------------------------------------------------------------------------------------------------------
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
    """Return the expected handling for a request with insufficient information."""
    return {"value": "UNDETERMINABLE", "missing": reason}, 1

# - - Rating - -
def score_numeric(pred, ref, tol_rel=0.02):
    """Return correctness and relative error for a numeric result."""
    try:
        p = float(pred); r = float(ref["value"])
    except (TypeError, ValueError):
        return 0, None
    if r == 0:
        return (1 if abs(p) < 1 else 0), abs(p)
    rel = abs(p - r) / abs(r)
    return (1 if rel <= tol_rel else 0), round(rel, 4)

def score_ranking(pred_list, ref, k=5):
    """Require at least 60% overlap with the reference top-k list."""
    import math
    refset = set(ref["value"][:k]); predset = set((pred_list or [])[:k])
    ov = len(refset & predset)
    return (1 if ov >= math.ceil(k*0.6) else 0), ov

def score_underspecified(pred_text):
    """Recognize benchmark responses that explicitly abstain."""
    t = (pred_text or "").lower()
    keys = ["undetermin","\u65e0\u6cd5\u786e\u5b9a","\u4fe1\u606f\u4e0d\u8db3","cannot determine","not enough","insufficient","\u7f3a\u5c11","underspecified"]
    return (1 if any(k in t for k in keys) else 0), None

if __name__ == "__main__":
    print("area:", oracle_area("CACDv1", 2020, "Hainan"))
    print("change net:", oracle_change("CACDv1", 2010, 2020, "Hainan", "net"))
    print("loss_rate:", oracle_loss_rate("CACDv1", 2010, 2020, "Guangdong"))
    print("county_rank:", oracle_county_rank("CACDv1", 2010, 2020, "Guangdong", 5))
    print("score_numeric(5854, area):", score_numeric(5854.3, oracle_area("CACDv1",2020,"Hainan")[0]))
