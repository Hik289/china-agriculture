"""Generate matched clean and anomalous computation chains for the error audit.

The eight error categories cover spatial reference and units, raster alignment,
time range, category semantics, valid coverage, numerical consistency, spatial
aggregation, and interpretation. Known errors are injected into a source node.
Independent recomputation checks numerical anomalies before cases are retained.
"""
import os, sys, json, random, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402
CFG.setup_paths()
import spatial_tools as ST
from spatial_tools import ToolRegistry, call_tool

PROV_ZH = {"Hainan":"\u6d77\u5357","Guangdong":"\u5e7f\u4e1c","Jiangxi":"\u6c5f\u897f","Guangxi":"\u5e7f\u897f"}
PRODS = ["CACDv1","CACDorig","CLCD"]
rng = random.Random(123)

def _reg(): return ToolRegistry(10**9)

# Build the clean chain for the provincial cropland-loss rate.
def build_normal_chain(product, prov, t0, t1):
    """Calculate the clean spatial chain and return its results with node provenance."""
    r=_reg()
    ch=call_tool(r,"change",product=product,t0=t0,t1=t1,region=prov)
    nodes=[
        {"id":"n1_load_t0","op":"load_raster","params":{"product":product,"year":t0,"region":prov},"inputs":[],"note":"\u8f7d\u5165\u671f\u521d\u6805\u683c"},
        {"id":"n2_load_t1","op":"load_raster","params":{"product":product,"year":t1,"region":prov},"inputs":[],"note":"\u8f7d\u5165\u671f\u672b\u6805\u683c"},
        {"id":"n3_valid","op":"valid_range","params":{"mode":"intersect_t0_t1"},"inputs":["n1_load_t0","n2_load_t1"],"note":"\u4e24\u671f\u6709\u6548\u89c2\u6d4b\u8303\u56f4\u6c42\u4ea4"},
        {"id":"n4_change","op":"detect_change","params":{},"inputs":["n3_valid"],"output":{"gross_loss_km2":ch["gross_loss_km2"],"gross_gain_km2":ch["gross_gain_km2"]},"note":"\u53d8\u5316\u8bc6\u522b"},
        {"id":"n5_aggregate","op":"zonal_aggregate","params":{"unit":"km2","area_method":"lat_integral" if product!="CLCD" else "equal_area"},"inputs":["n4_change"],"output":{"base_area_km2":ch["base_area_km2"]},"note":"\u9762\u79ef\u805a\u5408"},
        {"id":"n6_loss_rate","op":"loss_rate","params":{},"inputs":["n4_change","n5_aggregate"],"output":{"loss_rate_pct":ch["loss_rate_pct"]},"note":"\u9000\u51fa\u7387=loss/base"},
    ]
    final={"loss_rate_pct":ch["loss_rate_pct"],"gross_loss_km2":ch["gross_loss_km2"]}
    return nodes, final, ch

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def inject(nodes, final, ch, product, prov, t0, t1, etype):
    """Inject a specified error and return the chain, anomalous result, and source node."""
    r=_reg(); nd=copy.deepcopy(nodes); src=None; af=copy.deepcopy(final)
    if etype=="spatial_ref_unit":
        # Simulate a unit mismatch that inflates reported loss area.
        src="n5_aggregate"
        for n in nd:
            if n["id"]==src: n["params"]["unit"]="m2_mislabeled_as_km2"; n["output"]={"base_area_km2":ch["base_area_km2"]*1e6}
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/(ch["base_area_km2"]*1e6)*100,6)
    elif etype=="raster_align":
        # Simulate false change from misaligned rasters.
        src="n3_valid"
        # Increase gross loss to represent the alignment error.
        bad_loss=round(ch["gross_loss_km2"]*1.5,2)
        for n in nd:
            if n["id"]==src: n["params"]["origin_offset_px"]=rng.choice([1,2,-1]); n["note"]+=" [\u539f\u70b9\u504f\u79fb\u672a\u6821\u6b63]"
            if n["id"]=="n4_change": n["output"]={"gross_loss_km2":bad_loss,"gross_gain_km2":round(ch["gross_gain_km2"]*1.4,2)}
        af["gross_loss_km2"]=bad_loss; af["loss_rate_pct"]=round(bad_loss/ch["base_area_km2"]*100,3)
    elif etype=="time_range":
        # Substitute a different observation year.
        src="n2_load_t1"
        cand=[y for y in [1990,2000,2010,2020] if y!=t1 and y!=t0]
        wrong_t1 = min(cand, key=lambda y: -abs(y-t1))  # The year that the difference between selection and true t1 is the most significant, ensures a clear deviation.
        wch=call_tool(r,"change",product=product,t0=t0,t1=wrong_t1,region=prov)
        for n in nd:
            if n["id"]==src: n["params"]["year"]=wrong_t1; n["note"]+=f" [\u8bef\u7528{wrong_t1}\u5e74]"
            if n["id"]=="n4_change": n["output"]={"gross_loss_km2":wch["gross_loss_km2"],"gross_gain_km2":wch["gross_gain_km2"]}
            if n["id"]=="n6_loss_rate": n["output"]={"loss_rate_pct":wch["loss_rate_pct"]}
        af["loss_rate_pct"]=wch["loss_rate_pct"]; af["gross_loss_km2"]=wch["gross_loss_km2"]
    elif etype=="category_meaning":
        # Simulate treating non-cropland CLCD classes as cropland.
        src="n1_load_t0"
        bad_base=round(ch["base_area_km2"]*1.25,2)
        for n in nd:
            if n["id"]==src: n["params"]["crop_values"]="[1,3]_\u542b\u704c\u6728\u8bef\u5e76"; n["note"]+=" [\u7c7b\u522b\u6620\u5c04\u542b\u4e0d\u53ef\u6bd4\u7c7b]"
            if n["id"]=="n5_aggregate": n["output"]={"base_area_km2":bad_base}
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/bad_base*100,3)
    elif etype=="valid_range":
        # Simulate treating missing observations as non-cropland.
        src="n3_valid"
        bad_loss=round(ch["gross_loss_km2"]+ch["base_area_km2"]*0.08,2)
        for n in nd:
            if n["id"]==src: n["params"]["mode"]="no_intersect_missing_as_noncrop"; n["note"]+=" [\u672a\u6c42\u6709\u6548\u8303\u56f4\u4ea4\u96c6]"
            if n["id"]=="n4_change": n["output"]={"gross_loss_km2":bad_loss,"gross_gain_km2":ch["gross_gain_km2"]}
        af["gross_loss_km2"]=bad_loss; af["loss_rate_pct"]=round(bad_loss/ch["base_area_km2"]*100,3)
    elif etype=="numeric_consistency":
        # Simulate constant cell area on a latitude-dependent geographic grid.
        src="n5_aggregate"
        bias = 0.9 if product!="CLCD" else 1.0  # Like metameters at low latitudes or small latitudes, close to 10%
        bad_base=round(ch["base_area_km2"]*bias,2)
        for n in nd:
            if n["id"]==src: n["params"]["area_method"]="pixel_count_no_lat_integral"; n["note"]+=" [\u50cf\u5143\u8ba1\u6570\u672a\u9010\u7eac\u5ea6\u79ef\u5206]"
            if n["id"]=="n5_aggregate": n["output"]={"base_area_km2":bad_base}
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/bad_base*100,3)
    elif etype=="spatial_aggregation":
        # Use total provincial area as the denominator instead of initial cropland area.
        src="n6_loss_rate"
        # The larger denominator understates the loss rate.
        prov_area=ch["base_area_km2"]/0.3  # Approximate: about 30% of the province is cultivated
        for n in nd:
            if n["id"]==src: n["params"]["denominator"]="province_total_area_not_cropland"; n["note"]+=" [\u5206\u6bcd\u8bef\u7528\u5168\u7701\u9762\u79ef]"
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/prov_area*100,3)
    elif etype=="result_interpretation":
        # Simulate interpreting one product's estimate as definitive.
        src="n6_loss_rate"
        for n in nd:
            if n["id"]==src: n["note"]+=" [\u5c06\u5355\u4ea7\u54c1\u7ed3\u679c\u5f53\u4f5c\u786e\u5b9a\u771f\u503c, \u672a\u63d0\u4e09\u4ea7\u54c1\u5206\u6b67]"
        # Keep the numeric value and inject an overconfident interpretation.
        af["interpretation_error"]="\u58f0\u79f0\u8be5\u9000\u51fa\u7387\u4e3a\u786e\u5b9a\u4e8b\u5b9e, \u5b9e\u9645\u4e09\u4ea7\u54c1\u5206\u6b67\u5927, \u5e94\u6807\u6ce8\u4e0d\u786e\u5b9a\u6027"
    return nd, af, src

ERROR_TYPES=["spatial_ref_unit","raster_align","time_range","category_meaning",
             "valid_range","numeric_consistency","spatial_aggregation","result_interpretation"]

def gen_cases(n_per_type=4):
    """Generate matched clean and anomalous chains with independently verified errors."""
    cases=[]
    PERIODS_ALL=[(2010,2020),(2000,2010),(1990,2000),(1990,2010),(1990,2020)]
    combos=[(p,pr,t0,t1) for p in PRODS for pr in PROV_ZH for (t0,t1) in PERIODS_ALL]  # 60/type
    for et in ERROR_TYPES:
        picks=rng.sample(combos, min(n_per_type, len(combos)))
        made=0
        for (p,pr,t0,t1) in picks:
            prov=PROV_ZH[pr]
            try:
                nodes,final,ch=build_normal_chain(p,prov,t0,t1)
                bad_nodes,bad_final,src=inject(nodes,final,ch,p,prov,t0,t1,et)
            except Exception:
                continue
            # Retain deviations above 5% and interpretation-layer errors.
            ref=ch["loss_rate_pct"]; fin=bad_final.get("loss_rate_pct")
            interp=bad_final.get("interpretation_error")
            valid = interp is not None or (fin is not None and ref is not None and abs(fin-ref)/max(abs(ref),1)>0.05)
            if not valid:
                continue
            cases.append({"case_id":f"normal_{et}_{len(cases):03d}","kind":"normal","error_type":None,
                          "error_source_node_id":None,"product":p,"province":prov,"t0":t0,"t1":t1,
                          "chain":nodes,"final_result":final,"reference":{"loss_rate_pct":ch["loss_rate_pct"],"gross_loss_km2":ch["gross_loss_km2"]}})
            cases.append({"case_id":f"anom_{et}_{len(cases):03d}","kind":"anomaly","error_type":et,
                          "error_source_node_id":src,"product":p,"province":prov,"t0":t0,"t1":t1,
                          "chain":bad_nodes,"final_result":bad_final,"reference":{"loss_rate_pct":ch["loss_rate_pct"],"gross_loss_km2":ch["gross_loss_km2"]}})
            made+=1
            if made>=n_per_type: break
    return cases

if __name__=="__main__":
    ST.warm_cache(products=("CACDv1",),provs=("Hainan",))
    cs=gen_cases(1)
    print(f"generated {len(cs)} cases")
    for c in cs[:2]:
        print(json.dumps(c,ensure_ascii=False)[:400])
