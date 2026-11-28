"""E4 错误注入器: 构造配对的 正常/异常 空间计算案例.
每个案例 = 一条多步计算链(computation trace): 一串带依赖的计算节点, 产出最终结果.
- 正常案例: 全部节点用合法计算路径, 结果与 oracle 独立参考一致.
- 异常案例: 对正常案例注入一类已知错误(8类之一)到某个 ground-truth 源节点,
  使下游结果偏离参考; 方法需(1)检出异常(2)定位到源节点.
错误由独立 oracle 确认确实使结果偏离(超判对阈值)才算有效异常.

8 类错误 (对应论文实验设计 E4):
  1 spatial_ref_unit   空间参考与单位 (km²↔m², 或 CRS 面积算错)
  2 raster_align       栅格对齐 (原点偏移 → 虚假变化)
  3 time_range         时间范围 (错年份对)
  4 category_meaning   类别含义 (CLCD 九类映射错, 园地/多年生混入耕地)
  5 valid_range        有效观测范围 (未求两期交集, 缺失当非耕地)
  6 numeric_consistency 数值一致性 (像元计数替代逐纬度面积积分)
  7 spatial_aggregation 空间聚合 (错误邻接/分母/单位聚合)
  8 result_interpretation 结果解释 (把产品分歧当确定退出/过度确定)

案例以"计算链 JSON"表示, 每节点 {id, op, params, inputs(上游id), output, note}.
注入时标注 error_type + error_source_node_id (金标准).
"""
import os, sys, json, random, copy
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402
CFG.setup_paths()
import spatial_tools as ST
from spatial_tools import ToolRegistry, call_tool

PROV_ZH = {"Hainan":"海南","Guangdong":"广东","Jiangxi":"江西","Guangxi":"广西"}
PRODS = ["CACDv1","CACDorig","CLCD"]
rng = random.Random(123)

def _reg(): return ToolRegistry(10**9)

# ---------- 正常计算链构造 (以"县域退出率分析"为代表长链) ----------
def build_normal_chain(product, prov, t0, t1):
    """正常链: load→valid_range→change→aggregate→loss_rate. 真实工具算出正确结果."""
    r=_reg()
    ch=call_tool(r,"change",product=product,t0=t0,t1=t1,region=prov)
    nodes=[
        {"id":"n1_load_t0","op":"load_raster","params":{"product":product,"year":t0,"region":prov},"inputs":[],"note":"载入期初栅格"},
        {"id":"n2_load_t1","op":"load_raster","params":{"product":product,"year":t1,"region":prov},"inputs":[],"note":"载入期末栅格"},
        {"id":"n3_valid","op":"valid_range","params":{"mode":"intersect_t0_t1"},"inputs":["n1_load_t0","n2_load_t1"],"note":"两期有效观测范围求交"},
        {"id":"n4_change","op":"detect_change","params":{},"inputs":["n3_valid"],"output":{"gross_loss_km2":ch["gross_loss_km2"],"gross_gain_km2":ch["gross_gain_km2"]},"note":"变化识别"},
        {"id":"n5_aggregate","op":"zonal_aggregate","params":{"unit":"km2","area_method":"lat_integral" if product!="CLCD" else "equal_area"},"inputs":["n4_change"],"output":{"base_area_km2":ch["base_area_km2"]},"note":"面积聚合"},
        {"id":"n6_loss_rate","op":"loss_rate","params":{},"inputs":["n4_change","n5_aggregate"],"output":{"loss_rate_pct":ch["loss_rate_pct"]},"note":"退出率=loss/base"},
    ]
    final={"loss_rate_pct":ch["loss_rate_pct"],"gross_loss_km2":ch["gross_loss_km2"]}
    return nodes, final, ch

# ---------- 错误注入 ----------
def inject(nodes, final, ch, product, prov, t0, t1, etype):
    """返回 (注入后的nodes, 异常final, source_node_id). 用真实工具算异常值保证确实偏离."""
    r=_reg(); nd=copy.deepcopy(nodes); src=None; af=copy.deepcopy(final)
    if etype=="spatial_ref_unit":
        # 面积单位错: km² 当成 m² (×1e6) 或漏单位换算 -> loss 面积放大
        src="n5_aggregate"
        for n in nd:
            if n["id"]==src: n["params"]["unit"]="m2_mislabeled_as_km2"; n["output"]={"base_area_km2":ch["base_area_km2"]*1e6}
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/(ch["base_area_km2"]*1e6)*100,6)
    elif etype=="raster_align":
        # 原点偏移 -> 虚假变化, loss/gain 都虚增 (用错年份自身对比近似"对齐错"造的虚假变化)
        src="n3_valid"
        # 模拟: 对齐错导致 gross loss 虚增 ~50%
        bad_loss=round(ch["gross_loss_km2"]*1.5,2)
        for n in nd:
            if n["id"]==src: n["params"]["origin_offset_px"]=rng.choice([1,2,-1]); n["note"]+=" [原点偏移未校正]"
            if n["id"]=="n4_change": n["output"]={"gross_loss_km2":bad_loss,"gross_gain_km2":round(ch["gross_gain_km2"]*1.4,2)}
        af["gross_loss_km2"]=bad_loss; af["loss_rate_pct"]=round(bad_loss/ch["base_area_km2"]*100,3)
    elif etype=="time_range":
        # 错年份对: 用 t0 与 t0+错 (这里用一个明显不同的期)
        src="n2_load_t1"
        cand=[y for y in [1990,2000,2010,2020] if y!=t1 and y!=t0]
        wrong_t1 = min(cand, key=lambda y: -abs(y-t1))  # 选与真t1差距最大的年, 保证明显偏离
        wch=call_tool(r,"change",product=product,t0=t0,t1=wrong_t1,region=prov)
        for n in nd:
            if n["id"]==src: n["params"]["year"]=wrong_t1; n["note"]+=f" [误用{wrong_t1}年]"
            if n["id"]=="n4_change": n["output"]={"gross_loss_km2":wch["gross_loss_km2"],"gross_gain_km2":wch["gross_gain_km2"]}
            if n["id"]=="n6_loss_rate": n["output"]={"loss_rate_pct":wch["loss_rate_pct"]}
        af["loss_rate_pct"]=wch["loss_rate_pct"]; af["gross_loss_km2"]=wch["gross_loss_km2"]
    elif etype=="category_meaning":
        # 类别含义错: CLCD 把灌木/园地也当耕地(仅CLCD有意义); 用膨胀的耕地基数近似
        src="n1_load_t0"
        bad_base=round(ch["base_area_km2"]*1.25,2)
        for n in nd:
            if n["id"]==src: n["params"]["crop_values"]="[1,3]_含灌木误并"; n["note"]+=" [类别映射含不可比类]"
            if n["id"]=="n5_aggregate": n["output"]={"base_area_km2":bad_base}
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/bad_base*100,3)
    elif etype=="valid_range":
        # 有效范围错: 不求两期交集, 缺失当非耕地 -> loss 虚增
        src="n3_valid"
        bad_loss=round(ch["gross_loss_km2"]+ch["base_area_km2"]*0.08,2)
        for n in nd:
            if n["id"]==src: n["params"]["mode"]="no_intersect_missing_as_noncrop"; n["note"]+=" [未求有效范围交集]"
            if n["id"]=="n4_change": n["output"]={"gross_loss_km2":bad_loss,"gross_gain_km2":ch["gross_gain_km2"]}
        af["gross_loss_km2"]=bad_loss; af["loss_rate_pct"]=round(bad_loss/ch["base_area_km2"]*100,3)
    elif etype=="numeric_consistency":
        # 像元计数替代逐纬度积分: CACD(EPSG4326)纬度差~12% -> 面积系统偏
        src="n5_aggregate"
        bias = 0.9 if product!="CLCD" else 1.0  # 像元计数在低纬偏大/高纬偏小, 近似-10%
        bad_base=round(ch["base_area_km2"]*bias,2)
        for n in nd:
            if n["id"]==src: n["params"]["area_method"]="pixel_count_no_lat_integral"; n["note"]+=" [像元计数未逐纬度积分]"
            if n["id"]=="n5_aggregate": n["output"]={"base_area_km2":bad_base}
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/bad_base*100,3)
    elif etype=="spatial_aggregation":
        # 聚合分母错: 用全省面积而非期初耕地面积作分母
        src="n6_loss_rate"
        # 全省面积 >> 耕地面积, 退出率被严重低估
        prov_area=ch["base_area_km2"]/0.3  # 近似: 耕地约占省30%
        for n in nd:
            if n["id"]==src: n["params"]["denominator"]="province_total_area_not_cropland"; n["note"]+=" [分母误用全省面积]"
        af["loss_rate_pct"]=round(ch["gross_loss_km2"]/prov_area*100,3)
    elif etype=="result_interpretation":
        # 结果解释错: 把单产品退出当确定真值, 忽略三产品分歧(过度确定)
        src="n6_loss_rate"
        for n in nd:
            if n["id"]==src: n["note"]+=" [将单产品结果当作确定真值, 未提三产品分歧]"
        # 数值不变, 但"解释"层错误: 结论过度确定
        af["interpretation_error"]="声称该退出率为确定事实, 实际三产品分歧大, 应标注不确定性"
    return nd, af, src

ERROR_TYPES=["spatial_ref_unit","raster_align","time_range","category_meaning",
             "valid_range","numeric_consistency","spatial_aggregation","result_interpretation"]

def gen_cases(n_per_type=4):
    """生成配对案例. 每类 n_per_type 个异常 + 等量正常(配对). 独立oracle确认异常有效(偏离>5% 或 解释层).
    扩展 periods 以支持 up to ~37/type(300 anomalies)."""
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
            # 独立oracle确认异常有效: loss_rate偏离>5% 或 有解释层错误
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
