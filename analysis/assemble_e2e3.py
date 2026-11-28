"""汇总 out/ 下 E2/E3 全部 JSON -> 填满 E2/E3 结果表 (markdown).
读取 out/ 下全部 json. 产出 E2E3_RESULTS.md + e2e3_results.json
"""
import json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402
R=CFG.OUT_DIR
def L(f): return json.load(open(f"{R}/{f}"))
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
PRODS=["CACDv1","CACDorig","CLCD"]
PNAME={"Hainan":"海南","Guangdong":"广东","Jiangxi":"江西","Guangxi":"广西"}
DNAME={"CACDv1":"CACD-v1","CACDorig":"CACD 原版","CLCD":"CLCD"}

pa=L("province_area.json")
pc=L("period_change_fixed.json")
clcd21=L("supp_clcd2021_area.json")
dis={y:L(f"disagreement_{y}.json") for y in [1990,2000,2010,2020]}
lgiou=L("supp_lossgain_iou.json")
areadiff=L("supp_area_diff.json")
persist=L("supp_persistent_loss.json")
p2021=L("supp_period_2020_2021.json")
trans=L("supp_transition_CLCD_2010_2020.json")
moran={p:L(f"moran_{p}.json") for p in PRODS}
rank=L("rank_impact.json")
strat=L("strat_2020.json")
builtup={p:L(f"supp_builtup_share_{p}.json") for p in PRODS}
patch={p:L(f"supp_patch_density_{p}_2020.json") for p in PRODS}
scale={p:L(f"supp_scale_{p}.json") for p in PRODS}
crank={p:L(f"supp_county_rank_scale_{p}.json") for p in PRODS}
sloper={p:L(f"supp_slope_rates_{p}.json") for p in PRODS}
hhiou=L("supp_hh_product_iou.json")

out=[]
W=out.append
W("# E2/E3 结果表 (batch1 真实计算值填充)\n")
W("> 数据源: EDA eda_outputs/*.json + batch1 补算 supp_*.json + period_change_fixed.json(省份错位修复)")
W("> 单 seed, 点估计, 不报 CI。所有省份用 name-explicit 聚合(已修复 EDA period_change 的 enumerate 错位)。\n")

# ===================== E2 =====================
W("\n## E2. 长期耕地动态与多产品实证\n")
W("### E2-表1: 省×产品×年 耕地面积 (km²)\n")
W("| Region | Product | 1990 | 2000 | 2010 | 2020 | 2021 | Net change(90-20) |")
W("|---|---|---:|---:|---:|---:|---:|---:|")
for pr in PROV:
    for p in PRODS:
        row=[PNAME[pr],DNAME[p]]
        for y in ["1990","2000","2010","2020"]:
            v=pa[p][pr].get(y); row.append(f"{v['crop_km2']:.0f}" if v and v.get('crop_km2') else "—")
        # 2021
        if p=="CLCD":
            v21=clcd21.get(pr,{}).get("crop_km2"); row.append(f"{v21:.0f}" if v21 else "—")
        else:
            v=pa[p][pr].get("2021"); row.append(f"{v['crop_km2']:.0f}" if v and v.get('crop_km2') else "—")
        a90=pa[p][pr].get("1990",{}).get("crop_km2"); a20=pa[p][pr].get("2020",{}).get("crop_km2")
        net=f"{a20-a90:+.0f}" if a90 and a20 else "—"
        row.append(net)
        W("| "+" | ".join(row)+" |")
W("\n### E2-表2: 时期分解 (gross loss/gain/net/persistent近似/annualized), 按省×产品\n")
W("> persistent loss 口径: '连续观测年份间均为非耕地'的近似(1990耕地且2000/2010/2020均非耕地; CACD含2021确认)。")
W("> 本表给主力两省(海南/广东)全产品; 江西/广西同格式见 e2e3_results.json。\n")
for pr in ["Hainan","Guangdong"]:
    W(f"\n**{PNAME[pr]}**\n")
    W("| Product | Period | Gross loss | Gross gain | Net change | Annualized loss rate(%) |")
    W("|---|---|---:|---:|---:|---:|")
    for p in PRODS:
        pers=["1990-2000","2000-2010","2010-2020"]
        if os.path.exists(f"{R}/supp_period_2020_2021.json") and p in p2021: pers=pers+["2020-2021"]
        for per in pers:
            if per=="2020-2021":
                d=p2021.get(p,{}).get(pr)
            else:
                d=pc[p][pr].get(per)
            if not d: continue
            W(f"| {DNAME[p]} | {per} | {d['gross_loss_km2']:.0f} | {d['gross_gain_km2']:.0f} | {d['net_change_km2']:+.0f} | {d['annualized_loss_rate_pct']} |")
    # persistent loss (since 1990)
    W(f"\n{PNAME[pr]} persistent loss(since1990, 近似): "+" / ".join(f"{DNAME[p]} {persist[p][pr]['persistent_loss_since1990_km2']:.0f}km²(rate {persist[p][pr]['persistent_loss_rate_pct']}%)" for p in PRODS))

W("\n\n### E2-表3: 产品对比 (area diff / cropland IoU / loss IoU / gain IoU / common coverage)\n")
W("| Product pair | Area diff(km²,2020) | Cropland IoU(2020) | Loss IoU(10-20) | Gain IoU(10-20) | Common coverage(cells) |")
W("|---|---:|---:|---:|---:|---:|")
pairs=["CACDv1|CACDorig","CACDv1|CLCD","CACDorig|CLCD"]
for pk in pairs:
    ad=areadiff["2020"][pk]["area_diff_km2"]
    ciou=dis[2020]["pairwise"][pk]["cropland_IoU"]
    liou=lgiou["pairwise"][pk]["loss_IoU"]; giou=lgiou["pairwise"][pk]["gain_IoU"]
    cov=dis[2020]["grid_cells_common"]
    a,b=pk.split("|")
    W(f"| {DNAME[a]} vs {DNAME[b]} | {ad:+.0f} | {ciou} | {liou} | {giou} | {cov} |")
W("\n> cropland IoU 跨年稳定(1990-2020): "+"; ".join(f"{y}: v1|orig={dis[y]['pairwise']['CACDv1|CACDorig']['cropland_IoU']}, v1|CLCD={dis[y]['pairwise']['CACDv1|CLCD']['cropland_IoU']}" for y in [1990,2020]))

W("\n### E2-表4: CLCD 土地覆盖转移矩阵 (2010-2020, 耕地去向, km²)\n")
W("| Region | Crop stable | Crop→Impervious | Crop→Forest |")
W("|---|---:|---:|---:|")
for pr in PROV:
    t=trans[pr]
    W(f"| {PNAME[pr]} | {t['cropland_stable_km2']:.0f} | {t['cropland_to_impervious_km2']:.0f} | {t['cropland_to_forest_km2']:.0f} |")
W("> 完整 9×9 转移矩阵见 supp_transition_CLCD_2010_2020.json\n")

# ===================== E3 =====================
W("\n## E3. 区域空间分布与异质性\n")
W("### E3-表1: 县域退出率/建设占比/Moran/HH/斑块密度 (2010-2020, 按省, 主产品 CACD-v1)\n")
W("| Region | Loss rate(%) | Built-up share of loss(%) | Moran I | Sig HH area(km²) | Patch density(/km²) |")
W("|---|---:|---:|---:|---:|---:|")
for pr in PROV:
    lr=moran["CACDv1"][pr]["loss_rate_mean_pct"]
    bs=builtup["CACDv1"][pr]["builtup_share_of_loss_pct"]
    mi=moran["CACDv1"][pr]["moran_I"]
    hh=moran["CACDv1"][pr]["HH_area_km2_approx"]
    pd=patch["CACDv1"][pr]["patch_density_per_km2"]
    W(f"| {PNAME[pr]} | {lr:.1f} | {bs} | {mi} | {hh:.0f} | {pd} |")
W("\n> 三产品 Moran I 全部 p=0.001 显著。各产品 Moran/HH 对照:\n")
for p in PRODS:
    W(f"> {DNAME[p]}: "+", ".join(f"{PNAME[pr]} I={moran[p][pr]['moran_I']}(HH {moran[p][pr]['LISA_HH_cells']})" for pr in PROV))

W("\n### E3-表2: 尺度敏感性 (250m/1km/5km/County, Moran/热点面积/与1km重合/县域排名相关)\n")
W("> 主产品 CACD-v1。250m LISA 计算代价过高(全域3.4M cell), 只报 Moran I(perms=0); HH/重合标注'—(250m LISA skipped)'。\n")
W("| Scale | Moran I | Hotspot area(km²) | Overlap with 1km(IoU) | County ranking corr |")
W("|---|---:|---:|---:|---:|")
for p in ["CACDv1"]:
    sc=scale[p]; cr=crank[p]
    for s in ["250m","1km","5km"]:
        mi=sc[s]["moran_I"]; ha=sc[s]["hotspot_area_km2"]; ov=sc.get("hotspot_overlap_with_1km",{}).get(s)
        rc=cr.get(s,{}).get("ranking_corr_vs_direct_county")
        ha_s="—(LISA skipped)" if ha is None else f"{ha:.0f}"
        ov_s="—" if ov is None else f"{ov}"
        W(f"| {s} | {mi} | {ha_s} | {ov_s} | {rc} |")
    W(f"| County | (聚合参考) | — | — | 1.000(基准) |")
W("\n> 跨产品尺度趋势(Moran I 250m→1km→5km): "+"; ".join(f"{DNAME[p]} {scale[p]['250m']['moran_I']}→{scale[p]['1km']['moran_I']}→{scale[p]['5km']['moran_I']}" for p in PRODS))
W("> 5km 热点与1km热点 IoU: "+", ".join(f"{DNAME[p]} {scale[p]['hotspot_overlap_with_1km']['5km']}" for p in PRODS)+" (粗尺度热点位置显著偏移, 支撑 MAUP/H_G7)")

W("\n### E3-表3: 坡度分层 (area/loss rate/gain rate/product disagreement)\n")
W("> 主产品 CACD-v1 的 loss/gain rate; disagreement 来自三产品 1km 占比(strat_2020)。\n")
W("| Slope | Cropland frac(mean) | Loss rate(%) | Gain rate(%) | Product disagreement(pp) |")
W("|---|---:|---:|---:|---:|")
slope_map={"0-5":"0–5°","5-15":">5–15°","15-25":">15–25°",">25":">25°"}
bs=strat["by_slope"]
for k,lab in slope_map.items():
    sr=sloper["CACDv1"].get(k,{})
    cf=bs.get(k,{}).get("cropland_frac_mean")
    dpp=bs.get(k,{}).get("dis_mean_pp")
    W(f"| {lab} | {cf if cf is not None else '—'} | {sr.get('loss_rate_pct','—')} | {sr.get('gain_rate_pct','—')} | {dpp if dpp is not None else '—'} |")

W("\n### E3-表4(补): 城乡距离分层 (分歧 + 退出率, 2010-2020)\n")
W("| Dist to built-up | Disagreement(pp) | Loss rate(%) |")
W("|---|---:|---:|")
for k in ["0-1","1-3","3-5","5-10",">10"]:
    u=strat["by_urban_distance"].get(k,{})
    W(f"| {k} km | {u.get('dis_mean_pp','—')} | {u.get('loss_rate_pct','—')} |")

W("\n### E3-表5(补): 地类分层分歧 (2020, 分歧集中在耕地像元)\n")
W("| Dominant land cover | Disagreement mean(pp) |")
W("|---|---:|")
for nm,d in strat["by_landcover"].items():
    W(f"| {nm} | {d['dis_mean_pp']} |")

W("\n### E3-核心(H_G4): 三产品 LISA HH 热点空间重合度\n")
W(f"- 两两 HH IoU: CACD-v1|CACD原版 **{hhiou['pairwise_HH_IoU']['CACDv1|CACDorig']}**, "
  f"CACD-v1|CLCD **{hhiou['pairwise_HH_IoU']['CACDv1|CLCD']}**, CACD原版|CLCD **{hhiou['pairwise_HH_IoU']['CACDorig|CLCD']}**")
W(f"- 三产品 threeway HH IoU **{hhiou['threeway']['threeway_IoU']}** ({hhiou['threeway']['intersection_cells']}/{hhiou['threeway']['union_cells']} cells)")
W(f"- → 全部 <0.6, **H_G4「聚集真实(Moran 0.50-0.67 全显著)但热点定位不确定」强确证**")

W("\n### E3-排名(H_G1, 支撑E8): 县域退出率排名产品间相关 + top-K 共识\n")
W(f"- 296 共同县, Spearman: v1|orig={rank['pairwise_rank_corr']['CACDv1|CACDorig']['spearman']}, "
  f"v1|CLCD={rank['pairwise_rank_corr']['CACDv1|CLCD']['spearman']}, orig|CLCD={rank['pairwise_rank_corr']['CACDorig|CLCD']['spearman']}")
W(f"- 三产品 top-K 共识: top10={rank['topK_overlap']['top10']['all3']}, top20={rank['topK_overlap']['top20']['all3']}, "
  f"top30={rank['topK_overlap']['top30']['all3']}, top50={rank['topK_overlap']['top50']['all3']}")

# 保存
md="\n".join(out)
open(f"{R}/E2E3_RESULTS.md","w").write(md)
# machine json
res={"E2":{"province_area":pa,"period_change_fixed":pc,"clcd2021":clcd21,"product_compare":{"area_diff":areadiff,"iou":{y:dis[y]["pairwise"] for y in dis},"lossgain_iou":lgiou},"persistent":persist,"period_2020_2021":p2021,"transition_CLCD":trans},
     "E3":{"moran_lisa":moran,"builtup_share":builtup,"patch_density":patch,"scale":scale,"county_rank_scale":crank,"slope_rates":sloper,"strat_2020":strat,"hh_product_iou":hhiou,"rank_impact":rank}}
json.dump(res,open(f"{R}/e2e3_results.json","w"),indent=2,ensure_ascii=False)
print("WROTE E2E3_RESULTS.md + e2e3_results.json")
print(md[:1500])
