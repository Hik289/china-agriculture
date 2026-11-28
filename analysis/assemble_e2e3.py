"""Assemble E2/E3 results into a Markdown report and a machine-readable summary."""
import json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402
R=CFG.OUT_DIR
def L(f): return json.load(open(f"{R}/{f}"))
PROV=["Hainan","Guangdong","Jiangxi","Guangxi"]
PRODS=["CACDv1","CACDorig","CLCD"]
PNAME={"Hainan":'Hainan',"Guangdong":'Guangdong',"Jiangxi":'Jiangxi',"Guangxi":'Guangxi'}
DNAME={"CACDv1":"CACD-v1","CACDorig":'Original CACD',"CLCD":"CLCD"}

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
W('# E2/E3 empirical results\n')
W('> Inputs come from the exploratory summaries, the supplemental calculations (supp_*.json), and the corrected change estimates (period_change_fixed.json).')
W('> Tables report point estimates from one random seed without confidence intervals. Province names, rather than source row order, determine aggregation.\n')

# ===================== E2 =====================
W('\n## E2. Long-term cropland dynamics and differences between products\n')
W('### E2 Table 1. Cropland area by province, product, and year (km²)\n')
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
W('\n### E2 Table 2. Gross loss, gross gain, net change, and annualized loss by province and product\n')
W('> Persistent loss identifies 1990 cropland observed as non-cropland in 2000, 2010, and 2020. CACD also provides a 2021 check.')
W('> The table covers all products for Hainan and Guangdong. See e2e3_results.json for Jiangxi and Guangxi.\n')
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
    W(f"\n{PNAME[pr]} approximate persistent loss since 1990: "+" / ".join(f"{DNAME[p]} {persist[p][pr]['persistent_loss_since1990_km2']:.0f}km²(rate {persist[p][pr]['persistent_loss_rate_pct']}%)" for p in PRODS))

W('\n\n### E2 Table 3. Area difference, pairwise overlap, and shared valid coverage\n')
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
W('\n> Cropland IoU across years (1990–2020): '+"; ".join(f"{y}: v1|orig={dis[y]['pairwise']['CACDv1|CACDorig']['cropland_IoU']}, v1|CLCD={dis[y]['pairwise']['CACDv1|CLCD']['cropland_IoU']}" for y in [1990,2020]))

W('\n### E2 Table 4. CLCD land-cover transitions from cropland (2010–2020, km²)\n')
W("| Region | Crop stable | Crop→Impervious | Crop→Forest |")
W("|---|---:|---:|---:|")
for pr in PROV:
    t=trans[pr]
    W(f"| {PNAME[pr]} | {t['cropland_stable_km2']:.0f} | {t['cropland_to_impervious_km2']:.0f} | {t['cropland_to_forest_km2']:.0f} |")
W('> See supp_transition_CLCD_2010_2020.json for the complete 9 × 9 transition matrix.\n')

# ===================== E3 =====================
W('\n## E3. Spatial patterns and heterogeneity\n')
W('### E3 Table 1. County cropland loss, built-up transitions, clustering, and patch density (CACD-v1)\n')
W("| Region | Loss rate(%) | Built-up share of loss(%) | Moran I | Sig HH area(km²) | Patch density(/km²) |")
W("|---|---:|---:|---:|---:|---:|")
for pr in PROV:
    lr=moran["CACDv1"][pr]["loss_rate_mean_pct"]
    bs=builtup["CACDv1"][pr]["builtup_share_of_loss_pct"]
    mi=moran["CACDv1"][pr]["moran_I"]
    hh=moran["CACDv1"][pr]["HH_area_km2_approx"]
    pd=patch["CACDv1"][pr]["patch_density_per_km2"]
    W(f"| {PNAME[pr]} | {lr:.1f} | {bs} | {mi} | {hh:.0f} | {pd} |")
W("\n> Global Moran's I is significant for all three products (p = 0.001). Product-level Moran's I and high-high hotspot counts follow.\n")
for p in PRODS:
    W(f"> {DNAME[p]}: "+", ".join(f"{PNAME[pr]} I={moran[p][pr]['moran_I']}(HH {moran[p][pr]['LISA_HH_cells']})" for pr in PROV))

W("\n### E3 Table 2. Scale sensitivity of Moran's I, hotspot area, overlap, and county ranks\n")
W("> For CACD-v1 at 250 m, the 3.4 million cells made local inference impractical. The table reports global Moran's I without permutations and omits hotspot area and overlap.\n")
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
    W("| County | Aggregation reference | — | — | 1.000 (baseline) |")
W("\n> Global Moran's I across scales (250 m → 1 km → 5 km): "+"; ".join(f"{DNAME[p]} {scale[p]['250m']['moran_I']}→{scale[p]['1km']['moran_I']}→{scale[p]['5km']['moran_I']}" for p in PRODS))
W('> Hotspot IoU between 5 km and 1 km: '+", ".join(f"{DNAME[p]} {scale[p]['hotspot_overlap_with_1km']['5km']}" for p in PRODS)+' (Coarser grids change hotspot locations, consistent with a scale effect.)')

W('\n### E3 Table 3. Cropland rates and product disagreement by slope class\n')
W('> Loss and gain rates use CACD-v1. Disagreement compares the three product fractions at 1 km (strat_2020).\n')
W("| Slope | Cropland frac(mean) | Loss rate(%) | Gain rate(%) | Product disagreement(pp) |")
W("|---|---:|---:|---:|---:|")
slope_map={"0-5":"0–5°","5-15":">5–15°","15-25":">15–25°",">25":">25°"}
bs=strat["by_slope"]
for k,lab in slope_map.items():
    sr=sloper["CACDv1"].get(k,{})
    cf=bs.get(k,{}).get("cropland_frac_mean")
    dpp=bs.get(k,{}).get("dis_mean_pp")
    W(f"| {lab} | {cf if cf is not None else '—'} | {sr.get('loss_rate_pct','—')} | {sr.get('gain_rate_pct','—')} | {dpp if dpp is not None else '—'} |")

W('\n### E3 Table 4. Product disagreement and loss by distance to built-up land (2010–2020)\n')
W("| Dist to built-up | Disagreement(pp) | Loss rate(%) |")
W("|---|---:|---:|")
for k in ["0-1","1-3","3-5","5-10",">10"]:
    u=strat["by_urban_distance"].get(k,{})
    W(f"| {k} km | {u.get('dis_mean_pp','—')} | {u.get('loss_rate_pct','—')} |")

W('\n### E3 Table 5. Product disagreement by dominant land cover (2020)\n')
W("| Dominant land cover | Disagreement mean(pp) |")
W("|---|---:|")
for nm,d in strat["by_landcover"].items():
    W(f"| {nm} | {d['dis_mean_pp']} |")

W('\n### E3. Overlap of high-high hotspots across products\n')
W(f"- Pairwise hotspot IoU: CACD-v1 vs. original CACD **{hhiou['pairwise_HH_IoU']['CACDv1|CACDorig']}**, "
  f"CACD-v1 vs. CLCD **{hhiou['pairwise_HH_IoU']['CACDv1|CLCD']}**, original CACD vs. CLCD **{hhiou['pairwise_HH_IoU']['CACDorig|CLCD']}**")
W(f"- Three-way hotspot IoU: **{hhiou['threeway']['threeway_IoU']}** ({hhiou['threeway']['intersection_cells']}/{hhiou['threeway']['union_cells']} cells)")
W("- Significant global clustering (Moran's I 0.50–0.67) coexists with low hotspot overlap.")

W('\n### E3. Agreement on county loss-rate ranks and top-k lists\n')
W(f"- Spearman correlation across 296 matched counties: v1|orig={rank['pairwise_rank_corr']['CACDv1|CACDorig']['spearman']}, "
  f"v1|CLCD={rank['pairwise_rank_corr']['CACDv1|CLCD']['spearman']}, orig|CLCD={rank['pairwise_rank_corr']['CACDorig|CLCD']['spearman']}")
W(f"- Three-way top-k overlap: top10={rank['topK_overlap']['top10']['all3']}, top20={rank['topK_overlap']['top20']['all3']}, "
  f"top30={rank['topK_overlap']['top30']['all3']}, top50={rank['topK_overlap']['top50']['all3']}")

# Save
md="\n".join(out)
open(f"{R}/E2E3_RESULTS.md","w").write(md)
# machine json
res={"E2":{"province_area":pa,"period_change_fixed":pc,"clcd2021":clcd21,"product_compare":{"area_diff":areadiff,"iou":{y:dis[y]["pairwise"] for y in dis},"lossgain_iou":lgiou},"persistent":persist,"period_2020_2021":p2021,"transition_CLCD":trans},
     "E3":{"moran_lisa":moran,"builtup_share":builtup,"patch_density":patch,"scale":scale,"county_rank_scale":crank,"slope_rates":sloper,"strat_2020":strat,"hh_product_iou":hhiou,"rank_impact":rank}}
json.dump(res,open(f"{R}/e2e3_results.json","w"),indent=2,ensure_ascii=False)
print("WROTE E2E3_RESULTS.md + e2e3_results.json")
print(md[:1500])
