"""E2 (v4 口径): 县域退出率产品一致性, CACD 家族均值 vs CLCD (296 共同县) + 原三产品两两副面板.
数据: out/county_loss_{CACDv1,CACDorig,CLCD}.json; 统计量以 out/supp_lineage_family.json 为准."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all

BASE = CFG.DATA_DIR; OUTD = f"{BASE}/out"; FIG = CFG.FIG_DIR
apply_style()
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
from scipy.stats import spearmanr

J = json.load(open(f"{OUTD}/supp_lineage_family.json"))
prods = ['CACDv1', 'CACDorig', 'CLCD']
PROD_ZH = {"CACDv1": "CACD-v1", "CACDorig": "CACD原版", "CLCD": "CLCD"}
cl = {p: {r['GID_3']: (r['loss_rate_pct'], r['NAME_1'], r['NAME_3']) for r in json.load(open(f'{OUTD}/county_loss_{p}.json'))} for p in prods}
common = set(cl['CACDv1'])
for p in prods: common &= {g for g in cl[p] if cl[p][g][0] is not None}
common = sorted(common)
V = {p: np.array([cl[p][g][0] for g in common]) for p in prods}
V['fam'] = (V['CACDv1'] + V['CACDorig']) / 2
names = [f"{cl['CLCD'][g][2]}({cl['CLCD'][g][1]})" for g in common]
n = len(common); assert n == J["n_common_counties"] == 296, n

def top(v, k=10): return set(np.argsort(-v, kind='stable')[:k])
tF, tC = top(V['fam']), top(V['CLCD'])
shared = tF & tC
assert sorted(names[i] for i in shared) == sorted(J["top10_family_CLCD_shared"]), [names[i] for i in shared]
S = J["family_vs_CLCD"]["(b)family_mean_lossrate"]
rho = spearmanr(V['fam'], V['CLCD'])[0]
assert abs(rho - S["spearman"]) < 1e-3, rho
ci = S["spearman_boot95"]

C_FAM, C_CLCD, C_BOTH = '#0072B2', '#E69F00', '#D55E00'
fig = plt.figure(figsize=(11.6, 6.9))
gs = gridspec.GridSpec(3, 2, width_ratios=[2.1, 1], wspace=0.30, hspace=0.62)
ax = fig.add_subplot(gs[:, 0])

x, y = V['fam'], V['CLCD']
lim = [0, max(x.max(), y.max()) * 1.06]
other = np.array([i not in (tF | tC) for i in range(n)])
ax.scatter(x[other], y[other], s=16, color='#8C8C8C', alpha=0.55, edgecolor='none', zorder=3, label=f'其余县 (n={other.sum()})')
iF = sorted(tF - shared); iC = sorted(tC - shared); iS = sorted(shared)
ax.scatter(x[iF], y[iF], s=60, marker='^', color=C_FAM, edgecolor='#222222', lw=0.6, zorder=5,
           label=f'仅 CACD 家族 top-10 (n={len(iF)})')
ax.scatter(x[iC], y[iC], s=55, marker='s', color=C_CLCD, edgecolor='#222222', lw=0.6, zorder=5,
           label=f'仅 CLCD top-10 (n={len(iC)})')
ax.scatter(x[iS], y[iS], s=230, marker='*', color=C_BOTH, edgecolor='#222222', lw=0.8, zorder=6,
           label=f'两者 top-10 重合 (n={len(iS)}: 深圳)')
ax.plot(lim, lim, color='#333333', lw=1.3, ls='--', zorder=4, label='1:1 线')
for i in iS:
    ax.annotate("深圳市 (广东)", xy=(x[i], y[i]), xytext=(x[i] - 13, y[i] + 4.5), fontsize=9.5, fontweight='bold',
                color='#111111', zorder=8, arrowprops=dict(arrowstyle='-', color='#333333', lw=0.8),
                path_effects=[pe.withStroke(linewidth=2.5, foreground='white')])
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
ax.set_xlabel("CACD 家族均值县域退出率 (%)\n[(CACD-v1 + CACD原版)/2]")
ax.set_ylabel("CLCD 县域退出率 (%)")
ov = S["topK_overlap"]; rnd = J["random_expected_topK_overlap"]
ax.text(0.03, 0.97,
        f"Spearman ρ = {S['spearman']:.3f}\n95% CI [{ci[0]:.2f}, {ci[1]:.2f}] (bootstrap 2000 次)\n"
        f"Kendall τ = {S['kendall']:.3f};  n = {n} 县\n"
        f"top-10 重合 {ov['top10']} 县 (随机期望 {rnd['top10']:.2f})",
        transform=ax.transAxes, va='top', ha='left', fontsize=9, zorder=10,
        bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#555555', alpha=0.95))
ax.legend(loc='lower right', fontsize=8, frameon=True, framealpha=0.95)
ax.set_title("(a) 县域耕地退出率产品一致性: CACD 家族均值 vs CLCD (2010-2020)", fontsize=11)
ax.text(0.0, -0.165, "数据: CACD-v1, CACD原版, CLCD; 2010-2020 县域退出率 (GADM 4.1 ADM3, 四省 296 个三产品共同有效县)",
        transform=ax.transAxes, fontsize=7, color='#333333', ha='left', va='top')

# sub-panels: original 3 pairwise, shared limits
pairs = [("CACDv1", "CACDorig"), ("CACDv1", "CLCD"), ("CACDorig", "CLCD")]
R = J["original_three_product"]; T10 = J["original_three_product_topK"]["top10"]
slim = [0, max(V[p].max() for p in prods) * 1.05]
for k, (a, b) in enumerate(pairs):
    s = fig.add_subplot(gs[k, 1])
    s.hexbin(V[a], V[b], gridsize=18, cmap='Blues', mincnt=1, extent=[*slim, *slim], alpha=0.85, zorder=2, linewidths=0.1)
    s.scatter(V[a], V[b], s=5, color='#333333', alpha=0.35, edgecolor='none', zorder=3)
    s.plot(slim, slim, color='#D55E00', lw=1.1, ls='--', zorder=4)
    s.set_xlim(slim); s.set_ylim(slim)
    s.set_xlabel(PROD_ZH[a] + " (%)", fontsize=8.5); s.set_ylabel(PROD_ZH[b] + " (%)", fontsize=8.5)
    s.tick_params(labelsize=7.5)
    key = f"{a}|{b}"
    s.set_title(f"({'bcd'[k]}) ρ={R[key]['spearman']:.3f}, top-10 重合 {T10[key]}", fontsize=8.8)
savefig_all(fig, f"{FIG}/e2_product_consistency_scatter_family")
plt.close(fig)
print("saved; top10 fam:", [names[i] for i in sorted(tF)], "clcd:", [names[i] for i in sorted(tC)], "shared:", [names[i] for i in iS])
print("shenzhen xy:", [(x[i], y[i]) for i in iS], "lim", lim)
