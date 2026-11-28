"""E8: 预算覆盖曲线 (核查网格占比% x 稳定退出覆盖% / 产品分歧覆盖%) + 权重敏感性图."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, savefig_all

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt
import numpy as np

with open(f"{CFG.E8_DIR}/e8_results.json") as f:
    e8 = json.load(f)

BUDGETS = ["1pct","5pct","10pct","20pct"]
BUDGET_VAL = [1,5,10,20]
METHODS = ["random","single_product_loss","equal_weight","geospatial_P"]
METHOD_ZH = {"random":"随机选取","single_product_loss":"单产品退出排名","equal_weight":"等权排序",
             "geospatial_P":"GeoSpatialAgent (P)"}
COLORS4 = {"random":"#999999","single_product_loss":"#E69F00","equal_weight":"#56B4E9","geospatial_P":"#D55E00"}

LINESTYLE4 = {"random":"-","single_product_loss":"-","equal_weight":"--","geospatial_P":"-"}
MARKER4 = {"random":"o","single_product_loss":"s","equal_weight":"^","geospatial_P":"*"}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax1, ax2 = axes
for m in METHODS:
    ys = [e8["budget_curve"][b][m]["stable_loss_cov"]*100 for b in BUDGETS]
    ms = 11 if m == "geospatial_P" else 7
    ax1.plot(BUDGET_VAL, ys, marker=MARKER4[m], ls=LINESTYLE4[m], color=COLORS4[m],
              label=METHOD_ZH[m], lw=2.0, ms=ms,
              markerfacecolor='none' if m=="equal_weight" else COLORS4[m], markeredgewidth=1.6)
ax1.set_xlabel("核查网格占比 (%)")
ax1.set_ylabel("稳定退出证据覆盖 (%)")
ax1.set_title("(a) 变化核查覆盖曲线", fontsize=10)
ax1.legend(fontsize=7.3, frameon=False, loc='lower right')

q_cov = [e8["budget_curve"][b]["Q_disagreement_coverage"]*100 for b in BUDGETS]
ax2.plot(BUDGET_VAL, q_cov, marker='s', color='#CC79A7', lw=2.0, label='Q (分歧) 覆盖 (按P排序选取)')
ax2.set_xlabel("核查网格占比 (%)")
ax2.set_ylabel("产品分歧总量覆盖 (%)")
ax2.set_title("(b) 分歧覆盖曲线 (P排序下)", fontsize=10)
ax2.legend(fontsize=7.5, frameon=False, loc='lower right')
fig.tight_layout()
savefig_all(fig, f"{OUT}/e8_budget_coverage_curve")
plt.close(fig)
print("saved e8_budget_coverage_curve")

# ---------------- weight sensitivity ----------------
ws = e8["weight_sensitivity_topK_IoU"]
ws_keys = sorted(ws.keys(), key=lambda k: float(k.split('_')[-1]))
xs = [float(k.split('_')[-1]) for k in ws_keys]
ys = [ws[k] for k in ws_keys]
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.plot(xs, ys, marker='o', color='#0072B2', lw=2.0)
ax.axhline(0.95, color='gray', ls='--', lw=0.8, label='0.95 稳健性参考线')
ax.set_xlabel("持续退出指标 S 权重")
ax.set_ylabel("相对默认排序 top-K 交并比 (IoU)")
ax.set_title("权重敏感性 (剩余权重按固定比例分配 B/H)", fontsize=9.8)
ax.legend(fontsize=8, frameon=False)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e8_weight_sensitivity")
plt.close(fig)
print("saved e8_weight_sensitivity")
