"""E3: 四省县域退出率箱线图 (CACD-v1主产品, 每点=一个县)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..")))
import config as CFG  # noqa: E402  (all data paths come from GCD_DATA_DIR)
CFG.setup_paths()
_os.makedirs(CFG.FIG_DIR, exist_ok=True)
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import apply_style, C_PROVINCE, savefig_all
import numpy as np

BASE = CFG.DATA_DIR; EXP = CFG.OUT_DIR; OUT = CFG.FIG_DIR
apply_style()
import matplotlib.pyplot as plt

with open(f"{EXP}/county_loss_CACDv1.json") as f:
    county = json.load(f)

PROV_ORDER = ["Hainan", "Guangdong", "Jiangxi", "Guangxi"]
PROV_ZH = {"Hainan":"海南", "Guangdong":"广东", "Jiangxi":"江西", "Guangxi":"广西"}

data = {p: [] for p in PROV_ORDER}
for r in county:
    if r["NAME_1"] in data and r["loss_rate_pct"] is not None:
        data[r["NAME_1"]].append(r["loss_rate_pct"])

fig, ax = plt.subplots(figsize=(5.6, 4.2))
box_data = [data[p] for p in PROV_ORDER]
bp = ax.boxplot(box_data, labels=[PROV_ZH[p] for p in PROV_ORDER], patch_artist=True,
                 showfliers=False, widths=0.5, medianprops=dict(color='black', lw=1.6))
for patch, p in zip(bp['boxes'], PROV_ORDER):
    patch.set_facecolor(C_PROVINCE[p]); patch.set_alpha(0.55); patch.set_edgecolor('#333333')
# overlay jittered points
rng = np.random.default_rng(42)
for i, p in enumerate(PROV_ORDER):
    y = data[p]
    x = rng.normal(i+1, 0.06, size=len(y))
    ax.scatter(x, y, s=10, color=C_PROVINCE[p], alpha=0.55, edgecolor='none', zorder=3)
ax.set_ylabel("县域退出率 (%, 2010-2020, CACD-v1)")
ax.set_xlabel("省份")
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_county_lossrate_boxplot")
plt.close(fig)
print("saved e3_county_lossrate_boxplot")
