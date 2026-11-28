"""E3 补充: 耕地退出与城镇距离关系图 (横轴=期初建设用地边缘距离带, 纵轴=退出率%)."""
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

with open(f"{EXP}/e2e3_results.json") as f:
    E = json.load(f)
strat = E["E3"]["strat_2020"]["by_urban_distance"]

BANDS = ["0-1","1-3","3-5","5-10",">10"]
BAND_LABEL = ["0–1","1–3","3–5","5–10",">10"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8))
loss_rates = [strat[b]["loss_rate_pct"] for b in BANDS]
dis = [strat[b]["dis_mean_pp"] for b in BANDS]

ax1.plot(range(len(BANDS)), loss_rates, marker='o', color='#D55E00', lw=2.0)
ax1.set_xticks(range(len(BANDS))); ax1.set_xticklabels(BAND_LABEL)
ax1.set_xlabel("期初建设用地边缘距离 (km)")
ax1.set_ylabel("耕地退出率 (%)")
ax1.set_title("(a) 退出率 vs 城镇距离", fontsize=9.5)

ax2.plot(range(len(BANDS)), dis, marker='s', color='#0072B2', lw=2.0)
ax2.set_xticks(range(len(BANDS))); ax2.set_xticklabels(BAND_LABEL)
ax2.set_xlabel("期初建设用地边缘距离 (km)")
ax2.set_ylabel("三产品分歧 (百分点)")
ax2.set_title("(b) 产品分歧 vs 城镇距离", fontsize=9.5)

fig.suptitle("城乡梯度: 耕地退出与产品分歧 (2020, 四省合计)", fontsize=10.5, y=1.02)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_urban_distance")
plt.close(fig)
print("saved e3_urban_distance")
