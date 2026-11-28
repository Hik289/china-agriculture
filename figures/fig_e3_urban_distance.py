"""Plot cropland loss rates by distance from the initial built-up footprint."""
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
ax1.set_xlabel('Distance to baseline built-up land (km)')
ax1.set_ylabel('Cropland loss rate (%)')
ax1.set_title('(a) Loss by distance to built-up land', fontsize=9.5)

ax2.plot(range(len(BANDS)), dis, marker='s', color='#0072B2', lw=2.0)
ax2.set_xticks(range(len(BANDS))); ax2.set_xticklabels(BAND_LABEL)
ax2.set_xlabel('Distance to baseline built-up land (km)')
ax2.set_ylabel('Product disagreement (percentage points)')
ax2.set_title('(b) Disagreement by distance to built-up land', fontsize=9.5)

fig.suptitle('Cropland loss and product disagreement along the urban–rural gradient (2020)', fontsize=10.5, y=1.02)
fig.tight_layout()
savefig_all(fig, f"{OUT}/e3_urban_distance")
plt.close(fig)
print("saved e3_urban_distance")
