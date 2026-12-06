<div align="center">

# Cropland Change and Field Verification

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11-3776AB.svg" alt="Python 3.11"></a>
</p>

<p align="center">
  <a href="#-motivation"><b>Motivation</b></a> &nbsp;·&nbsp;
  <a href="#-analysis-pipeline"><b>Analysis Pipeline</b></a> &nbsp;·&nbsp;
  <a href="#-requirements"><b>Requirements</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-results"><b>Reproducing Results</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

Replication code for *Cropland Loss Hotspots and Verification Priorities under Disagreement among Remote Sensing Datasets: Evidence from Hainan and Guangdong*. The study compares three annual 30 m land-cover datasets across Hainan, Guangdong, Jiangxi, and Guangxi. It asks how the choice of dataset changes the places selected for field checks.

## 📌 At a Glance

| Question | What the package provides |
| :-- | :-- |
| **Do the datasets agree on the regional pattern?** | Province-level change estimates and spatial autocorrelation tests. |
| **Do they point to the same places?** | County loss-rate rankings and local hotspot comparisons after multiple-testing correction. |
| **What happens when field capacity is limited?** | A comparison of shortlists for corroborated change and for disagreement between datasets. |
| **Where should I start?** | Install the dependencies and run the processed-data workflow. |

## 💡 Motivation

<p align="center">
  <img src="docs/figures/motivation-map.png" width="880" alt="Side-by-side maps of the top ten county-level cropland-loss candidates from the CACD family and CLCD">
</p>

The datasets agree that cropland loss is spatially clustered. Agreement weakens when the task is to choose where to inspect first. In the 2010–2020 comparison, only one county-level unit appears in both top-ten lists for the CACD family and CLCD, even though their rankings across 296 units are moderately correlated. The two maps show how a different source can send a field team to a different set of places.

## 🧩 Analysis Pipeline

<p align="center">
  <img src="docs/figures/analysis-pipeline.svg" width="880" alt="Workflow diagram showing harmonized maps, parallel hotspot and county-rank comparisons, and two field-verification shortlists">
</p>

The workflow aligns inputs, identifies cropland loss and gain, and compares the resulting hotspots and rankings. The two CACD releases are treated as one dataset family in the main comparison. The workflow then demonstrates separate shortlists for corroborated change and for locations where datasets disagree. Both shortlists are candidates for independent verification.

## 💻 Requirements

The core replication runs on local data and requires no model service. Optional live evaluation uses a compatible external model service configured separately.

```bash
git clone https://github.com/Hik289/china-agriculture.git
cd china-agriculture
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## 📁 Repository Structure

```text
analysis/                  Empirical analyses, robustness checks, and verification rankings
audit/                     Checks for benchmark and evaluation leakage
data_prep/                 Raster acquisition, clipping, and spatial caches
docs/figures/              Repository maps and workflow illustrations
figures/                   Scripts for study figures
geospatial_agent/          Benchmark, spatial tools, agent, and scoring
tests/                     Core spatial metrics tests
config.py                  Data and output location settings
```

## 🧪 Reproducing Results

Run the examples from the repository root. Use a working copy of the data when regenerating archived results.

### 1. Reproduce from processed data

Extract the separate `geo-cropland-disagreement-data.tar.gz` beside the checkout. Point the code at the extracted `data/` directory.

```bash
export GCD_DATA_DIR="$(cd ../geo-cropland-disagreement-data/data && pwd)"
export GCD_FIG_DIR="$GCD_DATA_DIR/figures"

python analysis/rank_impact.py
python analysis/supp_lineage_family.py
python analysis/assemble_e2e3.py
python figures/fig_e3_scale_sensitivity.py
python figures/fig_e8_budget_curve.py
```

This run rebuilds the county-rank comparison, empirical summary, and selected figures. Results go to `out/` inside the data directory and figures go to `GCD_FIG_DIR`. Rebuilding all draft maps requires the boundary inputs and cropped source rasters.

### 2. Rebuild cropland change from source rasters

Set `GCD_DATA_DIR` and place the boundary inputs in its `boundary/` directory, following [config.py](config.py). The acquisition script downloads national rasters, crops them to the study region, and clears the downloaded copies after clipping.

```bash
python data_prep/dl_crop.py
python analysis/analyze.py
python analysis/period_change_fixed.py
for year in 1990 2000 2010 2020; do
  python analysis/analyze2.py "$year"
done
python analysis/supp_e2.py all
```

### 3. Rebuild the spatial comparisons and shortlists

```bash
for product in CACDv1 CACDorig CLCD; do
  python analysis/analyze3b.py "$product"
done
python analysis/analyze4.py 2020
python analysis/supp_e3.py all

for product in CACDv1 CACDorig CLCD CACDfam; do
  python analysis/supp_lisa_fdr.py run "$product"
done
python analysis/supp_lisa_fdr.py combine
python analysis/rank_impact.py
python analysis/supp_lineage_family.py
python analysis/anchor1.py
python analysis/assemble_e2e3.py
python analysis/e8_governance/build_e8.py
```

The spatial results go to `out/`. Verification-priority grids and budget-coverage results go to `e8_out/`. With the original inputs in place, `bash figures/run_all_v2.sh` regenerates the draft map set.

### 4. Review the archived agent evaluation

The companion archive includes benchmark tasks and results. Run `python audit/score_nolabel.py` to regenerate the archived diagnostic summary. The evaluation runner sends the agent the task ID and question. Reference answers are available to the scorer. The audit scripts document how this boundary was tested.

## 💾 Data and Availability

The companion archive contains processed statistics, selected intermediate rasters, benchmark tasks, and archived evaluation results. Large source rasters are available from their providers.

| Product or geometry | Source |
| :-- | :-- |
| Extended CACD, 1990–2023 | [Zenodo](https://doi.org/10.5281/zenodo.16927779) |
| Original CACD, 1986–2021 | [Zenodo](https://doi.org/10.5281/zenodo.7936885) |
| CLCD, 1985–2024 | [Zenodo](https://doi.org/10.5281/zenodo.15853565) |
| Administrative geometry, GADM 4.1 | [GADM terms](https://www.gadm.org/license.html) |

Follow the source terms for each input. The repository maps use the research boundaries applied in the analysis. Publication maps require the journal's standard basemap.

## 🧭 Interpretation and Reproducibility

- **Dataset agreement** measures consistency between estimates. Shared observations can produce shared errors, so field or image checks are needed to establish accuracy.
- **Verification priorities** illustrate how two selection rules allocate a fixed number of checks. Their coverage curves use constructed proxy outcomes.
- **Agent evaluation** uses a held-out set drawn from the same question templates as development. Record input versions, the commit, package versions, and command-line arguments when reproducing a run.

## 📝 Citation

Anonymous. *Cropland Loss Hotspots and Verification Priorities under Disagreement among Remote Sensing Datasets: Evidence from Hainan and Guangdong*. Manuscript.

## 📜 License

Code is available under the [MIT License](LICENSE). The underlying datasets follow their respective terms.
