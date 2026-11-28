# Cropland-Product Disagreement Replication Package

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT license"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Python-3.11-3776AB.svg" alt="Python 3.11"></a>
</p>

This repository contains replication code and analysis for the manuscript

> Anonymous. “多源耕地产品差异下的耕地退出热点识别与核查优先级——以海南、广东为重点研究区域.” Manuscript prepared for *Tropical Geography* (《热带地理》).

We compare three 30 m cropland products in Hainan, Guangdong, Jiangxi, and Guangxi. The analysis traces how product disagreement changes county rankings, local hotspot locations, and priorities for field verification, focusing on 2010–2020.

## At A Glance

| Artifact review question | Entry point |
| --- | --- |
| Research question | How does cropland-product choice affect the location of loss hotspots and the counties selected for follow-up? |
| Core method | Compare the CACD product family with CLCD using county ranks and local spatial association with false-discovery-rate control. |
| Included artifacts | Raster preparation, empirical analyses, figure scripts, benchmark construction, evaluation, and audit code. |
| Fast validation | Run the unit tests, then rebuild the results summary and county rankings from the companion processed data. |
| Paper-scale reproduction | Rebuild raster-derived statistics, hotspot comparisons, and the verification-priority demonstration as described below. |

## Motivation

```mermaid
flowchart LR
    A["CACD-v1 and original CACD"] --> B["CACD family"]
    B --> D["County ranks and local hotspots"]
    C["CLCD"] --> D
    D --> E["Field-verification priorities"]
```

All three products show spatial clustering of cropland loss. The CACD family and CLCD have an intersection over union of 0.059 for high–high hotspots after false-discovery-rate correction. Across 296 counties, their loss-rate rankings have a Spearman correlation of 0.644 and share one county in the top ten.

## Key Contributions

- Compare decadal cropland change and cross-product disagreement across four southern Chinese provinces.
- Account for shared product lineage by combining the two CACD versions in the primary comparison with CLCD.
- Measure how product choice changes local hotspots and county rankings under multiple-testing correction and sensitivity checks.
- Demonstrate separate priorities for stable loss evidence and follow-up investigation of product disagreement.
- Provide a separate blind evaluation of the analysis agent and audit scripts for tracing leakage in earlier evaluation protocols.

## API Requirements

**The empirical analyses, figure scripts, and archived evaluation results can be used locally without model credentials.** Rebuilding the source rasters requires access to the public data providers. A new agent evaluation uses the reader’s own model-service configuration.

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- .env.example                  # Optional local model configuration
|-- config.py                     # Data and output paths
|-- data_prep/                    # Raster downloads, clipping, and spatial caches
|-- analysis/                     # E2/E3 results and robustness checks
|   `-- e8_governance/             # E8 verification-priority analysis
|-- figures/                      # Plots and draft maps
|-- geospatial_agent/
|   |-- agents/                    # Agent and comparison methods
|   |-- bench/                     # Benchmark construction and leakage checks
|   |-- eval/                      # Evaluation and scoring
|   `-- infra/                     # Spatial tools and model client
|-- audit/                        # Earlier evaluation audits
`-- tests/                        # Core spatial metrics tests
```

## Quick Start

### Requirements

```bash
git clone https://github.com/Hik289/china-agriculture.git
cd china-agriculture

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

Use Python 3.11 for the documented setup. The geospatial stack includes Rasterio, GeoPandas, Pyogrio, PyProj, PySAL, and Exactextract. Install a Simplified Chinese font such as Noto Sans CJK SC to render figure labels.

## Reproducing Results

For a quick check, extract the separate `geo-cropland-disagreement-data.tar.gz` next to this checkout and run Step 1. Steps 2 and 3 rebuild statistics from source rasters. Run commands from the repository root unless a command specifies a different working directory.

### 1. Processed Data and Figures

```bash
export GCD_DATA_DIR="$(cd ../geo-cropland-disagreement-data/data && pwd)"
export GCD_FIG_DIR="$GCD_DATA_DIR/figures"

python analysis/rank_impact.py
python analysis/supp_lineage_family.py
python analysis/assemble_e2e3.py
python figures/fig_e3_scale_sensitivity.py
python figures/fig_e8_budget_curve.py
```

The scripts write summaries to `$GCD_DATA_DIR/out/` and figures to `$GCD_FIG_DIR`. Work with a fresh extraction when keeping an untouched copy of the archived results. Set `GCD_FONT_DIR` to a directory containing `NotoSansCJKsc-Regular.otf` and `NotoSansCJKsc-Bold.otf` or set `GCD_CJK_FONT` to the path of a compatible font file.

With the boundary files and cropped 30 m rasters in place, run `bash figures/run_all_v2.sh` to regenerate the draft maps. Publication maps require the official standard basemap specified by the journal.

### 2. Source Data and E2 Change Analysis

Place the administrative boundary inputs in `$GCD_DATA_DIR/boundary/` using the names listed in [config.py](config.py). The download script fetches national rasters, crops them to the study region, and removes the national files after clipping. Allow sufficient disk space for each source raster and the resulting crops.

```bash
python data_prep/dl_crop.py
python analysis/analyze.py
python analysis/period_change_fixed.py
for year in 1990 2000 2010 2020; do
  python analysis/analyze2.py "$year"
done
python analysis/supp_e2.py all
```

Outputs include province-year cropland estimates, period-specific gross losses and gains, and disagreement summaries and rasters on a common 1 km grid.

### 3. E3 Spatial Analysis and E8 Verification Priorities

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

The E3 scripts generate Moran’s I, hotspot agreement and sensitivity, and county-rank comparisons in `out/`. The E8 scripts write priority grids and budget-coverage results to `e8_out/`.

### 4. Optional Agent Evaluation

```bash
python data_prep/precompute_prov.py
python geospatial_agent/eval/run_fair.py demo geo_v2,geo_v2_norepair "$GCD_DATA_DIR/bench/blind_frozen.jsonl" 1 --limit 3
```

The province cache uses the cropped source rasters. The evaluation writes per-task results to `$GCD_DATA_DIR/eval/results_fair/`. Each agent receives the task ID and question. The scorer uses the full task and its reference answer. The companion archive contains benchmark files and archived evaluation outputs. Run `python audit/score_nolabel.py` to recalculate the earlier no-label audit summary from its archived runs.

## Data and Availability

The processed companion archive is distributed separately from this checkout. It contains the intermediate empirical outputs, benchmark tasks, and archived evaluation outputs. Download the large source rasters directly from their providers.

| Source | Record |
| --- | --- |
| CACD-v1 (1990–2023) | [Zenodo](https://doi.org/10.5281/zenodo.16927779) |
| Original CACD (1986–2021) | [Zenodo](https://doi.org/10.5281/zenodo.7936885) |
| CLCD (1985–2024, v1.0.4) | [Zenodo](https://doi.org/10.5281/zenodo.15853565) |
| Administrative geometry (GADM 4.1) | [Source and terms](https://www.gadm.org/license.html) |

The companion archive documents the underlying data terms. GADM requires prior permission for redistribution of its boundary data.

## Optional API Configuration

For a live evaluation, use [`.env.example`](.env.example) as a reference for exporting your own configuration in the current shell. Keep that configuration local.

## Artifact Notes

The main calculations use `analysis/` and `figures/`. The [audit scripts](audit/) document how earlier runs exposed reference parameters or injected error labels. The original label rule returns no hits on the stripped cases, while a stricter audit still finds interpretation markers in some outputs. The current evaluation protocol is implemented in [run_fair.py](geospatial_agent/eval/run_fair.py).

## Reproducibility Notes

- **Release.** The repository tracks source code, configuration examples, and runnable entry points.
- **Runs.** Record the commit, package versions, input product versions, and command-line arguments. For a live evaluation, record the model and backend alongside the results.
- **Interpretation.** Product agreement measures consistency between maps. The E8 coverage curves use proxy targets, and the blind benchmark shares question templates with the development set.
- **Reporting.** Keep input archives and archived evaluation runs fixed and generate new outputs in a separate run directory or data working copy.

## Citation

Anonymous. “多源耕地产品差异下的耕地退出热点识别与核查优先级——以海南、广东为重点研究区域.” Manuscript prepared for *Tropical Geography* (《热带地理》).

## License

Code is available under the [MIT License](LICENSE). The source data are governed by their respective terms.
