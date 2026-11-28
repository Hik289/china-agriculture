"""Central configuration: every data path in this repository is derived from GCD_DATA_DIR.

    export GCD_DATA_DIR=/path/to/geo-cropland-disagreement-data/data   # default: repository data/

Expected layout under DATA_DIR (see README):
    crop/        clipped 30 m product rasters  {CACDv1,CACDorig,CLCD}_{year}_region.tif   (data_prep/dl_crop.py)
    boundary/    prov_4_adm1.gpkg, counties_4prov_adm3.gpkg                                (GADM 4.1 subset)
    out/         E2/E3 JSON / NPZ / 1 km GeoTIFF outputs                                     (analysis/*.py)
    e8_out/      E8 grids + results                                                         (analysis/e8_governance)
    pfast/ fast/ precomputed per-province masks for the spatial tool layer                 (data_prep/precompute_*.py)
    bench/       CroplandBench task files
    eval/        evaluation outputs (results_fair/, results_blind/, results_nolabel/, results/)
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.abspath(os.environ.get("GCD_DATA_DIR") or os.path.join(REPO_ROOT, "data"))

CROP_DIR = os.path.join(DATA_DIR, "crop")
BOUNDARY_DIR = os.path.join(DATA_DIR, "boundary")
OUT_DIR = os.path.join(DATA_DIR, "out")
E8_DIR = os.path.join(DATA_DIR, "e8_out")
BENCH_DIR = os.path.join(DATA_DIR, "bench")
EVAL_DIR = os.path.join(DATA_DIR, "eval")
TMP_DIR = os.path.join(DATA_DIR, "tmp")
FIG_DIR = os.environ.get("GCD_FIG_DIR") or os.path.join(DATA_DIR, "figures")

# source-code locations (used for sys.path and for loading the frozen scorer by file path)
ANALYSIS_SRC = os.path.join(REPO_ROOT, "analysis")
AGENT_PKG = os.path.join(REPO_ROOT, "geospatial_agent")
INFRA_SRC = os.path.join(AGENT_PKG, "infra")
AGENTS_SRC = os.path.join(AGENT_PKG, "agents")
EVAL_SRC = os.path.join(AGENT_PKG, "eval")
AUDIT_SRC = os.path.join(REPO_ROOT, "audit")


def setup_paths():
    """Make the flat-module imports used by the scripts resolvable (metrics_lib, spatial_tools, ...)."""
    for p in (AUDIT_SRC, AGENTS_SRC, INFRA_SRC, ANALYSIS_SRC, REPO_ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
