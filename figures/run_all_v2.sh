#!/bin/bash
# Redraw the 9 journal-style maps (v2). Requires GCD_DATA_DIR (see config.py). Output: $GCD_FIG_DIR (default $GCD_DATA_DIR/figures)
set -e
script_dir=$(dirname "$0")

run_figure() {
  local script=$1
  shift
  printf '### %s\n' "$script"
  python -u "$script_dir/$script" "$@"
}

run_figure fig_e2_distribution_map_v2.py
run_figure fig_e2_change_map_v2.py
run_figure fig_e2_disagreement_v2.py both
run_figure fig_e3_choropleth_v2.py
run_figure fig_e3_urban_expansion_map_v2.py
run_figure fig_e3_fragmentation_map_v2.py
run_figure fig_e3_lisa_map_fdr_v2.py
run_figure fig_e8_priority_map_v2.py
