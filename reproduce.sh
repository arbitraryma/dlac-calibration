#!/bin/bash
# Rebuild figures and tables from the stored results. Run from the archive root.
set -euo pipefail
cd "$(dirname "$0")/smart_meter_risk_pooling_novelty/tsfm_heterogeneity_calibration_pilot"
PY=${PYTHON:-python}
U=applied_energy_revision/results/figdata/units_full.csv.gz  # stored in two parts (GitHub limit of 100 MB per file)
[ -f $U ] || cat $U.part_* > $U
echo "8abdf14e1f095ecd89b658fd00a8aae165b9ddaef000af07122272a6dd47a0ef  $U" | shasum -a 256 -c -
mkdir -p applied_energy_revision/manuscript/{overleaf/tables,overleaf/figures,figure_data,table_data} \
  final_revision/proofread_v3/src/figures
run() { echo "== $*"; "$PY" "$@"; }
run applied_energy_revision/scripts/ae_economics.py
run applied_energy_revision/scripts/ae_figures.py
run applied_energy_revision/scripts/ae_tables.py
run applied_energy_revision/scripts/ae_supp_tables.py
run applied_energy_revision/revision_notes/partD_supp_tables.py
run analysis/overload_alert/scripts/oa_flex_analyze.py
run analysis/overload_alert/scripts/oa_flex_tables.py
run final_revision/scripts/fr_flex.py --policy 1
run final_revision/scripts/fr_flex.py --full 1
run final_revision/scripts/fr_supp_tables.py
run final_revision/scripts/fr_allcost_table.py applied_energy_revision/manuscript/overleaf/tables/supp_fr_allcost.tex flex_all_cost_full.csv
run final_revision/scripts/fr_fig_scale.py
run final_revision/scripts/fr_fig_frontier.py
run final_revision/scripts/fr_fig_flex.py
run final_revision/scripts/fr_fig_framework.py
run final_revision/scripts/v13_figures_tables.py applied_energy_revision/results applied_energy_revision/manuscript/overleaf
run final_revision/scripts/v13_fix_s12.py applied_energy_revision/results/analysis applied_energy_revision/manuscript/overleaf/tables/supp_robust_ratio.tex
run final_revision/scripts/v12_verify_claims.py
run final_revision/scripts/v13_verify_claims.py applied_energy_revision/results/analysis
run final_revision/scripts/v14_verify_claims.py applied_energy_revision/results/analysis
cd ../..
"$PY" check_tables.py
