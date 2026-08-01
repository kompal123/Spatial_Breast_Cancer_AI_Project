#!/usr/bin/env bash

set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-/private/tmp/spatial_bc_numba_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/private/tmp/spatial_bc_mpl_cache}"

python src/preprocessing/00_prepare_wu_2021_visium.py
python src/modeling/08_leave_one_sample_out_pathology_classifier.py
python src/analysis/09_make_github_docs_assets.py

echo "Wu 2021 multi-sample pipeline complete"
