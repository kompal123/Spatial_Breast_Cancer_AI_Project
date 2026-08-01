#!/usr/bin/env bash

set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:src"

echo "Running Spatial_Breast_Cancer_AI_project local workflow"
python src/preprocessing/01_load_visium_qc.py
python src/preprocessing/02_preprocess_cluster.py
python src/analysis/03_marker_gene_analysis.py
python src/analysis/04_apply_manual_annotations.py
python src/modeling/05_train_baseline_niche_classifier.py
python src/modeling/06_spatial_holdout_validation.py
echo "Workflow complete"
