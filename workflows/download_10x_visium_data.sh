#!/usr/bin/env bash

set -euo pipefail

DATA_DIR="data/raw/10x/Visium_Human_Breast_Cancer"
BASE="https://cf.10xgenomics.com/samples/spatial-exp/1.3.0/Visium_Human_Breast_Cancer"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

curl -L --fail --retry 3 -O "$BASE/Visium_Human_Breast_Cancer_filtered_feature_bc_matrix.h5"
curl -L --fail --retry 3 -O "$BASE/Visium_Human_Breast_Cancer_spatial.tar.gz"
tar -xzf Visium_Human_Breast_Cancer_spatial.tar.gz

echo "Downloaded Visium data into $DATA_DIR"
