# GitHub Upload Guide

This project is ready to upload as a lightweight GitHub repository. The large files are intentionally ignored by `.gitignore`.

## What Will Be Uploaded

Tracked:

- source code in `src/`
- workflows in `workflows/`
- environment and Docker files
- dataset manifest files
- curated GitHub figures and tables in `docs/`
- README, runbook, license, and this guide

Ignored:

- `data/`
- `results/`
- `models/`
- `.h5ad`, `.h5`, `.tar.gz`, `.joblib`
- Python caches and macOS metadata

## One-Time Git Identity Setup

Run this once, replacing the values:

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

Or set it only for this repository:

```bash
git config user.name "Your Name"
git config user.email "your.email@example.com"
```

## Create And Push

From this directory:

```bash
cd /Users/kompal/Desktop/nextflow/Spatial_Breast_Cancer_AI_project
git status --short --ignored
git add .
git commit -m "Initial multi-sample breast cancer spatial ML project"
git branch -M main
git remote add origin git@github.com:<your-username>/<your-repo-name>.git
git push -u origin main
```

If you use HTTPS instead of SSH:

```bash
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

## After Upload

Check that GitHub renders:

- `README.md`
- `docs/figures/wu_2021_top_pathology_labels.png`
- `docs/figures/wu_2021_sample_pathology_heatmap.png`
- `docs/figures/wu_2021_loso_macro_f1_by_model.png`
- `docs/tables/wu_2021_leave_one_sample_out_metrics.csv`

Do not force-add `data/`, `results/`, or `models/`.
