# SpatialNicheAI-Wu: Multi-Sample Breast Cancer Spatial Transcriptomics ML

This repository is a stronger, multi-sample extension inspired by [`misaell2/Spatial_Breast_Cancer_AI_project`](https://github.com/misaell2/Spatial_Breast_Cancer_AI_project). Instead of relying only on one demonstration Visium section, this version uses the Wu/Swarbrick 2021 breast cancer spatial transcriptomics atlas and asks a stricter question:

> Can a model trained on several breast cancer spatial transcriptomics samples generalize to a completely held-out patient/sample?

The answer from the current baseline is: only weakly. That is useful. It shows that pathology-state prediction across samples is substantially harder than random spot-level splits and makes this project a better foundation for real model development.

## What This Project Does

- Downloads and prepares a six-sample breast cancer Visium atlas.
- Converts nonstandard archived 10x files into Scanpy-readable input.
- Builds one `.h5ad` per sample plus a combined atlas.
- Uses spot-level pathology labels from the dataset metadata.
- Runs leave-one-sample-out classification across six samples.
- Exports lightweight figures/tables into `docs/` for GitHub display.
- Keeps large raw data, processed AnnData files, and model artifacts out of Git.

## Dataset

This upgraded version uses the Wu/Swarbrick breast cancer atlas from Zenodo:

- 6 primary breast cancer Visium samples
- 15,611 total spots before excluding ambiguous labels
- 18,714 genes in the combined AnnData object
- Per-sample count matrices and spatial coordinates
- Metadata columns for patient ID, clinical subtype, and pathology classification

The raw archives are listed in:

[data_manifest/wu_2021_breast_visium_archives.csv](data_manifest/wu_2021_breast_visium_archives.csv)

## Biological Question

The project tests whether transcriptomic features can recover pathologist-style spot labels such as invasive cancer, stroma, lymphocyte-rich regions, necrosis, DCIS, and mixed tumor microenvironment states.

![Top pathology labels](docs/figures/wu_2021_top_pathology_labels.png)

The label composition is not uniform across samples, which is one reason leave-one-sample-out validation is difficult.

![Sample pathology heatmap](docs/figures/wu_2021_sample_pathology_heatmap.png)

## Spatial Pathology Maps

The most useful figures in this project are the H&E-overlaid spot maps. They show that the labels are not just table entries; they correspond to spatial tissue compartments.

### Label confidence across all samples

For GitHub display, labels are grouped into three confidence classes:

- `single_state`: one dominant pathology state, such as `Stroma`, `DCIS`, `Necrosis`, `Lymphocytes`, or `Invasive cancer`
- `mixed_composition`: multi-component labels such as `Invasive cancer + stroma + lymphocytes`
- `review_or_excluded`: ambiguous labels such as `Uncertain`, `Artefact`, or missing labels

![Spatial label confidence across samples](docs/figures/wu_2021_spatial_confidence_all_samples.png)

This figure shows why the task is biologically harder than a clean cell-type classifier. Many spots are explicitly mixed-composition tissue regions, which is expected for Visium because each spot captures RNA from multiple nearby cells.

### Representative spatial pathology examples

`1142243F` is dominated by invasive cancer mixed with stroma and lymphocytes, with a large necrotic compartment. This is biologically consistent with a tumor section containing both viable tumor microenvironment and tissue damage or cell-death-associated regions.

![1142243F pathology labels](docs/figures/wu_2021_1142243F_spatial_pathology_labels.png)

![1142243F label confidence](docs/figures/wu_2021_1142243F_spatial_label_confidence.png)

`CID44971` contains DCIS, invasive cancer with lymphocytes, stromal regions, and adipose-associated stroma. This sample is useful because it shows how in situ disease, invasive disease, immune signal, and normal/stromal tissue can occupy different physical compartments in one slide.

![CID44971 pathology labels](docs/figures/wu_2021_CID44971_spatial_pathology_labels.png)

![CID44971 label confidence](docs/figures/wu_2021_CID44971_spatial_label_confidence.png)

`CID4535` includes invasive cancer, invasive cancer with lymphocytes, stromal regions, and uncertain/review areas. It is a good example of why low-confidence regions should be separated from high-confidence training labels.

![CID4535 pathology labels](docs/figures/wu_2021_CID4535_spatial_pathology_labels.png)

![CID4535 label confidence](docs/figures/wu_2021_CID4535_spatial_label_confidence.png)

## Biological Interpretation

Across the six breast cancer Visium samples, the pathology labels form coherent spatial structures rather than random spot patterns. The atlas captures several biologically meaningful tissue programs:

| Spatial state | Interpretation |
|---|---|
| Invasive cancer | Tumor-rich regions with malignant epithelial content |
| Invasive cancer + stroma | Tumor-stroma interface where cancer and extracellular matrix-rich tissue coexist |
| Invasive cancer + lymphocytes | Tumor regions with immune infiltration or adjacent lymphocyte-rich areas |
| Invasive cancer + stroma + lymphocytes | Complex tumor microenvironment containing tumor, stromal, and immune components |
| Stroma | Fibroblast/ECM-rich tissue architecture around or between tumor regions |
| Lymphocytes / TLS | Local immune compartments, possibly reflecting organized anti-tumor immune response |
| Necrosis | Tissue damage or cell-death-associated tumor regions |
| DCIS | In situ carcinoma compartment spatially distinct from invasive regions |
| Adipose-associated labels | Normal breast tissue context and tumor-adjacent fat/stromal regions |

The central biological takeaway is that breast cancer spatial transcriptomics is not a simple tumor-versus-normal problem. Many regions are mixed tissue states, especially tumor-stroma-immune interfaces. Those interfaces are likely the most biologically interesting regions, but they are also the hardest labels for supervised ML.

## Modeling Question

The machine learning task is intentionally strict:

> Train on five spatial transcriptomics samples and predict pathology labels in the held-out sixth sample.

This is more realistic than a random spot-level split because the model must generalize across different tissue sections and different pathology compositions.

## Current Results

The current baseline uses PCA expression features plus QC metrics and evaluates three classifiers with leave-one-sample-out validation.

| Model | Mean Accuracy | Mean Balanced Accuracy | Mean Macro F1 |
|---|---:|---:|---:|
| Random forest | 0.263 | 0.257 | 0.089 |
| Histogram gradient boosting | 0.283 | 0.269 | 0.081 |
| Logistic regression | 0.112 | 0.122 | 0.042 |

![Leave-one-sample-out macro F1](docs/figures/wu_2021_loso_macro_f1_by_model.png)

Interpretation:

- Random forest is currently the best macro-F1 baseline.
- Absolute performance is low because held-out samples contain different pathology mixtures and class imbalance.
- This is a more honest benchmark than random spot splitting, which can overestimate performance in spatial transcriptomics.
- The next useful improvement is not just another classifier; it is better feature engineering and label harmonization.
- The biological reason performance is low is visible in the H&E maps: labels often represent mixtures of tumor, stroma, lymphocytes, adipose tissue, necrosis, and uncertain tissue regions rather than clean single-class domains.

Full metrics:

[docs/tables/wu_2021_leave_one_sample_out_metrics.csv](docs/tables/wu_2021_leave_one_sample_out_metrics.csv)

## Repository Structure

```text
.
├── README.md
├── Dockerfile
├── environment.yml
├── data_manifest/
│   ├── wu_2021_breast_visium_archives.csv
│   └── annotations/
├── docs/
│   ├── figures/
│   └── tables/
├── src/
│   ├── spatial_niche_ai/
│   ├── preprocessing/
│   ├── analysis/
│   └── modeling/
├── workflows/
│   ├── download_wu_2021_breast_atlas.sh
│   ├── run_wu_2021_pipeline.sh
│   └── run_local_pipeline.sh
├── aws/
├── data/
├── results/
└── models/
```

## Reproduce

Create the environment:

```bash
/Users/kompal/miniconda3/bin/conda env create -f environment.yml
```

Run the Wu atlas workflow:

```bash
conda activate spatial-bc-ai
bash workflows/download_wu_2021_breast_atlas.sh
bash workflows/run_wu_2021_pipeline.sh
```

If `conda activate` is not available in your shell, use:

```bash
/Users/kompal/miniconda3/bin/conda run -n spatial-bc-ai \
  env PYTHONPATH=src NUMBA_CACHE_DIR=/private/tmp/spatial_bc_numba_cache MPLCONFIGDIR=/private/tmp/spatial_bc_mpl_cache \
  python src/modeling/08_leave_one_sample_out_pathology_classifier.py
```

## Existing Single-Section Workflow

The repo still includes the original-style single-section workflow for comparison:

- `src/preprocessing/01_load_visium_qc.py`
- `src/preprocessing/02_preprocess_cluster.py`
- `src/analysis/03_marker_gene_analysis.py`
- `src/analysis/04_apply_manual_annotations.py`
- `src/modeling/05_train_baseline_niche_classifier.py`
- `src/modeling/06_spatial_holdout_validation.py`
- `src/modeling/07_cross_section_validation.py`

The stronger recommended path is the Wu multi-sample workflow:

- `src/preprocessing/00_prepare_wu_2021_visium.py`
- `src/modeling/08_leave_one_sample_out_pathology_classifier.py`
- `src/analysis/09_make_github_docs_assets.py`

## Why This Is Better Than A Clone

The upstream repository has polished single-section spatial niche figures and strong within-section metrics. This version keeps that spirit but changes the scientific standard:

| Original-style project | This upgraded version |
|---|---|
| One primary Visium section | Six breast cancer Visium samples |
| Manual cluster-derived niche labels | Dataset-provided pathology metadata |
| Random and spatial-block validation | Leave-one-sample-out validation |
| Stronger apparent performance | Harder, more realistic generalization test |

## Next Improvements

- Collapse rare pathology mixtures into harmonized parent labels.
- Add marker-signature features for epithelial, stromal, immune, hypoxia, and proliferation programs.
- Add spatial-neighborhood features with Squidpy graphs per sample.
- Compare sample-aware normalization strategies.
- Add confusion matrices and per-label error analysis to `docs/`.
- Add an external validation dataset if a compatible public cohort is available.

## Data And GitHub

Large files are intentionally ignored:

- raw Zenodo archives
- extracted count/spatial data
- processed `.h5ad` files
- full `results/`
- trained model binaries

The GitHub-facing artifacts are in `docs/` and are safe to commit.

## References

- Wu/Swarbrick breast cancer spatial transcriptomics atlas, Zenodo: <https://zenodo.org/records/4739739>
- Upstream inspiration: <https://github.com/misaell2/Spatial_Breast_Cancer_AI_project>
- Scanpy: <https://scanpy.readthedocs.io/>
- Squidpy: <https://squidpy.readthedocs.io/>

This project is for research and education. It is not intended for clinical diagnosis or treatment selection.
