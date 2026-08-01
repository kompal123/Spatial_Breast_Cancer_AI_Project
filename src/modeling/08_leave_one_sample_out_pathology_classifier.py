"""Train a stronger multi-sample pathology/state classifier.

This is the main "better than the original" modeling idea: train on several
breast cancer Visium samples and evaluate on a completely held-out sample.
The label column is auto-detected from Wu atlas metadata, but can be overridden
with PATHOLOGY_LABEL_COLUMN.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import scanpy as sc

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from spatial_niche_ai.config import FIGURE_ROOT, PROCESSED_DIR, TABLE_DIR
from spatial_niche_ai.utils import ensure_dirs, safe_name, save_current_fig


INPUT_H5AD = PROCESSED_DIR / "wu_2021_breast_atlas" / "wu_2021_breast_atlas_combined_raw.h5ad"
FIGURE_DIR = FIGURE_ROOT / "08_wu_2021_leave_one_sample_out"
LABEL_CANDIDATES = [
    "PATHOLOGY_LABEL_COLUMN",
    "metadata_Classification",
    "metadata_pathology",
    "metadata_Pathology",
    "metadata_spot_pathology",
    "metadata_annotation",
    "metadata_Annotation",
    "metadata_region",
    "metadata_tissue_type",
    "metadata_subtype",
]
EXCLUDED_LABEL_VALUES = {"nan", "NaN", "Uncertain", "Artefact", ""}


def detect_label_column(adata) -> str:
    override = os.environ.get("PATHOLOGY_LABEL_COLUMN")
    if override:
        if override not in adata.obs:
            raise ValueError(f"PATHOLOGY_LABEL_COLUMN={override} is not in adata.obs")
        return override
    for col in LABEL_CANDIDATES[1:]:
        if col in adata.obs and adata.obs[col].astype(str).nunique() > 1:
            return col
    metadata_cols = [c for c in adata.obs.columns if c.startswith("metadata_") and adata.obs[c].astype(str).nunique() > 1]
    raise ValueError(
        "Could not auto-detect a pathology label column. "
        f"Candidate metadata columns are: {metadata_cols}. "
        "Set PATHOLOGY_LABEL_COLUMN=<column> and rerun."
    )


def preprocess(adata):
    adata = adata.copy()
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=[50, 100], inplace=True, log1p=False)
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=3000, batch_key="sample_id", flavor="seurat")
    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=50, svd_solver="arpack")
    return adata


def feature_table(adata) -> pd.DataFrame:
    pcs = adata.obsm["X_pca"][:, :30]
    pc_df = pd.DataFrame(pcs, index=adata.obs_names, columns=[f"PC{i + 1}" for i in range(pcs.shape[1])])
    qc_cols = [c for c in ["total_counts", "n_genes_by_counts", "pct_counts_mt", "pct_counts_in_top_50_genes", "pct_counts_in_top_100_genes"] if c in adata.obs]
    features = pd.concat([pc_df, adata.obs[qc_cols].astype(float)], axis=1)
    return features.replace([np.inf, -np.inf], np.nan).fillna(features.median(numeric_only=True))


def models():
    return {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
        "random_forest": RandomForestClassifier(n_estimators=500, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=3),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42),
    }


def main() -> None:
    ensure_dirs(TABLE_DIR, FIGURE_DIR)
    adata = sc.read_h5ad(INPUT_H5AD)
    label_col = detect_label_column(adata)
    print(f"Using label column: {label_col}")

    adata.obs[label_col] = adata.obs[label_col].astype(str)
    adata = adata[~adata.obs[label_col].isin(EXCLUDED_LABEL_VALUES)].copy()
    adata = preprocess(adata)
    X = feature_table(adata)
    y = adata.obs[label_col].astype(str)
    samples = adata.obs["sample_id"].astype(str)

    rows = []
    for heldout in sorted(samples.unique()):
        test = samples == heldout
        train = ~test
        if y.loc[test].nunique() < 2 or y.loc[train].nunique() < 2:
            continue
        for name, model in models().items():
            model.fit(X.loc[train], y.loc[train])
            pred = pd.Series(model.predict(X.loc[test]), index=X.loc[test].index)
            labels = sorted(set(y.loc[test]).union(pred))
            pd.DataFrame(classification_report(y.loc[test], pred, labels=labels, output_dict=True, zero_division=0)).transpose().to_csv(
                TABLE_DIR / f"wu_2021_loso_{safe_name(name)}_{safe_name(heldout)}_classification_report.csv"
            )
            rows.append(
                {
                    "heldout_sample": heldout,
                    "model": name,
                    "label_column": label_col,
                    "n_train_spots": int(train.sum()),
                    "n_test_spots": int(test.sum()),
                    "accuracy": accuracy_score(y.loc[test], pred),
                    "balanced_accuracy": balanced_accuracy_score(y.loc[test], pred),
                    "macro_f1": f1_score(y.loc[test], pred, labels=labels, average="macro", zero_division=0),
                }
            )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / "wu_2021_leave_one_sample_out_metrics.csv", index=False)
    if not metrics.empty:
        import matplotlib.pyplot as plt

        metrics.groupby("model")["macro_f1"].mean().sort_values().plot(kind="barh", figsize=(8, 5), xlim=(0, 1.05), title="Wu 2021 leave-one-sample-out macro F1")
        save_current_fig(FIGURE_DIR, "wu_2021_loso_macro_f1_by_model.png")
    print(metrics.sort_values("macro_f1", ascending=False))


if __name__ == "__main__":
    main()
