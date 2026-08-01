import json

import joblib
import numpy as np
import pandas as pd
import scanpy as sc

from scipy import sparse
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from spatial_niche_ai.config import EXCLUDE_LABEL, LABEL_KEY, MODEL_DIR, PROCESSED_DIR, TABLE_DIR
from spatial_niche_ai.utils import add_marker_scores, ensure_dirs, neighbor_score_features, safe_name


SECTION_CONFIGS = {
    "V1_Breast_Cancer_Block_A_Section_1": PROCESSED_DIR / "V1_Breast_Cancer_Block_A_Section_1" / "final_labeled.h5ad",
    "V1_Breast_Cancer_Block_A_Section_2": PROCESSED_DIR / "V1_Breast_Cancer_Block_A_Section_2" / "final_labeled.h5ad",
}


def models() -> dict:
    return {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
        "random_forest": RandomForestClassifier(n_estimators=500, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=3),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42),
    }


def raw_names(adata) -> pd.Index:
    return pd.Index(adata.raw.var_names if adata.raw is not None else adata.var_names)


def expression(adata, genes):
    return adata.raw[:, genes].X if adata.raw is not None else adata[:, genes].X


def variance(X):
    if sparse.issparse(X):
        mean = np.asarray(X.mean(axis=0)).ravel()
        mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
        return mean_sq - mean**2
    return np.asarray(X).var(axis=0)


def svd_features(train, test, n_genes=3000, n_components=30):
    common = raw_names(train).intersection(raw_names(test)).tolist()
    if len(common) < 100:
        raise ValueError("Too few common genes between sections.")
    train_expr = expression(train, common)
    selected = [common[i] for i in np.argsort(variance(train_expr))[::-1][: min(n_genes, len(common))]]
    train_expr = expression(train, selected)
    test_expr = expression(test, selected)
    n_components = min(n_components, train_expr.shape[0] - 1, train_expr.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    cols = [f"expr_svd_{i + 1}" for i in range(n_components)]
    return (
        pd.DataFrame(svd.fit_transform(train_expr), index=train.obs_names, columns=cols),
        pd.DataFrame(svd.transform(test_expr), index=test.obs_names, columns=cols),
        {"selected_genes": selected, "n_components": n_components, "explained_variance_ratio_sum": float(svd.explained_variance_ratio_.sum())},
    )


def load_sections():
    sections = {}
    for section_id, path in SECTION_CONFIGS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {section_id}: {path}")
        adata = sc.read_h5ad(path)
        if LABEL_KEY not in adata.obs or "spatial" not in adata.obsm:
            raise ValueError(f"{section_id} must contain {LABEL_KEY} and spatial coordinates.")
        add_marker_scores(adata)
        sections[section_id] = adata
    return sections


def static_features(adata):
    score_cols = [col for col in adata.obs.columns if col.startswith("score_")]
    qc_cols = [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "pct_counts_ribo",
        "pct_counts_hb",
        "pct_counts_in_top_50_genes",
        "pct_counts_in_top_100_genes",
        "pct_counts_in_top_200_genes",
    ]
    qc = adata.obs[[col for col in qc_cols if col in adata.obs]].astype(float)
    marker = adata.obs[score_cols].astype(float)
    coords = adata.obsm["spatial"].astype(float)
    x_range = coords[:, 0].max() - coords[:, 0].min()
    y_range = coords[:, 1].max() - coords[:, 1].min()
    spatial = pd.DataFrame(
        {
            "spatial_x_norm": 0 if x_range == 0 else (coords[:, 0] - coords[:, 0].min()) / x_range,
            "spatial_y_norm": 0 if y_range == 0 else (coords[:, 1] - coords[:, 1].min()) / y_range,
        },
        index=adata.obs_names,
    )
    features = pd.concat([qc, marker, spatial, neighbor_score_features(adata, score_cols)], axis=1)
    return features.replace([np.inf, -np.inf], np.nan).fillna(features.median(numeric_only=True))


def evaluate_direction(train_id, test_id, train, test):
    train_svd, test_svd, svd_meta = svd_features(train, test)
    train_static = static_features(train)
    test_static = static_features(test)
    shared_static = train_static.columns.intersection(test_static.columns)
    X_train = pd.concat([train_svd, train_static[shared_static]], axis=1)
    X_test = pd.concat([test_svd, test_static[shared_static]], axis=1)

    y_train = train.obs[LABEL_KEY].astype(str)
    y_test = test.obs[LABEL_KEY].astype(str)
    shared_labels = sorted((set(y_train) & set(y_test)) - {EXCLUDE_LABEL})
    train_mask = y_train.isin(shared_labels)
    test_mask = y_test.isin(shared_labels)

    rows = []
    for name, model in models().items():
        fitted = clone(model).fit(X_train.loc[train_mask], y_train.loc[train_mask])
        pred = fitted.predict(X_test.loc[test_mask])
        labels = sorted(set(y_test.loc[test_mask]).union(pred))
        pd.DataFrame(classification_report(y_test.loc[test_mask], pred, labels=labels, output_dict=True, zero_division=0)).transpose().to_csv(
            TABLE_DIR / f"cross_section_{safe_name(name)}_{safe_name(train_id)}_to_{safe_name(test_id)}_classification_report.csv"
        )
        rows.append(
            {
                "train_section": train_id,
                "test_section": test_id,
                "model": name,
                "n_train_spots": int(train_mask.sum()),
                "n_test_spots": int(test_mask.sum()),
                "accuracy": accuracy_score(y_test.loc[test_mask], pred),
                "balanced_accuracy": balanced_accuracy_score(y_test.loc[test_mask], pred),
                "macro_f1": f1_score(y_test.loc[test_mask], pred, labels=labels, average="macro", zero_division=0),
            }
        )
    return rows, svd_meta


def main() -> None:
    ensure_dirs(TABLE_DIR, MODEL_DIR)
    sections = load_sections()
    ids = list(sections)
    rows = []
    metadata = {}
    for train_id, test_id in [(ids[0], ids[1]), (ids[1], ids[0])]:
        direction_rows, svd_meta = evaluate_direction(train_id, test_id, sections[train_id], sections[test_id])
        rows.extend(direction_rows)
        metadata[f"{train_id}_to_{test_id}"] = svd_meta
    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / "cross_section_validation_metrics.csv", index=False)
    with open(MODEL_DIR / "cross_section_model_metadata.json", "w", encoding="utf-8") as handle:
        json.dump({"svd": metadata, "metrics": metrics.to_dict("records")}, handle, indent=2)
    print(metrics.sort_values("macro_f1", ascending=False))


if __name__ == "__main__":
    main()
