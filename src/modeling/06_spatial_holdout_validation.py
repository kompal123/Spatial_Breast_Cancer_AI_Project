import pandas as pd
import scanpy as sc

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from spatial_niche_ai.config import EXCLUDE_LABEL, FINAL_H5AD, FIGURE_ROOT, LABEL_KEY, TABLE_DIR
from spatial_niche_ai.utils import add_marker_scores, build_feature_table, ensure_dirs, safe_name, save_current_fig, spatial_plot


FIGURE_DIR = FIGURE_ROOT / "06_spatial_holdout_validation"
BLOCK_KEY = "spatial_block_3x3"


def models() -> dict:
    return {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
        "calibrated_linear_svm": Pipeline([("scaler", StandardScaler()), ("classifier", CalibratedClassifierCV(estimator=LinearSVC(class_weight="balanced", max_iter=10000, random_state=42), cv=3))]),
        "random_forest": RandomForestClassifier(n_estimators=500, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=3),
        "extra_trees": ExtraTreesClassifier(n_estimators=500, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=3),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42),
    }


def add_blocks(adata, n_x: int = 3, n_y: int = 3):
    coords = adata.obsm["spatial"]
    x_bins = pd.cut(coords[:, 0], bins=n_x, labels=False, include_lowest=True)
    y_bins = pd.cut(coords[:, 1], bins=n_y, labels=False, include_lowest=True)
    adata.obs[BLOCK_KEY] = pd.Categorical([f"x{int(x)}_y{int(y)}" for x, y in zip(x_bins, y_bins)])
    return adata


def feature_sets(adata, score_columns):
    return {
        "expression_qc_marker": build_feature_table(adata, score_columns, include_spatial=False, include_neighbors=False),
        "expression_qc_marker_spatial": build_feature_table(adata, score_columns, include_spatial=True, include_neighbors=False),
        "expression_qc_marker_neighbor": build_feature_table(adata, score_columns, include_spatial=False, include_neighbors=True),
        "full_spatial_context": build_feature_table(adata, score_columns, include_spatial=True, include_neighbors=True),
    }


def main() -> None:
    ensure_dirs(TABLE_DIR, FIGURE_DIR)
    adata = add_blocks(sc.read_h5ad(FINAL_H5AD))
    score_columns = add_marker_scores(adata)
    spatial_plot(adata, [BLOCK_KEY, LABEL_KEY], FIGURE_DIR, "spatial_blocks_and_training_labels.png", ncols=2)

    y_all = adata.obs[LABEL_KEY].astype(str)
    trainable = y_all != EXCLUDE_LABEL
    y = y_all.loc[trainable]
    blocks = adata.obs.loc[trainable, BLOCK_KEY].astype(str)
    pd.crosstab(blocks, y).to_csv(TABLE_DIR / "spatial_block_label_counts.csv")

    rows = []
    for feature_name, X_all in feature_sets(adata, score_columns).items():
        X = X_all.loc[trainable]
        for model_name, model in models().items():
            for block in sorted(blocks.unique()):
                test = blocks == block
                train = ~test
                if test.sum() < 20 or y.loc[test].nunique() < 2 or y.loc[train].nunique() < 2:
                    continue
                fitted = clone(model).fit(X.loc[train], y.loc[train])
                pred = fitted.predict(X.loc[test])
                present = sorted(set(y.loc[test]).union(pred))
                report = classification_report(y.loc[test], pred, labels=present, output_dict=True, zero_division=0)
                pd.DataFrame(report).transpose().to_csv(TABLE_DIR / f"spatial_holdout_{safe_name(model_name)}_{safe_name(feature_name)}_{safe_name(block)}_classification_report.csv")
                rows.append(
                    {
                        "model": model_name,
                        "feature_set": feature_name,
                        "heldout_block": block,
                        "n_train_spots": int(train.sum()),
                        "n_test_spots": int(test.sum()),
                        "accuracy": accuracy_score(y.loc[test], pred),
                        "balanced_accuracy": balanced_accuracy_score(y.loc[test], pred),
                        "macro_f1": f1_score(y.loc[test], pred, labels=present, average="macro", zero_division=0),
                        "weighted_f1": f1_score(y.loc[test], pred, labels=present, average="weighted", zero_division=0),
                    }
                )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(TABLE_DIR / "spatial_holdout_validation_model_feature_metrics.csv", index=False)
    if not metrics.empty:
        metric_cols = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]
        metrics.groupby("model")[metric_cols].mean().sort_values("macro_f1", ascending=False).to_csv(TABLE_DIR / "spatial_holdout_summary_by_model.csv")
        metrics.groupby("feature_set")[metric_cols].mean().sort_values("macro_f1", ascending=False).to_csv(TABLE_DIR / "spatial_holdout_summary_by_feature_set.csv")

        import matplotlib.pyplot as plt

        metrics.groupby("model")["macro_f1"].mean().sort_values().plot(kind="barh", figsize=(9, 6), xlim=(0, 1.05), title="Spatial holdout macro F1 by model")
        save_current_fig(FIGURE_DIR, "spatial_holdout_macro_f1_by_model.png")
        metrics.groupby("feature_set")["macro_f1"].mean().sort_values().plot(kind="barh", figsize=(10, 6), xlim=(0, 1.05), title="Spatial holdout macro F1 by feature set")
        save_current_fig(FIGURE_DIR, "spatial_holdout_macro_f1_by_feature_set.png")

    print("Spatial holdout complete")


if __name__ == "__main__":
    main()
