import json

import joblib
import numpy as np
import pandas as pd
import scanpy as sc

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

from spatial_niche_ai.config import EXCLUDE_LABEL, FINAL_H5AD, FIGURE_ROOT, LABEL_KEY, ML_PREDICTIONS_H5AD, MODEL_DIR, TABLE_DIR
from spatial_niche_ai.utils import add_marker_scores, build_feature_table, ensure_dirs, safe_name, save_current_fig, spatial_plot


FIGURE_DIR = FIGURE_ROOT / "05_baseline_ml"


def models() -> dict:
    return {
        "logistic_regression": Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(max_iter=5000, class_weight="balanced"))]),
        "calibrated_linear_svm": Pipeline([("scaler", StandardScaler()), ("classifier", CalibratedClassifierCV(estimator=LinearSVC(class_weight="balanced", max_iter=10000, random_state=42), cv=3))]),
        "random_forest": RandomForestClassifier(n_estimators=500, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=3),
        "extra_trees": ExtraTreesClassifier(n_estimators=500, random_state=42, class_weight="balanced", n_jobs=-1, min_samples_leaf=3),
        "hist_gradient_boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=42),
    }


def plot_confusion(cm, labels, filename):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    save_current_fig(FIGURE_DIR, filename)


def main() -> None:
    ensure_dirs(TABLE_DIR, FIGURE_DIR, MODEL_DIR)
    adata = sc.read_h5ad(FINAL_H5AD)
    score_columns = add_marker_scores(adata)
    X_all = build_feature_table(adata, score_columns)
    y_all = adata.obs[LABEL_KEY].astype(str)

    mask = y_all != EXCLUDE_LABEL
    X = X_all.loc[mask]
    y = y_all.loc[mask]
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    labels = encoder.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded)
    metrics = []
    fitted = {}
    for name, model in models().items():
        print(f"Training {name}")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0),
        }
        metrics.append(row)
        fitted[name] = model
        pd.DataFrame(classification_report(y_test, pred, target_names=labels, output_dict=True, zero_division=0)).transpose().to_csv(TABLE_DIR / f"{safe_name(name)}_classification_report.csv")
        plot_confusion(confusion_matrix(y_test, pred), labels, f"{safe_name(name)}_confusion_matrix.png")

    metrics_df = pd.DataFrame(metrics).sort_values("macro_f1", ascending=False)
    metrics_df.to_csv(TABLE_DIR / "baseline_ml_model_metrics.csv", index=False)
    best_name = metrics_df.iloc[0]["model"]
    best = fitted[best_name]

    joblib.dump(best, MODEL_DIR / "baseline_spatial_niche_classifier.joblib")
    joblib.dump(encoder, MODEL_DIR / "baseline_label_encoder.joblib")
    (TABLE_DIR / "baseline_ml_feature_columns.csv").write_text("feature\n" + "\n".join(X.columns) + "\n", encoding="utf-8")
    with open(MODEL_DIR / "baseline_model_metadata.json", "w", encoding="utf-8") as handle:
        json.dump({"best_model": best_name, "label_names": labels, "feature_columns": X.columns.tolist(), "metrics": metrics_df.to_dict("records")}, handle, indent=2)

    pred_all = best.predict(X_all)
    adata.obs["baseline_ml_best_model"] = best_name
    adata.obs["baseline_ml_predicted_label"] = encoder.inverse_transform(pred_all)
    if hasattr(best, "predict_proba"):
        adata.obs["baseline_ml_prediction_confidence"] = best.predict_proba(X_all).max(axis=1)
    else:
        adata.obs["baseline_ml_prediction_confidence"] = np.nan
    adata.obs[[LABEL_KEY, "baseline_ml_predicted_label", "baseline_ml_prediction_confidence"]].to_csv(TABLE_DIR / "baseline_ml_spot_predictions.csv")
    spatial_plot(adata, ["baseline_ml_predicted_label"], FIGURE_DIR, "spatial_baseline_ml_predicted_labels.png")
    spatial_plot(adata, ["baseline_ml_prediction_confidence"], FIGURE_DIR, "spatial_baseline_ml_prediction_confidence.png", legend_loc=None)
    adata.write_h5ad(ML_PREDICTIONS_H5AD)
    print(f"Best model: {best_name}")
    print(f"Saved: {ML_PREDICTIONS_H5AD}")


if __name__ == "__main__":
    main()
