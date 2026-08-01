"""Create lightweight GitHub-facing figures and summary tables.

Raw data, processed AnnData objects, and full result directories stay out of
Git. This script copies small, interpretable artifacts into docs/ so the GitHub
README can show the scientific story without shipping gigabytes of data.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
from PIL import Image

from spatial_niche_ai.config import PROJECT_ROOT


ATLAS_H5AD = PROJECT_ROOT / "data" / "processed" / "wu_2021_breast_atlas" / "wu_2021_breast_atlas_combined_raw.h5ad"
METRICS_CSV = PROJECT_ROOT / "results" / "tables" / "wu_2021_leave_one_sample_out_metrics.csv"
DOCS_FIGURES = PROJECT_ROOT / "docs" / "figures"
DOCS_TABLES = PROJECT_ROOT / "docs" / "tables"
LABEL_COL = "metadata_Classification"
RAW_SPATIAL_ROOT = PROJECT_ROOT / "data" / "raw" / "wu_2021_breast_atlas" / "extracted" / "spatial"
EXCLUDED_LABELS = {"nan", "Uncertain", "Artefact", ""}
REPRESENTATIVE_SAMPLES = ["1142243F", "CID44971", "CID4535"]


def save_fig(filename: str) -> None:
    DOCS_FIGURES.mkdir(parents=True, exist_ok=True)
    plt.savefig(DOCS_FIGURES / filename, dpi=180, bbox_inches="tight")
    plt.close()


def confidence_class(label: str) -> str:
    if label in EXCLUDED_LABELS:
        return "review_or_excluded"
    if " + " in label:
        return "mixed_composition"
    return "single_state"


def spatial_paths(sample_id: str) -> tuple[Path, Path]:
    sample_dir = RAW_SPATIAL_ROOT / f"{sample_id}_spatial"
    return sample_dir / "tissue_hires_image.png", sample_dir / "scalefactors_json.json"


def scaled_coordinates(sample_obs: pd.DataFrame, sample_id: str) -> tuple[pd.Series, pd.Series]:
    _image_path, scale_path = spatial_paths(sample_id)
    with open(scale_path, "r", encoding="utf-8") as handle:
        scale = json.load(handle)["tissue_hires_scalef"]
    x = sample_obs["pxl_col_in_fullres"].astype(float) * scale
    y = sample_obs["pxl_row_in_fullres"].astype(float) * scale
    return x, y


def plot_spatial_category_map(
    obs: pd.DataFrame,
    sample_id: str,
    label_col: str,
    filename: str,
    title: str,
    max_legend_items: int = 12,
) -> None:
    image_path, _scale_path = spatial_paths(sample_id)
    image = Image.open(image_path)
    sample_obs = obs[obs["sample_id"].astype(str) == sample_id].copy()
    x, y = scaled_coordinates(sample_obs, sample_id)
    labels = sample_obs[label_col].astype(str)

    categories = labels.value_counts().index.tolist()
    colors = plt.get_cmap("tab20").colors
    color_map = {label: colors[i % len(colors)] for i, label in enumerate(categories)}

    fig, ax = plt.subplots(figsize=(8.2, 6.4))
    ax.imshow(image)
    for label in categories:
        mask = labels == label
        ax.scatter(
            x.loc[mask],
            y.loc[mask],
            s=10,
            c=[color_map[label]],
            alpha=0.82,
            linewidths=0,
            label=label,
        )
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("spatial1")
    ax.set_ylabel("spatial2")
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    handles, legend_labels = ax.get_legend_handles_labels()
    if len(handles) > max_legend_items:
        handles = handles[:max_legend_items]
        legend_labels = legend_labels[:max_legend_items]
    ax.legend(
        handles,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        markerscale=2,
        fontsize=9,
    )
    save_fig(filename)


def plot_multi_sample_confidence(obs: pd.DataFrame) -> None:
    colors = {
        "single_state": "#1f77b4",
        "mixed_composition": "#ff7f0e",
        "review_or_excluded": "#7f7f7f",
    }
    sample_ids = sorted(obs["sample_id"].astype(str).unique())
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    axes = axes.ravel()
    for ax, sample_id in zip(axes, sample_ids):
        image_path, _scale_path = spatial_paths(sample_id)
        image = Image.open(image_path)
        sample_obs = obs[obs["sample_id"].astype(str) == sample_id].copy()
        x, y = scaled_coordinates(sample_obs, sample_id)
        classes = sample_obs["pathology_confidence_class"].astype(str)
        ax.imshow(image)
        for cls, color in colors.items():
            mask = classes == cls
            ax.scatter(x.loc[mask], y.loc[mask], s=7, c=color, alpha=0.82, linewidths=0, label=cls)
        ax.set_title(sample_id)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, image.width)
        ax.set_ylim(image.height, 0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Pathology label confidence across six breast cancer Visium samples", fontsize=16)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])
    save_fig("wu_2021_spatial_confidence_all_samples.png")


def main() -> None:
    DOCS_FIGURES.mkdir(parents=True, exist_ok=True)
    DOCS_TABLES.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(ATLAS_H5AD)
    obs = adata.obs.copy()
    adata.obs[LABEL_COL] = adata.obs[LABEL_COL].astype(str)
    all_obs = adata.obs.copy()
    all_obs["pathology_confidence_class"] = all_obs[LABEL_COL].map(confidence_class)
    obs = all_obs[~all_obs[LABEL_COL].isin(EXCLUDED_LABELS)].copy()

    sample_counts = obs["sample_id"].value_counts().sort_index()
    sample_counts.rename_axis("sample_id").reset_index(name="n_spots").to_csv(
        DOCS_TABLES / "wu_2021_sample_counts.csv",
        index=False,
    )

    label_counts = obs[LABEL_COL].value_counts()
    label_counts.rename_axis("pathology_label").reset_index(name="n_spots").to_csv(
        DOCS_TABLES / "wu_2021_pathology_label_counts.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    sample_counts.plot(kind="bar", ax=ax, color="#386fa4")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Spots")
    ax.set_title("Wu 2021 breast Visium atlas: spots per sample")
    ax.tick_params(axis="x", rotation=45)
    save_fig("wu_2021_sample_counts.png")

    top_labels = label_counts.head(12).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    top_labels.plot(kind="barh", ax=ax, color="#5f8f4e")
    ax.set_xlabel("Spots")
    ax.set_ylabel("Pathology label")
    ax.set_title("Most common pathology labels")
    save_fig("wu_2021_top_pathology_labels.png")

    ctab = pd.crosstab(obs["sample_id"], obs[LABEL_COL])
    top_label_names = label_counts.head(10).index
    ctab = ctab[top_label_names]
    ctab.to_csv(DOCS_TABLES / "wu_2021_sample_by_pathology_counts.csv")
    frac = ctab.div(ctab.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(frac.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(frac.shape[1]))
    ax.set_xticklabels(frac.columns, rotation=45, ha="right")
    ax.set_yticks(range(frac.shape[0]))
    ax.set_yticklabels(frac.index)
    ax.set_title("Pathology composition by held-out sample")
    ax.set_xlabel("Pathology label")
    ax.set_ylabel("Sample")
    fig.colorbar(im, ax=ax, label="Fraction of sample")
    save_fig("wu_2021_sample_pathology_heatmap.png")

    metrics = pd.read_csv(METRICS_CSV)
    metrics.to_csv(DOCS_TABLES / "wu_2021_leave_one_sample_out_metrics.csv", index=False)
    model_summary = (
        metrics.groupby("model")[["accuracy", "balanced_accuracy", "macro_f1"]]
        .mean()
        .sort_values("macro_f1", ascending=False)
    )
    model_summary.to_csv(DOCS_TABLES / "wu_2021_loso_model_summary.csv")

    fig, ax = plt.subplots(figsize=(7, 4))
    model_summary["macro_f1"].sort_values().plot(kind="barh", ax=ax, color="#8d5a97")
    ax.set_xlabel("Mean macro F1")
    ax.set_ylabel("Model")
    ax.set_xlim(0, 1)
    ax.set_title("Leave-one-sample-out pathology prediction")
    save_fig("wu_2021_loso_macro_f1_by_model.png")

    for sample_id in REPRESENTATIVE_SAMPLES:
        plot_spatial_category_map(
            all_obs,
            sample_id=sample_id,
            label_col=LABEL_COL,
            filename=f"wu_2021_{sample_id}_spatial_pathology_labels.png",
            title=f"{sample_id}: pathology labels over H&E",
        )
        plot_spatial_category_map(
            all_obs,
            sample_id=sample_id,
            label_col="pathology_confidence_class",
            filename=f"wu_2021_{sample_id}_spatial_label_confidence.png",
            title=f"{sample_id}: pathology label confidence",
            max_legend_items=4,
        )

    plot_multi_sample_confidence(all_obs)


if __name__ == "__main__":
    main()
