import pandas as pd
import scanpy as sc
import squidpy as sq

from spatial_niche_ai.config import ANNOTATION_CSV, CLUSTER_KEY, FINAL_H5AD, FIGURE_ROOT, MARKER_H5AD, SHORT_LABEL_BY_CLUSTER, TABLE_DIR
from spatial_niche_ai.utils import ensure_dirs, save_current_fig, spatial_plot


FIGURE_DIR = FIGURE_ROOT / "04_manual_annotations"
LOW_CONFIDENCE_TERMS = ["needs review", "low-confidence", "uncertain", "mixed", "interpret cautiously", "exclude from ml"]


def confidence(label: str, notes: str) -> str:
    text = f"{label} {notes}".lower()
    return "low_confidence_or_review" if any(term in text for term in LOW_CONFIDENCE_TERMS) else "high_confidence"


def main() -> None:
    ensure_dirs(TABLE_DIR, FIGURE_DIR)
    adata = sc.read_h5ad(MARKER_H5AD)
    annotations = pd.read_csv(ANNOTATION_CSV)
    annotations["cluster"] = annotations["cluster"].astype(str)

    clusters = set(adata.obs[CLUSTER_KEY].astype(str))
    annotation_clusters = set(annotations["cluster"])
    if clusters != annotation_clusters:
        raise ValueError(f"Annotation clusters do not match AnnData. Missing={clusters - annotation_clusters}; extra={annotation_clusters - clusters}")

    annotations["manual_label_short"] = annotations["cluster"].map(SHORT_LABEL_BY_CLUSTER)
    annotations["manual_label_confidence"] = annotations.apply(lambda row: confidence(row["manual_label"], row.get("notes", "")), axis=1)
    annotations["ml_training_label"] = annotations.apply(
        lambda row: row["manual_label_short"] if row["manual_label_confidence"] == "high_confidence" else "Exclude_low_confidence",
        axis=1,
    )
    annotations.to_csv(TABLE_DIR / "leiden_r06_manual_cluster_annotations_cleaned.csv", index=False)

    cluster_ids = adata.obs[CLUSTER_KEY].astype(str)
    maps = {
        "manual_niche_label": dict(zip(annotations["cluster"], annotations["manual_label"])),
        "manual_niche_label_short": dict(zip(annotations["cluster"], annotations["manual_label_short"])),
        "manual_label_confidence": dict(zip(annotations["cluster"], annotations["manual_label_confidence"])),
        "ml_training_label": dict(zip(annotations["cluster"], annotations["ml_training_label"])),
        "manual_annotation_notes": dict(zip(annotations["cluster"], annotations["notes"])),
    }
    for col, mapping in maps.items():
        adata.obs[col] = cluster_ids.map(mapping)
    adata.obs["cluster_manual_niche_label"] = (cluster_ids + ": " + adata.obs["manual_niche_label_short"].astype(str)).astype("category")

    adata.obs[[CLUSTER_KEY, "manual_niche_label", "manual_niche_label_short", "manual_label_confidence", "ml_training_label"]].to_csv(TABLE_DIR / "spot_manual_niche_labels.csv")
    adata.obs["ml_training_label"].value_counts().rename_axis("ml_training_label").reset_index(name="n_spots").to_csv(TABLE_DIR / "ml_training_label_counts.csv", index=False)

    if "spatial_connectivities" in adata.obsp:
        adata.obs["manual_niche_label_short"] = adata.obs["manual_niche_label_short"].astype("category")
        sq.gr.nhood_enrichment(adata, cluster_key="manual_niche_label_short", n_perms=100, seed=42, n_jobs=1)
        result = adata.uns.get("manual_niche_label_short_nhood_enrichment", {})
        labels = adata.obs["manual_niche_label_short"].cat.categories.astype(str)
        for key in ["zscore", "count"]:
            if key in result:
                pd.DataFrame(result[key], index=labels, columns=labels).to_csv(TABLE_DIR / f"manual_niche_spatial_neighborhood_enrichment_{key}.csv")
        sq.pl.nhood_enrichment(adata, cluster_key="manual_niche_label_short", annotate=True, method="average", figsize=(9, 9))
        save_current_fig(FIGURE_DIR, "manual_niche_spatial_neighborhood_enrichment.png")

    spatial_plot(adata, ["cluster_manual_niche_label"], FIGURE_DIR, "spatial_cluster_manual_niche_labels.png")
    spatial_plot(adata, ["manual_label_confidence"], FIGURE_DIR, "spatial_manual_label_confidence.png")
    sc.pl.umap(adata, color=["cluster_manual_niche_label", "manual_label_confidence"], frameon=False, show=False)
    save_current_fig(FIGURE_DIR, "umap_manual_labels.png")

    adata.write_h5ad(FINAL_H5AD)
    print(f"Saved: {FINAL_H5AD}")


if __name__ == "__main__":
    main()
