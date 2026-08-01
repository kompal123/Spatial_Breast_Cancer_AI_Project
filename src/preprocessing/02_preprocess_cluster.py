import pandas as pd
import scanpy as sc
import squidpy as sq

from spatial_niche_ai.config import CLUSTER_KEY, CLUSTERED_H5AD, FIGURE_ROOT, PROCESSED_DIR, RAW_QC_H5AD, TABLE_DIR
from spatial_niche_ai.utils import add_marker_scores, ensure_dirs, save_current_fig, spatial_plot


FIGURE_DIR = FIGURE_ROOT / "02_preprocessing_clustering"


def main() -> None:
    ensure_dirs(PROCESSED_DIR, TABLE_DIR, FIGURE_DIR)
    adata = sc.read_h5ad(RAW_QC_H5AD)
    original_spots = adata.n_obs

    mask = (
        (adata.obs["n_genes_by_counts"] >= 500)
        & (adata.obs["total_counts"] >= 1000)
        & (adata.obs["pct_counts_mt"] < 15)
    )
    adata = adata[mask].copy()
    pd.DataFrame(
        {
            "metric": ["original_spots", "retained_spots", "removed_spots", "min_genes_by_counts", "min_total_counts", "max_pct_counts_mt"],
            "value": [original_spots, adata.n_obs, original_spots - adata.n_obs, 500, 1000, 15],
        }
    ).to_csv(TABLE_DIR / "qc_filtering_summary.csv", index=False)

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata
    sc.pp.highly_variable_genes(adata, n_top_genes=3000, flavor="seurat")
    adata.var[adata.var["highly_variable"]].to_csv(TABLE_DIR / "highly_variable_genes.csv")
    sc.pl.highly_variable_genes(adata, show=False)
    save_current_fig(FIGURE_DIR, "highly_variable_genes.png")

    adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=50, svd_solver="arpack")
    sc.pp.neighbors(adata, n_neighbors=12, n_pcs=30)
    sc.tl.umap(adata, random_state=42)
    sc.tl.leiden(adata, resolution=0.6, key_added=CLUSTER_KEY, random_state=42)

    sq.gr.spatial_neighbors(adata, spatial_key="spatial", coord_type="grid", n_neighs=6, n_rings=1)
    score_columns = add_marker_scores(adata)

    counts = adata.obs[CLUSTER_KEY].value_counts().sort_index().rename_axis("cluster").reset_index(name="n_spots")
    counts.to_csv(TABLE_DIR / "leiden_r06_cluster_counts.csv", index=False)
    adata.obs[[CLUSTER_KEY] + score_columns].to_csv(TABLE_DIR / "spot_marker_scores.csv")

    sc.pl.umap(adata, color=[CLUSTER_KEY], legend_loc="on data", frameon=False, show=False)
    save_current_fig(FIGURE_DIR, "umap_leiden_r06.png")
    spatial_plot(adata, [CLUSTER_KEY], FIGURE_DIR, "spatial_leiden_r06.png")
    if score_columns:
        spatial_plot(adata, score_columns, FIGURE_DIR, "spatial_marker_signature_scores.png", ncols=4)

    adata.write_h5ad(CLUSTERED_H5AD)
    print(f"Saved: {CLUSTERED_H5AD}")


if __name__ == "__main__":
    main()
