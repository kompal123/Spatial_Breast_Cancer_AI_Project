import pandas as pd
import scanpy as sc
import squidpy as sq

from spatial_niche_ai.config import CLUSTER_KEY, CLUSTERED_H5AD, FIGURE_ROOT, KNOWN_LABEL_MARKERS, MARKER_H5AD, TABLE_DIR
from spatial_niche_ai.utils import available_genes, ensure_dirs, save_current_fig, spatial_plot


FIGURE_DIR = FIGURE_ROOT / "03_marker_gene_analysis"


def top_markers(marker_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    df = marker_df[(marker_df["logfoldchanges"] >= 0.25) & (marker_df["pvals_adj"] <= 0.05)].copy()
    return df.groupby("group", group_keys=False).head(top_n).reset_index(drop=True)


def suggest_labels(top_df: pd.DataFrame, cluster_counts: pd.Series) -> pd.DataFrame:
    rows = []
    for cluster in sorted(top_df["group"].astype(str).unique(), key=lambda x: int(x)):
        genes = top_df.loc[top_df["group"].astype(str) == cluster, "gene"].head(50).tolist()
        gene_set = set(genes)
        overlaps = {label: sorted(gene_set.intersection(markers)) for label, markers in KNOWN_LABEL_MARKERS.items()}
        label = max(overlaps, key=lambda key: len(overlaps[key]))
        best = overlaps[label]
        rows.append(
            {
                "cluster": cluster,
                "n_spots": int(cluster_counts.loc[cluster]),
                "suggested_label": label if best else "Uncertain/mixed",
                "marker_set_overlap_count": len(best),
                "matched_known_markers": ";".join(best),
                "top_10_de_markers": ";".join(genes[:10]),
                "manual_label": "",
                "notes": "",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs(TABLE_DIR, FIGURE_DIR)
    adata = sc.read_h5ad(CLUSTERED_H5AD)
    if CLUSTER_KEY not in adata.obs:
        raise ValueError(f"Missing {CLUSTER_KEY}; run script 02 first.")

    sc.tl.rank_genes_groups(adata, groupby=CLUSTER_KEY, method="wilcoxon", use_raw=adata.raw is not None, pts=True, key_added="rank_genes_leiden_r06")
    marker_df = sc.get.rank_genes_groups_df(adata, group=None, key="rank_genes_leiden_r06").rename(columns={"names": "gene"})
    marker_df.to_csv(TABLE_DIR / "leiden_r06_full_marker_gene_table.csv", index=False)

    top_df = top_markers(marker_df)
    top_df.to_csv(TABLE_DIR / "leiden_r06_top20_marker_genes_per_cluster.csv", index=False)
    cluster_counts = adata.obs[CLUSTER_KEY].astype(str).value_counts().sort_index()
    annotations = suggest_labels(top_df, cluster_counts)
    annotations.to_csv(TABLE_DIR / "leiden_r06_cluster_annotation_template.csv", index=False)

    adata.obs["suggested_niche_label"] = adata.obs[CLUSTER_KEY].astype(str).map(dict(zip(annotations["cluster"], annotations["suggested_label"]))).astype("category")

    if "spatial_connectivities" in adata.obsp:
        sq.gr.nhood_enrichment(adata, cluster_key=CLUSTER_KEY, n_perms=100, seed=42, n_jobs=1)
        result = adata.uns.get(f"{CLUSTER_KEY}_nhood_enrichment", {})
        categories = adata.obs[CLUSTER_KEY].cat.categories.astype(str)
        for key in ["zscore", "count"]:
            if key in result:
                pd.DataFrame(result[key], index=categories, columns=categories).to_csv(TABLE_DIR / f"leiden_r06_spatial_neighborhood_enrichment_{key}.csv")
        sq.pl.nhood_enrichment(adata, cluster_key=CLUSTER_KEY, annotate=True, method="average", figsize=(8, 8))
        save_current_fig(FIGURE_DIR, "leiden_r06_spatial_neighborhood_enrichment.png")

    sc.pl.rank_genes_groups(adata, key="rank_genes_leiden_r06", n_genes=5, sharey=False, show=False)
    save_current_fig(FIGURE_DIR, "rank_genes_groups_top5_per_cluster.png")
    plot_genes = list(dict.fromkeys(top_df["gene"].head(40).tolist()))
    if plot_genes:
        sc.pl.dotplot(adata, var_names=plot_genes, groupby=CLUSTER_KEY, use_raw=adata.raw is not None, standard_scale="var", show=False)
        save_current_fig(FIGURE_DIR, "dotplot_top_cluster_markers.png")

    selected = available_genes(adata, ["EPCAM", "KRT18", "KRT19", "MUC1", "SCGB2A2", "IGKC", "CD74", "HLA-DRA", "C1QA", "FABP4", "GAPDH", "PGK1"])
    if selected:
        spatial_plot(adata, selected, FIGURE_DIR, "spatial_selected_biological_markers.png", use_raw=adata.raw is not None, ncols=4)

    adata.write_h5ad(MARKER_H5AD)
    print(f"Saved: {MARKER_H5AD}")


if __name__ == "__main__":
    main()
