import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq

from .config import LIBRARY_ID, MARKER_SETS


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(text)).strip("_")


def save_current_fig(out_dir: Path, filename: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {out_path}")


def spatial_plot(adata, color, out_dir: Path, filename: str, **kwargs) -> None:
    args = {
        "adata": adata,
        "color": color,
        "library_id": LIBRARY_ID,
        "img": True,
    }
    args.update(kwargs)
    sq.pl.spatial_scatter(**args)
    save_current_fig(out_dir, filename)


def available_genes(adata, genes: list[str]) -> list[str]:
    index = adata.raw.var_names if adata.raw is not None else adata.var_names
    available = set(index)
    return [gene for gene in genes if gene in available]


def add_marker_scores(adata, marker_sets: dict[str, list[str]] | None = None) -> list[str]:
    marker_sets = marker_sets or MARKER_SETS
    score_columns = []
    for name, genes in marker_sets.items():
        present = available_genes(adata, genes)
        print(f"{name}: {len(present)}/{len(genes)} marker genes available")
        if len(present) < 2:
            continue
        score_col = f"score_{name}"
        sc.tl.score_genes(
            adata,
            gene_list=present,
            score_name=score_col,
            use_raw=adata.raw is not None,
        )
        score_columns.append(score_col)
    return score_columns


def neighbor_score_features(adata, score_columns: list[str]) -> pd.DataFrame:
    if "spatial_connectivities" not in adata.obsp or not score_columns:
        return pd.DataFrame(index=adata.obs_names)
    graph = adata.obsp["spatial_connectivities"].copy()
    row_sums = np.asarray(graph.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    graph = graph.multiply(1.0 / row_sums[:, None])
    values = graph.dot(adata.obs[score_columns].astype(float).to_numpy())
    return pd.DataFrame(
        values,
        index=adata.obs_names,
        columns=[f"neighbor_mean_{col}" for col in score_columns],
    )


def build_feature_table(adata, score_columns: list[str], include_spatial: bool = True, include_neighbors: bool = True) -> pd.DataFrame:
    pcs = adata.obsm["X_pca"][:, : min(30, adata.obsm["X_pca"].shape[1])]
    pc_df = pd.DataFrame(pcs, index=adata.obs_names, columns=[f"PC{i + 1}" for i in range(pcs.shape[1])])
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
    parts = [pc_df, adata.obs[[c for c in qc_cols if c in adata.obs]].astype(float), adata.obs[score_columns].astype(float)]
    if include_spatial:
        parts.append(pd.DataFrame(adata.obsm["spatial"], index=adata.obs_names, columns=["spatial_x", "spatial_y"]))
    if include_neighbors:
        parts.append(neighbor_score_features(adata, score_columns))
    features = pd.concat(parts, axis=1)
    return features.replace([np.inf, -np.inf], np.nan).fillna(features.median(numeric_only=True))
