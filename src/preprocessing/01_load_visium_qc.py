from pathlib import Path

import scanpy as sc
import squidpy as sq

from spatial_niche_ai.config import COUNT_FILE, LIBRARY_ID, PROCESSED_DIR, RAW_DATA_DIR, RAW_QC_H5AD, FIGURE_ROOT
from spatial_niche_ai.utils import ensure_dirs, save_current_fig, spatial_plot


FIGURE_DIR = FIGURE_ROOT / "01_initial_qc"


def validate_inputs() -> None:
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(f"Missing data directory: {RAW_DATA_DIR}")
    if not (RAW_DATA_DIR / COUNT_FILE).exists():
        raise FileNotFoundError(f"Missing 10x matrix: {RAW_DATA_DIR / COUNT_FILE}")
    if not (RAW_DATA_DIR / "spatial").exists():
        raise FileNotFoundError(f"Missing 10x spatial directory: {RAW_DATA_DIR / 'spatial'}")


def main() -> None:
    ensure_dirs(PROCESSED_DIR, FIGURE_DIR)
    validate_inputs()

    adata = sq.read.visium(
        path=RAW_DATA_DIR,
        counts_file=COUNT_FILE,
        library_id=LIBRARY_ID,
        load_images=True,
    )
    adata.var_names_make_unique()

    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    adata.var["ribo"] = adata.var_names.str.upper().str.startswith(("RPS", "RPL"))
    adata.var["hb"] = adata.var_names.str.upper().str.startswith(("HBA", "HBB"))
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt", "ribo", "hb"],
        percent_top=[50, 100, 200],
        log1p=False,
        inplace=True,
    )

    print(adata)
    print(adata.obs[["total_counts", "n_genes_by_counts", "pct_counts_mt"]].describe())
    adata.write_h5ad(RAW_QC_H5AD)
    print(f"Saved: {RAW_QC_H5AD}")

    sc.pl.violin(
        adata,
        keys=["total_counts", "n_genes_by_counts", "pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"],
        jitter=0.4,
        multi_panel=True,
        show=False,
    )
    save_current_fig(FIGURE_DIR, "qc_violin.png")

    spatial_plot(
        adata,
        ["total_counts", "n_genes_by_counts", "pct_counts_mt", "pct_counts_ribo", "pct_counts_hb"],
        FIGURE_DIR,
        "spatial_qc_metrics.png",
        ncols=3,
    )

    markers = [g for g in ["EPCAM", "KRT18", "COL1A1", "PTPRC", "CD3D", "MKI67"] if g in adata.var_names]
    if markers:
        spatial_plot(adata, markers, FIGURE_DIR, "spatial_marker_genes.png", ncols=3)


if __name__ == "__main__":
    main()
