from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBRARY_ID = "Visium_Human_Breast_Cancer"
CLUSTER_KEY = "leiden_r06"
LABEL_KEY = "ml_training_label"
EXCLUDE_LABEL = "Exclude_low_confidence"

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "10x" / LIBRARY_ID
COUNT_FILE = f"{LIBRARY_ID}_filtered_feature_bc_matrix.h5"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_ROOT = PROJECT_ROOT / "results" / "figures"
MODEL_DIR = PROJECT_ROOT / "models"

RAW_QC_H5AD = PROCESSED_DIR / "visium_human_breast_cancer_raw_qc.h5ad"
CLUSTERED_H5AD = PROCESSED_DIR / "visium_human_breast_cancer_processed_clustered.h5ad"
MARKER_H5AD = PROCESSED_DIR / "visium_human_breast_cancer_marker_annotated.h5ad"
FINAL_H5AD = PROCESSED_DIR / "visium_human_breast_cancer_final_labeled.h5ad"
ML_PREDICTIONS_H5AD = PROCESSED_DIR / "visium_human_breast_cancer_ml_predictions.h5ad"
ANNOTATION_CSV = PROJECT_ROOT / "data_manifest" / "annotations" / "leiden_r06_manual_cluster_annotations.csv"

MARKER_SETS = {
    "tumor_epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "KRT7", "MUC1", "TACSTD2"],
    "stromal_caf": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "ACTA2", "TAGLN"],
    "pan_immune": ["PTPRC", "LCP1", "CD52", "CORO1A", "CXCL13"],
    "t_cell": ["CD3D", "CD3E", "CD2", "TRAC", "CD8A", "CD8B", "GZMB", "NKG7"],
    "b_cell_plasma": ["MS4A1", "CD79A", "CD79B", "BANK1", "MZB1", "JCHAIN", "IGKC", "IGHG1", "IGHG3"],
    "myeloid_apc": ["CD74", "HLA-DRA", "HLA-DPA1", "HLA-DPB1", "C1QA", "C1QB", "LYZ", "LST1"],
    "endothelial": ["PECAM1", "VWF", "KDR", "ENG", "PLVAP"],
    "proliferation": ["MKI67", "TOP2A", "PCNA", "MCM5", "UBE2C"],
    "adipocyte_fat": ["FABP4", "PLIN1", "ADIPOQ", "LPL", "G0S2", "CFD"],
    "hypoxia_glycolysis": ["GAPDH", "PGK1", "TPI1", "ENO1", "LDHA", "VEGFA", "CA9"],
    "luminal_secretory": ["SCGB2A2", "SCGB1D2", "CSTA", "S100G", "GATA3", "XBP1"],
}

KNOWN_LABEL_MARKERS = {
    "Tumor epithelial": MARKER_SETS["tumor_epithelial"],
    "Luminal/secretory epithelial": MARKER_SETS["luminal_secretory"],
    "Stromal/CAF": MARKER_SETS["stromal_caf"],
    "Pan-immune": MARKER_SETS["pan_immune"],
    "T-cell enriched": MARKER_SETS["t_cell"],
    "B-cell/plasma-cell enriched": MARKER_SETS["b_cell_plasma"],
    "Myeloid/APC": MARKER_SETS["myeloid_apc"],
    "Endothelial/vascular": MARKER_SETS["endothelial"],
    "Proliferative": MARKER_SETS["proliferation"],
    "Adipocyte/fat-associated": MARKER_SETS["adipocyte_fat"],
    "Hypoxia/glycolysis/stress": MARKER_SETS["hypoxia_glycolysis"],
}

SHORT_LABEL_BY_CLUSTER = {
    "0": "B/plasma immune",
    "1": "Hypoxic tumor",
    "2": "Myeloid/APC",
    "3": "Tumor epithelial",
    "4": "Luminal stress-like",
    "5": "Mixed epi/stromal",
    "6": "Luminal secretory",
    "7": "Keratin-high tumor",
    "8": "Rare epithelial/VTCN1",
    "9": "Rare neural-like",
}
