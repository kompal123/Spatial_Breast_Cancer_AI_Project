"""Prepare the Wu/Swarbrick 2021 six-sample breast cancer Visium atlas.

The Zenodo archive layout is intentionally discovered at runtime because public
archives sometimes differ slightly from the directory names shown in papers.
This script looks for 10x matrix directories, spot metadata tables, and spatial
coordinate files, then writes one AnnData file per sample plus a combined file.
"""

from __future__ import annotations

from pathlib import Path
import gzip
import shutil

import pandas as pd
import scanpy as sc

from spatial_niche_ai.config import PROCESSED_DIR, PROJECT_ROOT
from spatial_niche_ai.utils import ensure_dirs


RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "wu_2021_breast_atlas" / "extracted"
OUT_DIR = PROCESSED_DIR / "wu_2021_breast_atlas"
NORMALIZED_10X_DIR = OUT_DIR / "_normalized_10x_inputs"
COMBINED_H5AD = OUT_DIR / "wu_2021_breast_atlas_combined_raw.h5ad"


def sample_name(path: Path) -> str:
    name = path.name
    for suffix in [
        "_filtered_count_matrix",
        "_filtered_feature_bc_matrix",
        "_raw_feature_bc_matrix",
        "_matrix",
        "_counts",
    ]:
        name = name.replace(suffix, "")
    return name


def find_matrix_dirs(root: Path) -> list[Path]:
    matrix_files = list(root.rglob("matrix.mtx")) + list(root.rglob("matrix.mtx.gz"))
    dirs = sorted({path.parent for path in matrix_files})
    if not dirs:
        raise FileNotFoundError(f"No 10x matrix.mtx directories found below {root}")
    return dirs


def normalized_10x_dir(matrix_dir: Path, sample_id: str) -> Path:
    """Create a Scanpy-readable 10x folder.

    The Wu Zenodo matrices are plain text but named `*.gz`. Scanpy uses the
    suffix to decide whether to gzip-decompress, so we copy them to extension
    names that match their actual content.
    """
    target = NORMALIZED_10X_DIR / sample_id
    target.mkdir(parents=True, exist_ok=True)
    names = ["matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz"]
    for src_name in names:
        src = matrix_dir / src_name
        plain_name = src_name.replace(".gz", "")
        if not src.exists():
            src = matrix_dir / plain_name
        if not src.exists():
            raise FileNotFoundError(f"Missing required 10x file in {matrix_dir}: {src_name} or {plain_name}")
        dst = target / src_name
        if src_name == "features.tsv.gz":
            with src.open("rt", encoding="utf-8") as in_handle, gzip.open(dst, "wt", encoding="utf-8") as out_handle:
                for line in in_handle:
                    fields = line.rstrip("\n").split("\t")
                    if len(fields) == 1:
                        out_handle.write(f"{fields[0]}\t{fields[0]}\tGene Expression\n")
                    else:
                        out_handle.write(line)
        elif not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            if src.read_bytes()[:2] == b"\x1f\x8b":
                shutil.copyfile(src, dst)
            else:
                with src.open("rb") as in_handle, gzip.open(dst, "wb") as out_handle:
                    shutil.copyfileobj(in_handle, out_handle)
    return target


def read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in [".tsv", ".txt"] else ","
    return pd.read_csv(path, sep=sep)


def find_metadata_tables(root: Path) -> list[Path]:
    candidates = []
    for path in root.rglob("*"):
        if path.suffix.lower() in [".csv", ".tsv", ".txt"] and "metadata" in str(path).lower():
            candidates.append(path)
    return sorted(candidates)


def barcode_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        lower = col.lower()
        if lower.startswith("unnamed") or lower in ["barcode", "barcodes", "spot", "spot_barcode"] or "barcode" in lower:
            return col
    return None


def sample_column(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        lower = col.lower()
        if lower in ["sample", "sample_id", "patient", "patient_id", "patientid", "section"] or "sample" in lower or "patient" in lower:
            return col
    return None


def attach_metadata(adata, sample_id: str, metadata_paths: list[Path]):
    for path in metadata_paths:
        if sample_id.lower() not in path.stem.lower():
            continue
        try:
            df = read_table(path)
        except Exception as exc:
            print(f"Skipping unreadable metadata table {path}: {exc}")
            continue
        bcol = barcode_column(df)
        if bcol is None:
            continue
        scol = sample_column(df)
        if scol and sample_id not in set(df[scol].astype(str)):
            basename = path.stem.lower()
            if sample_id.lower() not in basename:
                continue
        if scol:
            df = df[df[scol].astype(str).eq(sample_id) | df[scol].astype(str).str.contains(sample_id, regex=False, na=False)]
        if df.empty:
            continue
        df = df.drop_duplicates(subset=bcol).set_index(bcol)
        overlap = adata.obs_names.intersection(df.index)
        if len(overlap) == 0:
            continue
        joined = df.loc[overlap]
        for col in joined.columns:
            adata.obs.loc[overlap, f"metadata_{col}"] = joined[col].astype(str)
        print(f"Attached metadata from {path} to {sample_id}: {len(overlap)} spots")
    return adata


def find_spatial_positions(root: Path, sample_id: str) -> Path | None:
    candidates = []
    for pattern in ["tissue_positions.csv", "tissue_positions_list.csv"]:
        candidates.extend(root.rglob(pattern))
    ranked = sorted(candidates, key=lambda p: (sample_id.lower() not in str(p).lower(), len(str(p))))
    return ranked[0] if ranked else None


def attach_spatial_coordinates(adata, sample_id: str):
    path = find_spatial_positions(RAW_ROOT, sample_id)
    if path is None:
        print(f"No spatial coordinate table found for {sample_id}")
        return adata
    if path.name == "tissue_positions_list.csv":
        pos = pd.read_csv(path, header=None)
        pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    else:
        pos = pd.read_csv(path)
        if "barcode" not in pos.columns:
            pos = pos.rename(columns={pos.columns[0]: "barcode"})
    pos = pos.drop_duplicates("barcode").set_index("barcode")
    overlap = adata.obs_names.intersection(pos.index)
    if len(overlap) == 0:
        print(f"Spatial table found for {sample_id}, but no barcodes overlapped: {path}")
        return adata
    adata = adata[overlap].copy()
    adata.obs = adata.obs.join(pos, how="left")
    adata.obsm["spatial"] = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].astype(float).to_numpy()
    print(f"Attached spatial coordinates for {sample_id}: {path}")
    return adata


def main() -> None:
    ensure_dirs(OUT_DIR)
    metadata_paths = find_metadata_tables(RAW_ROOT)
    print(f"Found {len(metadata_paths)} metadata tables")

    adatas = []
    for matrix_dir in find_matrix_dirs(RAW_ROOT):
        sid = sample_name(matrix_dir.parent if matrix_dir.name == "filtered_feature_bc_matrix" else matrix_dir)
        read_dir = normalized_10x_dir(matrix_dir, sid)
        print(f"\nReading {sid}: {read_dir}")
        adata = sc.read_10x_mtx(read_dir, var_names="gene_symbols", make_unique=True)
        adata.obs["sample_id"] = sid
        adata.var_names_make_unique()
        adata = attach_spatial_coordinates(adata, sid)
        adata = attach_metadata(adata, sid, metadata_paths)
        out = OUT_DIR / f"{sid}.raw.h5ad"
        adata.write_h5ad(out)
        print(f"Saved {out}")
        adatas.append(adata)

    combined = sc.concat(adatas, label="sample_id", keys=[a.obs["sample_id"].iloc[0] for a in adatas], index_unique="-")
    combined.write_h5ad(COMBINED_H5AD)
    print(f"\nSaved combined atlas: {COMBINED_H5AD}")


if __name__ == "__main__":
    main()
