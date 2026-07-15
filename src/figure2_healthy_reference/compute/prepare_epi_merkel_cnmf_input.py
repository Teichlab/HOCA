#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

ROOT = Path(f"{HOCA_DATA}")
OUTDIR = ROOT / "merkel_all_gene_ranked_factor"
# Programs are discovered within the healthy non-glandular epithelial compartment.
H5AD = ROOT / "h5ad/healthy_subset/Healthy_non_gland_epithelium_well_annotated_clean.h5ad"
ANNOTATION_COL = "celltype_state"
TARGET_LABELS = ("Merkel cell", "CCL20+ epi")
MERKEL_LABEL, CCL20_LABEL = TARGET_LABELS
# Low-quality and doublet calls are removed before factorisation.
BAD_RE = re.compile(r"(?:LowQ|Low quality|Doublet|Doub)", flags=re.IGNORECASE)
# A cell may carry the flag at one annotation level only, so every level is scanned.
QC_COLS = (
    "celltype_state",
    "Annotated_r2",
    "celltype_lineage",
    "celltype_level1",
    "celltype_level2",
    "celltype_level3",
    "celltype_level4",
)
# Per-label ceiling. Labels at or below the
# ceiling are kept in full; the realised per-label counts go to the cell-selection table.
MAX_OTHER = 1000
N_HVG = 7500
RANDOM_STATE = 0

def quality_mask(obs: pd.DataFrame) -> np.ndarray:
    bad = np.zeros(obs.shape[0], dtype=bool)
    for col in QC_COLS:
        if col in obs.columns:
            bad |= obs[col].astype(str).str.contains(BAD_RE, regex=True, na=False).to_numpy()
    return ~bad

def selected_cell_indices(obs: pd.DataFrame, clean: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    clean_indices = np.flatnonzero(clean)
    clean_obs = obs.iloc[clean_indices]
    rng = np.random.default_rng(RANDOM_STATE)
    selected = []
    rows = []
    for label, rel_idx in clean_obs.groupby(ANNOTATION_COL, observed=True).indices.items():
        idx = clean_indices[np.asarray(rel_idx, dtype=np.int64)]
        label = str(label)
        keep_all = idx.size <= MAX_OTHER
        chosen = np.sort(idx) if keep_all else np.sort(rng.choice(idx, size=MAX_OTHER, replace=False))
        selected.append(chosen)
        rows.append(
            {
                ANNOTATION_COL: label,
                "n_clean_cells": int(idx.size),
                "n_selected_for_cnmf": int(chosen.size),
                "selection": "all" if keep_all else f"sampled_{MAX_OTHER}",
            }
        )
    return np.sort(np.concatenate(selected)), pd.DataFrame(rows).sort_values(ANNOTATION_COL)

def seurat_v3_hvgs_on_counts(adata: ad.AnnData, selected_idx: np.ndarray) -> list[str]:
    counts = adata.layers["counts"][selected_idx, :].copy() if "counts" in adata.layers else adata.X[selected_idx, :].copy()
    if not sp.issparse(counts):
        counts = sp.csr_matrix(counts)
    genes = pd.Index(adata.var_names.astype(str))
    var = adata.var.copy()
    is_mt = var["mt"].to_numpy(dtype=bool) if "mt" in var.columns else np.asarray(genes.str.startswith("MT-"), dtype=bool)
    is_ribo = var["ribo"].to_numpy(dtype=bool) if "ribo" in var.columns else np.asarray(genes.str.startswith(("RPL", "RPS")), dtype=bool)
    # Mitochondrial and ribosomal genes are excluded from the HVG universe.
    eligible = ~(is_mt | is_ribo)
    tmp = ad.AnnData(
        X=counts[:, eligible].copy(),
        obs=adata.obs.iloc[selected_idx][[]].copy(),
        var=pd.DataFrame(index=genes[eligible]),
    )
    tmp.layers["counts"] = tmp.X.copy()
    sc.pp.highly_variable_genes(
        tmp,
        n_top_genes=N_HVG,
        flavor="seurat_v3",
        layer="counts",
        subset=False,
    )
    hvg = (
        tmp.var.loc[tmp.var["highly_variable"]]
        .sort_values("highly_variable_rank")
        .index.astype(str)
        .tolist()
    )
    if len(hvg) != N_HVG:
        raise RuntimeError(f"Expected {N_HVG} HVGs, got {len(hvg)}")
    return hvg

def main() -> None:
    inputs = OUTDIR / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(H5AD)
    obs = adata.obs.copy()
    if ANNOTATION_COL not in obs.columns:
        raise KeyError(f"{ANNOTATION_COL} not in obs")
    clean = quality_mask(obs)
    selected_idx, selection = selected_cell_indices(obs, clean)
    hvgs = seurat_v3_hvgs_on_counts(adata, selected_idx)
    gene_idx = adata.var_names.get_indexer(hvgs)

    x = adata.layers["counts"][selected_idx, :][:, gene_idx].copy() if "counts" in adata.layers else adata.X[selected_idx, :][:, gene_idx].copy()
    if not sp.issparse(x):
        x = sp.csr_matrix(x)
    x = x.tocsr()

    keep_cols = [
        c
        for c in [
            ANNOTATION_COL,
            "celltype_lineage",
            "celltype_level1",
            "celltype_level2",
            "celltype_level3",
            "celltype_level4",
            "study",
            "dataset_name",
            "tissue",
            "tissue_free_text",
            "donor_id",
            "sample_id_raw",
            "sample_batch",
            "total_counts",
            "n_genes_by_counts",
            "pct_counts_mt",
            "pct_counts_ribo",
            "S_score",
            "G2M_score",
            "phase",
        ]
        if c in obs.columns
    ]
    sub_obs = obs.iloc[selected_idx][keep_cols].copy()
    sub_obs["display_celltype_state"] = sub_obs[ANNOTATION_COL].astype(str)
    sub_obs["is_target_merkel"] = sub_obs[ANNOTATION_COL].astype(str).eq(MERKEL_LABEL)
    sub_obs["is_ccl20_epi"] = sub_obs[ANNOTATION_COL].astype(str).eq(CCL20_LABEL)
    out = ad.AnnData(X=x, obs=sub_obs, var=adata.var.iloc[gene_idx].copy())
    if "X_umap" in adata.obsm:
        out.obsm["X_umap"] = np.asarray(adata.obsm["X_umap"])[selected_idx, :]

    out_h5ad = inputs / "clean_epi_balanced_counts.h5ad"
    meta_csv = inputs / "clean_epi_balanced_metadata.csv.gz"
    gene_file = inputs / "clean_epi_balanced_cnmf_genes.txt"
    selection_csv = inputs / "clean_epi_balanced_cell_selection_by_celltype_state.csv"
    summary_json = inputs / "clean_epi_balanced_input_summary.json"
    out.write_h5ad(out_h5ad)
    sub_obs.to_csv(meta_csv)
    pd.Series(hvgs).to_csv(gene_file, index=False, header=False)
    selection.to_csv(selection_csv, index=False)
    summary = {
        "input_h5ad": str(H5AD),
        "output_h5ad": str(out_h5ad),
        "metadata_csv": str(meta_csv),
        "genes_file": str(gene_file),
        "n_original_cells": int(adata.n_obs),
        "n_clean_cells": int(clean.sum()),
        "n_selected_cells": int(selected_idx.size),
        "n_selected_genes": int(len(hvgs)),
        "target_labels": list(TARGET_LABELS),
        "max_other_cells_per_type": MAX_OTHER,
        "qc_exclusion_rule": f"cells whose label in any of {list(QC_COLS)} matches /{BAD_RE.pattern}/i (case-insensitive) are dropped",
        "cell_selection_rule": f"every {ANNOTATION_COL} label with more than {MAX_OTHER} clean cells is randomly downsampled to {MAX_OTHER} cells without replacement (seed {RANDOM_STATE}); labels at or below the cap are kept in full",
        "hvg_method": "scanpy.pp.highly_variable_genes flavor='seurat_v3', layer='counts', computed on balanced clean epithelial cNMF input cells after excluding mitochondrial/ribosomal genes",
        "hvg_excluded_gene_classes": "mitochondrial (var['mt'] or 'MT-' prefix) and ribosomal (var['ribo'] or 'RPL'/'RPS' prefix) genes",
        "random_state": RANDOM_STATE,
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
