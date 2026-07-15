#!/usr/bin/env python3

"""Aggregate pseudobulk counts for disease SPARC+ pericytes vs matched healthy pericytes.

Each disease SPARC+ pericyte pseudobulk is paired with the pericyte compartment of its
tissue-matched healthy reference, giving the transcriptional program of the expanded
disease-associated state relative to the healthy pericyte baseline.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

OUT = Path(f"{HOCA_DATA}/disease_abundance")
RES = OUT / "results"
for p in [RES]:
    p.mkdir(parents=True, exist_ok=True)

MURAL_H5AD = Path(f"{HOCA_DATA}/h5ad/Joint_mural_annotated.h5ad")
SAMPLE_MAP = OUT / "contrast_design/all_disease_tissue_matched_sample_map.tsv"
SPARC_EFFECTS = OUT / "results/celltype_level4_all_disease_tissue_matched_contrast_effects.tsv"

TARGET = "SPARC+ pericyte"
CONTROL_PARENT = "Pericyte"
BAD_LABELS = {"LowQ", "doublet"}

OBS_COLS = [
    "celltype_level1",
    "celltype_level2",
    "celltype_level3",
    "celltype_level4",
    "celltype_joint",
    "Annotated",
    "source",
    "Disease_level4",
    "dataset_name",
    "donor_id",
    "sample_batch",
    "sample_sex",
    "sequencing_platform",
    "tissue",
]

def dec(x) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)

def read_obs_col(handle: h5py.File, key: str) -> np.ndarray:
    node = handle["obs"][key]
    if isinstance(node, h5py.Group) and {"codes", "categories"} <= set(node.keys()):
        codes = node["codes"][:]
        cats = np.array([dec(x) for x in node["categories"][:]], dtype=object)
        out = np.empty(len(codes), dtype=object)
        out[:] = None
        ok = codes >= 0
        out[ok] = cats[codes[ok]]
        return out
    return np.array([dec(x) for x in node[:]], dtype=object)

def make_runs(rows: np.ndarray, max_gap: int = 12) -> list[tuple[int, int, np.ndarray]]:
    if len(rows) == 0:
        return []
    rows = np.asarray(rows, dtype=np.int64)
    breaks = np.flatnonzero(np.diff(rows) > max_gap) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(rows)]
    return [(int(rows[s]), int(rows[e - 1]) + 1, rows[s:e]) for s, e in zip(starts, ends)]

def read_csr_block(xgrp: h5py.Group, row_start: int, row_end: int, n_genes: int) -> sparse.csr_matrix:
    indptr = xgrp["indptr"]
    ptr0 = int(indptr[row_start])
    ptr1 = int(indptr[row_end])
    local_indptr = indptr[row_start : row_end + 1].astype(np.int64) - ptr0
    indices = xgrp["indices"][ptr0:ptr1].astype(np.int32, copy=False)
    data = xgrp["data"][ptr0:ptr1].astype(np.float64, copy=False)
    return sparse.csr_matrix((data, indices, local_indptr), shape=(row_end - row_start, n_genes))

def load_obs_and_genes() -> tuple[pd.DataFrame, np.ndarray]:
    with h5py.File(MURAL_H5AD, "r") as f:
        obs = pd.DataFrame({c: read_obs_col(f, c) for c in OBS_COLS if c in f["obs"]})
        genes = np.array([dec(x) for x in f["var"]["_index"][:]], dtype=object)
    obs["row_index"] = np.arange(len(obs), dtype=np.int64)
    for col in OBS_COLS:
        if col not in obs.columns:
            obs[col] = np.nan
    return obs, genes

def prepare_obs(obs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_map = pd.read_csv(SAMPLE_MAP, sep="\t").drop_duplicates("sample_batch")
    keep_cols = [
        "sample_batch",
        "analysis_group_type",
        "analysis_label",
        "analysis_ref_group",
        "display_label",
        "panel",
        "tissue_group_curated",
        "disease",
    ]
    sample_map = sample_map[keep_cols].copy()
    obs = obs.merge(sample_map, on="sample_batch", how="inner", suffixes=("_obs", ""))

    effects = pd.read_csv(SPARC_EFFECTS, sep="\t")
    effects = effects[effects["celltype"].astype(str).eq(TARGET)].copy()
    effects = effects.sort_values("delta_pp", ascending=False).reset_index(drop=True)
    effects.to_csv(RES / "SPARC_pericyte_all_disease_tissue_matched_abundance_effects.tsv", sep="\t", index=False)

    # All disease contrasts with observed disease SPARC+ pericytes enter the DE
    # candidate pool; the downstream limma-voom script applies the
    # replicate/cell-count filters.
    contrast_ref = (
        effects[
            (effects["n_disease_cells_used"].fillna(0) > 0)
            & effects["contrast_disease_label"].notna()
            & effects["matched_ref_group"].notna()
        ][
            [
                "contrast_disease_label",
                "display_label",
                "panel",
                "matched_ref_group",
                "delta_pp",
                "welch_fdr_bh",
                "n_disease_donors_used",
                "n_healthy_donors_used",
                "n_disease_cells_used",
                "n_healthy_cells_used",
            ]
        ]
        .drop_duplicates("contrast_disease_label")
    )
    contrast_ref.to_csv(RES / "SPARC_pericyte_all_disease_DE_candidate_contrasts.tsv", sep="\t", index=False)
    contrasts = set(contrast_ref["contrast_disease_label"].astype(str))
    ref_groups = set(contrast_ref["matched_ref_group"].astype(str))

    obs = obs[obs["analysis_label"].notna()].copy()

    qc_cols = [
        c
        for c in [
            "celltype_level1",
            "celltype_level2",
            "celltype_level3",
            "celltype_level4",
            "celltype_joint",
            "Annotated",
        ]
        if c in obs.columns
    ]
    good = np.ones(len(obs), dtype=bool)
    for col in qc_cols:
        good &= ~obs[col].astype(str).isin(BAD_LABELS).to_numpy()
    obs = obs.loc[good].copy()

    disease_mask = (
        obs["analysis_group_type"].eq("Disease")
        & obs["analysis_label"].astype(str).isin(contrasts)
        & obs["celltype_level4"].astype(str).eq(TARGET)
    )
    healthy_mask = (
        obs["analysis_group_type"].eq("Healthy")
        & obs["analysis_label"].astype(str).isin(ref_groups)
        & obs["celltype_level3"].astype(str).eq(CONTROL_PARENT)
    )
    selected = obs[disease_mask | healthy_mask].copy()

    selected["replicate_id"] = selected["dataset_name"].astype(str) + "||" + selected["donor_id"].astype(str)
    selected["analysis_group_type_custom"] = selected["analysis_group_type"].astype(str)
    selected["analysis_label_custom"] = selected["analysis_label"].astype(str)
    selected["analysis_ref_group_custom"] = selected["analysis_ref_group"].astype(str)
    selected["matched_ref_group"] = selected["analysis_ref_group"].astype(str)
    selected["contrast_disease_label"] = np.where(
        selected["analysis_group_type"].eq("Disease"),
        selected["analysis_label"].astype(str),
        "",
    )
    selected["comparison_cell_source"] = np.where(
        selected["analysis_group_type"].eq("Disease"),
        TARGET,
        "matched healthy Pericyte parent",
    )
    return selected, contrast_ref

def aggregate_counts(selected: pd.DataFrame, genes: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    group_cols = [
        "replicate_id",
        "analysis_group_type_custom",
        "analysis_label_custom",
        "analysis_ref_group_custom",
        "comparison_cell_source",
    ]
    group_df = selected[group_cols].drop_duplicates().reset_index(drop=True)
    group_df["group_code"] = np.arange(len(group_df), dtype=np.int32)
    selected = selected.merge(group_df, on=group_cols, how="left")

    summaries = (
        selected.groupby(group_cols, observed=True)
        .agg(
            donor_id=("donor_id", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else "unknown"),
            dataset_name=("dataset_name", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else "unknown"),
            sample_sex=("sample_sex", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else "unknown"),
            sequencing_platform=("sequencing_platform", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else "unknown"),
            tissue=("tissue", lambda x: ";".join(sorted(set(x.dropna().astype(str))))),
            tissue_group_curated=("tissue_group_curated", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else "unknown"),
            matched_ref_group=("matched_ref_group", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else "unknown"),
            contrast_disease_label=("contrast_disease_label", lambda x: x.dropna().astype(str).value_counts().index[0] if len(x.dropna()) else ""),
            sample_batches=("sample_batch", lambda x: ";".join(sorted(set(x.dropna().astype(str))))),
            n_cells=("row_index", "size"),
        )
        .reset_index()
    )
    meta = group_df.merge(summaries, on=group_cols, how="left")
    meta["pseudobulk_id"] = (
        meta["replicate_id"].astype(str)
        + "||"
        + meta["comparison_cell_source"].astype(str).str.replace(r"[^A-Za-z0-9]+", "_", regex=True).str.strip("_")
        + "||"
        + meta["analysis_label_custom"].astype(str)
        + "||"
        + meta["analysis_ref_group_custom"].astype(str)
    )
    meta = meta.sort_values("group_code").reset_index(drop=True)
    if meta["pseudobulk_id"].duplicated().any():
        raise RuntimeError("Duplicated pseudobulk_id after aggregation")

    n_groups = meta.shape[0]
    n_genes = len(genes)
    acc = np.zeros((n_groups, n_genes), dtype=np.float64)

    row_to_group = selected[["row_index", "group_code"]].sort_values("row_index")
    rows = row_to_group["row_index"].to_numpy(dtype=np.int64)
    group_codes = row_to_group["group_code"].to_numpy(dtype=np.int32)
    row_group_lookup = dict(zip(rows.tolist(), group_codes.tolist()))

    with h5py.File(MURAL_H5AD, "r") as f:
        xgrp = f["layers"]["counts"]
        for start, end, run_rows in make_runs(rows):
            block = read_csr_block(xgrp, start, end, n_genes)
            offsets = run_rows - start
            sub = block[offsets, :]
            codes = np.array([row_group_lookup[int(r)] for r in run_rows], dtype=np.int32)
            selector = sparse.csr_matrix(
                (np.ones(len(codes), dtype=np.float64), (codes, np.arange(len(codes)))),
                shape=(n_groups, len(codes)),
            )
            acc += (selector @ sub).toarray()

    return meta, acc

def main() -> None:
    obs, genes = load_obs_and_genes()
    selected, contrast_ref = prepare_obs(obs)
    selected.to_csv(RES / "SPARC_pericyte_vs_healthy_pericyte_parent_selected_cells_metadata.tsv.gz", sep="\t", index=False, compression="gzip")
    selected_summary = (
        selected.groupby(
            [
                "analysis_group_type_custom",
                "analysis_label_custom",
                "analysis_ref_group_custom",
                "comparison_cell_source",
            ],
            observed=True,
        )
        .agg(n_cells=("row_index", "size"), n_replicates=("replicate_id", "nunique"))
        .reset_index()
    )
    selected_summary.to_csv(RES / "SPARC_pericyte_vs_healthy_pericyte_parent_selected_cells_summary.tsv", sep="\t", index=False)

    meta, counts = aggregate_counts(selected, genes)
    meta.to_csv(RES / "SPARC_pericyte_vs_healthy_pericyte_parent_pseudobulk.metadata.tsv", sep="\t", index=False)
    counts_df = pd.DataFrame(counts.T, index=genes, columns=meta["pseudobulk_id"])
    counts_df.index.name = "gene"
    counts_df.to_csv(
        RES / "SPARC_pericyte_vs_healthy_pericyte_parent_pseudobulk.counts.tsv.gz",
        sep="\t",
        compression="gzip",
    )
    print("Wrote:")
    print(RES / "SPARC_pericyte_vs_healthy_pericyte_parent_selected_cells_summary.tsv")
    print(RES / "SPARC_pericyte_vs_healthy_pericyte_parent_pseudobulk.metadata.tsv")
    print(RES / "SPARC_pericyte_vs_healthy_pericyte_parent_pseudobulk.counts.tsv.gz")
    print(selected_summary.to_string(index=False))

if __name__ == "__main__":
    main()
