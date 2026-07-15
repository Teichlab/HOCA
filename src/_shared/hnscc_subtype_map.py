"""Assign HNSCC cells to OSCC or OPSCC by dataset, and by sampled site where a dataset spans both.

Disease_level4 records HNSCC without an anatomical subtype, so the subtype comes from the
dataset of origin. GSE139324 sampled both oral cavity and oropharynx, so its cells are split
on the tissue field instead. Cells that match neither carry the label "HNSCC, unassigned".

`hnscc_subtype` assigns a single cell; `split_hnscc_composition` applies the same OSCC/OPSCC
assignment across the proportion and disease-association panels.
"""

from __future__ import annotations

import pandas as pd

OSCC_DATASETS = {"GSE247582", "HRA001006", "GSE172577", "GSE185965", "GSE280982"}
OPSCC_DATASETS = {"GSE163633", "GSE181919", "GarethThomas", "GSE173468", "GSE182227", "GSE286827"}

MIXED_SITE_DATASET = "GSE139324"
OPSCC_SITE_TERMS = ("base of tongue", "tonsil", "larynx")
OSCC_SITE_TERMS = ("buccal", "gingival", "floor of mouth", "mandible", "tongue")

UNASSIGNED = "HNSCC, unassigned"


def hnscc_subtype(dataset: str, tissue: str = "") -> str:
    """OSCC / OPSCC / UNASSIGNED for one HNSCC cell."""
    dataset = str(dataset).strip()
    if dataset in OSCC_DATASETS:
        return "OSCC"
    if dataset in OPSCC_DATASETS:
        return "OPSCC"
    if dataset == MIXED_SITE_DATASET:
        site = str(tissue).strip().lower()
        if any(term in site for term in OPSCC_SITE_TERMS):
            return "OPSCC"
        if any(term in site for term in OSCC_SITE_TERMS):
            return "OSCC"
    return UNASSIGNED


def split_hnscc_composition(labels: pd.Series, dataset: pd.Series) -> pd.Series:
    """OSCC / OPSCC for the proportion panels; HNSCC not assigned to a subtype becomes NA."""
    out = labels.astype("string").copy()
    hnscc = out.eq("HNSCC")
    out.loc[hnscc] = pd.NA
    out.loc[hnscc & dataset.isin(OSCC_DATASETS)] = "OSCC"
    out.loc[hnscc & dataset.isin(OPSCC_DATASETS)] = "OPSCC"

    n_unassigned = int((hnscc & out.isna()).sum())
    if n_unassigned:
        by_dataset = dataset.loc[hnscc & out.isna()].value_counts().to_dict()
        print(f"{n_unassigned} HNSCC cells not assigned to a subtype: {by_dataset}")
    return out
