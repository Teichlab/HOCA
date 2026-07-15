#!/usr/bin/env python3

"""Cell-specific targetability scores for the mechanism-approved ChEMBL drugs.

Each drug is scored across the curated target cell states, and a per-drug
specificity score is derived from how concentrated that signal is in a single
state. The two score tables feed the Fig. 4j drug panel and the Fig. 4k
category Sankey.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(f"{HOCA_DATA}/disease_abundance/drug2cell")
TIER = "mechanism_approved_maxphase4"
TIER_ROOT = ROOT / TIER
RESULTS = TIER_ROOT / "results"
CELL_ORDER = [
    "MHC-II+ basal epi",
    "FSCN1+ activated basal",
    "CXCL6+ fib",
    "CTHRC1+ myofib",
    "CXCL9+ macrophage",
    "EM cytotoxic CD8 T",
    "Exhausted CD8 T",
    "CXCL13+ Tph",
    "γδ T",
    "SPARC+ pericyte",
    "IL6+ venous endo",
]
AXIS_ORDER = [
    "PDGFR/FGFR/VEGFR",
    "EGFR/ERBB blockade",
    "JAK-STAT",
    "checkpoint blockade",
    "cytokine blockade",
    "chemokine/CXCR axis",
    "CSF1R/SRC/ABL kinase",
    "glucocorticoid receptor",
    "mTOR/calcineurin axis",
    "HIF/oxygen-sensing",
    "GPCR/neurovascular",
    "ion channel/transporter",
    "metabolic enzymes",
    "coagulation/complement",
    "cytotoxic/proliferation",
    "ECM/adhesion",
]


def genes(x: object) -> set[str]:
    return {g.strip() for g in str(x).split(",") if g.strip() and g.strip().lower() != "nan"}

def starts_any(gene: str, prefixes: tuple[str, ...]) -> bool:
    return gene.startswith(prefixes)

def selected_axis(drug_class: str, targets: object) -> str | None:
    g = genes(targets)
    if g & {"PDGFRA", "PDGFRB", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "FLT1", "FLT4", "KDR", "VEGFA", "ANGPT2", "PGF"}:
        return "PDGFR/FGFR/VEGFR"
    if g & {"EGFR", "ERBB2", "ERBB3", "ERBB4"}:
        return "EGFR/ERBB blockade"
    if g & {"JAK1", "JAK2", "JAK3", "TYK2"}:
        return "JAK-STAT"
    if g & {"PDCD1", "CD274", "PDCD1LG2", "CTLA4", "LAG3", "TIGIT"}:
        return "checkpoint blockade"
    if g & {"TNF", "IL6R", "IL6", "IL17A", "IL17F", "IL23A", "IL12B", "IL4R", "IL5"}:
        return "cytokine blockade"
    if g & {"CXCR4", "CCR5", "CCR4", "CCR2", "CXCR3"}:
        return "chemokine/CXCR axis"
    if g & {"CSF1R", "ABL1", "SRC", "HCK", "LYN"}:
        return "CSF1R/SRC/ABL kinase"
    if g & {"NR3C1"}:
        return "glucocorticoid receptor"
    if g & {"PPIA", "PPIB", "FKBP1A", "FKBP1B", "MTOR"}:
        return "mTOR/calcineurin axis"
    if g & {"EPAS1", "HIF1A", "EGLN1", "EGLN2", "EGLN3", "VHL"}:
        return "HIF/oxygen-sensing"
    if any(starts_any(x, ("ADRA", "ADRB", "DRD", "HTR", "CHRM", "OPR", "HRH", "SSTR", "CNR", "GABR", "GRM", "PTGER", "PTGDR", "F2R", "BDKRB", "TACR", "NTSR", "NPY", "AVPR", "OXTR")) for x in g) or g & {"PDE5A", "PDE3A", "EDNRA", "EDNRB", "AGTR1", "AGTR2", "ROCK1", "ROCK2", "CALCRL", "RAMP1"}:
        return "GPCR/neurovascular"
    if any(starts_any(x, ("SCN", "KCN", "CACNA", "CLCN", "HCN", "TRP", "SLC", "ABC", "ATP1", "ATP2")) for x in g) or g & {"CFTR"}:
        return "ion channel/transporter"
    if any(starts_any(x, ("CYP", "UGT", "GST", "NAT", "MAO", "COMT", "PDE", "PTGS", "ALOX", "CA", "HDAC", "HMG", "DHFR", "TYMS", "DPP", "ACE", "REN", "NOS", "XDH", "GBA", "GAA", "GALT")) for x in g):
        return "metabolic enzymes"
    if g & {"TFPI", "A2M", "SERPING1", "C1S", "C1R", "C5", "F2", "F7", "F9", "F10", "F11", "PLG", "PROC", "PROS1"}:
        return "coagulation/complement"
    if g & {"TOP1", "TOP2A", "TOP2B", "TUBB", "TUBA1A", "EEF2", "RRM1", "RRM2", "POLA1", "POLB", "POLG", "HSPA5", "HSP90AA1"}:
        return "cytotoxic/proliferation"
    if any(starts_any(x, ("ITGA", "ITGB", "COL", "LAMA", "LAMB", "LAMC")) for x in g) or g & {"FN1", "VCAM1", "ICAM1", "SELP", "SELE"}:
        return "ECM/adhesion"
    return None

def score_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    score = pd.read_csv(RESULTS / "chembl_drug2cell_celltype_scores.tsv", sep="\t", low_memory=False)
    score = score[score["celltype_level4"].isin(CELL_ORDER)].copy()
    for c in ["drug_score_z_across_focus_states", "mean_score", "mean_target_fraction", "max_target_fraction"]:
        score[c] = pd.to_numeric(score[c], errors="coerce")
    score["drug_cell_score"] = (
        score["drug_score_z_across_focus_states"].clip(lower=0)
        * np.log1p(score["mean_score"].clip(lower=0))
        * (0.25 + score["mean_target_fraction"].fillna(0).clip(0, 1))
        * (0.25 + score["max_target_fraction"].fillna(0).clip(0, 1))
    )
    score = score[(score["drug_cell_score"] > 0) & (score["max_target_fraction"].fillna(0) >= 0.01)].copy()
    score["selected_axis"] = [selected_axis(c, t) for c, t in zip(score["drug_class"], score["targets"])]
    score = score[score["selected_axis"].isin(AXIS_ORDER)].copy()
    per_drug = (
        score.groupby(["molecule_chembl_id", "drug", "selected_axis"], observed=True)
        .agg(
            total_score=("drug_cell_score", "sum"),
            top_score=("drug_cell_score", "max"),
            n_positive_cells=("celltype_level4", "nunique"),
            targets=("targets", "first"),
            drug_class=("drug_class", "first"),
        )
        .reset_index()
    )
    top = (
        score.sort_values(["molecule_chembl_id", "drug", "drug_cell_score"], ascending=[True, True, False])
        .groupby(["molecule_chembl_id", "drug"], observed=True)
        .head(2)
        .copy()
    )
    top["cell_rank"] = top.groupby(["molecule_chembl_id", "drug"], observed=True)["drug_cell_score"].rank(ascending=False, method="first")
    first = top[top["cell_rank"].eq(1)][["molecule_chembl_id", "drug", "celltype_level4", "drug_cell_score"]].rename(
        columns={"celltype_level4": "top_cell", "drug_cell_score": "top_cell_score"}
    )
    second = top[top["cell_rank"].eq(2)][["molecule_chembl_id", "drug", "drug_cell_score"]].rename(
        columns={"drug_cell_score": "second_cell_score"}
    )
    per_drug = per_drug.merge(first, on=["molecule_chembl_id", "drug"], how="left").merge(
        second, on=["molecule_chembl_id", "drug"], how="left"
    )
    per_drug["second_cell_score"] = per_drug["second_cell_score"].fillna(0)
    per_drug["specificity_fraction"] = per_drug["top_cell_score"] / per_drug["total_score"].replace(0, np.nan)
    per_drug["specificity_margin"] = per_drug["top_cell_score"] - per_drug["second_cell_score"]
    per_drug["cell_specific_priority"] = per_drug["top_cell_score"] * per_drug["specificity_fraction"].fillna(0)
    score = score.merge(
        per_drug[
            [
                "molecule_chembl_id",
                "drug",
                "top_cell",
                "top_cell_score",
                "second_cell_score",
                "specificity_fraction",
                "specificity_margin",
                "cell_specific_priority",
            ]
        ],
        on=["molecule_chembl_id", "drug"],
        how="left",
    )
    score.to_csv(RESULTS / "Drug2Cell_cell_specific_drug_cell_scores.tsv", sep="\t", index=False)
    per_drug.to_csv(RESULTS / "Drug2Cell_cell_specific_per_drug_scores.tsv", sep="\t", index=False)
    return score, per_drug


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    score_table()


if __name__ == "__main__":
    main()
