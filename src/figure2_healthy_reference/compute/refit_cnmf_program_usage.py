#!/usr/bin/env python3

"""Refit cNMF usages on the epithelial/Merkel object and pick the Merkel program.

Usages are refit from the consensus spectra with a multiplicative-update solver,
kept in both raw and per-cell fraction form, summarized per cell type, and the
Merkel-specific program is selected from the resulting QC table.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(f"{HOCA_DATA}")
OUTDIR = ROOT / "merkel_all_gene_ranked_factor"
TABLEDIR = OUTDIR / "results"
CNMF = OUTDIR / "official_cnmf/epi_merkel_cnmf"
NAME = "epi_merkel_cnmf"
META = OUTDIR / "inputs/clean_epi_balanced_metadata.csv.gz"
K = 12
DT = "0_5"
MERKEL_MARKERS = {
    "KRT20", "CHGA", "SCG3", "PCSK2", "PCSK1N", "SYN2", "NPY", "SNAP25", "ISL1",
    "SCGN", "DACH1", "DACH2", "VIP", "NELL1", "BEST3", "CCER2",
}


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", index_col=0)

def program_index(df: pd.DataFrame, k: int) -> pd.DataFrame:
    out = df.copy()
    out.index = [f"K{k}_P{i:02d}" for i in range(1, out.shape[0] + 1)]
    out.columns = out.columns.astype(str)
    return out

def refit_usage_mu(
    x: sp.csr_matrix,
    spectra: pd.DataFrame,
    cells: pd.Index,
    genes: pd.Index,
    n_iter: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = genes.intersection(spectra.columns.astype(str))
    if common.empty:
        raise ValueError("No overlapping genes between normalized matrix and spectra.")
    gene_pos = genes.get_indexer(common)
    x_use = x[:, gene_pos].astype(float).tocsr()
    w = np.clip(spectra.loc[:, common].to_numpy(dtype=float), 1e-12, None)

    rng = np.random.default_rng(0)
    h = rng.random((x_use.shape[0], w.shape[0])) + 1e-4
    ww = w @ w.T
    numerator = x_use @ w.T
    eps = 1e-9
    for _ in range(n_iter):
        h *= numerator / (h @ ww + eps)
        h = np.clip(h, eps, None)

    raw = pd.DataFrame(h, index=cells, columns=spectra.index)
    frac = raw.div(raw.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return raw, frac

def summarize_usage(meta: pd.DataFrame, usage: pd.DataFrame) -> pd.DataFrame:
    common = meta.index.intersection(usage.index)
    celltype = meta.loc[common, "celltype_state"].astype(str)
    rows = []
    for program in usage.columns:
        vals = usage.loc[common, program]
        for label in celltype.unique():
            mask = celltype.eq(label).to_numpy()
            rows.append(
                {
                    "program": program,
                    "celltype": label,
                    "n_cells": int(mask.sum()),
                    "mean_usage_fraction": float(vals.iloc[mask].mean()),
                    "median_usage_fraction": float(vals.iloc[mask].median()),
                }
            )
    return pd.DataFrame(rows)

def select_merkel_program(spectra_score: pd.DataFrame, usage_summary: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    records = []
    for program in spectra_score.index:
        top50 = set(spectra_score.loc[program].sort_values(ascending=False).head(50).index.astype(str))
        marker_overlap = sorted(top50 & MERKEL_MARKERS)
        sub = usage_summary[usage_summary["program"].eq(program)].set_index("celltype")
        merkel_mean = float(sub.loc["Merkel cell", "mean_usage_fraction"]) if "Merkel cell" in sub.index else np.nan
        rest = sub.drop(index="Merkel cell", errors="ignore")
        max_rest = float(rest["mean_usage_fraction"].max()) if not rest.empty else np.nan
        ciliated = float(sub.loc["Ciliated cell", "mean_usage_fraction"]) if "Ciliated cell" in sub.index else np.nan
        records.append(
            {
                "program": program,
                "merkel_mean_usage_fraction": merkel_mean,
                "max_other_mean_usage_fraction": max_rest,
                "diff_merkel_vs_max_other": merkel_mean - max_rest,
                "fold_merkel_vs_max_other": (merkel_mean + 1e-6) / (max_rest + 1e-6),
                "ciliated_mean_usage_fraction": ciliated,
                "passes_merkel_specificity": bool(
                    np.isfinite(merkel_mean)
                    and np.isfinite(max_rest)
                    and merkel_mean > max_rest
                    and len(marker_overlap) >= 1
                ),
                "top50_merkel_marker_overlap_n": len(marker_overlap),
                "top50_merkel_marker_overlap": ", ".join(marker_overlap),
                "top20_genes": ", ".join(spectra_score.loc[program].sort_values(ascending=False).head(20).index.astype(str)),
            }
        )
    df = pd.DataFrame(records).sort_values(
        ["passes_merkel_specificity", "diff_merkel_vs_max_other", "top50_merkel_marker_overlap_n", "merkel_mean_usage_fraction"],
        ascending=False,
    )
    if not bool(df.iloc[0]["passes_merkel_specificity"]):
        raise RuntimeError(
            "No Merkel-specific program passed QC. Top candidate was "
            f"{df.iloc[0]['program']} with diff_merkel_vs_max_other={df.iloc[0]['diff_merkel_vs_max_other']:.3g}."
        )
    selected = str(df.iloc[0]["program"])
    return selected, df

def main() -> None:
    for d in [TABLEDIR, TABLEDIR / "refit_usages"]:
        d.mkdir(parents=True, exist_ok=True)

    norm = ad.read_h5ad(CNMF / f"cnmf_tmp/{NAME}.norm_counts.h5ad")
    x_norm = norm.X.tocsr() if sp.issparse(norm.X) else sp.csr_matrix(norm.X)
    norm_genes = pd.Index(norm.var_names.astype(str))
    norm_cells = pd.Index(norm.obs_names.astype(str))
    spectra = program_index(read_table(CNMF / f"{NAME}.spectra.k_{K}.dt_{DT}.consensus.txt"), K)
    spectra_score = program_index(read_table(CNMF / f"{NAME}.gene_spectra_score.k_{K}.dt_{DT}.txt"), K)

    raw_usage, frac_usage = refit_usage_mu(x_norm, spectra, norm_cells, norm_genes)
    raw_usage.to_csv(TABLEDIR / "refit_usages/K12_refit_usage_raw.tsv.gz", sep="\t", compression="gzip")
    frac_usage.to_csv(TABLEDIR / "refit_usages/K12_refit_usage_fraction.tsv.gz", sep="\t", compression="gzip")

    meta = pd.read_csv(META, index_col=0)
    usage_summary = summarize_usage(meta, frac_usage)
    usage_summary.to_csv(TABLEDIR / "K12_refit_usage_summary_by_celltype.tsv", sep="\t", index=False)

    selected_program, selection_table = select_merkel_program(spectra_score, usage_summary)
    selection_table.to_csv(TABLEDIR / "Merkel_program_selection_qc.tsv", sep="\t", index=False)

    selected_usage = usage_summary[usage_summary["program"].eq(selected_program)].sort_values(
        "mean_usage_fraction", ascending=False
    )
    print(f"[selected_program] {selected_program}", flush=True)
    print(selected_usage.to_string(index=False), flush=True)
    print(f"[done] outputs under {OUTDIR}", flush=True)


if __name__ == "__main__":
    main()
