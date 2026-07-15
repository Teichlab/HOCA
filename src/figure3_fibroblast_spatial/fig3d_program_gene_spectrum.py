#!/usr/bin/env python

"""Refit the TNFRSF11B+ C1 NMF program across all detected genes.

The discovery run stays fixed; this is a post-hoc refit that ranks genes within the
factor on a gene-spectra score refitted over all detected genes rather than over the
HVG panel alone:

1. Load the saved consensus spectra.
2. Refit cell usages for the original balanced cells with those spectra fixed.
3. Refit spectra across all detected genes using the fixed usage matrix.
4. Compute a cNMF-like gene_spectra_score by regressing usage on per-gene
   Z-scored CP10K expression.
5. Rank all detected genes by the TNFRSF11B+ C1 gene_spectra_score.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy import sparse
from sklearn.decomposition import non_negative_factorization
from sklearn.utils.extmath import safe_sparse_dot

PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen"
)
RECAP_SCRIPT = Path(__file__).resolve().parent / "compute" / "run_consensus_nmf.py"
OUT_DIR = PROJECT / "Healthy_clean_all_fibroblast_CD_NMF"
TABLES = OUT_DIR / "tables"
FIGURES = OUT_DIR / "figures"
FIG3_DIR = Path(f"{HOCA_DATA}/fibroblast_analysis/Figure3_fibroblast_panels")
FIG3_MAIN = FIG3_DIR / "main_program"
FIG3_TABLES = FIG3_DIR / "source_tables"

CONFIG_NAME = "healthy_clean_allfib_fro"
TARGET_STATE = "TNFRSF11B+ fib"
N_HVGS = 7500
MAX_CELLS_PER_STATE = 1000
RIDGE = 1e-6

CONSENSUS_SUMMARY = TABLES / "TNFRSF11B_C1_recomputed_consensus_summary.csv"
CONSENSUS_SPECTRA = TABLES / "TNFRSF11B_C1_recomputed_consensus_full_spectra.csv.gz"
SPECTRUM_MANIFEST = TABLES / "TNFRSF11B_C1_recomputed_spectrum_export_manifest.json"
SAVED_HVG_ORDER = TABLES / "TNFRSF11B_C1_recomputed_gene_order.csv"

# Genes labelled on the ranked-factor plot.
PLOT_LABEL_GENES = [
    "IGFBP2",
    "APCDD1",
    "TNFRSF11B",
    "WNT5A",
    "DKK3",
    "NOTUM",
    "FRZB",
    "BMP4",
    "SFRP2",
]

HIGHLIGHT_COLOR = "#B64A3A"
LEADER_LINE_COLOR = "#B64A3A"
BACKGROUND_POINT_COLOR = "#D2D2D2"
ZERO_LINE_COLOR = "#8E8E8E"

def load_recap_module():
    spec = importlib.util.spec_from_file_location("all_gene_refit_recap", RECAP_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {RECAP_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["all_gene_refit_recap"] = module
    spec.loader.exec_module(module)
    return module

def configure_recap(recap) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    FIG3_MAIN.mkdir(parents=True, exist_ok=True)
    FIG3_TABLES.mkdir(parents=True, exist_ok=True)
    recap.OUT = OUT_DIR
    recap.TABLES = TABLES
    recap.FIGURES = FIGURES
    recap.NMF.OUT = OUT_DIR
    recap.NMF.TABLES = TABLES
    recap.NMF.FIGURES = FIGURES
    recap.NMF.CLUSTER_KEY = recap.FINAL_CLUSTER_KEY
    recap.NMF.TARGET_STATE = TARGET_STATE
    recap.NMF.PREFERRED_CLUSTER_ORDER = recap.PREFERRED_ORDER

def target_consensus_cluster() -> int:
    manifest = json.loads(SPECTRUM_MANIFEST.read_text())
    return int(manifest["recomputed_target_consensus_cluster"])

def load_fixed_consensus_spectra(hvg_genes: np.ndarray) -> tuple[np.ndarray, list[int]]:
    target_cluster = target_consensus_cluster()
    summary = pd.read_csv(CONSENSUS_SUMMARY)
    keep_clusters = (
        summary.loc[summary["n_member_components"].ge(2), "recomputed_consensus_cluster"]
        .astype(int)
        .sort_values()
        .tolist()
    )
    if target_cluster not in keep_clusters:
        raise RuntimeError(f"Target consensus cluster {target_cluster} was not retained.")

    spectra = pd.read_csv(CONSENSUS_SPECTRA)
    spectra = spectra.loc[spectra["recomputed_consensus_cluster"].astype(int).isin(keep_clusters)].copy()
    pivot = spectra.pivot(
        index="recomputed_consensus_cluster",
        columns="hvg_index",
        values="mean_l2_normalized_spectrum_weight",
    ).reindex(index=keep_clusters, columns=np.arange(hvg_genes.size))
    if pivot.isna().any().any():
        raise RuntimeError("Consensus spectra are not complete after pivoting.")

    gene_check = (
        spectra.drop_duplicates("hvg_index")
        .sort_values("hvg_index")["gene"]
        .astype(str)
        .to_numpy()
    )
    if not np.array_equal(gene_check, hvg_genes.astype(str)):
        raise RuntimeError("Saved consensus spectra HVG order does not match recomputed HVG order.")

    h_matrix = pivot.to_numpy(dtype=np.float32)
    return h_matrix, keep_clusters

def refit_usage_on_hvgs(x_hvg: np.ndarray, h_matrix: np.ndarray) -> tuple[np.ndarray, int]:
    # With update_H=False, sklearn solves W for the fixed H spectra.
    w, _, n_iter = non_negative_factorization(
        x_hvg,
        H=h_matrix,
        W=None,
        n_components=h_matrix.shape[0],
        init="custom",
        update_H=False,
        solver="cd",
        beta_loss="frobenius",
        tol=1e-4,
        max_iter=600,
        random_state=31,
        verbose=0,
    )
    return w.astype(np.float32), int(n_iter)

def load_saved_hvg_indices(genes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    saved = pd.read_csv(SAVED_HVG_ORDER).sort_values("hvg_index")
    hvg_genes = saved["gene"].astype(str).to_numpy()
    gene_to_idx = {gene: idx for idx, gene in enumerate(genes.astype(str))}
    missing = [gene for gene in hvg_genes if gene not in gene_to_idx]
    if missing:
        raise RuntimeError(f"Saved HVG genes missing from AnnData var_names: {missing[:10]}")
    hvg_idx = np.array([gene_to_idx[gene] for gene in hvg_genes], dtype=np.int64)
    return hvg_idx, hvg_genes

def refit_all_gene_spectra(
    w: np.ndarray,
    x_all: sparse.csr_matrix,
    genes_all: np.ndarray,
    target_component_index: int,
) -> pd.DataFrame:
    # Fast fixed-W least-squares refit for a TPM/CP10K-like non-negative
    # spectrum: H = (W'W + ridge I)^-1 W'X. Negative coefficients are clipped
    # to keep an NMF-like spectra_tpm estimate.
    wt_w = w.T @ w
    wt_w.flat[:: wt_w.shape[0] + 1] += RIDGE
    wt_x = safe_sparse_dot(w.T, x_all, dense_output=True)
    coef = np.linalg.solve(wt_w.astype(np.float64), wt_x.astype(np.float64)).astype(np.float32)
    target_unclipped = coef[target_component_index].astype(np.float32)
    target_weight = np.maximum(target_unclipped, 0.0).astype(np.float32)

    # cNMF-like gene_spectra_score:
    # official cNMF regresses usages against Z-scored TPM expression. Compute
    # W'Z without materializing a dense cells x genes matrix.
    gene_mean = np.asarray(x_all.mean(axis=0)).ravel().astype(np.float32)
    gene_mean_sq = np.asarray(x_all.power(2).mean(axis=0)).ravel().astype(np.float32)
    gene_std = np.sqrt(np.maximum(gene_mean_sq - gene_mean**2, 0.0)).astype(np.float32)
    valid_std = gene_std > 1e-8
    wt_x_z = wt_x.astype(np.float64)
    wt_sum = w.sum(axis=0).astype(np.float64)[:, None]
    wt_x_z[:, valid_std] = (wt_x_z[:, valid_std] - wt_sum * gene_mean[None, valid_std]) / gene_std[None, valid_std]
    wt_x_z[:, ~valid_std] = 0.0
    score_coef = np.linalg.solve(wt_w.astype(np.float64), wt_x_z).astype(np.float32)
    target_score = score_coef[target_component_index].astype(np.float32)

    out = pd.DataFrame(
        {
            "gene": genes_all.astype(str),
            "target_refit_cp10k_spectrum_weight_unclipped": target_unclipped,
            "target_refit_cp10k_spectrum_weight": target_weight,
            "target_gene_spectra_score": target_score,
            "gene_cp10k_mean": gene_mean,
            "gene_cp10k_std": gene_std,
        }
    )
    out = out.sort_values("target_gene_spectra_score", ascending=False).reset_index(drop=True)
    out["rank_by_gene_spectra_score"] = np.arange(1, out.shape[0] + 1)
    out["rank_by_cp10k_spectrum_weight"] = (
        out["target_refit_cp10k_spectrum_weight"].rank(method="first", ascending=False).astype(int)
    )
    return out

def comma_tick(x: float, _pos: int) -> str:
    return f"{int(x):,}"

def spread_label_y(values: np.ndarray, min_gap: float) -> np.ndarray:
    ys = values.astype(float).copy()
    for i in range(1, ys.size):
        if ys[i] > ys[i - 1] - min_gap:
            ys[i] = ys[i - 1] - min_gap
    return ys

def plot_ranked_factor(spectrum: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 8,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.9,
            "axes.spines.top": True,
            "axes.spines.right": True,
        }
    )
    score_col = "target_gene_spectra_score"
    fig, ax = plt.subplots(figsize=(3.8, 3.8))
    ax.axhline(0, color=ZERO_LINE_COLOR, lw=0.55, zorder=0)
    ax.scatter(
        spectrum["rank_by_gene_spectra_score"],
        spectrum[score_col],
        s=6.5,
        color=BACKGROUND_POINT_COLOR,
        edgecolor="none",
        rasterized=True,
        zorder=1,
    )

    labels = spectrum.loc[spectrum["gene"].isin(PLOT_LABEL_GENES)].copy()
    labels["display_order"] = labels["gene"].map({g: i for i, g in enumerate(PLOT_LABEL_GENES)})
    labels = labels.sort_values("display_order")
    ax.scatter(
        labels["rank_by_gene_spectra_score"],
        labels[score_col],
        s=22,
        color=HIGHLIGHT_COLOR,
        edgecolor=HIGHLIGHT_COLOR,
        linewidth=0.2,
        zorder=3,
    )

    plot_order = labels.sort_values(score_col, ascending=False).copy()
    y_range = float(spectrum[score_col].max() - spectrum[score_col].min())
    text_y = spread_label_y(plot_order[score_col].to_numpy(), min_gap=0.055 * y_range)
    x_text = max(900, int(0.045 * spectrum.shape[0]))
    for (_, row), y_text in zip(plot_order.iterrows(), text_y):
        ax.annotate(
            row["gene"],
            xy=(row["rank_by_gene_spectra_score"], row[score_col]),
            xytext=(x_text, y_text),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=8.3,
            fontstyle="italic",
            color="#111111",
            arrowprops=dict(
                arrowstyle="-",
                color=LEADER_LINE_COLOR,
                lw=0.55,
                shrinkA=2,
                shrinkB=2,
                connectionstyle="arc3,rad=0",
            ),
            zorder=4,
        )

    n_genes = spectrum.shape[0]
    xticks = [0, 10000, 20000, 30000]
    ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(FuncFormatter(comma_tick))
    ax.set_xlim(-0.02 * n_genes, n_genes + 0.02 * n_genes)
    ax.set_ylim(spectrum[score_col].min() * 1.45, spectrum[score_col].max() * 1.08)
    ax.set_xlabel("Ranked genes in factor", labelpad=6)
    ax.set_ylabel("cNMF C1 gene spectra score", labelpad=6)
    ax.tick_params(axis="x", labelrotation=45, length=3.5, width=0.8, pad=1)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    ax.tick_params(axis="y", length=3.5, width=0.8)
    ax.grid(False)
    fig.tight_layout(pad=0.55)

    for folder in [FIGURES, FIG3_MAIN]:
        for ext in ["pdf", "png"]:
            fig.savefig(
                folder / f"TNFRSF11B_C1_all_detected_refit_ranked_factor.{ext}",
                dpi=300 if ext == "png" else None,
                bbox_inches="tight",
            )
    plt.close(fig)

def main() -> None:
    recap = load_recap_module()
    configure_recap(recap)

    print("Loading healthy mesenchyme/fibroblast reference...", flush=True)
    obs, genes, counts, log_norm = recap.load_healthy_mesenchyme()
    nmf = recap.NMF

    print("Reconstructing the saved gene order and balanced cells...", flush=True)
    # The HVG set is deterministic, but exact order can drift between numpy/pandas
    # versions when dispersion ties occur. Use the saved order from the original
    # run to keep spectra and expression columns exactly aligned.
    hvg_idx, hvg_genes = load_saved_hvg_indices(genes)
    cell_idx = nmf.balanced_cell_indices(obs, MAX_CELLS_PER_STATE, nmf.RANDOM_SEED + N_HVGS)
    x_hvg = log_norm[cell_idx][:, hvg_idx].toarray().astype(np.float32)

    print("Loading fixed consensus spectra...", flush=True)
    h_matrix, keep_clusters = load_fixed_consensus_spectra(hvg_genes)
    target_component_index = keep_clusters.index(target_consensus_cluster())
    print(f"Using {len(keep_clusters)} consensus components.", flush=True)

    print("Refitting cell usages with consensus spectra fixed...", flush=True)
    w, n_iter = refit_usage_on_hvgs(x_hvg, h_matrix)
    usage = w[:, target_component_index]
    labels = obs.iloc[cell_idx][recap.FINAL_CLUSTER_KEY].astype(str).to_numpy()
    usage_summary = (
        pd.DataFrame({"state": labels, "C1_refit_usage": usage})
        .groupby("state")
        .agg(n_cells=("C1_refit_usage", "size"), mean_usage=("C1_refit_usage", "mean"))
        .reset_index()
        .sort_values("mean_usage", ascending=False)
    )

    detected_mask = np.asarray((counts > 0).sum(axis=0)).ravel() > 0
    detected_idx = np.flatnonzero(detected_mask)
    detected_genes = genes[detected_idx].astype(str)
    counts_sel = counts[cell_idx][:, detected_idx].tocsr().astype(np.float32)
    totals = np.asarray(counts[cell_idx].sum(axis=1)).ravel().astype(np.float32)
    totals[totals <= 0] = 1.0
    x_all = counts_sel.multiply((1.0e4 / totals)[:, None]).tocsr().astype(np.float32)

    print(f"Refitting spectra/scores across {detected_genes.size} detected genes...", flush=True)
    all_gene = refit_all_gene_spectra(w, x_all, detected_genes, target_component_index)
    all_gene.to_csv(TABLES / "TNFRSF11B_C1_all_detected_refit_ranked_spectrum.csv.gz", index=False, compression="gzip")
    all_gene.to_csv(FIG3_TABLES / "TNFRSF11B_C1_all_detected_refit_ranked_spectrum.csv.gz", index=False, compression="gzip")

    print("Plotting all-detected-gene ranked factor...", flush=True)
    plot_ranked_factor(all_gene)

    usage_summary.to_csv(TABLES / "TNFRSF11B_C1_all_detected_refit_usage_by_state.csv", index=False)
    usage_summary.to_csv(FIG3_TABLES / "TNFRSF11B_C1_all_detected_refit_usage_by_state.csv", index=False)

    manifest = {
        "purpose": "All-detected-gene refit for TNFRSF11B+ C1 ranked factor plot",
        "input_h5ad": str(recap.H5AD),
        "config_name": CONFIG_NAME,
        "program_discovery": {
            "target_consensus_cluster": target_consensus_cluster(),
        },
        "all_gene_refit": {
            "n_balanced_cells": int(cell_idx.size),
            "n_fixed_consensus_components": int(len(keep_clusters)),
            "fixed_consensus_clusters": [int(x) for x in keep_clusters],
            "target_component_index": int(target_component_index),
            "usage_refit_n_iter": int(n_iter),
            "n_detected_genes": int(detected_genes.size),
            "expression_matrix": "CP10K for original balanced cells",
            "spectrum_refit": "least-squares H=(W'W+ridgeI)^-1 W'X with negative coefficients clipped to zero",
            "gene_spectra_score": "least-squares coefficient from usages to per-gene Z-scored CP10K expression, matching cNMF gene_spectra_score logic",
            "ridge": RIDGE,
        },
    }
    with (TABLES / "TNFRSF11B_C1_all_detected_refit_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)
    with (FIG3_TABLES / "TNFRSF11B_C1_all_detected_refit_manifest.json").open("w") as handle:
        json.dump(manifest, handle, indent=2)

    print("Saved:")
    print(TABLES / "TNFRSF11B_C1_all_detected_refit_ranked_spectrum.csv.gz")
    print(FIG3_MAIN / "TNFRSF11B_C1_all_detected_refit_ranked_factor.pdf")
    print(FIG3_MAIN / "TNFRSF11B_C1_all_detected_refit_ranked_factor.png")
    print(FIG3_TABLES / "TNFRSF11B_C1_all_detected_refit_manifest.json")
    print("\nTop states by refitted C1 usage:")
    print(usage_summary.head(8).to_string(index=False))

if __name__ == "__main__":
    main()
