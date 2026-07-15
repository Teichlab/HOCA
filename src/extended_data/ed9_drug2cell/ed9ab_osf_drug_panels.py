#!/usr/bin/env python3

"""OSF nintedanib prioritization figures."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(f"{HOCA_DATA}/disease_abundance/drug2cell/drug2cell_OSF")
ANALYSIS_ROOT = Path(f"{HOCA_DATA}/disease_abundance")
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
LOGS = ROOT / "logs"
HOCA_ROOT = Path(f"{HOCA_DATA}")
SAMPLE_MAP = ANALYSIS_ROOT / "contrast_design/all_disease_tissue_matched_sample_map.tsv"
FOCUS_DISEASE_ORDER = [
    "OSCC",
    "OPSCC",
    "OSF",
    "OLP",
    "Chronic sialadenitis",
    "Sjogren",
    "Sicca",
    "Periapical periodontitis",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
]
FOCUS_PANELS = {"Oral mucosa", "Periodontal", "Oropharyngeal"}
EXCLUDED_CONTRAST_LABELS = {"OPSCC_tonsil_lymphoid"}

CELL_COLORS = {
    "FSCN1+ activated basal": "#8C6D31",
    "MHC-II+ basal epi": "#E7BA52",
    "CTHRC1+ myofib": "#393B79",
    "CXCL6+ fib": "#9C9EDE",
    "CXCL9+ macrophage": "#8C564B",
    "EM cytotoxic CD8 T": "#637939",
    "Exhausted CD8 T": "#B5CF6B",
    "CXCL13+ Tph": "#8CA252",
    "SPARC+ pericyte": "#7B4173",
    "IL6+ venous endo": "#A55194",
    "Universal fib": "#1B9E77",
    "ILC": "#78A641",
    "CD36+ capillary endo": "#18A6A6",
    "Resting Treg": "#6BAED6",
    "Pre-capillary endo": "#4E79A7",
    "THY1+ venous endo": "#C05AA0",
}
CELL_DISPLAY = {
    "FSCN1+ activated basal": "FSCN1+ act. basal",
    "CTHRC1+ myofib": "CTHRC1+ myofib",
    "CXCL6+ fib": "CXCL6+ fib",
    "SPARC+ pericyte": "SPARC+ pericyte",
    "IL6+ venous endo": "IL6+ ven. endo",
    "Universal fib": "Universal fib",
    "EM cytotoxic CD8 T": "EM cytotoxic CD8",
    "CD36+ capillary endo": "CD36+ cap. endo",
    "Pre-capillary endo": "Pre-cap. endo",
    "THY1+ venous endo": "THY1+ ven. endo",
}
TARGET_ORDER = ["PDGFRA", "PDGFRB", "FGFR1", "FGFR2", "FGFR3", "FGFR4", "FLT1", "KDR", "FLT4"]
TARGET_AXIS = {
    "PDGFRA": "PDGFR",
    "PDGFRB": "PDGFR",
    "FGFR1": "FGFR",
    "FGFR2": "FGFR",
    "FGFR3": "FGFR",
    "FGFR4": "FGFR",
    "FLT1": "VEGFR",
    "KDR": "VEGFR",
    "FLT4": "VEGFR",
}
AXIS_COLORS = {
    "PDGFR": "#7B4173",
    "FGFR": "#637939",
    "VEGFR": "#A55194",
}
LINEAGE_COLORS = {
    "Epithelial": "#D95F02",
    "Mural": "#8E6BBE",
    "Endothelium": "#18A6A6",
    "T": "#3167B1",
    "Innate lymphoid": "#78A641",
    "Myeloid": "#D33F6A",
    "Fibro-stroma": "#1B9E77",
}
PANEL_CELL_STATES = [
    {
        "celltype_level4": "FSCN1+ activated basal",
        "query_celltype_level4": "FSCN1+ activated basal",
        "lineage": "Epithelial",
        "h5ad": HOCA_ROOT / "h5ad/Joint_non_malignant_epi_annotated.h5ad",
    },
    {
        "celltype_level4": "SPARC+ pericyte",
        "query_celltype_level4": "SPARC+ pericyte",
        "lineage": "Mural",
        "h5ad": HOCA_ROOT / "h5ad/Joint_mural_annotated.h5ad",
    },
    {
        "celltype_level4": "CXCL13+ Tph",
        "query_celltype_level4": "CXCL13+ Tph",
        "lineage": "T",
        "h5ad": HOCA_ROOT / "h5ad/Joint_T_annotated.h5ad",
    },
    {
        "celltype_level4": "Universal fib",
        "query_celltype_level4": "Universal fib",
        "lineage": "Fibro-stroma",
        "h5ad": HOCA_ROOT / "h5ad/Joint_non_pulp_fib_annotated.h5ad",
    },
    {
        "celltype_level4": "CXCL6+ fib",
        "query_celltype_level4": "CXCL6+ fib",
        "lineage": "Fibro-stroma",
        "h5ad": HOCA_ROOT / "h5ad/Joint_non_pulp_fib_annotated.h5ad",
    },
    {
        "celltype_level4": "IL6+ venous endo",
        "query_celltype_level4": "IL6+ venous endo",
        "lineage": "Endothelium",
        "h5ad": HOCA_ROOT / "h5ad/Joint_endo_annotated.h5ad",
    },
    {
        "celltype_level4": "THY1+ venous endo",
        "query_celltype_level4": "THY1+ venous endo",
        "lineage": "Endothelium",
        "h5ad": HOCA_ROOT / "h5ad/Joint_endo_annotated.h5ad",
    },
    {
        "celltype_level4": "EM cytotoxic CD8 T",
        "query_celltype_level4": "EM cytotoxic CD8 T",
        "lineage": "T",
        "h5ad": HOCA_ROOT / "h5ad/Joint_T_annotated.h5ad",
    },
    {
        "celltype_level4": "ILC",
        "query_celltype_level4": "ILC",
        "lineage": "Innate lymphoid",
        "h5ad": HOCA_ROOT / "h5ad/Joint_T_annotated.h5ad",
    },
    {
        "celltype_level4": "CD36+ capillary endo",
        "query_celltype_level4": "CD36+ capillary endo",
        "lineage": "Endothelium",
        "h5ad": HOCA_ROOT / "h5ad/Joint_endo_annotated.h5ad",
    },
    {
        "celltype_level4": "Resting Treg",
        "query_celltype_level4": "Resting Treg",
        "lineage": "T",
        "h5ad": HOCA_ROOT / "h5ad/Joint_T_annotated.h5ad",
    },
    {
        "celltype_level4": "Pre-capillary endo",
        "query_celltype_level4": "Pre-capillary endo",
        "lineage": "Endothelium",
        "h5ad": HOCA_ROOT / "h5ad/Joint_endo_annotated.h5ad",
    },
]
MIN_FRACTION_EXPR = 0.05

OSF_NINTEDANIB_DISPLAY_CELL_ORDER = [
    "FSCN1+ activated basal",
    "SPARC+ pericyte",
    "CXCL13+ Tph",
    "Universal fib",
    "IL6+ venous endo",
    "EM cytotoxic CD8 T",
    "ILC",
    "CD36+ capillary endo",
    "Resting Treg",
    "CXCL6+ fib",
    "THY1+ venous endo",
]

def setup() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.8,
        }
    )

def savefig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=450, transparent=True)
    plt.close(fig)

def decode_array(arr) -> np.ndarray:
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr], dtype=object)

def read_h5ad_obs_col(handle: h5py.File, key: str) -> np.ndarray:
    node = handle["obs"][key]
    if isinstance(node, h5py.Group) and "codes" in node and "categories" in node:
        codes = node["codes"][:]
        categories = decode_array(node["categories"][:])
        out = np.empty(len(codes), dtype=object)
        ok = codes >= 0
        out[~ok] = None
        out[ok] = categories[codes[ok]]
        return out
    return decode_array(node[:])

def read_h5ad_var_names(handle: h5py.File) -> np.ndarray:
    return decode_array(handle["var"]["_index"][:])

def make_runs(rows: np.ndarray, max_gap: int = 5) -> list[tuple[int, int, int, int]]:
    if len(rows) == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) > max_gap) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, len(rows)]
    return [(int(s), int(e), int(rows[s]), int(rows[e - 1]) + 1) for s, e in zip(starts, ends)]

def extract_target_matrix(
    handle: h5py.File,
    selected_rows: np.ndarray,
    target_genes: list[str],
    layer: str = "X",
    max_gap: int = 5,
) -> tuple[np.ndarray, list[str]]:
    xgrp = handle[layer] if layer == "X" else handle["layers"][layer]
    indptr = xgrp["indptr"][:]
    indices_ds = xgrp["indices"]
    data_ds = xgrp["data"]
    var_names = read_h5ad_var_names(handle)
    gene_to_idx = {gene: i for i, gene in enumerate(var_names)}
    found_genes = [gene for gene in target_genes if gene in gene_to_idx]
    target_idx = np.array([gene_to_idx[gene] for gene in found_genes], dtype=np.int64)
    target_lookup = np.full(len(var_names), -1, dtype=np.int32)
    target_lookup[target_idx] = np.arange(len(found_genes), dtype=np.int32)
    matrix = np.zeros((len(selected_rows), len(found_genes)), dtype=np.float32)
    for sel_start, sel_end, row_start, row_end in make_runs(selected_rows, max_gap=max_gap):
        ptr0 = int(indptr[row_start])
        ptr1 = int(indptr[row_end])
        idx_seg = indices_ds[ptr0:ptr1]
        dat_seg = data_ds[ptr0:ptr1]
        for out_i in range(sel_start, sel_end):
            row = int(selected_rows[out_i])
            rs = int(indptr[row] - ptr0)
            re = int(indptr[row + 1] - ptr0)
            row_idx = idx_seg[rs:re]
            cols = target_lookup[row_idx]
            hit = cols >= 0
            if np.any(hit):
                matrix[out_i, cols[hit]] = dat_seg[rs:re][hit]
    return matrix, found_genes

def safe_zscore(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - values.mean()) / sd

def allowed_oral_periodontal_opscc_samples() -> set[str]:
    sm = pd.read_csv(SAMPLE_MAP, sep="\t")
    disease = sm[
        sm["analysis_group_type"].eq("Disease")
        & sm["display_label"].isin(FOCUS_DISEASE_ORDER)
        & sm["panel"].isin(FOCUS_PANELS)
        & ~sm["analysis_label"].isin(EXCLUDED_CONTRAST_LABELS)
    ].copy()
    ref_groups = set(disease["analysis_ref_group"].dropna().astype(str))
    healthy = sm[
        sm["analysis_group_type"].eq("Healthy")
        & sm["analysis_label"].isin(ref_groups)
    ].copy()
    selected = pd.concat([disease, healthy], ignore_index=True)
    return set(selected["sample_batch"].dropna().astype(str))

def summarize_focus_target_expression() -> tuple[pd.DataFrame, pd.DataFrame]:
    rank = pd.read_csv(RESULTS / "OSF_level4_within_parent_delta_pp_ranked.csv")
    selected = rank[rank["celltype_level4"].isin(OSF_NINTEDANIB_DISPLAY_CELL_ORDER)].copy()
    selected["display_order"] = selected["celltype_level4"].map(
        {cell: i for i, cell in enumerate(OSF_NINTEDANIB_DISPLAY_CELL_ORDER)}
    )
    selected = selected.sort_values("display_order").copy()
    selected_cells = set(selected["celltype_level4"])
    allowed_samples = allowed_oral_periodontal_opscc_samples()
    query = pd.DataFrame(PANEL_CELL_STATES)
    query = query[query["celltype_level4"].isin(selected_cells)].copy()
    expr_parts = []
    for h5ad_path, sub in query.groupby("h5ad", sort=False):
        query_to_cell = dict(zip(sub["query_celltype_level4"], sub["celltype_level4"]))
        query_to_lineage = dict(zip(sub["query_celltype_level4"], sub["lineage"]))
        with h5py.File(h5ad_path, "r") as handle:
            obs = pd.DataFrame(
                {
                    "celltype_level4_query": read_h5ad_obs_col(handle, "celltype_level4"),
                    "source": read_h5ad_obs_col(handle, "source"),
                    "dataset_name": read_h5ad_obs_col(handle, "dataset_name"),
                    "sample_batch": read_h5ad_obs_col(handle, "sample_batch"),
                }
            )
            mask = (
                obs["celltype_level4_query"].isin(query_to_cell)
                & obs["sample_batch"].astype(str).isin(allowed_samples)
                & obs["source"].isin(["Disease", "Healthy"])
            )
            if not mask.any():
                continue
            selected_rows = np.flatnonzero(mask.to_numpy())
            mat, found_genes = extract_target_matrix(handle, selected_rows, TARGET_ORDER, layer="X", max_gap=5)
            focus_obs = obs.loc[mask, ["celltype_level4_query"]].reset_index(drop=True)
            focus_obs["celltype_level4"] = focus_obs["celltype_level4_query"].map(query_to_cell)
            focus_obs["lineage"] = focus_obs["celltype_level4_query"].map(query_to_lineage)
            for (cell, lineage, query_cell), idx in focus_obs.groupby(
                ["celltype_level4", "lineage", "celltype_level4_query"], observed=True
            ).groups.items():
                submat = mat[list(idx), :]
                if submat.shape[0] == 0:
                    continue
                means = submat.mean(axis=0)
                frac = (submat > 0).mean(axis=0)
                for gene, mean_expr, fraction_expr in zip(found_genes, means, frac):
                    expr_parts.append(
                        {
                            "celltype_level4": cell,
                            "display_celltype": CELL_DISPLAY.get(cell, cell),
                            "query_celltype_level4": query_cell,
                            "lineage": lineage,
                            "target_gene": gene,
                            "mean_expr": float(mean_expr),
                            "fraction_expr": float(fraction_expr),
                            "n_cells": int(submat.shape[0]),
                        }
                    )
    expr = pd.DataFrame(expr_parts)
    expr.to_csv(RESULTS / "OSF_focus_within_parent_nintedanib_target_expression.tsv", sep="\t", index=False)

    cell_scores = (
        expr.groupby(["celltype_level4", "display_celltype", "query_celltype_level4", "lineage"], observed=True)
        .agg(
            mean_score=("mean_expr", "mean"),
            median_target_mean_expr=("mean_expr", "median"),
            max_target_fraction=("fraction_expr", "max"),
            mean_target_fraction=("fraction_expr", "mean"),
            n_detected_target_genes=("target_gene", "nunique"),
        )
        .reset_index()
    )
    cell_scores["drug_score_z_across_focus_states"] = safe_zscore(cell_scores["mean_score"])
    cell_scores["targets"] = ",".join(TARGET_ORDER)
    cell_scores["drug"] = "Nintedanib"
    cell_scores["drug_class"] = "fibrovascular RTK"
    cell_scores = cell_scores.merge(
        selected[
            [
                "rank",
                "display_order",
                "celltype_level4",
                "parent_level3",
                "mean_prop_disease",
                "mean_prop_normal",
                "delta_pp_within_parent",
                "FDR_by_contrast",
                "significant",
            ]
        ],
        on="celltype_level4",
        how="left",
    )
    cell_scores["drug_cell_score"] = cell_scores["drug_score_z_across_focus_states"].clip(lower=0) * np.log1p(
        cell_scores["mean_score"].clip(lower=0)
    )
    cell_scores["weighted_contribution"] = (
        cell_scores["delta_pp_within_parent"].clip(lower=0) * cell_scores["drug_cell_score"]
    )
    cell_scores = cell_scores.sort_values("display_order").reset_index(drop=True)
    cell_scores.to_csv(RESULTS / "OSF_focus_within_parent_nintedanib_cell_scores.tsv", sep="\t", index=False)
    return expr, cell_scores

def plot_cell_contribution() -> None:
    df = pd.read_csv(RESULTS / "OSF_nintedanib_cell_contribution_breakdown.tsv", sep="\t")
    df = df[df["weighted_contribution"] > 0].copy()
    df = df.sort_values("weighted_contribution", ascending=True)
    df["cell_display"] = df["celltype_level4"].map(CELL_DISPLAY).fillna(df["celltype_level4"])
    df.to_csv(RESULTS / "OSF_nintedanib_cell_contribution_plotting_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.7, 2.8))
    y = np.arange(len(df))
    colors = [CELL_COLORS.get(c, "#777777") for c in df["celltype_level4"]]
    ax.barh(y, df["weighted_contribution"], color=colors, edgecolor="#222222", linewidth=0.55, alpha=0.92)
    for yi, row in zip(y, df.itertuples(index=False)):
        ax.text(
            row.weighted_contribution + 0.08,
            yi,
            f"{row.weighted_contribution:.2f}  (delta {row.osf_delta_pp:.1f} pp)",
            va="center",
            ha="left",
            fontsize=7.2,
            color="#333333",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(df["cell_display"], fontsize=8.0)
    for tick, cell in zip(ax.get_yticklabels(), df["celltype_level4"]):
        tick.set_color(CELL_COLORS.get(cell, "#333333"))
        tick.set_fontweight("bold")
    ax.set_xlabel("Nintedanib OSF weighted contribution")
    ax.set_xlim(0, max(df["weighted_contribution"].max() * 1.45, 3.2))
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.55)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "Fig_OSF_nintedanib_cell_contribution")

def plot_target_expression() -> None:
    contrib = pd.read_csv(RESULTS / "OSF_nintedanib_cell_contribution_breakdown.tsv", sep="\t")
    key_cells = contrib[contrib["weighted_contribution"] > 0].sort_values("weighted_contribution", ascending=False)[
        "celltype_level4"
    ].tolist()
    expr = pd.read_csv(RESULTS / "OSF_nintedanib_target_expression_in_key_cells.tsv", sep="\t")
    expr = expr[expr["celltype_level4"].isin(key_cells) & expr["target_gene"].isin(TARGET_ORDER)].copy()
    expr["cell_display"] = expr["celltype_level4"].map(CELL_DISPLAY).fillna(expr["celltype_level4"])
    x_map = {g: i for i, g in enumerate(TARGET_ORDER)}
    y_order = list(reversed(key_cells))
    y_map = {c: i for i, c in enumerate(y_order)}
    expr["x"] = expr["target_gene"].map(x_map)
    expr["y"] = expr["celltype_level4"].map(y_map)
    expr["target_axis"] = expr["target_gene"].map(TARGET_AXIS)
    expr["dot_size"] = 12 + 230 * np.sqrt(expr["fraction_expr"].clip(0, 1))
    expr.to_csv(RESULTS / "OSF_nintedanib_target_expression_plotting_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.8, 2.75))
    vmax = max(float(expr["mean_expr"].quantile(0.96)), 0.1)
    sc = ax.scatter(
        expr["x"],
        expr["y"],
        s=expr["dot_size"],
        c=expr["mean_expr"].clip(0, vmax),
        cmap=mpl.colors.LinearSegmentedColormap.from_list(
            "target_red",
            ["#F7F7F7", "#FEE5D9", "#FC9272", "#CB181D", "#67000D"],
        ),
        vmin=0,
        vmax=vmax,
        edgecolor="#444444",
        linewidth=0.35,
        zorder=3,
    )
    ax.set_xticks(range(len(TARGET_ORDER)))
    ax.set_xticklabels(TARGET_ORDER, rotation=45, ha="right", fontsize=7.5)
    for tick, gene in zip(ax.get_xticklabels(), TARGET_ORDER):
        tick.set_color(AXIS_COLORS.get(TARGET_AXIS.get(gene, ""), "#333333"))
        tick.set_fontweight("bold")
    ax.set_yticks(range(len(y_order)))
    ax.set_yticklabels([CELL_DISPLAY.get(c, c) for c in y_order], fontsize=8.0)
    for tick, cell in zip(ax.get_yticklabels(), y_order):
        tick.set_color(CELL_COLORS.get(cell, "#333333"))
        tick.set_fontweight("bold")
    ax.grid(color="#E8E8E8", linewidth=0.45, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    cb = fig.colorbar(sc, ax=ax, fraction=0.033, pad=0.016)
    cb.set_label("Mean expression", fontsize=7.4)
    cb.ax.tick_params(labelsize=6.8)
    handles = [
        ax.scatter([], [], s=12 + 230 * np.sqrt(v), facecolor="white", edgecolor="#444444", linewidth=0.35, label=f"{int(v*100)}%")
        for v in [0.25, 0.50, 0.75]
    ]
    ax.legend(handles=handles, title="Fraction", frameon=False, fontsize=6.8, title_fontsize=7.0, loc="upper left", bbox_to_anchor=(1.14, 1.0))
    savefig(fig, "Fig_OSF_nintedanib_target_expression_key_cells")

def plot_axis_relevance_scatter() -> None:
    _, df = summarize_focus_target_expression()
    df = df.dropna(subset=["delta_pp_within_parent", "drug_score_z_across_focus_states"]).copy()
    df["cell_display"] = df["display_celltype"]
    df["plot_size"] = 46 + 420 * np.sqrt(df["mean_target_fraction"].clip(0, 1))
    df.to_csv(RESULTS / "Fig3_OSF_nintedanib_axis_relevance_scatter_plotting_data.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.15, 3.95))
    colors = df["lineage"].map(LINEAGE_COLORS).fillna("#999999")
    ax.scatter(
        df["delta_pp_within_parent"],
        df["drug_score_z_across_focus_states"],
        s=df["plot_size"],
        c=colors,
        edgecolor="#333333",
        linewidth=0.42,
        alpha=0.90,
        zorder=3,
    )

    label_offsets = {
        "FSCN1+ activated basal": (0.58, 0.04, "left"),
        "SPARC+ pericyte": (0.58, 0.04, "left"),
        "CXCL13+ Tph": (0.50, -0.04, "left"),
        "Universal fib": (0.50, 0.04, "left"),
        "IL6+ venous endo": (0.50, 0.05, "left"),
        "EM cytotoxic CD8 T": (0.50, -0.04, "left"),
        "ILC": (0.45, 0.05, "left"),
        "CD36+ capillary endo": (0.45, -0.05, "left"),
        "Resting Treg": (0.42, 0.05, "left"),
        "Pre-capillary endo": (0.42, -0.05, "left"),
    }
    for row in df.itertuples(index=False):
        dx, dy, ha = label_offsets.get(row.celltype_level4, (0.45, 0.04, "left"))
        txt = ax.text(
            row.delta_pp_within_parent + dx,
            row.drug_score_z_across_focus_states + dy,
            row.cell_display,
            ha=ha,
            va="center",
            fontsize=6.9,
            color="#222222",
            zorder=4,
        )
        txt.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])

    ax.axhline(0, color="#777777", linewidth=0.75, linestyle="--", zorder=1)
    ax.set_xlabel("OSF increase within parent Level3 (delta percentage points)")
    ax.set_ylabel("Nintedanib-axis targetability z-score")
    ax.set_title("OSF selected cell states and nintedanib-axis targetability", fontsize=8.8, weight="bold", pad=7)
    ax.grid(color="#E8E8E8", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlim(max(-0.8, df["delta_pp_within_parent"].min() - 1.1), df["delta_pp_within_parent"].max() + 5.0)
    ymin = min(-1.15, df["drug_score_z_across_focus_states"].min() - 0.18)
    ymax = max(2.25, df["drug_score_z_across_focus_states"].max() + 0.22)
    ax.set_ylim(ymin, ymax)

    handles = [
        mpl.lines.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            label=lineage,
            markerfacecolor=color,
            markeredgecolor="#333333",
            markersize=5.3,
        )
        for lineage, color in LINEAGE_COLORS.items()
        if lineage in set(df["lineage"])
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=6.7, title="Lineage", title_fontsize=7.3)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "Fig3_OSF_nintedanib_axis_relevance_scatter")

def plot_osf_top_level4_increase() -> None:
    matrix_path = ANALYSIS_ROOT / "results" / "celltype_level4_all_disease_tissue_matched_delta_pp_matrix.tsv"
    df = pd.read_csv(matrix_path, sep="\t")
    osf = df[["celltype", "OSF"]].rename(columns={"celltype": "celltype_level4", "OSF": "delta_pp"}).copy()
    osf = osf[osf["delta_pp"] > 0].sort_values("delta_pp", ascending=False).reset_index(drop=True)
    osf["rank"] = np.arange(1, len(osf) + 1)
    label_map = {
        "Universal fib": "Universal fib",
        "S100A8+ classical monocyte": "S100A8+ class monocyte",
        "FSCN1+ activated basal": "FSCN1+ act. basal",
        "SPARC+ pericyte": "SPARC+ pericyte",
    }
    osf["display_celltype"] = osf["celltype_level4"].map(label_map).fillna(osf["celltype_level4"])
    osf.to_csv(RESULTS / "OSF_level4_positive_delta_pp_all_cells.csv", index=False)

    top = osf.head(30).copy()
    top.to_csv(RESULTS / "Fig4_OSF_level4_top30_increased_delta_pp_plotting_data.csv", index=False)
    top = top.sort_values("delta_pp", ascending=True)

    fig_h = max(4.4, 0.20 * len(top) + 1.2)
    fig, ax = plt.subplots(figsize=(5.25, fig_h))
    y = np.arange(len(top))
    colors = mpl.cm.Greens(np.linspace(0.42, 0.84, len(top)))
    ax.hlines(y, 0, top["delta_pp"], color="#B7C9B8", linewidth=1.0, zorder=1)
    ax.scatter(top["delta_pp"], y, s=28, color=colors, edgecolor="#2A2A2A", linewidth=0.35, zorder=3)
    for yi, row in zip(y, top.itertuples(index=False)):
        ax.text(row.delta_pp + 0.10, yi, f"{row.delta_pp:.2f}", va="center", ha="left", fontsize=6.3, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels(top["display_celltype"], fontsize=6.6)
    ax.set_xlabel("OSF abundance increase (delta percentage points)")
    ax.set_title("Top OSF-increased Level4 cell types", fontsize=8.8, fontweight="bold", pad=7)
    ax.set_xlim(0, top["delta_pp"].max() * 1.18)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "Fig4_OSF_level4_top30_increased_delta_pp_lollipop")

def plot_osf_top_level4_within_parent_increase() -> None:
    effects_path = ANALYSIS_ROOT / "results" / "celltype_level4_all_disease_tissue_matched_within_parent_effects.tsv"
    df = pd.read_csv(effects_path, sep="\t")
    osf = df[df["display_label"].eq("OSF")].copy()
    osf = osf[osf["delta_pp_within_parent"] > 0].copy()
    osf = osf.sort_values("delta_pp_within_parent", ascending=False).reset_index(drop=True)
    osf["rank"] = np.arange(1, len(osf) + 1)
    label_map = {
        "Universal fib": "Universal fib",
        "S100A8+ classical monocyte": "S100A8+ class monocyte",
        "FSCN1+ activated basal": "FSCN1+ act. basal",
        "SPARC+ pericyte": "SPARC+ pericyte",
        "IL6+ venous endo": "IL6+ ven. endo",
        "EM cytotoxic CD8 T": "EM cytotoxic CD8",
    }
    osf["display_celltype"] = osf["celltype_level4"].map(label_map).fillna(osf["celltype_level4"])
    rank_cols = [
        "rank",
        "celltype_level4",
        "display_celltype",
        "parent_level3",
        "panel",
        "matched_ref_group",
        "n_replicates_disease",
        "n_replicates_normal",
        "n_state_cells_disease",
        "n_state_cells_normal",
        "n_parent_cells_disease",
        "n_parent_cells_normal",
        "mean_prop_disease",
        "mean_prop_normal",
        "delta_pp_within_parent",
        "log2_relative_fc",
        "p_value",
        "FDR_by_contrast",
        "significant",
    ]
    osf[rank_cols].to_csv(RESULTS / "OSF_level4_within_parent_delta_pp_ranked.csv", index=False)

    top = osf.head(30).copy()
    top[rank_cols].to_csv(RESULTS / "Fig4_OSF_level4_top30_within_parent_delta_pp_plotting_data.csv", index=False)
    top = top.sort_values("delta_pp_within_parent", ascending=True)

    fig_h = max(4.5, 0.205 * len(top) + 1.25)
    fig, ax = plt.subplots(figsize=(5.35, fig_h))
    y = np.arange(len(top))
    colors = mpl.cm.Greens(np.linspace(0.44, 0.84, len(top)))
    ax.hlines(y, 0, top["delta_pp_within_parent"], color="#B7C9B8", linewidth=1.05, zorder=1)
    ax.scatter(
        top["delta_pp_within_parent"],
        y,
        s=29,
        color=colors,
        edgecolor="#2A2A2A",
        linewidth=0.35,
        zorder=3,
    )
    for yi, row in zip(y, top.itertuples(index=False)):
        ax.text(
            row.delta_pp_within_parent + 0.72,
            yi,
            f"{row.delta_pp_within_parent:.1f}",
            va="center",
            ha="left",
            fontsize=6.4,
            color="#333333",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(top["display_celltype"], fontsize=6.7)
    ax.set_xlabel("OSF increase within parent Level3 (delta percentage points)")
    ax.set_title("Top OSF-increased Level4 states within each parent lineage", fontsize=8.8, fontweight="bold", pad=7)
    ax.set_xlim(0, top["delta_pp_within_parent"].max() * 1.22)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, "Fig4_OSF_level4_top30_within_parent_delta_pp_lollipop")

def _draw_curve(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str, lw: float, alpha: float, rad: float, zorder: int) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-",
            connectionstyle=f"arc3,rad={rad}",
            linewidth=lw,
            color=color,
            alpha=alpha,
            zorder=zorder,
            capstyle="round",
            joinstyle="round",
        )
    )

def _draw_node(
    ax: plt.Axes,
    xy: tuple[float, float],
    size: float,
    color: str,
    label: str,
    text_color: str = "white",
    fontsize: float = 7.0,
    stroke: str | None = None,
    zorder: int = 20,
) -> None:
    ax.scatter([xy[0]], [xy[1]], s=size, color=color, edgecolor="white", linewidth=1.0, zorder=zorder)
    txt = ax.text(
        xy[0],
        xy[1],
        label,
        ha="center",
        va="center",
        color=text_color,
        fontsize=fontsize,
        fontweight="bold",
        linespacing=0.9,
        zorder=zorder + 1,
    )
    if stroke:
        txt.set_path_effects([pe.withStroke(linewidth=1.5, foreground=stroke)])

def plot_networkx_drug_target_cell_disease_pub() -> None:
    """Nintedanib drug-target-cell-disease network for OSF within-parent top cell states."""
    expr, contrib = summarize_focus_target_expression()
    network_cell_order = [
        "SPARC+ pericyte",
        "Universal fib",
        "CXCL6+ fib",
        "IL6+ venous endo",
        "THY1+ venous endo",
        "CD36+ capillary endo",
    ]
    cell_order = [
        cell
        for cell in network_cell_order
        if cell in set(contrib["celltype_level4"])
    ]
    cell_label = {
        "FSCN1+ activated basal": "FSCN1+\nact. basal",
        "SPARC+ pericyte": "SPARC+\npericyte",
        "CXCL13+ Tph": "CXCL13+\nTph",
        "Universal fib": "Universal\nfib",
        "CXCL6+ fib": "CXCL6+\nfib",
        "IL6+ venous endo": "IL6+\nven. endo",
        "THY1+ venous endo": "THY1+\nven. endo",
        "EM cytotoxic CD8 T": "EM cyto\nCD8",
        "ILC": "ILC",
        "CD36+ capillary endo": "CD36+\ncap. endo",
        "Resting Treg": "Resting\nTreg",
        "Pre-capillary endo": "Pre-cap.\nendo",
    }
    contrib = contrib[contrib["celltype_level4"].isin(cell_order)].copy()
    contrib["celltype_level4"] = pd.Categorical(contrib["celltype_level4"], categories=cell_order, ordered=True)
    contrib = contrib.sort_values("celltype_level4")
    contrib_lookup = contrib.set_index("celltype_level4")

    drug_x = 0.00
    target_x = 0.68
    cell_x = 1.58
    disease_x = 3.16

    target_order = ["FLT1", "KDR", "PDGFRB", "FGFR1", "PDGFRA", "FGFR2", "FLT4", "FGFR3", "FGFR4"]
    target_pos = {target: (target_x, 1.14 - i * 0.27) for i, target in enumerate(target_order)}
    cell_y = np.linspace(1.08, -1.28, len(cell_order))
    cell_pos = {cell: (cell_x, y) for cell, y in zip(cell_order, cell_y)}
    drug_pos = (drug_x, -0.08)
    disease_pos = (disease_x, -0.08)

    expr = expr[
        expr["celltype_level4"].isin(cell_order)
        & expr["target_gene"].isin(target_order)
        & expr["fraction_expr"].ge(0.02)
    ].copy()
    expr["target_axis"] = expr["target_gene"].map(TARGET_AXIS)
    expr.to_csv(RESULTS / "OSF_nintedanib_network_pub_target_cell_edges.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.7, 5.35))
    ax.set_xlim(-0.16, 3.58)
    ax.set_ylim(-2.15, 1.50)
    ax.set_axis_off()

    drug_color = "#3C5488"
    target_color = "#E6A141"
    cell_color = "#5B8E7D"
    disease_color = "#B1454A"

    for target in target_order:
        _draw_curve(ax, drug_pos, target_pos[target], "#9A8C98", 1.15, 0.55, 0.04, 2)

    # Target-cell links encode target-positive cell fraction.
    for row in expr.itertuples(index=False):
        weak = float(row.fraction_expr) < 0.12
        width = 0.14 if weak else 0.18 + 2.15 * float(row.fraction_expr)
        color = "#B7CAD3" if weak else "#6B8E9F"
        alpha = 0.18 if weak else 0.34
        source = target_pos[row.target_gene]
        target = cell_pos[row.celltype_level4]
        rad = 0.035 if source[1] < target[1] else -0.035
        _draw_curve(ax, source, target, color, width, alpha, rad, 4)

    # Cell-disease links encode OSF abundance increase.
    max_delta = max(float(contrib_lookup["delta_pp_within_parent"].max()), 1e-9)
    for cell in cell_order:
        if cell not in contrib_lookup.index:
            continue
        delta = float(contrib_lookup.loc[cell, "delta_pp_within_parent"])
        width = 0.28 + 3.05 * delta / max_delta
        start = (cell_pos[cell][0] + 0.07, cell_pos[cell][1])
        _draw_curve(ax, start, disease_pos, "#B1454A", width, 0.66, -0.03, 5)

    _draw_node(ax, drug_pos, 740, drug_color, "Nintedanib", fontsize=6.7, stroke="#1E2F52")
    _draw_node(ax, disease_pos, 670, disease_color, "OSF", fontsize=7.2, stroke="#6F252A")
    for target in target_order:
        _draw_node(
            ax,
            target_pos[target],
            335,
            target_color,
            target,
            text_color="#202020",
            fontsize=5.45,
            stroke="white",
            zorder=18,
        )

    for cell in cell_order:
        if cell not in contrib_lookup.index:
            continue
        delta = float(contrib_lookup.loc[cell, "delta_pp_within_parent"])
        size = 125 + 520 * delta / max_delta
        xy = cell_pos[cell]
        ax.scatter([xy[0]], [xy[1]], s=size, color=cell_color, edgecolor="white", linewidth=0.9, zorder=20)
        txt = ax.text(
            xy[0] + 0.16,
            xy[1],
            cell_label.get(cell, CELL_DISPLAY.get(cell, cell)),
            ha="left",
            va="center",
            color="#222222",
            fontsize=5.85,
            fontweight="bold",
            linespacing=0.86,
            zorder=22,
            bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.10", alpha=0.92),
        )
        txt.set_path_effects([pe.withStroke(linewidth=1.4, foreground="white")])

    header_kw = dict(ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111111")
    ax.text(drug_pos[0], 1.43, "Drug", **header_kw)
    ax.text(target_x, 1.43, "Targets", **header_kw)
    ax.text(cell_x + 0.34, 1.43, "OSF selected\ncell states", linespacing=0.92, **header_kw)
    ax.text(disease_pos[0], 1.43, "Disease", **header_kw)

    legend_x, legend_y = 0.34, -2.04
    box = FancyBboxPatch(
        (legend_x, legend_y),
        1.72,
        0.54,
        boxstyle="round,pad=0.035",
        facecolor="white",
        edgecolor="#BDBDBD",
        linewidth=0.55,
        alpha=0.94,
        zorder=30,
    )
    ax.add_patch(box)
    ax.text(legend_x + 0.08, legend_y + 0.43, "Legend", ha="left", va="center", fontsize=6.3, fontweight="bold", zorder=31)

    left_symbol_x = legend_x + 0.13
    left_text_x = legend_x + 0.47
    ax.scatter([left_symbol_x, left_symbol_x + 0.14], [legend_y + 0.29, legend_y + 0.29], s=[40, 120], color=cell_color, edgecolor="white", linewidth=0.6, zorder=31)
    ax.text(left_text_x, legend_y + 0.29, "Cell size: within-parent OSF delta", ha="left", va="center", fontsize=5.45, color="#333333", zorder=31)

    ax.plot([left_symbol_x - 0.02, left_symbol_x + 0.27], [legend_y + 0.12, legend_y + 0.12], color="#6B8E9F", linewidth=1.0, alpha=0.75, zorder=31)
    ax.plot([left_symbol_x - 0.02, left_symbol_x + 0.27], [legend_y + 0.06, legend_y + 0.06], color="#6B8E9F", linewidth=3.2, alpha=0.75, zorder=31)
    ax.text(left_text_x, legend_y + 0.09, "Target-positive cell fraction", ha="left", va="center", fontsize=5.45, color="#333333", zorder=31)

    savefig(fig, "Fig2_OSF_nintedanib_networkx_drug_target_cell_disease_network_deltaCellSize_pub")

def write_readme() -> None:
    text = """# Drug2Cell OSF Nintedanib Analysis


## Purpose

Nintedanib is a rational anti-fibrovascular candidate for OSF: the cell states that
expand in OSF express its PDGFR, FGFR and VEGFR targets.

## Rationale

1. OSF-expanded cell states are identified by tissue-matched within-parent abundance increase;
2. their expression of the nintedanib targets (PDGFR, FGFR, VEGFR) is quantified;
3. SPARC+ pericytes and IL6+ venous endothelial cells carry the strongest target expression.

## Figures

- `figures/Fig_OSF_nintedanib_cell_contribution.pdf`: OSF cell-state contributions to the nintedanib score.
- `figures/Fig_OSF_nintedanib_target_expression_key_cells.pdf`: expression and detection fraction of nintedanib targets in OSF key cell states.
- `figures/Fig3_OSF_nintedanib_axis_relevance_scatter.pdf`: OSF cell-state abundance relevance versus nintedanib-axis targetability.
- `figures/Fig4_OSF_level4_top30_increased_delta_pp_lollipop.pdf`: global top OSF-increased Level4 cell types from the all-cell tissue-matched delta matrix.
- `figures/Fig4_OSF_level4_top30_within_parent_delta_pp_lollipop.pdf`: top OSF-increased Level4 states ranked by within-parent Level3 delta percentage points.
- `figures/Fig2_OSF_nintedanib_networkx_drug_target_cell_disease_network_deltaCellSize_pub.pdf`: drug-target-cell-disease network with cell node size scaled by OSF abundance increase.

## Key Tables

- `results/OSF_nintedanib_cell_contribution_breakdown.tsv`
- `results/OSF_nintedanib_target_expression_in_key_cells.tsv`

## Reproducibility

The plotting script is `src/extended_data/ed9_drug2cell/ed9ab_osf_drug_panels.py`.
"""
    (ROOT / "README_drug2cell_OSF.md").write_text(text)

def main() -> None:
    setup()
    plot_cell_contribution()
    plot_target_expression()
    plot_osf_top_level4_increase()
    plot_osf_top_level4_within_parent_increase()
    plot_axis_relevance_scatter()
    plot_networkx_drug_target_cell_disease_pub()
    write_readme()
    (LOGS / "ed9ab_osf_drug_panels.log").write_text(
        "Generated OSF nintedanib priority figures and plotting data.\n"
    )

if __name__ == "__main__":
    main()
