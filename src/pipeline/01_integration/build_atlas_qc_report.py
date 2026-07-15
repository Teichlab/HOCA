#!/usr/bin/env python3

"""Build publication-style HOCA single-cell atlas QC/composition figures.

The script only reads obs/obsm fields from the h5ad files and writes summary
tables plus multi-panel PDF/PNG figures into Figure1_QC.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import math
import textwrap
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(f"{HOCA_DATA}/h5ad")
OUT = ROOT / "Figure1_QC"
HEALTHY_H5AD = ROOT / "healthy_subset/healthy_HOCA.h5ad"
JOINT_H5AD = (
    Path(f"{HOCA_DATA}/reference_mapping_outputs")
    / "Disease_scANVI_healthy_joint_full"
    / "joint_full_all_features_all_obs.h5ad"
)

RNG = np.random.default_rng(20260517)

MISSING = {
    "",
    "na",
    "nan",
    "none",
    "None",
    "NA",
    "N/A",
    "unknown",
    "Unknown",
    "not available",
}
EXCLUDED_SAMPLE_CONDITIONS = {"adjacent"}

SOURCE_PALETTE = {
    "Healthy": "#2C7BB6",
    "Disease": "#D7191C",
    "Reference": "#2C7BB6",
    "Query": "#D7191C",
    "Mixed/unknown": "#7F7F7F",
}

DISEASE_L1_PALETTE = {
    "Normal": "#2C7BB6",
    "non-Cancer Disease": "#F4A259",
    "Cancer": "#B2182B",
    "Missing": "#BDBDBD",
}

LINEAGE_PALETTE = {
    "B": "#4477AA",
    "Endothelium": "#66CCEE",
    "Epithelial": "#228833",
    "Fibro-stroma": "#AA3377",
    "Mural": "#BBBB44",
    "Muscle": "#EE7733",
    "Myeloid": "#CC6677",
    "NK/ILC": "#88CCEE",
    "Neural": "#44AA99",
    "Plasma": "#AA4499",
    "T": "#EE8866",
    "LowQ": "#666666",
    "Other": "#999999",
}

DOT_CMAP = LinearSegmentedColormap.from_list(
    "dot_cells", ["#F1EEF6", "#BDC9E1", "#67A9CF", "#1C9099", "#016C59"]
)
HEAT_CMAP = LinearSegmentedColormap.from_list(
    "completeness", ["#F4F4F4", "#D9EAD3", "#9ECAE1", "#08519C"]
)

def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 160,
            "savefig.dpi": 450,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

def panel_label(ax: plt.Axes, label: str, x: float = -0.06, y: float = 1.05) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="top",
        ha="left",
    )

def clean_value(v) -> str:
    if pd.isna(v):
        return "Missing"
    s = str(v)
    if s in MISSING or s.strip() in MISSING:
        return "Missing"
    return s.strip()

def clean_series(s: pd.Series, missing_label: str = "Missing") -> pd.Series:
    out = s.astype("string").fillna(missing_label)
    out = out.str.strip()
    out = out.mask(out.str.lower().isin({m.lower() for m in MISSING}), missing_label)
    return out.astype("category")

def wrap_label(label: str, width: int = 16) -> str:
    label = clean_value(label)
    if len(label) <= width:
        return label
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False))

def read_obs_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        n = obs["_index"].shape[0]
        for col in columns:
            if col not in obs:
                data[col] = pd.Series(pd.array([pd.NA] * n, dtype="string"))
                continue
            obj = obs[col]
            if isinstance(obj, h5py.Group) and {"codes", "categories"}.issubset(obj.keys()):
                codes = obj["codes"][:]
                cats_raw = obj["categories"][:]
                cats = [
                    x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
                    for x in cats_raw
                ]
                data[col] = pd.Series(pd.Categorical.from_codes(codes, cats))
            else:
                arr = obj[:] if not isinstance(obj, h5py.Group) else obj["values"][:]
                if arr.dtype.kind in {"S", "O", "U"}:
                    arr = np.array(
                        [
                            x.decode("utf-8", "replace") if isinstance(x, bytes) else x
                            for x in arr
                        ],
                        dtype=object,
                    )
                data[col] = pd.Series(arr)
    return pd.DataFrame(data)

def read_obsm(path: Path, key_preference: list[str]) -> tuple[str, np.ndarray]:
    with h5py.File(path, "r") as f:
        for key in key_preference:
            if key in f["obsm"]:
                arr = f["obsm"][key][:]
                return key, np.asarray(arr)
    raise KeyError(f"None of {key_preference} found in obsm for {path}")

def drop_excluded_sample_conditions(
    obs: pd.DataFrame, label: str, obsm: np.ndarray | None = None
) -> tuple[pd.DataFrame, np.ndarray | None]:
    if "sampled_site_condition" not in obs.columns:
        print(f"{label}: sampled_site_condition missing; no adjacent filter applied.")
        return obs.reset_index(drop=True), obsm
    condition = clean_series(obs["sampled_site_condition"]).astype(str)
    keep = ~condition.str.lower().isin(EXCLUDED_SAMPLE_CONDITIONS)
    n_excluded = int((~keep).sum())
    filtered_obs = obs.loc[keep].copy().reset_index(drop=True)
    filtered_obsm = obsm[keep.to_numpy()] if obsm is not None else None
    print(f"{label}: excluded {n_excluded:,} adjacent cells; retained {len(filtered_obs):,}.")
    return filtered_obs, filtered_obsm

def stratified_indices(labels: pd.Series, max_points: int, min_per_group: int = 1200) -> np.ndarray:
    labels = clean_series(labels)
    n = len(labels)
    if n <= max_points:
        return np.arange(n)
    idx_parts: list[np.ndarray] = []
    value_counts = labels.value_counts()
    for lab, count in value_counts.items():
        group_idx = np.flatnonzero(labels.to_numpy() == lab)
        take = min(len(group_idx), max(80, int(min_per_group * len(group_idx) / max(value_counts.max(), 1))))
        if take > 0:
            idx_parts.append(RNG.choice(group_idx, size=take, replace=False))
    already = np.unique(np.concatenate(idx_parts)) if idx_parts else np.array([], dtype=int)
    remaining = max_points - len(already)
    if remaining > 0:
        pool = np.setdiff1d(np.arange(n), already, assume_unique=False)
        if len(pool) > 0:
            idx_parts.append(RNG.choice(pool, size=min(remaining, len(pool)), replace=False))
    return np.unique(np.concatenate(idx_parts))

def first_non_missing(s: pd.Series) -> str:
    vals = s.astype("string").dropna()
    vals = vals[~vals.str.strip().str.lower().isin({m.lower() for m in MISSING})]
    if vals.empty:
        return "Missing"
    return str(vals.iloc[0])

def build_joint_summaries(joint: pd.DataFrame) -> dict[str, pd.DataFrame]:
    for col in [
        "source",
        "study",
        "dataset_name",
        "donor_id",
        "sample_batch",
        "tier_3",
        "tier_5",
        "tissue",
        "Disease_level1",
        "Disease_level3",
        "Disease_level4",
        "celltype_level1",
        "celltype_level2",
        "celltype_level3",
        "celltype_level4",
        "sampled_site_condition",
        "age_group",
        "sample_sex",
    ]:
        if col in joint:
            joint[col + "_clean"] = clean_series(joint[col])

    group_cols = ["sample_batch_clean"]

    sample = (
        joint.groupby(group_cols, observed=True)
        .agg(
            n_cells=("source_clean", "size"),
            source=("source_clean", first_non_missing),
            study=("study_clean", first_non_missing),
            dataset_name=("dataset_name_clean", first_non_missing),
            donor_id=("donor_id_clean", first_non_missing),
            tier_5=("tier_5_clean", first_non_missing),
            tissue=("tissue_clean", first_non_missing),
            disease_level1=("Disease_level1_clean", first_non_missing),
            disease_level3=("Disease_level3_clean", first_non_missing),
            disease_level4=("Disease_level4_clean", first_non_missing),
            median_n_genes=("n_genes_by_counts", "median"),
            median_total_counts=("total_counts", "median"),
            median_pct_mt=("pct_counts_mt", "median"),
            median_pct_ribo=("pct_counts_ribo", "median"),
            lowq_fraction=("celltype_level2_clean", lambda x: float((x.astype(str) == "LowQ").mean())),
        )
        .reset_index()
        .rename(columns={"sample_batch_clean": "sample_batch"})
    )
    has_scanvi = "scanvi_maxprob" in joint.columns and pd.to_numeric(
        joint["scanvi_maxprob"], errors="coerce"
    ).notna().any()
    if has_scanvi:
        query = joint["source_clean"].astype(str) == "Disease"
        scanvi_sample = (
            joint.loc[query]
            .groupby("sample_batch_clean", observed=True)
            .agg(
                median_scanvi_maxprob=("scanvi_maxprob", "median"),
                median_scanvi_entropy=("scanvi_entropy", "median"),
                median_knn_maxprob=("knn_maxprob", "median"),
            )
            .reset_index()
            .rename(columns={"sample_batch_clean": "sample_batch"})
        )
        sample = sample.merge(scanvi_sample, on="sample_batch", how="left")

    # Robust sample-level QC flags.
    log_cells = np.log10(sample["n_cells"].clip(lower=1))
    med_log = log_cells.median()
    mad_log = np.median(np.abs(log_cells - med_log)) or log_cells.std()
    med_genes = sample["median_n_genes"].median()
    mad_genes = np.median(np.abs(sample["median_n_genes"] - med_genes)) or sample["median_n_genes"].std()
    med_mt = sample["median_pct_mt"].median()
    mad_mt = np.median(np.abs(sample["median_pct_mt"] - med_mt)) or sample["median_pct_mt"].std()
    sample["flag_low_cells"] = log_cells < (med_log - 3 * mad_log)
    sample["flag_low_genes"] = sample["median_n_genes"] < (med_genes - 3 * mad_genes)
    sample["flag_high_mt"] = (sample["median_pct_mt"] > 20) | (
        sample["median_pct_mt"] > (med_mt + 4 * mad_mt)
    )
    sample["flag_high_lowq"] = sample["lowq_fraction"] > 0.10
    if "median_scanvi_maxprob" in sample.columns:
        sample["flag_low_scanvi_confidence"] = (
            sample["source"].astype(str) == "Disease"
        ) & (sample["median_scanvi_maxprob"] < 0.75)
    else:
        sample["flag_low_scanvi_confidence"] = False
    flag_cols = [c for c in sample.columns if c.startswith("flag_")]
    sample["n_flags"] = sample[flag_cols].sum(axis=1)

    tier_disease_l3 = (
        joint.groupby(["tier_5_clean", "Disease_level3_clean"], observed=True)
        .agg(cells=("source_clean", "size"), donors=("donor_id_clean", lambda x: x[x.astype(str) != "Missing"].nunique()))
        .reset_index()
        .rename(columns={"tier_5_clean": "tier_5", "Disease_level3_clean": "disease_level3"})
    )
    tier_disease_l4 = (
        joint.groupby(["tier_5_clean", "Disease_level4_clean"], observed=True)
        .agg(cells=("source_clean", "size"), donors=("donor_id_clean", lambda x: x[x.astype(str) != "Missing"].nunique()))
        .reset_index()
        .rename(columns={"tier_5_clean": "tier_5", "Disease_level4_clean": "disease_level4"})
    )

    lineage_by_tier = (
        joint.groupby(["tier_5_clean", "celltype_level2_clean"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
        .rename(columns={"tier_5_clean": "tier_5", "celltype_level2_clean": "celltype_level2"})
    )

    cell_counts = (
        joint.groupby(["source_clean", "Disease_level4_clean", "celltype_level2_clean"], observed=True)
        .size()
        .rename("cells")
        .reset_index()
        .rename(
            columns={
                "source_clean": "source",
                "Disease_level4_clean": "disease_level4",
                "celltype_level2_clean": "celltype_level2",
            }
        )
    )

    return {
        "sample": sample,
        "tier_disease_l3": tier_disease_l3,
        "tier_disease_l4": tier_disease_l4,
        "lineage_by_tier": lineage_by_tier,
        "cell_counts": cell_counts,
    }

def metadata_completeness(df: pd.DataFrame) -> pd.DataFrame:
    fields = [
        "donor_id",
        "sample_batch",
        "sample_id_raw",
        "sample_collection_site",
        "sample_collection_method",
        "sample_preservation_method",
        "sampled_site_condition",
        "tier_3",
        "tier_5",
        "tissue",
        "Disease_level4",
        "age_group",
        "sample_sex",
        "sex_ontology_term",
        "assay_ontology_term_id",
        "sequencing_platform",
        "reference_genome",
        "library_preparation_batch",
        "library_sequencing_run",
        "cell_enrichment",
    ]
    records = []
    study = clean_series(df["study"])
    for st in study.cat.categories:
        mask = study.astype(str) == st
        if st == "Missing" or mask.sum() == 0:
            continue
        rec = {"study": st, "cells": int(mask.sum())}
        for field in fields:
            if field not in df:
                rec[field] = np.nan
                continue
            vals = clean_series(df.loc[mask, field]).astype(str)
            rec[field] = float((vals != "Missing").mean() * 100)
        records.append(rec)
    comp = pd.DataFrame(records)
    comp["mean_required"] = comp[fields].mean(axis=1)
    return comp.sort_values(["mean_required", "cells"], ascending=[False, False])

def summary_stats(joint: pd.DataFrame, healthy_n: int) -> pd.DataFrame:
    source = clean_series(joint["source"]).astype(str)
    donor = clean_series(joint["donor_id"]).astype(str)
    sample = clean_series(joint["sample_batch"]).astype(str)
    study = clean_series(joint["study"]).astype(str)
    tier5 = clean_series(joint["tier_5"]).astype(str)
    disease4 = clean_series(joint["Disease_level4"]).astype(str)
    ct4 = clean_series(joint["celltype_level4"]).astype(str)
    rows = [
        ("Healthy reference cells", healthy_n),
        ("Joint atlas cells", len(joint)),
        ("Mapped disease/query cells", int((source == "Disease").sum())),
        ("Unique donors", donor[donor != "Missing"].nunique()),
        ("Unique samples", sample[sample != "Missing"].nunique()),
        ("Studies", study[study != "Missing"].nunique()),
        ("Tier 5 niches", tier5[tier5 != "Missing"].nunique()),
        ("Disease level 4 labels", disease4[disease4 != "Missing"].nunique()),
        ("Fine cell states", ct4[ct4 != "Missing"].nunique()),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])

def write_tables(summaries: dict[str, pd.DataFrame], comp: pd.DataFrame, stats: pd.DataFrame) -> None:
    OUT.mkdir(exist_ok=True)
    summaries["sample"].to_csv(OUT / "hoca_sample_qc_metrics.tsv", sep="\t", index=False)
    summaries["tier_disease_l3"].to_csv(OUT / "hoca_tier5_disease_level3_composition.tsv", sep="\t", index=False)
    summaries["tier_disease_l4"].to_csv(OUT / "hoca_tier5_disease_level4_composition.tsv", sep="\t", index=False)
    summaries["lineage_by_tier"].to_csv(OUT / "hoca_lineage_by_tier5.tsv", sep="\t", index=False)
    summaries["cell_counts"].to_csv(OUT / "hoca_celltype_disease_source_counts.tsv", sep="\t", index=False)
    comp.to_csv(OUT / "hoca_metadata_completeness_by_study.tsv", sep="\t", index=False)
    stats.to_csv(OUT / "hoca_qc_summary_stats.tsv", sep="\t", index=False)

def draw_header_cards(ax: plt.Axes, stats: pd.DataFrame) -> None:
    ax.axis("off")
    metrics = [
        ("Joint atlas", "Joint atlas cells"),
        ("Disease/query", "Mapped disease/query cells"),
        ("Donors", "Unique donors"),
        ("Samples", "Unique samples"),
        ("Studies", "Studies"),
        ("Tier 5 niches", "Tier 5 niches"),
        ("Cell states", "Fine cell states"),
    ]
    stat_map = dict(zip(stats["metric"], stats["value"]))
    xs = np.linspace(0.015, 0.985, len(metrics) + 1)
    for i, (label, key) in enumerate(metrics):
        x0, x1 = xs[i], xs[i + 1] - 0.012
        w = x1 - x0
        box = FancyBboxPatch(
            (x0, 0.18),
            w,
            0.68,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            linewidth=0.5,
            edgecolor="#D0D0D0",
            facecolor="#FAFAFA",
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        value = int(stat_map.get(key, 0))
        value_text = f"{value/1_000_000:.2f}M" if value >= 1_000_000 else f"{value:,}"
        ax.text(x0 + 0.015, 0.64, value_text, transform=ax.transAxes, fontsize=15, fontweight="bold")
        ax.text(x0 + 0.015, 0.34, label, transform=ax.transAxes, fontsize=7.4, color="#555555")

def draw_workflow(ax: plt.Axes) -> None:
    ax.axis("off")
    steps = [
        ("Data\ncuration", "Healthy reference\n+ disease cohorts"),
        ("Metadata\nharmonisation", "HOCA tier hierarchy\nsample/donor/study IDs"),
        ("QC +\nfiltering", "Counts, genes,\nmitochondrial/ribosomal metrics"),
        ("Integration", "scVI reference\nscANVI query mapping"),
        ("Annotation", "Lineage hierarchy\nfine cell states"),
    ]
    x_positions = np.linspace(0.025, 0.84, len(steps))
    colors = ["#E8F2F7", "#EAF4E0", "#FFF1CF", "#FBE3D7", "#ECE7F2"]
    for i, ((title, sub), x) in enumerate(zip(steps, x_positions)):
        box = FancyBboxPatch(
            (x, 0.30),
            0.155,
            0.46,
            boxstyle="round,pad=0.018,rounding_size=0.02",
            linewidth=0.7,
            edgecolor="#9AA6B2",
            facecolor=colors[i],
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(x + 0.077, 0.63, title, ha="center", va="center", fontsize=8.0, fontweight="bold", transform=ax.transAxes)
        ax.text(x + 0.077, 0.42, sub, ha="center", va="center", fontsize=6.7, color="#333333", transform=ax.transAxes)
        if i < len(steps) - 1:
            arrow = FancyArrowPatch(
                (x + 0.158, 0.53),
                (x_positions[i + 1] - 0.01, 0.53),
                transform=ax.transAxes,
                arrowstyle="-|>",
                mutation_scale=9,
                linewidth=0.8,
                color="#778899",
            )
            ax.add_patch(arrow)
    ax.text(
        0.02,
        0.94,
        "HOCA atlas assembly and QC logic",
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        ha="left",
        va="top",
    )
    ax.text(
        0.02,
        0.08,
        "Healthy reference -> disease mapping -> sample/study QC diagnostics.",
        transform=ax.transAxes,
        fontsize=7.4,
        color="#444444",
        ha="left",
        va="bottom",
    )

def draw_dotplot(
    ax: plt.Axes,
    data: pd.DataFrame,
    row_col: str,
    col_col: str,
    max_rows: int | None = None,
    max_cols: int | None = None,
    title: str = "",
) -> None:
    plot = data.copy()
    plot = plot[(plot[row_col] != "Missing") & (plot[col_col] != "Missing")]
    row_order = (
        plot.groupby(row_col, observed=True)["cells"].sum().sort_values(ascending=False).index.tolist()
    )
    col_order = (
        plot.groupby(col_col, observed=True)["cells"].sum().sort_values(ascending=False).index.tolist()
    )
    if max_rows:
        row_order = row_order[:max_rows]
    if max_cols:
        col_order = col_order[:max_cols]
    plot = plot[plot[row_col].isin(row_order) & plot[col_col].isin(col_order)]
    row_order = row_order[::-1]
    row_to_y = {r: i for i, r in enumerate(row_order)}
    col_to_x = {c: i for i, c in enumerate(col_order)}
    x = plot[col_col].map(col_to_x).to_numpy()
    y = plot[row_col].map(row_to_y).to_numpy()
    cells = plot["cells"].clip(lower=1).to_numpy()
    donors = plot["donors"].clip(lower=1).to_numpy()
    sizes = 12 + 105 * (np.sqrt(donors) / math.sqrt(max(donors.max(), 1)))
    sc = ax.scatter(
        x,
        y,
        s=sizes,
        c=np.log10(cells),
        cmap=DOT_CMAP,
        edgecolor="white",
        linewidth=0.35,
        alpha=0.94,
    )
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels([wrap_label(c, 13) for c in col_order], rotation=35, ha="right", fontsize=7)
    ax.set_yticks(range(len(row_order)))
    ax.set_yticklabels([wrap_label(r, 22) for r in row_order], fontsize=7.2)
    ax.set_xlim(-0.6, len(col_order) - 0.4)
    ax.set_ylim(-0.6, len(row_order) - 0.4)
    ax.grid(True, color="#EAEAEA", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.012)
    cbar.set_label("log10(cells)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    legend_vals = np.array([1, 5, 15, 40, 80])
    legend_vals = legend_vals[legend_vals <= max(donors.max(), 1)]
    if len(legend_vals) < 3:
        legend_vals = np.unique(np.clip([1, int(np.median(donors)), int(donors.max())], 1, None))
    handles = [
        ax.scatter([], [], s=12 + 105 * math.sqrt(v) / math.sqrt(max(donors.max(), 1)),
                   facecolor="#9ECAE1", edgecolor="white", linewidth=0.35)
        for v in legend_vals
    ]
    ax.legend(handles, [str(int(v)) for v in legend_vals], title="Donors", loc="upper left",
              bbox_to_anchor=(1.04, 1.0), fontsize=6.2, title_fontsize=6.6, borderaxespad=0)

def draw_umap(
    ax: plt.Axes,
    coords: np.ndarray,
    labels: pd.Series,
    palette: dict[str, str],
    title: str,
    max_points: int = 650_000,
    label_groups: bool = True,
) -> None:
    labels_clean = clean_series(labels)
    idx = stratified_indices(labels_clean, max_points=max_points, min_per_group=1400)
    lab = labels_clean.iloc[idx].astype(str).to_numpy()
    xy = coords[idx, :2]
    counts = pd.Series(lab).value_counts()
    order = counts.index.tolist()
    for group in order[::-1]:
        mask = lab == group
        color = palette.get(group, palette.get("Other", "#999999"))
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=0.32,
            c=color,
            alpha=0.36 if len(idx) > 400_000 else 0.52,
            linewidths=0,
            rasterized=True,
        )
    if label_groups:
        top = [g for g in order if g != "Missing"][:14]
        all_lab = labels_clean.astype(str).to_numpy()
        for group in top:
            mask = all_lab == group
            if mask.sum() < 100:
                continue
            center = np.nanmedian(coords[mask, :2], axis=0)
            ax.text(
                center[0],
                center[1],
                wrap_label(group, 11),
                fontsize=7.3,
                ha="center",
                va="center",
                color="#111111",
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white", alpha=0.85)],
            )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("UMAP 1", fontsize=7)
    ax.set_ylabel("UMAP 2", fontsize=7)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.35)
        spine.set_color("#DDDDDD")

def draw_stacked_bars(ax: plt.Axes, data: pd.DataFrame, title: str, max_rows: int = 13) -> None:
    d = data.copy()
    d["tier_5"] = d["tier_5"].astype(str)
    d["celltype_level2"] = d["celltype_level2"].astype(str)
    d = d[(d["tier_5"] != "Missing") & (d["celltype_level2"] != "Missing")]
    top_rows = d.groupby("tier_5", observed=True)["cells"].sum().sort_values(ascending=False).head(max_rows).index
    d = d[d["tier_5"].isin(top_rows)]
    mat = d.pivot_table(index="tier_5", columns="celltype_level2", values="cells", aggfunc="sum", fill_value=0, observed=True)
    mat = mat.loc[mat.sum(axis=1) > 0]
    mat = mat.loc[mat.sum(axis=1).sort_values(ascending=True).index]
    frac = mat.div(mat.sum(axis=1), axis=0)
    left = np.zeros(frac.shape[0])
    y = np.arange(frac.shape[0])
    cols = [c for c in frac.columns if c in LINEAGE_PALETTE] + [
        c for c in frac.columns if c not in LINEAGE_PALETTE
    ]
    plotted_cols = []
    for col in cols:
        vals = frac[col].to_numpy()
        if vals.max() < 0.012:
            continue
        ax.barh(y, vals, left=left, height=0.72, color=LINEAGE_PALETTE.get(col, "#999999"), label=col, linewidth=0)
        left += vals
        plotted_cols.append(col)
    ax.set_yticks(y)
    ax.set_yticklabels([wrap_label(i, 24) for i in frac.index], fontsize=7)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of cells", fontsize=7.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.5)
    ncol = min(4, max(1, len(plotted_cols)))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=ncol, fontsize=6.1, handlelength=0.8, columnspacing=0.7)

def draw_qc_small_multiples(fig: plt.Figure, subspec, joint: pd.DataFrame) -> list[plt.Axes]:
    metrics = [
        ("n_genes_by_counts", "Genes/cell", "Genes per cell"),
        ("total_counts", "UMIs/cell", "log10 UMIs per cell"),
        ("pct_counts_mt", "Mitochondrial %", "Mitochondrial reads (%)"),
        ("pct_counts_ribo", "Ribosomal %", "Ribosomal reads (%)"),
    ]
    source = clean_series(joint["source"]).astype(str)
    sample_idx = stratified_indices(source, 280_000, min_per_group=20_000)
    d = joint.iloc[sample_idx].copy()
    d["source_clean"] = clean_series(d["source"]).astype(str)
    gs = subspec.subgridspec(2, 2, wspace=0.35, hspace=0.52)
    axes: list[plt.Axes] = []
    for i, (metric, title, ylabel) in enumerate(metrics):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        values = []
        colors = []
        for src in ["Healthy", "Disease"]:
            vals = pd.to_numeric(d.loc[d["source_clean"] == src, metric], errors="coerce").dropna()
            vals = vals.clip(lower=vals.quantile(0.002), upper=vals.quantile(0.998))
            if metric == "total_counts":
                vals = np.log10(vals.clip(lower=1))
            values.append(vals.to_numpy())
            colors.append(SOURCE_PALETTE.get(src, "#888888"))
        parts = ax.violinplot(values, positions=[0, 1], widths=0.70, showmeans=False, showextrema=False, showmedians=False)
        for body, color in zip(parts["bodies"], colors):
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.76)
        for vals, p in zip(values, [0, 1]):
            q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
            ax.plot([p - 0.20, p + 0.20], [med, med], color="white", linewidth=1.2)
            ax.plot([p, p], [q1, q3], color="#222222", linewidth=0.7)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Healthy", "Disease"], fontsize=7)
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=5)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.grid(axis="y", color="#EEEEEE", linewidth=0.5)
        axes.append(ax)
    axes[0].text(
        -0.28,
        1.28,
        "Post-filter cell-level QC distributions",
        transform=axes[0].transAxes,
        fontsize=10.5,
        fontweight="bold",
        ha="left",
    )
    return axes

def draw_sample_qc(ax: plt.Axes, sample: pd.DataFrame) -> None:
    src = sample["source"].astype(str)
    colors = src.map(lambda x: SOURCE_PALETTE.get(x, "#7F7F7F")).to_numpy()
    sizes = 18 + 130 * (
        np.sqrt(sample["median_pct_mt"].clip(lower=0.1))
        / np.sqrt(max(sample["median_pct_mt"].max(), 0.1))
    )
    ax.scatter(
        np.log10(sample["n_cells"].clip(lower=1)),
        sample["median_n_genes"],
        s=sizes,
        c=colors,
        edgecolor="white",
        linewidth=0.45,
        alpha=0.82,
    )
    flagged = sample[sample["n_flags"] > 0].copy()
    flagged["rank"] = (
        flagged["n_flags"] * 10
        + flagged["median_pct_mt"].rank(pct=True)
        + (1 - flagged["median_n_genes"].rank(pct=True))
    )
    for _, row in flagged.sort_values("rank", ascending=False).head(12).iterrows():
        label = row["sample_batch"]
        if len(str(label)) > 16:
            label = str(label)[:15] + "..."
        ax.text(
            math.log10(max(row["n_cells"], 1)) + 0.015,
            row["median_n_genes"] + 55,
            label,
            fontsize=5.7,
            color="#333333",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white", alpha=0.9)],
        )
    ax.set_xlabel("log10(cells per sample)", fontsize=7.5)
    ax.set_ylabel("Median genes per cell", fontsize=7.5)
    ax.set_title("Sample-level QC map", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(color="#EEEEEE", linewidth=0.5)
    handles = [
        ax.scatter([], [], s=45, c=SOURCE_PALETTE["Healthy"], edgecolor="white", label="Healthy"),
        ax.scatter([], [], s=45, c=SOURCE_PALETTE["Disease"], edgecolor="white", label="Disease"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7)
    ax.text(
        0.02,
        0.97,
        "Point size: median mitochondrial %",
        transform=ax.transAxes,
        fontsize=6.5,
        color="#555555",
        va="top",
    )

def draw_completeness_heatmap(ax: plt.Axes, comp: pd.DataFrame, max_studies: int = 36) -> None:
    fields = [
        "donor_id",
        "sample_batch",
        "sample_collection_site",
        "sample_collection_method",
        "sample_preservation_method",
        "sampled_site_condition",
        "tier_3",
        "tier_5",
        "Disease_level4",
        "age_group",
        "sample_sex",
        "sex_ontology_term",
        "assay_ontology_term_id",
        "sequencing_platform",
        "reference_genome",
        "library_preparation_batch",
    ]
    c = comp.sort_values("cells", ascending=False).head(max_studies).copy()
    mat = c[fields].to_numpy(dtype=float)
    im = ax.imshow(mat, aspect="auto", interpolation="nearest", vmin=0, vmax=100, cmap=HEAT_CMAP)
    ax.set_xticks(range(len(fields)))
    ax.set_xticklabels([wrap_label(f.replace("_", " "), 12) for f in fields], rotation=45, ha="right", fontsize=6.4)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([wrap_label(s, 28) for s in c["study"]], fontsize=6.4)
    ax.set_title("Metadata completeness by study", fontsize=10.5, fontweight="bold", pad=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = inset_axes(ax, width="2.5%", height="42%", loc="lower right", borderpad=0.5)
    cb = plt.colorbar(im, cax=cax)
    cb.set_label("% complete", fontsize=6.4)
    cb.ax.tick_params(labelsize=6)

def draw_confidence(ax: plt.Axes, joint: pd.DataFrame) -> None:
    if "scanvi_maxprob" not in joint or not pd.to_numeric(
        joint["scanvi_maxprob"], errors="coerce"
    ).notna().any():
        ax.axis("off")
        ax.text(0.5, 0.5, "scANVI confidence fields not found", ha="center", va="center")
        return
    source = clean_series(joint["source"]).astype(str)
    disease = clean_series(joint["Disease_level4"]).astype(str)
    query = source == "Disease"
    idx_pool = np.flatnonzero(query.to_numpy())
    if len(idx_pool) > 350_000:
        idx = RNG.choice(idx_pool, size=350_000, replace=False)
    else:
        idx = idx_pool
    d = pd.DataFrame(
        {
            "disease": disease.iloc[idx].to_numpy(),
            "scanvi": pd.to_numeric(joint["scanvi_maxprob"].iloc[idx], errors="coerce").to_numpy(),
            "entropy": pd.to_numeric(joint["scanvi_entropy"].iloc[idx], errors="coerce").to_numpy(),
        }
    ).dropna()
    order = d.groupby("disease")["scanvi"].median().sort_values(ascending=True).index.tolist()
    order = [o for o in order if o != "Missing"][:14]
    values = [d.loc[d["disease"] == o, "scanvi"].to_numpy() for o in order]
    parts = ax.violinplot(values, positions=np.arange(len(order)), widths=0.75, showextrema=False, showmedians=False)
    for body in parts["bodies"]:
        body.set_facecolor("#8DA0CB")
        body.set_edgecolor("none")
        body.set_alpha(0.78)
    for i, vals in enumerate(values):
        q1, med, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
        ax.plot([i - 0.22, i + 0.22], [med, med], color="white", linewidth=1.2)
        ax.plot([i, i], [q1, q3], color="#222222", linewidth=0.75)
    ax.axhline(0.75, color="#B2182B", linewidth=0.8, linestyle="--")
    ax.text(0.01, 0.76, "0.75", transform=ax.get_yaxis_transform(), fontsize=6, color="#B2182B", va="bottom")
    ax.set_ylim(0, 1.03)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([wrap_label(o, 12) for o in order], rotation=35, ha="right", fontsize=6.4)
    ax.set_ylabel("scANVI max probability", fontsize=7.5)
    ax.set_title("Disease-query annotation confidence", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y", color="#EEEEEE", linewidth=0.5)

def draw_source_disease_bars(ax: plt.Axes, joint: pd.DataFrame) -> None:
    d = pd.DataFrame(
        {
            "source": clean_series(joint["source"]).astype(str),
            "disease_l1": clean_series(joint["Disease_level1"]).astype(str),
        }
    )
    tab = d.value_counts(["source", "disease_l1"]).rename("cells").reset_index()
    mat = tab.pivot_table(index="source", columns="disease_l1", values="cells", fill_value=0)
    mat = mat.reindex(["Healthy", "Disease"]).fillna(0)
    frac = mat.div(mat.sum(axis=1), axis=0)
    left = np.zeros(frac.shape[0])
    for col in frac.columns:
        ax.barh(
            np.arange(frac.shape[0]),
            frac[col],
            left=left,
            color=DISEASE_L1_PALETTE.get(col, "#999999"),
            label=col,
            height=0.55,
        )
        left += frac[col].to_numpy()
    ax.set_yticks(np.arange(frac.shape[0]))
    ax.set_yticklabels(frac.index, fontsize=7.3)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Fraction of cells", fontsize=7.5)
    ax.set_title("Source and disease-class balance", fontsize=9.0, fontweight="bold", pad=7)
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.46), ncol=3, fontsize=6.5)

def draw_healthy_condition(ax: plt.Axes, healthy: pd.DataFrame) -> None:
    condition = clean_series(healthy["sampled_site_condition"]).astype(str)
    disease5 = clean_series(healthy["Disease_level5"]).astype(str)
    tab = pd.DataFrame({"condition": condition, "disease5": disease5})
    counts = tab.value_counts(["condition", "disease5"]).rename("cells").reset_index()
    top_d5 = counts.groupby("disease5")["cells"].sum().sort_values(ascending=False).head(6).index.tolist()
    counts = counts[counts["disease5"].isin(top_d5)]
    mat = counts.pivot_table(index="condition", columns="disease5", values="cells", fill_value=0)
    mat = mat.loc[mat.sum(axis=1).sort_values(ascending=True).index]
    left = np.zeros(mat.shape[0])
    colors = ["#2C7BB6", "#ABD9E9", "#FDAE61", "#D7191C", "#7570B3", "#66A61E"]
    for i, col in enumerate(mat.columns):
        vals = mat[col].to_numpy()
        ax.barh(np.arange(mat.shape[0]), vals, left=left, color=colors[i % len(colors)], height=0.64, label=col)
        left += vals
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels([wrap_label(x, 20) for x in mat.index], fontsize=7.2)
    ax.set_xlabel("Cells in healthy reference", fontsize=7.5)
    ax.set_title("Healthy reference provenance check", fontsize=10.5, fontweight="bold", pad=8)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))
    ax.grid(axis="x", color="#EEEEEE", linewidth=0.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.48), ncol=2, fontsize=6.3)

def build_main_figure(
    joint: pd.DataFrame,
    healthy: pd.DataFrame,
    joint_umap: np.ndarray,
    healthy_umap: np.ndarray,
    summaries: dict[str, pd.DataFrame],
    comp: pd.DataFrame,
    stats: pd.DataFrame,
) -> None:
    pdf_path = OUT / "HOCA_Figure1_QC.pdf"
    png_paths = [
        OUT / "HOCA_Figure1_QC_page1.png",
        OUT / "HOCA_Figure1_QC_page2.png",
        OUT / "HOCA_Figure1_QC_page3.png",
        OUT / "HOCA_Figure1_QC_page4.png",
        OUT / "HOCA_Figure1_QC_page5.png",
        OUT / "HOCA_Figure1_QC_page6.png",
    ]

    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(15.8, 9.0), constrained_layout=False)
        gs = GridSpec(9, 14, figure=fig, left=0.135, right=0.985, top=0.90, bottom=0.08, wspace=0.86, hspace=0.90)
        ax_cards = fig.add_subplot(gs[0:1, :])
        draw_header_cards(ax_cards, stats)
        ax_flow = fig.add_subplot(gs[1:4, 0:8])
        panel_label(ax_flow, "a", -0.04, 1.03)
        draw_workflow(ax_flow)
        ax_bar = fig.add_subplot(gs[1:4, 8:11])
        panel_label(ax_bar, "b", -0.12, 1.04)
        draw_source_disease_bars(ax_bar, joint)
        ax_umap = fig.add_subplot(gs[1:9, 11:14])
        panel_label(ax_umap, "c", -0.08, 1.03)
        draw_umap(
            ax_umap,
            joint_umap,
            joint["celltype_level2"],
            LINEAGE_PALETTE,
            "Joint atlas by broad lineage",
            max_points=700_000,
        )
        ax_stack = fig.add_subplot(gs[4:9, 0:11])
        panel_label(ax_stack, "d", -0.035, 1.04)
        draw_stacked_bars(
            ax_stack,
            summaries["lineage_by_tier"],
            "Lineage composition of major HOCA niches",
            max_rows=10,
        )
        fig.suptitle("HOCA single-cell atlas composition and reference mapping QC", x=0.045, y=0.975, ha="left", fontsize=13.5, fontweight="bold")
        fig.text(0.985, 0.018, "Generated from h5ad obs/obsm fields; UMAP scatter is rasterized for compact vector output.", ha="right", fontsize=6.1, color="#666666")
        pdf.savefig(fig)
        fig.savefig(png_paths[0])
        plt.close(fig)

        fig = plt.figure(figsize=(15.8, 9.0), constrained_layout=False)
        gs = GridSpec(1, 1, figure=fig, left=0.20, right=0.83, top=0.88, bottom=0.18)
        ax_dot = fig.add_subplot(gs[0, 0])
        panel_label(ax_dot, "a", -0.10, 1.04)
        draw_dotplot(
            ax_dot,
            summaries["tier_disease_l3"],
            "tier_5",
            "disease_level3",
            max_rows=24,
            max_cols=9,
            title="Cells and donors across HOCA niches and disease classes",
        )
        fig.suptitle("Niche and disease coverage", x=0.045, y=0.965, ha="left", fontsize=13.5, fontweight="bold")
        pdf.savefig(fig)
        fig.savefig(png_paths[1])
        plt.close(fig)

        fig = plt.figure(figsize=(15.8, 9.0), constrained_layout=False)
        gs = GridSpec(8, 14, figure=fig, left=0.055, right=0.985, top=0.90, bottom=0.10, wspace=0.72, hspace=0.85)
        axes_qc = draw_qc_small_multiples(fig, gs[0:4, 0:6], joint)
        panel_label(axes_qc[0], "a", -0.22, 1.28)
        ax_s = fig.add_subplot(gs[0:4, 6:14])
        panel_label(ax_s, "b", -0.06, 1.04)
        draw_sample_qc(ax_s, summaries["sample"])
        ax_conf = fig.add_subplot(gs[4:8, 0:8])
        panel_label(ax_conf, "c", -0.06, 1.04)
        draw_confidence(ax_conf, joint)
        ax_note = fig.add_subplot(gs[4:8, 8:14])
        panel_label(ax_note, "d", -0.07, 1.04)
        ax_note.axis("off")
        flagged = summaries["sample"].query("n_flags > 0").copy()
        total_samples = len(summaries["sample"])
        text = (
            f"Sample QC flags: {len(flagged)}/{total_samples} samples have at least one robust outlier flag. "
            "Diagnostic flags: low cell count, low median genes, high mitochondrial fraction, "
            "high LowQ fraction, or low scANVI confidence in disease-query samples. See hoca_sample_qc_metrics.tsv."
        )
        ax_note.text(0.02, 0.70, "Interpretation note", fontsize=10.5, fontweight="bold", transform=ax_note.transAxes)
        ax_note.text(0.02, 0.42, textwrap.fill(text, 95), fontsize=8, color="#333333", transform=ax_note.transAxes, va="top")
        fig.suptitle("Cell- and sample-level QC diagnostics", x=0.045, y=0.975, ha="left", fontsize=13.5, fontweight="bold")
        pdf.savefig(fig)
        fig.savefig(png_paths[2])
        plt.close(fig)

        fig = plt.figure(figsize=(15.8, 9.2), constrained_layout=False)
        gs = GridSpec(1, 1, figure=fig, left=0.18, right=0.965, top=0.88, bottom=0.23)
        ax_c = fig.add_subplot(gs[0, 0])
        panel_label(ax_c, "a", -0.075, 1.04)
        draw_completeness_heatmap(ax_c, comp, max_studies=45)
        fig.suptitle("Metadata completeness by study", x=0.045, y=0.965, ha="left", fontsize=13.5, fontweight="bold")
        pdf.savefig(fig)
        fig.savefig(png_paths[3])
        plt.close(fig)

        fig = plt.figure(figsize=(15.8, 8.4), constrained_layout=False)
        gs = GridSpec(1, 16, figure=fig, left=0.055, right=0.965, top=0.86, bottom=0.24, wspace=0.90)
        ax_hu = fig.add_subplot(gs[0, 0:6])
        panel_label(ax_hu, "a", -0.06, 1.04)
        draw_umap(
            ax_hu,
            healthy_umap,
            healthy["celltype_level2"],
            LINEAGE_PALETTE,
            "Healthy reference UMAP by broad lineage",
            max_points=420_000,
        )
        h_tmp = healthy.copy()
        h_tmp["tier_5_clean"] = clean_series(h_tmp["tier_5"])
        h_tmp["study_clean"] = clean_series(h_tmp["study"])
        h_tmp["donor_id_clean"] = clean_series(h_tmp["donor_id"])
        h_dot = (
            h_tmp.groupby(["tier_5_clean", "study_clean"], observed=True)
            .agg(cells=("celltype_level2", "size"), donors=("donor_id_clean", lambda x: x[x.astype(str) != "Missing"].nunique()))
            .reset_index()
            .rename(columns={"tier_5_clean": "tier_5", "study_clean": "study"})
        )
        ax_hd = fig.add_subplot(gs[0, 6:16])
        panel_label(ax_hd, "b", -0.05, 1.04)
        draw_dotplot(
            ax_hd,
            h_dot,
            "tier_5",
            "study",
            max_rows=18,
            max_cols=18,
            title="Healthy reference coverage across studies and Tier 5 niches",
        )
        fig.suptitle("Healthy HOCA reference coverage", x=0.045, y=0.972, ha="left", fontsize=13.5, fontweight="bold")
        pdf.savefig(fig)
        fig.savefig(png_paths[4])
        plt.close(fig)

        fig = plt.figure(figsize=(15.8, 7.2), constrained_layout=False)
        gs = GridSpec(1, 16, figure=fig, left=0.055, right=0.975, top=0.82, bottom=0.22, wspace=0.80)
        ax_cond = fig.add_subplot(gs[0, 0:6])
        panel_label(ax_cond, "c", -0.06, 1.04)
        draw_healthy_condition(ax_cond, healthy)
        ax_line = fig.add_subplot(gs[0, 6:16])
        panel_label(ax_line, "d", -0.05, 1.04)
        healthy_lineage = (
            h_tmp.assign(celltype_level2_clean=clean_series(h_tmp["celltype_level2"]))
            .groupby(["tier_5_clean", "celltype_level2_clean"], observed=True)
            .size()
            .rename("cells")
            .reset_index()
            .rename(columns={"tier_5_clean": "tier_5", "celltype_level2_clean": "celltype_level2"})
        )
        draw_stacked_bars(ax_line, healthy_lineage, "Healthy reference lineage composition", max_rows=11)
        fig.suptitle("Healthy HOCA reference provenance and lineage balance", x=0.045, y=0.955, ha="left", fontsize=13.5, fontweight="bold")
        pdf.savefig(fig)
        fig.savefig(png_paths[5])
        plt.close(fig)

    print(f"Wrote {pdf_path}")
    for p in png_paths:
        print(f"Wrote {p}")

def build_level4_dotplot(summaries: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=(18.2, 11.5))
    ax = fig.add_subplot(111)
    draw_dotplot(
        ax,
        summaries["tier_disease_l4"],
        "tier_5",
        "disease_level4",
        max_rows=28,
        max_cols=20,
        title="Detailed HOCA Tier 5 niche coverage by Disease level 4",
    )
    panel_label(ax, "Supplementary composition", -0.06, 1.04)
    fig.savefig(OUT / "HOCA_Tier5_by_DiseaseLevel4_dotplot.pdf", bbox_inches="tight")
    fig.savefig(OUT / "HOCA_Tier5_by_DiseaseLevel4_dotplot.png", bbox_inches="tight", dpi=450)
    plt.close(fig)

def main() -> None:
    setup_matplotlib()
    OUT.mkdir(exist_ok=True)

    joint_cols = [
        "source",
        "study",
        "dataset_name",
        "donor_id",
        "sample_batch",
        "sample_id_raw",
        "sample_collection_site",
        "sample_collection_method",
        "sample_preservation_method",
        "sampled_site_condition",
        "tier_3",
        "tier_5",
        "tissue",
        "Disease_level1",
        "Disease_level3",
        "Disease_level4",
        "age_group",
        "sample_sex",
        "sex_ontology_term",
        "assay_ontology_term_id",
        "sequencing_platform",
        "reference_genome",
        "library_preparation_batch",
        "library_sequencing_run",
        "cell_enrichment",
        "celltype_level1",
        "celltype_level2",
        "celltype_level3",
        "celltype_level4",
        "n_genes_by_counts",
        "total_counts",
        "pct_counts_mt",
        "pct_counts_ribo",
        "scanvi_maxprob",
        "scanvi_entropy",
        "knn_maxprob",
        "knn_uncertainty",
    ]
    healthy_cols = [
        "study",
        "dataset_name",
        "donor_id",
        "sample_batch",
        "sample_id_raw",
        "sampled_site_condition",
        "tier_3",
        "tier_5",
        "tissue",
        "Disease_level5",
        "celltype_level1",
        "celltype_level2",
        "celltype_level3",
        "celltype_level4",
        "n_genes_by_counts",
        "total_counts",
        "pct_counts_mt",
        "pct_counts_ribo",
    ]

    print("Reading joint obs columns...")
    joint = read_obs_columns(JOINT_H5AD, joint_cols)
    print(f"Joint obs loaded: {joint.shape}")
    print("Reading healthy obs columns...")
    healthy = read_obs_columns(HEALTHY_H5AD, healthy_cols)
    print(f"Healthy obs loaded: {healthy.shape}")
    print("Reading UMAP coordinates...")
    joint_umap_key, joint_umap = read_obsm(JOINT_H5AD, ["X_umap_fixed", "X_umap"])
    healthy_umap_key, healthy_umap = read_obsm(HEALTHY_H5AD, ["X_umap", "X_umap_fixed"])
    print(f"Joint UMAP: {joint_umap_key} {joint_umap.shape}; healthy UMAP: {healthy_umap_key} {healthy_umap.shape}")
    joint, joint_umap = drop_excluded_sample_conditions(joint, "joint", joint_umap)
    healthy, healthy_umap = drop_excluded_sample_conditions(healthy, "healthy-only", healthy_umap)

    print("Building summaries...")
    summaries = build_joint_summaries(joint)
    comp = metadata_completeness(joint)
    stats = summary_stats(joint, len(healthy))
    write_tables(summaries, comp, stats)

    print("Drawing figures...")
    build_main_figure(joint, healthy, joint_umap, healthy_umap, summaries, comp, stats)
    build_level4_dotplot(summaries)
    print("Done.")

if __name__ == "__main__":
    main()
