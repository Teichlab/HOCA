#!/usr/bin/env python3

"""CD8 T canonical eight-program disease radar.

Gene expression is z-scored across the included CD8 T cells, program scores are
averaged per cell, then summarized at sample and disease level. The programs are
predefined canonical CD8 T marker panels.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(f"{HOCA_DATA}/disease_abundance")
OUT_ROOT = ROOT / "CD8T_include_sorted"
FIG = OUT_ROOT / "figures"
TAB = OUT_ROOT / "tables"
RES = OUT_ROOT / "results"
for p in [FIG, TAB, RES]:
    p.mkdir(parents=True, exist_ok=True)

CD8_H5AD = Path(f"{HOCA_DATA}/cell_proportion/results_cd8_disease_gradient/processed/cd8_subset_no_9_7.h5ad")
SAMPLE_MAP = ROOT / "contrast_design" / "all_disease_tissue_matched_sample_map.tsv"
HEALTHY_SAMPLE_TABLE = Path(
    f"{HOCA_DATA}/cell_proportion/"
    "results_cd8_disease_gradient/cd8_inflammation_tumor_programs/"
    "tables/sample_level_cd8_program_scores.csv"
)
GENE_TABLE = ROOT / "results" / "CD8T_canonical8_program_gene_functions.tsv"

OUT_PREFIX = "CD8T_canonical8_radar_expanded"
HEALTHY_LABEL = "Healthy"

SHOW_N_IN_TITLE = False
RADAR_NCOLS = 4
RADAR_FIG_COL_WIDTH = 2.38
RADAR_FIG_ROW_HEIGHT = 2.36
RADAR_TITLE_SIZE = 9.4
RADAR_TITLE_PAD = 8
RADAR_ADJUST = {
    "left": 0.025,
    "right": 0.99,
    "bottom": 0.035,
    "top": 0.945,
    "wspace": 0.12,
    "hspace": 0.24,
}

DISEASE_ORDER = [
    HEALTHY_LABEL,
    "Leukoplakia",
    "OLP",
    "OSF",
    "OSCC",
    "OPSCC",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
]

PALETTE = {
    HEALTHY_LABEL: "#3B3B3B",
    "Leukoplakia": "#D7A22A",
    "OLP": "#5B4BA8",
    "OSF": "#B85C38",
    "OSCC": "#E64B35",
    "OPSCC": "#8B1E5A",
    "Pemphigoid": "#2B8CBE",
    "Pemphigus": "#E377C2",
    "Gingivitis": "#1B9E77",
    "Periodontitis": "#66A61E",
    "Apical Periodontitis": "#56B4E9",
}

PROGRAM_LABEL = {
    "Cytotoxic/effector": "Cytotoxic",
    "IFN-stimulated": "IFN",
    "Exhaustion/checkpoint": "Checkpoint",
    "Resident/retention": "Resident",
    "Trafficking receptors": "Trafficking receptors",
    "Proliferation": "Cycling",
    "Naive/CM-memory": "Naive/CM memory",
    "TCR/co-stimulation": "TCR/co-stim",
}


def setup_plotting() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.85,
        }
    )


def sem(s: pd.Series) -> float:
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def load_programs() -> tuple[list[tuple[str, str]], dict[str, list[str]], pd.DataFrame]:
    genes = pd.read_csv(GENE_TABLE, sep="\t")
    modules = genes[["module"]].drop_duplicates()["module"].tolist()
    programs = [(PROGRAM_LABEL.get(m, m), m) for m in modules]
    gene_sets = {m: genes.loc[genes["module"].eq(m), "gene"].astype(str).str.upper().tolist() for m in modules}
    return programs, gene_sets, genes


def sample_display_map() -> pd.DataFrame:
    smap = pd.read_csv(SAMPLE_MAP, sep="\t")
    disease = smap.loc[
        smap["analysis_group_type"].eq("Disease"),
        ["sample_batch", "analysis_label", "display_label", "panel", "dataset_name"],
    ].drop_duplicates("sample_batch")

    scores = pd.read_csv(HEALTHY_SAMPLE_TABLE)
    healthy = scores.loc[
        scores["disease_display"].eq("Healthy"), ["sample_batch", "dataset_name"]
    ].drop_duplicates("sample_batch")
    healthy["display_label"] = HEALTHY_LABEL
    healthy["analysis_label"] = HEALTHY_LABEL
    healthy["panel"] = "Healthy reference"
    healthy.to_csv(TAB / f"{OUT_PREFIX}_healthy_reference_samples.tsv", sep="\t", index=False)

    out = pd.concat(
        [healthy[["sample_batch", "analysis_label", "display_label", "panel", "dataset_name"]], disease],
        ignore_index=True,
    ).drop_duplicates("sample_batch")
    return out.loc[out["display_label"].isin(DISEASE_ORDER)].copy()


def load_cells(program_gene_sets: dict[str, list[str]]) -> pd.DataFrame:
    smap = sample_display_map()
    adata = ad.read_h5ad(CD8_H5AD, backed="r")

    obs_cols = ["sample_batch", "dataset_name", "Disease_level4", "disease_std", "celltype_level4", "tissue_free_text", "tissue"]
    obs_cols = [c for c in obs_cols if c in adata.obs.columns]
    obs = adata.obs[obs_cols].copy()
    obs["obs_name"] = obs.index.astype(str)
    obs = obs.merge(smap, on=["sample_batch", "dataset_name"], how="inner", suffixes=("", "_map"))
    obs = obs.loc[obs["display_label"].isin(DISEASE_ORDER)].copy()
    obs["display_label"] = pd.Categorical(obs["display_label"], DISEASE_ORDER, ordered=True)

    included_healthy = (
        obs.loc[obs["display_label"].astype(str).eq(HEALTHY_LABEL)]
        .groupby(["sample_batch", "dataset_name"], observed=True)
        .agg(
            n_cd8_cells=("obs_name", "size"),
            tissues=("tissue", lambda x: ";".join(sorted(set(map(str, x))))),
            tissue_free_text=("tissue_free_text", lambda x: ";".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    included_healthy.to_csv(TAB / f"{OUT_PREFIX}_healthy_reference_samples_included.tsv", sep="\t", index=False)

    requested = sorted(set(g for genes in program_gene_sets.values() for g in genes))
    gene_to_var = {str(g).upper(): str(g) for g in adata.var_names}
    matched = [gene_to_var[g] for g in requested if g in gene_to_var]
    pd.DataFrame({"requested_gene": requested, "matched_var_name": [gene_to_var.get(g, "") for g in requested]}).to_csv(
        TAB / f"{OUT_PREFIX}_marker_genes_used.tsv", sep="\t", index=False
    )

    X = adata[obs["obs_name"].tolist(), matched].X
    if sparse.issparse(X):
        X = X.toarray()
    expr = pd.DataFrame(np.asarray(X, dtype=np.float32), columns=[m.upper() for m in matched], index=obs.index)

    z = expr.copy()
    for g in z.columns:
        sd = z[g].std(ddof=0)
        z[g] = (z[g] - z[g].mean()) / sd if np.isfinite(sd) and sd > 0 else np.nan

    for module, genes in program_gene_sets.items():
        present = [g for g in genes if g in z.columns]
        obs[module] = z[present].mean(axis=1) if present else np.nan

    adata.file.close()
    obs.to_csv(TAB / f"{OUT_PREFIX}_cell_program_metadata.tsv.gz", sep="\t", index=False)
    return obs


def summarize_samples(cells: pd.DataFrame, modules: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample = (
        cells.groupby(["sample_batch", "display_label"], observed=True)
        .agg(
            **{m: (m, "mean") for m in modules},
            n_cd8_cells=("obs_name", "size"),
            dataset_name=("dataset_name", "first"),
            panel=("panel", "first"),
        )
        .reset_index()
    )
    sample.to_csv(TAB / f"{OUT_PREFIX}_sample_level_scores.tsv", sep="\t", index=False)

    mean = sample.groupby("display_label", observed=True)[modules].mean().reindex([d for d in DISEASE_ORDER if d in set(sample["display_label"].astype(str))])
    stderr = sample.groupby("display_label", observed=True)[modules].agg(sem).reindex(mean.index)
    n = sample.groupby("display_label", observed=True).agg(n_samples=("sample_batch", "nunique"), median_cd8_cells=("n_cd8_cells", "median")).reindex(mean.index)

    mean.to_csv(TAB / f"{OUT_PREFIX}_disease_mean_scores.tsv", sep="\t")
    stderr.to_csv(TAB / f"{OUT_PREFIX}_disease_sem_scores.tsv", sep="\t")
    n.to_csv(TAB / f"{OUT_PREFIX}_disease_sample_counts.tsv", sep="\t")
    return sample, mean, stderr


def scale_scores(mean: pd.DataFrame, stderr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scaled = mean.copy()
    scaled_sem = stderr.copy()
    for col in mean.columns:
        lo, hi = mean[col].min(), mean[col].max()
        denom = hi - lo
        if not np.isfinite(denom) or denom == 0:
            scaled[col] = 0.0
            scaled_sem[col] = 0.0
        else:
            scaled[col] = (mean[col] - lo) / denom
            scaled_sem[col] = stderr[col] / denom
    return scaled, scaled_sem


def plot_radar(sample: pd.DataFrame, mean: pd.DataFrame, stderr: pd.DataFrame, programs: list[tuple[str, str]]) -> None:
    labels = [p[0] for p in programs]
    modules = [p[1] for p in programs]
    scaled, scaled_sem = scale_scores(mean, stderr)
    lower = (scaled - scaled_sem).clip(0, 1)
    upper = (scaled + scaled_sem).clip(0, 1)

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    closed = np.r_[angles, angles[0]]
    order = mean.index.astype(str).tolist()
    ncols = RADAR_NCOLS
    nrows = int(np.ceil(len(order) / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(RADAR_FIG_COL_WIDTH * ncols, RADAR_FIG_ROW_HEIGHT * nrows),
        subplot_kw={"projection": "polar"},
    )
    axes = np.ravel(axes)
    for ax, disease in zip(axes, order):
        vals = scaled.loc[disease, modules].astype(float).to_numpy()
        low = lower.loc[disease, modules].astype(float).to_numpy()
        high = upper.loc[disease, modules].astype(float).to_numpy()
        color = PALETTE.get(disease, "#777777")
        n_samples = sample.loc[sample["display_label"].astype(str).eq(disease), "sample_batch"].nunique()

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.fill_between(closed, np.r_[low, low[0]], np.r_[high, high[0]], color=color, alpha=0.16, lw=0)
        ax.plot(closed, np.r_[vals, vals[0]], color=color, lw=1.65)
        ax.scatter(angles, vals, s=14, color=color, edgecolor="white", linewidth=0.42, zorder=4)
        ax.set_xticks(angles)
        ax.set_xticklabels([])
        for angle, label in zip(angles, labels):
            plot_label = label.replace("Trafficking receptors", "Trafficking\nreceptors").replace("Naive/CM memory", "Naive/CM\nmemory")
            ax.text(
                angle,
                0.93,
                plot_label,
                fontsize=5.3,
                color="#222222",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.66),
            )
        ax.set_yticks([0.33, 0.67, 1.0])
        ax.set_yticklabels([])
        ax.set_ylim(0, 1.05)
        ax.grid(color="#C9C9C9", lw=0.52)
        ax.spines["polar"].set_color("#AFAFAF")
        ax.spines["polar"].set_linewidth(0.6)
        title = f"{disease}\nn={n_samples}" if SHOW_N_IN_TITLE else str(disease)
        ax.set_title(title, fontsize=RADAR_TITLE_SIZE, color=color, fontweight="bold", pad=RADAR_TITLE_PAD)

    for ax in axes[len(order) :]:
        ax.axis("off")
    fig.subplots_adjust(**RADAR_ADJUST)
    fig.savefig(FIG / f"{OUT_PREFIX}_pub.pdf", bbox_inches="tight", transparent=True)
    fig.savefig(FIG / f"{OUT_PREFIX}_pub.png", bbox_inches="tight", dpi=430, transparent=True)
    plt.close(fig)

    scaled.to_csv(TAB / f"{OUT_PREFIX}_disease_scaled_scores_for_radar.tsv", sep="\t")


def write_summary(mean: pd.DataFrame, sample: pd.DataFrame, programs: list[tuple[str, str]]) -> None:
    rows = []
    healthy = HEALTHY_LABEL if HEALTHY_LABEL in mean.index else None
    for display, module in programs:
        ranked = mean[module].sort_values(ascending=False)
        for rank, (disease, value) in enumerate(ranked.head(6).items(), start=1):
            rows.append(
                {
                    "program_label": display,
                    "module": module,
                    "rank": rank,
                    "display_label": disease,
                    "mean_score": value,
                    "delta_vs_healthy_ref": value - mean.loc[healthy, module] if healthy is not None else np.nan,
                    "n_samples": int(sample.loc[sample["display_label"].astype(str).eq(str(disease)), "sample_batch"].nunique()),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(TAB / f"{OUT_PREFIX}_top_disease_by_program.tsv", sep="\t", index=False)


def main() -> None:
    setup_plotting()
    programs, gene_sets, gene_table = load_programs()
    gene_table.to_csv(TAB / f"{OUT_PREFIX}_program_gene_sets.tsv", sep="\t", index=False)
    cells = load_cells(gene_sets)
    modules = [p[1] for p in programs]
    sample, mean, stderr = summarize_samples(cells, modules)
    plot_radar(sample, mean, stderr, programs)
    write_summary(mean, sample, programs)
    print(f"Wrote {FIG / f'{OUT_PREFIX}_pub.pdf'}")


if __name__ == "__main__":
    main()
