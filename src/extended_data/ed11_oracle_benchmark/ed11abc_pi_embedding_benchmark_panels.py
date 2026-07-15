#!/usr/bin/env python
"""ED Fig. 11: how the embeddings compare on the peri-implantitis query.

Panels a and b score every embedding on the query; panel c shows the endothelial
compartment under each of them.
"""

from __future__ import annotations
import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from scipy.stats import sem
import scanpy as sc


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
OUTDIR = Path(f"{HOCA_DATA}/scGPT/reports/Figure6")
PREFIX = OUTDIR / "Figure6_PI_embedding_method_benchmark"
METHOD_LABELS = {
    "PCA_HVG": "PCA",
    "Harmony_PCA": "Harmony",
    "Scanorama": "Scanorama",
    "Seurat_RPCA": "Seurat RPCA",
    "scVI": "scVI",
    "public_scGPT": "public scGPT",
    "oral_scGPT_unsupervised": "oral scGPT\n(adaptation only)",
    "oral_adapted_scGPT": "ORACLE*",
    "BBKNN_graph": "BBKNN",
}
METHOD_ORDER_EMB = ["PCA_HVG", "Harmony_PCA", "Scanorama", "Seurat_RPCA", "scVI", "public_scGPT", "oral_scGPT_unsupervised", "oral_adapted_scGPT"]
METHOD_ORDER_ALL = METHOD_ORDER_EMB + ["BBKNN_graph"]
COLORS = {
    "PCA_HVG": "#9e9e9e",
    "Harmony_PCA": "#74a9cf",
    "Scanorama": "#9ecae1",
    "Seurat_RPCA": "#bcbddc",
    "scVI": "#fdae6b",
    "public_scGPT": "#9c9ede",
    "oral_scGPT_unsupervised": "#6b6ecf",
    "oral_adapted_scGPT": "#393b79",
    "BBKNN_graph": "#74c476",
}
TRADEOFF_LABEL_METHODS = {"public_scGPT", "oral_adapted_scGPT", "Seurat_RPCA", "Harmony_PCA", "BBKNN_graph"}
def stars(p: float) -> str:
    if pd.isna(p):
        return "n.s."
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."
def violin_box(ax, values: list[np.ndarray], colors: list[str]) -> None:
    positions = np.arange(len(values))
    parts = ax.violinplot(values, positions=positions, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(1.1)
        body.set_alpha(0.18)
    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.28,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.0},
        whiskerprops={"color": "#333333", "linewidth": 0.8},
        capprops={"color": "#333333", "linewidth": 0.8},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.8)
    rng = np.random.default_rng(20260521)
    for i, (arr, color) in enumerate(zip(values, colors)):
        jitter = rng.normal(0, 0.045, size=len(arr))
        ax.scatter(np.full(len(arr), i) + jitter, arr, s=13, color=color, edgecolor="#222222", linewidth=0.25, alpha=0.72, zorder=4)
def plot_biology(bio: pd.DataFrame, tests: pd.DataFrame) -> None:
    metrics = [
        ("level3_silhouette", "Level3 silhouette"),
        ("level3_knn15_purity", "Level3 kNN15 purity"),
        ("level3_knn50_purity", "Level3 kNN50 purity"),
        ("level4_silhouette", "Level4 silhouette"),
        ("level4_knn15_purity", "Level4 kNN15 purity"),
        ("level4_knn50_purity", "Level4 kNN50 purity"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.9), constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, metrics):
        sub = bio[bio["metric"].eq(metric)]
        values = [sub[sub["method"].eq(m)]["value"].to_numpy() for m in METHOD_ORDER_EMB]
        violin_box(ax, values, [COLORS[m] for m in METHOD_ORDER_EMB])
        ax.set_title(title, fontsize=10, pad=4)
        ax.set_xticks(np.arange(len(METHOD_ORDER_EMB)))
        ax.set_xticklabels([METHOD_LABELS[m] for m in METHOD_ORDER_EMB], rotation=45, ha="right", fontsize=7.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if metric.endswith("silhouette"):
            ax.set_ylabel("Score", fontsize=9)
        else:
            ax.set_ylabel("Purity", fontsize=9)
        metric_tests = tests[tests["metric"].eq(metric)]
        note = []
        for _, tr in metric_tests.iterrows():
            other = str(tr["comparison"]).replace("oral_adapted_scGPT_vs_", "")
            note.append(f"vs {METHOD_LABELS.get(other, other)} {stars(tr['wilcoxon_p_bh'])}")
        if note:
            ax.text(0.98, 0.96, "\n".join(note), transform=ax.transAxes, ha="right", va="top", fontsize=6)
    fig.savefig(PREFIX.with_name(PREFIX.name + "_biology.pdf"), bbox_inches="tight")
    fig.savefig(PREFIX.with_name(PREFIX.name + "_biology.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)
def plot_tradeoff(bio: pd.DataFrame, batch: pd.DataFrame) -> None:
    bio_mean = bio.groupby(["method", "metric"])["value"].mean().unstack()
    mix = batch[(batch["scope"].eq("within_level3")) & (batch["metric"].isin(["sample_ilisi_k15", "same_sample_fraction_k15"]))].pivot(
        index="method", columns="metric", values="value"
    )
    fig, ax = plt.subplots(figsize=(4.6, 4.1))
    offsets = {
        "PCA_HVG": (-0.012, -0.004, "right"),
        "public_scGPT": (0.006, -0.014, "left"),
        "scVI": (0.006, -0.002, "left"),
        "Harmony_PCA": (0.006, 0.010, "left"),
        "Scanorama": (-0.010, -0.014, "right"),
        "Seurat_RPCA": (0.006, 0.008, "left"),
        "oral_adapted_scGPT": (0.006, 0.008, "left"),
        "BBKNN_graph": (-0.010, 0.008, "right"),
    }
    points = []
    for method in METHOD_ORDER_ALL:
        if method not in mix.index:
            continue
        y = bio_mean.loc[method, "fine_knn15_purity"] if method in bio_mean.index and "fine_knn15_purity" in bio_mean.columns else np.nan
        x = mix.loc[method, "sample_ilisi_k15"]
        same = mix.loc[method, "same_sample_fraction_k15"]
        points.append({"method": method, "sample_ilisi_k15": float(x), "fine_knn15_purity": float(y), "same_sample_fraction_k15": float(same)})
        ax.scatter(x, y, s=80 + 120 * (1 - same), color=COLORS[method], edgecolor="#1f1f1f", linewidth=0.45, zorder=3)
        if method in TRADEOFF_LABEL_METHODS:
            dx, dy, ha = offsets.get(method, (0.006, 0.006, "left"))
            ax.text(
                x + dx,
                y + dy,
                METHOD_LABELS[method],
                fontsize=8.0,
                ha=ha,
                va="bottom",
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
            )
    pareto = pareto_front(pd.DataFrame(points), "sample_ilisi_k15", "fine_knn15_purity")
    if len(pareto) >= 2:
        ax.plot(pareto["sample_ilisi_k15"], pareto["fine_knn15_purity"], color="#222222", lw=0.8, ls="--", alpha=0.75, zorder=2)
    ax.set_xlabel("Sample mixing: iLISI within level3 (k=15)", fontsize=9)
    ax.set_ylabel("Fine-cell structure: fine (query) kNN15 purity", fontsize=9)
    ax.set_title("Structure-mixing trade-off", fontsize=10.5, pad=5)
    ax.grid(color="#eeeeee", linewidth=0.55)
    ax.set_xlim(0.035, 0.505)
    ax.margins(y=0.08)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(PREFIX.with_name(PREFIX.name + "_tradeoff.pdf"), bbox_inches="tight")
    fig.savefig(PREFIX.with_name(PREFIX.name + "_tradeoff.png"), dpi=500, bbox_inches="tight")
    plt.close(fig)
def pareto_front(points: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    if points.empty:
        return points
    keep = []
    for i, row in points.iterrows():
        dominated = (
            (points[x_col] >= row[x_col])
            & (points[y_col] >= row[y_col])
            & ((points[x_col] > row[x_col]) | (points[y_col] > row[y_col]))
        ).any()
        if not dominated:
            keep.append(i)
    out = points.loc[keep].sort_values(x_col).reset_index(drop=True)
    out["method_label"] = out["method"].map(METHOD_LABELS)
    out.to_csv(PREFIX.with_name(PREFIX.name + "_tradeoff_pareto_front.tsv"), sep="\t", index=False)
    return out
def write_summary_tables(bio: pd.DataFrame, batch: pd.DataFrame, rare: pd.DataFrame) -> None:
    bio_summary = (
        bio[bio["method"].isin(METHOD_ORDER_EMB)]
        .groupby(["method", "metric"])["value"]
        .agg(mean="mean", sem=lambda x: sem(x, nan_policy="omit") if len(x) > 1 else np.nan, n="count")
        .reset_index()
    )
    batch_summary = batch.groupby(["method", "scope", "metric"])["value"].mean().reset_index()
    rare_summary = rare.groupby(["method", "rare_label", "metric"], observed=True).agg(value=("value", "mean"), n_rare=("n_rare", "max")).reset_index()
    bio_summary["method_label"] = bio_summary["method"].map(METHOD_LABELS)
    batch_summary["method_label"] = batch_summary["method"].map(METHOD_LABELS)
    rare_summary["method_label"] = rare_summary["method"].map(METHOD_LABELS)
    bio_summary.to_csv(PREFIX.with_name(PREFIX.name + "_biology_values.tsv"), sep="\t", index=False)
    batch_summary.to_csv(PREFIX.with_name(PREFIX.name + "_batch_values.tsv"), sep="\t", index=False)
    rare_summary.to_csv(PREFIX.with_name(PREFIX.name + "_rare_values.tsv"), sep="\t", index=False)
def write_interpretation(bio: pd.DataFrame, batch: pd.DataFrame, rare: pd.DataFrame) -> None:
    bio_mean = bio.groupby(["method", "metric"])["value"].mean().unstack()
    mix = batch[(batch["scope"].eq("within_level3")) & (batch["metric"].isin(["sample_ilisi_k15", "same_sample_fraction_k15"]))].pivot(
        index="method", columns="metric", values="value"
    )
    rare_k15 = rare[rare["metric"].eq("rare_neighbor_fraction_k15")].pivot(index="method", columns="rare_label", values="value")
    def ranked(frame: pd.DataFrame, column: str) -> str:
        s = frame[column].dropna().sort_values(ascending=False)
        return ", ".join(f"{m} {v:.3f}" for m, v in s.items())

    lines = [
        "# PI embedding method benchmark",
        "",
        "Embeddings from PCA, Harmony, Scanorama, Seurat RPCA, scVI, public scGPT and oral-adapted scGPT are scored on the PI dataset's own annotation and on CellTypist level3/level4 predictions.",
        "",
        "## Metric values, ranked",
        "",
        f"- level3 silhouette: {ranked(bio_mean, 'level3_silhouette')}",
        f"- level4 silhouette: {ranked(bio_mean, 'level4_silhouette')}",
        f"- level4 kNN50 purity: {ranked(bio_mean, 'level4_knn50_purity')}",
        f"- within-level3 sample iLISI (k15): {ranked(mix, 'sample_ilisi_k15')}",
        f"- rare lymphatic endothelial kNN15 same-type neighbour fraction: {ranked(rare_k15, 'Lymphatic endo')}",
        "",
        "## Output files",
        "",
        f"- `{PREFIX.name}_biology.pdf`: cell-identity preservation metrics figure.",
        f"- `{PREFIX.name}_tradeoff.pdf`: batch-mixing vs cell-structure trade-off figure.",
    ]
    PREFIX.with_name(PREFIX.name + "_interpretation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
def panel_ab() -> None:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    bio = pd.read_csv(PREFIX.with_name(PREFIX.name + "_biological_sample_metrics.tsv"), sep="\t")
    batch = pd.read_csv(PREFIX.with_name(PREFIX.name + "_batch_mixing_metrics.tsv"), sep="\t")
    rare = pd.read_csv(PREFIX.with_name(PREFIX.name + "_rare_cell_metrics.tsv"), sep="\t")
    tests = pd.read_csv(PREFIX.with_name(PREFIX.name + "_oral_vs_other_paired_tests.tsv"), sep="\t")
    write_summary_tables(bio, batch, rare)
    plot_biology(bio, tests)
    plot_tradeoff(bio, batch)
    write_interpretation(bio, batch, rare)
    print(PREFIX.with_name(PREFIX.name + "_biology.pdf"))
    print(PREFIX.with_name(PREFIX.name + "_tradeoff.pdf"))
    print(PREFIX.with_name(PREFIX.name + "_interpretation.md"))

BENCH_DIR = Path(f"{HOCA_DATA}/scGPT/reports/pi_embedding_method_benchmark")
EMB_DIR = BENCH_DIR / "embeddings"
UMAP_DIR = BENCH_DIR / "umaps"
FIG_DIR = Path(f"{HOCA_DATA}/scGPT/reports/Figure6")
METHODS = [
    "PCA_HVG",
    "Harmony_PCA",
    "Scanorama",
    "Seurat_RPCA",
    "scVI",
    "public_scGPT",
    "oral_adapted_scGPT",
    "BBKNN_graph",
]
METHOD_LABELS_C = {
    "PCA_HVG": "PCA",
    "Harmony_PCA": "Harmony",
    "Scanorama": "Scanorama",
    "Seurat_RPCA": "Seurat RPCA",
    "scVI": "scVI",
    "public_scGPT": "public scGPT",
    "oral_adapted_scGPT": "ORACLE",
    "BBKNN_graph": "BBKNN",
}
METRICS = {
    "PCA_HVG": "cosine",
    "Harmony_PCA": "cosine",
    "Scanorama": "cosine",
    "Seurat_RPCA": "cosine",
    "scVI": "euclidean",
    "public_scGPT": "cosine",
    "oral_adapted_scGPT": "cosine",
}
ENDO_LABELS = ["Capillary endo", "Venous endo", "Arterial endo", "Lymphatic endo"]
ENDO_COLORS = {
    "Capillary endo": "#4c78a8",
    "Venous endo": "#9c755f",
    "Arterial endo": "#e45756",
    "Lymphatic endo": "#d01c8b",
}
RANDOM_STATE = 20260521
def compute_or_load_umaps(obs: pd.DataFrame) -> dict[str, np.ndarray]:
    UMAP_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, np.ndarray] = {}
    for method in METHODS:
        if method == "BBKNN_graph":
            path = UMAP_DIR / f"{method}_umap.npy"
            if not path.exists():
                src = EMB_DIR / "BBKNN_UMAP.npy"
                if not src.exists():
                    raise FileNotFoundError(src)
                np.save(path, np.load(src).astype(np.float32, copy=False))
            out[method] = np.load(path)
            continue

        path = UMAP_DIR / f"{method}_umap.npy"
        if path.exists():
            out[method] = np.load(path)
            continue

        x = np.load(EMB_DIR / f"{method}.npy").astype(np.float32, copy=False)
        adata = sc.AnnData(np.zeros((x.shape[0], 1), dtype=np.float32), obs=obs.copy())
        adata.obsm["X_emb"] = x
        sc.pp.neighbors(
            adata,
            use_rep="X_emb",
            n_neighbors=15,
            metric=METRICS[method],
            random_state=RANDOM_STATE,
        )
        sc.tl.umap(adata, min_dist=0.35, spread=1.0, random_state=RANDOM_STATE)
        coords = adata.obsm["X_umap"].astype(np.float32)
        np.save(path, coords)
        out[method] = coords
    return out
def set_axis(ax: plt.Axes, coords: np.ndarray) -> None:
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)
    x_min, x_max = float(coords[:, 0].min()), float(coords[:, 0].max())
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    pad = max(x_max - x_min, y_max - y_min) * 0.035
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_min - pad, y_max + pad)
def plot_lymphatic_only(obs: pd.DataFrame, umaps: dict[str, np.ndarray]) -> None:
    labels = obs["celltypist_joint_level3_pred"].astype(str)
    lymph = labels.eq("Lymphatic endo").to_numpy()
    endo_non_lymph = labels.isin(["Capillary endo", "Venous endo", "Arterial endo"]).to_numpy()

    fig, axes = plt.subplots(2, 4, figsize=(10.2, 5.45), constrained_layout=True)
    for ax, method in zip(axes.flat, METHODS):
        coords = umaps[method]
        ax.scatter(coords[:, 0], coords[:, 1], s=0.16, c="#dddddd", alpha=0.16, linewidths=0, rasterized=True)
        ax.scatter(coords[endo_non_lymph, 0], coords[endo_non_lymph, 1], s=1.25, c="#8fb6cf", alpha=0.34, linewidths=0, rasterized=True, label="Other endothelial")
        ax.scatter(coords[lymph, 0], coords[lymph, 1], s=14, c=ENDO_COLORS["Lymphatic endo"], alpha=0.98, edgecolors="#111111", linewidths=0.36, zorder=8, label="Lymphatic endo")
        ax.set_title(METHOD_LABELS_C[method], fontsize=8.4, pad=3)
        set_axis(ax, coords)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#8fb6cf", markersize=4.5, label="Other endothelial"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=ENDO_COLORS["Lymphatic endo"], markeredgecolor="#111111", markersize=5.5, label="Lymphatic endo"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=7.2, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.025))
    out = FIG_DIR / "Figure6_PI_lymphatic_endothelium_all_embedding_methods_umap"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=550, bbox_inches="tight")
    plt.close(fig)
    print(out.with_suffix(".pdf"))
def write_counts(obs: pd.DataFrame) -> None:
    labels = obs["celltypist_joint_level3_pred"].astype(str)
    rows = [{"label": label, "n_cells": int(labels.eq(label).sum())} for label in ENDO_LABELS]
    rows.append({"label": "all_endothelial", "n_cells": int(labels.isin(ENDO_LABELS).sum())})
    pd.DataFrame(rows).to_csv(FIG_DIR / "Figure6_PI_endothelial_all_embedding_methods_counts.tsv", sep="\t", index=False)
def panel_c() -> None:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    obs = pd.read_csv(BENCH_DIR / "benchmark_obs.csv")
    write_counts(obs)
    umaps = compute_or_load_umaps(obs)
    plot_lymphatic_only(obs, umaps)
    print(FIG_DIR / "Figure6_PI_endothelial_all_embedding_methods_counts.tsv")


if __name__ == "__main__":
    panel_ab()
    panel_c()
