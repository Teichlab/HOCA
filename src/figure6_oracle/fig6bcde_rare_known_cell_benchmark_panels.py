#!/usr/bin/env python

from __future__ import annotations

import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
REPORTS = Path(f"{HOCA_DATA}/scGPT/reports")

FIGURE_DIR = REPORTS / "Figure6"

INTERNAL_PER_CLASS = REPORTS / "internal_reference_benchmark/internal_per_class_cap_metrics.tsv"

ALL_PER_CLASS = (
    REPORTS
    / "oral_scgpt_cap_gradient/artifacts"
    / "joint_c4capall_supervised_l4_public_e3_chain"
    / "best_per_class_metrics.tsv"
)

CAP_ORDER = ["50", "100", "250", "500", "1000", "2500", "5000", "all"]

BIN_ORDER = ["<=500", "501-1000", "1001-2500", "2501-5000", ">5000"]

BIN_LABELS = {
    "<=500": "<=500",
    "501-1000": "501-1000",
    "1001-2500": "1001-2500",
    "2501-5000": "2501-5000",
    ">5000": ">5000",
}





def setup_plotting() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "legend.fontsize": 5.8,
            "legend.title_fontsize": 6.2,
        }
    )

def tab20b_palette() -> dict[str, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("tab20b")
    idx = [0, 4, 8, 12, 16]
    return {bin_name: cmap(i) for bin_name, i in zip(BIN_ORDER, idx, strict=False)}

def cap_x(cap: object) -> int:
    return CAP_ORDER.index(str(cap))

def style_axis(ax: plt.Axes, grid: bool = True) -> None:
    if grid:
        ax.grid(axis="y", color="#eeeeee", linewidth=0.4)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color("#333333")
    ax.tick_params(axis="both", width=0.7, length=2.5, color="#333333")

def load_model_metrics() -> pd.DataFrame:
    cap = pd.read_csv(INTERNAL_PER_CLASS, sep="\t")
    cap["cap"] = cap["cap_per_level4_class"].astype(str)

    ref = cap[cap["cap"].eq("5000")][["label", "reference_n_cells", "support_bin"]].drop_duplicates()
    all_df = pd.read_csv(ALL_PER_CLASS, sep="\t")
    all_df = all_df.merge(ref, on="label", how="left")
    if all_df["support_bin"].isna().any():
        missing = all_df.loc[all_df["support_bin"].isna(), "label"].tolist()
        raise ValueError(f"Missing support bins for all-cell per-class metrics: {missing[:5]}")
    all_df["cap_per_level4_class"] = "all"
    all_df["cap"] = "all"
    all_df["was_capped"] = False

    shared_cols = [
        "label",
        "precision",
        "recall",
        "f1",
        "validation_support",
        "cap_per_level4_class",
        "cap",
        "reference_n_cells",
        "support_bin",
        "was_capped",
    ]
    df = pd.concat([cap[shared_cols], all_df[shared_cols]], ignore_index=True)
    df["cap"] = pd.Categorical(df["cap"].astype(str), categories=CAP_ORDER, ordered=True)
    df["support_bin"] = pd.Categorical(df["support_bin"].astype(str), categories=BIN_ORDER, ordered=True)
    df["false_discovery_rate"] = 1.0 - df["precision"]
    df["x"] = df["cap"].astype(str).map(cap_x)
    return df.sort_values(["x", "support_bin", "reference_n_cells", "label"]).reset_index(drop=True)

def summarise_bins(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(["cap", "support_bin"], observed=True)
        .agg(
            n_classes=("label", "size"),
            median_reference_n_cells=("reference_n_cells", "median"),
            macro_f1=("f1", "mean"),
            macro_recall=("recall", "mean"),
            macro_precision=("precision", "mean"),
            macro_false_discovery_rate=("false_discovery_rate", "mean"),
            median_f1=("f1", "median"),
            median_recall=("recall", "median"),
            median_precision=("precision", "median"),
        )
        .reset_index()
    )
    summary["cap"] = pd.Categorical(summary["cap"].astype(str), categories=CAP_ORDER, ordered=True)
    summary["support_bin"] = pd.Categorical(summary["support_bin"].astype(str), categories=BIN_ORDER, ordered=True)
    summary["x"] = summary["cap"].astype(str).map(cap_x)
    return summary.sort_values(["x", "support_bin"]).reset_index(drop=True)

def score_table(summary: pd.DataFrame) -> pd.DataFrame:
    all_bins = summary.groupby("cap", observed=True)["macro_f1"].mean().rename("support_balanced_f1")
    rare = (
        summary[summary["support_bin"].astype(str).isin(BIN_ORDER[:3])]
        .groupby("cap", observed=True)["macro_f1"]
        .mean()
        .rename("rare_focused_f1_le2500")
    )
    common = (
        summary[summary["support_bin"].astype(str).eq(">5000")]
        .groupby("cap", observed=True)["macro_f1"]
        .mean()
        .rename("common_f1_gt5000")
    )
    out = pd.concat([all_bins, rare, common], axis=1).reset_index()
    out["cap"] = pd.Categorical(out["cap"].astype(str), categories=CAP_ORDER, ordered=True)
    out["x"] = out["cap"].astype(str).map(cap_x)
    return out.sort_values("x").reset_index(drop=True)

def add_all_marker(ax: plt.Axes, row: pd.Series, y: str, color: object) -> None:
    ax.scatter(row["x"], row[y], marker="D", s=34, color=color, edgecolor="#111111", linewidth=0.45, zorder=5)

def performance_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "oracle_perf",
        ["#fbf7f0", "#f0d39b", "#8ab6b1", "#4e79a7", "#4b3f72"],
        N=256,
    )

def format_heatmap(
    ax: plt.Axes,
    matrix: pd.DataFrame,
    title: str,
    ylabel: str,
    *,
    cmap: LinearSegmentedColormap,
    vmin: float = 0.2,
    vmax: float = 0.85,
    annotate: bool = True,
) -> mpl.image.AxesImage:
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(title, loc="left")
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels(matrix.columns.tolist(), rotation=35, ha="right")
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(matrix.index.tolist())
    ax.set_xlabel("Training cap per level4 class")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(-0.5, matrix.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, matrix.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if "5000" in matrix.columns:
        j = list(matrix.columns).index("5000")
        ax.add_patch(Rectangle((j - 0.5, -0.5), 1, matrix.shape[0], fill=False, edgecolor="#1f1f1f", linewidth=0.9))
    if annotate:
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = float(matrix.iloc[i, j])
                txt_color = "white" if val >= 0.70 else "#202020"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=4.9, color=txt_color)
    ax.set_box_aspect(1)
    return im

OUT_PREFIX = "rare_known_cell_detection_benchmark_supporting_examples"

EXAMPLES = [
    "Basophil/eosinophil",
    "Odontoblast",
    "CD207+ Langerhans cell",
    "SPRR+ stratified JE cell",
    "PA basal epithelium",
]

EXAMPLE_DISPLAY = {
    "Basophil/eosinophil": "Baso/Eosino",
    "Odontoblast": "Odontoblast",
    "CD207+ Langerhans cell": "CD207+ LC",
    "SPRR+ stratified JE cell": "SPRR+ JE",
    "PA basal epithelium": "PA basal epi",
}

def save(fig: plt.Figure, suffix: str) -> None:
    out = FIGURE_DIR / f"{OUT_PREFIX}_{suffix}"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", transparent=True)
    fig.savefig(out.with_suffix(".png"), dpi=500, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(out.with_suffix(".pdf"))

def panel_a(summary) -> None:
    colors = tab20b_palette()
    fig, ax = plt.subplots(figsize=(3.65, 3.55))
    for bin_name in BIN_ORDER:
        sub = summary[summary["support_bin"].astype(str).eq(bin_name)].sort_values("x")
        ax.plot(
            sub["x"],
            sub["macro_f1"],
            color=colors[bin_name],
            marker="o",
            markersize=3.8,
            markeredgecolor="#202020",
            markeredgewidth=0.35,
            linewidth=1.35,
            label=BIN_LABELS[bin_name],
        )
        all_row = sub[sub["cap"].astype(str).eq("all")]
        if not all_row.empty:
            add_all_marker(ax, all_row.iloc[0], "macro_f1", colors[bin_name])
    ax.set_title("Support-bin macro-F1 across caps", loc="left")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.18, 0.86)
    ax.set_xticks(range(len(CAP_ORDER)))
    ax.set_xticklabels(CAP_ORDER, rotation=35, ha="right")
    ax.set_xlabel("Training cap per level4 class")
    ax.legend(title="Reference cells", frameon=False, loc="lower right", ncol=1)
    style_axis(ax)
    ax.set_box_aspect(1)
    save(fig, "panelA_support_bin_macroF1")

def panel_b(scores) -> None:
    label_effects = [pe.withStroke(linewidth=2.0, foreground="white")]
    score_colors = {
        "support_balanced_f1": plt.get_cmap("tab20b")(1),
        "rare_focused_f1_le2500": plt.get_cmap("tab20b")(13),
        "common_f1_gt5000": plt.get_cmap("tab20b")(5),
    }
    score_labels = {
        "support_balanced_f1": "support-balanced F1",
        "rare_focused_f1_le2500": "rare-focused F1",
        "common_f1_gt5000": "common >5000 F1",
    }
    fig, ax = plt.subplots(figsize=(3.65, 3.55))
    ax.set_title("Support-performance score", loc="left")
    for metric, marker in [
        ("support_balanced_f1", "o"),
        ("rare_focused_f1_le2500", "s"),
        ("common_f1_gt5000", "^"),
    ]:
        ax.plot(
            scores["x"],
            scores[metric],
            color=score_colors[metric],
            marker=marker,
            markersize=3.9,
            markeredgecolor="#202020",
            markeredgewidth=0.35,
            linewidth=1.35,
            label=score_labels[metric],
        )
        all_row = scores[scores["cap"].astype(str).eq("all")]
        if not all_row.empty:
            add_all_marker(ax, all_row.iloc[0], metric, score_colors[metric])
    ax.set_xticks(range(len(CAP_ORDER)))
    ax.set_xticklabels(CAP_ORDER, rotation=35, ha="right")
    ax.set_xlabel("Training cap per level4 class")
    ax.set_ylabel("F1")
    ax.set_ylim(0.20, 0.84)
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax)
    best = scores.sort_values("support_balanced_f1", ascending=False).iloc[0]
    ax.scatter(best["x"], best["support_balanced_f1"], s=72, facecolors="none", edgecolors="#111111", linewidth=0.9, zorder=6)
    ax.text(
        best["x"] + 0.12,
        best["support_balanced_f1"] + 0.016,
        "best balanced",
        fontsize=5.7,
        ha="left",
        va="bottom",
        color="#111111",
        path_effects=label_effects,
    )
    ax.set_box_aspect(1)
    save(fig, "panelB_support_performance_score")

def panel_c(df) -> None:
    fig, ax = plt.subplots(figsize=(4.25, 3.35))
    matrix = (
        df[df["label"].isin(EXAMPLES)]
        .pivot(index="label", columns="cap", values="f1")
        .reindex(index=EXAMPLES, columns=CAP_ORDER)
    )
    matrix.index = [EXAMPLE_DISPLAY.get(label, label) for label in matrix.index]
    im = format_heatmap(
        ax,
        matrix,
        "Biologically relevant rare-cell examples",
        "Level4 label",
        cmap=performance_cmap(),
        vmin=0.20,
        vmax=1.00,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
    cbar.set_label("Per-class F1", fontsize=6.2)
    cbar.ax.tick_params(labelsize=5.8, length=2)
    save(fig, "panelC_rare_examples_heatmap")

def panel_d(df, scores) -> None:
    colors = tab20b_palette()
    label_effects = [pe.withStroke(linewidth=0.65, foreground="white")]
    best = scores.sort_values("support_balanced_f1", ascending=False).iloc[0]
    candidate = df[df["cap"].astype(str).eq(str(best["cap"]))].copy()
    fig, ax = plt.subplots(figsize=(4.05, 3.65))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    for bin_name in BIN_ORDER:
        sub = candidate[candidate["support_bin"].astype(str).eq(bin_name)]
        ax.scatter(
            sub["reference_n_cells"],
            sub["f1"],
            s=18,
            alpha=0.72,
            color=colors[bin_name],
            edgecolor="#252525",
            linewidth=0.24,
            label=BIN_LABELS[bin_name],
        )
    ordered = candidate.sort_values("reference_n_cells")
    rolling = ordered[["reference_n_cells", "f1"]].rolling(window=17, center=True, min_periods=8).median()
    ax.plot(rolling["reference_n_cells"], rolling["f1"], color="#202020", linewidth=1.05, alpha=0.82)
    label_positions = {
        "Basophil/eosinophil": (165, 0.955, "left"),
        "Odontoblast": (1260, 1.025, "left"),
        "CD207+ Langerhans cell": (3200, 0.61, "left"),
        "SPRR+ stratified JE cell": (4100, 0.925, "left"),
        "PA basal epithelium": (170, 0.765, "left"),
    }
    label_text = {
        "Basophil/eosinophil": "Basophil/\neosinophil",
        "Odontoblast": "Odontoblast",
        "CD207+ Langerhans cell": "CD207+ Langerhans\ncell",
        "SPRR+ stratified JE cell": "SPRR+ stratified\nJE cell",
        "PA basal epithelium": "PA basal\nepithelium",
    }
    for label in EXAMPLES:
        hit = candidate[candidate["label"].eq(label)]
        if hit.empty:
            continue
        row = hit.iloc[0]
        tx, ty, ha = label_positions[label]
        ax.annotate(
            label_text[label],
            xy=(row["reference_n_cells"], row["f1"]),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=5.35,
            ha=ha,
            va="center",
            color="#111111",
            arrowprops={"arrowstyle": "-", "color": "#4a4a4a", "linewidth": 0.36, "shrinkA": 1, "shrinkB": 2},
            path_effects=label_effects,
            clip_on=True,
            annotation_clip=True,
        )
    ax.set_xscale("log")
    ax.set_title(f"Support-performance landscape ({best['cap']})", loc="left", pad=8)
    ax.set_xlabel("Reference cells per level4 class")
    ax.set_ylabel("Per-class F1")
    ax.set_ylim(-0.03, 1.08)
    ax.legend(frameon=False, loc="lower right", fontsize=5.2, ncol=2, handletextpad=0.25, columnspacing=0.55)
    style_axis(ax)
    ax.set_box_aspect(1)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.88)
    save(fig, "panelD_support_performance_landscape")

def panel_d_lowest_f1(df, scores) -> None:
    colors = tab20b_palette()
    label_effects = [pe.withStroke(linewidth=0.65, foreground="white")]
    best = scores.sort_values("support_balanced_f1", ascending=False).iloc[0]
    candidate = df[df["cap"].astype(str).eq(str(best["cap"]))].copy()
    lowest = candidate.sort_values("f1", ascending=True).head(5).copy()

    fig, ax = plt.subplots(figsize=(4.05, 3.65))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    for bin_name in BIN_ORDER:
        sub = candidate[candidate["support_bin"].astype(str).eq(bin_name)]
        ax.scatter(
            sub["reference_n_cells"],
            sub["f1"],
            s=18,
            alpha=0.58,
            color=colors[bin_name],
            edgecolor="#252525",
            linewidth=0.22,
            label=BIN_LABELS[bin_name],
        )
    ax.scatter(
        lowest["reference_n_cells"],
        lowest["f1"],
        s=34,
        facecolors="none",
        edgecolors="#111111",
        linewidth=0.72,
        zorder=5,
    )
    ordered = candidate.sort_values("reference_n_cells")
    rolling = ordered[["reference_n_cells", "f1"]].rolling(window=17, center=True, min_periods=8).median()
    ax.plot(rolling["reference_n_cells"], rolling["f1"], color="#202020", linewidth=1.05, alpha=0.82)

    short_names = {
        "PPP2R2B+ neural-like cell": "PPP2R2B+\nneural-like",
        "CD24+ up-valve lymphatic endo": "CD24+ valve-like\nlymphatic endo",
        "IgM+ plasmablast": "IgM+\nplasmablast",
        "LZ-GC Tfh": "LZ-GC Tfh",
        "Tfh T-B border": "Tfh T-B border",
    }
    label_positions = {
        "PPP2R2B+ neural-like cell": (150, 0.345, "left"),
        "CD24+ up-valve lymphatic endo": (260, 0.175, "left"),
        "IgM+ plasmablast": (1320, 0.305, "left"),
        "LZ-GC Tfh": (3350, 0.425, "left"),
        "Tfh T-B border": (18500, 0.500, "left"),
    }
    for _, row in lowest.iterrows():
        label = str(row["label"])
        tx, ty, ha = label_positions.get(label, (row["reference_n_cells"] * 1.25, row["f1"] + 0.035, "left"))
        display = short_names.get(label, label)
        text = f"{display}\nn={int(row['reference_n_cells']):,}"
        ax.annotate(
            text,
            xy=(row["reference_n_cells"], row["f1"]),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=5.0,
            ha=ha,
            va="center",
            color="#111111",
            arrowprops={"arrowstyle": "-", "color": "#4a4a4a", "linewidth": 0.34, "shrinkA": 1, "shrinkB": 2},
            path_effects=label_effects,
            clip_on=True,
            annotation_clip=True,
            zorder=6,
        )
    ax.set_xscale("log")
    ax.set_title(f"Lowest-F1 level4 classes ({best['cap']})", loc="left", pad=8)
    ax.set_xlabel("Reference cells per level4 class")
    ax.set_ylabel("Per-class F1")
    ax.set_ylim(-0.03, 1.08)
    ax.legend(frameon=False, loc="lower right", fontsize=5.2, ncol=2, handletextpad=0.25, columnspacing=0.55)
    style_axis(ax)
    ax.set_box_aspect(1)
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.16, top=0.88)
    save(fig, "panelD_lowest5_support_performance_landscape")

def main() -> None:
    setup_plotting()
    df = load_model_metrics()
    summary = summarise_bins(df)
    scores = score_table(summary)
    panel_a(summary)
    panel_b(scores)
    panel_c(df)
    panel_d(df, scores)
    panel_d_lowest_f1(df, scores)

if __name__ == "__main__":
    main()
