#!/usr/bin/env python3
"""Heatmap of tissue-matched level4 cell state abundance changes across diseases."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

HOCA_DATA = os.environ.get("HOCA_DATA", "data")

BASE = Path(f"{HOCA_DATA}/disease_abundance")
RESULTS = BASE / "results"
FIGURES = BASE / "figures"
COMPUTE = Path(__file__).resolve().parent / "compute"
MAIN_SCRIPT = COMPUTE / "run_all_disease_tissue_matched_abundance.py"
POOLED_SCRIPT = COMPUTE / "plot_level4_oral_periodontal_pooled.py"

EFFECTS = RESULTS / "celltype_level4_oral_periodontal_pooled_within_parent_effects.tsv"

def load_main_module():
    spec = importlib.util.spec_from_file_location("all_disease_abundance_main", MAIN_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def load_pooled_module():
    spec = importlib.util.spec_from_file_location("pooled_level4_ordering", POOLED_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod

def darken(color, factor: float = 0.58):
    r, g, b, a = mpl.colors.to_rgba(color)
    return (r * factor, g * factor, b * factor, a)

def clean_cell_label_a4(mod, cell: object) -> str:
    label = mod.clean_cell_label(cell)
    if label == "AP fib":
        return "Antigen-presenting fib"
    return label

def select_states_max_delta(mod, pooled, effects: pd.DataFrame, top_up=20, top_down=20) -> pd.DataFrame:
    """Select states by their strongest single-disease effect.

    Carries the same FDR and cell-count filters as the default selector, and ranks on the
    effect alone rather than on the number of disease contrasts.
    """
    effects = effects.copy()
    effects["increased_sig"] = (
        effects["FDR_by_contrast"].lt(0.05)
        & effects["delta_pp_within_parent"].gt(0)
        & effects["n_state_cells_disease"].ge(mod.MIN_STATE_CELLS_PER_DISEASE_CONTRAST)
    )
    pos = effects[effects["increased_sig"]].copy()
    pos = pos[~pos.apply(lambda r: mod.is_excluded_level4_state(r["celltype_level4"], r["parent_level3"]), axis=1)]
    up = (
        pos.groupby(["celltype_level4", "parent_level3"], observed=True)
        .agg(
            n_positive_sig_contrasts=("display_label", "nunique"),
            max_delta_pp=("delta_pp_within_parent", "max"),
            mean_positive_delta_pp=("delta_pp_within_parent", "mean"),
            best_FDR=("FDR_by_contrast", "min"),
            max_relative_fc=("log2_relative_fc", "max"),
            total_disease_state_cells=("n_state_cells_disease", "sum"),
            positive_sig_diseases=("display_label", lambda x: ";".join(dict.fromkeys(map(str, x)))),
        )
        .reset_index()
    )
    top_map = (
        pos.sort_values("delta_pp_within_parent", ascending=False)
        .drop_duplicates("celltype_level4")
        .set_index("celltype_level4")["display_label"]
        .to_dict()
    )
    up["top_positive_disease"] = up["celltype_level4"].map(top_map)
    up = up[
        up["n_positive_sig_contrasts"].ge(1)
        & (up["max_delta_pp"].ge(0.5) | up["max_relative_fc"].ge(2.0))
    ].sort_values(
        ["max_delta_pp", "n_positive_sig_contrasts", "mean_positive_delta_pp"],
        ascending=[False, False, False],
    ).head(top_up)
    up["selection_direction"] = "Increased"
    up["selection_score_pp"] = up["max_delta_pp"].astype(float)
    up["min_delta_pp"] = np.nan
    up["max_abs_change_pp"] = up["selection_score_pp"].abs()

    neg = effects[(effects["FDR_by_contrast"].lt(0.05)) & (effects["delta_pp_within_parent"].lt(0))].copy()
    neg = neg[~neg.apply(lambda r: mod.is_excluded_level4_state(r["celltype_level4"], r["parent_level3"]), axis=1)]
    neg = neg[~neg["celltype_level4"].isin(set(up["celltype_level4"]))]
    down = (
        neg.groupby(["celltype_level4", "parent_level3"], observed=True)
        .agg(
            n_negative_sig_contrasts=("display_label", "nunique"),
            min_delta_pp=("delta_pp_within_parent", "min"),
            mean_negative_delta_pp=("delta_pp_within_parent", "mean"),
            best_FDR=("FDR_by_contrast", "min"),
            total_disease_state_cells=("n_state_cells_disease", "sum"),
            negative_sig_diseases=("display_label", lambda x: ";".join(dict.fromkeys(map(str, x)))),
        )
        .reset_index()
    )
    top_neg_map = (
        neg.sort_values("delta_pp_within_parent", ascending=True)
        .drop_duplicates("celltype_level4")
        .set_index("celltype_level4")["display_label"]
        .to_dict()
    )
    down["top_negative_disease"] = down["celltype_level4"].map(top_neg_map)
    down["max_delta_pp"] = down["min_delta_pp"].abs()
    down["selection_score_pp"] = down["min_delta_pp"].abs()
    down["max_abs_change_pp"] = down["selection_score_pp"]
    down["selection_direction"] = "Decreased"
    down = down.sort_values(
        ["selection_score_pp", "n_negative_sig_contrasts", "total_disease_state_cells"],
        ascending=[False, False, False],
    ).head(top_down)

    keep = [
        "celltype_level4",
        "parent_level3",
        "selection_direction",
        "selection_score_pp",
        "max_abs_change_pp",
        "max_delta_pp",
        "min_delta_pp",
        "best_FDR",
        "n_positive_sig_contrasts",
        "top_positive_disease",
        "positive_sig_diseases",
        "n_negative_sig_contrasts",
        "top_negative_disease",
        "negative_sig_diseases",
    ]
    for col in keep:
        if col not in up:
            up[col] = np.nan
        if col not in down:
            down[col] = np.nan
    selected = pd.concat([up[keep], down[keep]], ignore_index=True)
    selected["selection_rank"] = np.arange(1, len(selected) + 1)
    selected.to_csv(pooled.RESULTS / f"selected_level4_up{top_up}_down{top_down}_{pooled.OUT_SUFFIX}_states.tsv", sep="\t", index=False)
    return selected

def draw_compact_annotation_panel(ax, row_panels, lineage_unique, lineage_cols, mod) -> None:
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    x_shift = 0.070

    y = 0.965
    ax.text(0.0 + x_shift, y, "FDR", fontsize=5.4, va="top", color="#222222")
    y -= 0.045
    for star, label in [("*", "< 0.05"), ("**", "< 0.01"), ("***", "< 0.001")]:
        ax.text(0.03 + x_shift, y, star, fontsize=5.2, va="center", ha="left", color="#111111")
        ax.text(0.22 + x_shift, y, label, fontsize=5.0, va="center", ha="left", color="#222222")
        y -= 0.035

    y -= 0.035
    ax.text(0.0 + x_shift, y, "Tissue region", fontsize=5.4, va="top", color="#222222")
    y -= 0.042
    present_panels = [p for p in mod.DISPLAY_PANEL_ORDER if p in set(row_panels)]
    row_gap = min(0.038, 0.22 / max(len(present_panels), 1))
    for i, panel in enumerate(present_panels):
        yy = y - i * row_gap
        ax.scatter(0.055 + x_shift, yy, s=12, marker="s", color=mod.DISPLAY_PANEL_COLORS[panel], edgecolor="#222222", linewidth=0.25)
        ax.text(0.16 + x_shift, yy, panel, fontsize=5.0, va="center", ha="left", color=darken(mod.DISPLAY_PANEL_COLORS[panel], 0.62))
    y -= row_gap * len(present_panels) - 0.010

    ax.text(0.0 + x_shift, y, "Cell lineage", fontsize=5.4, va="top", color="#222222")
    y -= 0.041
    row_gap = min(0.033, 0.70 / max(len(lineage_unique), 1))
    for i, lin in enumerate(lineage_unique):
        yy = y - i * row_gap
        ax.scatter(0.055 + x_shift, yy, s=11, marker="s", color=lineage_cols[lin], edgecolor="#222222", linewidth=0.22)
        ax.text(0.16 + x_shift, yy, lin, fontsize=5.0, va="center", ha="left", color=lineage_cols[lin])

def main() -> None:
    mod = load_main_module()
    pooled = load_pooled_module()
    mod.setup_plotting()

    effects = pd.read_csv(EFFECTS, sep="\t")
    order_mode = os.environ.get("LEVEL4_ORDER_MODE", "allDisease").strip()
    rank_mode = os.environ.get("LEVEL4_RANK_MODE", "consistency").strip()
    top_up = int(os.environ.get("LEVEL4_TOP_UP", "20"))
    top_down = int(os.environ.get("LEVEL4_TOP_DOWN", "20"))
    top_suffix = f"top{top_up}up{top_down}down"
    rank_suffix = "" if rank_mode == "consistency" else f"_{rank_mode}"
    if order_mode in {"oralPeriodontal", "oralPeriodontal_OPSCC"}:
        oral_periodontal_labels = {
            "OSCC",
            "Leukoplakia",
            "OLP",
            "OSF",
            "Pemphigoid",
            "Pemphigus",
            "Gingivitis",
            "Periodontitis",
            "Apical perio.",
        }
        if order_mode == "oralPeriodontal_OPSCC":
            oral_periodontal_labels.add("OPSCC")
        selection_effects = effects[effects["display_label"].isin(oral_periodontal_labels)].copy()
        order_label = "oralPeriodontal_OPSCC_Order" if order_mode == "oralPeriodontal_OPSCC" else "oralPeriodontalOrder"
        out_stem = f"level4_tissue_matched_contributionheatmap_{order_label}_{top_suffix}{rank_suffix}"
        pooled.OUT_SUFFIX = f"{order_label}_{top_suffix}{rank_suffix}"
    elif order_mode == "allDisease":
        selection_effects = effects
        out_stem = f"level4_tissue_matched_contributionheatmap_allDiseaseOrder_{top_suffix}{rank_suffix}"
        pooled.OUT_SUFFIX = f"allDiseaseOrder_{top_suffix}{rank_suffix}"
    else:
        raise ValueError(f"Unsupported LEVEL4_ORDER_MODE={order_mode!r}; use allDisease, oralPeriodontal, or oralPeriodontal_OPSCC")

    if rank_mode == "consistency":
        selected = pooled.select_states(selection_effects, top_up=top_up, top_down=top_down)
    elif rank_mode == "maxDelta":
        selected = select_states_max_delta(mod, pooled, selection_effects, top_up=top_up, top_down=top_down)
    else:
        raise ValueError(f"Unsupported LEVEL4_RANK_MODE={rank_mode!r}; use consistency or maxDelta")

    cell_order = selected["celltype_level4"].tolist()
    selected_idx = selected.set_index("celltype_level4")
    parent_map = dict(zip(selected["celltype_level4"], selected["parent_level3"]))
    direction_map = dict(zip(selected["celltype_level4"], selected["selection_direction"]))
    lineage_vals = [parent_map[c] for c in cell_order]
    lineage_unique = list(dict.fromkeys(lineage_vals))
    lineage_cols = mod.lineage_palette(lineage_unique)
    lineage_label_cols = dict(lineage_cols)

    fdr = (
        effects.pivot_table(
            index="display_label",
            columns="celltype_level4",
            values="FDR_by_contrast",
            aggfunc="min",
        )
    )
    mat = (
        effects.pivot_table(
            index="display_label",
            columns="celltype_level4",
            values="delta_pp_within_parent",
            aggfunc="mean",
        )
        .reindex(index=pooled.ROW_ORDER, columns=cell_order)
        .dropna(how="all")
    )
    fdr = fdr.reindex(index=mat.index, columns=cell_order)
    panel_map = (
        effects[["display_label", "panel"]]
        .drop_duplicates()
        .groupby("display_label")["panel"]
        .agg(lambda x: x.value_counts().index[0])
        .to_dict()
    )
    row_panels = [panel_map.get(x, "Oral / periodontal") for x in mat.index]

    finite = mat.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    vmax = max(5, np.nanpercentile(np.abs(finite), 95)) if finite.size else 5
    vmax = min(vmax, 80)
    cmap = mpl.cm.get_cmap("RdBu_r").copy()
    cmap.set_bad("#F3F3F3")
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    n_rows, n_cols = mat.shape
    x = np.arange(n_cols)
    y = np.arange(n_rows)
    bar_values = np.array([selected_idx.loc[c, "selection_score_pp"] for c in cell_order], dtype=float)
    bar_colors = [lineage_cols[lin] for lin in lineage_vals]

    direction_boundary_x = [
        float(i) - 0.5
        for i in range(1, n_cols)
        if direction_map[cell_order[i]] != direction_map[cell_order[i - 1]]
    ]
    panel_boundary_y = [
        float(i) - 0.5
        for i in range(1, n_rows)
        if row_panels[i] != row_panels[i - 1]
    ]

    fig = plt.figure(figsize=(8.27, 4.40))
    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        width_ratios=[1.21, 0.014, 0.155],
        height_ratios=[0.1365, 1],
        hspace=0.035,
        wspace=0.05,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    cax = fig.add_subplot(gs[1, 1])
    ax_anno = fig.add_subplot(gs[:, 2])

    ax_top.bar(x, bar_values, color=bar_colors, alpha=0.78, width=0.72, linewidth=0)
    for xx in direction_boundary_x:
        ax_top.axvline(xx, color="#3F3F3F", linewidth=0.65)
    ax_top.set_ylabel("Max |pp|", fontsize=5.4, labelpad=1.5)
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=5.0, length=1.7, pad=1.0)
    ax_top.spines[["top", "right"]].set_visible(False)
    ax_top.spines["left"].set_linewidth(0.45)
    ax_top.spines["bottom"].set_linewidth(0.45)
    if direction_boundary_x:
        split_x = direction_boundary_x[0]
        ax_top.text(
            (0 + split_x) / 2,
            1.02,
            "Increased states",
            transform=ax_top.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=5.4,
            fontweight="bold",
            color="#333333",
        )
        ax_top.text(
            (split_x + (n_cols - 1)) / 2,
            1.02,
            "Decreased states",
            transform=ax_top.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=5.4,
            fontweight="bold",
            color="#333333",
        )

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)

    for yi, rid in enumerate(mat.index):
        for xi, cell in enumerate(cell_order):
            val = mat.loc[rid, cell]
            color = "#F3F3F3" if not np.isfinite(val) else cmap(norm(val))
            ax.add_patch(
                plt.Rectangle(
                    (xi - 0.5, yi - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.26,
                    antialiased=False,
                    snap=True,
                )
            )

    ax.set_xticks(x)
    ax.set_xticklabels([clean_cell_label_a4(mod, c) for c in cell_order], rotation=45, ha="right", va="top", fontsize=5.0)
    for tick, lin in zip(ax.get_xticklabels(), lineage_vals):
        tick.set_color(lineage_label_cols[lin])
        tick.set_fontweight("normal")
        tick.set_rotation_mode("anchor")
        tick.set_horizontalalignment("right")
        tick.set_verticalalignment("top")

    ax.set_yticks(y)
    ax.set_yticklabels(mat.index.tolist(), fontsize=5.9)
    for tick, panel in zip(ax.get_yticklabels(), row_panels):
        tick.set_color(darken(mod.DISPLAY_PANEL_COLORS.get(panel, "#222222"), 0.62))
        tick.set_fontweight("normal")
    ax.tick_params(axis="both", length=0, pad=1.0)

    for yy in panel_boundary_y:
        ax.axhline(yy, color="#565656", linewidth=0.6, zorder=5)
    for xx in direction_boundary_x:
        ax.axvline(xx, color="#3F3F3F", linewidth=0.65, zorder=5)

    for yi, rid in enumerate(mat.index):
        for xi, cell in enumerate(cell_order):
            star = mod.fdr_stars(fdr.loc[rid, cell])
            if star:
                ax.text(
                    xi,
                    yi,
                    star,
                    ha="center",
                    va="center",
                    fontsize=5.0,
                    fontweight="normal",
                    color="black",
                    path_effects=[pe.withStroke(linewidth=0.38, foreground="white")],
                )

    fig.text(
        0.075,
        0.985,
        "Tissue-matched level4 abundance change",
        ha="left",
        va="top",
        fontsize=7.4,
        fontweight="normal",
    )
    for sp in ax.spines.values():
        sp.set_linewidth(0.55)
        sp.set_color("#222222")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.set_title("pp", fontsize=5.1, pad=2)
    cb.ax.tick_params(labelsize=5.0, length=1.6, pad=1.0)
    cb.outline.set_linewidth(0.45)
    draw_compact_annotation_panel(ax_anno, row_panels, lineage_unique, lineage_cols, mod)

    fig.subplots_adjust(left=0.082, right=0.99, bottom=0.275, top=0.895)

    out = FIGURES / out_stem
    fig.savefig(out.with_suffix(".pdf"), transparent=True)
    fig.savefig(out.with_suffix(".png"), dpi=600, transparent=True)
    plt.close(fig)

    mat.to_csv(RESULTS / f"{out.name}_matrix.tsv", sep="\t")
    selected.to_csv(RESULTS / f"{out.name}_cell_order.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "figure_width_in": [8.27],
            "figure_height_in": [4.40],
            "minimum_configured_fontsize_pt": [5.0],
            "notes": [f"top {top_up} increased and top {top_down} decreased states"],
        }
    ).to_csv(RESULTS / f"{out.name}_layout_check.tsv", sep="\t", index=False)
    print(out.with_suffix(".pdf"))

if __name__ == "__main__":
    main()
