#!/usr/bin/env python3
"""Level4 within-parent heatmap with a pooled oral/periodontal reference.

- level4 abundance is measured within its parent level3 state;
- oral mucosa and periodontal/gingival healthy references are pooled;
- buccal/tongue/gingiva/oral-cavity disease sites are not split in display or
  in the oral/periodontal contrast;
- increased states are selected from significant positive contrasts and ordered
  by maximum within-parent percentage-point increase.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT = Path(__file__).resolve().parent / "run_all_disease_tissue_matched_abundance.py"
spec = importlib.util.spec_from_file_location("all_disease_abundance", SCRIPT)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

OUT_SUFFIX = "oral_periodontal_pooled"
RESULTS = mod.RESULTS
FIGURES = mod.FIGURES
PSEUDO_PROP = mod.PSEUDO_PROP
MIN_PARENT_CELLS_PER_REPLICATE = mod.MIN_PARENT_CELLS_PER_REPLICATE
MIN_STATE_CELLS_PER_DISEASE_CONTRAST = mod.MIN_STATE_CELLS_PER_DISEASE_CONTRAST
MIN_REPLICATES_PER_GROUP = mod.MIN_REPLICATES_PER_GROUP


CONTRASTS = [
    {
        "display_label": "OSCC",
        "panel": "Oral / periodontal",
        "disease_labels": ["OSCC"],
        "disease_panels": ["Oral mucosa"],
        "ref_groups": [
            "Normal_buccal_mucosa",
            "Normal_tongue_mucosa",
            "Normal_gingival_mucosa",
            "Normal_generic_oral_cavity",
        ],
    },
    {
        "display_label": "Leukoplakia",
        "panel": "Oral / periodontal",
        "disease_labels": ["Leukoplakia"],
        "disease_panels": ["Oral mucosa"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "OLP",
        "panel": "Oral / periodontal",
        "disease_labels": ["OLP"],
        "disease_panels": ["Oral mucosa"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "OSF",
        "panel": "Oral / periodontal",
        "disease_labels": ["OSF"],
        "disease_panels": ["Oral mucosa"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "Pemphigoid",
        "panel": "Oral / periodontal",
        "disease_labels": ["Pemphigoid"],
        "disease_panels": ["Oral mucosa"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "Pemphigus",
        "panel": "Oral / periodontal",
        "disease_labels": ["Pemphigus"],
        "disease_panels": ["Oral mucosa"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "Gingivitis",
        "panel": "Oral / periodontal",
        "disease_labels": ["Gingivitis"],
        "disease_panels": ["Periodontal"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "Periodontitis",
        "panel": "Oral / periodontal",
        "disease_labels": ["Periodontitis"],
        "disease_panels": ["Periodontal"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "Apical perio.",
        "panel": "Oral / periodontal",
        "disease_labels": ["Apical Periodontitis"],
        "disease_panels": ["Periodontal"],
        "ref_groups": ["Normal_buccal_mucosa", "Normal_tongue_mucosa", "Normal_gingival_mucosa", "Normal_generic_oral_cavity"],
    },
    {
        "display_label": "OPSCC",
        "panel": "Oropharyngeal",
        "disease_labels": ["OPSCC"],
        "disease_panels": ["Oropharyngeal", "Tonsil"],
        "ref_groups": ["Normal_oropharyngeal_mucosa"],
    },
    {
        "display_label": "Tonsillitis",
        "panel": "Tonsil",
        "disease_labels": ["Tonsillitis"],
        "disease_panels": ["Tonsil"],
        "ref_groups": ["Normal_tonsil"],
    },
    {
        "display_label": "Sjogren's",
        "panel": "Salivary",
        "disease_labels": ["Sjogren's Disease"],
        "disease_panels": ["Salivary"],
        "ref_groups": ["Normal_salivary_gland"],
    },
    {
        "display_label": "Sicca",
        "panel": "Salivary",
        "disease_labels": ["Sicca"],
        "disease_panels": ["Salivary"],
        "ref_groups": ["Normal_salivary_gland"],
    },
    {
        "display_label": "Chronic sial.",
        "panel": "Salivary",
        "disease_labels": ["Chronic Sialadenitis"],
        "disease_panels": ["Salivary"],
        "ref_groups": ["Normal_salivary_gland"],
    },
    {
        "display_label": "PA",
        "panel": "Salivary",
        "disease_labels": ["Pleomorphic Adenoma"],
        "disease_panels": ["Salivary"],
        "ref_groups": ["Normal_salivary_gland"],
    },
    {
        "display_label": "ACC",
        "panel": "Salivary",
        "disease_labels": ["ACC"],
        "disease_panels": ["Salivary"],
        "ref_groups": ["Normal_salivary_gland"],
    },
    {
        "display_label": "Caries",
        "panel": "Dental pulp",
        "disease_labels": ["Caries"],
        "disease_panels": ["Dental pulp"],
        "ref_groups": ["Normal_dental_pulp"],
    },
    {
        "display_label": "Pulpitis",
        "panel": "Dental pulp",
        "disease_labels": ["Pulpitis"],
        "disease_panels": ["Dental pulp"],
        "ref_groups": ["Normal_dental_pulp"],
    },
]

ROW_ORDER = [x["display_label"] for x in CONTRASTS]
PANEL_COLORS = mod.DISPLAY_PANEL_COLORS
PANEL_ORDER = mod.DISPLAY_PANEL_ORDER


def subset_cells(analysis: pd.DataFrame, cfg: dict, group_type: str) -> pd.DataFrame:
    if group_type == "Disease":
        return analysis[
            analysis["analysis_group_type"].eq("Disease")
            & analysis["display_label"].isin(cfg["disease_labels"])
            & analysis["panel"].isin(cfg["disease_panels"])
        ].copy()
    return analysis[
        analysis["analysis_group_type"].eq("Healthy")
        & analysis["analysis_ref_group"].isin(cfg["ref_groups"])
    ].copy()


def per_replicate_props(cells: pd.DataFrame, state: str, parent: str) -> tuple[np.ndarray, int, int]:
    parent_cells = cells[cells["celltype_level3"].eq(parent)]
    if parent_cells.empty:
        return np.array([], dtype=float), 0, 0
    state_cells = cells[cells["celltype_level4"].eq(state)]
    parent_counts = parent_cells.groupby("replicate_id", observed=True).size()
    state_counts = state_cells.groupby("replicate_id", observed=True).size()
    vals = []
    state_total = 0
    parent_total = 0
    for rid, denom in parent_counts.items():
        if denom < MIN_PARENT_CELLS_PER_REPLICATE:
            continue
        numer = int(state_counts.get(rid, 0))
        vals.append(numer / int(denom))
        state_total += numer
        parent_total += int(denom)
    return np.asarray(vals, dtype=float), state_total, parent_total


def build_effects(analysis: pd.DataFrame) -> pd.DataFrame:
    from scipy import stats

    work = analysis.copy()
    work["replicate_id"] = work["dataset_name"].astype(str) + "||" + work["donor_id"].astype(str)
    parent_df = mod.infer_level4_parent_map(work)
    parent_map = dict(zip(parent_df["celltype_level4"], parent_df["parent_level3"]))

    rows = []
    for cfg in CONTRASTS:
        disease_cells = subset_cells(work, cfg, "Disease")
        healthy_cells = subset_cells(work, cfg, "Healthy")
        for state, parent in parent_map.items():
            dvals, d_state, d_parent = per_replicate_props(disease_cells, state, parent)
            hvals, h_state, h_parent = per_replicate_props(healthy_cells, state, parent)
            if len(dvals) < MIN_REPLICATES_PER_GROUP or len(hvals) < MIN_REPLICATES_PER_GROUP:
                continue
            mean_d = float(np.mean(dvals))
            mean_h = float(np.mean(hvals))
            delta = mean_d - mean_h
            try:
                pval = float(stats.mannwhitneyu(dvals, hvals, alternative="two-sided").pvalue)
            except ValueError:
                pval = np.nan
            rows.append(
                {
                    "celltype_level4": state,
                    "parent_level3": parent,
                    "display_label": cfg["display_label"],
                    "panel": cfg["panel"],
                    "n_replicates_disease": int(len(dvals)),
                    "n_replicates_normal": int(len(hvals)),
                    "n_state_cells_disease": int(d_state),
                    "n_state_cells_normal": int(h_state),
                    "n_parent_cells_disease": int(d_parent),
                    "n_parent_cells_normal": int(h_parent),
                    "mean_prop_disease": mean_d,
                    "mean_prop_normal": mean_h,
                    "delta_pp_within_parent": 100 * delta,
                    "log2_relative_fc": float(np.log2((mean_d + PSEUDO_PROP) / (mean_h + PSEUDO_PROP))),
                    "p_value": pval,
                }
            )
    effects = pd.DataFrame(rows)
    effects["FDR_by_contrast"] = np.nan
    for label, idx in effects.groupby("display_label").groups.items():
        effects.loc[idx, "FDR_by_contrast"] = mod.bh_adjust_values(effects.loc[idx, "p_value"])
    effects["significant"] = effects["FDR_by_contrast"].lt(0.05)
    out = RESULTS / f"celltype_level4_{OUT_SUFFIX}_within_parent_effects.tsv"
    effects.to_csv(out, sep="\t", index=False)
    return effects


def select_states(effects: pd.DataFrame, top_up=20, top_down=20) -> pd.DataFrame:
    effects = effects.copy()
    effects["increased_sig"] = (
        effects["FDR_by_contrast"].lt(0.05)
        & effects["delta_pp_within_parent"].gt(0)
        & effects["n_state_cells_disease"].ge(MIN_STATE_CELLS_PER_DISEASE_CONTRAST)
    )
    pos = effects[effects["increased_sig"]].copy()
    pos = pos[~pos.apply(lambda r: mod.is_excluded_level4_state(r["celltype_level4"], r["parent_level3"]), axis=1)]
    up_summary = (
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
    up_summary["top_positive_disease"] = up_summary["celltype_level4"].map(top_map)
    up_summary["passes_increased_screen"] = (
        up_summary["n_positive_sig_contrasts"].ge(1)
        & (up_summary["max_delta_pp"].ge(0.5) | up_summary["max_relative_fc"].ge(2.0))
    )
    selected_seed = up_summary[up_summary["passes_increased_screen"]].sort_values(
        ["passes_increased_screen", "n_positive_sig_contrasts", "max_delta_pp", "mean_positive_delta_pp"],
        ascending=[False, False, False, False],
    )
    up = selected_seed.sort_values("max_delta_pp", ascending=False).head(top_up).copy()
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
        )
        .reset_index()
    )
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
    ]
    for col in keep:
        if col not in up:
            up[col] = np.nan
        if col not in down:
            down[col] = np.nan
    selected = pd.concat([up[keep], down[keep]], ignore_index=True)
    selected["selection_rank"] = np.arange(1, len(selected) + 1)
    selected.to_csv(RESULTS / f"selected_level4_up{top_up}_down{top_down}_{OUT_SUFFIX}_states.tsv", sep="\t", index=False)
    return selected


def fdr_stars(x: float) -> str:
    if pd.isna(x):
        return ""
    if x < 0.001:
        return "***"
    if x < 0.01:
        return "**"
    if x < 0.05:
        return "*"
    return ""


def plot_heatmap(effects: pd.DataFrame, selected: pd.DataFrame) -> None:
    cell_order = selected["celltype_level4"].tolist()
    selected_idx = selected.set_index("celltype_level4")
    parent_map = dict(zip(selected["celltype_level4"], selected["parent_level3"]))
    direction_map = dict(zip(selected["celltype_level4"], selected["selection_direction"]))
    lineage_vals = [parent_map[c] for c in cell_order]
    lineage_unique = list(dict.fromkeys(lineage_vals))
    lineage_cols = mod.lineage_palette(lineage_unique)

    mat = effects.pivot_table(index="display_label", columns="celltype_level4", values="delta_pp_within_parent", aggfunc="first")
    fdr = effects.pivot_table(index="display_label", columns="celltype_level4", values="FDR_by_contrast", aggfunc="first")
    mat = mat.reindex(ROW_ORDER, columns=cell_order).dropna(how="all")
    fdr = fdr.reindex(mat.index, columns=cell_order)
    panel_map = {x["display_label"]: x["panel"] for x in CONTRASTS}
    row_info = pd.DataFrame({"label": mat.index.tolist()})
    row_info["panel"] = row_info["label"].map(panel_map)

    finite = mat.to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    vmax = max(5, np.nanpercentile(np.abs(finite), 95)) if finite.size else 5
    vmax = min(vmax, 80)
    cmap = mpl.cm.RdBu_r
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    x_positions = np.arange(len(cell_order), dtype=float)
    y_positions = np.arange(len(row_info), dtype=float)
    direction_boundary_x = [
        float(i) - 0.5
        for i in range(1, len(cell_order))
        if direction_map[cell_order[i]] != direction_map[cell_order[i - 1]]
    ]
    panel_boundary_y = [
        float(i) - 0.5
        for i in range(1, len(row_info))
        if row_info.loc[i, "panel"] != row_info.loc[i - 1, "panel"]
    ]

    fig_w = max(15.0, 0.34 * len(cell_order) + 5.7)
    fig_h = max(6.4, 0.41 * len(row_info) + 2.8)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(
        nrows=2,
        ncols=4,
        width_ratios=[1, 0.022, 0.038, 0.19],
        height_ratios=[0.28, 1],
        hspace=0.12,
        wspace=0.035,
    )
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    cax = fig.add_subplot(gs[1, 1])
    ax_gap = fig.add_subplot(gs[:, 2])
    ax_gap.set_axis_off()
    ax_anno = fig.add_subplot(gs[:, 3])

    bar_values = np.array([selected_idx.loc[c, "selection_score_pp"] for c in cell_order], dtype=float)
    ax_top.bar(x_positions, bar_values, color=[lineage_cols[x] for x in lineage_vals], alpha=0.78, width=0.72, linewidth=0)
    for xx in direction_boundary_x:
        ax_top.axvline(xx, color="#3F3F3F", linewidth=1.25)
    if direction_boundary_x:
        split_x = direction_boundary_x[0]
        ax_top.text((0 + split_x) / 2, 1.02, "Increased states", transform=ax_top.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#333333")
        ax_top.text((split_x + (len(cell_order) - 1)) / 2, 1.02, "Decreased states", transform=ax_top.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#333333")
    ax_top.set_ylabel("Max |pp|", fontsize=9.4)
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=8.3)
    ax_top.spines[["top", "right"]].set_visible(False)

    for yi, rid in zip(y_positions, mat.index):
        for xi, cell in zip(x_positions, cell_order):
            val = mat.loc[rid, cell]
            color = "#F3F3F3" if not np.isfinite(val) else cmap(norm(val))
            ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, facecolor=color, edgecolor="white", linewidth=0.72))
            star = fdr_stars(fdr.loc[rid, cell])
            if star:
                ax.text(xi, yi, star, ha="center", va="center", fontsize=6.4, fontweight="bold", color="black", path_effects=[pe.withStroke(linewidth=0.75, foreground="white")])

    ax.set_xlim(-0.5, len(cell_order) - 0.5)
    ax.set_ylim(max(y_positions) + 0.5, min(y_positions) - 0.5)
    for yy in panel_boundary_y:
        ax.axhline(yy, color="#565656", linewidth=1.15, zorder=5)
    for xx in direction_boundary_x:
        ax.axvline(xx, color="#3F3F3F", linewidth=1.25, zorder=5)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([mod.clean_cell_label(x) for x in cell_order], rotation=55, ha="right", va="top", fontsize=7.55)
    for tick, lin in zip(ax.get_xticklabels(), lineage_vals):
        tick.set_color(lineage_cols[lin])
        tick.set_fontweight("bold")
        tick.set_rotation_mode("anchor")
        tick.set_horizontalalignment("right")
        tick.set_verticalalignment("top")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(row_info["label"].tolist(), fontsize=9.35)
    for tick, panel in zip(ax.get_yticklabels(), row_info["panel"]):
        tick.set_color(PANEL_COLORS.get(panel, "#222222"))
        tick.set_fontweight("bold" if panel == "Oral / periodontal" else "normal")
    ax.tick_params(length=0)
    ax.set_title("Tissue-matched level4 abundance change", loc="left", fontsize=12.0, fontweight="bold", pad=8)
    for sp in ax.spines.values():
        sp.set_linewidth(0.9)
        sp.set_color("#222222")

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.set_title("Change (pp)", fontsize=8.4, pad=6)
    cb.ax.tick_params(labelsize=7.8)
    mod.draw_level4_annotation_panel(ax_anno, row_info, lineage_unique, lineage_cols)

    out = FIGURES / f"level4_tissue_matched_all_diseases_delta_pp_heatmap_{OUT_SUFFIX}"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=500, bbox_inches="tight")
    plt.close(fig)
    mat.to_csv(RESULTS / f"{out.name}_matrix.tsv", sep="\t")
    selected.to_csv(RESULTS / f"{out.name}_cell_order.tsv", sep="\t", index=False)


def main() -> None:
    mod.setup_plotting()
    meta = mod.clean_meta(pd.read_csv(mod.SAMPLE_META, sep="\t"))
    design, sample_map = mod.build_design(meta)
    obs = mod.read_cell_metadata()
    analysis = mod.build_analysis_cells(obs, sample_map)
    effects = build_effects(analysis)
    selected = select_states(effects)
    plot_heatmap(effects, selected)
    print("Done pooled oral/periodontal level4 heatmap")


if __name__ == "__main__":
    main()
