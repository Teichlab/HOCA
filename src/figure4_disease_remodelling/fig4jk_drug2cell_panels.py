#!/usr/bin/env python
"""Fig. 4j-k: the Drug2Cell panel and its drug-category Sankey.

The Sankey groups the same drugs and cell states the dot plot shows, so both read
one set of orders and colours.
"""

from __future__ import annotations
import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from textwrap import wrap
import matplotlib.patheffects as pe
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
ROOT = Path(f"{HOCA_DATA}/disease_abundance/drug2cell")
TIER_ROOT = ROOT / "mechanism_approved_maxphase4"
RESULTS = TIER_ROOT / "results"
FIGURES = TIER_ROOT / "figures"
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
CELL_DISPLAY = {
    "MHC-II+ basal epi": "MHC-II+ basal",
    "FSCN1+ activated basal": "FSCN1+ act. basal",
    "CXCL9+ macrophage": "CXCL9+ mac",
    "EM cytotoxic CD8 T": "EM cyto CD8 T",
    "Exhausted CD8 T": "Exh. CD8 T",
    "SPARC+ pericyte": "SPARC+ pericyte",
    "IL6+ venous endo": "IL6+ ven. endo",
    "γδ T": "γδ T",
}
DRUG_DISPLAY = {
    "Tacrolimus Anhydrous": "Tacrolimus",
    "Triamcinolone Acetonide": "Triamcinolone",
    "Clobetasol Propionate": "Clobetasol",
}
CELL_COLORS = {
    "MHC-II+ basal epi": "#B8860B",
    "FSCN1+ activated basal": "#8C6D31",
    "CXCL6+ fib": "#9C9EDE",
    "CTHRC1+ myofib": "#393B79",
    "CXCL9+ macrophage": "#8C564B",
    "EM cytotoxic CD8 T": "#637939",
    "Exhausted CD8 T": "#B5CF6B",
    "CXCL13+ Tph": "#8BAE3C",
    "γδ T": "#756BB1",
    "SPARC+ pericyte": "#7B4173",
    "IL6+ venous endo": "#CE6DBD",
}
DRUGS = [
    ("Nintedanib", "fibrovascular remodel"),
    ("Imatinib", "fibrovascular remodel"),
    ("Tivozanib", "fibrovascular remodel"),
    ("Dexamethasone", "mucosal immune standards"),
    ("Tacrolimus Anhydrous", "mucosal immune standards"),
    ("Cyclosporine", "mucosal immune standards"),
    ("Abrocitinib", "JAK/TYK axis"),
    ("Baricitinib", "JAK/TYK axis"),
    ("Ritlecitinib", "JAK/TYK axis"),
    ("Tocilizumab", "IL-axis biologic"),
    ("Siltuximab", "IL-axis biologic"),
    ("Dupilumab", "IL-axis biologic"),
    ("Adalimumab", "TNF axis"),
    ("Etanercept", "TNF axis"),
    ("Axatilimab", "myeloid / CSF1R"),
    ("Pexidartinib", "myeloid / CSF1R"),
    ("Celecoxib", "COX / NSAID"),
    ("Diclofenac", "COX / NSAID"),
    ("Apremilast", "PDE4 / antimetabolite"),
    ("Methotrexate", "PDE4 / antimetabolite"),
    ("Cetuximab", "OSCC EGFR"),
    ("Pembrolizumab", "OSCC checkpoint"),
    ("Relatlimab", "OSCC checkpoint"),
]
PLOT_GROUPS = {
    drug: group for drug, group in DRUGS
}
PLOT_GROUP_LABELS = {
    "fibrovascular remodel": "Fibro-\nvascular",
    "mucosal immune standards": "Mucosal\nimmune",
    "JAK/TYK axis": "JAK/TYK\naxis",
    "IL-axis biologic": "IL-axis\nbiologic",
    "TNF axis": "TNF",
    "myeloid / CSF1R": "CSF1R",
    "COX / NSAID": "COX2",
    "PDE4 / antimetabolite": "PDE4/\nDHFR",
    "OSCC EGFR": "EGFR",
    "OSCC checkpoint": "Check\npoint",
}
PLOT_GROUP_COLORS = {
    "fibrovascular remodel": "#637939",
    "mucosal immune standards": "#E7BA52",
    "JAK/TYK axis": "#393B79",
    "IL-axis biologic": "#843C39",
    "TNF axis": "#AD494A",
    "myeloid / CSF1R": "#D6616B",
    "COX / NSAID": "#8C6D31",
    "PDE4 / antimetabolite": "#BD9E39",
    "OSCC EGFR": "#6B6ECF",
    "OSCC checkpoint": "#5254A3",
}
def size_from_score(values: object) -> np.ndarray:
    v = np.clip(np.asarray(values, dtype=float), 0, None)
    vmax = np.nanpercentile(v[v > 0], 96) if np.any(v > 0) else 1
    return 8.0 + 290.0 * np.sqrt(np.clip(v, 0, vmax) / max(vmax, 1e-12))
def load_scores() -> pd.DataFrame:
    per_drug = pd.read_csv(RESULTS / "Drug2Cell_cell_specific_per_drug_scores.tsv", sep="\t", low_memory=False)
    per_drug = per_drug.sort_values("cell_specific_priority", ascending=False).copy()
    per_drug["in_curated_oral_panel"] = per_drug["drug"].isin({drug for drug, _ in DRUGS})
    per_drug.to_csv(RESULTS / "Drug2Cell_all_mechanism_approved_candidates_ranked.tsv", sep="\t", index=False)

    score = pd.read_csv(RESULTS / "Drug2Cell_cell_specific_drug_cell_scores.tsv", sep="\t", low_memory=False)
    if score.empty:
        raise RuntimeError("Empty score table; run compute/run_target_drug2cell.py first.")
    drug_group = dict(DRUGS)
    order = {drug: i for i, (drug, _) in enumerate(DRUGS)}
    score = score[score["drug"].isin(order)].copy()
    score["curated_group"] = score["drug"].map(drug_group)
    score["plot_group"] = score["drug"].map(PLOT_GROUPS)
    score["drug_order"] = score["drug"].map(order)
    score["cell_order"] = score["celltype_level4"].map({c: i for i, c in enumerate(reversed(CELL_ORDER))})
    score.to_csv(RESULTS / "Drug2Cell_curated_drug_panel_scores.tsv", sep="\t", index=False)

    missing = sorted(set(order) - set(score["drug"].unique()), key=lambda d: order[d])
    pd.DataFrame({"missing_curated_drug": missing}).to_csv(
        RESULTS / "Drug2Cell_curated_drug_panel_missing.tsv",
        sep="\t",
        index=False,
    )
    return score
def plot(
    score: pd.DataFrame,
    palette: dict[str, str] | None = None,
    output_suffix: str = "",
    score_cmap: str = "viridis",
) -> None:
    palette = palette or PLOT_GROUP_COLORS
    order = [drug for drug, _ in DRUGS if drug in set(score["drug"])]
    x_map = {d: i for i, d in enumerate(order)}
    score["x"] = score["drug"].map(x_map)
    score["y"] = score["cell_order"]
    score["is_top_cell"] = score["celltype_level4"].eq(score["top_cell"])

    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(9.2, 5.35))

    group_by_drug = {drug: PLOT_GROUPS.get(drug, group) for drug, group in DRUGS}
    group_ranges = []
    start = 0
    current_group = group_by_drug[order[0]]
    for i, drug in enumerate(order[1:], start=1):
        group = group_by_drug[drug]
        if group != current_group:
            group_ranges.append((current_group, start, i - 1))
            start = i
            current_group = group
    group_ranges.append((current_group, start, len(order) - 1))
    for group, left_idx, right_idx in group_ranges:
        ax.axvspan(
            left_idx - 0.5,
            right_idx + 0.5,
            color=palette.get(group, "#DDDDDD"),
            alpha=0.14,
            zorder=0,
            linewidth=0,
        )
    for _, _, right in group_ranges[:-1]:
        ax.axvline(right + 0.5, color="#FFFFFF", linewidth=1.6, zorder=1)

    vmax = np.nanpercentile(score["drug_cell_score"][score["drug_cell_score"] > 0], 96)
    sc = ax.scatter(
        score["x"],
        score["y"],
        s=size_from_score(score["drug_cell_score"]) * 0.78,
        c=np.clip(score["drug_cell_score"], 0, vmax),
        cmap=score_cmap,
        vmin=0,
        vmax=vmax,
        edgecolor=np.where(score["is_top_cell"], "#111111", "#555555"),
        linewidth=np.where(score["is_top_cell"], 0.75, 0.25),
        alpha=0.94,
        zorder=3,
    )
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylim(-0.62, len(CELL_ORDER) - 0.02)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([DRUG_DISPLAY.get(d, d) for d in order], rotation=45, ha="right", va="top", fontsize=7.6)
    for tick, drug in zip(ax.get_xticklabels(), order):
        group = group_by_drug.get(drug, "")
        tick.set_color(palette.get(group, "#333333"))
    ax.set_yticks(range(len(CELL_ORDER)))
    ax.set_yticklabels([CELL_DISPLAY.get(c, c) for c in reversed(CELL_ORDER)], fontsize=8.5)
    for tick, cell in zip(ax.get_yticklabels(), reversed(CELL_ORDER)):
        tick.set_color(CELL_COLORS.get(cell, "#333333"))
    ax.grid(which="major", axis="y", color="#E8E8E8", linewidth=0.42)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")

    # Compact group labels above continuous group blocks.
    for gi, (group, left, right) in enumerate(group_ranges):
        label = PLOT_GROUP_LABELS.get(group, group)
        narrow = (right - left) <= 0
        y = 1.012 + (0.052 if narrow and gi % 2 else 0.0)
        if group == "OSCC checkpoint":
            y = 1.070
        ax.text(
            (left + right) / 2,
            y,
            label,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=palette.get(group, "#333333"),
            linespacing=0.93,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )

    cb = fig.colorbar(sc, ax=ax, fraction=0.026, pad=0.012)
    cb.set_label("Drug-cell targetability score", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.2)

    fig.tight_layout(rect=[0.01, 0.02, 0.96, 0.955])
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"Drug2Cell_curated_drug_panel{output_suffix}.{ext}", dpi=450, transparent=True)
    plt.close(fig)
def panel_j() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    score = load_scores()
    plot(score, score_cmap="PuOr_r")

ROOT_K = Path(f"{HOCA_DATA}/disease_abundance")
DRUG2CELL_ROOT = ROOT_K / "drug2cell"
TIER_ROOT_K = DRUG2CELL_ROOT / "mechanism_approved_maxphase4"
LOGS = TIER_ROOT_K / "logs"
DISEASE_ORDER = [
    "OSCC",
    "OPSCC",
    "Leukoplakia",
    "OLP",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
]
DISEASE_COLORS = {
    "OSCC": "#E64B35",
    "OPSCC": "#7A1F59",
    "Leukoplakia": "#D9B44A",
    "OLP": "#6750A4",
    "OSF": "#B35806",
    "Pemphigoid": "#8C6BB1",
    "Pemphigus": "#9E9AC8",
    "Gingivitis": "#4DBBAE",
    "Periodontitis": "#3CB878",
    "Apical Periodontitis": "#66C7DD",
}
NODE_W = 0.017
LABEL_STROKE = [pe.withStroke(linewidth=3.2, foreground="white")]
CATEGORY_DISPLAY = {
    "fibrovascular remodel": "Fibrovascular",
    "mucosal immune standards": "Mucosal immune",
    "JAK/TYK axis": "JAK/TYK axis",
    "IL-axis biologic": "IL-axis biologic",
    "TNF axis": "TNF",
    "myeloid / CSF1R": "CSF1R",
    "COX / NSAID": "COX2",
    "PDE4 / antimetabolite": "PDE4/DHFR",
    "OSCC EGFR": "EGFR",
    "OSCC checkpoint": "Checkpoint",
}
def setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
        }
    )
def wrap_label(text: object, width: int = 18) -> str:
    return "\n".join(wrap(str(text), width=width, break_long_words=False))
def ribbon_path(x0: float, y0b: float, y0t: float, x1: float, y1b: float, y1t: float) -> MplPath:
    dx = x1 - x0
    c0 = x0 + dx * 0.48
    c1 = x1 - dx * 0.48
    verts = [
        (x0, y0t),
        (c0, y0t),
        (c1, y1t),
        (x1, y1t),
        (x1, y1b),
        (c1, y1b),
        (c0, y0b),
        (x0, y0b),
        (x0, y0t),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    return MplPath(verts, codes)
def draw_ribbon(ax, x0, seg0, x1, seg1, color, alpha=0.38, zorder=1) -> None:
    path = ribbon_path(x0, seg0[0], seg0[1], x1, seg1[0], seg1[1])
    patch = PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, transform=ax.transData, zorder=zorder)
    ax.add_patch(patch)
def balanced_nodes(order: list[str], *, y_top=0.93, y_bottom=0.07, gap=0.012) -> dict[str, dict[str, float]]:
    usable = y_top - y_bottom - gap * max(len(order) - 1, 0)
    height = usable / max(len(order), 1)
    nodes = {}
    cursor = y_top
    for name in order:
        nodes[name] = {
            "bottom": cursor - height,
            "top": cursor,
            "center": cursor - height / 2,
            "height": height,
            "value": 1.0,
        }
        cursor -= height + gap
    return nodes
def compressed_nodes(
    order: list[str],
    totals: pd.Series,
    *,
    y_top=0.93,
    y_bottom=0.07,
    gap=0.012,
    floor_fraction=0.35,
) -> dict[str, dict[str, float]]:
    values = pd.to_numeric(totals.reindex(order).fillna(0.0), errors="coerce").fillna(0.0)
    weights = np.sqrt(values.clip(lower=0))
    if len(weights) and float(weights.max()) > 0:
        weights = weights + floor_fraction * float(weights.max())
    else:
        weights = pd.Series(1.0, index=order)
    usable = y_top - y_bottom - gap * max(len(order) - 1, 0)
    scale = usable / max(float(weights.sum()), 1e-12)
    nodes = {}
    cursor = y_top
    for name in order:
        height = float(weights.loc[name]) * scale
        nodes[name] = {
            "bottom": cursor - height,
            "top": cursor,
            "center": cursor - height / 2,
            "height": height,
            "value": float(values.loc[name]),
            "plot_weight": float(weights.loc[name]),
        }
        cursor -= height + gap
    return nodes
def allocate_balanced_segments(
    edges: pd.DataFrame,
    source_col: str,
    target_col: str,
    value_col: str,
    source_nodes: dict[str, dict[str, float]],
    target_nodes: dict[str, dict[str, float]],
    source_order: list[str],
    target_order: list[str],
):
    edges = edges.copy()
    edges["_plot_value"] = np.sqrt(pd.to_numeric(edges[value_col], errors="coerce").clip(lower=0))
    value_lookup = edges.set_index([source_col, target_col])["_plot_value"].to_dict()

    source_segments = {}
    for source in source_order:
        total = sum(value_lookup.get((source, target), 0.0) for target in target_order)
        cursor = source_nodes[source]["top"]
        for target in target_order:
            value = value_lookup.get((source, target), 0.0)
            if value <= 0 or total <= 0:
                continue
            height = source_nodes[source]["height"] * value / total
            source_segments[(source, target)] = (cursor - height, cursor)
            cursor -= height

    target_segments = {}
    for target in target_order:
        total = sum(value_lookup.get((source, target), 0.0) for source in source_order)
        cursor = target_nodes[target]["top"]
        for source in source_order:
            value = value_lookup.get((source, target), 0.0)
            if value <= 0 or total <= 0:
                continue
            height = target_nodes[target]["height"] * value / total
            target_segments[(source, target)] = (cursor - height, cursor)
            cursor -= height
    return source_segments, target_segments
def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    abundance = pd.read_csv(RESULTS / "curated_target_cells_disease_cell_edges.tsv", sep="\t")
    abundance = abundance.rename(columns={"display_label": "disease"}).copy()
    abundance = abundance[abundance["disease"].isin(DISEASE_ORDER)].copy()
    abundance = abundance[abundance["celltype"].isin(CELL_ORDER)].copy()
    abundance["abundance_delta_pp"] = pd.to_numeric(abundance["abundance_delta_pp"], errors="coerce")
    abundance = abundance[abundance["abundance_delta_pp"].notna() & (abundance["abundance_delta_pp"] > 0)].copy()

    score = pd.read_csv(RESULTS / "Drug2Cell_curated_drug_panel_scores.tsv", sep="\t")
    score = score[score["celltype_level4"].isin(CELL_ORDER)].copy()
    score["drug_cell_score"] = pd.to_numeric(score["drug_cell_score"], errors="coerce").fillna(0.0).clip(lower=0)
    score = score[score["drug_cell_score"] > 0].copy()
    return abundance, score
def build_edges() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    abundance, score = load_inputs()

    group_scores = (
        score.sort_values("drug_cell_score", ascending=False)
        .groupby(["celltype_level4", "lineage", "plot_group"], observed=True)
        .agg(
            cell_drug_value=("drug_cell_score", "max"),
            mean_group_score=("drug_cell_score", "mean"),
            example_drugs=("drug", lambda x: "; ".join(dict.fromkeys(map(str, x)).keys())),
            targets=("targets", lambda x: ";".join(sorted(set(map(str, x))))),
            n_drugs=("drug", "nunique"),
        )
        .reset_index()
        .rename(columns={"celltype_level4": "celltype", "plot_group": "drug_category"})
    )
    group_scores["drug_category_label"] = group_scores["drug_category"].map(CATEGORY_DISPLAY).fillna(
        group_scores["drug_category"]
    )

    raw = abundance.merge(group_scores, on=["celltype", "lineage"], how="inner")
    raw["flow_value"] = raw["abundance_delta_pp"].clip(lower=0) * raw["cell_drug_value"].clip(lower=0)
    raw = raw[raw["flow_value"] > 0].copy()
    raw.to_csv(RESULTS / "Drug2Cell_curated_drug_category_sankey_raw_flow_table.tsv", sep="\t", index=False)

    dcell = (
        raw.groupby(["disease", "celltype", "lineage"], observed=True)
        .agg(
            flow_value=("flow_value", "sum"),
            abundance_delta_pp=("abundance_delta_pp", "max"),
        )
        .reset_index()
    )
    dcell["_rank_in_disease"] = dcell.groupby("disease")["abundance_delta_pp"].rank(ascending=False, method="first")
    dcell_plot = dcell[dcell["_rank_in_disease"] <= 4].copy()

    selected_cells = set(dcell_plot["celltype"])
    raw_for_cdrug = raw[raw["celltype"].isin(selected_cells)].copy()
    cdrug = (
        raw_for_cdrug.groupby(["celltype", "drug_category", "drug_category_label", "lineage"], observed=True)
        .agg(
            flow_value=("flow_value", "sum"),
            cell_drug_value=("cell_drug_value", "max"),
            mean_group_score=("mean_group_score", "max"),
            example_drugs=("example_drugs", "first"),
            targets=("targets", "first"),
            n_drugs=("n_drugs", "max"),
        )
        .reset_index()
    )
    cdrug["_rank_in_cell"] = cdrug.groupby("celltype")["flow_value"].rank(ascending=False, method="first")
    cdrug_plot = cdrug[cdrug["_rank_in_cell"] <= 4].copy()

    dcell_plot.to_csv(
        RESULTS / "Drug2Cell_curated_drug_category_sankey_top4_disease_cell_edges.tsv",
        sep="\t",
        index=False,
    )
    cdrug_plot.to_csv(
        RESULTS / "Drug2Cell_curated_drug_category_sankey_top4_cell_drug_category_edges.tsv",
        sep="\t",
        index=False,
    )
    return raw, dcell_plot, cdrug_plot
def plot_sankey(dcell: pd.DataFrame, cdrug: pd.DataFrame) -> None:
    disease_order = [d for d in DISEASE_ORDER if d in set(dcell["disease"])]
    cell_order = [c for c in CELL_ORDER if c in set(dcell["celltype"])]
    category_order = []
    for group in [g for _, g in DRUGS]:
        if group in set(cdrug["drug_category"]) and group not in category_order:
            category_order.append(group)
    category_label = cdrug.drop_duplicates("drug_category").set_index("drug_category")["drug_category_label"].to_dict()

    disease_nodes = compressed_nodes(
        disease_order,
        dcell.groupby("disease", observed=True)["flow_value"].sum(),
        gap=0.018,
        floor_fraction=0.35,
    )
    cell_nodes = compressed_nodes(
        cell_order,
        dcell.groupby("celltype", observed=True)["flow_value"].sum(),
        gap=0.014,
        floor_fraction=0.35,
    )
    category_nodes = balanced_nodes(category_order, gap=0.010)
    d_src, d_tgt = allocate_balanced_segments(
        dcell,
        "disease",
        "celltype",
        "flow_value",
        disease_nodes,
        cell_nodes,
        disease_order,
        cell_order,
    )
    c_src, c_tgt = allocate_balanced_segments(
        cdrug,
        "celltype",
        "drug_category",
        "flow_value",
        cell_nodes,
        category_nodes,
        cell_order,
        category_order,
    )

    fig_h = max(8.2, 0.32 * max(len(category_order), len(cell_order), len(disease_order)) + 3.6)
    fig, ax = plt.subplots(figsize=(9.45, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.02, 0.98)
    ax.axis("off")
    x_d, x_c, x_drug = 0.21, 0.50, 0.79

    for row in dcell.itertuples(index=False):
        key = (row.disease, row.celltype)
        if key not in d_src or key not in d_tgt:
            continue
        draw_ribbon(
            ax,
            x_d + NODE_W / 2,
            d_src[key],
            x_c - NODE_W / 2,
            d_tgt[key],
            DISEASE_COLORS.get(row.disease, "#777777"),
            0.38,
            1,
        )
    for row in cdrug.itertuples(index=False):
        key = (row.celltype, row.drug_category)
        if key not in c_src or key not in c_tgt:
            continue
        draw_ribbon(
            ax,
            x_c + NODE_W / 2,
            c_src[key],
            x_drug - NODE_W / 2,
            c_tgt[key],
            PLOT_GROUP_COLORS.get(row.drug_category, "#777777"),
            0.38,
            2,
        )

    for disease in disease_order:
        n = disease_nodes[disease]
        color = DISEASE_COLORS.get(disease, "#777777")
        ax.add_patch(
            Rectangle(
                (x_d - NODE_W / 2, n["bottom"]),
                NODE_W,
                n["height"],
                facecolor=color,
                edgecolor="#222222",
                linewidth=1.0,
                zorder=5,
            )
        )
        ax.text(
            x_d - 0.018,
            n["center"],
            wrap_label(disease, 16),
            ha="right",
            va="center",
            fontsize=9.4,
            color="#111111",
            weight="bold",
            path_effects=LABEL_STROKE,
            zorder=6,
        )

    for cell in cell_order:
        n = cell_nodes[cell]
        color = CELL_COLORS.get(cell, "#777777")
        ax.add_patch(
            Rectangle(
                (x_c - NODE_W / 2, n["bottom"]),
                NODE_W,
                n["height"],
                facecolor=color,
                edgecolor="#222222",
                linewidth=1.0,
                zorder=5,
            )
        )
        ax.text(
            x_c + 0.018,
            n["center"],
            wrap_label(CELL_DISPLAY.get(cell, cell), 20),
            ha="left",
            va="center",
            fontsize=8.9,
            color="#111111",
            weight="bold",
            path_effects=LABEL_STROKE,
            zorder=6,
        )

    for category in category_order:
        n = category_nodes[category]
        color = PLOT_GROUP_COLORS.get(category, "#777777")
        ax.add_patch(
            Rectangle(
                (x_drug - NODE_W / 2, n["bottom"]),
                NODE_W,
                n["height"],
                facecolor=color,
                edgecolor="#222222",
                linewidth=1.0,
                zorder=5,
            )
        )
        label = category_label.get(category, category).replace("\n", " ")
        ax.text(
            x_drug + 0.018,
            n["center"],
            wrap_label(label, 18),
            ha="left",
            va="center",
            fontsize=8.7,
            color="#111111",
            weight="bold",
            path_effects=LABEL_STROKE,
            zorder=6,
        )

    ax.text(x_d, 0.965, "Disease", ha="center", va="top", fontsize=12, weight="bold")
    ax.text(x_c, 0.965, "Cell type", ha="center", va="top", fontsize=12, weight="bold")
    ax.text(x_drug, 0.965, "Drug category", ha="center", va="top", fontsize=12, weight="bold")
    ax.text(
        0.50,
        0.035,
        "Balanced Sankey: top 4 cell states per disease by within-parent increase; top 4 curated drug categories per cell by abundance-weighted targetability.",
        ha="center",
        va="bottom",
        fontsize=9.1,
        color="0.30",
    )

    for ext in ["pdf", "png"]:
        fig.savefig(
            FIGURES / f"Drug2Cell_curated_drug_category_sankey.{ext}",
            bbox_inches="tight",
            dpi=430,
            transparent=True,
        )
    plt.close(fig)
def panel_k() -> None:
    setup()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    raw, dcell, cdrug = build_edges()
    plot_sankey(dcell, cdrug)


if __name__ == "__main__":
    panel_j()
    panel_k()
