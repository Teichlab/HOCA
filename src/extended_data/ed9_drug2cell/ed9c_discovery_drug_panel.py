#!/usr/bin/env python3
"""Discovery-tier Drug2Cell candidate panel.

Plots the drug-by-cell-type targetability panel for the translatable
discovery candidates, scored from the expanded ChEMBL named-activity
tier (pCHEMBL >= 7).
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(f"{HOCA_DATA}/disease_abundance/drug2cell")
TIER_ROOT = ROOT / "discovery_expanded_named_activity_pchembl7"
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
    "IL6+ venous endo": "IL6+ ven. endo",
    "γδ T": "γδ T",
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

CURATED_DRUGS = [
    ("Avacopan", "Complement"),
    ("Iptacopan", "Complement"),
    ("Danicopan", "Complement"),
    ("Pegcetacoplan", "Complement"),
    ("Sutimlimab", "Complement"),
    ("Axatilimab", "Myeloid-cytokine/JAK"),
    ("Siltuximab", "Myeloid-cytokine/JAK"),
    ("Peficitinib", "Myeloid-cytokine/JAK"),
    ("Omaveloxolone", "Nrf2/stress"),
    ("Etrasimod", "S1P immune trafficking"),
    ("Icatibant", "Vascular permeability/adhesion"),
    ("Crizanlizumab", "Vascular permeability/adhesion"),
    ("Pranlukast", "Leukotriene axis"),
]

GROUP_LABELS = {
    "Complement": "Complement",
    "Myeloid-cytokine/JAK": "Myeloid-\ncytokine/JAK",
    "Nrf2/stress": "Nrf2/\nstress",
    "S1P immune trafficking": "S1P immune\ntrafficking",
    "Vascular permeability/adhesion": "Vascular perm./\nadhesion",
    "Leukotriene axis": "Leukotriene\naxis",
}
GROUP_COLORS = {
    "Complement": "#3B6EA5",
    "Myeloid-cytokine/JAK": "#A83E3E",
    "Nrf2/stress": "#3E8E41",
    "S1P immune trafficking": "#79B473",
    "Vascular permeability/adhesion": "#D98A3D",
    "Leukotriene axis": "#8A5FA8",
}

CLASSIC_RED_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "classic_red_target_score",
    ["#F7F7F7", "#FEE5D9", "#FCBBA1", "#FB6A4A", "#CB181D", "#67000D"],
    N=256,
)


def size_from_score(values: object) -> np.ndarray:
    v = np.clip(np.asarray(values, dtype=float), 0, None)
    vmax = np.nanpercentile(v[v > 0], 96) if np.any(v > 0) else 1
    return 8.0 + 290.0 * np.sqrt(np.clip(v, 0, vmax) / max(vmax, 1e-12))

def load_scores() -> pd.DataFrame:
    score = pd.read_csv(RESULTS / "chembl_drug2cell_celltype_scores.tsv", sep="\t", low_memory=False)
    score["mean_score"] = pd.to_numeric(score["mean_score"], errors="coerce")
    group = dict(CURATED_DRUGS)
    order = {drug: i for i, (drug, _) in enumerate(CURATED_DRUGS)}
    selected = score[score["drug"].isin(order)].copy()
    top_cell = (
        selected.loc[selected.groupby("drug")["mean_score"].idxmax(), ["drug", "celltype_level4"]]
        .rename(columns={"celltype_level4": "top_cell"})
    )
    selected = selected.merge(top_cell, on="drug", how="left")
    selected["curated_group"] = selected["drug"].map(group)
    selected["drug_order"] = selected["drug"].map(order)
    selected["cell_order"] = selected["celltype_level4"].map({c: i for i, c in enumerate(reversed(CELL_ORDER))})
    selected = selected.sort_values(["drug_order", "cell_order"])
    selected.to_csv(RESULTS / "Drug2Cell_discovery_translatable_candidate_panel_scores.tsv", sep="\t", index=False)
    return selected

def plot(score: pd.DataFrame) -> None:
    order = [drug for drug, _ in CURATED_DRUGS if drug in set(score["drug"])]
    if not order:
        raise RuntimeError("No curated discovery drugs were found in the score table.")
    score = score[score["drug"].isin(order)].copy()
    x_map = {d: i for i, d in enumerate(order)}
    score["x"] = score["drug"].map(x_map)
    score["y"] = score["cell_order"]
    score["is_top_cell"] = score["celltype_level4"].eq(score["top_cell"])

    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42
    fig_width = max(7.2, min(11.0, 0.31 * len(order) + 1.8))
    fig, ax = plt.subplots(figsize=(fig_width, 5.55))

    group_by_drug = dict(CURATED_DRUGS)
    group_ranges: list[tuple[str, int, int]] = []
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
            color=GROUP_COLORS.get(group, "#DDDDDD"),
            alpha=0.14,
            zorder=0,
            linewidth=0,
        )
    for _, _, right in group_ranges[:-1]:
        ax.axvline(right + 0.5, color="#FFFFFF", linewidth=1.4, zorder=1)

    positive = score["mean_score"][score["mean_score"] > 0]
    vmax = np.nanpercentile(positive, 96) if len(positive) else 1.0
    edge = np.where(score["is_top_cell"], "#111111", "#555555")
    line_width = np.where(score["is_top_cell"], 0.75, 0.25)
    sc = ax.scatter(
        score["x"],
        score["y"],
        s=size_from_score(score["mean_score"]) * 0.78,
        c=np.clip(score["mean_score"], 0, vmax),
        cmap=CLASSIC_RED_CMAP,
        vmin=0,
        vmax=vmax,
        edgecolor=edge,
        linewidth=line_width,
        alpha=0.94,
        zorder=3,
    )

    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylim(-0.62, len(CELL_ORDER) - 0.02)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=45, ha="right", va="top", fontsize=7.2)
    for tick, drug in zip(ax.get_xticklabels(), order):
        tick.set_color(GROUP_COLORS.get(group_by_drug.get(drug, ""), "#333333"))
    ax.set_yticks(range(len(CELL_ORDER)))
    ax.set_yticklabels([CELL_DISPLAY.get(c, c) for c in reversed(CELL_ORDER)], fontsize=8.4)
    for tick, cell in zip(ax.get_yticklabels(), reversed(CELL_ORDER)):
        tick.set_color(CELL_COLORS.get(cell, "#333333"))
    ax.grid(which="major", axis="y", color="#E8E8E8", linewidth=0.42)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")

    for gi, (group, left, right) in enumerate(group_ranges):
        label = GROUP_LABELS.get(group, group)
        narrow = (right - left) <= 0
        y = 1.013 + (0.055 if narrow and gi % 2 else 0.0)
        ax.text(
            (left + right) / 2,
            y,
            label,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=GROUP_COLORS.get(group, "#333333"),
            linespacing=0.92,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )

    cb = fig.colorbar(sc, ax=ax, fraction=0.024, pad=0.012)
    cb.set_label("Drug target axis score", fontsize=7.8)
    cb.ax.tick_params(labelsize=7.2)

    fig.tight_layout(rect=[0.01, 0.02, 0.965, 0.955])
    for ext in ["pdf", "png"]:
        fig.savefig(FIGURES / f"Drug2Cell_discovery_translatable_candidate_panel.{ext}", dpi=450, transparent=True)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    score = load_scores()
    plot(score)

if __name__ == "__main__":
    main()
