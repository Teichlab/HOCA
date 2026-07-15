#!/usr/bin/env python3
"""All-disease tissue-matched Drug2Cell figures.

Combines the ChEMBL Drug2Cell targetability tables with the all-disease
tissue-matched donor-level abundance effects, and draws the disease to cell
state to drug axis flows. Imported as a module by the curated target-cell
analysis, which supplies its own per-tier paths and palettes.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path
from textwrap import wrap

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize, to_rgba
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle


OUT = Path(f"{HOCA_DATA}/disease_abundance")
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
LOGS = OUT / "logs"
for p in [RESULTS, FIGURES, LOGS]:
    p.mkdir(parents=True, exist_ok=True)

BASE = Path(f"{HOCA_DATA}/cell_proportion")
CHEM = BASE / "miloR_publication_figures/ChEMBL_drug2cell_expansion"
CHEM_RES = CHEM / "results"
CELL_SCORES = CHEM_RES / "chembl_drug2cell_celltype_scores.tsv"
TARGET_EXPR = CHEM_RES / "chembl_target_gene_expression_by_focus_celltype.tsv"
EVIDENCE = CHEM_RES / "chembl_disease_drug_pairs_with_evidence.tsv"
LEVEL4_EFFECTS = RESULTS / "celltype_level4_all_disease_tissue_matched_contrast_effects.tsv"


DRUG_CLASS_COLORS = {
    "JAK-STAT": "#393B79",
    "EGFR/ERBB": "#8C6D31",
    "fibrovascular RTK": "#637939",
    "kinase/immune": "#843C39",
    "cytokine": "#CE6DBD",
    "chemokine": "#B5CF6B",
    "checkpoint": "#6B6ECF",
}
DRUG_CLASS_ORDER = {
    "JAK-STAT": 0,
    "EGFR/ERBB": 1,
    "fibrovascular RTK": 2,
    "kinase/immune": 3,
    "cytokine": 4,
    "chemokine": 5,
    "checkpoint": 6,
}
CLASS_LABEL = {
    "JAK-STAT": "JAK\ninhibitor",
    "EGFR/ERBB": "EGFR/ERBB\nblockade",
    "fibrovascular RTK": "fibrovascular\nRTK inhibitor",
    "kinase/immune": "immune kinase\ninhibitor",
    "cytokine": "cytokine\nblockade",
    "chemokine": "chemokine\nblockade",
    "checkpoint": "checkpoint\nblockade",
}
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
    "Apical perio.": "#66C7DD",
    "Caries": "#E7BA52",
    "Pulpitis": "#D6616B",
    "Tonsillitis": "#BD9E39",
    "ACC": "#8C6D31",
    "PA": "#9C9EDE",
    "Chronic sial.": "#7F7F7F",
    "Sicca": "#637939",
    "Sjogren's": "#8CA252",
}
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
    "Apical perio.",
    "Caries",
    "Pulpitis",
    "Tonsillitis",
    "ACC",
    "PA",
    "Chronic sial.",
    "Sicca",
    "Sjogren's",
]
LINEAGE_COLORS = {
    "Epithelial": "#E77E45",
    "Fibro-stroma": "#5BC2A8",
    "Myeloid": "#B72FA2",
    "T": "#6750A4",
    "Mural": "#D78ED2",
    "Endothelium": "#63B6CB",
}
LEVEL4_LABEL_COLORS = {
    "FSCN1+ activated basal": "#8C6D31",
    "MHC-II+ basal epi": "#E7BA52",
    "CTHRC1+ myofib": "#393B79",
    "Antigen-presenting fib": "#6B6ECF",
    "HIF1A+ gingival fib": "#9C9EDE",
    "CXCL6+ fib": "#9C9EDE",
    "SPP1+ macrophage": "#843C39",
    "pDC": "#D6616B",
    "EM cytotoxic CD8 T": "#637939",
    "Exhausted CD8 T": "#B5CF6B",
    "CXCL13+ Tph": "#8CA252",
    "SPARC+ pericyte": "#7B4173",
    "IL6+ venous endo": "#A55194",
    "THY1+ venous endo": "#CE6DBD",
    "IL32+ effector Treg": "#756BB1",
}
FOCUS_LINEAGE = {
    "FSCN1+ activated basal": "Epithelial",
    "MHC-II+ basal epi": "Epithelial",
    "CTHRC1+ myofib": "Fibro-stroma",
    "Antigen-presenting fib": "Fibro-stroma",
    "HIF1A+ gingival fib": "Fibro-stroma",
    "SPP1+ macrophage": "Myeloid",
    "pDC": "Myeloid",
    "EM cytotoxic CD8 T": "T",
    "Exhausted CD8 T": "T",
    "CXCL13+ Tph": "T",
    "IL32+ effector Treg": "T",
    "SPARC+ pericyte": "Mural",
    "IL6+ venous endo": "Endothelium",
    "THY1+ venous endo": "Endothelium",
}
CELL_ORDER = [
    "FSCN1+ activated basal",
    "MHC-II+ basal epi",
    "CTHRC1+ myofib",
    "Antigen-presenting fib",
    "HIF1A+ gingival fib",
    "SPP1+ macrophage",
    "pDC",
    "EM cytotoxic CD8 T",
    "Exhausted CD8 T",
    "CXCL13+ Tph",
    "IL32+ effector Treg",
    "SPARC+ pericyte",
    "IL6+ venous endo",
    "THY1+ venous endo",
]
ABUNDANCE_TO_DRUG_CELLTYPE = {"CXCL6+ fib": "HIF1A+ gingival fib"}
CELLTYPE_DISPLAY_RENAME = {
    "HIF1A+ gingival fib": "CXCL6+ fib",
    "IL32+ effector Treg": "Effector Treg",
    "FCGR3A+ non-classical monocyte": "FCGR3A+ non-class. mono",
    "S100A8+ classical monocyte": "S100A8+ class. mono",
    "GPIHBP1+ barrier-like capillary endo": "GPIHBP1+ cap endo",
    "GPIHBP1+ barrier cap endo": "GPIHBP1+ cap endo",
}
LABEL_STROKE = [pe.withStroke(linewidth=3.2, foreground="white")]
NODE_W = 0.017


def setup() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.75,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 8.2,
        }
    )


def savefig(fig: plt.Figure, name: str, dpi: int = 430) -> None:
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def display_cell(cell: object) -> str:
    return CELLTYPE_DISPLAY_RENAME.get(str(cell), str(cell))


def wrap_label(text: object, width: int = 18) -> str:
    return "\n".join(wrap(str(text), width=width, break_long_words=False))


def darken_rgba(color: object, factor: float = 0.55) -> tuple[float, float, float, float]:
    r, g, b, a = to_rgba(color)
    return (r * factor, g * factor, b * factor, a)


def safe_zscore(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    sd = values.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - values.mean()) / sd


def axis_label(drug_class: str, targets: object) -> str:
    genes = set(str(targets).split(","))
    if "CTLA4" in genes:
        return "anti-CTLA4"
    if "PDCD1" in genes:
        return "anti-PD-1"
    if "LAG3" in genes:
        return "anti-LAG3"
    if "CXCR4" in genes:
        return "CXCR4 antagonist"
    if "CCR5" in genes:
        return "CCR5 antagonist"
    if "EGFR" in genes:
        return "EGFR blockade"
    if genes & {"JAK1", "JAK2", "JAK3", "TYK2"}:
        return "JAK inhibitor"
    if genes & {"PDGFRA", "PDGFRB"}:
        if genes & {"KIT"}:
            return "PDGFR/KIT inhibitor"
        return "PDGFR blockade"
    if genes & {"VEGFA", "KDR", "FLT1", "FLT4", "ANGPT2", "PGF"}:
        return "VEGF/angiogenic axis"
    if "CSF1R" in genes:
        return "CSF1R inhibitor"
    if "IL6R" in genes:
        return "IL6R blockade"
    if "IL4R" in genes:
        return "IL4R blockade"
    if genes & {"ABL1", "SRC", "HCK", "LYN"}:
        return "SRC/ABL inhibitor"
    if "PLAU" in genes:
        return "uPA axis"
    if genes & {"FGFR1", "FGFR2", "FGFR3", "FGFR4"}:
        return "FGFR inhibitor"
    if genes & {"TNF", "IL17A", "IL17F", "IL6"}:
        return "cytokine blockade"
    return drug_class


def evidence_pairs() -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    if EVIDENCE.exists():
        ev = pd.read_csv(EVIDENCE, sep="\t")
        ev = ev[ev["evidence_category"].astype(str).str.contains("Same disease", case=False, na=False)]
        for row in ev.itertuples(index=False):
            pairs.add((str(row.disease_short), str(row.drug)))
    return pairs


def evidence_key(display_label: object) -> str:
    d = str(display_label)
    if d.startswith("OSCC"):
        return "OSCC"
    if d.startswith("OPSCC"):
        return "OPSCC"
    return {
        "Leukoplakia": "Oral leukoplakia",
        "OLP": "Oral lichen planus",
        "OSF": "Oral submucosal fibrosis",
        "Apical perio.": "Apical periodontitis",
        "Gingivitis": "Gingivitis",
        "Periodontitis": "Periodontitis",
        "Caries": "Caries",
        "Pulpitis": "Pulpitis",
        "ACC": "ACC",
        "Chronic sial.": "Chronic sialadenitis",
        "PA": "Pleomorphic adenoma",
        "Sicca": "Sicca syndrome",
        "Sjogren's": "Sjogren's disease",
        "Tonsillitis": "Tonsillitis",
        "Pemphigoid": "Pemphigoid",
        "Pemphigus": "Pemphigus",
    }.get(d, d)


def build_drug_axes(min_target_fraction: float = 0.01) -> pd.DataFrame:
    cell = pd.read_csv(CELL_SCORES, sep="\t")
    expr = pd.read_csv(TARGET_EXPR, sep="\t")
    expr_max = (
        expr.groupby(["celltype_level4", "drug"], observed=True)["fraction_expr"]
        .max()
        .reset_index()
        .rename(columns={"fraction_expr": "max_target_fraction"})
    )
    df = cell.merge(expr_max, on=["celltype_level4", "drug"], how="left")
    df = df[df["celltype_level4"].isin(FOCUS_LINEAGE)].copy()
    df = df[df["drug_class"].isin(DRUG_CLASS_COLORS)].copy()
    df["drug_axis"] = [axis_label(c, t) for c, t in zip(df["drug_class"], df["targets"])]
    df["axis_score"] = (
        df["drug_score_z_across_focus_states"].clip(lower=0)
        * np.log1p(df["mean_score"].clip(lower=0))
        * (0.25 + df["fraction_score_positive"].fillna(0).clip(0, 1))
        * (0.25 + df["max_target_fraction"].fillna(0).clip(0, 1))
    )
    df = df[(df["axis_score"] > 0) & (df["max_target_fraction"].fillna(0) >= min_target_fraction)].copy()
    axis = (
        df.groupby(["celltype_level4", "lineage", "drug_axis", "drug_class"], observed=True)
        .agg(
            axis_score=("axis_score", "max"),
            mean_score=("mean_score", "max"),
            fraction_score_positive=("fraction_score_positive", "max"),
            max_target_fraction=("max_target_fraction", "max"),
            targets=("targets", lambda x: ";".join(sorted(set(map(str, x))))),
            example_drugs=("drug", lambda x: "; ".join(sorted(set(map(str, x)))[:5])),
            n_drugs=("drug", "nunique"),
        )
        .reset_index()
    )
    axis["axis_score_z_across_cells"] = axis.groupby("drug_axis", group_keys=False)["axis_score"].apply(safe_zscore)
    axis.to_csv(RESULTS / "all_disease_chembl_drug2cell_collapsed_drug_axes.tsv", sep="\t", index=False)
    return axis


def load_abundance_edges(top_n_diseases_per_cell: int | None = None) -> pd.DataFrame:
    eff = pd.read_csv(LEVEL4_EFFECTS, sep="\t")
    eff = eff[["contrast_disease_label", "display_label", "panel", "celltype", "delta_pp"]].copy()
    eff["drug2cell_celltype"] = eff["celltype"].replace(ABUNDANCE_TO_DRUG_CELLTYPE)
    eff = eff[eff["drug2cell_celltype"].isin(FOCUS_LINEAGE)].copy()
    eff["delta_pp"] = pd.to_numeric(eff["delta_pp"], errors="coerce")
    eff = eff[np.isfinite(eff["delta_pp"]) & (eff["delta_pp"] > 0)].copy()
    if top_n_diseases_per_cell is not None:
        eff = (
            eff.sort_values(["drug2cell_celltype", "delta_pp"], ascending=[True, False])
            .groupby("drug2cell_celltype", observed=True, group_keys=False)
            .head(top_n_diseases_per_cell)
            .copy()
        )
    eff["celltype"] = eff["drug2cell_celltype"]
    eff["lineage"] = eff["celltype"].map(FOCUS_LINEAGE)
    eff["abundance_weight"] = eff["delta_pp"].clip(lower=0)
    eff["evidence_disease"] = eff["display_label"].map(evidence_key)
    return eff


def prepare_flow(top_n_axes: int = 3, max_drug_axes_factor: float = 1.6, top_n_diseases_per_cell: int | None = 2):
    dcell = load_abundance_edges(top_n_diseases_per_cell=top_n_diseases_per_cell)
    axes = build_drug_axes(min_target_fraction=0.01)
    cells_available = [c for c in CELL_ORDER if c in set(dcell["celltype"]) and c in set(axes["celltype_level4"])]
    dcell = dcell[dcell["celltype"].isin(cells_available)].copy()
    axes = axes[axes["celltype_level4"].isin(cells_available)].copy()
    axes["rank_in_cell"] = axes.groupby("celltype_level4")["axis_score"].rank(ascending=False, method="first")
    cdrug = axes[axes["rank_in_cell"] <= top_n_axes].rename(columns={"celltype_level4": "celltype"}).copy()
    cdrug["cell_drug_value"] = cdrug["axis_score"].clip(lower=0)
    raw = dcell.merge(cdrug, on=["celltype", "lineage"], how="inner")
    raw["flow_value"] = raw["abundance_weight"] * raw["cell_drug_value"]
    raw = raw[raw["flow_value"] > 0].copy()
    if max_drug_axes_factor and not raw.empty:
        max_axes = max(1, int(np.floor(max_drug_axes_factor * len(cells_available))))
        keep_axes = raw.groupby("drug_axis", observed=True)["flow_value"].sum().sort_values(ascending=False).head(max_axes).index
        raw = raw[raw["drug_axis"].isin(keep_axes)].copy()
    dcell_plot = (
        raw.groupby(["display_label", "evidence_disease", "celltype", "lineage"], observed=True)["flow_value"]
        .sum()
        .reset_index()
    )
    cdrug_plot = (
        raw.groupby(["celltype", "drug_axis", "drug_class", "lineage"], observed=True)
        .agg(flow_value=("flow_value", "sum"), example_drugs=("example_drugs", "first"), targets=("targets", "first"), n_drugs=("n_drugs", "max"))
        .reset_index()
    )
    raw.to_csv(RESULTS / "all_disease_drug2cell_flow_table.tsv", sep="\t", index=False)
    dcell_plot.to_csv(RESULTS / "all_disease_drug2cell_disease_cell_edges.tsv", sep="\t", index=False)
    cdrug_plot.to_csv(RESULTS / "all_disease_drug2cell_cell_drug_axis_edges.tsv", sep="\t", index=False)
    return raw, dcell_plot, cdrug_plot


def axis_order_from_mat(mat: pd.DataFrame) -> list[str]:
    meta = (
        mat.groupby(["drug_axis", "drug_class"], observed=True)["flow_value"]
        .sum()
        .reset_index()
    )
    meta["class_order"] = meta["drug_class"].map(DRUG_CLASS_ORDER).fillna(99)
    meta = meta.sort_values(["class_order", "flow_value", "drug_axis"], ascending=[True, False, True])
    return meta.drop_duplicates("drug_axis")["drug_axis"].tolist()


def axis_classes(mat: pd.DataFrame) -> dict[str, str]:
    return mat.drop_duplicates("drug_axis").set_index("drug_axis")["drug_class"].to_dict()


def plot_class_bands(ax, axis_order: list[str], axis_cls: dict[str, str], label_y: float = 0.995) -> None:
    for cls in [c for c in DRUG_CLASS_ORDER if c in set(axis_cls.values())]:
        idx = [i for i, axis in enumerate(axis_order) if axis_cls.get(axis) == cls]
        if not idx:
            continue
        ax.axvspan(min(idx) - 0.5, max(idx) + 0.5, color=DRUG_CLASS_COLORS[cls], alpha=0.16, zorder=0)
        ax.text(
            (min(idx) + max(idx)) / 2,
            label_y,
            CLASS_LABEL.get(cls, cls),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=DRUG_CLASS_COLORS[cls],
            weight="bold",
            linespacing=0.85,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
        ax.axvline(min(idx) - 0.5, color="#8A8A8A", linewidth=1.05, alpha=0.75, zorder=1.8)
        ax.axvline(max(idx) + 0.5, color="#8A8A8A", linewidth=1.05, alpha=0.75, zorder=1.8)


def reported_drugs_for(diseases: list[str], drugs: list[str], pairs: set[tuple[str, str]]) -> list[str]:
    return sorted({drug for disease in diseases for drug in drugs if (disease, drug) in pairs})


def expand_axis_drugs(selected_cells: set[str], selected_axes: set[str]) -> pd.DataFrame:
    cell = pd.read_csv(CELL_SCORES, sep="\t")
    expr = pd.read_csv(TARGET_EXPR, sep="\t")
    expr_max = (
        expr.groupby(["celltype_level4", "drug"], observed=True)["fraction_expr"]
        .max()
        .reset_index()
        .rename(columns={"fraction_expr": "max_target_fraction"})
    )
    df = cell.merge(expr_max, on=["celltype_level4", "drug"], how="left")
    df = df[df["celltype_level4"].isin(selected_cells)].copy()
    df = df[df["drug_class"].isin(DRUG_CLASS_COLORS)].copy()
    df["drug_axis"] = [axis_label(c, t) for c, t in zip(df["drug_class"], df["targets"])]
    df = df[df["drug_axis"].isin(selected_axes)].copy()
    return df[df["max_target_fraction"].fillna(0) >= 0.01].copy()


def plot_bubble_concentric(raw: pd.DataFrame, cdrug: pd.DataFrame) -> None:
    pairs = evidence_pairs()
    selected_cells = set(cdrug["celltype"])
    selected_axes = set(cdrug["drug_axis"])
    expanded = expand_axis_drugs(selected_cells, selected_axes)
    rows = []
    for row in cdrug.itertuples(index=False):
        sub_raw = raw[raw["celltype"].eq(row.celltype) & raw["drug_axis"].eq(row.drug_axis)]
        diseases = sorted(set(sub_raw["evidence_disease"].astype(str)))
        drugs = sorted(set(expanded[expanded["celltype_level4"].eq(row.celltype) & expanded["drug_axis"].eq(row.drug_axis)]["drug"].astype(str)))
        if not drugs:
            drugs = [x.strip() for x in str(row.example_drugs).split(";") if x.strip()]
        reported = reported_drugs_for(diseases, drugs, pairs)
        total = int(row.n_drugs)
        rows.append(
            {
                **row._asdict(),
                "celltype_display": display_cell(row.celltype),
                "diseases_contributing": "; ".join(sorted(set(sub_raw["display_label"].astype(str)))),
                "evidence_diseases": "; ".join(diseases),
                "total_concrete_drug_count": total,
                "all_reconstructed_drugs": "; ".join(drugs),
                "reported_concrete_drug_count": len(reported),
                "reported_concrete_drugs": "; ".join(reported),
                "reported_fraction_of_drugs": len(reported) / total if total else 0.0,
            }
        )
    mat = pd.DataFrame(rows)
    mat.to_csv(RESULTS / "all_disease_concentric_drug_count_evidence_table.tsv", sep="\t", index=False)

    cell_order = [c for c in CELL_ORDER if c in set(mat["celltype"])]
    axis_order = axis_order_from_mat(mat)
    axis_cls = axis_classes(mat)
    xmap = {axis: i for i, axis in enumerate(axis_order)}
    ymap = {cell: i for i, cell in enumerate(reversed(cell_order))}
    mat["x"] = mat["drug_axis"].map(xmap)
    mat["y"] = mat["celltype"].map(ymap)
    color_values = safe_zscore(np.log1p(mat["flow_value"]))
    cmap = mpl.colormaps["PuOr_r"]
    norm = Normalize(vmin=-2.5, vmax=2.5)
    facecolors = [cmap(norm(v)) for v in color_values]
    inner_facecolors = [darken_rgba(c, 0.55) for c in facecolors]
    max_total = max(int(mat["total_concrete_drug_count"].max()), 1)
    s_outer = 34 + 250 * mat["total_concrete_drug_count"] / max_total
    s_inner = s_outer * mat["reported_fraction_of_drugs"].clip(0, 1)

    fig, ax = plt.subplots(figsize=(11.2, 7.0))
    plot_class_bands(ax, axis_order, axis_cls)
    ax.scatter(mat["x"], mat["y"], s=s_outer, c=facecolors, edgecolors="#222222", linewidth=0.55, alpha=0.94, zorder=3)
    inner = mat["reported_concrete_drug_count"].gt(0)
    ax.scatter(mat.loc[inner, "x"], mat.loc[inner, "y"], s=s_inner[inner], c=[inner_facecolors[i] for i in np.where(inner.to_numpy())[0]], edgecolors="none", zorder=4)
    ax.set_xlim(-0.5, len(axis_order) - 0.5)
    ax.set_ylim(-0.55, len(cell_order) - 0.45)
    ax.set_xticks(range(len(axis_order)))
    ax.set_xticklabels(axis_order, rotation=50, ha="right", va="top", fontsize=8.2)
    for tick, axis in zip(ax.get_xticklabels(), axis_order):
        tick.set_color(DRUG_CLASS_COLORS.get(axis_cls.get(axis, ""), "#333333"))
        tick.set_fontweight("bold")
    ax.set_yticks(range(len(cell_order)))
    ax.set_yticklabels([display_cell(c) for c in reversed(cell_order)], fontsize=8.4)
    for tick, cell in zip(ax.get_yticklabels(), reversed(cell_order)):
        tick.set_color(LEVEL4_LABEL_COLORS.get(cell, LINEAGE_COLORS.get(FOCUS_LINEAGE.get(cell, ""), "#333333")))
        tick.set_fontweight("bold")
    ax.grid(color="0.88", linewidth=0.55, zorder=1)
    ax.set_axisbelow(True)
    ax.set_xlabel(None)
    ax.set_ylabel(None)
    ax.set_title("All-disease tissue-matched ChEMBL drug-axis targetability", fontsize=10.5, weight="bold", pad=34)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.033, pad=0.020)
    cb.set_label("Targetability z-score", fontsize=7.5)
    cb.set_ticks([-2, 0, 2])
    handles = [
        ax.scatter([], [], s=34 + 250 * n / max_total, facecolor="white", edgecolor="#222222", linewidth=0.55, label=f"{n} drugs")
        for n in sorted(set([1, int(max(2, mat["total_concrete_drug_count"].median())), max_total]))
    ]
    ax.legend(handles=handles, title="ChEMBL drugs", frameon=False, fontsize=7.0, title_fontsize=7.4, loc="upper left", bbox_to_anchor=(1.10, 1.0))
    fig.subplots_adjust(left=0.21, bottom=0.31, top=0.80, right=0.80)
    savefig(fig, "all_disease_cell_drug_axis_bubble_concentric")


def plot_disease_axis(raw_all: pd.DataFrame) -> None:
    pairs = evidence_pairs()
    selected_cells = set(raw_all["celltype"])
    selected_axes = set(raw_all["drug_axis"])
    expanded = expand_axis_drugs(selected_cells, selected_axes)
    rows = []
    for (disease, axis, cls), sub in raw_all.groupby(["display_label", "drug_axis", "drug_class"], observed=True):
        cells = sorted(set(sub["celltype"].astype(str)))
        drugs = sorted(set(expanded[expanded["celltype_level4"].isin(cells) & expanded["drug_axis"].eq(axis)]["drug"].astype(str)))
        if not drugs:
            drugs = sorted({x.strip() for xs in sub["example_drugs"].dropna().astype(str) for x in xs.split(";") if x.strip()})
        evidence_diseases = sorted(set(sub["evidence_disease"].astype(str)))
        reported = reported_drugs_for(evidence_diseases, drugs, pairs)
        rows.append(
            {
                "disease": disease,
                "evidence_disease": "; ".join(evidence_diseases),
                "drug_axis": axis,
                "drug_class": cls,
                "flow_value": float(sub["flow_value"].sum()),
                "n_cell_states": int(sub["celltype"].nunique()),
                "cell_states": "; ".join(cells),
                "sum_positive_delta_pp": float(sub["delta_pp"].sum()),
                "total_concrete_drug_count": len(drugs),
                "all_concrete_drugs": "; ".join(drugs),
                "reported_concrete_drug_count": len(reported),
                "reported_concrete_drugs": "; ".join(reported),
                "reported_fraction_of_drugs": len(reported) / len(drugs) if drugs else 0.0,
            }
        )
    mat = pd.DataFrame(rows)
    mat = mat[mat["total_concrete_drug_count"] > 0].copy()
    mat.to_csv(RESULTS / "all_disease_drug_axis_concentric_evidence_table.tsv", sep="\t", index=False)
    axis_order = axis_order_from_mat(mat)
    axis_cls = axis_classes(mat)
    disease_order = [d for d in DISEASE_ORDER if d in set(mat["disease"])]
    disease_order += [d for d in mat["disease"].drop_duplicates() if d not in disease_order]
    xmap = {axis: i for i, axis in enumerate(axis_order)}
    ymap = {d: i for i, d in enumerate(reversed(disease_order))}
    mat["x"] = mat["drug_axis"].map(xmap)
    mat["y"] = mat["disease"].map(ymap)
    color_values = safe_zscore(np.log1p(mat["flow_value"]))
    cmap = mpl.colormaps["PuOr_r"]
    norm = Normalize(vmin=-2.5, vmax=2.5)
    facecolors = [cmap(norm(v)) for v in color_values]
    inner_facecolors = [darken_rgba(c, 0.55) for c in facecolors]
    max_total = max(int(mat["total_concrete_drug_count"].max()), 1)
    s_outer = 34 + 250 * mat["total_concrete_drug_count"] / max_total
    s_inner = s_outer * mat["reported_fraction_of_drugs"].clip(0, 1)
    fig_h = max(8.8, 0.35 * len(disease_order) + 2.0)
    fig, ax = plt.subplots(figsize=(11.7, fig_h))
    plot_class_bands(ax, axis_order, axis_cls)
    ax.scatter(mat["x"], mat["y"], s=s_outer, c=facecolors, edgecolors="#222222", linewidth=0.55, alpha=0.94, zorder=3)
    inner = mat["reported_concrete_drug_count"].gt(0)
    ax.scatter(mat.loc[inner, "x"], mat.loc[inner, "y"], s=s_inner[inner], c=[inner_facecolors[i] for i in np.where(inner.to_numpy())[0]], edgecolors="none", zorder=4)
    ax.set_xlim(-0.5, len(axis_order) - 0.5)
    ax.set_ylim(-0.55, len(disease_order) - 0.45)
    ax.set_xticks(range(len(axis_order)))
    ax.set_xticklabels(axis_order, rotation=50, ha="right", va="top", fontsize=8.0)
    for tick, axis in zip(ax.get_xticklabels(), axis_order):
        tick.set_color(DRUG_CLASS_COLORS.get(axis_cls.get(axis, ""), "#333333"))
        tick.set_fontweight("bold")
    ax.set_yticks(range(len(disease_order)))
    ax.set_yticklabels(list(reversed(disease_order)), fontsize=8.5)
    for tick, disease in zip(ax.get_yticklabels(), reversed(disease_order)):
        tick.set_color(DISEASE_COLORS.get(disease, "#333333"))
        tick.set_fontweight("bold")
    ax.grid(color="0.88", linewidth=0.55, zorder=1)
    ax.set_axisbelow(True)
    ax.set_xlabel(None)
    ax.set_ylabel(None)
    ax.set_title("All-disease ChEMBL drug-axis targetability and original-study support", fontsize=10.5, weight="bold", pad=34)
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=0.033, pad=0.020)
    cb.set_label("Targetability z-score", fontsize=7.5)
    cb.set_ticks([-2, 0, 2])
    savefig(fig, "all_disease_disease_drug_axis_bubble_concentric")


def stack_nodes(order: list[str], totals: pd.Series, *, y_top=0.92, y_bottom=0.08, gap=0.014) -> dict[str, dict[str, float]]:
    values = totals.reindex(order).fillna(0.0)
    usable = y_top - y_bottom - gap * max(len(order) - 1, 0)
    scale = usable / max(values.sum(), 1e-12)
    nodes = {}
    cursor = y_top
    for name in order:
        height = float(values.loc[name]) * scale
        nodes[name] = {"bottom": cursor - height, "top": cursor, "center": cursor - height / 2, "height": height, "value": float(values.loc[name])}
        cursor -= height + gap
    return nodes


def allocate_segments(edges: pd.DataFrame, source_col: str, target_col: str, value_col: str, source_nodes, target_nodes, source_order, target_order):
    total_value = edges[value_col].sum()
    scale = sum(n["height"] for n in source_nodes.values()) / max(total_value, 1e-12)
    edge_values = edges.set_index([source_col, target_col])[value_col].to_dict()
    source_segments = {}
    for source in source_order:
        cursor = source_nodes[source]["top"]
        for target in target_order:
            value = edge_values.get((source, target), 0.0)
            if value <= 0:
                continue
            height = value * scale
            source_segments[(source, target)] = (cursor - height, cursor)
            cursor -= height
    target_segments = {}
    for target in target_order:
        cursor = target_nodes[target]["top"]
        for source in source_order:
            value = edge_values.get((source, target), 0.0)
            if value <= 0:
                continue
            height = value * scale
            target_segments[(source, target)] = (cursor - height, cursor)
            cursor -= height
    return source_segments, target_segments


def ribbon_path(x0, y0b, y0t, x1, y1b, y1t, curvature=0.36) -> MplPath:
    dx = x1 - x0
    c0 = x0 + curvature * dx
    c1 = x1 - curvature * dx
    verts = [
        (x0, y0t), (c0, y0t), (c1, y1t), (x1, y1t),
        (x1, y1b), (c1, y1b), (c0, y0b), (x0, y0b), (x0, y0t),
    ]
    codes = [
        MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    return MplPath(verts, codes)


def draw_ribbon(ax, x0, seg0, x1, seg1, color, alpha=0.48, zorder=1) -> None:
    path = ribbon_path(x0, seg0[0], seg0[1], x1, seg1[0], seg1[1])
    patch = PathPatch(path, facecolor=color, edgecolor="none", alpha=alpha, transform=ax.transData, zorder=zorder)
    ax.add_patch(patch)


def plot_sankey(dcell: pd.DataFrame, cdrug: pd.DataFrame) -> None:
    disease_order = [d for d in DISEASE_ORDER if d in set(dcell["display_label"])]
    cell_order = [c for c in CELL_ORDER if c in set(dcell["celltype"])]
    drug_order = axis_order_from_mat(cdrug)
    dcell_plot = dcell.rename(columns={"display_label": "disease"}).copy()
    dcell_plot = dcell_plot.groupby(["disease", "celltype", "lineage"], observed=True)["flow_value"].sum().reset_index()
    cdrug_plot = cdrug.copy()
    disease_nodes = stack_nodes(disease_order, dcell_plot.groupby("disease", observed=True)["flow_value"].sum(), gap=0.015)
    cell_nodes = stack_nodes(cell_order, dcell_plot.groupby("celltype", observed=True)["flow_value"].sum(), gap=0.010)
    drug_nodes = stack_nodes(drug_order, cdrug_plot.groupby("drug_axis", observed=True)["flow_value"].sum(), gap=0.008)
    d_src, d_tgt = allocate_segments(dcell_plot, "disease", "celltype", "flow_value", disease_nodes, cell_nodes, disease_order, cell_order)
    c_src, c_tgt = allocate_segments(cdrug_plot, "celltype", "drug_axis", "flow_value", cell_nodes, drug_nodes, cell_order, drug_order)
    fig_h = max(8.6, 0.30 * len(disease_order) + 4.0)
    fig, ax = plt.subplots(figsize=(12.6, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.02, 0.98)
    ax.axis("off")
    x_d, x_c, x_drug = 0.21, 0.50, 0.78
    for row in dcell_plot.itertuples(index=False):
        draw_ribbon(ax, x_d + NODE_W / 2, d_src[(row.disease, row.celltype)], x_c - NODE_W / 2, d_tgt[(row.disease, row.celltype)], DISEASE_COLORS.get(row.disease, "#777777"), 0.42, 1)
    drug_class = cdrug_plot.drop_duplicates("drug_axis").set_index("drug_axis")["drug_class"].to_dict()
    for row in cdrug_plot.itertuples(index=False):
        draw_ribbon(ax, x_c + NODE_W / 2, c_src[(row.celltype, row.drug_axis)], x_drug - NODE_W / 2, c_tgt[(row.celltype, row.drug_axis)], DRUG_CLASS_COLORS.get(row.drug_class, "#777777"), 0.42, 2)
    for disease in disease_order:
        n = disease_nodes[disease]
        color = DISEASE_COLORS.get(disease, "#777777")
        ax.add_patch(Rectangle((x_d - NODE_W / 2, n["bottom"]), NODE_W, n["height"], facecolor=color, edgecolor="#222222", linewidth=1.05, zorder=5))
        ax.text(x_d - 0.018, n["center"], wrap_label(disease, 16), ha="right", va="center", fontsize=7.4, color="#111111", weight="bold", path_effects=LABEL_STROKE, zorder=6)
    for cell in cell_order:
        n = cell_nodes[cell]
        color = LEVEL4_LABEL_COLORS.get(cell, LINEAGE_COLORS.get(FOCUS_LINEAGE.get(cell, ""), "#777777"))
        ax.add_patch(Rectangle((x_c - NODE_W / 2, n["bottom"]), NODE_W, n["height"], facecolor=color, edgecolor="#222222", linewidth=1.05, zorder=5))
        ax.text(x_c + 0.018, n["center"], wrap_label(display_cell(cell), 20), ha="left", va="center", fontsize=7.0, color="#111111", weight="bold", path_effects=LABEL_STROKE, zorder=6)
    for drug in drug_order:
        n = drug_nodes[drug]
        color = DRUG_CLASS_COLORS.get(drug_class.get(drug, ""), "#777777")
        ax.add_patch(Rectangle((x_drug - NODE_W / 2, n["bottom"]), NODE_W, n["height"], facecolor=color, edgecolor="#222222", linewidth=1.05, zorder=5))
        ax.text(x_drug + 0.018, n["center"], wrap_label(drug, 18), ha="left", va="center", fontsize=7.0, color="#111111", weight="bold", path_effects=LABEL_STROKE, zorder=6)
    ax.text(x_d, 0.965, "Disease", ha="center", va="top", fontsize=10, weight="bold")
    ax.text(x_c, 0.965, "Cell type", ha="center", va="top", fontsize=10, weight="bold")
    ax.text(x_drug, 0.965, "Drug axis", ha="center", va="top", fontsize=10, weight="bold")
    ax.text(0.50, 0.035, "Width = tissue-matched abundance increase weighted by ChEMBL Drug2Cell targetability.", ha="center", va="bottom", fontsize=7.2, color="0.30")
    savefig(fig, "all_disease_disease_cell_drug_sankey")


def main() -> None:
    setup()
    raw, dcell, cdrug = prepare_flow(top_n_axes=3, max_drug_axes_factor=1.6, top_n_diseases_per_cell=2)
    plot_bubble_concentric(raw, cdrug)
    all_disease_raw, _, _ = prepare_flow(top_n_axes=3, max_drug_axes_factor=1.6, top_n_diseases_per_cell=None)
    plot_disease_axis(all_disease_raw)
    plot_sankey(dcell, cdrug)
    (LOGS / "all_disease_drug2cell.log").write_text(
        "\n".join(
            [
                "All-disease Drug2Cell plots generated.",
                f"Level4 effects: {LEVEL4_EFFECTS}",
                f"Cell score table: {CELL_SCORES}",
                "Disease-cell weight: positive tissue-matched donor-level delta pp.",
                "Cell-drug weight: ChEMBL Drug2Cell axis score.",
            ]
        )
    )
    print(FIGURES)


if __name__ == "__main__":
    main()
