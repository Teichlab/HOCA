#!/usr/bin/env python3
"""Export publication-ready Drug2Cell source tables and figure plotting data."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = next(p for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())

ROOT = Path(f"{HOCA_DATA}/disease_abundance/drug2cell")
OUT = ROOT / "supplement_tables"
MECH = ROOT / "mechanism_approved_maxphase4"
DISC = ROOT / "discovery_expanded_named_activity_pchembl7"
MECH_SCRIPT = _SRC / "figure4_disease_remodelling" / "fig4jk_drug2cell_panels.py"
DISC_SCRIPT = _SRC / "extended_data" / "ed9_drug2cell" / "ed9c_discovery_drug_panel.py"

def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def size_from_score(values: object) -> np.ndarray:
    v = np.clip(np.asarray(values, dtype=float), 0, None)
    vmax = np.nanpercentile(v[v > 0], 96) if np.any(v > 0) else 1
    return 8.0 + 290.0 * np.sqrt(np.clip(v, 0, vmax) / max(vmax, 1e-12))

def write_csv(df: pd.DataFrame, path: Path, index: list[dict[str, object]], source: str, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    index.append(
        {
            "file": str(path.relative_to(OUT)),
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "source": source,
            "description": description,
        }
    )

def add_mechanism_dotplot_data(index: list[dict[str, object]], panel) -> None:
    src = MECH / "results/Drug2Cell_curated_drug_panel_scores.tsv"
    df = pd.read_csv(src, sep="\t", low_memory=False)
    order = [drug for drug, _ in panel.DRUGS]
    x_map = {drug: i for i, drug in enumerate(order)}
    y_map = {cell: i for i, cell in enumerate(reversed(panel.CELL_ORDER))}
    df = df[df["drug"].isin(x_map) & df["celltype_level4"].isin(y_map)].copy()
    df["plot_x"] = df["drug"].map(x_map)
    df["plot_y"] = df["celltype_level4"].map(y_map)
    df["drug_display"] = df["drug"].map(panel.DRUG_DISPLAY).fillna(df["drug"])
    df["celltype_display"] = df["celltype_level4"].map(panel.CELL_DISPLAY).fillna(df["celltype_level4"])
    df["group_display"] = df["plot_group"].map(panel.PLOT_GROUP_LABELS).fillna(df["plot_group"])
    df["group_color"] = df["plot_group"].map(panel.PLOT_GROUP_COLORS).fillna("#333333")
    df["cell_color"] = df["celltype_level4"].map(panel.CELL_COLORS).fillna("#333333")
    df["dot_size"] = size_from_score(df["drug_cell_score"]) * 0.78
    df["dot_color_value"] = df["drug_cell_score"]
    df["is_top_cell_for_drug"] = df["celltype_level4"].eq(df["top_cell"])
    cols = [
        "plot_x",
        "plot_y",
        "drug",
        "drug_display",
        "celltype_level4",
        "celltype_display",
        "lineage",
        "curated_group",
        "plot_group",
        "group_display",
        "group_color",
        "cell_color",
        "drug_cell_score",
        "dot_color_value",
        "dot_size",
        "is_top_cell_for_drug",
        "mean_score",
        "median_target_mean_expr",
        "max_target_fraction",
        "mean_target_fraction",
        "n_detected_target_genes",
        "drug_class",
        "confidence",
        "molecule_chembl_id",
        "targets",
        "n_targets",
        "action_type",
        "selected_axis",
        "top_cell",
        "top_cell_score",
        "second_cell_score",
        "specificity_fraction",
        "specificity_margin",
        "cell_specific_priority",
    ]
    cols = [c for c in cols if c in df.columns]
    write_csv(
        df[cols].sort_values(["plot_x", "plot_y"]),
        OUT / "figure_source_data/Fig_Drug2Cell_mechanism_approved_curated_dotplot_plotting_data.csv",
        index,
        str(src),
        "Plotting-ready source data for Drug2Cell_curated_drug_panel.pdf. Dot size and color encode drug_cell_score.",
    )

def add_discovery_dotplot_data(index: list[dict[str, object]], disc_panel) -> None:
    src = DISC / "results/Drug2Cell_discovery_interpretable_candidate_panel_scores.tsv"
    df = pd.read_csv(src, sep="\t", low_memory=False)
    order = [drug for drug, _ in disc_panel.CELL_SELECTIVE_TRANSLATABLE_DRUGS]
    group = dict(disc_panel.CELL_SELECTIVE_TRANSLATABLE_DRUGS)
    x_map = {drug: i for i, drug in enumerate(order)}
    y_map = {cell: i for i, cell in enumerate(reversed(disc_panel.CELL_ORDER))}
    df = df[df["drug"].isin(x_map) & df["celltype_level4"].isin(y_map)].copy()
    df["curated_group"] = df["drug"].map(group)
    df["plot_x"] = df["drug"].map(x_map)
    df["plot_y"] = df["celltype_level4"].map(y_map)
    df["drug_display"] = df["drug"].map(disc_panel.DRUG_DISPLAY).fillna(df["drug"])
    df["celltype_display"] = df["celltype_level4"].map(disc_panel.CELL_DISPLAY).fillna(df["celltype_level4"])
    df["group_display"] = df["curated_group"].map(disc_panel.GROUP_LABELS).fillna(df["curated_group"])
    df["group_color"] = df["curated_group"].map(disc_panel.GROUP_COLORS).fillna("#333333")
    df["cell_color"] = df["celltype_level4"].map(disc_panel.CELL_COLORS).fillna("#333333")
    df["dot_size"] = size_from_score(df["mean_score"]) * 0.78
    df["dot_color_value"] = df["mean_score"]
    df["is_top_cell_for_drug"] = df["celltype_level4"].eq(df["top_cell"])
    cols = [
        "plot_x",
        "plot_y",
        "drug",
        "drug_display",
        "celltype_level4",
        "celltype_display",
        "lineage",
        "curated_group",
        "group_display",
        "group_color",
        "cell_color",
        "mean_score",
        "dot_color_value",
        "dot_size",
        "is_top_cell_for_drug",
        "median_target_mean_expr",
        "max_target_fraction",
        "mean_target_fraction",
        "n_detected_target_genes",
        "drug_class",
        "confidence",
        "molecule_chembl_id",
        "targets",
        "n_targets",
        "action_type",
        "drug_score_z_across_focus_states",
        "top_cell",
        "top_cell_score",
        "second_cell_score",
        "specificity_fraction",
        "cell_specific_priority",
        "max_phase",
        "first_approval",
        "target_pref_names",
        "mechanism_of_action",
    ]
    cols = [c for c in cols if c in df.columns]
    out = OUT / "figure_source_data/Fig_Drug2Cell_discovery_cellSelectiveTranslatable_dotplot_plotting_data.csv"
    write_csv(
        df[cols].sort_values(["plot_x", "plot_y"]),
        out,
        index,
        str(src),
        "Plotting-ready source data for Drug2Cell_discovery_cellSelectiveTranslatable_candidate_panel_ClassicRedTargetScore.pdf. Dot size and color encode mean_score.",
    )
    # Also keep the same table next to the original discovery results so the PDF has a local matched CSV.
    df[cols].sort_values(["plot_x", "plot_y"]).to_csv(
        DISC / "results/Drug2Cell_discovery_cellSelectiveTranslatable_candidate_panel_scores.csv",
        index=False,
    )

def add_expanded_discovery_dotplot_data(index: list[dict[str, object]], disc_panel) -> None:
    src = DISC / "results/Drug2Cell_discovery_interpretable_candidate_panel_scores.tsv"
    diag = pd.read_csv(DISC / "results/Drug2Cell_discovery_panel_specificity_diagnostics.tsv", sep="\t")
    expanded_drugs = set(diag.loc[diag["expanded_reasonable_keep"], "drug"])
    df = pd.read_csv(src, sep="\t", low_memory=False)
    df = df[df["drug"].isin(expanded_drugs)].copy()
    group_map = df.drop_duplicates("drug").set_index("drug")["curated_group"].to_dict()
    order = [drug for drug, _ in disc_panel.DISCOVERY_DRUGS if drug in expanded_drugs]
    order += [drug for drug in df["drug"].drop_duplicates() if drug not in order]
    x_map = {drug: i for i, drug in enumerate(order)}
    y_map = {cell: i for i, cell in enumerate(reversed(disc_panel.CELL_ORDER))}
    df = df[df["celltype_level4"].isin(y_map)].copy()
    df["plot_x"] = df["drug"].map(x_map)
    df["plot_y"] = df["celltype_level4"].map(y_map)
    df["drug_display"] = df["drug"].map(disc_panel.DRUG_DISPLAY).fillna(df["drug"])
    df["celltype_display"] = df["celltype_level4"].map(disc_panel.CELL_DISPLAY).fillna(df["celltype_level4"])
    df["curated_group"] = df["drug"].map(group_map).fillna(df["curated_group"])
    df["group_display"] = df["curated_group"].map(disc_panel.GROUP_LABELS).fillna(df["curated_group"])
    df["group_color"] = df["curated_group"].map(disc_panel.GROUP_COLORS).fillna("#333333")
    df["cell_color"] = df["celltype_level4"].map(disc_panel.CELL_COLORS).fillna("#333333")
    df["dot_size"] = size_from_score(df["mean_score"]) * 0.78
    df["dot_color_value"] = df["mean_score"]
    df["is_top_cell_for_drug"] = df["celltype_level4"].eq(df["top_cell"])
    cols = [
        "plot_x",
        "plot_y",
        "drug",
        "drug_display",
        "celltype_level4",
        "celltype_display",
        "lineage",
        "curated_group",
        "group_display",
        "group_color",
        "cell_color",
        "mean_score",
        "dot_color_value",
        "dot_size",
        "is_top_cell_for_drug",
        "targets",
        "n_targets",
        "top_cell",
        "top_cell_score",
        "specificity_fraction",
        "cell_specific_priority",
        "max_phase",
        "first_approval",
    ]
    cols = [c for c in cols if c in df.columns]
    write_csv(
        df[cols].sort_values(["plot_x", "plot_y"]),
        OUT / "figure_source_data/Fig_Drug2Cell_discovery_expandedReasonable_dotplot_plotting_data.csv",
        index,
        str(src),
        "Plotting-ready source data for Drug2Cell_discovery_expandedReasonable_candidate_panel_ClassicRedTargetScore.pdf.",
    )

def add_sankey_data(index: list[dict[str, object]]) -> None:
    files = [
        (
            MECH / "results/Drug2Cell_curated_drug_category_sankey_top4_disease_cell_edges.tsv",
            OUT / "figure_source_data/Fig_Drug2Cell_curated_interpretable_sankey_disease_to_cell_edges.csv",
            "Sankey disease-to-cell edges. Top 4 cells per disease selected by abundance_delta_pp.",
        ),
        (
            MECH / "results/Drug2Cell_curated_drug_category_sankey_top4_cell_drug_category_edges.tsv",
            OUT / "figure_source_data/Fig_Drug2Cell_curated_interpretable_sankey_cell_to_drug_category_edges.csv",
            "Sankey cell-to-drug-category edges. Top 4 curated drug categories per cell selected by flow_value.",
        ),
        (
            MECH / "results/Drug2Cell_curated_drug_category_sankey_raw_flow_table.tsv",
            OUT / "figure_source_data/Fig_Drug2Cell_curated_interpretable_sankey_raw_flow_table.csv",
            "Raw Sankey flow table before top4 trimming; flow_value=abundance_delta_pp*cell_drug_value.",
        ),
    ]
    for src, out, desc in files:
        df = pd.read_csv(src, sep="\t", low_memory=False)
        write_csv(df, out, index, str(src), desc)

def add_comprehensive_tables(index: list[dict[str, object]]) -> None:
    tables = [
        (
            MECH / "results/Drug2Cell_cell_specific_per_drug_scores.tsv",
            OUT / "supplementary_tables/SuppTable_Drug2Cell_mechanism_approved_ranked_per_drug_summary.csv",
            "Mechanism-approved tier ranked per-drug summary across the 11 focus target-cell states.",
        ),
        (
            MECH / "results/chembl_drug2cell_celltype_scores.tsv",
            OUT / "supplementary_tables/SuppTable_Drug2Cell_mechanism_approved_all_celltype_scores.csv",
            "Mechanism-approved tier all drug-by-celltype Drug2Cell scores.",
        ),
        (
            MECH / "results/Drug2Cell_cell_specific_drug_cell_scores.tsv",
            OUT / "supplementary_tables/SuppTable_Drug2Cell_mechanism_approved_cell_specific_long_scores.csv",
            "Mechanism-approved tier cell-specific long table with drug_cell_score, top_cell and specificity metrics.",
        ),
        (
            DISC / "results/Drug2Cell_discovery_candidate_summary_for_manual_review.tsv",
            OUT / "supplementary_tables/SuppTable_Drug2Cell_discovery_ranked_per_drug_summary.csv",
            "Discovery tier ranked per-drug summary across the expanded named-activity candidates.",
        ),
        (
            DISC / "results/Drug2Cell_discovery_manual_candidate_review.tsv",
            OUT / "supplementary_tables/SuppTable_Drug2Cell_discovery_candidate_review_status.csv",
            "Discovery tier all-candidate review table with selected/reviewed/excluded status.",
        ),
        (
            DISC / "results/chembl_drug2cell_celltype_scores.tsv",
            OUT / "supplementary_tables/SuppTable_Drug2Cell_discovery_all_celltype_scores.csv",
            "Discovery tier all drug-by-celltype Drug2Cell scores for the expanded named-activity table.",
        ),
    ]
    for src, out, desc in tables:
        df = pd.read_csv(src, sep="\t", low_memory=False)
        write_csv(df, out, index, str(src), desc)

def write_readme(index_df: pd.DataFrame) -> None:
    def markdown_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for row in df.itertuples(index=False):
            vals = [str(x).replace("|", "\\|") for x in row]
            rows.append("| " + " | ".join(vals) + " |")
        return "\n".join(rows)

    lines = [
        "# Drug2Cell publication supplement tables",
        "",
        "This folder collects plotting-ready source data for the Drug2Cell figures and broader candidate tables for manuscript supplementary data. Files are CSV so they can be opened directly in spreadsheet software or imported into R/Python.",
        "",
        "## Figure source data",
        "",
        "- `Fig_Drug2Cell_mechanism_approved_curated_dotplot_plotting_data.csv`: source data for `mechanism_approved_maxphase4/figures/Drug2Cell_curated_drug_panel.pdf`.",
        "- `Fig_Drug2Cell_discovery_cellSelectiveTranslatable_dotplot_plotting_data.csv`: source data for `discovery_expanded_named_activity_pchembl7/figures/Drug2Cell_discovery_cellSelectiveTranslatable_candidate_panel_ClassicRedTargetScore.pdf`.",
        "- `Fig_Drug2Cell_discovery_expandedReasonable_dotplot_plotting_data.csv`: source data for `discovery_expanded_named_activity_pchembl7/figures/Drug2Cell_discovery_expandedReasonable_candidate_panel_ClassicRedTargetScore.pdf`.",
        "- `Fig_Drug2Cell_curated_interpretable_sankey_*`: source edge/raw tables for `mechanism_approved_maxphase4/figures/Drug2Cell_curated_drug_category_sankey.pdf`.",
        "",
        "## Key field definitions",
        "",
        "- `mean_score`: mean target-gene expression score for a drug in a target cell state.",
        "- `drug_cell_score`: mechanism-approved cell-specific targetability score used for the curated mechanism-approved dotplot.",
        "- `dot_color_value`, `dot_size`: exact values used to color/scale dotplot markers.",
        "- `abundance_delta_pp`: tissue-matched within-parent percentage-point increase of a cell state in disease versus matched healthy reference.",
        "- `cell_drug_value`: curated drug-category targetability score used in the Sankey.",
        "- `flow_value`: abundance-weighted targetability; in the Sankey raw table this is `abundance_delta_pp * cell_drug_value`.",
        "- `specificity_fraction`: fraction of a drug signal concentrated in its top-scoring focus cell state.",
        "",
        "## Comprehensive Drug2Cell tables",
        "",
        "- Mechanism-approved tier: ChEMBL mechanism table, max phase 4 / approved-oriented, human target mapping.",
        "- Discovery tier: expanded named-activity table of scored drug names.",
        "",
        "The full disease-by-celltype score tables are referenced in place rather than copied here:",
        f"- `{MECH / 'results/chembl_drug2cell_disease_celltype_scores.tsv'}`",
        f"- `{DISC / 'results/chembl_drug2cell_disease_celltype_scores.tsv'}`",
        "",
        "## File index",
        "",
        markdown_table(index_df),
        "",
    ]
    (OUT / "README_Drug2Cell_supplement_tables.md").write_text("\n".join(lines) + "\n")

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, object]] = []
    mech_panel = import_module(MECH_SCRIPT, "mech_panel")
    disc_panel = import_module(DISC_SCRIPT, "disc_panel")
    add_mechanism_dotplot_data(index, mech_panel)
    add_discovery_dotplot_data(index, disc_panel)
    add_expanded_discovery_dotplot_data(index, disc_panel)
    add_sankey_data(index)
    add_comprehensive_tables(index)
    index_df = pd.DataFrame(index)
    index_df.to_csv(OUT / "Drug2Cell_supplement_table_index.csv", index=False)
    write_readme(index_df)

if __name__ == "__main__":
    main()
