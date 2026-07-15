#!/usr/bin/env python3

"""Curated target-cell Drug2Cell analysis for the all-disease cohort.

Scores curated target cell states against ChEMBL drug-target sets at two
threshold tiers, links them to disease abundance effects, and plots the
resulting disease -> cell state -> drug axis flows.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import importlib.util
import shutil
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS_ROOT = Path(f"{HOCA_DATA}/disease_abundance")
NEW_ROOT = ANALYSIS_ROOT / "drug2cell"
REFERENCE_SCRIPT = Path(__file__).resolve().parent / "drug2cell_disease_flow.py"
THRESHOLD_ROOT = (
    Path(f"{HOCA_DATA}/cell_proportion")
    / "miloR_publication_figures/ChEMBL_drug2cell_expansion"
    / "threshold_sensitivity"
)
LEVEL4_EFFECTS = ANALYSIS_ROOT / "results/celltype_level4_all_disease_tissue_matched_contrast_effects.tsv"
LEVEL4_WITHIN_PARENT_EFFECTS = (
    ANALYSIS_ROOT / "results/celltype_level4_all_disease_tissue_matched_within_parent_effects.tsv"
)
EVIDENCE = (
    Path(f"{HOCA_DATA}/cell_proportion")
    / "miloR_publication_figures/ChEMBL_drug2cell_expansion/results"
    / "chembl_disease_drug_pairs_with_evidence.tsv"
)

TIERS = OrderedDict(
    [
        ("mechanism_approved_maxphase4", THRESHOLD_ROOT / "mechanism_approved_maxphase4"),
        ("discovery_expanded_named_activity_pchembl7", THRESHOLD_ROOT / "discovery_expanded_named_activity_pchembl7"),
    ]
)

TARGET_LINEAGE = OrderedDict(
    [
        ("MHC-II+ basal epi", "Epithelial"),
        ("FSCN1+ activated basal", "Epithelial"),
        ("CXCL6+ fib", "Fibro-stroma"),
        ("CTHRC1+ myofib", "Fibro-stroma"),
        ("CXCL9+ macrophage", "Myeloid"),
        ("EM cytotoxic CD8 T", "T"),
        ("Exhausted CD8 T", "T"),
        ("CXCL13+ Tph", "T"),
        ("γδ T", "T"),
        ("SPARC+ pericyte", "Mural"),
        ("IL6+ venous endo", "Endothelium"),
    ]
)
LABEL_ALIASES = {
    "EM cytoxic cd8 t": "EM cytotoxic CD8 T",
    "EM cytotoxic cd8 t": "EM cytotoxic CD8 T",
    "sparc+ pericyte": "SPARC+ pericyte",
    "MHC II + basal": "MHC-II+ basal epi",
    "FSCN1+ basal": "FSCN1+ activated basal",
    "CXCL13 + tPH": "CXCL13+ Tph",
    "CXCL6+ FIB": "CXCL6+ fib",
    "CXCL9+ MAC": "CXCL9+ macrophage",
    "CTHRC1+ myofib": "CTHRC1+ myofib",
    "IL6+ VENOUS ENDO": "IL6+ venous endo",
    "γδ T": "γδ T",
    "Exhausted CD8 T": "Exhausted CD8 T",
}

FOCUS_DISEASE_ORDER = [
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

ADDITIONAL_LABEL_COLORS = {
    "CXCL6+ fib": "#9C9EDE",
    "CXCL9+ macrophage": "#8C564B",
    "γδ T": "#756BB1",
}
ADDITIONAL_DRUG_CLASS_COLORS = {
    "glucocorticoid receptor": "#9C755F",
    "immunophilin/mTOR axis": "#4E79A7",
    "HIF/oxygen-sensing": "#76B7B2",
    "vascular tone": "#59A14F",
    "coagulation/complement": "#E15759",
    "nuclear receptor/AHR": "#B07AA1",
    "cytotoxic payload/proliferation": "#F28E2B",
    "other approved": "#9D9D9D",
}
ADDITIONAL_DRUG_CLASS_ORDER = {
    "glucocorticoid receptor": 7,
    "immunophilin/mTOR axis": 8,
    "HIF/oxygen-sensing": 9,
    "vascular tone": 10,
    "coagulation/complement": 11,
    "nuclear receptor/AHR": 12,
    "cytotoxic payload/proliferation": 13,
    "other approved": 14,
}
ADDITIONAL_CLASS_LABEL = {
    "glucocorticoid receptor": "glucocorticoid\nreceptor",
    "immunophilin/mTOR axis": "immunophilin/\nmTOR axis",
    "HIF/oxygen-sensing": "HIF/oxygen\nsensing",
    "vascular tone": "vascular tone\naxis",
    "coagulation/complement": "coagulation/\ncomplement",
    "nuclear receptor/AHR": "nuclear receptor/\nAHR",
    "cytotoxic payload/proliferation": "cytotoxic/\nproliferation",
    "other approved": "other\napproved",
}
DISPLAY_RENAME = {
    "γδ T": "gdT",
}
DRUG_AXIS_MERGE = {
    "PDGFR/KIT inhibitor": "PDGFR blockade",
    "EGFR/ERBB": "EGFR blockade",
}

def import_reference_module():
    spec = importlib.util.spec_from_file_location("drug2cell_reference", REFERENCE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import reference script: {REFERENCE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def availability_table(tier_name: str, tier_dir: Path, out_dir: Path) -> pd.DataFrame:
    scores = pd.read_csv(
        tier_dir / "results/chembl_drug2cell_celltype_scores.tsv",
        sep="\t",
        usecols=["celltype_level4"],
    )
    score_cells = set(scores["celltype_level4"].dropna().astype(str).unique())
    effects = pd.read_csv(LEVEL4_EFFECTS, sep="\t", usecols=["celltype", "display_label", "delta_pp"])
    abundance_cells = set(effects["celltype"].dropna().astype(str).unique())
    rows = []
    for requested_label, canonical in LABEL_ALIASES.items():
        if canonical not in TARGET_LINEAGE:
            continue
        rows.append(
            {
                "tier": tier_name,
                "requested_label": requested_label,
                "canonical_celltype": canonical,
                "lineage": TARGET_LINEAGE[canonical],
                "present_in_abundance_effect_table": canonical in abundance_cells,
                "present_in_drug2cell_score_table": canonical in score_cells,
                "included_in_figures": canonical in abundance_cells and canonical in score_cells,
            }
        )
    tab = pd.DataFrame(rows).drop_duplicates(["canonical_celltype", "tier"])
    tab = tab.sort_values(["lineage", "canonical_celltype"])
    tab.to_csv(out_dir / "target_cell_availability.tsv", sep="\t", index=False)
    return tab

def patch_reference_module(mod, tier_name: str, tier_dir: Path, out_dir: Path):
    figures = out_dir / "figures"
    results = out_dir / "results"
    logs = out_dir / "logs"
    for p in [figures, results, logs]:
        p.mkdir(parents=True, exist_ok=True)

    mod.OUT = out_dir
    mod.RESULTS = results
    mod.FIGURES = figures
    mod.LOGS = logs
    mod.CELL_SCORES = tier_dir / "results/chembl_drug2cell_celltype_scores.tsv"
    mod.TARGET_EXPR = tier_dir / "results/chembl_target_gene_expression_by_focus_celltype.tsv"
    mod.EVIDENCE = EVIDENCE
    mod.LEVEL4_EFFECTS = LEVEL4_EFFECTS
    mod.FOCUS_LINEAGE = dict(TARGET_LINEAGE)
    mod.CELL_ORDER = list(TARGET_LINEAGE)
    mod.DISEASE_ORDER = FOCUS_DISEASE_ORDER
    mod.LEVEL4_LABEL_COLORS.update(ADDITIONAL_LABEL_COLORS)
    mod.CELLTYPE_DISPLAY_RENAME.update(DISPLAY_RENAME)
    mod.ABUNDANCE_TO_DRUG_CELLTYPE = {}
    mod.DRUG_CLASS_COLORS.update(ADDITIONAL_DRUG_CLASS_COLORS)
    mod.DRUG_CLASS_ORDER.update(ADDITIONAL_DRUG_CLASS_ORDER)
    mod.CLASS_LABEL.update(ADDITIONAL_CLASS_LABEL)

    original_axis_label = mod.axis_label

    def enhanced_axis_label(drug_class: str, targets: object) -> str:
        genes = set(str(targets).split(","))
        if "NR3C1" in genes:
            return "glucocorticoid receptor"
        if genes & {"PPIA", "PPIB", "FKBP1A", "FKBP1B", "MTOR"}:
            return "immunophilin/mTOR axis"
        if genes & {"EPAS1", "HIF1A", "EGLN1", "EGLN2", "EGLN3", "VHL"}:
            return "HIF/oxygen-sensing"
        if genes & {"PDE5A", "PDE3A", "EDNRA", "EDNRB", "AGTR1", "AGTR2", "ROCK1", "ROCK2", "CALCRL", "RAMP1"}:
            return "vascular tone axis"
        if genes & {"TFPI", "A2M", "SERPING1", "C1S", "C1R", "C5", "F2", "F7", "F9", "F10", "F11", "PLG", "PROC", "PROS1"}:
            return "coagulation/complement"
        if genes & {"AHR", "ESR1", "ESR2", "AR", "PPARG", "RARA", "RXRA", "NR1I2", "NR1I3"}:
            return "nuclear receptor/AHR"
        if genes & {"EEF2", "TOP1", "TOP2A", "TACSTD2", "TUBB", "TUBA1A", "RRM1"}:
            return "cytotoxic/proliferation"
        return original_axis_label(drug_class, targets)

    mod.axis_label = enhanced_axis_label

    original_savefig = mod.savefig

    def tier_savefig(fig, name: str, dpi: int = 430):
        name_map = {
            "all_disease_cell_drug_axis_bubble_concentric": (
                "Drug2Cell_curated_target_cells_concentricEvidence"
            ),
            "all_disease_disease_cell_drug_sankey": (
                "Drug2Cell_curated_target_cells_sankey"
            ),
        }
        original_name = name
        name = name_map.get(name, name)
        original_savefig(fig, name, dpi=dpi)
        if original_name != name:
            (logs / f"{name}.source_name.txt").write_text(original_name + "\n")

    mod.savefig = tier_savefig

    def load_abundance_edges(top_n_diseases_per_cell: int | None = None) -> pd.DataFrame:
        eff = pd.read_csv(LEVEL4_WITHIN_PARENT_EFFECTS, sep="\t")
        eff = eff.rename(columns={"celltype_level4": "celltype", "delta_pp_within_parent": "delta_pp"})
        eff = eff[
            ["contrast_disease_label", "display_label", "panel", "parent_level3", "celltype", "delta_pp"]
        ].copy()
        eff = eff[eff["display_label"].astype(str).isin(FOCUS_DISEASE_ORDER)].copy()
        eff["drug2cell_celltype"] = eff["celltype"].replace(mod.ABUNDANCE_TO_DRUG_CELLTYPE)
        eff = eff[eff["drug2cell_celltype"].isin(mod.FOCUS_LINEAGE)].copy()
        eff["delta_pp"] = pd.to_numeric(eff["delta_pp"], errors="coerce")
        eff = eff[eff["delta_pp"].notna() & (eff["delta_pp"] > 0)].copy()
        if top_n_diseases_per_cell is not None:
            eff = (
                eff.sort_values(["drug2cell_celltype", "delta_pp"], ascending=[True, False])
                .groupby("drug2cell_celltype", observed=True, group_keys=False)
                .head(top_n_diseases_per_cell)
                .copy()
            )
        eff["celltype"] = eff["drug2cell_celltype"]
        eff["lineage"] = eff["celltype"].map(mod.FOCUS_LINEAGE)
        eff["abundance_weight"] = eff["delta_pp"].clip(lower=0)
        eff["abundance_metric"] = "within_parent_delta_pp"
        eff["evidence_disease"] = eff["display_label"].map(mod.evidence_key)
        return eff

    mod.load_abundance_edges = load_abundance_edges

    def build_drug_axes(min_target_fraction: float = 0.01) -> pd.DataFrame:
        df = pd.read_csv(mod.CELL_SCORES, sep="\t")
        df = df[df["celltype_level4"].isin(mod.FOCUS_LINEAGE)].copy()
        df = df[df["drug_class"].isin(mod.DRUG_CLASS_COLORS)].copy()
        if "max_target_fraction" not in df.columns:
            expr = pd.read_csv(mod.TARGET_EXPR, sep="\t")
            expr_max = (
                expr.groupby(["celltype_level4", "drug"], observed=True)["fraction_expr"]
                .max()
                .reset_index()
                .rename(columns={"fraction_expr": "max_target_fraction"})
            )
            df = df.merge(expr_max, on=["celltype_level4", "drug"], how="left")
        if "fraction_score_positive" not in df.columns:
            if "mean_target_fraction" in df.columns:
                df["fraction_score_positive"] = df["mean_target_fraction"]
            else:
                df["fraction_score_positive"] = df["max_target_fraction"]
        df["drug_axis"] = [mod.axis_label(c, t) for c, t in zip(df["drug_class"], df["targets"])]
        df["drug_axis"] = df["drug_axis"].replace(DRUG_AXIS_MERGE)
        df["axis_score"] = (
            df["drug_score_z_across_focus_states"].clip(lower=0)
            * np.log1p(df["mean_score"].clip(lower=0))
            * (0.25 + df["fraction_score_positive"].fillna(0).clip(0, 1))
            * (0.25 + df["max_target_fraction"].fillna(0).clip(0, 1))
        )
        df = df[
            (df["axis_score"] > 0)
            & (df["max_target_fraction"].fillna(0) >= min_target_fraction)
        ].copy()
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
        axis["axis_score_z_across_cells"] = axis.groupby(
            "drug_axis", group_keys=False
        )["axis_score"].apply(mod.safe_zscore)
        axis.to_csv(
            results / "curated_target_cells_collapsed_drug_axes.tsv",
            sep="\t",
            index=False,
        )
        return axis

    def expand_axis_drugs(selected_cells: set[str], selected_axes: set[str]) -> pd.DataFrame:
        df = pd.read_csv(mod.CELL_SCORES, sep="\t")
        df = df[df["celltype_level4"].isin(selected_cells)].copy()
        df = df[df["drug_class"].isin(mod.DRUG_CLASS_COLORS)].copy()
        if "max_target_fraction" not in df.columns:
            expr = pd.read_csv(mod.TARGET_EXPR, sep="\t")
            expr_max = (
                expr.groupby(["celltype_level4", "drug"], observed=True)["fraction_expr"]
                .max()
                .reset_index()
                .rename(columns={"fraction_expr": "max_target_fraction"})
            )
            df = df.merge(expr_max, on=["celltype_level4", "drug"], how="left")
        df["drug_axis"] = [mod.axis_label(c, t) for c, t in zip(df["drug_class"], df["targets"])]
        df["drug_axis"] = df["drug_axis"].replace(DRUG_AXIS_MERGE)
        df = df[df["drug_axis"].isin(selected_axes)].copy()
        return df[df["max_target_fraction"].fillna(0) >= 0.01].copy()

    mod.build_drug_axes = build_drug_axes
    mod.expand_axis_drugs = expand_axis_drugs

    def selected_mechanism_pairs() -> set[tuple[str, str]]:
        if tier_name != "discovery_expanded_named_activity_pchembl7":
            return set()
        mech_edges = (
            NEW_ROOT
            / "mechanism_approved_maxphase4/results/curated_target_cells_cell_drug_axis_edges.tsv"
        )
        if not mech_edges.exists():
            return set()
        mech = pd.read_csv(mech_edges, sep="\t", usecols=["celltype", "drug_axis"])
        return set(zip(mech["celltype"].astype(str), mech["drug_axis"].astype(str)))

    def mechanism_carrythrough_axes(
        missing_pairs: set[tuple[str, str]],
        dcell: pd.DataFrame,
    ) -> pd.DataFrame:
        if not missing_pairs:
            return pd.DataFrame()
        mech_edges = (
            NEW_ROOT
            / "mechanism_approved_maxphase4/results/curated_target_cells_cell_drug_axis_edges.tsv"
        )
        if not mech_edges.exists():
            return pd.DataFrame()
        mech = pd.read_csv(mech_edges, sep="\t")
        keep = [(c, a) in missing_pairs for c, a in zip(mech["celltype"], mech["drug_axis"])]
        mech = mech.loc[keep].copy()
        if mech.empty:
            return pd.DataFrame()
        abundance_sum = dcell.groupby("celltype", observed=True)["abundance_weight"].sum().to_dict()
        mech["celltype_level4"] = mech["celltype"]
        mech["axis_score"] = [
            float(flow) / max(float(abundance_sum.get(cell, 0.0)), 1e-12)
            for cell, flow in zip(mech["celltype"], mech["flow_value"])
        ]
        mech["mean_score"] = mech["axis_score"]
        mech["fraction_score_positive"] = np.nan
        mech["max_target_fraction"] = np.nan
        mech["axis_score_z_across_cells"] = np.nan
        mech["rank_in_cell"] = np.inf
        return mech[
            [
                "celltype_level4",
                "lineage",
                "drug_axis",
                "drug_class",
                "axis_score",
                "mean_score",
                "fraction_score_positive",
                "max_target_fraction",
                "targets",
                "example_drugs",
                "n_drugs",
                "axis_score_z_across_cells",
                "rank_in_cell",
            ]
        ].copy()

    def prepare_flow(
        top_n_axes: int = 3,
        max_drug_axes_factor: float = 1.6,
        top_n_diseases_per_cell: int | None = 2,
    ):
        dcell = mod.load_abundance_edges(top_n_diseases_per_cell=top_n_diseases_per_cell)
        axes = mod.build_drug_axes(min_target_fraction=0.01)
        cells_available = [
            c
            for c in mod.CELL_ORDER
            if c in set(dcell["celltype"]) and c in set(axes["celltype_level4"])
        ]
        dcell = dcell[dcell["celltype"].isin(cells_available)].copy()
        axes = axes[axes["celltype_level4"].isin(cells_available)].copy()

        # Axis merges can create multiple class rows for one displayed cell-axis.
        # Keep the strongest row for plotting while retaining the merged label.
        axes_best = (
            axes.sort_values(
                ["celltype_level4", "drug_axis", "axis_score", "n_drugs"],
                ascending=[True, True, False, False],
            )
            .drop_duplicates(["celltype_level4", "drug_axis"])
            .copy()
        )
        axes_best["rank_in_cell"] = axes_best.groupby("celltype_level4")["axis_score"].rank(
            ascending=False, method="first"
        )
        selected = axes_best[axes_best["rank_in_cell"] <= top_n_axes].copy()

        required_pairs = selected_mechanism_pairs()
        if required_pairs:
            is_required = [
                (c, a) in required_pairs
                for c, a in zip(axes_best["celltype_level4"], axes_best["drug_axis"])
            ]
            present_pairs = set(zip(axes_best["celltype_level4"].astype(str), axes_best["drug_axis"].astype(str)))
            carry = mechanism_carrythrough_axes(required_pairs - present_pairs, dcell)
            selected = (
                pd.concat([selected, axes_best.loc[is_required], carry], ignore_index=True)
                .drop_duplicates(["celltype_level4", "drug_axis"])
                .copy()
            )

        cdrug = selected.rename(columns={"celltype_level4": "celltype"}).copy()
        cdrug["cell_drug_value"] = cdrug["axis_score"].clip(lower=0)
        raw = dcell.merge(cdrug, on=["celltype", "lineage"], how="inner")
        raw["flow_value"] = raw["abundance_weight"] * raw["cell_drug_value"]
        raw = raw[raw["flow_value"] > 0].copy()
        if max_drug_axes_factor and not raw.empty:
            max_axes = max(1, int(np.floor(max_drug_axes_factor * len(cells_available))))
            keep_axes = set(
                raw.groupby("drug_axis", observed=True)["flow_value"]
                .sum()
                .sort_values(ascending=False)
                .head(max_axes)
                .index
            )
            keep_axes |= {axis for _, axis in required_pairs}
            raw = raw[raw["drug_axis"].isin(keep_axes)].copy()
        dcell_plot = (
            raw.groupby(["display_label", "evidence_disease", "celltype", "lineage"], observed=True)[
                "flow_value"
            ]
            .sum()
            .reset_index()
        )
        dcell_delta = (
            raw.groupby(["display_label", "evidence_disease", "celltype", "lineage"], observed=True)[
                "abundance_weight"
            ]
            .max()
            .reset_index()
            .rename(columns={"abundance_weight": "abundance_delta_pp"})
        )
        dcell_plot = dcell_plot.merge(
            dcell_delta,
            on=["display_label", "evidence_disease", "celltype", "lineage"],
            how="left",
        )
        cdrug_plot = (
            raw.groupby(["celltype", "drug_axis", "drug_class", "lineage"], observed=True)
            .agg(
                flow_value=("flow_value", "sum"),
                example_drugs=("example_drugs", "first"),
                targets=("targets", "first"),
                n_drugs=("n_drugs", "max"),
            )
            .reset_index()
        )
        raw.to_csv(results / "all_disease_drug2cell_flow_table.tsv", sep="\t", index=False)
        dcell_plot.to_csv(results / "all_disease_drug2cell_disease_cell_edges.tsv", sep="\t", index=False)
        cdrug_plot.to_csv(results / "all_disease_drug2cell_cell_drug_axis_edges.tsv", sep="\t", index=False)
        return raw, dcell_plot, cdrug_plot

    mod.prepare_flow = prepare_flow

    def drug_count_size(counts: pd.Series | np.ndarray, cap: float = 200) -> np.ndarray:
        cap = max(float(cap), 1.0)
        counts = pd.Series(counts, dtype="float64").clip(lower=0, upper=cap)
        return (48 + 270 * np.sqrt(counts / cap)).to_numpy()

    def spaced_axis_positions(axis_order: list[str]) -> tuple[dict[str, float], dict[str, float]]:
        xmap = {}
        widthmap = {}
        cursor = 0.0
        for axis in axis_order:
            if axis == "JAK inhibitor":
                widthmap[axis] = 1.75
            elif axis == "EGFR blockade":
                widthmap[axis] = 1.25
            else:
                widthmap[axis] = 1.0
            xmap[axis] = cursor + widthmap[axis] / 2
            cursor += widthmap[axis]
        return xmap, widthmap

    def plot_class_bands_spaced(ax, axis_order: list[str], axis_cls: dict[str, str], xmap: dict[str, float], widthmap: dict[str, float], label_y: float = 0.995) -> None:
        for cls in [c for c in mod.DRUG_CLASS_ORDER if c in set(axis_cls.values())]:
            axes = [axis for axis in axis_order if axis_cls.get(axis) == cls]
            if not axes:
                continue
            left = min(xmap[axis] - widthmap.get(axis, 1.0) / 2 for axis in axes)
            right = max(xmap[axis] + widthmap.get(axis, 1.0) / 2 for axis in axes)
            ax.axvspan(left, right, color=mod.DRUG_CLASS_COLORS[cls], alpha=0.16, zorder=0)
            ax.text(
                (left + right) / 2,
                label_y,
                "EGFR\nblockade" if cls == "EGFR/ERBB" else mod.CLASS_LABEL.get(cls, cls),
                ha="center",
                va="bottom",
                fontsize=6.7,
                color=mod.DRUG_CLASS_COLORS[cls],
                weight="bold",
                linespacing=0.78,
                transform=ax.get_xaxis_transform(),
                clip_on=False,
            )
            ax.axvline(left, color="#8A8A8A", linewidth=1.05, alpha=0.75, zorder=1.8)
            ax.axvline(right, color="#8A8A8A", linewidth=1.05, alpha=0.75, zorder=1.8)

    def plot_curated_bubble(raw: pd.DataFrame, cdrug: pd.DataFrame) -> None:
        pairs = mod.evidence_pairs()
        selected_cells = set(cdrug["celltype"])
        selected_axes = set(cdrug["drug_axis"])
        expanded = mod.expand_axis_drugs(selected_cells, selected_axes)
        rows = []
        for row in cdrug.itertuples(index=False):
            sub_raw = raw[raw["celltype"].eq(row.celltype) & raw["drug_axis"].eq(row.drug_axis)]
            diseases = sorted(set(sub_raw["evidence_disease"].astype(str)))
            drugs = sorted(
                set(
                    expanded[
                        expanded["celltype_level4"].eq(row.celltype)
                        & expanded["drug_axis"].eq(row.drug_axis)
                    ]["drug"].astype(str)
                )
            )
            if not drugs:
                drugs = [x.strip() for x in str(row.example_drugs).split(";") if x.strip()]
            reported = mod.reported_drugs_for(diseases, drugs, pairs)
            total = len(drugs) if tier_name == "discovery_expanded_named_activity_pchembl7" else int(row.n_drugs)
            rows.append(
                {
                    **row._asdict(),
                    "celltype_display": mod.display_cell(row.celltype),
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
        mat.to_csv(
            results / "curated_target_cells_concentric_drug_count_evidence_table.tsv",
            sep="\t",
            index=False,
        )

        cell_order = [c for c in mod.CELL_ORDER if c in set(mat["celltype"])]
        axis_order = mod.axis_order_from_mat(mat)
        axis_cls = mod.axis_classes(mat)
        xmap, widthmap = spaced_axis_positions(axis_order)
        ymap = {cell: i for i, cell in enumerate(reversed(cell_order))}
        mat["x"] = mat["drug_axis"].map(xmap)
        mat["y"] = mat["celltype"].map(ymap)
        color_values = mod.safe_zscore(np.log1p(mat["flow_value"]))
        cmap = mod.mpl.colormaps["PuOr_r"]
        norm = mod.Normalize(vmin=-2.5, vmax=2.5)
        facecolors = [cmap(norm(v)) for v in color_values]
        size_cap = 200 if tier_name == "discovery_expanded_named_activity_pchembl7" else 25
        s_outer = drug_count_size(mat["total_concrete_drug_count"], cap=size_cap)
        show_inner = tier_name == "mechanism_approved_maxphase4"
        s_inner = s_outer * np.sqrt(mat["reported_fraction_of_drugs"].clip(0, 1))
        inner_facecolors = [mod.darken_rgba(c, 0.55) for c in facecolors]

        fig, ax = mod.plt.subplots(figsize=(11.2, 7.0))
        plot_class_bands_spaced(ax, axis_order, axis_cls, xmap, widthmap)
        ax.scatter(
            mat["x"],
            mat["y"],
            s=s_outer,
            c=facecolors,
            edgecolors="#222222",
            linewidth=0.55,
            alpha=0.94,
            zorder=3,
        )
        if show_inner:
            inner = mat["reported_concrete_drug_count"].gt(0)
            ax.scatter(
                mat.loc[inner, "x"],
                mat.loc[inner, "y"],
                s=s_inner[inner],
                c=[inner_facecolors[i] for i in np.where(inner.to_numpy())[0]],
                edgecolors="none",
                zorder=4,
            )
        ax.set_xlim(
            min(xmap[axis] - widthmap.get(axis, 1.0) / 2 for axis in axis_order),
            max(xmap[axis] + widthmap.get(axis, 1.0) / 2 for axis in axis_order),
        )
        ax.set_ylim(-0.55, len(cell_order) - 0.45)
        ax.set_xticks([xmap[axis] for axis in axis_order])
        ax.set_xticklabels(axis_order, rotation=50, ha="right", va="top", fontsize=8.2)
        for tick, axis in zip(ax.get_xticklabels(), axis_order):
            tick.set_color(mod.DRUG_CLASS_COLORS.get(axis_cls.get(axis, ""), "#333333"))
            tick.set_fontweight("bold")
        ax.set_yticks(range(len(cell_order)))
        ax.set_yticklabels([mod.display_cell(c) for c in reversed(cell_order)], fontsize=8.4)
        for tick, cell in zip(ax.get_yticklabels(), reversed(cell_order)):
            tick.set_color(
                mod.LEVEL4_LABEL_COLORS.get(
                    cell, mod.LINEAGE_COLORS.get(mod.FOCUS_LINEAGE.get(cell, ""), "#333333")
                )
            )
            tick.set_fontweight("bold")
        ax.grid(color="0.88", linewidth=0.55, zorder=1)
        ax.set_axisbelow(True)
        ax.set_xlabel(None)
        ax.set_ylabel(None)
        if not show_inner:
            ax.set_title(
                f"{tier_name}: curated target-cell Drug2Cell axes",
                fontsize=10.3,
                weight="bold",
                pad=34,
            )
        sm = mod.mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.033, pad=0.020)
        cb.set_label("Targetability z-score", fontsize=7.5)
        cb.set_ticks([-2, 0, 2])
        legend_levels = [1, 25, 50, 100, 200] if size_cap >= 200 else [1, 10, 25]
        legend_levels = sorted(dict.fromkeys([n for n in legend_levels if n <= size_cap or n == int(size_cap)]))
        handles = [
            ax.scatter(
                [],
                [],
                s=float(drug_count_size([n], cap=size_cap)[0]),
                facecolor="white",
                edgecolor="#222222",
                linewidth=0.55,
                label=f"{n} drugs",
            )
            for n in legend_levels
        ]
        ax.legend(
            handles=handles,
            title=f"ChEMBL drugs\n(size capped at {int(size_cap)})",
            frameon=False,
            fontsize=7.0,
            title_fontsize=7.4,
            loc="upper left",
            bbox_to_anchor=(1.10, 1.0),
            labelspacing=1.15,
        )
        fig.subplots_adjust(left=0.21, bottom=0.31, top=0.78, right=0.80)
        mod.savefig(
            fig,
            "all_disease_cell_drug_axis_bubble_concentric",
        )

    mod.plot_bubble_concentric = plot_curated_bubble

    def balanced_nodes(order: list[str], *, y_top=0.93, y_bottom=0.07, gap=0.012):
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
    ):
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

    def allocate_balanced_segments(edges, source_col, target_col, value_col, source_nodes, target_nodes, source_order, target_order):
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

    def plot_balanced_sankey(dcell: pd.DataFrame, cdrug: pd.DataFrame) -> None:
        dcell_plot = dcell.rename(columns={"display_label": "disease"}).copy()
        dcell_plot = (
            dcell_plot.groupby(["disease", "celltype", "lineage"], observed=True)["flow_value"]
            .sum()
            .reset_index()
        )
        if "abundance_delta_pp" in dcell.columns:
            dcell_delta = dcell.rename(columns={"display_label": "disease"}).copy()
            dcell_delta = (
                dcell_delta.groupby(["disease", "celltype", "lineage"], observed=True)[
                "abundance_delta_pp"
                ]
                .max()
                .reset_index()
            )
            dcell_plot = dcell_plot.merge(
                dcell_delta, on=["disease", "celltype", "lineage"], how="left"
            )
        else:
            dcell_plot["abundance_delta_pp"] = dcell_plot["flow_value"]
        dcell_plot["_rank_in_disease"] = dcell_plot.groupby("disease")["abundance_delta_pp"].rank(
            ascending=False, method="first"
        )
        dcell_plot = dcell_plot[dcell_plot["_rank_in_disease"] <= 4].copy()

        disease_order = [d for d in mod.DISEASE_ORDER if d in set(dcell_plot["disease"])]
        cell_order = [c for c in mod.CELL_ORDER if c in set(dcell_plot["celltype"])]
        cdrug_plot = cdrug[cdrug["celltype"].isin(cell_order)].copy()
        cdrug_plot["_rank_in_cell"] = cdrug_plot.groupby("celltype")["flow_value"].rank(
            ascending=False, method="first"
        )
        cdrug_plot = cdrug_plot[cdrug_plot["_rank_in_cell"] <= 4].copy()
        drug_order = mod.axis_order_from_mat(cdrug_plot)

        dcell_plot.to_csv(results / "curated_target_cells_sankey_top4_disease_cell_edges.tsv", sep="\t", index=False)
        cdrug_plot.to_csv(results / "curated_target_cells_sankey_top4_cell_drug_axis_edges.tsv", sep="\t", index=False)

        disease_nodes = compressed_nodes(
            disease_order,
            dcell_plot.groupby("disease", observed=True)["flow_value"].sum(),
            gap=0.018,
            floor_fraction=0.35,
        )
        cell_nodes = compressed_nodes(
            cell_order,
            dcell_plot.groupby("celltype", observed=True)["flow_value"].sum(),
            gap=0.014,
            floor_fraction=0.35,
        )
        drug_nodes = balanced_nodes(drug_order, gap=0.008)
        d_src, d_tgt = allocate_balanced_segments(
            dcell_plot,
            "disease",
            "celltype",
            "flow_value",
            disease_nodes,
            cell_nodes,
            disease_order,
            cell_order,
        )
        c_src, c_tgt = allocate_balanced_segments(
            cdrug_plot,
            "celltype",
            "drug_axis",
            "flow_value",
            cell_nodes,
            drug_nodes,
            cell_order,
            drug_order,
        )

        fig_h = max(8.2, 0.32 * max(len(drug_order), len(cell_order), len(disease_order)) + 3.6)
        fig, ax = mod.plt.subplots(figsize=(9.45, fig_h))
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.02, 0.98)
        ax.axis("off")
        x_d, x_c, x_drug = 0.21, 0.50, 0.79
        drug_class = cdrug_plot.drop_duplicates("drug_axis").set_index("drug_axis")["drug_class"].to_dict()

        for row in dcell_plot.itertuples(index=False):
            key = (row.disease, row.celltype)
            if key not in d_src or key not in d_tgt:
                continue
            mod.draw_ribbon(
                ax,
                x_d + mod.NODE_W / 2,
                d_src[key],
                x_c - mod.NODE_W / 2,
                d_tgt[key],
                mod.DISEASE_COLORS.get(row.disease, "#777777"),
                0.38,
                1,
            )
        for row in cdrug_plot.itertuples(index=False):
            key = (row.celltype, row.drug_axis)
            if key not in c_src or key not in c_tgt:
                continue
            mod.draw_ribbon(
                ax,
                x_c + mod.NODE_W / 2,
                c_src[key],
                x_drug - mod.NODE_W / 2,
                c_tgt[key],
                mod.DRUG_CLASS_COLORS.get(row.drug_class, "#777777"),
                0.38,
                2,
            )

        for disease in disease_order:
            n = disease_nodes[disease]
            color = mod.DISEASE_COLORS.get(disease, "#777777")
            ax.add_patch(
                mod.Rectangle(
                    (x_d - mod.NODE_W / 2, n["bottom"]),
                    mod.NODE_W,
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
                mod.wrap_label(disease, 16),
                ha="right",
                va="center",
                fontsize=9.4,
                color="#111111",
                weight="bold",
                path_effects=mod.LABEL_STROKE,
                zorder=6,
            )

        for cell in cell_order:
            n = cell_nodes[cell]
            color = mod.LEVEL4_LABEL_COLORS.get(cell, mod.LINEAGE_COLORS.get(mod.FOCUS_LINEAGE.get(cell, ""), "#777777"))
            ax.add_patch(
                mod.Rectangle(
                    (x_c - mod.NODE_W / 2, n["bottom"]),
                    mod.NODE_W,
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
                mod.wrap_label(mod.display_cell(cell), 20),
                ha="left",
                va="center",
                fontsize=8.9,
                color="#111111",
                weight="bold",
                path_effects=mod.LABEL_STROKE,
                zorder=6,
            )

        for drug in drug_order:
            n = drug_nodes[drug]
            color = mod.DRUG_CLASS_COLORS.get(drug_class.get(drug, ""), "#777777")
            ax.add_patch(
                mod.Rectangle(
                    (x_drug - mod.NODE_W / 2, n["bottom"]),
                    mod.NODE_W,
                    n["height"],
                    facecolor=color,
                    edgecolor="#222222",
                    linewidth=1.0,
                    zorder=5,
                )
            )
            ax.text(
                x_drug + 0.018,
                n["center"],
                mod.wrap_label(drug, 18),
                ha="left",
                va="center",
                fontsize=8.7,
                color="#111111",
                weight="bold",
                path_effects=mod.LABEL_STROKE,
                zorder=6,
            )

        ax.text(x_d, 0.965, "Disease", ha="center", va="top", fontsize=12, weight="bold")
        ax.text(x_c, 0.965, "Cell type", ha="center", va="top", fontsize=12, weight="bold")
        ax.text(x_drug, 0.965, "Drug axis", ha="center", va="top", fontsize=12, weight="bold")
        ax.text(
            0.50,
            0.035,
            "Balanced Sankey: top 4 cell states per disease by within-parent increase; top 4 drug axes per cell by abundance-weighted targetability.",
            ha="center",
            va="bottom",
            fontsize=9.1,
            color="0.30",
        )
        mod.savefig(fig, "all_disease_level4_celltype_drug_axis_balanced_sankey")

    mod.plot_sankey = plot_balanced_sankey

def write_readme(tier_name: str, tier_dir: Path, out_dir: Path, availability: pd.DataFrame) -> None:
    missing = availability.loc[
        ~availability["included_in_figures"], "canonical_celltype"
    ].drop_duplicates().tolist()
    present = availability.loc[
        availability["included_in_figures"], "canonical_celltype"
    ].drop_duplicates().tolist()
    text = f"""# Curated Target-Cell Drug2Cell: {tier_name}


## Source

- Plotting module: `{REFERENCE_SCRIPT}`
- ChEMBL threshold folder: `{tier_dir}`
- Abundance effect table: `{LEVEL4_WITHIN_PARENT_EFFECTS}`
- Disease panel: {", ".join(FOCUS_DISEASE_ORDER)}

## Target Cell Ordering

Cells were ordered by broad lineage blocks:
Epithelial -> Fibro-stroma -> Myeloid -> T -> Mural -> Endothelium.

## Included Target Cells

{chr(10).join(f"- {x}" for x in present) if present else "- None"}

## Target Cells Without Score Rows

These target cell states have no matching rows in the ChEMBL Drug2Cell score
table for this threshold tier and are therefore absent from the figures:

{chr(10).join(f"- {x}" for x in missing) if missing else "- None"}

See `results/target_cell_availability.tsv` for the exact availability check.

## Outputs

- `figures/Drug2Cell_curated_target_cells_concentricEvidence.pdf`
- `figures/Drug2Cell_curated_target_cells_sankey.pdf`
- `results/target_cell_availability.tsv`
- `results/all_disease_drug2cell_flow_table.tsv`
- `results/all_disease_drug2cell_disease_cell_edges.tsv`
- `results/all_disease_drug2cell_cell_drug_axis_edges.tsv`
"""
    (out_dir / "README_curated_target_drug2cell.md").write_text(text)
    source_readme = tier_dir / "README_threshold.md"
    if source_readme.exists():
        shutil.copy2(source_readme, out_dir / "README_source_threshold.md")

def run_tier(tier_name: str, tier_dir: Path) -> None:
    out_dir = NEW_ROOT / tier_name
    for sub in ["figures", "results", "logs"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    availability = availability_table(tier_name, tier_dir, out_dir / "results")
    mod = import_reference_module()
    patch_reference_module(mod, tier_name, tier_dir, out_dir)
    mod.setup()
    raw, dcell, cdrug = mod.prepare_flow(
        top_n_axes=4,
        max_drug_axes_factor=None,
        top_n_diseases_per_cell=None,
    )
    raw.to_csv(out_dir / "results/curated_target_cells_raw_flow_table.tsv", sep="\t", index=False)
    dcell.to_csv(out_dir / "results/curated_target_cells_disease_cell_edges.tsv", sep="\t", index=False)
    cdrug.to_csv(out_dir / "results/curated_target_cells_cell_drug_axis_edges.tsv", sep="\t", index=False)
    mod.plot_bubble_concentric(raw, cdrug)
    mod.plot_sankey(dcell, cdrug)
    write_readme(tier_name, tier_dir, out_dir, availability)
    (out_dir / "logs/run_target_drug2cell_two_tiers.log").write_text(
        "\n".join(
            [
                f"Tier: {tier_name}",
                f"Score table: {mod.CELL_SCORES}",
                f"Target expression table: {mod.TARGET_EXPR}",
                f"Abundance table: {LEVEL4_WITHIN_PARENT_EFFECTS}",
                "Target cell order clustered by lineage.",
                f"Included cells: {', '.join(availability.loc[availability['included_in_figures'], 'canonical_celltype'].drop_duplicates())}",
                f"Missing score cells: {', '.join(availability.loc[~availability['present_in_drug2cell_score_table'], 'canonical_celltype'].drop_duplicates())}",
            ]
        )
        + "\n"
    )

def main() -> None:
    NEW_ROOT.mkdir(parents=True, exist_ok=True)
    for tier_name, tier_dir in TIERS.items():
        run_tier(tier_name, tier_dir)
    (NEW_ROOT / "README.md").write_text(
        "\n".join(
            [
                "# Drug2Cell curated target analysis",
                "",
                "Curated target-cell rerun with two ChEMBL thresholds:",
                "",
                "- `mechanism_approved_maxphase4`",
                "- `discovery_expanded_named_activity_pchembl7`",
                "",
                "Each tier contains separate `figures`, `results`, and `logs` folders.",
                "All tiers use the same abundance table and the same Drug2Cell scoring formula.",
                "Target cell ordering is clustered by broad lineage.",
                "",
            ]
        )
    )

if __name__ == "__main__":
    main()
