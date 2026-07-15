#!/usr/bin/env python3

"""Summarize fibroblast state programs from the consensus NMF run.

NMF is not rerun here; the script reads the consensus component tables produced upstream.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize

PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen"
)
FINAL_NMF = PROJECT / "Healthy_clean_all_fibroblast_CD_NMF"
IN_TABLES = FINAL_NMF / "tables"
OUT = PROJECT / "all_fibroblast_state_programs"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

# Annotated fibroblast-like states (celltype_state) carried into the cNMF run, and the
# category set for `top_usage_state`, which fixes figure display order.
STATE_ORDER = [
    "TNFRSF11B+ fib",
    "CXCL6+ fib",
    "PRSS35+ fib",
    "ASIP+ fib",
    "Peri-epithelial fib",
    "Universal fib",
    "Inflammatory fib",
    "Stress-responsive fib",
    "Perivascular fib",
    "Perineural fib",
    "WNT16+ fib",
    "CCL21+ FRC-like fib",
    "Antigen-presenting fib",
]

# Fibroblast states resident in the healthy gingival/oral mucosal lamina propria. These are
# the focus subset of the figures and tables, and are bold-faced in the labels.
GINGIVAL_FOCUS = [
    "TNFRSF11B+ fib",
    "CXCL6+ fib",
    "PRSS35+ fib",
    "ASIP+ fib",
    "Peri-epithelial fib",
    "Universal fib",
]

STATE_COLORS = {
    "TNFRSF11B+ fib": "#7B4EA3",
    "CXCL6+ fib": "#B56C5E",
    "PRSS35+ fib": "#4EA7B7",
    "ASIP+ fib": "#D49A2A",
    "Peri-epithelial fib": "#4AAE79",
    "Universal fib": "#8EA4B6",
    "Inflammatory fib": "#C43C39",
    "Stress-responsive fib": "#E39C37",
    "Perivascular fib": "#9E7BB5",
    "Perineural fib": "#8A9466",
    "WNT16+ fib": "#8F2D2E",
    "CCL21+ FRC-like fib": "#2F8F83",
    "Antigen-presenting fib": "#4F6FAE",
}

# Functional axes spanned by the fibroblast programs
# (epithelial signalling, immune recruitment, matrix, mineralization, stress, vasculature).
AXIS_COLUMNS = [
    "WNT_BMP_epithelial_top100_overlap",
    "Inflammation_chemokine_top100_overlap",
    "ECM_matrix_remodeling_top100_overlap",
    "Osteogenic_skeletal_top100_overlap",
    "Hypoxia_stress_top100_overlap",
    "Vascular_perivascular_top100_overlap",
]
AXIS_LABELS = {
    "WNT_BMP_epithelial_top100_overlap": "WNT/BMP/epithelial",
    "Inflammation_chemokine_top100_overlap": "Inflammation/chemokine",
    "ECM_matrix_remodeling_top100_overlap": "ECM/remodeling",
    "Osteogenic_skeletal_top100_overlap": "Osteogenic/skeletal",
    "Hypoxia_stress_top100_overlap": "Hypoxia/stress",
    "Vascular_perivascular_top100_overlap": "Vascular/perivascular",
}

TERM_KEYWORDS = {
    "WNT / epithelial regulation": re.compile(r"wnt|tcf|planar cell polarity|epithelial", re.I),
    "Inflammation / chemokine": re.compile(
        r"tnf|nf-kb|inflamm|cytokine|chemokine|interleukin|leukocyte|neutrophil|immune",
        re.I,
    ),
    "ECM / matrix remodeling": re.compile(
        r"extracellular matrix|collagen|matrix|adhesion|migration|wound|mesenchymal|emt",
        re.I,
    ),
    "Osteogenic / skeletal": re.compile(r"bone|skelet|ossification|mineral|osteoblast|runx2", re.I),
    "Stress / hypoxia": re.compile(r"hypoxia|oxygen|stress|heat shock|unfolded protein|apoptotic|metal", re.I),
    "IFN / antigen presentation": re.compile(r"interferon|antigen|mhc|t cell|adaptive immune", re.I),
    "Vascular / perivascular": re.compile(r"vascular|angiogenesis|blood vessel|endothelial|smooth muscle|pericyte", re.I),
}

INTERPRETATION = {
    "TNFRSF11B+ fib": "WNT-modulatory epithelial-interface program",
    "CXCL6+ fib": "NF-kB/chemokine inflammatory recruitment program",
    "PRSS35+ fib": "ECM remodeling and osteogenic/periosteal-like matrix program",
    "ASIP+ fib": "secretory stromal migration program with shared WNT/ECM features",
    "Peri-epithelial fib": "epithelial-interface migration, adhesion, and WNT-modulatory matrix program",
    "Universal fib": "MFAP5/TNXB/PCOLCE2-like ECM homeostasis program",
    "Inflammatory fib": "CXCL2/CCL2/TNFAIP6 NF-kB inflammatory fibroblast program",
    "Stress-responsive fib": "stress/immediate-early response program",
    "Perivascular fib": "perivascular/adventitial stromal program",
    "Perineural fib": "APOD/LAMA2/SPRY1 nerve-associated stromal program",
    "WNT16+ fib": "periosteal ECM program with an additional WNT-antagonist component",
    "CCL21+ FRC-like fib": "reticular-like chemokine/migration program",
    "Antigen-presenting fib": "inflammatory/antigen-presenting-like fibroblast program",
}

def clean_term(term: str) -> str:
    term = re.sub(r"\s*\([^)]*\)$", "", str(term))
    term = re.sub(r"\s+R-HSA-\d+$", "", term)
    return term

def wrap_label(text: str, width: int = 34) -> str:
    return "\n".join(textwrap.wrap(str(text), width=width, break_long_words=False))

def classify_term(term: str) -> str:
    clean = clean_term(term)
    for category, pattern in TERM_KEYWORDS.items():
        if pattern.search(clean):
            return category
    return "Other"

def ensure_dirs() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

def ordered_states(states: pd.Series | list[str]) -> list[str]:
    observed = set(pd.Series(states).astype(str))
    return [state for state in STATE_ORDER if state in observed]

def select_state_programs(ranked: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = ranked.copy()
    candidates["top_usage_state"] = pd.Categorical(
        candidates["top_usage_state"], categories=STATE_ORDER, ordered=True
    )
    candidates = candidates.sort_values(
        ["top_usage_state", "state_program_score", "usage_specificity_ratio", "usage_delta"],
        ascending=[True, False, False, False],
    )
    candidates["candidate_rank_in_state"] = candidates.groupby("top_usage_state", observed=True).cumcount() + 1
    candidates["biological_interpretation"] = candidates["top_usage_state"].astype(str).map(INTERPRETATION)
    candidates["specificity_note"] = np.select(
        [
            candidates["usage_specificity_ratio"].ge(3),
            candidates["usage_specificity_ratio"].ge(2),
            candidates["usage_specificity_ratio"].lt(2),
        ],
        ["high state specificity", "moderate state specificity", "shared/modest specificity"],
        default="not classified",
    )
    candidates.to_csv(TABLES / "state_program_candidate_components.csv", index=False)

    selected = candidates.loc[candidates["candidate_rank_in_state"].eq(1)].copy()
    selected["top_genes_20"] = selected["top_genes_30"].astype(str).map(
        lambda genes: ";".join(genes.split(";")[:20])
    )
    selected.to_csv(TABLES / "best_program_per_fibroblast_state.csv", index=False)
    selected.loc[selected["top_usage_state"].astype(str).isin(GINGIVAL_FOCUS)].to_csv(
        TABLES / "gingival_homeostatic_program_summary.csv", index=False
    )
    return selected, candidates

def annotate_ora(ora: pd.DataFrame) -> pd.DataFrame:
    out = ora.copy()
    out["term_clean"] = out["term"].map(clean_term)
    out["functional_category"] = out["term"].map(classify_term)
    out["minus_log10_fdr"] = -np.log10(out["fdr"].clip(lower=1e-300))
    out.to_csv(TABLES / "all_consensus_component_public_ORA_annotated.csv", index=False)
    return out

def merge_selected_terms(selected: pd.DataFrame, ora: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["config_name", "consensus_cluster"]
    merged = ora.merge(
        selected[
            key_cols
            + [
                "top_usage_state",
                "usage_specificity_ratio",
                "usage_delta",
                "state_program_score",
                "reliability",
            ]
        ],
        on=key_cols,
        how="inner",
    )
    merged["top_usage_state"] = pd.Categorical(
        merged["top_usage_state"], categories=STATE_ORDER, ordered=True
    )
    merged = merged.sort_values(["top_usage_state", "fdr", "pvalue", "term_clean"])
    merged.to_csv(TABLES / "selected_state_program_ORA_all_terms.csv", index=False)
    return merged

def choose_terms_for_dotplot(
    terms: pd.DataFrame, states: list[str], n_terms: int, filename: str
) -> pd.DataFrame:
    rows = []
    for state in states:
        sub = terms.loc[terms["top_usage_state"].astype(str).eq(state)].copy()
        curated = sub.loc[sub["functional_category"].ne("Other")].sort_values(["fdr", "pvalue"])
        if curated.empty:
            curated = sub.sort_values(["fdr", "pvalue"])
        rows.append(curated.head(n_terms))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out["term_label"] = out["term_clean"].map(lambda value: wrap_label(value, 38))
    out.to_csv(TABLES / f"{filename}.csv", index=False)
    return out

def plot_usage_heatmap(selected: pd.DataFrame) -> None:
    usage_cols = [f"usage_mean__{state}" for state in STATE_ORDER if f"usage_mean__{state}" in selected.columns]
    plot_df = selected.set_index("top_usage_state")[usage_cols].copy()
    plot_df.columns = [col.replace("usage_mean__", "") for col in plot_df.columns]
    plot_df = plot_df.reindex(ordered_states(plot_df.index))
    row_max = plot_df.max(axis=1).replace(0, np.nan)
    row_scaled = plot_df.div(row_max, axis=0).fillna(0)

    sns.set_theme(style="white", context="paper")
    fig, ax = plt.subplots(figsize=(10.8, 6.8), constrained_layout=True)
    sns.heatmap(
        row_scaled,
        cmap="viridis",
        vmin=0,
        vmax=1,
        linewidths=0.45,
        linecolor="white",
        cbar_kws={"label": "Row-normalized mean NMF usage"},
        ax=ax,
    )
    ax.set_xlabel("Fibroblast state")
    ax.set_ylabel("Selected program")
    ax.set_title("State-enriched cNMF program usage", loc="left")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    for tick in ax.get_yticklabels():
        if tick.get_text() in set(GINGIVAL_FOCUS):
            tick.set_fontweight("bold")
    fig.savefig(FIGURES / "figure_state_program_usage_heatmap.pdf")
    fig.savefig(FIGURES / "figure_state_program_usage_heatmap.png", dpi=300)
    plt.close(fig)

def plot_all_program_state_heatmaps(candidates: pd.DataFrame) -> None:
    """Plot all consensus programs against fibroblast states.

    State association is computed from state-level mean program usage; the raw,
    row-scaled, and row-zscore matrices are exported alongside the figures.
    """
    usage_cols = [f"usage_mean__{state}" for state in STATE_ORDER if f"usage_mean__{state}" in candidates.columns]
    order_map = {state: idx for idx, state in enumerate(STATE_ORDER)}
    plot_meta = candidates.copy()
    plot_meta["_state_order"] = plot_meta["top_usage_state"].astype(str).map(order_map).fillna(999)
    plot_meta = plot_meta.sort_values(
        ["_state_order", "candidate_rank_in_state", "consensus_cluster"],
        ascending=[True, True, True],
    )
    mean_usage = plot_meta.set_index("consensus_cluster")[usage_cols].copy()
    mean_usage.columns = [col.replace("usage_mean__", "") for col in mean_usage.columns]
    mean_usage.index = [
        f"C{int(row.consensus_cluster)} | {row.top_usage_state}"
        for row in plot_meta.itertuples(index=False)
    ]
    mean_usage.to_csv(TABLES / "all_program_state_mean_usage_matrix.csv")

    row_max = mean_usage.max(axis=1).replace(0, np.nan)
    row_scaled = mean_usage.div(row_max, axis=0).fillna(0)
    row_scaled.to_csv(TABLES / "all_program_state_row_scaled_usage_matrix.csv")

    row_mean = mean_usage.mean(axis=1)
    row_std = mean_usage.std(axis=1).replace(0, np.nan)
    row_z = mean_usage.sub(row_mean, axis=0).div(row_std, axis=0).fillna(0)
    row_z.to_csv(TABLES / "all_program_state_row_zscore_usage_matrix.csv")

    sns.set_theme(style="white", context="paper")
    fig, ax = plt.subplots(figsize=(9.6, 9.4), constrained_layout=True)
    sns.heatmap(
        row_z,
        cmap="vlag",
        center=0,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"label": "Row z-score of mean cNMF usage"},
        ax=ax,
    )
    ax.set_xlabel("Fibroblast state")
    ax.set_ylabel("cNMF program")
    ax.set_title("All cNMF programs by fibroblast-state association", loc="left")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    ax.tick_params(axis="y", labelsize=7)
    for tick in ax.get_xticklabels():
        if tick.get_text() in set(GINGIVAL_FOCUS):
            tick.set_fontweight("bold")
    fig.savefig(FIGURES / "figure_all_program_state_association_heatmap.pdf")
    fig.savefig(FIGURES / "figure_all_program_state_association_heatmap.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.6, 9.4), constrained_layout=True)
    sns.heatmap(
        row_scaled,
        cmap="mako",
        vmin=0,
        vmax=1,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"label": "Row-normalized mean cNMF usage"},
        ax=ax,
    )
    ax.set_xlabel("Fibroblast state")
    ax.set_ylabel("cNMF program")
    ax.set_title("All cNMF programs by normalized state usage", loc="left")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
    ax.tick_params(axis="y", labelsize=7)
    for tick in ax.get_xticklabels():
        if tick.get_text() in set(GINGIVAL_FOCUS):
            tick.set_fontweight("bold")
    fig.savefig(FIGURES / "figure_all_program_state_normalized_usage_heatmap.pdf")
    fig.savefig(FIGURES / "figure_all_program_state_normalized_usage_heatmap.png", dpi=300)
    plt.close(fig)

def plot_axis_heatmap(selected: pd.DataFrame) -> None:
    plot_df = selected.set_index("top_usage_state")[AXIS_COLUMNS].rename(columns=AXIS_LABELS)
    plot_df = plot_df.reindex(ordered_states(plot_df.index))

    sns.set_theme(style="white", context="paper")
    fig, ax = plt.subplots(figsize=(8.3, 6.5), constrained_layout=True)
    sns.heatmap(
        plot_df,
        cmap="rocket_r",
        linewidths=0.5,
        linecolor="white",
        annot=True,
        fmt=".0f",
        cbar_kws={"label": "Top100 keyword-axis overlap count"},
        ax=ax,
    )
    ax.set_xlabel("Functional axis")
    ax.set_ylabel("Selected program")
    ax.set_title("Functional-axis support for fibroblast state programs", loc="left")
    fig.savefig(FIGURES / "figure_state_program_functional_axis_heatmap.pdf")
    fig.savefig(FIGURES / "figure_state_program_functional_axis_heatmap.png", dpi=300)
    plt.close(fig)

def plot_specificity_scatter(selected: pd.DataFrame) -> None:
    plot_df = selected.copy()
    plot_df["minus_log10_top_fdr"] = -np.log10(plot_df["top_public_term_fdr"].clip(lower=1e-300))
    plot_df["color"] = plot_df["top_usage_state"].astype(str).map(STATE_COLORS)

    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(7.8, 5.1), constrained_layout=True)
    ax.scatter(
        plot_df["usage_specificity_ratio"],
        plot_df["minus_log10_top_fdr"],
        s=np.clip(plot_df["usage_delta"] * 900, 28, 420),
        c=plot_df["color"],
        edgecolors="0.25",
        linewidths=0.35,
        alpha=0.92,
    )
    for _, row in plot_df.iterrows():
        ax.text(
            row["usage_specificity_ratio"] + 0.045,
            row["minus_log10_top_fdr"],
            str(row["top_usage_state"]),
            fontsize=7,
            va="center",
        )
    ax.axvline(2.0, color="0.55", linestyle="--", lw=0.8)
    ax.set_xlabel("Usage specificity ratio")
    ax.set_ylabel("-log10(top public ORA FDR)")
    ax.set_title("Specificity and functional support of selected programs", loc="left")
    fig.savefig(FIGURES / "figure_state_program_specificity_scatter.pdf")
    fig.savefig(FIGURES / "figure_state_program_specificity_scatter.png", dpi=300)
    plt.close(fig)

def plot_terms_dotplot(
    terms: pd.DataFrame,
    states: list[str],
    filename: str,
    title: str,
    width: float,
) -> None:
    if terms.empty:
        return
    plot_df = terms.loc[terms["top_usage_state"].astype(str).isin(states)].copy()
    plot_df["top_usage_state"] = pd.Categorical(plot_df["top_usage_state"], categories=states, ordered=True)
    plot_df = plot_df.sort_values(["top_usage_state", "fdr", "term_label"])
    term_order = (
        plot_df.sort_values(["functional_category", "term_clean"])["term_label"].drop_duplicates().tolist()
    )
    plot_df["x"] = plot_df["top_usage_state"].astype(str).map({state: i for i, state in enumerate(states)})
    plot_df["y"] = plot_df["term_label"].map({term: i for i, term in enumerate(term_order)})

    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(width, max(5.0, 0.28 * len(term_order))), constrained_layout=True)
    sc = ax.scatter(
        plot_df["x"],
        plot_df["y"],
        s=np.clip(plot_df["overlap"] * 35, 24, 620),
        c=plot_df["minus_log10_fdr"],
        cmap="magma_r",
        norm=Normalize(
            vmin=max(1.3, plot_df["minus_log10_fdr"].min() * 0.9),
            vmax=plot_df["minus_log10_fdr"].max(),
        ),
        edgecolors="0.25",
        linewidths=0.3,
    )
    ax.set_xticks(np.arange(len(states)))
    ax.set_xticklabels(states, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(term_order)))
    ax.set_yticklabels(term_order)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(title, loc="left")
    for tick in ax.get_xticklabels():
        tick.set_color(STATE_COLORS.get(tick.get_text(), "0.2"))
        if tick.get_text() in set(GINGIVAL_FOCUS):
            tick.set_fontweight("bold")
    cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("-log10(FDR)")
    fig.savefig(FIGURES / f"{filename}.pdf")
    fig.savefig(FIGURES / f"{filename}.png", dpi=300)
    plt.close(fig)

def plot_top_gene_table(selected: pd.DataFrame, top: pd.DataFrame, states: list[str], filename: str, title: str) -> None:
    focus = selected.loc[selected["top_usage_state"].astype(str).isin(states)].copy()
    selected_top = top.merge(
        focus[["config_name", "consensus_cluster", "top_usage_state"]],
        on=["config_name", "consensus_cluster"],
        how="inner",
    )
    rows = []
    for state in states:
        genes = (
            selected_top.loc[selected_top["top_usage_state"].astype(str).eq(state)]
            .sort_values("rank")["gene"]
            .astype(str)
            .head(12)
            .tolist()
        )
        if genes:
            rows.append([state] + genes)
    table_df = pd.DataFrame(rows, columns=["state"] + [f"rank_{i}" for i in range(1, 13)])
    table_df.to_csv(TABLES / f"{filename}.csv", index=False)

    sns.set_theme(style="white", context="paper")
    fig, ax = plt.subplots(figsize=(12.6, max(2.8, 0.38 * len(table_df) + 1.2)), constrained_layout=True)
    ax.axis("off")
    table = ax.table(
        cellText=table_df.values.tolist(),
        colLabels=["State"] + [str(i) for i in range(1, 13)],
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.1)
    table.scale(1, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.3)
        cell.set_edgecolor("0.75")
        if row == 0:
            cell.set_facecolor("#F0F0F0")
            cell.set_text_props(weight="bold")
        if row > 0 and col == 0:
            state = table_df.iloc[row - 1, 0]
            cell.set_facecolor(STATE_COLORS.get(state, "#DDDDDD"))
            cell.set_text_props(weight="bold", color="white")
    ax.set_title(title, loc="left", pad=10)
    fig.savefig(FIGURES / f"{filename}.pdf")
    fig.savefig(FIGURES / f"{filename}.png", dpi=300)
    plt.close(fig)

def write_summary_readme(selected: pd.DataFrame) -> None:
    lines = [
        "# Fibroblast state cNMF programs",
        "",
        "Input NMF result:",
        f"- `{FINAL_NMF.name}`",
        "",
        "Method:",
        "- NMF was not rerun here.",
        "- Representative state programs were selected from the consensus components.",
        "- For each fibroblast state, the top candidate was selected by state program score, then specificity ratio and usage delta.",
        "- Public pathway support uses the existing top100-gene ORA against GO Biological Process 2023, Reactome 2022, and MSigDB Hallmark 2020.",
        "",
    ]
    for row in selected.itertuples(index=False):
        lines.append(
            f"- `{row.top_usage_state}`: {row.biological_interpretation}; "
            f"cluster={row.consensus_cluster}; ratio={row.usage_specificity_ratio:.2f}; "
            f"delta={row.usage_delta:.3f}; top term={row.top_public_term} "
            f"(FDR={row.top_public_term_fdr:.2e}); top genes={row.top_genes_20}."
        )
    lines.extend(
        [
            "",
            "Key output figures:",
            "- `figures/figure_state_program_usage_heatmap.pdf`",
            "- `figures/figure_all_program_state_association_heatmap.pdf`",
            "- `figures/figure_all_program_state_normalized_usage_heatmap.pdf`",
            "- `figures/figure_state_program_functional_axis_heatmap.pdf`",
            "- `figures/figure_state_program_specificity_scatter.pdf`",
            "- `figures/figure_gingival_homeostatic_program_public_terms_dotplot.pdf`",
            "- `figures/figure_all_state_program_public_terms_dotplot.pdf`",
            "- `figures/figure_gingival_homeostatic_top12_genes_table.pdf`",
            "- `figures/figure_all_state_top12_genes_table.pdf`",
            "",
            "Key output tables:",
            "- `tables/best_program_per_fibroblast_state.csv`",
            "- `tables/state_program_candidate_components.csv`",
            "- `tables/gingival_homeostatic_program_summary.csv`",
            "- `tables/selected_state_program_ORA_all_terms.csv`",
        ]
    )
    (OUT / "README_all_fibroblast_state_programs.md").write_text("\n".join(lines) + "\n")

def main() -> None:
    ensure_dirs()
    ranked = pd.read_csv(IN_TABLES / "ranked_state_specific_consensus_components.csv")
    top = pd.read_csv(IN_TABLES / "all_consensus_component_top100_genes.csv")
    ora = pd.read_csv(IN_TABLES / "all_consensus_component_top100_public_ORA.csv")

    selected, candidates = select_state_programs(ranked)
    ora = annotate_ora(ora)
    selected_terms = merge_selected_terms(selected, ora)

    focus_states = [state for state in GINGIVAL_FOCUS if state in set(selected["top_usage_state"].astype(str))]
    all_states = ordered_states(selected["top_usage_state"])

    focus_terms = choose_terms_for_dotplot(
        selected_terms.loc[selected_terms["top_usage_state"].astype(str).isin(focus_states)],
        focus_states,
        n_terms=4,
        filename="selected_ORA_terms_gingival_homeostatic_dotplot",
    )
    all_terms = choose_terms_for_dotplot(
        selected_terms,
        all_states,
        n_terms=2,
        filename="selected_ORA_terms_all_state_dotplot",
    )

    plot_usage_heatmap(selected)
    plot_all_program_state_heatmaps(candidates)
    plot_axis_heatmap(selected)
    plot_specificity_scatter(selected)
    plot_terms_dotplot(
        focus_terms,
        focus_states,
        "figure_gingival_homeostatic_program_public_terms_dotplot",
        "Gingival/homeostatic fibroblast programs: public functional terms",
        width=8.9,
    )
    plot_terms_dotplot(
        all_terms,
        all_states,
        "figure_all_state_program_public_terms_dotplot",
        "Fibroblast state programs: selected public functional terms",
        width=11.0,
    )
    plot_top_gene_table(
        selected,
        top,
        focus_states,
        "figure_gingival_homeostatic_top12_genes_table",
        "Gingival/homeostatic programs: top genes",
    )
    plot_top_gene_table(
        selected,
        top,
        all_states,
        "figure_all_state_top12_genes_table",
        "Selected fibroblast state programs: top genes",
    )
    write_summary_readme(selected)
    print(f"Done: {OUT}")

if __name__ == "__main__":
    main()
