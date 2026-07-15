#!/usr/bin/env python3

"""NMF across healthy non-pulp mesenchymal fibroblast states.

Input is the annotated healthy non-pulp mesenchyme reference. All
healthy/normal cells and all annotated fibroblast-like states enter the state universe,
and the NMF is balanced by state. The TNFRSF11B/OPG+ program is then scored back on all
healthy cells.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import importlib.util
import re
import sys
import textwrap
from collections import OrderedDict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from scipy import stats

PROJECT = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "fibroblast_program_screen"
)
BASE_NMF_SCRIPT = Path(__file__).resolve().parent / "run_nmf_screen.py"
H5AD = Path(
    f"{HOCA_DATA}/h5ad/healthy_subset/"
    "Healthy_non_pulp_mesenchyme_well_annotated_clean.h5ad"
)
OUT = PROJECT / "Healthy_clean_all_fibroblast_CD_NMF"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

SOURCE_CLUSTER_KEY = "celltype_state"
FINAL_CLUSTER_KEY = "fib_state_final"
TARGET_STATE = "TNFRSF11B+ fib"

PREFERRED_ORDER = [
    TARGET_STATE,
    "CXCL6+ fib",
    "PRSS35+ fib",
    "ASIP+ fib",
    "Peri-epithelial fib",
    "Universal fib",
    "Perivascular fib",
    "Stress-responsive fib",
    "Inflammatory fib",
    "WNT16+ fib",
    "Perineural fib",
    "CCL21+ FRC-like fib",
    "Antigen-presenting fib",
]
STATE_COLORS = {
    TARGET_STATE: "#B44E36",
    "CXCL6+ fib": "#B56C5E",
    "PRSS35+ fib": "#4EA7B7",
    "ASIP+ fib": "#D49A2A",
    "Peri-epithelial fib": "#4AAE79",
    "Universal fib": "#8EA4B6",
    "Perivascular fib": "#9E7BB5",
    "Stress-responsive fib": "#E39C37",
    "Inflammatory fib": "#C43C39",
    "WNT16+ fib": "#8F2D2E",
    "Perineural fib": "#8A9466",
    "CCL21+ FRC-like fib": "#2F8F83",
    "Antigen-presenting fib": "#4F6FAE",
}

GO_TERM_GROUPS = OrderedDict(
    [
        (
            "WNT regulation",
            [
                "Negative Regulation Of Canonical Wnt Signaling Pathway",
                "Negative Regulation Of Wnt Signaling Pathway",
                "Regulation Of Canonical Wnt Signaling Pathway",
                "Non-Canonical Wnt Signaling Pathway",
                "Positive Regulation Of Non-Canonical Wnt Signaling Pathway",
                "Wnt Signaling Pathway, Planar Cell Polarity Pathway",
            ],
        ),
        (
            "ECM and adhesion",
            [
                "Extracellular Matrix Organization",
                "Supramolecular Fiber Organization",
                "Collagen Fibril Organization",
                "Cell-Cell Adhesion Via Plasma-Membrane Adhesion Molecules",
                "Homophilic Cell Adhesion Via Plasma Membrane Adhesion Molecules",
                "Positive Regulation Of Cell-Substrate Adhesion",
            ],
        ),
        (
            "BMP and osteogenic",
            [
                "Regulation Of BMP Signaling Pathway",
                "Regulation Of Osteoblast Differentiation",
                "Positive Regulation Of Osteoblast Differentiation",
                "Regulation Of Ossification",
                "Negative Regulation Of Transmembrane Receptor Protein Serine/Threonine Kinase Signaling Pathway",
            ],
        ),
        (
            "Interface and growth",
            [
                "Cellular Response To Growth Factor Stimulus",
                "Regulation Of Signal Transduction",
                "Regulation Of Fibroblast Proliferation",
                "Regulation Of Vesicle-Mediated Transport",
                "Plasma Membrane Invagination",
            ],
        ),
    ]
)
GROUP_COLORS = {
    "WNT regulation": "#B44E36",
    "ECM and adhesion": "#527C8E",
    "BMP and osteogenic": "#7A5AA6",
    "Interface and growth": "#4E9B66",
}

def load_nmf_module():
    spec = importlib.util.spec_from_file_location("healthy_clean_allfib_nmf", BASE_NMF_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BASE_NMF_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["healthy_clean_allfib_nmf"] = module
    spec.loader.exec_module(module)
    return module

NMF = load_nmf_module()

def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

def clean_go_term(term: str) -> str:
    return re.sub(r"\s*\([^)]*\)$", "", str(term))

def wrap_label(text: str, width: int = 46) -> str:
    return "\n".join(textwrap.wrap(str(text), width=width, break_long_words=False))

def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    q = ranked * ranked.size / np.arange(1, ranked.size + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out

def configure_nmf() -> None:
    NMF.OUT = OUT
    NMF.TABLES = TABLES
    NMF.FIGURES = FIGURES
    NMF.CLUSTER_KEY = FINAL_CLUSTER_KEY
    NMF.TARGET_STATE = TARGET_STATE
    NMF.PREFERRED_CLUSTER_ORDER = PREFERRED_ORDER
    NMF.CONFIGS = [
        NMF.NMFConfig(
            config_name="healthy_clean_allfib_fro",
            n_hvgs=7500,
            max_cells_per_state=1000,
            ks=(24,),
            reps=3,
            solver="cd",
            beta_loss="frobenius",
            max_iter=700,
        )
    ]

def load_healthy_mesenchyme():
    obs_cols = [
        SOURCE_CLUSTER_KEY,
        "celltype_state",
        "disease",
        "sampled_site_condition",
        "tissue",
        "donor_id",
        "sample_id_raw",
        "dataset_name",
        "study",
    ]
    with h5py.File(H5AD, "r") as h5:
        obs_group = h5["obs"]
        obs_all = pd.DataFrame({col: NMF.BASE.read_obs_col(obs_group, col) for col in obs_cols if col in obs_group})
        genes = NMF.BASE.read_var_names(h5)
        mask = obs_all["disease"].astype(str).eq("Normal") & obs_all["sampled_site_condition"].astype(str).eq("healthy")
        rows = np.flatnonzero(mask.to_numpy())
        obs = obs_all.loc[mask].reset_index(drop=True).copy()
        counts = NMF.BASE.read_csr_rows(h5["layers"]["counts"], rows)
    _, log_norm, library_size = NMF.BASE.normalize_counts(counts)
    obs["library_size"] = library_size
    obs[FINAL_CLUSTER_KEY] = obs[SOURCE_CLUSTER_KEY].astype(str)
    obs[FINAL_CLUSTER_KEY] = pd.Categorical(obs[FINAL_CLUSTER_KEY], categories=PREFERRED_ORDER, ordered=True)

    counts_table = obs[FINAL_CLUSTER_KEY].astype(str).value_counts().rename_axis(FINAL_CLUSTER_KEY).reset_index(name="n_cells")
    counts_table[FINAL_CLUSTER_KEY] = pd.Categorical(counts_table[FINAL_CLUSTER_KEY], categories=PREFERRED_ORDER, ordered=True)
    counts_table = counts_table.sort_values(FINAL_CLUSTER_KEY)
    counts_table.to_csv(TABLES / "healthy_fibroblast_state_counts.csv", index=False)
    return obs, genes, counts, log_norm

def run_nmf(obs: pd.DataFrame, genes: np.ndarray, counts, log_norm) -> pd.DataFrame:
    gmts = {name: NMF.parse_gmt(path) for name, path in NMF.GMT_FILES.items()}
    all_consensus = []
    all_top = []
    all_ora = []
    for cfg in NMF.CONFIGS:
        consensus, top, ora = NMF.run_single_config(cfg, obs, genes, counts, log_norm, gmts)
        all_consensus.append(consensus)
        all_top.append(top)
        all_ora.append(ora)
    best = NMF.combine_and_rank(all_consensus, all_top, all_ora)
    NMF.plot_best_components(best)
    return best

def full_go_ora(top_genes: set[str], universe: set[str], gmts: dict[str, dict[str, set[str]]]) -> pd.DataFrame:
    rows = []
    query = top_genes & universe
    for library, gene_sets in gmts.items():
        for term, members in gene_sets.items():
            members = members & universe
            if len(members) < 5 or len(members) > 1000:
                continue
            overlap = sorted(query & members)
            if len(overlap) < 2:
                continue
            pvalue = stats.hypergeom.sf(len(overlap) - 1, len(universe), len(members), len(query))
            rows.append(
                {
                    "library": library,
                    "term": term,
                    "term_clean": clean_go_term(term),
                    "overlap": len(overlap),
                    "term_size": len(members),
                    "n_top_genes": len(query),
                    "pvalue": float(pvalue),
                    "overlap_genes": ";".join(overlap),
                }
            )
    out = pd.DataFrame(rows)
    out["fdr"] = bh_fdr(out["pvalue"].to_numpy())
    return out.sort_values(["fdr", "pvalue", "term"]).reset_index(drop=True)

def select_target_component(best: pd.DataFrame) -> pd.Series:
    target = best.loc[best["top_usage_state"].astype(str).eq(TARGET_STATE)].copy()
    if not target.empty:
        return target.sort_values(["state_program_score", "n_k_values", "mean_pairwise_cosine"], ascending=False).iloc[0]

    ranked = pd.read_csv(TABLES / "ranked_state_specific_consensus_components.csv")
    target_col = f"usage_mean__{TARGET_STATE}"
    usage_cols = [c for c in ranked.columns if c.startswith("usage_mean__")]
    other_cols = [c for c in usage_cols if c != target_col]
    ranked["target_specificity_ratio"] = ranked[target_col] / (ranked[other_cols].max(axis=1) + 1e-9)
    ranked["target_specificity_delta"] = ranked[target_col] - ranked[other_cols].max(axis=1)
    return ranked.sort_values(["target_specificity_ratio", "target_specificity_delta", "state_program_score"], ascending=False).iloc[0]

def summarize_target_program(best: pd.DataFrame, genes: np.ndarray) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target = select_target_component(best)
    cid = int(target["consensus_cluster"])
    config = str(target["config_name"])
    top = pd.read_csv(TABLES / "all_consensus_component_top100_genes.csv")
    comp_top = top.loc[top["config_name"].eq(config) & top["consensus_cluster"].eq(cid)].sort_values("rank").copy()
    gmts = {name: NMF.parse_gmt(path) for name, path in NMF.GMT_FILES.items()}
    go = full_go_ora(set(comp_top.head(100)["gene"].astype(str)), set(genes.astype(str)), gmts)
    go.insert(0, "config_name", config)
    go.insert(1, "consensus_cluster", cid)
    go.to_csv(TABLES / "TNFRSF11B_target_program_full_public_ORA.csv", index=False)

    rows = []
    for group, terms in GO_TERM_GROUPS.items():
        for term in terms:
            match = go.loc[go["term_clean"].eq(term)].sort_values(["fdr", "pvalue"])
            if match.empty:
                continue
            row = match.iloc[0].to_dict()
            row["display_group"] = group
            rows.append(row)
    selected_go = pd.DataFrame(rows)
    if not selected_go.empty:
        selected_go["gene_ratio"] = selected_go["overlap"] / selected_go["n_top_genes"]
        selected_go["minus_log10_fdr"] = -np.log10(selected_go["fdr"].clip(lower=1e-300))
        group_order = {group: i for i, group in enumerate(GO_TERM_GROUPS)}
        selected_go["group_order"] = selected_go["display_group"].map(group_order)
        selected_go = selected_go.sort_values(["group_order", "fdr"]).reset_index(drop=True)
    selected_go.to_csv(TABLES / "TNFRSF11B_target_program_selected_GO_terms_for_dotplot.csv", index=False)

    pd.DataFrame([target.to_dict()]).to_csv(TABLES / "TNFRSF11B_target_program_component_summary.csv", index=False)
    comp_top.to_csv(TABLES / "TNFRSF11B_target_program_top100_genes.csv", index=False)
    return target, comp_top, go, selected_go

def plot_go_dotplot(selected_go: pd.DataFrame) -> None:
    if selected_go.empty:
        return
    plot_df = selected_go.copy().reset_index(drop=True)
    plot_df["y"] = np.arange(plot_df.shape[0])
    plot_df["term_label"] = plot_df["term_clean"].map(lambda x: wrap_label(x, 48))
    plot_df["overlap_label"] = plot_df["overlap"].astype(int).astype(str) + " / " + plot_df["n_top_genes"].astype(int).astype(str)
    norm = Normalize(vmin=max(1.3, plot_df["minus_log10_fdr"].min() * 0.95), vmax=plot_df["minus_log10_fdr"].max())

    sns.set_theme(style="whitegrid", context="paper")
    fig, (strip_ax, ax, leg_ax) = plt.subplots(
        1,
        3,
        figsize=(11.8, max(6.4, 0.38 * plot_df.shape[0])),
        gridspec_kw={"width_ratios": [0.10, 1.0, 0.40], "wspace": 0.05},
        constrained_layout=True,
    )
    sc = ax.scatter(
        plot_df["gene_ratio"],
        plot_df["y"],
        s=plot_df["overlap"] * 58,
        c=plot_df["minus_log10_fdr"],
        cmap="rocket_r",
        norm=norm,
        edgecolors="0.25",
        linewidths=0.35,
    )
    ax.set_yticks(plot_df["y"])
    ax.set_yticklabels(plot_df["term_label"])
    ax.invert_yaxis()
    ax.set_xlabel("Gene ratio in target cNMF top100")
    ax.set_ylabel("")
    ax.set_title("TNFRSF11B+ target cNMF program GO BP", loc="left", pad=10)
    ax.axvline(0.05, color="0.55", linestyle="--", linewidth=0.8)
    ax.set_xlim(0, max(0.085, plot_df["gene_ratio"].max() * 1.25))
    for _, row in plot_df.iterrows():
        ax.text(row["gene_ratio"] + 0.002, row["y"], row["overlap_label"], va="center", fontsize=7)

    strip_ax.set_ylim(ax.get_ylim())
    strip_ax.set_xlim(0, 1)
    strip_ax.axis("off")
    for _, row in plot_df.iterrows():
        strip_ax.add_patch(Rectangle((0.18, row["y"] - 0.42), 0.64, 0.84, color=GROUP_COLORS[row["display_group"]], lw=0))

    leg_ax.set_xlim(0, 1)
    leg_ax.set_ylim(0, 1)
    leg_ax.axis("off")
    cax = leg_ax.inset_axes([0.02, 0.52, 0.74, 0.055])
    cbar = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cbar.set_label("-log10(FDR)", fontsize=8)
    cbar.ax.tick_params(labelsize=7, length=0)
    leg_ax.text(0.02, 0.94, "GO theme", fontsize=9, fontweight="bold", va="top", transform=leg_ax.transAxes)
    for i, (group, color) in enumerate(GROUP_COLORS.items()):
        yy = 0.86 - i * 0.075
        leg_ax.add_patch(Rectangle((0.02, yy - 0.023), 0.06, 0.043, color=color, lw=0, transform=leg_ax.transAxes))
        leg_ax.text(0.11, yy, group, fontsize=8, va="center", transform=leg_ax.transAxes)
    leg_ax.text(0.02, 0.40, "Overlap", fontsize=9, fontweight="bold", va="top", transform=leg_ax.transAxes)
    for i, size in enumerate([2, 4, 6, 8]):
        yy = 0.32 - i * 0.075
        leg_ax.scatter(
            [0.10],
            [yy],
            s=size * 58,
            color="0.75",
            edgecolors="0.25",
            linewidths=0.35,
            transform=leg_ax.transAxes,
            clip_on=False,
        )
        leg_ax.text(0.23, yy, f"{size} genes", fontsize=8, va="center", transform=leg_ax.transAxes)

    fig.savefig(FIGURES / "figure_all_healthy_TNFRSF11B_target_program_selected_GO_BP_dotplot.pdf")
    fig.savefig(FIGURES / "figure_all_healthy_TNFRSF11B_target_program_selected_GO_BP_dotplot.png", dpi=300)
    plt.close(fig)

def calculate_target_activity(obs: pd.DataFrame, genes: np.ndarray, log_norm, comp_top: pd.DataFrame) -> pd.DataFrame:
    gene_to_idx = {gene: i for i, gene in enumerate(genes.astype(str))}
    comp_top = comp_top.loc[comp_top["gene"].astype(str).isin(gene_to_idx)].copy()
    comp_top["var_index"] = comp_top["gene"].astype(str).map(gene_to_idx).astype(int)
    weights = comp_top["mean_spectrum_weight"].to_numpy(dtype=float)
    weights = weights / weights.sum()
    activity = np.asarray(log_norm[:, comp_top["var_index"].to_numpy()].dot(weights)).ravel()
    z = (activity - activity.mean()) / (activity.std(ddof=0) + 1e-9)
    out = pd.DataFrame(
        {
            FINAL_CLUSTER_KEY: obs[FINAL_CLUSTER_KEY].astype(str).to_numpy(),
            "TNFRSF11B_target_program_weighted_activity": activity,
            "TNFRSF11B_target_program_weighted_activity_z": z,
        }
    )
    out[FINAL_CLUSTER_KEY] = pd.Categorical(out[FINAL_CLUSTER_KEY], categories=PREFERRED_ORDER, ordered=True)
    out.to_csv(TABLES / "TNFRSF11B_target_program_weighted_activity_by_cell.csv", index=False)
    summary = (
        out.groupby(FINAL_CLUSTER_KEY, observed=True)
        .agg(
            n_cells=("TNFRSF11B_target_program_weighted_activity_z", "size"),
            mean_activity_z=("TNFRSF11B_target_program_weighted_activity_z", "mean"),
            median_activity_z=("TNFRSF11B_target_program_weighted_activity_z", "median"),
            q25_activity_z=("TNFRSF11B_target_program_weighted_activity_z", lambda x: np.quantile(x, 0.25)),
            q75_activity_z=("TNFRSF11B_target_program_weighted_activity_z", lambda x: np.quantile(x, 0.75)),
        )
        .reset_index()
    )
    summary.to_csv(TABLES / "TNFRSF11B_target_program_weighted_activity_by_state_summary.csv", index=False)
    return out

def plot_activity_violin(activity: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(12.5, 5.3), constrained_layout=True)
    palette = {state: STATE_COLORS[state] for state in PREFERRED_ORDER}
    sns.violinplot(
        data=activity,
        x=FINAL_CLUSTER_KEY,
        y="TNFRSF11B_target_program_weighted_activity_z",
        hue=FINAL_CLUSTER_KEY,
        order=PREFERRED_ORDER,
        palette=palette,
        inner=None,
        linewidth=0.35,
        cut=0,
        density_norm="width",
        dodge=False,
        legend=False,
        ax=ax,
    )
    sns.boxplot(
        data=activity,
        x=FINAL_CLUSTER_KEY,
        y="TNFRSF11B_target_program_weighted_activity_z",
        order=PREFERRED_ORDER,
        width=0.16,
        showfliers=False,
        boxprops={"facecolor": "white", "edgecolor": "0.25", "linewidth": 0.65},
        medianprops={"color": "0.15", "linewidth": 1.0},
        whiskerprops={"color": "0.25", "linewidth": 0.55},
        capprops={"color": "0.25", "linewidth": 0.55},
        ax=ax,
    )
    ax.axhline(0, color="0.25", linestyle="--", linewidth=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("Target cNMF weighted activity (z-score)")
    ax.set_title("All healthy fibroblast states: TNFRSF11B+ target cNMF program activity")
    ax.tick_params(axis="x", rotation=45)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.savefig(FIGURES / "figure_all_healthy_TNFRSF11B_target_program_activity_violin_by_state.pdf")
    fig.savefig(FIGURES / "figure_all_healthy_TNFRSF11B_target_program_activity_violin_by_state.png", dpi=300)
    plt.close(fig)

def plot_target_top_genes(comp_top: pd.DataFrame) -> None:
    genes = comp_top.head(30).copy()
    genes["rank_label"] = genes["rank"].astype(int).astype(str) + ". " + genes["gene"].astype(str)
    genes = genes.sort_values("mean_spectrum_weight", ascending=True)
    sns.set_theme(style="whitegrid", context="paper")
    fig, ax = plt.subplots(figsize=(6.2, 7.2), constrained_layout=True)
    ax.barh(genes["rank_label"], genes["mean_spectrum_weight"], color="#39A65A", edgecolor="0.25", linewidth=0.35)
    ax.set_xlabel("Consensus spectrum weight")
    ax.set_ylabel("")
    ax.set_title("All healthy fibroblast NMF target program: top genes")
    fig.savefig(FIGURES / "figure_all_healthy_TNFRSF11B_target_program_top30_genes.pdf")
    fig.savefig(FIGURES / "figure_all_healthy_TNFRSF11B_target_program_top30_genes.png", dpi=300)
    plt.close(fig)

def write_readme(target: pd.Series, selected_go: pd.DataFrame) -> None:
    neg = selected_go.loc[selected_go["term_clean"].eq("Negative Regulation Of Canonical Wnt Signaling Pathway")].head(1)
    lines = [
        "# Healthy all-fibroblast TNFRSF11B recap",
        "",
        f"Input h5ad: `{H5AD}`.",
        "Subset: `disease == Normal` and `sampled_site_condition == healthy` from the non-pulp mesenchyme reference.",
        "All annotated fibroblast-like states in `celltype_state` were included. NMF used HVG=7500, K=24, 3 replicates, Frobenius/CD solver, and max 1000 cells per state for balanced representation.",
        "",
        f"Target component: `{target['config_name']}` C{int(target['consensus_cluster'])}, top usage state=`{target['top_usage_state']}`, "
        f"score={float(target['state_program_score']):.3f}, specificity ratio={float(target['usage_specificity_ratio']):.3f}, K support={target['k_values']}.",
    ]
    if not neg.empty:
        row = neg.iloc[0]
        lines.append(
            f"Negative canonical WNT: FDR={float(row['fdr']):.3e}, overlap={row['overlap_genes']}."
        )
    lines.extend(
        [
            "",
            "Figures:",
            "- `figure_all_healthy_TNFRSF11B_target_program_selected_GO_BP_dotplot.pdf`",
            "- `figure_all_healthy_TNFRSF11B_target_program_activity_violin_by_state.pdf`",
            "- `figure_all_healthy_TNFRSF11B_target_program_top30_genes.pdf`",
        ]
    )
    (OUT / "README_healthy_allfib_TNFRSF11B_recap.md").write_text("\n".join(lines) + "\n")

def main() -> None:
    ensure_dirs()
    configure_nmf()
    obs, genes, counts, log_norm = load_healthy_mesenchyme()
    best = run_nmf(obs, genes, counts, log_norm)
    target, comp_top, _, selected_go = summarize_target_program(best, genes)
    plot_go_dotplot(selected_go)
    activity = calculate_target_activity(obs, genes, log_norm, comp_top)
    plot_activity_violin(activity)
    plot_target_top_genes(comp_top)
    write_readme(target, selected_go)
    print(f"Done: {OUT}")

if __name__ == "__main__":
    main()
