#!/usr/bin/env python3

"""Find state-specific fibroblast markers and plot functional markers per state.

Marker ranking uses an exclusivity rule computed in sparse matrix form:
target mean / max(other-state mean), target expression fraction, and max
other-state expression fraction.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from collections import OrderedDict
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy import sparse

H5AD = Path(f"{HOCA_DATA}/h5ad/Lineage_h5ad_recomputed/Healthy_non_pulp_mesenchyme_fibroblast_umap.h5ad")
OUT_DIR = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "Figure3_fibroblast_panels/main_program"
)
TABLE_DIR = Path(
    f"{HOCA_DATA}/fibroblast_analysis/"
    "Figure3_fibroblast_panels/source_tables"
)

CLUSTER_KEY = "celltype_level4"

STATE_ORDER = [
    "TNFRSF11B+ fib",
    "ASIP+ fib",
    "Antigen-presenting fib",
    "WNT16+ fib",
    "Inflammatory fib",
    "PRSS35+ fib",
    "CXCL6+ fib",
    "CCL21+ FRC-like fib",
    "Stress-responsive fib",
    "Peri-epithelial fib",
    "Perineural fib",
    "Universal fib",
    "Perivascular fib",
]

DISPLAY_LABEL = {
    "Antigen-presenting fib": "Antigen-pres. fib",
    "Stress-responsive fib": "Stress-resp. fib",
    "Peri-epithelial fib": "Peri-epi fib",
    "CCL21+ FRC-like fib": "CCL21+ FRC-like fib",
}

MARKER_SELECTION = OrderedDict(
    {
        "TNFRSF11B+ fib": [
            "TNFRSF11B",
            "STC1",
            "STC2",
            "CDH13",
            "PAPPA",
            "CYP26B1",
        ],
        "ASIP+ fib": [
            "ASIP",
            "NCAM2",
            "LPAR4",
            "COL23A1",
            "RSPO4",
            "DKK2",
        ],
        "Antigen-presenting fib": [
            "CXCL11",
            "IDO1",
            "CXCL9",
            "CXCL10",
            "CIITA",
            "LGALS9",
        ],
        "WNT16+ fib": [
            "WNT16",
            "SHOX2",
            "ACAN",
            "ALX1",
            "ENPP3",
            "CYTL1",
        ],
        "Inflammatory fib": [
            "LIF",
            "IL6",
            "CXCL8",
            "PTGS2",
            "IL1RL2",
            "MIR155HG",
        ],
        "PRSS35+ fib": [
            "PRSS35",
            "COL10A1",
            "COL11A1",
            "CREB3L1",
            "ADAM12",
            "LOX",
        ],
        "CXCL6+ fib": [
            "CXCL6",
            "LBP",
            "IL24",
            "WFDC2",
            "TNFRSF6B",
            "CXCL13",
        ],
        "CCL21+ FRC-like fib": [
            "CCL21",
            "SPIB",
            "SPNS2",
            "DLL4",
            "ACKR1",
            "HPGD",
        ],
        "Stress-responsive fib": [
            "IGF2",
            "HHIP",
            "KAZALD1",
            "SLPI",
            "HSPB6",
            "HSPB8",
        ],
        "Peri-epithelial fib": [
            "GREM2",
            "NTRK3",
            "ENPP2",
            "COL4A5",
            "PAMR1",
            "CCBE1",
        ],
        "Perineural fib": [
            "NGFR",
            "GFRA2",
            "CDH19",
            "MCTP1",
            "NKAIN4",
            "SFRP5",
        ],
        "Universal fib": [
            "DPP4",
            "PROCR",
            "ADAMTS5",
            "PRG4",
            "CCN5",
            "PCOLCE2",
        ],
        "Perivascular fib": [
            "TBX15",
            "EMCN",
            "RELN",
            "ADAMTS12",
            "ADAMTSL3",
            "ARHGAP26",
        ],
    }
)

# Exclusivity thresholds. A marker's mean in its own state has to be at least
# FC_THRESHOLD times the highest mean in any other state.
FC_THRESHOLD = 1.0
MIN_EXPR_FRACTION = 0.10
MAX_EXPR_FRACTION_OTHER = 0.50
TOP_N = 40

DOT_CMAP = LinearSegmentedColormap.from_list(
    "markerPaleRedPurple", ["#FCF8F6", "#EBC8C4", "#C689A7", "#7B4EA3"]
)

def decode_values(values) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind in {"S", "O"}:
        return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr])
    return arr

def read_obs_col(obs_group: h5py.Group, col: str) -> np.ndarray:
    obj = obs_group[col]
    if isinstance(obj, h5py.Group) and {"codes", "categories"}.issubset(obj.keys()):
        codes = np.asarray(obj["codes"])
        cats = decode_values(obj["categories"])
        return np.array(["nan" if code < 0 else str(cats[int(code)]) for code in codes])
    if isinstance(obj, h5py.Dataset):
        return decode_values(obj)
    raise TypeError(f"Unsupported obs column encoding for {col}: {type(obj)}")

def read_var_names(var_group: h5py.Group) -> np.ndarray:
    if "_index" in var_group:
        return decode_values(var_group["_index"])
    raise KeyError("Could not find var/_index in h5ad.")

def read_csr(group: h5py.Group, shape: tuple[int, int]) -> sparse.csr_matrix:
    data = np.asarray(group["data"], dtype=np.float32)
    indices = np.asarray(group["indices"], dtype=np.int32)
    indptr = np.asarray(group["indptr"], dtype=np.int64)
    return sparse.csr_matrix((data, indices, indptr), shape=shape)

def load_h5ad_sparse() -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    with h5py.File(H5AD, "r") as h5:
        labels = read_obs_col(h5["obs"], CLUSTER_KEY).astype(str)
        labels = np.array(list(labels))
        genes = read_var_names(h5["var"]).astype(str)
        shape = (len(labels), len(genes))
        x = read_csr(h5["X"], shape)
    return x, labels, genes

def compute_group_stats(
    x: sparse.csr_matrix, labels: np.ndarray, groups: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    mean_rows = []
    frac_rows = []
    counts = []
    x_bool = x.copy()
    x_bool.data = np.ones_like(x_bool.data, dtype=np.float32)

    for group in groups:
        mask = labels == group
        n = int(mask.sum())
        counts.append(n)
        if n == 0:
            mean_rows.append(np.zeros(x.shape[1], dtype=np.float32))
            frac_rows.append(np.zeros(x.shape[1], dtype=np.float32))
            continue
        mean_rows.append(np.asarray(x[mask].sum(axis=0)).ravel().astype(np.float32) / n)
        frac_rows.append(np.asarray(x_bool[mask].sum(axis=0)).ravel().astype(np.float32) / n)

    return (
        pd.DataFrame(np.vstack(mean_rows), index=groups),
        pd.DataFrame(np.vstack(frac_rows), index=groups),
        pd.Series(counts, index=groups, name="n_cells"),
    )

def find_exclusive_markers_sparse(
    x: sparse.csr_matrix,
    labels: np.ndarray,
    genes: np.ndarray,
    groups: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    mean_expr, frac_expr, group_counts = compute_group_stats(x, labels, groups)
    mean_expr.columns = genes
    frac_expr.columns = genes

    rows = []
    for group in groups:
        tgt_mean = mean_expr.loc[group]
        tgt_frac = frac_expr.loc[group]
        other_groups = [g for g in groups if g != group]
        others_max_mean = mean_expr.loc[other_groups].max(axis=0)
        others_max_frac = frac_expr.loc[other_groups].max(axis=0)
        fold_change = tgt_mean / (others_max_mean + 1e-9)
        mask = (
            (fold_change >= FC_THRESHOLD)
            & (tgt_frac >= MIN_EXPR_FRACTION)
            & (others_max_frac <= MAX_EXPR_FRACTION_OTHER)
        )
        ranked = (
            pd.DataFrame(
                {
                    "state": group,
                    "gene": genes,
                    "exclusive_fc": fold_change.values,
                    "target_mean": tgt_mean.values,
                    "target_frac": tgt_frac.values,
                    "max_other_mean": others_max_mean.values,
                    "max_other_frac": others_max_frac.values,
                }
            )
            .loc[mask.values]
            .sort_values(["exclusive_fc", "target_frac", "target_mean"], ascending=[False, False, False])
            .head(TOP_N)
        )
        ranked.insert(1, "rank", np.arange(1, len(ranked) + 1))
        rows.append(ranked)
    top = pd.concat(rows, ignore_index=True)
    return top, mean_expr, frac_expr, group_counts

def plot_marker_dotplot(
    mean_expr: pd.DataFrame,
    frac_expr: pd.DataFrame,
    selected: pd.DataFrame,
    groups: list[str],
) -> None:
    genes = selected["gene"].tolist()
    mean = mean_expr.loc[groups, genes].copy()
    frac = frac_expr.loc[groups, genes].copy()
    rel = (mean - mean.min(axis=0)) / (mean.max(axis=0) - mean.min(axis=0) + 1e-9)

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 11.5,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
        }
    )

    fig_w = max(18, len(genes) * 0.315)
    fig_h = max(6.0, len(groups) * 0.36 + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    x_positions = np.arange(len(genes))
    y_positions = np.arange(len(groups))
    xs, ys, colors, sizes = [], [], [], []
    for yi, group in enumerate(groups):
        for xi, gene in enumerate(genes):
            xs.append(xi)
            ys.append(yi)
            colors.append(float(rel.loc[group, gene]))
            sizes.append(18 + 390 * np.sqrt(float(frac.loc[group, gene])))

    sc = ax.scatter(
        xs,
        ys,
        c=colors,
        s=sizes,
        cmap=DOT_CMAP,
        norm=Normalize(vmin=0, vmax=1),
        edgecolors="#2B2B2B",
        linewidths=0.30,
        alpha=0.97,
    )

    ax.set_xlim(-0.55, len(genes) - 0.45)
    ax.set_ylim(-0.55, len(groups) - 0.45)
    ax.invert_yaxis()
    ax.set_xticks(x_positions)
    ax.set_xticklabels(genes, rotation=45, ha="right", fontsize=10.6)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([DISPLAY_LABEL.get(g, g) for g in groups], fontsize=11.0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(axis="both", color="#D7D7D7", linewidth=0.38, alpha=0.55)
    ax.set_axisbelow(True)

    # Visual separators between marker blocks from different states.
    block_end = []
    pos = 0
    for state in selected["state"].drop_duplicates().tolist():
        n = int(selected["state"].eq(state).sum())
        pos += n
        block_end.append(pos - 0.5)
    for boundary in block_end[:-1]:
        ax.axvline(boundary, color="#C7C7C7", linewidth=0.75, alpha=0.85)

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.018, pad=0.012)
    cbar.set_label("Rel. mean expr.", fontsize=10.5)
    cbar.ax.tick_params(labelsize=9.6)

    for frac_value in [0.1, 0.25, 0.5]:
        ax.scatter(
            [],
            [],
            s=18 + 390 * np.sqrt(frac_value),
            c="#DFC8C2",
            edgecolors="#2B2B2B",
            linewidths=0.30,
            label=f"{int(frac_value * 100)}%",
        )
    leg = ax.legend(
        title="Cells expr.",
        loc="upper left",
        bbox_to_anchor=(1.045, 1.0),
        frameon=False,
        fontsize=9.5,
        title_fontsize=10.0,
        labelspacing=0.95,
    )
    ax.add_artist(leg)

    out = OUT_DIR / "allhealthy_fib_state_top6_functional_marker_dotplot"
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", bbox_extra_artists=(leg,), pad_inches=0.04, transparent=True)
    fig.savefig(out.with_suffix(".png"), dpi=600, bbox_inches="tight", bbox_extra_artists=(leg,), pad_inches=0.04, transparent=True)
    plt.close(fig)

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    x, labels, genes = load_h5ad_sparse()
    groups = [g for g in STATE_ORDER if np.any(labels == g)]

    top, mean_expr, frac_expr, group_counts = find_exclusive_markers_sparse(x, labels, genes, groups)
    top["state_display"] = top["state"].map(DISPLAY_LABEL).fillna(top["state"])
    top.to_csv(TABLE_DIR / "20_allhealthy_fib_state_exclusive_marker_top40_sparse.csv", index=False)
    group_counts.to_csv(TABLE_DIR / "20_allhealthy_fib_state_counts_used_for_exclusive_markers.csv")

    # Mean/fraction tables restricted to genes appearing in the top40 ranking.
    top_genes = list(dict.fromkeys(top["gene"].tolist()))
    mean_expr.loc[groups, top_genes].to_csv(TABLE_DIR / "20_allhealthy_fib_state_exclusive_top40_gene_mean_expression.csv")
    frac_expr.loc[groups, top_genes].to_csv(TABLE_DIR / "20_allhealthy_fib_state_exclusive_top40_gene_fraction_expression.csv")

    for group in groups:
        sub = top.loc[top["state"].eq(group), ["rank", "gene", "exclusive_fc", "target_frac", "max_other_frac"]].head(40)
        print(f"\n## {group} n={int(group_counts[group])}")
        print(sub.to_string(index=False, max_colwidth=20))

    metric_lookup = top.set_index(["state", "gene"])
    selected_rows = []
    for state, genes in MARKER_SELECTION.items():
        if state not in groups:
            continue
        for gene in genes:
            if (state, gene) not in metric_lookup.index:
                raise ValueError(f"Selected marker {gene} for {state} is not in that state's top{TOP_N} table.")
            row = metric_lookup.loc[(state, gene)].to_dict()
            selected_rows.append(
                {
                    "state": state,
                    "state_display": DISPLAY_LABEL.get(state, state),
                    "gene": gene,
                    "rank_in_exclusive_top40": int(row["rank"]),
                    "exclusive_fc": float(row["exclusive_fc"]),
                    "target_mean": float(row["target_mean"]),
                    "target_frac": float(row["target_frac"]),
                    "max_other_mean": float(row["max_other_mean"]),
                    "max_other_frac": float(row["max_other_frac"]),
                }
            )

    selected = pd.DataFrame(selected_rows)
    selected.to_csv(TABLE_DIR / "20c_allhealthy_fib_state_top6_functional_markers.csv", index=False)
    plot_marker_dotplot(mean_expr, frac_expr, selected, groups)

if __name__ == "__main__":
    main()
