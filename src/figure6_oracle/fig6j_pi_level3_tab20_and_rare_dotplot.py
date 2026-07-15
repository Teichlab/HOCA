"""Draw PI level3 prediction UMAP and focused rare-marker dotplots for Figure 6."""

from __future__ import annotations

import os
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib import colormaps
from matplotlib import patheffects
from scipy import sparse

HOCA_DATA = os.environ.get("HOCA_DATA", "data")
BASE = Path(f"{HOCA_DATA}/scGPT")

PI_H5AD = BASE / "PI_annotated_with_oracle_predictions.h5ad"
OUTDIR = BASE / "reports/Figure6"

LEVEL3_COL = "oral_scgpt_pred_level3"
LEVEL4_COL = "oral_scgpt_pred_level4"
KEEP_LABELS = ["Lymphatic endo"]

LYMPHATIC_MARKERS = ["PROX1", "LYVE1", "PDPN", "CCL21", "FLT4"]
OSTEOCLAST_MARKERS = ["ACP5", "CTSK", "MMP9", "TNFRSF11A", "OCSTAMP", "DCSTAMP"]

def setup() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
        }
    )

def tab20_palette(labels: list[str]) -> dict[str, str]:
    base = list(colormaps["tab20"].colors)
    out: dict[str, str] = {}
    for i, label in enumerate(labels):
        color = base[i % len(base)]
        out[label] = "#{:02x}{:02x}{:02x}".format(
            int(255 * color[0]),
            int(255 * color[1]),
            int(255 * color[2]),
        )
    return out

def label_positions(coords: np.ndarray, labels: pd.Series, selected: list[str]) -> pd.DataFrame:
    data = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "label": labels.to_numpy()})
    rows = []
    for label in selected:
        sub = data[data["label"].eq(label)]
        if sub.empty:
            continue
        rows.append(
            {
                "label": label,
                "x": float(np.median(sub["x"])),
                "y": float(np.median(sub["y"])),
                "n_cells": int(sub.shape[0]),
            }
        )
    return pd.DataFrame(rows)

def small_repel(pos: pd.DataFrame, coords: np.ndarray) -> pd.DataFrame:
    if pos.empty:
        return pos
    out = pos.copy()
    x_span = float(np.ptp(coords[:, 0])) or 1.0
    y_span = float(np.ptp(coords[:, 1])) or 1.0
    min_dx = 0.040 * x_span
    min_dy = 0.030 * y_span
    max_shift = 0.075 * y_span
    placed: list[tuple[float, float]] = []
    for idx in out.sort_values("n_cells", ascending=False).index:
        x = float(out.at[idx, "x"])
        y0 = float(out.at[idx, "y"])
        y = y0
        direction = 1.0
        step = 0
        while any(abs(x - px) < min_dx and abs(y - py) < min_dy for px, py in placed):
            step += 1
            y = y0 + direction * min_dy * step
            direction *= -1.0
            if abs(y - y0) > max_shift:
                break
        out.at[idx, "y"] = y
        placed.append((x, y))
    return out

def draw_level3_umap(adata: ad.AnnData) -> None:
    coords = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    labels = adata.obs[LEVEL3_COL].astype("string").fillna("NA").astype(str)
    counts = labels.value_counts()
    categories = counts.index.tolist()
    colors = tab20_palette(categories)

    selected = [label for label in categories if int(counts[label]) >= 20]
    for label in KEEP_LABELS:
        if label in set(labels) and label not in selected:
            selected.append(label)

    fig, ax = plt.subplots(figsize=(9.0, 9.0), constrained_layout=True)
    for category in categories:
        mask = labels.eq(category).to_numpy()
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=2.2,
            c=colors[category],
            alpha=0.86,
            linewidths=0,
            rasterized=True,
        )

    pos = small_repel(label_positions(coords, labels, selected), coords)
    outline = [patheffects.withStroke(linewidth=3.0, foreground="white")]
    for _, row in pos.iterrows():
        ax.text(
            row["x"],
            row["y"],
            str(row["label"]),
            fontsize=9.5,
            ha="center",
            va="center",
            color="black",
            path_effects=outline,
            zorder=5,
        )

    ax.set_title("PI ORACLE level3 prediction", fontsize=14, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    out_prefix = OUTDIR / "Figure6_F_PI_level3_keep_lymphatic"
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".png"), dpi=450, bbox_inches="tight")
    plt.close(fig)

    summary = counts.rename_axis(LEVEL3_COL).reset_index(name="n_cells")
    summary["label_displayed"] = summary[LEVEL3_COL].astype(str).isin(selected)
    summary.to_csv(out_prefix.with_name(out_prefix.name + "_counts.tsv"), sep="\t", index=False)

def draw_level4_rare_highlight_umap(adata: ad.AnnData) -> None:
    coords = np.asarray(adata.obsm["X_umap"], dtype=np.float32)
    level4 = adata.obs[LEVEL4_COL].astype("string").fillna("Other").astype(str)
    groups = pd.Series("Other", index=adata.obs_names)
    groups[level4.eq("Lymphatic endo")] = "Lymphatic endo"
    groups[level4.eq("Osteoclast")] = "Osteoclast"
    categories = ["Other", "Lymphatic endo", "Osteoclast"]
    colors = {
        "Other": "#cfcfcf",
        "Lymphatic endo": "#1f77b4",
        "Osteoclast": "#d95f02",
    }

    fig, ax = plt.subplots(figsize=(9.0, 9.0), constrained_layout=True)
    for category in categories:
        mask = groups.eq(category).to_numpy()
        if not mask.any():
            continue
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=2.0 if category == "Other" else 7.5,
            c=colors[category],
            alpha=0.30 if category == "Other" else 0.96,
            linewidths=0,
            rasterized=True,
            zorder=1 if category == "Other" else 3,
        )

    outline = [patheffects.withStroke(linewidth=3.0, foreground="white")]
    anchors = label_positions(coords, groups, ["Lymphatic endo", "Osteoclast"])
    anchors = anchors.set_index("label")
    text_specs = {
        "Lymphatic endo": {"dx": -0.70, "dy": 1.35, "ha": "right", "va": "center"},
        "Osteoclast": {"dx": -0.72, "dy": -0.88, "ha": "right", "va": "center"},
    }
    for label, spec in text_specs.items():
        if label not in anchors.index:
            continue
        anchor_x = float(anchors.at[label, "x"])
        anchor_y = float(anchors.at[label, "y"])
        text_x = anchor_x + float(spec["dx"])
        text_y = anchor_y + float(spec["dy"])
        ax.plot(
            [text_x, anchor_x],
            [text_y, anchor_y],
            color="#555555",
            linewidth=0.45,
            alpha=0.65,
            zorder=4,
        )
        ax.text(
            text_x,
            text_y,
            label,
            fontsize=20.0,
            ha=str(spec["ha"]),
            va=str(spec["va"]),
            color="black",
            path_effects=outline,
            zorder=5,
        )

    ax.set_title("PI ORACLE level4 prediction", fontsize=14, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    out_prefix = OUTDIR / "Figure6_F_PI_level4_lymphatic_osteoclast_highlight"
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".png"), dpi=450, bbox_inches="tight")
    plt.close(fig)

    counts = groups.value_counts().reindex(categories).fillna(0).astype(int)
    counts.rename_axis("level4_highlight_group").reset_index(name="n_cells").to_csv(
        out_prefix.with_name(out_prefix.name + "_counts.tsv"),
        sep="\t",
        index=False,
    )

def present_markers(adata: ad.AnnData) -> dict[str, list[str]]:
    lookup = {str(g).upper(): str(g) for g in adata.var_names}
    marker_sets = {
        "Lymphatic endo": LYMPHATIC_MARKERS,
        "Osteoclast": OSTEOCLAST_MARKERS,
    }
    out = {}
    for group, genes in marker_sets.items():
        present = [lookup[g.upper()] for g in genes if g.upper() in lookup]
        if present:
            out[group] = present
    return out

def maybe_lognormalize(adata: ad.AnnData) -> ad.AnnData:
    out = adata.copy()
    x = out.X
    max_value = float(x.max())
    if max_value > 50:
        sc.pp.normalize_total(out, target_sum=10000)
        sc.pp.log1p(out)
    return out

def draw_rare_marker_dotplot(adata: ad.AnnData) -> None:
    marker_sets = present_markers(adata)
    genes = list(dict.fromkeys(g for values in marker_sets.values() for g in values))
    if not genes:
        raise ValueError("None of the requested rare-cell markers were present")

    rare_group_key = "figure6_pi_level4_rare_group"
    l4 = adata.obs[LEVEL4_COL].astype("string").fillna("Other").astype(str)
    rare_group = pd.Series("Other", index=adata.obs_names)
    rare_group[l4.eq("Lymphatic endo")] = "Lymphatic endo"
    rare_group[l4.eq("Osteoclast")] = "Osteoclast"

    group_order = ["Lymphatic endo", "Osteoclast", "Other"]
    norm_adata = maybe_lognormalize(adata)
    plot_adata = norm_adata[:, genes].copy()
    plot_adata.obs[rare_group_key] = pd.Categorical(
        rare_group.loc[plot_adata.obs_names].astype(str),
        categories=group_order,
        ordered=True,
    )

    with plt.rc_context(
        {
            "figure.figsize": (8.2, 3.9),
            "figure.dpi": 170,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    ):
        dp = sc.pl.dotplot(
            plot_adata,
            var_names=marker_sets,
            groupby=rare_group_key,
            standard_scale="var",
            dendrogram=False,
            show=False,
            color_map="viridis",
            var_group_rotation=0,
        )
        fig = dp["mainplot_ax"].figure if isinstance(dp, dict) else plt.gcf()
        out_prefix = OUTDIR / "Figure6_G_PI_level4_osteoclast_lymphatic_other_marker_dotplot"
        fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(out_prefix.with_suffix(".png"), dpi=450, bbox_inches="tight")
        plt.close(fig)

    values = []
    for group in group_order:
        sub = plot_adata[plot_adata.obs[rare_group_key].astype(str).eq(group), :]
        x = sub.X
        for gene in genes:
            j = list(plot_adata.var_names).index(gene)
            col = x[:, j]
            if sparse.issparse(col):
                arr = np.asarray(col.toarray()).ravel()
            else:
                arr = np.asarray(col).ravel()
            values.append(
                {
                    rare_group_key: group,
                    "gene": gene,
                    "mean_expression": float(np.mean(arr)) if arr.size else np.nan,
                    "fraction_expressing": float(np.mean(arr > 0)) if arr.size else np.nan,
                    "n_cells": int(sub.n_obs),
                }
            )
    pd.DataFrame(values).to_csv(
        OUTDIR / "Figure6_G_PI_level4_osteoclast_lymphatic_other_marker_dotplot_values.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(
        [
            {"marker_program": program, "gene": gene}
            for program, gene_list in marker_sets.items()
            for gene in gene_list
        ]
    ).to_csv(
        OUTDIR / "Figure6_G_PI_level4_osteoclast_lymphatic_marker_dotplot_genes.tsv",
        sep="\t",
        index=False,
    )

def main() -> None:
    setup()
    adata = ad.read_h5ad(PI_H5AD)
    draw_level3_umap(adata)
    draw_level4_rare_highlight_umap(adata)
    draw_rare_marker_dotplot(adata)
    print(OUTDIR / "Figure6_F_PI_level3_keep_lymphatic.pdf")
    print(OUTDIR / "Figure6_F_PI_level4_lymphatic_osteoclast_highlight.pdf")
    print(OUTDIR / "Figure6_G_PI_level4_osteoclast_lymphatic_other_marker_dotplot.pdf")

if __name__ == "__main__":
    main()
