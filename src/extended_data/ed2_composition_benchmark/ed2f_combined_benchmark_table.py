#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

import argparse
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar

DEFAULT_ROOT = Path(f"{HOCA_DATA}/Fig1/niche/integration/3_benchmarking_hvg2500")
METRIC_TYPE_ROW = "Metric Type"
AGGREGATE_GROUP = "Aggregate score"

BIO_RENAME = {
    "MoranI: Arterial endothelial cell": "Arterial\nEC",
    "MoranI: Lymphatic endothelial cells": "Lymphatic\nEC",
    "MoranI: Mast cell": "Mast\ncell",
    "MoranI: Monocytes/Macrophages": "Mono/\nMacro",
    "MoranI: Mural cells": "Mural\ncells",
    "MoranI: Treg": "Treg",
    "MoranI: Venous endothelial cells": "Venous\nEC",
}

METHOD_RENAME = {
    "pca": "Unintegrated",
    "scvi": "scVI",
    "scanvi": "scANVI",
    "scvi_layer2": "scVI layer2",
    "scalex": "SCALEX",
    "scanorama": "Scanorama",
    "harmony": "Harmony",
    "bbknn": "BBKNN",
    "combat": "ComBat",
    "liger": "LIGER",
}

def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a scib-style table with the weighted final score."
    )
    parser.add_argument(
        "--batch-metrics",
        default=str(DEFAULT_ROOT / "batch_correction_metrics" / "scib_batch_correction_metrics.csv"),
    )
    parser.add_argument(
        "--morani-metrics",
        default=str(DEFAULT_ROOT / "morani_bioconversion_metrics" / "all_MoranI.csv"),
    )
    parser.add_argument(
        "--subcluster-metrics",
        default=str(DEFAULT_ROOT / "morani_bioconversion_metrics" / "subcluster_quality_metrics.csv"),
    )
    parser.add_argument(
        "--outdir",
        default=str(DEFAULT_ROOT / "combined_metrics_visualization"),
    )
    parser.add_argument("--prefix", default="integration_benchmark_combined_table")
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()

def setup_style():
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "savefig.dpi": 300,
        }
    )

def read_batch_metrics(path):
    df = pd.read_csv(path, index_col=0)
    df = df.drop(index=METRIC_TYPE_ROW, errors="ignore")
    df = df.apply(pd.to_numeric, errors="coerce")
    if "Batch correction" not in df.columns and "Batch correction" in df.index:
        df = df.T
    df.index = df.index.astype(str)
    return df

def read_morani_metrics(path):
    df = pd.read_csv(path)
    df["gene_set"] = (
        df["metric_names"]
        .astype(str)
        .str.replace("M's I genes_m:", "", regex=False)
    )
    bio = df.pivot_table(
        index="method",
        columns="gene_set",
        values="MoransI_scores",
        aggfunc="mean",
    )
    bio.columns = [f"MoranI: {c}" for c in bio.columns]
    bio = bio.apply(pd.to_numeric, errors="coerce")
    bio["Bio conservation"] = bio.mean(axis=1, skipna=True)
    bio.index = bio.index.astype(str)
    return bio

def read_subcluster_metrics(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "method" not in df:
        return pd.DataFrame()
    df = df.set_index("method")
    out = pd.DataFrame(index=df.index.astype(str))
    col_map = {
        "cross_sample_detected_subcluster_fraction": "Cross-sample\ndetected",
        "marker_supported_subcluster_fraction": "Marker-supported\nsubclusters",
    }
    for source, target in col_map.items():
        if source in df:
            out[target] = pd.to_numeric(df[source], errors="coerce")
    return out

def build_scib_style_table(batch_df, bio_df, subcluster_df=None):
    combined = batch_df.join(bio_df, how="inner")
    if subcluster_df is not None and not subcluster_df.empty:
        combined = combined.join(subcluster_df, how="left")
        extra_bio = [c for c in ["Cross-sample\ndetected", "Marker-supported\nsubclusters"] if c in combined]
        combined["Bio conservation"] = combined[["Bio conservation"] + extra_bio].mean(axis=1, skipna=True)
    missing = [c for c in ["Graph connectivity", "Silhouette batch", "iLISI", "KBET"] if c not in combined.columns]
    if missing:
        raise ValueError(f"Missing columns needed for the final score: {missing}")

    combined["Bio conservation score"] = combined["Bio conservation"]
    combined["Batch correction score"] = combined[
        ["Graph connectivity", "Silhouette batch", "iLISI", "KBET"]
    ].mean(axis=1, skipna=True)
    combined["Overall score"] = (
        0.6 * combined["Bio conservation score"]
        + 0.4 * combined["Batch correction score"]
    )

    bio_cols = [c for c in BIO_RENAME if c in combined.columns]
    bio_cols += [c for c in ["Cross-sample\ndetected", "Marker-supported\nsubclusters"] if c in combined.columns]
    batch_cols = [c for c in ["Graph connectivity", "Silhouette batch", "iLISI", "KBET", "PCR comparison"] if c in combined.columns]
    aggregate_cols = [
        c
        for c in [
            "Bio conservation score",
            "Batch correction score",
            "Overall score",
        ]
        if c in combined.columns
    ]
    ordered_cols = bio_cols + batch_cols + aggregate_cols

    plot_df = combined.loc[:, ordered_cols].copy()
    rename = {
        **BIO_RENAME,
        "Silhouette batch": "Silhouette\nbatch",
        "Graph connectivity": "Graph\nconnectivity",
        "PCR comparison": "PCR\ncomparison",
        "Bio conservation score": "Bio\nconservation",
        "Batch correction score": "Batch\ncorrection",
        "Overall score": "Overall",
    }
    plot_df = plot_df.rename(columns=rename)
    plot_df = plot_df.sort_values("Overall", ascending=False)
    plot_df.index = [METHOD_RENAME.get(i, i) for i in plot_df.index]

    metric_types = {}
    for col in bio_cols:
        metric_types[rename.get(col, col)] = "Bio conservation"
    for col in batch_cols:
        metric_types[rename.get(col, col)] = "Diagnostics"
    for col in aggregate_cols:
        metric_types[rename.get(col, col)] = AGGREGATE_GROUP

    table_df = plot_df.copy()
    table_df.loc[METRIC_TYPE_ROW] = [metric_types[c] for c in table_df.columns]
    return table_df

def plot_results_table(table_df, outdir, prefix, show=False):
    setup_style()
    outdir.mkdir(parents=True, exist_ok=True)

    plot_df = table_df.drop(METRIC_TYPE_ROW, axis=0).astype(float)
    plot_df["Method"] = plot_df.index
    metric_types = table_df.loc[METRIC_TYPE_ROW]

    score_cols = [c for c in table_df.columns if metric_types[c] == AGGREGATE_GROUP]
    circle_cols = [c for c in table_df.columns if metric_types[c] != AGGREGATE_GROUP]

    cmap_fn = lambda col_data: normed_cmap(col_data.fillna(0), cmap=mpl.cm.PRGn, num_stds=2.5)
    column_definitions = [
        ColumnDefinition("Method", width=1.55, textprops={"ha": "left", "weight": "bold"}),
    ]
    column_definitions += [
        ColumnDefinition(
            col,
            title=col,
            width=0.78 if len(col) <= 6 else 0.92,
            textprops={
                "ha": "center",
                "bbox": {"boxstyle": "circle", "pad": 0.26},
            },
            cmap=cmap_fn(plot_df[col]),
            group=metric_types[col],
            formatter="{:.2f}",
        )
        for col in circle_cols
    ]
    column_definitions += [
        ColumnDefinition(
            col,
            title=col,
            width=0.92,
            plot_fn=bar,
            plot_kw={
                "cmap": mpl.cm.YlGnBu,
                "plot_bg_bar": False,
                "annotate": True,
                "height": 0.88,
                "formatter": "{:.2f}",
            },
            group=metric_types[col],
            border="left" if i == 0 else None,
        )
        for i, col in enumerate(score_cols)
    ]

    plot_df = plot_df.fillna(0)
    fig_w = max(9.0, 1.05 * len(table_df.columns) + 1.7)
    fig_h = max(3.0, 1.25 + 0.36 * len(plot_df))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    Table(
        plot_df,
        cell_kw={"linewidth": 0, "edgecolor": "black"},
        column_definitions=column_definitions,
        ax=ax,
        row_dividers=True,
        footer_divider=True,
        textprops={"fontsize": 8, "ha": "center"},
        row_divider_kw={"linewidth": 0.85, "linestyle": (0, (1, 5))},
        col_label_divider_kw={"linewidth": 0.9, "linestyle": "-"},
        column_border_kw={"linewidth": 0.9, "linestyle": "-"},
        index_col="Method",
    ).autoset_fontcolors(colnames=plot_df.columns)

    fig.savefig(outdir / f"{prefix}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(outdir / f"{prefix}.png", bbox_inches="tight", dpi=300)
    fig.savefig(outdir / f"{prefix}.svg", bbox_inches="tight", dpi=300)
    plt.close(fig)

def main():
    args = parse_args()
    outdir = Path(args.outdir)
    batch_df = read_batch_metrics(args.batch_metrics)
    bio_df = read_morani_metrics(args.morani_metrics)
    subcluster_df = read_subcluster_metrics(args.subcluster_metrics)
    table_df = build_scib_style_table(batch_df, bio_df, subcluster_df)
    outdir.mkdir(parents=True, exist_ok=True)
    table_df.to_csv(outdir / f"{args.prefix}_table_values.csv")
    plot_results_table(table_df, outdir, args.prefix, show=args.show)
    print(f"Wrote scib-style combined benchmark table to {outdir}")

if __name__ == "__main__":
    main()
