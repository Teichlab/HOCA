"""Build the internal oral-reference benchmark tables and figures.

Reports the reference validation split, on which both the training checkpoint and the
per-class cap are chosen.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from oracle.filtering import filter_reference_obs
from oracle.h5ad_io import list_group_keys, read_obs_columns
from oracle.schema import get_schema

CAP_RE = re.compile(r"c4cap(\d+)")

SELECTED_CAP = 5000

def _read_level4_support(mode: str = "joint") -> pd.DataFrame:
    schema = get_schema(mode)
    h5ad = schema.default_reference
    columns = list(schema.label_columns.values())
    if schema.exclude_disease_level5 and "Disease_level5" in set(list_group_keys(h5ad, "obs")):
        columns.append("Disease_level5")
    obs = read_obs_columns(h5ad, columns)
    keep, _ = filter_reference_obs(obs, schema)
    label_col = schema.label_columns["level4"]
    counts = obs.loc[keep, label_col].astype(str).value_counts().rename_axis("label")
    out = counts.reset_index(name="reference_n_cells")
    return out

def _support_bin(n: int) -> str:
    if n <= 500:
        return "<=500"
    if n <= 1000:
        return "501-1000"
    if n <= 2500:
        return "1001-2500"
    if n <= 5000:
        return "2501-5000"
    return ">5000"

def _load_cap_per_class(cap_dir: Path, support: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for path in sorted(cap_dir.glob("artifacts/joint_c4cap*_supervised_l4_public_e3/best_per_class_metrics.tsv")):
        match = CAP_RE.search(path.as_posix())
        if not match:
            continue
        cap = int(match.group(1))
        df = pd.read_csv(path, sep="\t")
        df["cap_per_level4_class"] = cap
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    per_class = pd.concat(rows, ignore_index=True)
    per_class = per_class.merge(support, on="label", how="left")
    per_class["support_bin"] = per_class["reference_n_cells"].map(_support_bin)
    per_class["was_capped"] = per_class["reference_n_cells"] > per_class["cap_per_level4_class"]
    return per_class

def _summarize_cap_metrics(training: pd.DataFrame, per_class: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for cap, sub in per_class.groupby("cap_per_level4_class", observed=True):
        weighted_f1 = np.average(sub["f1"], weights=sub["validation_support"])
        rare_1000 = sub[sub["reference_n_cells"] <= 1000]
        rare_2500 = sub[sub["reference_n_cells"] <= 2500]
        common = sub[sub["reference_n_cells"] > 5000]
        rows.append(
            {
                "cap_per_level4_class": int(cap),
                "per_class_macro_f1": float(sub["f1"].mean()),
                "per_class_weighted_f1": float(weighted_f1),
                "rare_le_1000_macro_f1": float(rare_1000["f1"].mean()),
                "rare_le_2500_macro_f1": float(rare_2500["f1"].mean()),
                "common_gt_5000_macro_f1": float(common["f1"].mean()),
                "n_capped_classes": int(sub["was_capped"].sum()),
                "n_uncapped_classes": int((~sub["was_capped"]).sum()),
            }
        )
    cap_summary = pd.DataFrame(rows)
    merged = training.merge(cap_summary, on="cap_per_level4_class", how="left")
    merged = merged.sort_values("cap_per_level4_class")
    merged["delta_macro_f1_from_previous_cap"] = merged["best_reference_macro_f1"].diff()
    merged["delta_cells_from_previous_cap"] = merged["n_selected_cells"].diff()
    merged["macro_f1_gain_per_100k_cells"] = (
        merged["delta_macro_f1_from_previous_cap"]
        / merged["delta_cells_from_previous_cap"]
        * 100000
    )

    bin_rows = []
    for (cap, bin_name), sub in per_class.groupby(["cap_per_level4_class", "support_bin"], observed=True):
        bin_rows.append(
            {
                "cap_per_level4_class": int(cap),
                "support_bin": bin_name,
                "n_classes": int(sub.shape[0]),
                "macro_f1": float(sub["f1"].mean()),
                "median_f1": float(sub["f1"].median()),
                "median_reference_n_cells": float(sub["reference_n_cells"].median()),
            }
        )
    bin_summary = pd.DataFrame(bin_rows)
    return merged, bin_summary

def _write_tables(
    *,
    outdir: Path,
    cap_metrics: pd.DataFrame,
    bin_metrics: pd.DataFrame,
    per_class: pd.DataFrame,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    cap_metrics.to_csv(outdir / "internal_cap_reference_metrics.tsv", sep="\t", index=False)
    bin_metrics.to_csv(outdir / "internal_rare_bin_metrics.tsv", sep="\t", index=False)
    per_class.to_csv(outdir / "internal_per_class_cap_metrics.tsv", sep="\t", index=False)

def _plot(
    *,
    outdir: Path,
    cap_metrics: pd.DataFrame,
    per_class: pd.DataFrame,
) -> None:
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
        }
    )
    sns.set_theme(style="whitegrid", context="paper")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.2), constrained_layout=True)

    ax = axes[0, 0]
    sns.lineplot(
        data=cap_metrics,
        x="cap_per_level4_class",
        y="best_reference_macro_f1",
        marker="o",
        color="#4b6fa9",
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Training cap per level4 class")
    ax.set_ylabel("Validation macro-F1 (best epoch)")
    ax.set_title("A. Internal cap tuning", loc="left")

    ax = axes[0, 1]
    rare_plot = cap_metrics.melt(
        id_vars=["cap_per_level4_class"],
        value_vars=[
            "rare_le_1000_macro_f1",
            "rare_le_2500_macro_f1",
            "common_gt_5000_macro_f1",
        ],
        var_name="class_group",
        value_name="macro_f1",
    )
    rare_plot["class_group"] = rare_plot["class_group"].replace(
        {
            "rare_le_1000_macro_f1": "rare <=1000",
            "rare_le_2500_macro_f1": "rare <=2500",
            "common_gt_5000_macro_f1": "common >5000",
        }
    )
    sns.lineplot(
        data=rare_plot,
        x="cap_per_level4_class",
        y="macro_f1",
        hue="class_group",
        marker="o",
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Training cap per level4 class")
    ax.set_ylabel("Level4 macro-F1")
    ax.set_title("B. Level4 macro-F1 by class support", loc="left")
    ax.legend(title="", frameon=False)

    ax = axes[1, 0]
    selected = per_class[per_class["cap_per_level4_class"].eq(SELECTED_CAP)].copy()
    sns.scatterplot(
        data=selected,
        x="reference_n_cells",
        y="f1",
        hue="support_bin",
        s=18,
        linewidth=0,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Reference cells per level4 class")
    ax.set_ylabel(f"Validation F1 at cap{SELECTED_CAP}")
    ax.set_title("C. Per-class performance at selected cap", loc="left")
    ax.legend(title="", frameon=False, loc="lower right")

    ax = axes[1, 1]
    sns.lineplot(
        data=cap_metrics,
        x="n_selected_cells",
        y="best_reference_macro_f1",
        marker="o",
        color="#8f6ea8",
        ax=ax,
    )
    for _, row in cap_metrics.iterrows():
        ax.text(
            row["n_selected_cells"],
            row["best_reference_macro_f1"] + 0.004,
            str(int(row["cap_per_level4_class"])),
            ha="center",
            fontsize=6,
        )
    ax.set_xlabel("Selected reference cells")
    ax.set_ylabel("Validation macro-F1 (best epoch)")
    ax.set_title("D. Cost-performance trade-off", loc="left")

    for ax in axes.ravel():
        ax.grid(True, axis="y", alpha=0.35)
        ax.grid(False, axis="x")
    fig.savefig(figdir / "internal_reference_benchmark_main.png")
    fig.savefig(figdir / "internal_reference_benchmark_main.pdf")
    plt.close(fig)

    top = selected.sort_values("f1").head(30).copy()
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    sns.barplot(data=top, x="f1", y="label", hue="support_bin", dodge=False, ax=ax)
    ax.set_xlabel(f"Validation F1 at cap{SELECTED_CAP}")
    ax.set_ylabel("")
    ax.set_title(f"Lowest-F1 level4 classes at cap{SELECTED_CAP}", loc="left")
    ax.legend(title="", frameon=False, loc="lower right")
    fig.savefig(figdir / f"internal_cap{SELECTED_CAP}_lowest_f1_classes.pdf")
    fig.savefig(figdir / f"internal_cap{SELECTED_CAP}_lowest_f1_classes.png")
    plt.close(fig)

def _write_summary(outdir: Path, cap_metrics: pd.DataFrame, per_class: pd.DataFrame) -> None:
    selected_row = cap_metrics[cap_metrics["cap_per_level4_class"].eq(SELECTED_CAP)].iloc[0]
    low = per_class[per_class["cap_per_level4_class"].eq(SELECTED_CAP)].sort_values("f1").head(10)
    lines = [
        "# Internal oral reference benchmark",
        "",
        "Both the training checkpoint and the per-class cap are chosen on the oral reference validation split; the figures below report that split.",
        "",
        "## Key results",
        "",
        *[
            f"- cap{int(r['cap_per_level4_class'])}: macro-F1 "
            f"{r['best_reference_macro_f1']:.4f}; selected cells "
            f"{int(r['n_selected_cells']):,}."
            for _, r in cap_metrics.sort_values("cap_per_level4_class").iterrows()
        ],
        "",
        "## Selected model",
        "",
        f"- cap{SELECTED_CAP} "
        f"(validation macro-F1 {selected_row['best_reference_macro_f1']:.4f}, "
        f"{int(selected_row['n_selected_cells']):,} selected cells), taken as the "
        "cost-performance operating point in panel D.",
        "",
        f"## Lowest-F1 level4 classes at cap{SELECTED_CAP}",
        "",
        "| label | reference cells | validation support | F1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in low.iterrows():
        lines.append(
            f"| {row['label']} | {int(row['reference_n_cells']):,} | "
            f"{int(row['validation_support'])} | {row['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- Main figure: `{outdir / 'figures' / 'internal_reference_benchmark_main.pdf'}`",
            f"- Lowest-F1 figure: `{outdir / 'figures' / f'internal_cap{SELECTED_CAP}_lowest_f1_classes.pdf'}`",
            f"- Cap metrics: `{outdir / 'internal_cap_reference_metrics.tsv'}`",
            f"- Per-class metrics: `{outdir / 'internal_per_class_cap_metrics.tsv'}`",
            f"- Rare-bin metrics: `{outdir / 'internal_rare_bin_metrics.tsv'}`",
        ]
    )
    (outdir / "internal_reference_benchmark_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap-gradient-dir", default="reports/oral_scgpt_cap_gradient")
    parser.add_argument("--outdir", default="reports/internal_reference_benchmark")
    args = parser.parse_args()

    cap_dir = Path(args.cap_gradient_dir)
    outdir = Path(args.outdir)
    training = pd.read_csv(cap_dir / "reference_training_scale_metrics.tsv", sep="\t")
    support = _read_level4_support("joint")
    per_class = _load_cap_per_class(cap_dir, support)
    cap_metrics, bin_metrics = _summarize_cap_metrics(training, per_class)
    _write_tables(
        outdir=outdir,
        cap_metrics=cap_metrics,
        bin_metrics=bin_metrics,
        per_class=per_class,
    )
    _plot(
        outdir=outdir,
        cap_metrics=cap_metrics,
        per_class=per_class,
    )
    _write_summary(outdir, cap_metrics, per_class)
    metadata = {
        "uses_external_query_data": False,
        "cap_gradient_dir": str(cap_dir),
        "n_caps": int(cap_metrics.shape[0]),
        "n_level4_classes": int(per_class["label"].nunique()),
        "selected_cap": SELECTED_CAP,
    }
    (outdir / "internal_reference_benchmark_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(outdir)

if __name__ == "__main__":
    main()
