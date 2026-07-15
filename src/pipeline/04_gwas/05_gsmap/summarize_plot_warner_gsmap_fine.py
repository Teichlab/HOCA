#!/usr/bin/env python3

"""Summarize and plot Warner salivary gland gsMap fine-annotation results."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path(
    f"{HOCA_DATA}/scDRS/analyses/"
    "gsmap_warner_salivary_dfss"
)
MANIFEST = BASE / "inputs/spatial_manifest/warner_gsmap_manifest.ready.tsv"
QUICK = BASE / "results/quick_mode"
SUMMARY = BASE / "results/summary"
FIG = BASE / "results/figures"
LEVEL = sys.argv[1] if len(sys.argv) > 1 else "fine"
if LEVEL not in {"fine", "coarse"}:
    raise SystemExit("Usage: summarize_plot_warner_gsmap_fine.py [fine|coarse]")
TRAITS = ["glide_dfss_eur"]
TRAIT_LABEL = {
    "glide_dfss_eur": "DFSS",
}

def neglog10(p: pd.Series) -> pd.Series:
    p = pd.to_numeric(p, errors="coerce").clip(lower=1e-300)
    return -np.log10(p)

def acat(pvals: np.ndarray) -> float:
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return np.nan
    p = np.clip(p, 1e-300, 1.0 - 1e-16)
    stat = np.mean(np.tan((0.5 - p) * np.pi))
    return float(0.5 - np.arctan(stat) / np.pi)

def bh_fdr(p: pd.Series) -> pd.Series:
    p = pd.to_numeric(p, errors="coerce")
    out = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if valid.empty:
        return out
    order = valid.sort_values().index
    ranks = np.arange(1, len(order) + 1)
    vals = valid.loc[order].to_numpy() * len(order) / ranks
    vals = np.minimum.accumulate(vals[::-1])[::-1]
    out.loc[order] = np.minimum(vals, 1.0)
    return out

def load_cauchy_results(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, m in manifest.iterrows():
        sample = m["sample_name"]
        for trait in TRAITS:
            path = (
                QUICK
                / sample
                / LEVEL
                / trait
                / sample
                / "cauchy_combination"
                / f"{sample}_{trait}.Cauchy.csv.gz"
            )
            if not path.exists():
                continue
            dt = pd.read_csv(path)
            for col in ["p_cauchy", "p_median"]:
                if col not in dt.columns:
                    raise ValueError(f"{path} missing expected column {col}")
            dt["sample_name"] = sample
            dt["trait"] = trait
            dt["trait_label"] = TRAIT_LABEL[trait]
            dt["block"] = m["block"]
            dt["disease"] = m["disease"]
            dt["donor_id"] = m["donor_id"]
            dt["n_obs_processed"] = m["n_obs_processed"]
            rows.append(dt)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["neglog10_p_cauchy"] = neglog10(out["p_cauchy"])
    out["neglog10_p_median"] = neglog10(out["p_median"])
    out["fdr_cauchy"] = bh_fdr(out["p_cauchy"])
    out["neglog10_fdr_cauchy"] = neglog10(out["fdr_cauchy"])
    return out

def load_skips(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    meta = manifest.set_index("sample_name")
    for path in QUICK.glob(f"*/{LEVEL}/*/*.SKIPPED.txt"):
        rec: dict[str, str] = {"path": str(path)}
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                rec[k] = v
        sample = rec.get("sample_name")
        if sample in meta.index:
            rec["block"] = str(meta.loc[sample, "block"])
            rec["disease"] = str(meta.loc[sample, "disease"])
            rec["donor_id"] = str(meta.loc[sample, "donor_id"])
        rows.append(rec)
    return pd.DataFrame(rows)

def summarize_annotations(dt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (trait, annotation), g in dt.groupby(["trait", "annotation"], sort=False):
        best = g.sort_values("fdr_cauchy").iloc[0]
        rows.append(
            {
                "trait": trait,
                "trait_label": TRAIT_LABEL[trait],
                "annotation": annotation,
                "n_blocks": g["sample_name"].nunique(),
                "p_cauchy_combined": acat(g["p_cauchy"].to_numpy()),
                "min_p_cauchy": g["p_cauchy"].min(),
                "min_fdr_cauchy": g["fdr_cauchy"].min(),
                "max_neglog10_fdr_cauchy": g["neglog10_fdr_cauchy"].max(),
                "mean_neglog10_fdr_cauchy": g["neglog10_fdr_cauchy"].mean(),
                "median_neglog10_fdr_cauchy": g["neglog10_fdr_cauchy"].median(),
                "best_sample": best["sample_name"],
                "best_block": best["block"],
                "best_disease": best["disease"],
                "best_p_cauchy": best["p_cauchy"],
                "best_fdr_cauchy": best["fdr_cauchy"],
                "best_neglog10_fdr_cauchy": best["neglog10_fdr_cauchy"],
            }
        )
    out = pd.DataFrame(rows)
    out["fdr_cauchy_combined"] = bh_fdr(out["p_cauchy_combined"])
    out["neglog10_fdr_cauchy_combined"] = neglog10(out["fdr_cauchy_combined"])
    return out.sort_values(["trait", "fdr_cauchy_combined", "annotation"])

def save_table(dt: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dt.to_csv(path, sep="\t", index=False)

def heatmap(summary: pd.DataFrame, value: str, out_prefix: Path, title: str) -> None:
    mat = summary.pivot(index="annotation", columns="trait_label", values=value)
    order = mat.max(axis=1).sort_values(ascending=False).index
    mat = mat.loc[order]
    height = max(5.0, 0.28 * len(mat) + 1.5)
    width = 4.3
    plt.figure(figsize=(width, height))
    ax = sns.heatmap(
        mat,
        cmap=sns.color_palette("rocket_r", as_cmap=True),
        linewidths=0.35,
        linecolor="#2f2f2f",
        cbar_kws={"label": value.replace("_", " ")},
        vmin=0,
        vmax=max(1.5, min(6, np.nanmax(mat.to_numpy()))),
    )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel(f"Warner author {LEVEL} annotation")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    plt.savefig(out_prefix.with_suffix(".pdf"))
    plt.savefig(out_prefix.with_suffix(".png"), dpi=300)
    plt.close()

def top_bar(summary: pd.DataFrame, out_prefix: Path) -> None:
    top = (
        summary.sort_values(["trait", "neglog10_fdr_cauchy_combined"], ascending=[True, False])
        .groupby("trait", group_keys=False)
        .head(12)
        .copy()
    )
    top["label"] = top["annotation"]
    plt.figure(figsize=(7.2, max(4.5, 0.22 * len(top) + 1.2)))
    ax = sns.barplot(
        data=top,
        y="label",
        x="neglog10_fdr_cauchy_combined",
        hue="trait_label",
        palette={"DFSS": "#2f7f8f"},
    )
    ax.set_xlabel("-log10(BH-FDR of Cauchy p combined across Warner blocks)")
    ax.set_ylabel("")
    ax.legend(title="")
    plt.tight_layout()
    plt.savefig(out_prefix.with_suffix(".pdf"))
    plt.savefig(out_prefix.with_suffix(".png"), dpi=300)
    plt.close()

def block_dotplots(dt: pd.DataFrame, summary: pd.DataFrame) -> None:
    top_annotations = (
        summary.sort_values("neglog10_fdr_cauchy_combined", ascending=False)
        .groupby("trait", group_keys=False)
        .head(18)[["trait", "annotation"]]
    )
    for trait in TRAITS:
        anns = top_annotations.loc[top_annotations["trait"] == trait, "annotation"].tolist()
        sub = dt[(dt["trait"] == trait) & (dt["annotation"].isin(anns))].copy()
        if sub.empty:
            continue
        sample_order = (
            sub.groupby("sample_name")["neglog10_fdr_cauchy"].max().sort_values(ascending=False).index.tolist()
        )
        ann_order = (
            sub.groupby("annotation")["neglog10_fdr_cauchy"].max().sort_values(ascending=True).index.tolist()
        )
        sub["sample_name"] = pd.Categorical(sub["sample_name"], sample_order, ordered=True)
        sub["annotation"] = pd.Categorical(sub["annotation"], ann_order, ordered=True)
        sub["dot_size"] = sub["neglog10_fdr_cauchy"].clip(0, 6)
        plt.figure(figsize=(8.8, max(4.5, 0.25 * len(ann_order) + 1.5)))
        ax = sns.scatterplot(
            data=sub,
            x="sample_name",
            y="annotation",
            hue="neglog10_fdr_cauchy",
            size="dot_size",
            sizes=(12, 120),
            palette=sns.color_palette("crest", as_cmap=True),
            edgecolor="#343434",
            linewidth=0.2,
        )
        ax.set_title(f"{TRAIT_LABEL[trait]} gsMap by Warner block")
        ax.set_xlabel("Warner Visium block")
        ax.set_ylabel(f"Author {LEVEL} annotation")
        ax.tick_params(axis="x", rotation=65, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
        plt.tight_layout()
        out = FIG / f"warner_gsmap_{LEVEL}_{trait}_block_annotation_dotplot"
        plt.savefig(out.with_suffix(".pdf"))
        plt.savefig(out.with_suffix(".png"), dpi=300)
        plt.close()

def main() -> None:
    SUMMARY.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans")

    manifest = pd.read_csv(MANIFEST, sep="\t", dtype={"block": str})
    dt = load_cauchy_results(manifest)
    skips = load_skips(manifest)
    if dt.empty:
        raise SystemExit("No Cauchy results found")

    summary = summarize_annotations(dt)
    save_table(dt, SUMMARY / f"warner_gsmap_{LEVEL}_cauchy_results.tsv")
    save_table(skips, SUMMARY / f"warner_gsmap_{LEVEL}_skipped_samples.tsv")
    save_table(summary, SUMMARY / f"warner_gsmap_{LEVEL}_annotation_summary.tsv")

    heatmap(
        summary,
        "neglog10_fdr_cauchy_combined",
        FIG / f"warner_gsmap_{LEVEL}_annotation_combined_neglog10_heatmap",
        f"Warner salivary gland gsMap ({LEVEL}): combined signal across blocks",
    )
    heatmap(
        summary,
        "mean_neglog10_fdr_cauchy",
        FIG / f"warner_gsmap_{LEVEL}_annotation_mean_neglog10_heatmap",
        f"Warner salivary gland gsMap ({LEVEL}): mean signal across blocks",
    )
    top_bar(summary, FIG / f"warner_gsmap_{LEVEL}_top_annotation_bar")
    block_dotplots(dt, summary)

    status = pd.DataFrame(
        [
            {
                "level": LEVEL,
                "n_cauchy_files": int(dt[["sample_name", "trait"]].drop_duplicates().shape[0]),
                "n_skipped_sample_trait": int(skips.shape[0]),
                "n_annotations": int(dt["annotation"].nunique()),
                "n_blocks_with_results": int(dt["sample_name"].nunique()),
            }
        ]
    )
    save_table(status, SUMMARY / f"warner_gsmap_{LEVEL}_run_status.tsv")
    print(status.to_string(index=False))
    print(f"Wrote summaries to {SUMMARY}")
    print(f"Wrote figures to {FIG}")

if __name__ == "__main__":
    main()
