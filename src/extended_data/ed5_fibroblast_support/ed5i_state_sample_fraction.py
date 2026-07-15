#!/usr/bin/env python3

"""Sample-level ASIP+ fibroblast fraction in Normal vs Periodontitis gingiva."""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy import stats

CURATED = Path(f"{HOCA_DATA}/fibroblast_analysis/Figure3_fibroblast_panels")
H5AD = Path(f"{HOCA_DATA}/h5ad/gingival_annotated.h5ad")
TABLES = CURATED / "source_tables"
OUT = CURATED / "main_program"

TARGET_STATE = "ASIP+ fib"
TARGET_SHORT = "ASIP+ fib"

def clean_state(values: pd.Series) -> pd.Series:
    return values.astype(str)

def is_fib_state(values: pd.Series) -> pd.Series:
    text = values.astype(str)
    return text.str.contains("fib|myofib|stroma", case=False, regex=True, na=False)

def mannwhitney_summary(df: pd.DataFrame, value_col: str) -> dict[str, float]:
    normal = df.loc[df["Disease_level4"].eq("Normal"), value_col].dropna().to_numpy()
    pdx = df.loc[df["Disease_level4"].eq("Periodontitis"), value_col].dropna().to_numpy()
    p = np.nan
    if len(normal) > 0 and len(pdx) > 0:
        p = stats.mannwhitneyu(normal, pdx, alternative="two-sided").pvalue
    return {
        "target_state": TARGET_STATE,
        "n_normal": len(normal),
        "n_periodontitis": len(pdx),
        "median_normal": float(np.nanmedian(normal)) if len(normal) else np.nan,
        "median_periodontitis": float(np.nanmedian(pdx)) if len(pdx) else np.nan,
        "mean_normal": float(np.nanmean(normal)) if len(normal) else np.nan,
        "mean_periodontitis": float(np.nanmean(pdx)) if len(pdx) else np.nan,
        "mannwhitney_p": float(p) if np.isfinite(p) else np.nan,
    }

def load_sample_fraction() -> tuple[pd.DataFrame, dict[str, float]]:
    adata = ad.read_h5ad(H5AD, backed="r")
    cols = ["sample_id_raw", "Disease_level4", "celltype_level4"]
    obs = adata.obs[cols].copy()
    adata.file.close()

    obs["state"] = clean_state(obs["celltype_level4"])
    fib = obs.loc[is_fib_state(obs["state"])].copy()
    fib = fib.loc[fib["Disease_level4"].isin(["Normal", "Periodontitis"])].copy()

    sample_total_fib = (
        fib.groupby(["sample_id_raw", "Disease_level4"], observed=True)
        .size()
        .rename("total_fib")
        .reset_index()
    )
    sample_state = (
        fib.groupby(["sample_id_raw", "Disease_level4", "state"], observed=True)
        .size()
        .rename("n_state")
        .reset_index()
    )
    sample_state = sample_state.merge(sample_total_fib, on=["sample_id_raw", "Disease_level4"], how="left")
    sample_state["fraction_fib"] = sample_state["n_state"] / sample_state["total_fib"]

    target = sample_total_fib[["sample_id_raw", "Disease_level4", "total_fib"]].merge(
        sample_state.loc[
            sample_state["state"].eq(TARGET_STATE),
            ["sample_id_raw", "Disease_level4", "n_state", "fraction_fib"],
        ],
        on=["sample_id_raw", "Disease_level4"],
        how="left",
    )
    target["n_state"] = target["n_state"].fillna(0).astype(int)
    target["fraction_fib"] = target["fraction_fib"].fillna(0.0)
    target["Disease_level4"] = pd.Categorical(
        target["Disease_level4"], ["Normal", "Periodontitis"], ordered=True
    )
    target = target.sort_values(["Disease_level4", "sample_id_raw"])

    stats_row = mannwhitney_summary(target, "fraction_fib")
    return target, stats_row

def p_to_stars(p: float) -> str:
    if not np.isfinite(p):
        return "ns"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"

def plot_violin(df: pd.DataFrame, stats_row: dict[str, float]) -> None:
    plot_df = df.copy()
    plot_df["fraction_percent"] = plot_df["fraction_fib"] * 100.0
    groups = ["Normal", "Periodontitis"]
    positions = [0.0, 0.46]
    colors = ["#4C78A8", "#B85C5C"]
    values = [
        plot_df.loc[plot_df["Disease_level4"].eq(group), "fraction_percent"].dropna().to_numpy()
        for group in groups
    ]
    ns = plot_df.groupby("Disease_level4", observed=True)["sample_id_raw"].nunique()

    observed_max = float(plot_df["fraction_percent"].max())
    y_max = max(5.5, observed_max * 1.55)
    y_max = min(max(y_max, observed_max + 1.5), max(14.0, observed_max * 1.7))

    fig, ax = plt.subplots(figsize=(3.0, 2.5))
    parts = ax.violinplot(
        values,
        positions=positions,
        widths=0.30,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("black")
        body.set_linewidth(0.7)
        body.set_alpha(0.70)

    rng = np.random.default_rng(25)
    for x, vals in zip(positions, values):
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        vmin, vmax = np.min(vals), np.max(vals)
        box_width = 0.085
        ax.plot([x, x], [vmin, q1], color="black", lw=0.75, alpha=0.85, zorder=3)
        ax.plot([x, x], [q3, vmax], color="black", lw=0.75, alpha=0.85, zorder=3)
        ax.add_patch(
            Rectangle(
                (x - box_width / 2, q1),
                box_width,
                q3 - q1,
                facecolor="white",
                edgecolor="black",
                linewidth=0.85,
                alpha=0.88,
                zorder=4,
            )
        )
        ax.plot([x - box_width / 2, x + box_width / 2], [med, med], color="black", lw=1.05, zorder=5)
        jitter = rng.normal(0, 0.022, size=vals.size)
        ax.scatter(
            np.full(vals.size, x) + jitter,
            vals,
            s=12,
            color="black",
            alpha=0.80,
            linewidths=0,
            zorder=6,
        )

    ax.set_ylim(0, y_max)
    ax.set_xlim(-0.21, 0.67)
    ax.set_xlabel("")
    ax.set_ylabel(f"{TARGET_SHORT}\n(% of fibroblasts)")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"Normal\nn={ns.get('Normal', 0)}", f"PD\nn={ns.get('Periodontitis', 0)}"])
    ax.tick_params(axis="x", labelsize=8.6, length=0, pad=4)
    ax.tick_params(axis="y", labelsize=8.4, length=3, width=0.75)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.4, alpha=0.42)
    ax.set_axisbelow(True)

    y = y_max * 0.88
    h = y_max * 0.025
    stars = p_to_stars(float(stats_row["mannwhitney_p"]))
    ax.plot([positions[0], positions[0], positions[1], positions[1]], [y, y + h, y + h, y], color="black", linewidth=0.8)
    ax.text(np.mean(positions), y + h + y_max * 0.012, stars, ha="center", va="bottom", fontsize=11)

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / f"ASIP_fib_sample_fraction_Normal_vs_Periodontitis_violin.{ext}",
            dpi=300,
        )
    plt.close(fig)

def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df, stats_row = load_sample_fraction()
    df.to_csv(TABLES / "ASIP_fib_sample_fraction.csv", index=False)
    pd.DataFrame([stats_row]).to_csv(TABLES / "ASIP_fib_sample_fraction_stats.csv", index=False)
    plot_violin(df, stats_row)
    print(pd.DataFrame([stats_row]).to_string(index=False))

if __name__ == "__main__":
    main()
