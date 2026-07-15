#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns

BASE = Path(f"{HOCA_DATA}/scDRS/analyses/dental_periodontal_focus")
H5AD = Path(f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad")
SCORE_DIR = BASE / "healthy_ref/scores"
LEVEL3_DIR = BASE / "healthy_ref/c3_downstream"
FIG = BASE / "figures/healthy_ref_display_subset"
TAB = BASE / "tables/healthy_ref_display_subset"


TRAIT_ORDER = [
    "lichen_planus",
    "mouth_ulcers",
    "sjogren_sicca",
    "pemphigoid",
    "oral_microbiome_composition",
    "periodontal_disease_eas",
    "glide_dfss_eur",
    "ukb_toothache_raw",
]

PRETTY_TRAIT_LABELS = {
    "lichen_planus": "Lichen planus",
    "mouth_ulcers": "Mouth ulcers",
    "sjogren_sicca": "Sjogren's disease",
    "pemphigoid": "Pemphigoid",
    "oral_microbiome_composition": "Saliva microbiome",
    "periodontal_disease_eas": "Periodontitis",
    "glide_dfss_eur": "Caries",
    "ukb_toothache_raw": "Toothache",
}

SELECTED_C3 = {
    "lichen_planus": "DC",
    "mouth_ulcers": "DC",
    "sjogren_sicca": "GC B",
    "pemphigoid": "GC B",
    "oral_microbiome_composition": "DC",
    "periodontal_disease_eas": "Basal epi",
    "glide_dfss_eur": "Ductal",
    "ukb_toothache_raw": "Schwann",
}

def darken(color: tuple[float, float, float], factor: float = 0.65) -> tuple[float, float, float]:
    return tuple(np.asarray(color[:3]) * factor)

def load_c3_summary() -> pd.DataFrame:
    frames = []
    missing = []
    for trait in TRAIT_ORDER:
        path = LEVEL3_DIR / f"{trait}.scdrs_group.celltype_level3"
        if not path.exists():
            missing.append(path)
            continue
        df = pd.read_csv(path, sep="\t")
        df["trait"] = trait
        df["trait_label"] = PRETTY_TRAIT_LABELS[trait]
        frames.append(df)
    if missing:
        raise FileNotFoundError("Missing celltype_level3 downstream files:\n" + "\n".join(map(str, missing)))
    c3 = pd.concat(frames, ignore_index=True)
    return c3.copy()

def load_score(trait: str) -> pd.Series:
    df = pd.read_csv(SCORE_DIR / f"{trait}.score.gz", sep="\t")
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "cell"})
    if "cell" not in df.columns:
        df = df.rename(columns={df.columns[0]: "cell"})
    return pd.to_numeric(df.set_index("cell")["norm_score"], errors="coerce")

def select_c3_for_display(c3: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for trait in TRAIT_ORDER:
        cell = SELECTED_C3[trait]
        match = c3.loc[(c3["trait"] == trait) & (c3["group"].astype(str) == cell)]
        if match.empty:
            raise ValueError(f"celltype_level3 not found: {trait} -> {cell}")
        row = match.iloc[0]
        rows.append(
            {
                "trait": trait,
                "selected_C3": cell,
                "assoc_mcz": row["assoc_mcz"],
                "assoc_mcp": row["assoc_mcp"],
            }
        )
    return pd.DataFrame(rows)

def panel_b() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    c3 = load_c3_summary()
    selected = select_c3_for_display(c3)
    selected["trait_label"] = selected["trait"].map(PRETTY_TRAIT_LABELS)
    selected.to_csv(
        TAB / "healthy_ref.C3_selected_for_C4_bar.focus.tsv",
        sep="\t",
        index=False,
    )

    adata = sc.read_h5ad(H5AD, backed="r")
    obs = adata.obs[["celltype_level3", "celltype_level4"]].copy()
    adata.file.close()
    obs["celltype_level3"] = obs["celltype_level3"].astype("string").fillna("Unknown")
    obs["celltype_level4"] = obs["celltype_level4"].astype("string").fillna("Unknown")
    all_c4 = sorted(obs["celltype_level4"].dropna().astype(str).unique().tolist())
    palette = sns.color_palette("tab20b", n_colors=max(20, len(all_c4)))
    colors = {c4: palette[i % len(palette)] for i, c4 in enumerate(all_c4)}

    per_trait = {}
    table_rows = []
    for row in selected.itertuples(index=False):
        score = load_score(row.trait).reindex(obs.index)
        sub = obs.loc[obs["celltype_level3"].astype(str) == str(row.selected_C3), ["celltype_level4"]].copy()
        sub["score"] = score.loc[sub.index]
        agg = (
            sub.groupby("celltype_level4", observed=True)["score"]
            .agg(["mean", "median", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
            .head(6)
        )
        agg["trait"] = row.trait
        agg["trait_label"] = PRETTY_TRAIT_LABELS[row.trait]
        agg["selected_C3"] = row.selected_C3
        per_trait[row.trait] = agg
        table_rows.append(agg)
    pd.concat(table_rows, ignore_index=True).to_csv(
        TAB / "healthy_ref.C4_top6_subtypes_selected_C3.focus.tsv",
        sep="\t",
        index=False,
    )

    sns.set_theme(style="white", font="DejaVu Sans", font_scale=0.8)
    cols = 4
    rows_n = int(np.ceil(len(TRAIT_ORDER) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.6 * cols, 4.05 * rows_n), dpi=240)
    axes = np.ravel(axes)
    for i, trait in enumerate(TRAIT_ORDER):
        ax = axes[i]
        agg = per_trait[trait]
        alphas = np.linspace(1.0, 0.42, len(agg))
        bar_colors = [
            mcolors.to_rgba(colors.get(str(c4), (0.4, 0.4, 0.4)), alpha)
            for c4, alpha in zip(agg["celltype_level4"], alphas)
        ]
        edges = [darken(colors.get(str(c4), (0.4, 0.4, 0.4))) for c4 in agg["celltype_level4"]]
        ax.barh(
            agg["celltype_level4"].astype(str),
            agg["mean"],
            color=bar_colors,
            edgecolor=edges,
            linewidth=1.0,
            height=0.62,
        )
        ax.invert_yaxis()
        ax.set_title(
            f"{PRETTY_TRAIT_LABELS[trait]}\ncelltype_level3: {agg['selected_C3'].iloc[0]}",
            fontsize=8.5,
        )
        ax.set_xlabel("Mean scDRS risk score")
        ax.set_ylabel("celltype_level4")
        ax.grid(False)
        ax.axvline(0, color="#4a4a4a", linewidth=0.75)
        ax.spines["left"].set_visible(True)
        ax.spines["left"].set_color("#222222")
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#222222")
        ax.spines["bottom"].set_linewidth(0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="y", length=3, width=0.7, color="#222222")
        ax.tick_params(axis="x", length=3, width=0.7, color="#222222")
    for ax in axes[len(TRAIT_ORDER) :]:
        ax.axis("off")
    fig.tight_layout()

    stem = "healthy_ref.C4_top6_subtype_risk_bar_by_top_C3.focus"
    fig.savefig(FIG / f"{stem}.png")
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)
    print(FIG / f"{stem}.pdf")



def panel_a() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(H5AD, backed="r")
    obs = adata.obs[["celltype_level3", "celltype_level4"]].copy()
    obs["celltype_level3"] = obs["celltype_level3"].astype("string").fillna("Unknown")
    obs["celltype_level4"] = obs["celltype_level4"].astype("string").fillna("Unknown")
    umap = np.asarray(adata.obsm["X_umap"])
    adata.file.close()

    cols = 4
    rows = int(np.ceil(len(TRAIT_ORDER) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(18, 4.35 * rows), dpi=220)
    axes = np.ravel(axes)
    last = None
    for i, trait in enumerate(TRAIT_ORDER):
        vals = load_score(trait).reindex(obs.index).to_numpy()
        vmin = np.nanquantile(vals, 0.20)
        vmax = np.nanquantile(vals, 0.99)
        ax = axes[i]
        last = ax.scatter(
            umap[:, 0],
            umap[:, 1],
            c=vals,
            s=0.22,
            cmap="YlOrRd",
            vmin=vmin,
            vmax=vmax,
            linewidths=0,
            rasterized=True,
        )
        ax.set_title(PRETTY_TRAIT_LABELS[trait], fontsize=9)
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    for ax in axes[len(TRAIT_ORDER) :]:
        ax.axis("off")
    cbar = fig.colorbar(last, ax=axes[: len(TRAIT_ORDER)], fraction=0.014, pad=0.01)
    cbar.set_label("scDRS normalized score")
    out = FIG / "healthy_ref.UMAP_scDRS_norm_score.focus"
    png = Path(f"{out}.png")
    pdf = Path(f"{out}.pdf")
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(pdf)


if __name__ == "__main__":
    panel_a()
    panel_b()
