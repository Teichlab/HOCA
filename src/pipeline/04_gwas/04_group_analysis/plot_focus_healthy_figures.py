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

ROOT = Path(f"{HOCA_DATA}/scDRS")
BASE = ROOT / "analyses/dental_periodontal_focus"
PANEL = BASE / "inputs/focus_trait_panel.tsv"
DISPLAY_PANEL = BASE / "inputs/display_trait_subset.tsv"
ORIGINAL_H5AD = Path(
    f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad"
)
SCORE_DIR = BASE / "healthy_ref/scores"
LEVEL3_DIR = BASE / "healthy_ref/c3_downstream"
LEVEL4_DIR = BASE / "healthy_ref/c4_downstream"
FIG = BASE / "figures/healthy_ref"
TAB = BASE / "tables/healthy_ref"

# C3 and C4 abbreviate celltype_level3 and celltype_level4.
# The level-3 compartment whose level-4 composition each trait panel shows.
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

def display_subset_mode() -> bool:
    return DISPLAY_PANEL.exists()

def load_panel() -> pd.DataFrame:
    panel = pd.read_csv(PANEL, sep="\t")
    if DISPLAY_PANEL.exists():
        display = pd.read_csv(DISPLAY_PANEL, sep="\t")
        if "trait" not in display.columns:
            raise KeyError(f"{DISPLAY_PANEL} must contain a trait column")
        selected = display["trait"].dropna().astype(str).tolist()
        missing = [trait for trait in selected if trait not in set(panel["trait"])]
        if missing:
            raise ValueError(f"Display traits missing from focus panel: {missing}")
        panel = panel.set_index("trait").loc[selected].reset_index()
    return panel

def signed_log10(p: pd.Series, z: pd.Series) -> pd.Series:
    p = pd.to_numeric(p, errors="coerce").clip(lower=1e-300)
    z = pd.to_numeric(z, errors="coerce")
    return -np.log10(p) * np.sign(z)

def darken(color: tuple[float, float, float], factor: float = 0.65) -> tuple[float, float, float]:
    return tuple(np.asarray(color[:3]) * factor)

def load_group_summary(level: str, panel: pd.DataFrame, require_all: bool = True) -> pd.DataFrame:
    outdir = LEVEL3_DIR if level == "celltype_level3" else LEVEL4_DIR
    frames = []
    missing = []
    label_map = panel.set_index("trait")["trait_label"].to_dict()
    group_map = panel.set_index("trait")["trait_group"].to_dict()
    for trait in panel["trait"]:
        path = outdir / f"{trait}.scdrs_group.{level}"
        if not path.exists():
            missing.append(path)
            continue
        df = pd.read_csv(path, sep="\t")
        df["trait"] = trait
        df["trait_label"] = label_map[trait]
        df["trait_group"] = group_map[trait]
        frames.append(df)
    if missing and require_all:
        raise FileNotFoundError("Missing downstream files:\n" + "\n".join(map(str, missing)))
    if not frames:
        raise FileNotFoundError(f"No {level} downstream files found in {outdir}")
    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv(TAB / f"healthy_ref.{level}_assoc_summary.focus.tsv", sep="\t", index=False)
    return summary

def load_score(trait: str) -> pd.Series:
    df = pd.read_csv(SCORE_DIR / f"{trait}.score.gz", sep="\t")
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "cell"})
    if "cell" not in df.columns:
        df = df.rename(columns={df.columns[0]: "cell"})
    return pd.to_numeric(df.set_index("cell")["norm_score"], errors="coerce")

def plot_c3_heatmaps(c3: pd.DataFrame, panel: pd.DataFrame) -> None:
    traits = panel["trait"].tolist()
    label_map = panel.set_index("trait")["trait_label"].to_dict()
    mat = c3.pivot(index="group", columns="trait", values="assoc_mcz").reindex(columns=traits)
    mat = mat.rename(columns=label_map)
    mat.to_csv(TAB / "healthy_ref.C3_assoc_mcz_matrix.focus.tsv", sep="\t")

    sns.set_theme(style="white", font_scale=0.72)
    if display_subset_mode():
        height = max(8.8, 0.34 * mat.shape[0])
        width = max(6.4, 0.62 * mat.shape[1])
    else:
        height = max(8.0, 0.28 * mat.shape[0])
        width = max(11.0, 0.58 * mat.shape[1])
    plt.figure(figsize=(width, height), dpi=240)
    ax = sns.heatmap(
        mat,
        cmap="icefire",
        center=0,
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": "scDRS association z"},
    )
    ax.set_xlabel("Trait")
    ax.set_ylabel("celltype_level3 cell type")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out = FIG / "healthy_ref.C3_trait_assoc_mcz_heatmap.focus"
    plt.savefig(out.with_suffix(".png"))
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()

    c3 = c3.copy()
    c3["signed_log10_assoc_mcp"] = signed_log10(c3["assoc_mcp"], c3["assoc_mcz"])
    smat = c3.pivot(index="group", columns="trait", values="signed_log10_assoc_mcp").reindex(columns=traits)
    smat = smat.rename(columns=label_map)
    smat.to_csv(TAB / "healthy_ref.C3_signed_log10_assoc_mcp_matrix.focus.tsv", sep="\t")
    vmax = float(np.nanpercentile(np.abs(smat.to_numpy()), 98))
    plt.figure(figsize=(width, height), dpi=240)
    ax = sns.heatmap(
        smat,
        cmap="vlag",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": "signed -log10(P)"},
    )
    ax.set_xlabel("Trait")
    ax.set_ylabel("celltype_level3 cell type")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out = FIG / "healthy_ref.C3_trait_signed_log10_assoc_mcp_heatmap.focus"
    plt.savefig(out.with_suffix(".png"))
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()

def write_trait_comparison(c3: pd.DataFrame, panel: pd.DataFrame) -> None:
    c3 = c3.copy()
    c3["rank_positive"] = c3.groupby("trait")["assoc_mcz"].rank(method="first", ascending=False)
    top10 = c3.loc[c3["rank_positive"] <= 10].sort_values(["trait", "rank_positive"])
    top10.to_csv(TAB / "healthy_ref.C3_top10_positive_by_trait.focus.tsv", sep="\t", index=False)

    rows = []
    for trait, sub in c3.groupby("trait"):
        sub = sub.sort_values("assoc_mcz", ascending=False)
        top = sub.iloc[0]
        rows.append(
            {
                "trait": trait,
                "trait_label": panel.set_index("trait").loc[trait, "trait_label"],
                "trait_group": panel.set_index("trait").loc[trait, "trait_group"],
                "top1_C3": top["group"],
                "top1_assoc_mcz": top["assoc_mcz"],
                "top1_assoc_mcp": top["assoc_mcp"],
                "top3_C3": "; ".join(sub.head(3)["group"].astype(str).tolist()),
                "top5_C3": "; ".join(sub.head(5)["group"].astype(str).tolist()),
            }
        )
    pd.DataFrame(rows).to_csv(TAB / "healthy_ref.phenotype_comparison_top_C3.focus.tsv", sep="\t", index=False)

def plot_umap(obs: pd.DataFrame, umap: np.ndarray, panel: pd.DataFrame) -> None:
    traits = panel["trait"].tolist()
    label_map = panel.set_index("trait")["trait_label"].to_dict()
    cols = 4
    rows = int(np.ceil(len(traits) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(18, 4.35 * rows), dpi=220)
    axes = np.ravel(axes)
    last = None
    for i, trait in enumerate(traits):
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
        ax.set_title(label_map[trait], fontsize=8.5)
        ax.set_xlabel("UMAP1")
        ax.set_ylabel("UMAP2")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
    for ax in axes[len(traits) :]:
        ax.axis("off")
    cbar = fig.colorbar(last, ax=axes[: len(traits)], fraction=0.014, pad=0.01)
    cbar.set_label("scDRS normalized score")
    plt.savefig(FIG / "healthy_ref.UMAP_scDRS_norm_score.focus.png", bbox_inches="tight")
    plt.savefig(FIG / "healthy_ref.UMAP_scDRS_norm_score.focus.pdf", bbox_inches="tight")
    plt.close()

def plot_c4_bars(obs: pd.DataFrame, c3: pd.DataFrame, panel: pd.DataFrame, top_n: int = 6) -> None:
    traits = panel["trait"].tolist()
    label_map = panel.set_index("trait")["trait_label"].to_dict()

    rows = []
    for trait, cell in SELECTED_C3.items():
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
    selected = pd.DataFrame(rows)
    selected.to_csv(TAB / "healthy_ref.C3_selected_by_trait.focus.tsv", sep="\t", index=False)

    all_c4 = sorted(obs["celltype_level4"].dropna().astype(str).unique().tolist())
    palette = sns.color_palette("tab20b", n_colors=max(20, len(all_c4)))
    colors = {c4: palette[i % len(palette)] for i, c4 in enumerate(all_c4)}

    rows = []
    per_trait = {}
    for _, row in selected.iterrows():
        trait = row["trait"]
        c3_group = row["selected_C3"]
        score = load_score(trait).reindex(obs.index)
        sub = obs.loc[obs["celltype_level3"].astype(str) == str(c3_group), ["celltype_level4"]].copy()
        sub["score"] = score.loc[sub.index]
        agg = (
            sub.groupby("celltype_level4", observed=True)["score"]
            .agg(["mean", "median", "count"])
            .reset_index()
            .sort_values("mean", ascending=False)
            .head(top_n)
        )
        agg["trait"] = trait
        agg["trait_label"] = label_map[trait]
        agg["selected_C3"] = c3_group
        rows.append(agg)
        per_trait[trait] = agg
    pd.concat(rows, ignore_index=True).to_csv(
        TAB / "healthy_ref.C4_top_subtypes_within_top_C3.focus.tsv", sep="\t", index=False
    )

    cols = 4
    rows_n = int(np.ceil(len(traits) / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(4.7 * cols, 4.0 * rows_n), dpi=220)
    axes = np.ravel(axes)
    for i, trait in enumerate(traits):
        ax = axes[i]
        agg = per_trait[trait]
        alphas = np.linspace(1.0, 0.35, len(agg))
        bar_colors = [
            mcolors.to_rgba(colors.get(str(c4), (0.4, 0.4, 0.4)), alpha)
            for c4, alpha in zip(agg["celltype_level4"], alphas)
        ]
        edges = [darken(colors.get(str(c4), (0.4, 0.4, 0.4))) for c4 in agg["celltype_level4"]]
        ax.barh(agg["celltype_level4"].astype(str), agg["mean"], color=bar_colors, edgecolor=edges, linewidth=1.0, height=0.62)
        ax.invert_yaxis()
        ax.set_title(f"{label_map[trait]}\nSelected celltype_level3: {agg['selected_C3'].iloc[0]}", fontsize=8)
        ax.set_xlabel("Mean risk")
        ax.set_ylabel("celltype_level4")
        ax.grid(axis="x", color="#d9d9d9", linewidth=0.5)
        for spine in ["top", "right", "left"]:
            ax.spines[spine].set_visible(False)
    for ax in axes[len(traits) :]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIG / "healthy_ref.C4_top6_subtype_risk_bar_by_top_C3.focus.png")
    plt.savefig(FIG / "healthy_ref.C4_top6_subtype_risk_bar_by_top_C3.focus.pdf")
    plt.close()

def plot_c4_heatmap_if_available(panel: pd.DataFrame) -> None:
    traits = panel["trait"].tolist()
    missing = [trait for trait in traits if not (LEVEL4_DIR / f"{trait}.scdrs_group.celltype_level4").exists()]
    if missing:
        print("Skipping celltype_level4 heatmap; missing celltype_level4 downstream:", ", ".join(missing))
        return
    label_map = panel.set_index("trait")["trait_label"].to_dict()
    c4 = load_group_summary("celltype_level4", panel, require_all=True)
    mat = c4.pivot(index="group", columns="trait", values="assoc_mcz").reindex(columns=traits)
    mat = mat.rename(columns=label_map)
    mat.to_csv(TAB / "healthy_ref.C4_assoc_mcz_matrix.focus.tsv", sep="\t")
    if display_subset_mode():
        height = max(12.0, 0.18 * mat.shape[0])
        width = max(6.4, 0.62 * mat.shape[1])
    else:
        height = max(10.0, 0.18 * mat.shape[0])
        width = max(11.0, 0.58 * mat.shape[1])
    plt.figure(figsize=(width, height), dpi=240)
    ax = sns.heatmap(
        mat,
        cmap="icefire",
        center=0,
        linewidths=0.15,
        linecolor="white",
        cbar_kws={"label": "scDRS association z"},
    )
    ax.set_xlabel("Trait")
    ax.set_ylabel("celltype_level4 cell type")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out = FIG / "healthy_ref.C4_trait_assoc_mcz_heatmap.focus"
    plt.savefig(out.with_suffix(".png"))
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()

def main() -> None:
    global FIG, TAB
    if DISPLAY_PANEL.exists():
        FIG = BASE / "figures/healthy_ref_display_subset"
        TAB = BASE / "tables/healthy_ref_display_subset"
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="white", font="DejaVu Sans")

    panel = load_panel()
    c3 = load_group_summary("celltype_level3", panel, require_all=True)
    plot_c3_heatmaps(c3, panel)
    write_trait_comparison(c3, panel)

    adata = sc.read_h5ad(ORIGINAL_H5AD, backed="r")
    obs = adata.obs[["celltype_level3", "celltype_level4"]].copy()
    obs["celltype_level3"] = obs["celltype_level3"].astype("string").fillna("Unknown")
    obs["celltype_level4"] = obs["celltype_level4"].astype("string").fillna("Unknown")
    umap = np.asarray(adata.obsm["X_umap"])
    adata.file.close()

    plot_umap(obs, umap, panel)
    plot_c4_bars(obs, c3, panel)
    plot_c4_heatmap_if_available(panel)
    print(f"Wrote figures to {FIG}")

if __name__ == "__main__":
    main()
