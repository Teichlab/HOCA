#!/usr/bin/env python3

"""Plot DFSS gsMap spatial LDSC scores on Warner salivary gland sections.

The maps use gsMap's per-spot spatial LDSC output (beta/se/z/p) and merge it
back to the processed Warner h5ad coordinates. These are not scDRS cell scores;
they are spot-level gsMap GWAS enrichment statistics.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

BASE = Path(
    f"{HOCA_DATA}/scDRS/analyses/"
    "gsmap_warner_salivary_dfss"
)
SUMMARY = BASE / "results/summary/warner_gsmap_fine_cauchy_results.tsv"
MANIFEST = BASE / "inputs/spatial_manifest/warner_gsmap_manifest.ready.tsv"
QUICK = BASE / "results/quick_mode"
FIG = BASE / "results/figures"
TABLE = BASE / "results/summary"
TRAIT = "glide_dfss_eur"
ANNOTATION = "Ductal Cells"

def load_selected_blocks() -> pd.DataFrame:
    """Select nominally significant and near-threshold DFSS Ductal blocks."""
    dt = pd.read_csv(SUMMARY, sep="\t", dtype={"block": str})
    sub = dt[(dt["trait"] == TRAIT) & (dt["annotation"] == ANNOTATION)].copy()
    if sub.empty:
        raise SystemExit("No DFSS Ductal Cells rows found in fine gsMap summary")
    sub["p_cauchy"] = pd.to_numeric(sub["p_cauchy"], errors="coerce")
    sub = sub.sort_values("p_cauchy")
    selected = sub.head(4).copy()
    return selected

def read_block(sample: str) -> pd.DataFrame:
    h5ad = BASE / "inputs/processed_h5ad" / f"{sample}.warner_gsmap_ready.h5ad"
    lds = QUICK / sample / "fine" / TRAIT / sample / "spatial_ldsc" / f"{sample}_{TRAIT}.csv.gz"
    if not h5ad.exists():
        raise FileNotFoundError(h5ad)
    if not lds.exists():
        raise FileNotFoundError(lds)

    a = ad.read_h5ad(h5ad, backed="r")
    coords = np.asarray(a.obsm["spatial"])
    spatial = a.uns.get("spatial", {})
    lib = next((k for k, v in spatial.items() if isinstance(v, dict) and "images" in v), None)
    scale = 1.0
    if lib is not None:
        scale = float(spatial[lib].get("scalefactors", {}).get("tissue_hires_scalef", 1.0))
    obs = a.obs.copy()
    obs["spot"] = obs.index.astype(str)
    obs["spatial_x"] = coords[:, 0]
    obs["spatial_y"] = coords[:, 1]
    obs["spatial_x_hires"] = obs["spatial_x"] * scale
    obs["spatial_y_hires"] = obs["spatial_y"] * scale
    keep = [
        "spot",
        "spatial_x",
        "spatial_y",
        "spatial_x_hires",
        "spatial_y_hires",
        "author_top1_celltype",
        "author_top1_abundance",
        "author_coarse_celltype",
        "Ductal Cells",
        "Ductal Progenitors",
        "Terminal Mucous Acini",
        "Intermediate Epithelium",
    ]
    keep = [c for c in keep if c in obs.columns]
    obs = obs[keep]

    sldsc = pd.read_csv(lds)
    out = obs.merge(sldsc, on="spot", how="left")
    for col in ["beta", "se", "z", "p", "Ductal Cells", "Ductal Progenitors"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["sample_name"] = sample
    return out

def load_hires_image(sample: str) -> np.ndarray:
    h5ad = BASE / "inputs/processed_h5ad" / f"{sample}.warner_gsmap_ready.h5ad"
    a = ad.read_h5ad(h5ad, backed="r")
    spatial = a.uns.get("spatial", {})
    for _, lib in spatial.items():
        if isinstance(lib, dict) and "images" in lib and "hires" in lib["images"]:
            return np.asarray(lib["images"]["hires"])
    raise ValueError(f"No hires H&E image found in {h5ad}")

def add_metadata(df: pd.DataFrame, selected: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    meta_cols = ["sample_name", "block", "disease", "donor_id", "n_obs_processed"]
    meta = manifest[meta_cols].copy()
    out = df.merge(meta, on="sample_name", how="left")
    sel_cols = ["sample_name", "p_cauchy", "p_median", "neglog10_p_cauchy"]
    out = out.merge(selected[sel_cols], on="sample_name", how="left")
    return out

def style_axis(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_visible(False)

def style_he_axis(ax, sub: pd.DataFrame, pad: float = 60.0) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    xmin = float(sub["spatial_x_hires"].min()) - pad
    xmax = float(sub["spatial_x_hires"].max()) + pad
    ymin = float(sub["spatial_y_hires"].min()) - pad
    ymax = float(sub["spatial_y_hires"].max()) + pad
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymax, ymin)
    for spine in ax.spines.values():
        spine.set_visible(False)

def scatter_spatial(ax, df: pd.DataFrame, color, cmap=None, norm=None, title: str = "", cbar_label: str = ""):
    sc = ax.scatter(
        df["spatial_x"],
        df["spatial_y"],
        c=color,
        cmap=cmap,
        norm=norm,
        s=15,
        linewidths=0,
        alpha=0.95,
    )
    ax.set_title(title, fontsize=9)
    style_axis(ax)
    if cmap is not None:
        cb = plt.colorbar(sc, ax=ax, fraction=0.045, pad=0.01)
        cb.set_label(cbar_label, fontsize=7)
        cb.ax.tick_params(labelsize=7)

def plot_multiblock(merged: pd.DataFrame, selected: pd.DataFrame) -> None:
    samples = selected["sample_name"].tolist()
    z_abs = np.nanpercentile(np.abs(merged["z"].to_numpy(dtype=float)), 98)
    z_abs = max(1.5, min(float(z_abs), 3.5))
    z_norm = TwoSlopeNorm(vmin=-z_abs, vcenter=0, vmax=z_abs)

    fig, axes = plt.subplots(
        nrows=len(samples),
        ncols=3,
        figsize=(8.2, 2.25 * len(samples)),
        constrained_layout=True,
    )
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample in enumerate(samples):
        sub = merged[merged["sample_name"] == sample].copy()
        meta = selected[selected["sample_name"] == sample].iloc[0]
        title = (
            f"{sample} | {meta['disease']}\n"
            f"Ductal Cells Cauchy p={float(meta['p_cauchy']):.3g}"
        )

        scatter_spatial(
            axes[row, 0],
            sub,
            color=sub["z"],
            cmap="RdBu_r",
            norm=z_norm,
            title=f"{title}\nDFSS gsMap spatial LDSC z",
            cbar_label="z",
        )

        ductal = sub["Ductal Cells"] if "Ductal Cells" in sub.columns else pd.Series(np.nan, index=sub.index)
        scatter_spatial(
            axes[row, 1],
            sub,
            color=ductal,
            cmap="viridis",
            norm=None,
            title="Warner Ductal Cells abundance",
            cbar_label="Ductal abundance",
        )

        ax = axes[row, 2]
        ax.scatter(sub["spatial_x"], sub["spatial_y"], c="#d8d8d8", s=13, linewidths=0, alpha=0.65)
        is_ductal = sub.get("author_top1_celltype", pd.Series("", index=sub.index)).astype(str).eq("Ductal Cells")
        ductal_high = ductal >= max(0.20, float(np.nanquantile(ductal, 0.75)) if ductal.notna().any() else 1)
        high_risk = sub["z"] >= np.nanquantile(sub["z"], 0.85)
        ax.scatter(
            sub.loc[ductal_high | is_ductal, "spatial_x"],
            sub.loc[ductal_high | is_ductal, "spatial_y"],
            c="#169c9c",
            s=18,
            linewidths=0,
            alpha=0.9,
            label="Ductal-rich/top1",
        )
        ax.scatter(
            sub.loc[high_risk, "spatial_x"],
            sub.loc[high_risk, "spatial_y"],
            facecolors="none",
            edgecolors="#c63d2f",
            s=34,
            linewidths=0.75,
            label="Top 15% DFSS z",
        )
        overlap = (ductal_high | is_ductal) & high_risk
        ax.scatter(
            sub.loc[overlap, "spatial_x"],
            sub.loc[overlap, "spatial_y"],
            c="#8b1a1a",
            s=22,
            linewidths=0,
            alpha=0.95,
            label="Overlap",
        )
        ax.set_title("Ductal-rich spots vs high DFSS z", fontsize=9)
        style_axis(ax)
        if row == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=7)

    fig.suptitle(
        "Warner salivary gland: DFSS gsMap spatial projection in Ductal-enriched blocks",
        fontsize=12,
    )
    out = FIG / "warner_dfss_spatial_projection_ductal_top_blocks"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)

def plot_best_block_zoom(merged: pd.DataFrame, selected: pd.DataFrame) -> None:
    sample = selected.iloc[0]["sample_name"]
    sub = merged[merged["sample_name"] == sample].copy()
    meta = selected.iloc[0]
    z_norm = TwoSlopeNorm(
        vmin=max(-3.0, float(np.nanpercentile(sub["z"], 2))),
        vcenter=0,
        vmax=min(3.0, float(np.nanpercentile(sub["z"], 98))),
    )
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), constrained_layout=True)
    scatter_spatial(
        axes[0],
        sub,
        color=sub["z"],
        cmap="RdBu_r",
        norm=z_norm,
        title=f"{sample}: DFSS gsMap z\nDuctal Cells p={float(meta['p_cauchy']):.3g}",
        cbar_label="DFSS z",
    )
    scatter_spatial(
        axes[1],
        sub,
        color=sub["Ductal Cells"],
        cmap="viridis",
        norm=None,
        title="Ductal Cells abundance",
        cbar_label="abundance",
    )

    ax = axes[2]
    sub["ductal_top1_status"] = np.where(
        sub["author_top1_celltype"].astype(str).eq("Ductal Cells"),
        "Ductal Cells top1",
        "Other top1",
    )
    sns.scatterplot(
        data=sub,
        x="Ductal Cells",
        y="z",
        hue="ductal_top1_status",
        palette={"Ductal Cells top1": "#169c9c", "Other top1": "#8a8a8a"},
        s=22,
        linewidth=0,
        legend=True,
        ax=ax,
    )
    r = sub[["Ductal Cells", "z"]].corr(method="spearman").iloc[0, 1]
    ax.axhline(0, color="#5a5a5a", lw=0.6)
    ax.set_title(f"Spot-level association\nSpearman rho={r:.2f}", fontsize=9)
    ax.set_xlabel("Ductal Cells abundance")
    ax.set_ylabel("DFSS gsMap z")
    ax.legend(title="", frameon=False, fontsize=7, loc="best")
    sns.despine(ax=ax)

    out = FIG / "warner_dfss_best_block_ductal_spatial_projection_zoom"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)

def plot_nominal_compact(merged: pd.DataFrame, selected: pd.DataFrame) -> None:
    nominal = selected[selected["p_cauchy"] < 0.05].copy()
    if nominal.empty:
        return
    samples = nominal["sample_name"].tolist()
    sub_all = merged[merged["sample_name"].isin(samples)].copy()
    z_abs = max(1.5, min(float(np.nanpercentile(np.abs(sub_all["z"]), 98)), 3.0))
    z_norm = TwoSlopeNorm(vmin=-z_abs, vcenter=0, vmax=z_abs)

    fig, axes = plt.subplots(
        nrows=len(samples),
        ncols=2,
        figsize=(5.8, 2.2 * len(samples)),
        constrained_layout=True,
    )
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample in enumerate(samples):
        sub = merged[merged["sample_name"] == sample].copy()
        meta = nominal[nominal["sample_name"] == sample].iloc[0]
        sc = axes[row, 0].scatter(
            sub["spatial_x"],
            sub["spatial_y"],
            c=sub["z"],
            cmap="RdBu_r",
            norm=z_norm,
            s=12,
            linewidths=0,
            alpha=0.95,
        )
        axes[row, 0].set_title(
            f"{sample}: DFSS gsMap z\nDuctal Cells p={float(meta['p_cauchy']):.3g}",
            fontsize=8,
        )
        style_axis(axes[row, 0])

        ax = axes[row, 1]
        ax.scatter(sub["spatial_x"], sub["spatial_y"], c="#d9d9d9", s=11, linewidths=0, alpha=0.65)
        ductal = sub["Ductal Cells"]
        ductal_high = ductal >= max(0.20, float(np.nanquantile(ductal, 0.75)))
        is_ductal = sub["author_top1_celltype"].astype(str).eq("Ductal Cells")
        high_risk = sub["z"] >= np.nanquantile(sub["z"], 0.85)
        ax.scatter(
            sub.loc[ductal_high | is_ductal, "spatial_x"],
            sub.loc[ductal_high | is_ductal, "spatial_y"],
            c="#149c9a",
            s=13,
            linewidths=0,
            alpha=0.90,
            label="Ductal-rich/top1",
        )
        ax.scatter(
            sub.loc[high_risk, "spatial_x"],
            sub.loc[high_risk, "spatial_y"],
            facecolors="none",
            edgecolors="#c7352b",
            s=27,
            linewidths=0.65,
            label="Top 15% DFSS z",
        )
        overlap = (ductal_high | is_ductal) & high_risk
        ax.scatter(
            sub.loc[overlap, "spatial_x"],
            sub.loc[overlap, "spatial_y"],
            c="#8f1d1d",
            s=15,
            linewidths=0,
            alpha=0.95,
            label="Overlap",
        )
        ax.set_title("DFSS-high spots in ductal-rich regions", fontsize=8)
        style_axis(ax)
        if row == 0:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False, fontsize=6)

    cb = fig.colorbar(sc, ax=axes[:, 0], fraction=0.035, pad=0.015)
    cb.set_label("DFSS gsMap spatial LDSC z", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.suptitle("DFSS spatial projection in nominal Ductal Cells-enriched Warner blocks", fontsize=10)
    out = FIG / "warner_dfss_spatial_projection_ductal_nominal_blocks_compact"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)

def plot_he_nominal_projection(merged: pd.DataFrame, selected: pd.DataFrame) -> None:
    """Project spot-level DFSS gsMap p<0.05 spots onto the H&E image."""
    nominal = selected[selected["p_cauchy"] < 0.05].copy()
    if nominal.empty:
        return
    samples = nominal["sample_name"].tolist()
    fig, axes = plt.subplots(
        nrows=len(samples),
        ncols=2,
        figsize=(6.4, 2.55 * len(samples)),
        constrained_layout=True,
    )
    if len(samples) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, sample in enumerate(samples):
        sub = merged[merged["sample_name"] == sample].copy()
        meta = nominal[nominal["sample_name"] == sample].iloc[0]
        img = load_hires_image(sample)
        is_sig = (sub["p"] < 0.05) & (sub["z"] > 0)
        ductal = sub["Ductal Cells"]
        ductal_high = ductal >= max(0.20, float(np.nanquantile(ductal, 0.75)))
        is_ductal = sub["author_top1_celltype"].astype(str).eq("Ductal Cells")
        ductal_region = ductal_high | is_ductal
        overlap = is_sig & ductal_region

        ax = axes[row, 0]
        ax.imshow(img, origin="upper", alpha=0.92)
        ax.scatter(
            sub.loc[~is_sig, "spatial_x_hires"],
            sub.loc[~is_sig, "spatial_y_hires"],
            c="#4a4a4a",
            s=11,
            linewidths=0,
            alpha=0.38,
            label="other spots",
        )
        ax.scatter(
            sub.loc[is_sig, "spatial_x_hires"],
            sub.loc[is_sig, "spatial_y_hires"],
            c="#c7221f",
            s=18,
            linewidths=0.20,
            edgecolors="#641010",
            alpha=0.96,
            label="DFSS spot p<0.05",
        )
        ax.set_title(
            f"{sample}: DFSS spot-level p<0.05 on H&E\n"
            f"Ductal Cells Cauchy p={float(meta['p_cauchy']):.3g}",
            fontsize=8,
        )
        style_he_axis(ax, sub)
        if row == 0:
            ax.legend(loc="upper left", frameon=True, fontsize=6, borderpad=0.25)

        ax = axes[row, 1]
        ax.imshow(img, origin="upper", alpha=0.92)
        ax.scatter(
            sub.loc[~ductal_region, "spatial_x_hires"],
            sub.loc[~ductal_region, "spatial_y_hires"],
            c="#4a4a4a",
            s=9,
            linewidths=0,
            alpha=0.25,
            label="other spots",
        )
        ax.scatter(
            sub.loc[ductal_region, "spatial_x_hires"],
            sub.loc[ductal_region, "spatial_y_hires"],
            c="#0f9e9a",
            s=14,
            linewidths=0,
            alpha=0.70,
            label="ductal-rich/top1",
        )
        ax.scatter(
            sub.loc[is_sig, "spatial_x_hires"],
            sub.loc[is_sig, "spatial_y_hires"],
            facecolors="none",
            edgecolors="#c7221f",
            s=30,
            linewidths=0.80,
            alpha=0.98,
            label="DFSS spot p<0.05",
        )
        ax.scatter(
            sub.loc[overlap, "spatial_x_hires"],
            sub.loc[overlap, "spatial_y_hires"],
            c="#9f1717",
            s=18,
            linewidths=0,
            alpha=0.98,
            label="overlap",
        )
        ax.set_title("DFSS spots at p<0.05 relative to ductal regions", fontsize=8)
        style_he_axis(ax, sub)
        if row == 0:
            ax.legend(loc="upper left", frameon=True, fontsize=6, borderpad=0.25)

    fig.suptitle(
        "Warner salivary gland: DFSS gsMap significant spots projected on H&E",
        fontsize=10,
    )
    out = FIG / "warner_dfss_spatial_projection_ductal_nominal_blocks_he"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)

def summarize_overlap(merged: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, sub in merged.groupby("sample_name", sort=False):
        ductal = sub["Ductal Cells"]
        is_ductal = sub.get("author_top1_celltype", pd.Series("", index=sub.index)).astype(str).eq("Ductal Cells")
        ductal_high = ductal >= max(0.20, float(np.nanquantile(ductal, 0.75)) if ductal.notna().any() else 1)
        high_risk = sub["z"] >= np.nanquantile(sub["z"], 0.85)
        valid = sub["z"].notna()
        rows.append(
            {
                "sample_name": sample,
                "n_spots_total": int(len(sub)),
                "n_spots_with_dfss_z": int(valid.sum()),
                "ductal_cauchy_p": float(selected.loc[selected["sample_name"] == sample, "p_cauchy"].iloc[0]),
                "mean_z_all_spots": float(sub.loc[valid, "z"].mean()),
                "mean_z_ductal_rich_or_top1": float(sub.loc[(ductal_high | is_ductal) & valid, "z"].mean()),
                "mean_z_non_ductal": float(sub.loc[~(ductal_high | is_ductal) & valid, "z"].mean()),
                "spearman_z_ductal_abundance": float(sub[["z", "Ductal Cells"]].corr(method="spearman").iloc[0, 1]),
                "n_high_dfss_z_top15pct": int((high_risk & valid).sum()),
                "n_high_dfss_z_and_ductal_rich_or_top1": int((high_risk & (ductal_high | is_ductal) & valid).sum()),
                "n_spot_nominal_p_lt_0.05_z_gt_0": int(((sub["p"] < 0.05) & (sub["z"] > 0) & valid).sum()),
                "n_spot_nominal_p_lt_0.05_z_gt_0_and_ductal_rich_or_top1": int(
                    ((sub["p"] < 0.05) & (sub["z"] > 0) & (ductal_high | is_ductal) & valid).sum()
                ),
            }
        )
    return pd.DataFrame(rows)

def main() -> None:
    sns.set_theme(style="white", font="DejaVu Sans")
    FIG.mkdir(parents=True, exist_ok=True)
    TABLE.mkdir(parents=True, exist_ok=True)

    selected = load_selected_blocks()
    manifest = pd.read_csv(MANIFEST, sep="\t", dtype={"block": str})
    blocks = []
    for sample in selected["sample_name"]:
        blocks.append(read_block(sample))
    merged = pd.concat(blocks, ignore_index=True)
    merged = add_metadata(merged, selected, manifest)

    merged_out = TABLE / "warner_dfss_spatial_projection_ductal_top_blocks_spot_table.tsv.gz"
    merged.to_csv(merged_out, sep="\t", index=False, compression="gzip")
    selected.to_csv(TABLE / "warner_dfss_spatial_projection_selected_ductal_blocks.tsv", sep="\t", index=False)

    overlap = summarize_overlap(merged, selected)
    overlap.to_csv(TABLE / "warner_dfss_spatial_projection_ductal_overlap_summary.tsv", sep="\t", index=False)

    plot_multiblock(merged, selected)
    plot_best_block_zoom(merged, selected)
    plot_nominal_compact(merged, selected)
    plot_he_nominal_projection(merged, selected)

    print("Selected blocks:")
    print(selected[["sample_name", "p_cauchy", "disease"]].to_string(index=False))
    print("Overlap summary:")
    print(overlap.to_string(index=False))
    print(f"Wrote figures to {FIG}")
    print(f"Wrote merged spot table to {merged_out}")

if __name__ == "__main__":
    main()
