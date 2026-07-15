#!/usr/bin/env python3

"""Compare the DFSS-Ductal scDRS/MAGMA gene priority with the gsMap spatial genes.

gsMap does not report scDRS-like per-gene disease contributions, so the genes whose
gsMap latent-to-gene marker scores are enriched in DFSS-significant, ductal-rich spots
are summarised first, then compared with the scDRS-aligned DFSS-Ductal gene priorities.
"""

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

FIG5 = Path(
    f"{HOCA_DATA}/scDRS/analyses/"
    "figure5_gwas_integration"
)
WARNER = Path(
    f"{HOCA_DATA}/scDRS/analyses/"
    "gsmap_warner_salivary_dfss"
)
SC_DRS_ALL = FIG5 / "tables/scdrs_c3_focus_gene_contributions.all.tsv.gz"
SPOT_TABLE = WARNER / "results/summary/warner_dfss_spatial_projection_ductal_top_blocks_spot_table.tsv.gz"
BLOCKS = WARNER / "results/summary/warner_dfss_spatial_projection_selected_ductal_blocks.tsv"
QUICK = WARNER / "results/quick_mode"
OUT_TABLE = FIG5 / "tables/dfss_ductal_scdrs_gsmap_gene_concordance.tsv"
OUT_BLOCK_TABLE = FIG5 / "tables/dfss_ductal_gsmap_spatial_gene_scores.by_block.tsv.gz"
OUT_FIG = FIG5 / "figures/dfss_ductal_scdrs_gsmap_gene_concordance_dotplot"

def rank01(x: pd.Series, ascending: bool = True) -> pd.Series:
    x = pd.to_numeric(x, errors="coerce")
    out = pd.Series(np.nan, index=x.index, dtype=float)
    valid = x.dropna()
    if len(valid) <= 1:
        out.loc[valid.index] = 1.0
        return out
    r = valid.rank(method="average", ascending=ascending)
    out.loc[valid.index] = (r - 1) / (len(valid) - 1)
    return out

def corr_rows_with_vector(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    y = y.astype("float32")
    y = y - np.nanmean(y)
    x = x.astype("float32")
    x = x - np.nanmean(x, axis=1, keepdims=True)
    num = np.nansum(x * y[None, :], axis=1)
    den = np.sqrt(np.nansum(x * x, axis=1) * np.nansum(y * y))
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den

def score_block(sample: str, spot_meta: pd.DataFrame) -> pd.DataFrame:
    feather = (
        QUICK
        / sample
        / "fine"
        / "glide_dfss_eur"
        / sample
        / "latent_to_gene"
        / f"{sample}_gene_marker_score.feather"
    )
    if not feather.exists():
        raise FileNotFoundError(feather)

    marker = pd.read_feather(feather)
    marker = marker.rename(columns={marker.columns[0]: "gene_symbol"})
    marker["gene_symbol"] = marker["gene_symbol"].astype(str).str.upper()

    spot_meta = spot_meta.set_index("spot")
    spot_cols = [c for c in marker.columns[1:] if c in spot_meta.index]
    meta = spot_meta.loc[spot_cols].copy()
    if len(spot_cols) < 100:
        raise ValueError(f"{sample}: only {len(spot_cols)} overlapping spots")

    ductal = pd.to_numeric(meta["Ductal Cells"], errors="coerce")
    ductal_threshold = max(0.20, float(np.nanquantile(ductal, 0.75)))
    ductal_region = ductal.ge(ductal_threshold) | meta["author_top1_celltype"].astype(str).eq("Ductal Cells")
    sig = pd.to_numeric(meta["p"], errors="coerce").lt(0.05) & pd.to_numeric(meta["z"], errors="coerce").gt(0)
    sig_ductal = sig & ductal_region
    bg = ~sig_ductal & pd.to_numeric(meta["z"], errors="coerce").notna()

    if sig_ductal.sum() < 5:
        raise ValueError(f"{sample}: too few significant ductal spots ({int(sig_ductal.sum())})")

    x = marker[spot_cols].to_numpy(dtype="float32")
    sig_mask = sig_ductal.to_numpy()
    bg_mask = bg.to_numpy()
    z = pd.to_numeric(meta["z"], errors="coerce").to_numpy(dtype="float32")
    ductal_vals = ductal.to_numpy(dtype="float32")

    mean_sig = np.nanmean(x[:, sig_mask], axis=1)
    mean_bg = np.nanmean(x[:, bg_mask], axis=1)
    delta = mean_sig - mean_bg
    corr_z = corr_rows_with_vector(x, z)
    corr_ductal = corr_rows_with_vector(x, ductal_vals)

    out = pd.DataFrame(
        {
            "gene_symbol": marker["gene_symbol"],
            "sample_name": sample,
            "n_spots": len(spot_cols),
            "n_sig_ductal_spots": int(sig_mask.sum()),
            "n_background_spots": int(bg_mask.sum()),
            "gsmap_marker_mean_sig_ductal": mean_sig,
            "gsmap_marker_mean_background": mean_bg,
            "gsmap_marker_delta_sig_ductal": delta,
            "gsmap_marker_corr_dfss_z": corr_z,
            "gsmap_marker_corr_ductal_abundance": corr_ductal,
        }
    )
    return out

def load_gsmap_scores() -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = pd.read_csv(BLOCKS, sep="\t")
    nominal_samples = selected.loc[selected["p_cauchy"] < 0.05, "sample_name"].astype(str).tolist()
    spots = pd.read_csv(SPOT_TABLE, sep="\t")
    parts = []
    for sample in nominal_samples:
        parts.append(score_block(sample, spots[spots["sample_name"] == sample].copy()))
    block_scores = pd.concat(parts, ignore_index=True)

    combined = (
        block_scores.groupby("gene_symbol", as_index=False)
        .agg(
            n_blocks=("sample_name", "nunique"),
            total_sig_ductal_spots=("n_sig_ductal_spots", "sum"),
            gsmap_delta_mean=("gsmap_marker_delta_sig_ductal", "mean"),
            gsmap_delta_max=("gsmap_marker_delta_sig_ductal", "max"),
            gsmap_corr_dfss_z_mean=("gsmap_marker_corr_dfss_z", "mean"),
            gsmap_corr_dfss_z_max=("gsmap_marker_corr_dfss_z", "max"),
            gsmap_corr_ductal_mean=("gsmap_marker_corr_ductal_abundance", "mean"),
        )
    )
    combined["gsmap_delta_percentile"] = rank01(combined["gsmap_delta_mean"], ascending=True)
    combined["gsmap_corr_z_percentile"] = rank01(combined["gsmap_corr_dfss_z_mean"], ascending=True)
    combined["gsmap_spatial_gene_support"] = (
        combined["gsmap_delta_percentile"] + combined["gsmap_corr_z_percentile"]
    ) / 2
    combined["gsmap_spatial_gene_support_percentile"] = rank01(
        combined["gsmap_spatial_gene_support"], ascending=True
    )
    return block_scores, combined

def load_scdrs_dfss_ductal() -> pd.DataFrame:
    dt = pd.read_csv(SC_DRS_ALL, sep="\t")
    sub = dt[(dt["trait"] == "glide_dfss_eur") & (dt["cell_type"] == "Ductal")].copy()
    if sub.empty:
        raise SystemExit("No scDRS DFSS-Ductal rows found")
    sub["gene_symbol"] = sub["gene_symbol"].astype(str).str.upper()
    sub["scdrs_priority_percentile"] = rank01(sub["scdrs_aligned_c3_gene_priority"], ascending=True)
    keep = [
        "gene_symbol",
        "gene_name",
        "ZSTAT",
        "P",
        "magma_neglog10p",
        "c3_specificity",
        "c3_specificity_percentile_all_genes",
        "scdrs_aligned_c3_gene_priority",
        "scdrs_aligned_priority_fraction",
        "scdrs_priority_percentile",
        "rank_in_pair",
        "scdrs_assoc_mcz",
        "scdrs_assoc_mcp",
    ]
    return sub[keep].copy()

def build_concordance() -> tuple[pd.DataFrame, pd.DataFrame]:
    block_scores, gsmap = load_gsmap_scores()
    scdrs = load_scdrs_dfss_ductal()
    merged = scdrs.merge(gsmap, on="gene_symbol", how="inner")
    merged["joint_scdrs_gsmap_score"] = (
        merged["scdrs_priority_percentile"]
        + merged["gsmap_spatial_gene_support_percentile"]
        + rank01(merged["magma_neglog10p"], ascending=True)
    ) / 3
    merged = merged.sort_values(
        ["joint_scdrs_gsmap_score", "scdrs_aligned_c3_gene_priority", "gsmap_spatial_gene_support"],
        ascending=[False, False, False],
    )
    merged["rank_joint"] = np.arange(1, len(merged) + 1)
    return block_scores, merged

def plot_concordance(dt: pd.DataFrame, top_n: int = 24) -> None:
    top = dt.head(top_n).copy()
    top["gene_symbol"] = pd.Categorical(top["gene_symbol"], top["gene_symbol"].iloc[::-1], ordered=True)
    plot_df = top.melt(
        id_vars=["gene_symbol", "magma_neglog10p", "joint_scdrs_gsmap_score"],
        value_vars=[
            "scdrs_priority_percentile",
            "gsmap_spatial_gene_support_percentile",
            "c3_specificity_percentile_all_genes",
        ],
        var_name="evidence",
        value_name="percentile",
    )
    label = {
        "scdrs_priority_percentile": "scDRS-MAGMA\nDuctal priority",
        "gsmap_spatial_gene_support_percentile": "Warner gsMap\nspatial support",
        "c3_specificity_percentile_all_genes": "Healthy ref\nDuctal specificity",
    }
    plot_df["evidence"] = plot_df["evidence"].map(label)

    sns.set_theme(style="white", font="DejaVu Sans")
    plt.figure(figsize=(7.0, max(5.0, 0.22 * top_n + 1.4)))
    ax = sns.scatterplot(
        data=plot_df,
        x="evidence",
        y="gene_symbol",
        hue="percentile",
        size="magma_neglog10p",
        sizes=(20, 130),
        palette=sns.color_palette("rocket_r", as_cmap=True),
        edgecolor="#333333",
        linewidth=0.25,
    )
    ax.set_title("DFSS-Ductal candidate genes: scDRS/MAGMA vs Warner gsMap", fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, title="")
    plt.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG.with_suffix(".pdf"), bbox_inches="tight")
    plt.savefig(OUT_FIG.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()

def main() -> None:
    OUT_TABLE.parent.mkdir(parents=True, exist_ok=True)
    block_scores, merged = build_concordance()
    block_scores.to_csv(OUT_BLOCK_TABLE, sep="\t", index=False, compression="gzip")
    merged.to_csv(OUT_TABLE, sep="\t", index=False)
    plot_concordance(merged)

    top = merged.head(20)
    top_scdrs = set(merged.nsmallest(50, "rank_in_pair")["gene_symbol"])
    top_gsmap = set(merged.nlargest(50, "gsmap_spatial_gene_support")["gene_symbol"])
    print(f"Wrote block-level gsMap gene scores: {OUT_BLOCK_TABLE}")
    print(f"Wrote concordance table: {OUT_TABLE}")
    print(f"Wrote figure: {OUT_FIG.with_suffix('.pdf')}")
    print(f"Top50 scDRS vs top50 gsMap overlap: {len(top_scdrs & top_gsmap)} genes")
    print(top[[
        "rank_joint",
        "gene_symbol",
        "magma_neglog10p",
        "scdrs_aligned_c3_gene_priority",
        "gsmap_spatial_gene_support_percentile",
        "gsmap_delta_mean",
        "gsmap_corr_dfss_z_mean",
    ]].to_string(index=False))

if __name__ == "__main__":
    main()
