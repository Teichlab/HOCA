#!/usr/bin/env python3

from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")
BASE = ROOT / "current_analysis" / "CCF_EpiTop1_BM0_CTminus1" / "fibro_CT_side_biological_display"
TAB = BASE / "tables"
FIG = BASE / "figures"

CCF_PATH = ROOT / "current_analysis/BM_centered_CCF/tables/HG_PG1_cells_with_BM_centered_CCF.csv.gz"
TACCO_BASE = ROOT / "current_analysis/tacco_gingiva"
CCF_COL = "BM_centered_CCF_EpiTop1_BM0_CTminus1"
N_HG_TISSUES = 5
OUT_STEM = "CT_side_all_fibroblast_weighted_distance_to_BM_violin"

PALETTE = {
    "TNFRSF11B+ fib": "#7B4EA3",
    "CXCL6+ fib": "#B56C5E",
    "PRSS35+ fib": "#4EA7B7",
    "ASIP+ fib": "#D49A2A",
    "Peri-epithelial fib": "#4AAE79",
    "Perivascular fib": "#9E7BB5",
    "Stress-responsive fib": "#E39C37",
    "Universal fib": "#8EA4B6",
    "Inflammatory fib": "#C43C39",
    "Antigen-presenting fib": "#4F6FAE",
    "CCL21+ FRC-like fib": "#2F8F83",
    "Perineural fib": "#8A9466",
    "WNT16+ fib": "#8F2D2E",
    "CTHRC1+ myofib": "#C95D63",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

def h5ad_path(tissue: str) -> Path:
    return (
        TACCO_BASE
        / "HG"
        / tissue
        / f"{tissue}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad"
    )

def load_ccf() -> pd.DataFrame:
    ccf = pd.read_csv(CCF_PATH, usecols=["cell_id", "tissue", "condition", CCF_COL])
    ccf["condition"] = ccf["condition"].replace({"Healthy": "HG", "Periodontitis": "PG1"})
    ccf["cell_id"] = ccf["cell_id"].astype(str)
    ccf[CCF_COL] = pd.to_numeric(ccf[CCF_COL], errors="coerce")
    return ccf[np.isfinite(ccf[CCF_COL])].copy()

def load_fib_probabilities() -> pd.DataFrame:
    frames = []
    for roi in range(1, N_HG_TISSUES + 1):
        tissue = f"HG_tissue_{roi}"
        path = h5ad_path(tissue)
        if not path.exists():
            raise FileNotFoundError(path)
        a = ad.read_h5ad(path, backed="r")
        cols = [c for c in a.obs.columns if str(c).startswith("TACCO_l4__") and "fib" in str(c).lower()]
        obs = a.obs[cols].copy()
        obs["cell_id"] = obs.index.astype(str)
        obs["tissue"] = tissue
        obs["condition"] = "HG"
        try:
            a.file.close()
        except Exception:
            pass
        frames.append(obs.reset_index(drop=True))
    probs = pd.concat(frames, ignore_index=True)
    for col in [c for c in probs.columns if c.startswith("TACCO_l4__")]:
        probs[col] = pd.to_numeric(probs[col], errors="coerce").fillna(0.0)
    return probs

def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x = x[ok]
    w = w[ok]
    if len(x) == 0 or w.sum() <= 0:
        return np.nan
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, x))

def summarize(df: pd.DataFrame, celltypes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = df["distance_from_BM_CCF"].to_numpy(float)
    rows = []
    mask_rows = []
    for ct in celltypes:
        col = f"TACCO_l4__{ct}"
        w = df[col].to_numpy(float)
        mass = float(np.nansum(w))
        display = ct
        rows.append(
            {
                "condition": "HG",
                "celltype": ct,
                "display_name": display,
                "probability_mass": mass,
                "weighted_mean_distance_from_BM_CCF": float(np.nansum(x * w) / mass) if mass > 0 else np.nan,
                "weighted_median_distance_from_BM_CCF": weighted_quantile(x, w, 0.50),
                "weighted_q25_distance_from_BM_CCF": weighted_quantile(x, w, 0.25),
                "weighted_q75_distance_from_BM_CCF": weighted_quantile(x, w, 0.75),
                "fraction_mass_within_0p125_CCF_from_BM": float(np.nansum(w[x <= 0.125]) / mass) if mass > 0 else np.nan,
                "fraction_mass_within_0p25_CCF_from_BM": float(np.nansum(w[x <= 0.25]) / mass) if mass > 0 else np.nan,
            }
        )
        for tissue, sub in df.groupby("tissue"):
            xs = sub["distance_from_BM_CCF"].to_numpy(float)
            ws = sub[col].to_numpy(float)
            sub_mass = float(np.nansum(ws))
            mask_rows.append(
                {
                    "condition": "HG",
                    "tissue": tissue,
                    "celltype": ct,
                    "display_name": display,
                    "probability_mass": sub_mass,
                    "weighted_mean_distance_from_BM_CCF": float(np.nansum(xs * ws) / sub_mass) if sub_mass > 0 else np.nan,
                    "weighted_median_distance_from_BM_CCF": weighted_quantile(xs, ws, 0.50),
                    "weighted_q25_distance_from_BM_CCF": weighted_quantile(xs, ws, 0.25),
                    "weighted_q75_distance_from_BM_CCF": weighted_quantile(xs, ws, 0.75),
                    "fraction_mass_within_0p125_CCF_from_BM": float(np.nansum(ws[xs <= 0.125]) / sub_mass)
                    if sub_mass > 0
                    else np.nan,
                    "fraction_mass_within_0p25_CCF_from_BM": float(np.nansum(ws[xs <= 0.25]) / sub_mass)
                    if sub_mass > 0
                    else np.nan,
                }
            )
    summary = pd.DataFrame(rows).sort_values("weighted_median_distance_from_BM_CCF", na_position="last")
    by_mask = pd.DataFrame(mask_rows)
    return summary, by_mask

def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    ccf = load_ccf()
    probs = load_fib_probabilities()
    df = ccf.merge(probs, on=["cell_id", "tissue", "condition"], how="inner")
    fib_cols = [c for c in df.columns if c.startswith("TACCO_l4__")]
    celltypes = [c.replace("TACCO_l4__", "") for c in fib_cols]
    df = df[df["condition"].eq("HG")].copy()
    df = df[df[CCF_COL].le(0)].copy()
    df["distance_from_BM_CCF"] = -df[CCF_COL].clip(-1, 0)

    summary, by_mask = summarize(df, celltypes)
    summary.to_csv(TAB / f"{OUT_STEM}_global_summary_all_types.csv", index=False)
    by_mask.to_csv(TAB / f"{OUT_STEM}_by_mask_summary_all_types.csv", index=False)

    plot_summary = summary[summary["probability_mass"] > 0].copy()
    order = plot_summary["celltype"].tolist()

    fig_h = max(4.3, 0.38 * len(order) + 1.0)
    fig, ax = plt.subplots(figsize=(5.4, fig_h))
    ax.axvspan(0, 0.125, color="#efe7f6", alpha=0.75, lw=0)
    ax.axvline(0.125, color="#7B4EA3", lw=0.8, ls="--", alpha=0.7)
    ax.axvline(0.25, color="0.55", lw=0.7, ls=":", alpha=0.8)

    rng = np.random.default_rng(29)
    max_width = 0.38 * 0.70
    violin_rows = []
    for yi, celltype in enumerate(order):
        display = celltype
        color = PALETTE.get(display, "#4D4D4D")
        col = f"TACCO_l4__{celltype}"
        x = df["distance_from_BM_CCF"].to_numpy(float)
        w = df[col].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
        x = x[ok]
        w = w[ok]
        if len(x) < 5 or w.sum() <= 0:
            continue

        g = plot_summary[plot_summary["celltype"].eq(celltype)].iloc[0]
        q25 = float(g["weighted_q25_distance_from_BM_CCF"])
        med = float(g["weighted_median_distance_from_BM_CCF"])
        q75 = float(g["weighted_q75_distance_from_BM_CCF"])
        if not np.isfinite(q25) or not np.isfinite(q75):
            continue
        if q75 <= q25:
            q75 = min(1.0, q25 + 0.04)
        draw_grid = np.linspace(q25, q75, 100)

        kde = gaussian_kde(x, weights=w, bw_method=0.16)
        density = kde(draw_grid)
        width = density / np.nanmax(density) * max_width if np.nanmax(density) > 0 else density
        width[0] = 0.0
        width[-1] = 0.0

        ax.fill_between(draw_grid, yi - width, yi + width, color=color, alpha=0.74, linewidth=0, zorder=2)
        ax.plot(draw_grid, yi + width, color=color, lw=0.6, alpha=0.96, zorder=3)
        ax.plot(draw_grid, yi - width, color=color, lw=0.6, alpha=0.96, zorder=3)
        ax.plot([q25, q75], [yi, yi], color="white", lw=2.2, zorder=5, solid_capstyle="round")
        ax.plot([q25, q75], [yi, yi], color=color, lw=0.85, zorder=6, solid_capstyle="round")
        ax.scatter([med], [yi], marker="D", s=31, color=color, edgecolor="white", linewidth=0.45, zorder=7)

        sub = by_mask[(by_mask["celltype"].eq(celltype)) & (by_mask["probability_mass"] > 0)]
        jitter = rng.normal(0, 0.055, len(sub))
        ax.scatter(
            sub["weighted_median_distance_from_BM_CCF"],
            np.full(len(sub), yi) + jitter,
            s=10,
            color="black",
            alpha=0.18,
            edgecolors="none",
            zorder=4,
        )
        violin_rows.append(
            {
                "condition": "HG",
                "celltype": celltype,
                "display_name": display,
                "q25": q25,
                "median": med,
                "q75": q75,
                "violin_width_matches": "weighted_q25_to_q75",
            }
        )

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlim(-0.015, 1.0)
    ax.set_xlabel("Probability-weighted distance from BM (CCF units)")
    ax.set_title("BM proximity of all fibroblast programs in healthy gingiva")
    ax.grid(axis="x", color="0.9", lw=0.5)
    ax.text(0.005, -0.72, "BM-proximal", color="#7B4EA3", fontsize=6, ha="left", va="center")
    fig.tight_layout()
    fig.savefig(FIG / f"{OUT_STEM}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{OUT_STEM}.png", dpi=350, bbox_inches="tight")
    fig.savefig(FIG / f"{OUT_STEM}.jpg", dpi=350, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    pd.DataFrame(violin_rows).to_csv(TAB / f"{OUT_STEM}_violin_summary_plotted_types.csv", index=False)
    print(FIG / f"{OUT_STEM}.pdf")

if __name__ == "__main__":
    main()
