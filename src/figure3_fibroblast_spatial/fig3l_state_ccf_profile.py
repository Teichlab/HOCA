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

ROOT = Path(f"{HOCA_DATA}/bin2cell/Gingiva")
OUT = ROOT / "current_analysis" / "CCF_EpiTop1_BM0_CTminus1" / "TNFRSF11B_FIB_full_axis"
FIG = OUT / "figures"
TAB = OUT / "tables"

CCF_PATH = ROOT / "current_analysis/BM_centered_CCF/tables/HG_PG1_cells_with_BM_centered_CCF.csv.gz"
TACCO_BASE = ROOT / "current_analysis/tacco_gingiva"
CCF_COL = "BM_centered_CCF_EpiTop1_BM0_CTminus1"

CELLTYPE_DISPLAY = "TNFRSF11B+ FIB"
CELLTYPE_CANDIDATES = [
    "TACCO_l4__TNFRSF11B+ FIB",
    "TACCO_l4__TNFRSF11B+ fib",
]

BIN_EDGES = np.linspace(-1.0, 1.0, 17)
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
MIN_CELLS_PER_MASK_BIN = 80

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

def h5ad_path(condition: str, tissue: str) -> Path:
    if condition not in ("HG", "PG1"):
        raise ValueError(condition)
    return (
        TACCO_BASE
        / condition
        / tissue
        / f"{tissue}_cdata_nuclei_loose_qc_tacco_gingiva_level3_level4.h5ad"
    )

def load_ccf() -> pd.DataFrame:
    ccf = pd.read_csv(CCF_PATH, usecols=["cell_id", "tissue", "condition", CCF_COL])
    ccf = ccf.rename(columns={CCF_COL: "CCF_EpiTop1_BM0_CTminus1"})
    ccf["condition"] = ccf["condition"].replace({"Healthy": "HG", "Periodontitis": "PG1"})
    ccf["cell_id"] = ccf["cell_id"].astype(str)
    ccf["CCF_EpiTop1_BM0_CTminus1"] = pd.to_numeric(ccf["CCF_EpiTop1_BM0_CTminus1"], errors="coerce")
    ccf = ccf[np.isfinite(ccf["CCF_EpiTop1_BM0_CTminus1"])].copy()
    ccf["CCF_EpiTop1_BM0_CTminus1"] = ccf["CCF_EpiTop1_BM0_CTminus1"].clip(-1, 1)
    ccf["CCF_bin"] = np.digitize(ccf["CCF_EpiTop1_BM0_CTminus1"], BIN_EDGES, right=False) - 1
    ccf.loc[ccf["CCF_EpiTop1_BM0_CTminus1"].ge(1), "CCF_bin"] = len(BIN_CENTERS) - 1
    ccf = ccf[ccf["CCF_bin"].between(0, len(BIN_CENTERS) - 1)].copy()
    ccf["CCF_bin_center"] = ccf["CCF_bin"].map(lambda i: float(BIN_CENTERS[int(i)]))
    return ccf

def read_probability(condition: str, tissue: str) -> tuple[pd.DataFrame, str]:
    path = h5ad_path(condition, tissue)
    if not path.exists():
        raise FileNotFoundError(path)
    a = ad.read_h5ad(path, backed="r")
    try:
        prob_col = next(c for c in CELLTYPE_CANDIDATES if c in a.obs.columns)
    except StopIteration as exc:
        available = [c for c in a.obs.columns if str(c).startswith("TACCO_l4__")]
        raise RuntimeError(f"No TNFRSF11B+ fib probability column found in {path}. Available L4 columns: {available}") from exc
    obs = a.obs[[prob_col]].copy()
    obs["cell_id"] = obs.index.astype(str)
    obs["condition"] = condition
    obs["tissue"] = tissue
    obs = obs.rename(columns={prob_col: "TNFRSF11B_FIB_probability"})
    obs["TNFRSF11B_FIB_probability"] = pd.to_numeric(obs["TNFRSF11B_FIB_probability"], errors="coerce").fillna(0.0)
    try:
        a.file.close()
    except Exception:
        pass
    return obs.reset_index(drop=True), prob_col

def load_probabilities() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    used_cols = []
    for condition, n_tissues in [("HG", 5), ("PG1", 4)]:
        for roi in range(1, n_tissues + 1):
            tissue = f"{condition}_tissue_{roi}"
            obs, prob_col = read_probability(condition, tissue)
            frames.append(obs)
            used_cols.append({"condition": condition, "tissue": tissue, "probability_column_used": prob_col})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(used_cols)

def summarize_by_mask_bin(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition, tissue, ccf_bin), sub in data.groupby(["condition", "tissue", "CCF_bin"], sort=True):
        if len(sub) < MIN_CELLS_PER_MASK_BIN:
            continue
        rows.append(
            {
                "condition": condition,
                "tissue": tissue,
                "CCF_bin": int(ccf_bin),
                "CCF_bin_center": float(BIN_CENTERS[int(ccf_bin)]),
                "n_cells_in_mask_bin": int(len(sub)),
                "mean_probability": float(sub["TNFRSF11B_FIB_probability"].mean()),
                "probability_mass": float(sub["TNFRSF11B_FIB_probability"].sum()),
            }
        )
    return pd.DataFrame(rows)

def summarize_by_condition(mask_bin: pd.DataFrame) -> pd.DataFrame:
    return (
        mask_bin.groupby(["condition", "CCF_bin", "CCF_bin_center"], sort=True)["mean_probability"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_probability_across_donors", "std": "sd", "count": "n_donors"})
        .assign(sem=lambda x: x["sd"] / np.sqrt(x["n_donors"].where(x["n_donors"] >= 2)))
    )

def summarize_all_masks(mask_bin: pd.DataFrame) -> pd.DataFrame:
    return (
        mask_bin.groupby(["CCF_bin", "CCF_bin_center"], sort=True)["mean_probability"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_probability_across_donors", "std": "sd", "count": "n_donors"})
        .assign(sem=lambda x: x["sd"] / np.sqrt(x["n_donors"].where(x["n_donors"] >= 2)))
    )

def zero_fill_mask_bins(mask_bin: pd.DataFrame) -> pd.DataFrame:
    full = pd.MultiIndex.from_product(
        [
            ["HG", "PG1"],
            [f"HG_tissue_{i}" for i in range(1, 6)] + [f"PG1_tissue_{i}" for i in range(1, 5)],
            range(len(BIN_CENTERS)),
        ],
        names=["condition", "tissue", "CCF_bin"],
    ).to_frame(index=False)
    full = full[
        full.apply(
            lambda r: (r["condition"] == "HG" and str(r["tissue"]).startswith("HG_"))
            or (r["condition"] == "PG1" and str(r["tissue"]).startswith("PG1_")),
            axis=1,
        )
    ].copy()
    full["CCF_bin_center"] = full["CCF_bin"].map(lambda i: float(BIN_CENTERS[int(i)]))
    merged = full.merge(mask_bin, on=["condition", "tissue", "CCF_bin", "CCF_bin_center"], how="left")
    merged["observed_passed_min_cells"] = merged["mean_probability"].notna()
    merged["mean_probability"] = merged["mean_probability"].fillna(0.0)
    merged["probability_mass"] = merged["probability_mass"].fillna(0.0)
    merged["n_cells_in_mask_bin"] = merged["n_cells_in_mask_bin"].fillna(0).astype(int)
    return merged

def summarize_zero_filled_by_condition(mask_bin_zero: pd.DataFrame) -> pd.DataFrame:
    return (
        mask_bin_zero.groupby(["condition", "CCF_bin", "CCF_bin_center"], sort=True)
        .agg(
            mean_probability_across_all_masks=("mean_probability", "mean"),
            sd=("mean_probability", "std"),
            n_total_donors=("mean_probability", "size"),
            n_observed_donors=("observed_passed_min_cells", "sum"),
        )
        .reset_index()
        .assign(sem=lambda x: x["sd"] / np.sqrt(x["n_total_donors"].where(x["n_total_donors"] >= 2)))
    )

def summarize_zero_filled_all_masks(mask_bin_zero: pd.DataFrame) -> pd.DataFrame:
    return (
        mask_bin_zero.groupby(["CCF_bin", "CCF_bin_center"], sort=True)
        .agg(
            mean_probability_across_all_masks=("mean_probability", "mean"),
            sd=("mean_probability", "std"),
            n_total_donors=("mean_probability", "size"),
            n_observed_donors=("observed_passed_min_cells", "sum"),
        )
        .reset_index()
        .assign(sem=lambda x: x["sd"] / np.sqrt(x["n_total_donors"].where(x["n_total_donors"] >= 2)))
    )

def plot_line(condition_bin: pd.DataFrame) -> None:
    colors = {"HG": "#4C78A8", "PG1": "#D45B43"}
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for condition in ["HG", "PG1"]:
        sub = condition_bin[condition_bin["condition"].eq(condition)].sort_values("CCF_bin_center")
        if sub.empty:
            continue
        x = sub["CCF_bin_center"].to_numpy(float)
        y = sub["mean_probability_across_donors"].to_numpy(float)
        sem = sub["sem"].to_numpy(float)
        ax.plot(x, y, marker="o", lw=1.9, color=colors[condition], label=condition)
        ax.fill_between(x, y - sem, y + sem, color=colors[condition], alpha=0.18, lw=0)
        for xi, yi, ni in zip(x, y, sub["n_donors"]):
            if ni < (5 if condition == "HG" else 4):
                ax.text(xi, yi, f"n={int(ni)}", fontsize=6, ha="center", va="bottom", color=colors[condition])
    ax.axvline(0, color="black", lw=1.0, alpha=0.7)
    ax.text(0.01, 0.98, "BM", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(-0.98, 0.98, "CT deep", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(0.98, 0.98, "EpiTop", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("CCF (CT deep -1, BM 0, EpiTop +1)")
    ax.set_ylabel("Mean TACCO probability")
    ax.set_title(f"{CELLTYPE_DISPLAY} probability along CCF")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(frameon=False, title="")
    fig.tight_layout()
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line.pdf", bbox_inches="tight")
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line.png", dpi=320, bbox_inches="tight")
    plt.close(fig)

def plot_combined_all_masks(mask_bin: pd.DataFrame, all_bin: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for tissue, sub in mask_bin.groupby("tissue", sort=True):
        sub = sub.sort_values("CCF_bin_center")
        ax.plot(
            sub["CCF_bin_center"],
            sub["mean_probability"],
            color="#BDBDBD",
            lw=0.7,
            alpha=0.45,
            zorder=1,
        )
    all_bin = all_bin.sort_values("CCF_bin_center")
    x = all_bin["CCF_bin_center"].to_numpy(float)
    y = all_bin["mean_probability_across_donors"].to_numpy(float)
    sem = all_bin["sem"].to_numpy(float)
    ax.plot(x, y, marker="o", lw=2.2, color="#7B4EA3", label="HG + PG1 masks", zorder=3)
    ax.fill_between(x, y - sem, y + sem, color="#7B4EA3", alpha=0.22, lw=0, zorder=2)
    for xi, yi, ni in zip(x, y, all_bin["n_donors"]):
        if ni < 9:
            ax.text(xi, yi, f"n={int(ni)}", fontsize=6, ha="center", va="bottom", color="#7B4EA3")
    ax.axvline(0, color="black", lw=1.0, alpha=0.7)
    ax.text(0.01, 0.98, "BM", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(-0.98, 0.98, "CT deep", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(0.98, 0.98, "EpiTop", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("CCF (CT deep -1, BM 0, EpiTop +1)")
    ax.set_ylabel("Mean TACCO probability")
    ax.set_title(f"{CELLTYPE_DISPLAY} probability across CCF, all masks")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(frameon=False, title="")
    fig.tight_layout()
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line_all_masks_combined.pdf", bbox_inches="tight")
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line_all_masks_combined.png", dpi=320, bbox_inches="tight")
    plt.close(fig)

def plot_zero_filled_condition(condition_zero: pd.DataFrame) -> None:
    colors = {"HG": "#4C78A8", "PG1": "#D45B43"}
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    for condition in ["HG", "PG1"]:
        sub = condition_zero[condition_zero["condition"].eq(condition)].sort_values("CCF_bin_center")
        x = sub["CCF_bin_center"].to_numpy(float)
        y = sub["mean_probability_across_all_masks"].to_numpy(float)
        sem = sub["sem"].to_numpy(float)
        ax.plot(x, y, marker="o", lw=2.0, color=colors[condition], label=f"{condition}, zeros included")
        ax.fill_between(x, y - sem, y + sem, color=colors[condition], alpha=0.17, lw=0)
        total = int(sub["n_total_donors"].iloc[0]) if not sub.empty else 0
        for xi, yi, obs in zip(x, y, sub["n_observed_donors"]):
            if int(obs) < total:
                ax.text(xi, yi, f"{int(obs)}/{total}", fontsize=6, ha="center", va="bottom", color=colors[condition])
    ax.axvline(0, color="black", lw=1.0, alpha=0.7)
    ax.text(0.01, 0.98, "BM", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(-0.98, 0.98, "CT deep", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(0.98, 0.98, "EpiTop", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("CCF (CT deep -1, BM 0, EpiTop +1)")
    ax.set_ylabel("Mean TACCO probability, zeros included")
    ax.set_title(f"{CELLTYPE_DISPLAY} probability along CCF")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(frameon=False, title="")
    fig.tight_layout()
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line_zero_filled.pdf", bbox_inches="tight")
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line_zero_filled.png", dpi=320, bbox_inches="tight")
    plt.close(fig)

def plot_zero_filled_all_masks(all_zero: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    x = all_zero["CCF_bin_center"].to_numpy(float)
    y = all_zero["mean_probability_across_all_masks"].to_numpy(float)
    sem = all_zero["sem"].to_numpy(float)
    ax.plot(x, y, marker="o", lw=2.2, color="#7B4EA3", label="HG + PG1, zeros included")
    ax.fill_between(x, y - sem, y + sem, color="#7B4EA3", alpha=0.22, lw=0)
    for xi, yi, obs, total in zip(x, y, all_zero["n_observed_donors"], all_zero["n_total_donors"]):
        if int(obs) < int(total):
            ax.text(xi, yi, f"{int(obs)}/{int(total)}", fontsize=6, ha="center", va="bottom", color="#7B4EA3")
    ax.axvline(0, color="black", lw=1.0, alpha=0.7)
    ax.text(0.01, 0.98, "BM", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(-0.98, 0.98, "CT deep", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8)
    ax.text(0.98, 0.98, "EpiTop", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=8)
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("CCF (CT deep -1, BM 0, EpiTop +1)")
    ax.set_ylabel("Mean TACCO probability, zeros included")
    ax.set_title(f"{CELLTYPE_DISPLAY} probability across CCF, all masks")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.legend(frameon=False, title="")
    fig.tight_layout()
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line_all_masks_zero_filled.pdf", bbox_inches="tight")
    fig.savefig(FIG / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_line_all_masks_zero_filled.png", dpi=320, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    ccf = load_ccf()
    probs, used_cols = load_probabilities()
    data = ccf.merge(probs, on=["cell_id", "tissue", "condition"], how="inner")
    mask_bin = summarize_by_mask_bin(data)
    condition_bin = summarize_by_condition(mask_bin)
    all_bin = summarize_all_masks(mask_bin)
    mask_bin_zero = zero_fill_mask_bins(mask_bin)
    condition_zero = summarize_zero_filled_by_condition(mask_bin_zero)
    all_zero = summarize_zero_filled_all_masks(mask_bin_zero)
    data.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_cells_with_full_CCF.csv.gz", index=False)
    used_cols.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_probability_column_used.csv", index=False)
    mask_bin.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_by_mask_bin.csv", index=False)
    condition_bin.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_by_condition_bin.csv", index=False)
    all_bin.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_all_masks_combined_by_bin.csv", index=False)
    mask_bin_zero.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_by_mask_bin_zero_filled.csv", index=False)
    condition_zero.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_by_condition_bin_zero_filled.csv", index=False)
    all_zero.to_csv(TAB / "HG_PG1_TNFRSF11B_FIB_full_CCF_probability_all_masks_zero_filled_by_bin.csv", index=False)
    plot_line(condition_bin)
    plot_combined_all_masks(mask_bin, all_bin)
    plot_zero_filled_condition(condition_zero)
    plot_zero_filled_all_masks(all_zero)
    readme = f"""# TNFRSF11B+ FIB full CCF line

Full-axis `-1 to +1` CCF line plot for `{CELLTYPE_DISPLAY}`.

Coordinate convention:

- `-1`: deep connective tissue boundary / CT deep
- `0`: basement membrane / BM
- `+1`: epithelial surface / EpiTop

The TACCO probability column used per sample is recorded in
`tables/HG_PG1_TNFRSF11B_FIB_probability_column_used.csv`.
"""
    (OUT / "README.md").write_text(readme)
    print(f"Wrote {OUT}")

if __name__ == "__main__":
    main()
