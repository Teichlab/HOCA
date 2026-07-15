#!/usr/bin/env python

"""Redraw tier_3 x Disease_level4 composition dotplot for Figure 1 QC."""

from __future__ import annotations

import os
import math
import textwrap
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

import sys
_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
from hnscc_subtype_map import hnscc_subtype


HOCA_DATA = os.environ.get("HOCA_DATA", "data")

ROOT = Path(f"{HOCA_DATA}/h5ad")

OUT = ROOT / "Figure1_QC"

JOINT_H5AD = (
    Path(f"{HOCA_DATA}/reference_mapping_outputs")
    / "Disease_scANVI_healthy_joint_full"
    / "joint_full_all_features_all_obs.h5ad"
)

MISSING = {"", "na", "nan", "none", "unknown", "not available", "n/a", "missing"}

def setup_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 180,
            "savefig.dpi": 450,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.edgecolor": "#2F2F2F",
            "xtick.color": "#272727",
            "ytick.color": "#272727",
            "axes.titleweight": "bold",
        }
    )

def clean_value(value) -> str:
    if pd.isna(value):
        return "Missing"
    text = str(value).strip()
    if text.lower() in MISSING:
        return "Missing"
    return text

def clean_series(series: pd.Series) -> pd.Series:
    out = series.astype("string").fillna("Missing").str.strip()
    out = out.mask(out.str.lower().isin(MISSING), "Missing")
    return out

def normalize_tissue(value: str) -> str:
    text = clean_value(value)
    if text.lower() in {"palatine tonsil", "palatine tonsils"}:
        return "Tonsil"
    return text

def wrap_label(label: str, width: int) -> str:
    label = clean_value(label)
    if len(label) <= width:
        return label
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False))

def read_obs_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    with h5py.File(path, "r") as handle:
        obs = handle["obs"]
        n_obs = obs["_index"].shape[0]
        for col in columns:
            if col not in obs:
                data[col] = pd.Series(pd.array([pd.NA] * n_obs, dtype="string"))
                continue
            obj = obs[col]
            if isinstance(obj, h5py.Group) and {"codes", "categories"}.issubset(obj.keys()):
                codes = obj["codes"][:]
                cats = [
                    x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
                    for x in obj["categories"][:]
                ]
                data[col] = pd.Series(pd.Categorical.from_codes(codes, cats))
            else:
                arr = obj[:] if not isinstance(obj, h5py.Group) else obj["values"][:]
                if arr.dtype.kind in {"S", "O", "U"}:
                    arr = np.array(
                        [x.decode("utf-8", "replace") if isinstance(x, bytes) else x for x in arr],
                        dtype=object,
                    )
                data[col] = pd.Series(arr)
    return pd.DataFrame(data)

def darken_rgba(colors: np.ndarray, factor: float = 0.62) -> np.ndarray:
    out = np.array(colors, copy=True)
    out[:, :3] *= factor
    out[:, 3] = 0.96
    return out


OBS_COLUMNS = [
    "source",
    "sampled_site_condition",
    "tier_3",
    "tissue",
    "Disease_level4",
    "dataset_name",
    "donor_id",
    "sample_batch",
]

TIER3_MERGE_LABELS = {
    "Pharyngeal Tongue (Post 1/3)": "Posterior Tongue (Post 1/3)",
}

TIER3_ORDER_TOP_TO_BOTTOM = [
    "Tooth & Supporting Periodontium",
    "Oral Mucosa",
    "Oral Tongue (Ant 2/3)",
    "Salivary Glands",
    "Soft Palate",
    "Posterior Tongue (Post 1/3)",
    "Tonsils & Waldeyer's Ring",
    "Pharyngeal Mucosa",
    "Larynx",
]

HEALTHY_DISEASE_LEVEL4 = {
    "normal",
    "obstructive sleep apnea syndrome",
    "sleep apnea syndrome",
    "sleep apnoea syndrome",
}

PRIORITY_DISEASE_ORDER = [
    "Healthy",
    "Caries",
    "Pulpitis",
    "Apical Periodontitis",
    "Periodontitis",
    "Gingivitis",
    "OSCC",
    "Oral Leukoplakia",
    "Leukoplakia",
    "Oral Lichen Planus",
    "OLP",
    "Oral Submucosal Fibrosis",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Sjogren's Disease",
    "Sjogren",
    "Sicca Syndrome",
    "Sicca",
    "Chronic Sialadenitis",
    "Pleomorphic Adenoma",
    "Adenoid Cystic Carcinoma",
    "ACC",
    "OPSCC",
    "Tonsillitis",
]

DISEASE_DISPLAY_LABELS = {
    "Oral Leukoplakia": "Leukoplakia",
    "Oral Lichen Planus": "OLP",
    "Oral Submucosal Fibrosis": "OSF",
    "Apical Periodontitis": "Apical PD",
    "Sjogren's Disease": "Sjogren",
    "Sjogren": "Sjogren",
    "Sicca Syndrome": "Sicca",
    "Chronic Sialadenitis": "Chronic Sial.",
    "Pleomorphic Adenoma": "PA",
    "Adenoid Cystic Carcinoma": "ACC",
}

SIZE_BASE = 38

SIZE_RANGE = 270

SIZE_POWER = 1.14

DOT_LOW_COLOR = "#B9DDE5"

DOT_HIGH_COLOR = "#8B2F5F"

DOT_CMAP = LinearSegmentedColormap.from_list(
    "hoca_tier3_disease_soft_duotone",
    [DOT_LOW_COLOR, DOT_HIGH_COLOR],
)

def recode_disease_level4(value: str, dataset: str = "Missing", tissue: str = "Missing") -> str:
    text = clean_value(value)
    lower = text.lower()
    if lower in HEALTHY_DISEASE_LEVEL4 or "papillomatosis" in lower:
        return "Healthy"
    if lower == "hnscc":
        return hnscc_subtype(clean_value(dataset), clean_value(tissue))
    return text

def summarize() -> pd.DataFrame:
    obs = read_obs_columns(JOINT_H5AD, OBS_COLUMNS)
    obs["sampled_site_condition_clean"] = clean_series(obs["sampled_site_condition"]).str.lower()
    obs["tier_3_clean"] = clean_series(obs["tier_3"])
    obs["tier_3_clean"] = obs["tier_3_clean"].replace(TIER3_MERGE_LABELS)
    obs["tissue_clean"] = clean_series(obs["tissue"])
    obs["dataset_name_clean"] = clean_series(obs["dataset_name"])
    obs["disease_level4_clean"] = [
        recode_disease_level4(disease, dataset, tissue)
        for disease, dataset, tissue in zip(
            obs["Disease_level4"], obs["dataset_name_clean"], obs["tissue_clean"], strict=False
        )
    ]
    obs["donor_id_clean"] = clean_series(obs["donor_id"])
    obs["sample_batch_clean"] = clean_series(obs["sample_batch"])

    before = len(obs)
    keep = obs["sampled_site_condition_clean"].ne("adjacent")
    keep &= obs["tier_3_clean"].ne("Missing")
    keep &= obs["disease_level4_clean"].ne("Missing")
    obs = obs.loc[keep].copy()

    summary = (
        obs.groupby(["tier_3_clean", "disease_level4_clean"], observed=True)
        .agg(
            cells=("source", "size"),
            donors=("donor_id_clean", lambda x: x[x.astype(str) != "Missing"].nunique()),
            samples=("sample_batch_clean", lambda x: x[x.astype(str) != "Missing"].nunique()),
        )
        .reset_index()
        .rename(columns={"tier_3_clean": "tier_3", "disease_level4_clean": "disease_level4"})
    )
    tier_totals = summary.groupby("tier_3", observed=True)["cells"].sum().rename("tier3_total_cells")
    disease_totals = summary.groupby("disease_level4", observed=True)["cells"].sum().rename("disease_total_cells")
    summary = summary.merge(tier_totals, on="tier_3", how="left").merge(disease_totals, on="disease_level4", how="left")
    summary["pct_within_tier3"] = summary["cells"] / summary["tier3_total_cells"] * 100
    summary["pct_within_disease"] = summary["cells"] / summary["disease_total_cells"] * 100

    meta = pd.DataFrame(
        {
            "metric": [
                "input_cells",
                "retained_cells",
                "excluded_or_missing_cells",
                "merged_tier3_labels",
                "healthy_merged_disease_level4_labels",
                "hnscc_recode",
                "tier3_labels",
                "disease_level4_labels",
            ],
            "value": [
                before,
                len(obs),
                before - len(obs),
                "Pharyngeal Tongue (Post 1/3) -> Posterior Tongue (Post 1/3)",
                "Normal; Obstructive Sleep Apnea Syndrome; *papillomatosis*",
                "HNSCC split into OSCC/OPSCC using dataset_name and tissue/site rules",
                summary["tier_3"].nunique(),
                summary["disease_level4"].nunique(),
            ],
        }
    )
    summary.to_csv(OUT / "hoca_tier3_disease_level4_composition.tsv", sep="\t", index=False)
    (
        obs.loc[
            clean_series(obs["Disease_level4"]).str.lower().eq("hnscc"),
            ["dataset_name_clean", "tissue_clean", "tier_3_clean", "disease_level4_clean", "sample_batch_clean"],
        ]
        .groupby(["disease_level4_clean", "dataset_name_clean", "tissue_clean", "tier_3_clean"], observed=True)
        .agg(cells=("sample_batch_clean", "size"), samples=("sample_batch_clean", "nunique"))
        .reset_index()
        .rename(
            columns={
                "disease_level4_clean": "hnscc_subtype",
                "dataset_name_clean": "dataset_name",
                "tissue_clean": "tissue",
                "tier_3_clean": "tier_3",
            }
        )
        .sort_values(["hnscc_subtype", "dataset_name", "cells"], ascending=[True, True, False])
        .to_csv(OUT / "hoca_tier3_hnscc_oscc_opscc_assignment.tsv", sep="\t", index=False)
    )
    meta.to_csv(OUT / "hoca_tier3_disease_level4_dotplot_meta.tsv", sep="\t", index=False)
    return summary

def draw_dotplot(summary: pd.DataFrame) -> None:
    plot = summary.copy()
    tier_by_cells = plot.groupby("tier_3", observed=True)["cells"].sum().sort_values(ascending=False).index.tolist()
    disease_order = plot.groupby("disease_level4", observed=True)["cells"].sum().sort_values(ascending=False).index.tolist()

    priority = [x for x in PRIORITY_DISEASE_ORDER if x in disease_order]
    disease_order = priority + [x for x in disease_order if x not in priority]

    tier_top_to_bottom = [x for x in TIER3_ORDER_TOP_TO_BOTTOM if x in tier_by_cells]
    tier_top_to_bottom += [x for x in tier_by_cells if x not in tier_top_to_bottom]
    tier_order = tier_top_to_bottom[::-1]
    x_map = {name: i for i, name in enumerate(disease_order)}
    y_map = {name: i for i, name in enumerate(tier_order)}
    plot["x"] = plot["disease_level4"].map(x_map)
    plot["y"] = plot["tier_3"].map(y_map)
    plot = plot.dropna(subset=["x", "y"]).copy()

    cells = plot["cells"].clip(lower=1).to_numpy()
    donors = plot["donors"].clip(lower=1).to_numpy()
    log_cells = np.log10(cells)
    vmax = float(np.quantile(log_cells, 0.97))
    vmin = max(0.0, float(log_cells.min()) - 0.05)
    norm = Normalize(vmin=vmin, vmax=vmax)
    facecolors = DOT_CMAP(norm(np.clip(log_cells, vmin, vmax)))
    edgecolors = darken_rgba(facecolors, factor=0.48)

    donor_cap = max(1.0, float(np.quantile(donors, 0.95)))
    donor_scaled = np.log1p(np.minimum(donors, donor_cap)) / math.log1p(donor_cap)
    sizes = SIZE_BASE + SIZE_RANGE * np.power(donor_scaled, SIZE_POWER)

    fig, ax = plt.subplots(figsize=(21.0, 11.8), constrained_layout=False)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("none")
    ax.scatter(
        plot["x"],
        plot["y"],
        s=sizes,
        c=facecolors,
        edgecolors=edgecolors,
        linewidths=1.55,
        alpha=0.97,
        zorder=3,
    )

    ax.set_xticks(range(len(disease_order)))
    ax.set_xticklabels(
        [DISEASE_DISPLAY_LABELS.get(x, x) for x in disease_order],
        rotation=48,
        ha="right",
        fontsize=16.4,
        fontweight="normal",
        rotation_mode="anchor",
    )
    ax.set_yticks(range(len(tier_order)))
    ax.set_yticklabels([wrap_label(x, 28) for x in tier_order], fontsize=18.0, fontweight="normal")
    ax.set_xlim(-0.65, len(disease_order) - 0.35)
    ax.set_ylim(-0.65, len(tier_order) - 0.35)
    ax.set_xlabel("Disease group", fontsize=17.8, fontweight="normal", labelpad=10)
    ax.set_ylabel("")
    ax.set_title("Tier 3 by disease group", fontsize=20.2, fontweight="normal", pad=11)
    ax.grid(True, color="#EAEAEA", linewidth=0.62, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=4.5, width=0.75, pad=4)
    for spine in ["left", "bottom", "top", "right"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color("#404040")
        ax.spines[spine].set_linewidth(0.8)

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=DOT_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.018, pad=0.010)
    cbar.set_label("")
    cbar.ax.set_title("log10\n(cell count)", fontsize=14.3, fontweight="normal", pad=6)
    cbar.ax.tick_params(labelsize=14.0, width=0.55)
    for label in cbar.ax.get_yticklabels():
        label.set_fontweight("normal")
    cbar.outline.set_linewidth(0.5)

    legend_vals = np.array([1, 3, 10, 30, 75, 150])
    legend_vals = legend_vals[legend_vals <= max(donors.max(), 1)]
    if len(legend_vals) < 4:
        legend_vals = np.unique(np.clip([1, np.median(donors), donors.max()], 1, None)).astype(int)
    handles = []
    for val in legend_vals:
        scaled = math.log1p(min(float(val), donor_cap)) / math.log1p(donor_cap)
        size = SIZE_BASE + SIZE_RANGE * math.pow(scaled, SIZE_POWER)
        legend_face = DOT_CMAP(0.55)
        legend_edge = darken_rgba(np.asarray([legend_face]), factor=0.48)[0]
        handles.append(
            ax.scatter([], [], s=size, facecolor=legend_face, edgecolor=legend_edge, linewidth=1.55)
        )
    legend = ax.legend(
        handles,
        [str(int(v)) for v in legend_vals],
        title="Donors",
        loc="upper left",
        bbox_to_anchor=(1.070, 0.76),
        fontsize=14.6,
        title_fontsize=15.2,
        labelspacing=0.8,
        borderaxespad=0,
        frameon=False,
    )
    legend.get_title().set_fontweight("normal")
    for label in legend.get_texts():
        label.set_fontweight("normal")

    fig.subplots_adjust(left=0.25, right=0.835, bottom=0.43, top=0.88)
    fig.savefig(OUT / "HOCA_Tier3_by_DiseaseLevel4_dotplot.pdf", transparent=True)
    fig.savefig(OUT / "HOCA_Tier3_by_DiseaseLevel4_dotplot.png", dpi=450, transparent=True)
    plt.close(fig)

def main() -> None:
    setup_matplotlib()
    summary = summarize()
    draw_dotplot(summary)
    print(f"Wrote {OUT / 'HOCA_Tier3_by_DiseaseLevel4_dotplot.pdf'}")
    print(f"Wrote {OUT / 'HOCA_Tier3_by_DiseaseLevel4_dotplot.png'}")
    print(f"Wrote {OUT / 'hoca_tier3_disease_level4_composition.tsv'}")

if __name__ == "__main__":
    main()
