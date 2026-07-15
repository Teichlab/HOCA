import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")

import colorsys
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hnscc_subtype_map import split_hnscc_composition
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree

try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

H5AD_PATH = Path(
    f"{HOCA_DATA}/reference_mapping_outputs/"
    "Disease_scANVI_healthy_joint_full/"
    "joint_full_all_features_all_obs.h5ad"
)
OUTDIR = Path(f"{HOCA_DATA}/Figure4_joint_disease_SI/figures/joint_full")
UMAP_KEY = "X_umap"
LEVEL3_COL = "celltype_level3"
DISEASE_COL = "disease_plot"
POINT_SIZE = 0.85
CONTINUOUS_POINT_SIZE = 0.22

CELLTYPE_LEVEL3_COLORS = {
    "Muscle": "#8c564b",
    "Neural": "#5e4a8a",
    "Schwann": "#b9a6cf",
    "Arterial endo": "#7f1d1d",
    "Venous endo": "#a33a3a",
    "Lymphatic endo": "#c75d5d",
    "Capillary endo": "#de8a8a",
    "Pericyte": "#525252",
    "VSMC": "#bdbdbd",
    "HNSCC malignant epithelial": "#005A32",
    "ACC tumor epithelial": "#0B6E4F",
    "Pleomorphic adenoma epithelial": "#2E7D46",
    "Ductal": "#1b7837",
    "Acinar": "#2f8f46",
    "Myoepithelial": "#4f9f5a",
    "Basal epi": "#79b96f",
    "Specialized epi": "#a0c96d",
    "Suprabasal epi": "#c5d982",
    "Junctional epi": "#e1e6a3",
    "Pulp stroma": "#7f7a34",
    "Stromal fib": "#c7bf63",
    "Macrophage": "#9c5a1a",
    "DC": "#c2742d",
    "Monocyte": "#dc944c",
    "Mast": "#e8b27a",
    "Granulocyte": "#f0cda5",
    "CD4 T": "#084081",
    "CD8 T": "#0868ac",
    "Follicular T": "#2b8cbe",
    "Innate-like T": "#74a9cf",
    "Treg": "#d0d1e6",
    "NK/ILC": "#c77dbb",
    "Memory B": "#1b6f73",
    "Naive B": "#4fa7aa",
    "GC B": "#9bd2d0",
    "Plasma": "#c7a6cf",
}

DISEASE_COLORS = {
    "Normal": "#C8C8C8",
    "Periodontitis": "#C05A4A",
    "Gingivitis": "#E07B64",
    "OLP": "#4E79A7",
    "OSF": "#B77C38",
    "Pemphigoid": "#6B8E6B",
    "Pemphigus": "#C47A9A",
    "Leukoplakia": "#D48B8B",
    "OSCC": "#9A4D61",
    "OPSCC": "#7E3A50",
    "Apical Periodontitis": "#8B5A3C",
    "Pulpitis": "#D6A15E",
    "Caries": "#A0A66B",
    "Sjogren's Disease": "#7C6BAA",
    "Sicca": "#9C89B8",
    "Chronic Sialadenitis": "#6C8F5E",
    "Pleomorphic Adenoma": "#B8875B",
    "ACC": "#75639A",
    "Tonsillitis": "#4F8B8B",
}

DISEASE_LABEL_MAP = {
    "OSF": "OSF",
    "OLP": "OLP",
    "Leukoplakia": "Leukoplakia",
    "OSCC": "OSCC",
    "OPSCC": "OPSCC",
    "Apical Periodontitis": "Apical PD",
    "Pleomorphic Adenoma": "PA",
    "ACC": "ACC",
    "Sjogren's Disease": "Sjogren",
    "Sicca": "Sicca",
    "Chronic Sialadenitis": "Chronic Sial.",
    "Periodontitis": "PD",
    "Pemphigoid": "Pemphig.",
    "Pemphigus": "Pemph.",
    "Tonsillitis": "Tonsil.",
    "Gingivitis": "Gingiv.",
}

DISEASE_PLOT_ORDER = [
    "Normal",
    "Gingivitis",
    "Periodontitis",
    "Apical Periodontitis",
    "OLP",
    "OSF",
    "Pemphigoid",
    "Pemphigus",
    "Leukoplakia",
    "OSCC",
    "OPSCC",
    "Pulpitis",
    "Caries",
    "Sjogren's Disease",
    "Sicca",
    "Chronic Sialadenitis",
    "Pleomorphic Adenoma",
    "ACC",
    "Tonsillitis",
]


def _darken(color, light_mult=0.50, sat_mult=0.90):
    r, g, b = mcolors.to_rgb(color)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = min(0.42, max(0.20, l * light_mult))
    s = min(0.85, s * sat_mult)
    return mcolors.to_hex(colorsys.hls_to_rgb(h, l, s))

def _decode_array(arr):
    if arr.dtype.kind in {"S", "O"}:
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr], dtype=object)
    return arr

def _read_h5ad_obs_and_umap(h5ad_path, obs_columns, umap_key):
    with h5py.File(h5ad_path, "r") as f:
        obs_group = f["obs"]
        index_key = obs_group.attrs.get("_index", "_index")
        index_obj = obs_group[index_key]
        if isinstance(index_obj, h5py.Group) and index_obj.attrs.get("encoding-type") == "categorical":
            codes = index_obj["codes"][:]
            cats = _decode_array(index_obj["categories"][:])
            index = np.array([cats[c] if c >= 0 else None for c in codes], dtype=object)
        else:
            index = _decode_array(index_obj[:])

        data = {}
        for col in obs_columns:
            obj = obs_group[col]
            if isinstance(obj, h5py.Group) and obj.attrs.get("encoding-type") == "categorical":
                codes = obj["codes"][:]
                cats = _decode_array(obj["categories"][:])
                values = np.array([cats[c] if c >= 0 else None for c in codes], dtype=object)
                data[col] = pd.Categorical(values, categories=list(cats), ordered=bool(obj.attrs.get("ordered", False)))
            else:
                data[col] = _decode_array(obj[:])
        umap = np.asarray(f["obsm"][umap_key][:], dtype=np.float32)
    obs = pd.DataFrame(data, index=pd.Index(index, name="obs_name"))
    return obs, umap

def _clean_level4_names(obs):
    for col in ["celltype_level4", "celltype_level4_detailed"]:
        if col in obs.columns:
            obs[col] = obs[col].astype("string")
    return obs

def _add_disease_plot_column(obs):
    d4 = obs["Disease_level4"].astype("string")
    d5 = obs["Disease_level5"].astype("string")
    disease_plot = split_hnscc_composition(d4, obs["dataset_name"])
    disease_plot.loc[d4.eq("Oral Lichen Planus")] = "OLP"
    disease_plot.loc[d4.eq("Oral Submucosal Fibrosis")] = "OSF"
    disease_plot.loc[d4.eq("Oral Leukoplakia")] = "Leukoplakia"
    disease_plot.loc[d4.eq("Sicca Syndrome")] = "Sicca"
    disease_plot.loc[d4.eq("Adenoid Cystic Carcinoma")] = "ACC"

    exclude = (
        d4.isin(["Benign papillomatosis", "Obstructive Sleep Apnea Syndrome"])
        | d5.isin(["Sleep Apnea"])
    )
    disease_plot.loc[exclude] = pd.NA

    obs = obs.copy()
    categories = [x for x in DISEASE_PLOT_ORDER if x in set(disease_plot.dropna().astype(str))]
    obs[DISEASE_COL] = pd.Categorical(disease_plot, categories=categories, ordered=True)
    return obs

def _format_umap_axis(ax, umap):
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="box")
    xmin, xmax = float(np.nanmin(umap[:, 0])), float(np.nanmax(umap[:, 0]))
    ymin, ymax = float(np.nanmin(umap[:, 1])), float(np.nanmax(umap[:, 1]))
    xmid, ymid = (xmin + xmax) / 2, (ymin + ymax) / 2
    span = max(xmax - xmin, ymax - ymin)
    pad = span * 0.025
    half = span / 2 + pad
    ax.set_xlim(xmid - half, xmid + half)
    ax.set_ylim(ymid - half, ymid + half)

def _display_label(label, label_map=None, max_len=20):
    text = str(label)
    if label_map and text in label_map:
        return label_map[text]
    replacements = {
        "Neural": "Neural",
        "HNSCC malignant epithelial": "HNSCC malig. epi",
        "Pleomorphic adenoma epithelial": "PA epi",
        "ACC tumor epithelial": "ACC tumor epi",
        "Follicular T": "Tfh",
        "Innate-like T": "Inn-like T",
        "Arterial endo": "Art. endo",
        "Venous endo": "Ven. endo",
        "Lymphatic endo": "Lymph. endo",
        "Capillary endo": "Cap. endo",
        "Pulp stroma": "Pulp str.",
        "Stromal fib": "Str. fib",
    }
    text = replacements.get(text, text)
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "."

def _bottom_legend(ax, ordered_labels, color_map, title, ncol=4, fontsize=5, markersize=4.0):
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markersize=markersize,
            markerfacecolor=color_map[label],
            markeredgecolor="none",
            label=_display_label(label, DISEASE_LABEL_MAP if title == DISEASE_COL else None, 24),
        )
        for label in ordered_labels
    ]
    return ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.016),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        title=title,
        title_fontsize=fontsize,
        handletextpad=0.25,
        columnspacing=0.70,
        labelspacing=0.30,
        borderaxespad=0.0,
    )

def _plot_categorical_umap(
    umap,
    values,
    ordered_labels,
    color_map,
    out_pdf,
    out_png=None,
    title_for_legend=None,
    onplot_labels=False,
    legend_ncol=4,
    legend_fontsize=5,
    legend_markersize=4.0,
    legend_bottom=0.24,
):
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_facecolor((1, 1, 1, 0))
    fig.patch.set_alpha(0)
    colors = np.array([color_map.get(v, "#BBBBBB") for v in values], dtype=object)
    ax.scatter(
        umap[:, 0],
        umap[:, 1],
        s=POINT_SIZE,
        c=colors,
        alpha=0.80,
        linewidths=0,
        rasterized=True,
    )
    if onplot_labels:
        texts = []
        for label in ordered_labels:
            mask = values == label
            if not np.any(mask):
                continue
            coords = umap[mask]
            x, y = np.nanmedian(coords[:, 0]), np.nanmedian(coords[:, 1])
            txt = ax.text(
                x,
                y,
                _display_label(label, DISEASE_LABEL_MAP if title_for_legend == DISEASE_COL else None, 18),
                ha="center",
                va="center",
                fontsize=5.2,
                fontweight="semibold",
                color=_darken(color_map.get(label, "#333333")),
                zorder=5,
                clip_on=True,
            )
            txt.set_path_effects([pe.Stroke(linewidth=1.5, foreground="white"), pe.Normal()])
            texts.append(txt)
        if adjust_text is not None and len(texts) <= 25:
            adjust_text(
                texts,
                ax=ax,
                only_move={"text": "xy"},
                expand_text=(1.04, 1.12),
                force_text=(0.22, 0.32),
                lim=150,
                prevent_crossings=True,
            )
    _format_umap_axis(ax, umap)
    if title_for_legend is not None:
        _bottom_legend(
            ax,
            ordered_labels,
            color_map,
            title_for_legend,
            ncol=legend_ncol,
            fontsize=legend_fontsize,
            markersize=legend_markersize,
        )
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=legend_bottom)
    else:
        fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", transparent=True)
    if out_png is not None:
        fig.savefig(out_png, dpi=260, bbox_inches="tight", transparent=True)
    plt.close(fig)

def _plot_continuous_umap(umap, score, out_pdf, out_png=None, label="Disease association score"):
    order = np.argsort(score)
    umap_plot = umap[order]
    score_plot = score[order]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "hoca_disease_association",
        ["#F2F2F2", "#F3D9C8", "#E9906E", "#B33A3A"],
    )
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_facecolor((1, 1, 1, 0))
    fig.patch.set_alpha(0)
    sc = ax.scatter(
        umap_plot[:, 0],
        umap_plot[:, 1],
        s=CONTINUOUS_POINT_SIZE,
        c=score_plot,
        cmap=cmap,
        vmin=0,
        vmax=np.nanpercentile(score, 99.5),
        alpha=1.0,
        linewidths=0,
        antialiaseds=False,
        rasterized=True,
    )
    _format_umap_axis(ax, umap)
    cbar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.024, pad=0.030, aspect=55)
    cbar.set_label(label, fontsize=6)
    cbar.ax.tick_params(labelsize=5, pad=1)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.05)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", transparent=True)
    if out_png is not None:
        fig.savefig(out_png, dpi=260, bbox_inches="tight", transparent=True)
    plt.close(fig)

def _local_disease_scores(umap, disease_values, k=80, chunk_size=75000):
    labels = pd.Series(disease_values).astype("string").fillna("Unknown").to_numpy(dtype=str)
    cats = [c for c in pd.unique(labels) if c != "Unknown"]
    present = set(cats)
    cats = [c for c in DISEASE_PLOT_ORDER if c in present] + [
        c for c in cats if c not in set(DISEASE_PLOT_ORDER)
    ]
    cat_to_i = {c: i for i, c in enumerate(cats)}
    codes = np.array([cat_to_i.get(x, -1) for x in labels], dtype=np.int16)
    valid_codes = codes[codes >= 0]
    global_counts = np.bincount(valid_codes, minlength=len(cats)).astype(float)
    global_p = global_counts / global_counts.sum()
    normal_idx = cat_to_i.get("Normal", None)

    tree = cKDTree(umap)
    jsd = np.zeros(umap.shape[0], dtype=np.float32)
    non_normal_fraction = np.zeros(umap.shape[0], dtype=np.float32)
    eps = 1e-12
    log2 = np.log(2.0)

    for start in range(0, umap.shape[0], chunk_size):
        end = min(start + chunk_size, umap.shape[0])
        _, idx = tree.query(umap[start:end], k=k, workers=-1)
        neigh_codes = codes[idx]
        counts = np.zeros((end - start, len(cats)), dtype=np.float32)
        for ci in range(len(cats)):
            counts[:, ci] = (neigh_codes == ci).sum(axis=1)
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        p = counts / row_sums
        m = 0.5 * (p + global_p[None, :])
        kl_pm = np.sum(np.where(p > 0, p * (np.log((p + eps) / (m + eps)) / log2), 0), axis=1)
        kl_qm = np.sum(np.where(global_p[None, :] > 0, global_p[None, :] * (np.log((global_p[None, :] + eps) / (m + eps)) / log2), 0), axis=1)
        jsd[start:end] = 0.5 * (kl_pm + kl_qm)
        if normal_idx is not None:
            non_normal_fraction[start:end] = 1.0 - p[:, normal_idx]
        else:
            non_normal_fraction[start:end] = 1.0
        print(f"computed local disease scores for {end}/{umap.shape[0]} cells", flush=True)
    return jsd, non_normal_fraction, pd.DataFrame({"disease": cats, "global_fraction": global_p})

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    obs, umap = _read_h5ad_obs_and_umap(
        H5AD_PATH,
        [
            LEVEL3_COL,
            "dataset_name",
            "tissue",
            "Disease_level4",
            "Disease_level5",
            "celltype_level1",
            "celltype_level2",
            "celltype_level4",
        ],
        UMAP_KEY,
    )
    obs = _clean_level4_names(obs)
    obs = _add_disease_plot_column(obs)

    bad_pattern = r"(?i)LowQ|Doublet|Doub|Unknown|\bUnk\b"
    keep = np.ones(obs.shape[0], dtype=bool)
    for col in ["celltype_level1", "celltype_level2", LEVEL3_COL, "celltype_level4"]:
        keep &= ~obs[col].astype("string").str.contains(bad_pattern, regex=True, na=False).to_numpy()
    obs = obs.loc[keep].copy()
    umap = umap[keep]

    level3 = obs[LEVEL3_COL].astype("string").astype(str)
    present_l3 = set(level3.unique())
    ordered_l3 = [x for x in CELLTYPE_LEVEL3_COLORS if x in present_l3]
    missing_l3 = sorted(present_l3.difference(CELLTYPE_LEVEL3_COLORS))
    if missing_l3:
        raise ValueError("Missing Level 3 colors: " + ", ".join(missing_l3))

    _plot_categorical_umap(
        umap,
        level3.to_numpy(dtype=str),
        ordered_l3,
        CELLTYPE_LEVEL3_COLORS,
        OUTDIR / "Joint_full_celltype_level3_umap_Xumap_onplot_labels.pdf",
        OUTDIR / "Joint_full_celltype_level3_umap_Xumap_onplot_labels.png",
        title_for_legend=None,
        onplot_labels=True,
    )
    _plot_categorical_umap(
        umap,
        level3.to_numpy(dtype=str),
        ordered_l3,
        CELLTYPE_LEVEL3_COLORS,
        OUTDIR / "Joint_full_celltype_level3_umap_Xumap_bottom_legend.pdf",
        OUTDIR / "Joint_full_celltype_level3_umap_Xumap_bottom_legend.png",
        title_for_legend=LEVEL3_COL,
        onplot_labels=False,
        legend_ncol=5,
        legend_fontsize=5.8,
        legend_markersize=4.6,
        legend_bottom=0.34,
    )

    disease_keep = obs[DISEASE_COL].notna().to_numpy()
    obs_disease = obs.loc[disease_keep].copy()
    umap_disease = umap[disease_keep]
    disease = obs_disease[DISEASE_COL].astype("string").astype(str)
    present_dis = set(disease.unique())
    ordered_dis = [x for x in DISEASE_PLOT_ORDER if x in present_dis]
    missing_dis = sorted(present_dis.difference(DISEASE_COLORS))
    if missing_dis:
        fallback = plt.get_cmap("tab20", max(len(missing_dis), 1))
        for i, d in enumerate(missing_dis):
            DISEASE_COLORS[d] = mcolors.to_hex(fallback(i))
        ordered_dis.extend(missing_dis)

    _plot_categorical_umap(
        umap_disease,
        disease.to_numpy(dtype=str),
        ordered_dis,
        DISEASE_COLORS,
        OUTDIR / "Joint_full_Disease_level4_umap_Xumap_onplot_labels.pdf",
        OUTDIR / "Joint_full_Disease_level4_umap_Xumap_onplot_labels.png",
        title_for_legend=None,
        onplot_labels=True,
        legend_ncol=4,
    )
    _plot_categorical_umap(
        umap_disease,
        disease.to_numpy(dtype=str),
        ordered_dis,
        DISEASE_COLORS,
        OUTDIR / "Joint_full_Disease_level4_umap_Xumap_bottom_legend.pdf",
        OUTDIR / "Joint_full_Disease_level4_umap_Xumap_bottom_legend.png",
        title_for_legend=DISEASE_COL,
        onplot_labels=False,
        legend_ncol=5,
        legend_fontsize=5.8,
        legend_markersize=4.6,
        legend_bottom=0.28,
    )

    jsd, non_normal_fraction, global_df = _local_disease_scores(
        umap_disease, disease.to_numpy(dtype=str), k=80, chunk_size=75000
    )
    global_df.to_csv(OUTDIR / "Joint_full_local_disease_association_global_Disease_level4_fractions.tsv", sep="\t", index=False)
    pd.DataFrame(
        {
            "obs_name": obs_disease.index.to_numpy(),
            "disease_plot": disease.to_numpy(dtype=str),
            "local_Disease_level4_jsd": jsd,
            "local_non_normal_fraction": non_normal_fraction,
        }
    ).to_csv(OUTDIR / "Joint_full_local_disease_association_scores.tsv.gz", sep="\t", index=False, compression="gzip")

    _plot_continuous_umap(
        umap_disease,
        jsd,
        OUTDIR / "Joint_full_local_Disease_level4_JSD_umap_Xumap.pdf",
        OUTDIR / "Joint_full_local_Disease_level4_JSD_umap_Xumap.png",
        label="Local disease-label association score",
    )
    _plot_continuous_umap(
        umap_disease,
        non_normal_fraction,
        OUTDIR / "Joint_full_local_nonNormal_fraction_umap_Xumap.pdf",
        OUTDIR / "Joint_full_local_nonNormal_fraction_umap_Xumap.png",
        label="Local non-normal fraction",
    )

    pd.DataFrame(
        [
            {"plot": "celltype_level3", "n_cells": int(len(obs)), "n_categories": int(len(ordered_l3)), "umap_key": UMAP_KEY},
            {"plot": "disease_plot", "n_cells": int(len(obs_disease)), "n_categories": int(len(ordered_dis)), "umap_key": UMAP_KEY},
            {"plot": "local disease JSD", "k_neighbors": 80, "umap_key": UMAP_KEY},
        ]
    ).to_csv(OUTDIR / "Joint_full_umap_manifest.tsv", sep="\t", index=False)

if __name__ == "__main__":
    main()
