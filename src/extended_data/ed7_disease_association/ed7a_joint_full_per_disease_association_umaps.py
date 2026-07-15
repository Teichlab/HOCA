import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

from pathlib import Path
import re

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
import numpy as np
import pandas as pd

import sys

_SHARED = next(p / "_shared" for p in Path(__file__).resolve().parents if (p / "_shared").is_dir())
sys.path.insert(0, str(_SHARED))
import hnscc_subtype_map
from hnscc_subtype_map import split_hnscc_composition
from scipy.spatial import cKDTree

for _font_path in [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
]:
    if Path(_font_path).exists():
        font_manager.fontManager.addfont(_font_path)

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "Liberation Sans"
matplotlib.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]

H5AD_PATH = Path(
    f"{HOCA_DATA}/reference_mapping_outputs/"
    "Disease_scANVI_healthy_joint_full/"
    "joint_full_all_features_all_obs.h5ad"
)
OUTDIR = Path(f"{HOCA_DATA}/Figure4_joint_disease_SI/figures/joint_full")
UMAP_KEY = "X_umap"

DISEASE_COL = "Disease_level4"
DISEASE_SUB_COL = "Disease_level5"
DATASET_COL = "dataset_name"
PLOT_COL = "disease_plot_updated"

K_NEIGHBORS = 80
CHUNK_SIZE = 75000
POINT_SIZE = 0.115

OUT_PREFIX = OUTDIR / "Joint_full_local_per_disease_association"


DISEASE_ORDER = [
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
    "Sjogren",
    "Sicca",
    "Chronic Sialadenitis",
    "Pleomorphic Adenoma",
    "ACC",
    "Tonsillitis",
]

DISEASE_COLORS = {
    "Normal": "#C8C8C8",
    "Gingivitis": "#E07B64",
    "Periodontitis": "#C05A4A",
    "Apical Periodontitis": "#8B5A3C",
    "OLP": "#4E79A7",
    "OSF": "#B77C38",
    "Pemphigoid": "#6B8E6B",
    "Pemphigus": "#C47A9A",
    "Leukoplakia": "#D48B8B",
    "OSCC": "#9A4D61",
    "OPSCC": "#7E3A50",
    "Pulpitis": "#D6A15E",
    "Caries": "#A0A66B",
    "Sjogren": "#7C6BAA",
    "Sicca": "#9C89B8",
    "Chronic Sialadenitis": "#6C8F5E",
    "Pleomorphic Adenoma": "#B8875B",
    "ACC": "#75639A",
    "Tonsillitis": "#4F8B8B",
}

HEALTHY_REF_REGEX = re.compile(
    r"sleep\s*apnea|obstructive\s*sleep\s*apnea|laryngitis|glottitis|epiglottitis|supraglottitis",
    flags=re.IGNORECASE,
)

def _safe_name(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(s)).strip("_")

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

def _add_updated_disease_plot(obs):
    obs = obs.copy()
    d4 = obs[DISEASE_COL].astype("string")
    d5 = obs[DISEASE_SUB_COL].astype("string")

    disease_plot = split_hnscc_composition(d4, obs["dataset_name"])

    disease_plot.loc[d4.eq("Oral Lichen Planus")] = "OLP"
    disease_plot.loc[d4.eq("Oral Submucosal Fibrosis")] = "OSF"
    disease_plot.loc[d4.eq("Oral Leukoplakia")] = "Leukoplakia"
    disease_plot.loc[d4.eq("Sicca Syndrome")] = "Sicca"
    disease_plot.loc[d4.eq("Sjogren's Disease")] = "Sjogren"
    disease_plot.loc[d4.eq("Adenoid Cystic Carcinoma")] = "ACC"

    healthy_ref = (
        d4.fillna("").str.contains(HEALTHY_REF_REGEX, regex=True)
        | d5.fillna("").str.contains(HEALTHY_REF_REGEX, regex=True)
    )
    disease_plot.loc[healthy_ref] = "Normal"

    disease_plot.loc[d4.eq("Benign papillomatosis")] = pd.NA

    categories = [x for x in DISEASE_ORDER if x in set(disease_plot.dropna().astype(str))]
    obs[PLOT_COL] = pd.Categorical(disease_plot, categories=categories, ordered=True)
    return obs

def _filter_cells(obs):
    keep = obs[PLOT_COL].notna().to_numpy()
    bad_pattern = r"(?i)LowQ|Doublet|Doub|Unknown|\bUnk\b"
    for col in ["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4", "Annotated"]:
        if col in obs.columns:
            keep &= ~obs[col].astype("string").str.contains(bad_pattern, regex=True, na=False).to_numpy()
    return keep

def _square_axis(ax, umap, pad_fraction=0.025):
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
    half = span * (0.5 + pad_fraction)
    ax.set_xlim(xmid - half, xmid + half)
    ax.set_ylim(ymid - half, ymid + half)

def _disease_cmap(disease):
    color = DISEASE_COLORS.get(disease, "#B33A3A")
    return mcolors.LinearSegmentedColormap.from_list(
        f"{_safe_name(disease)}_association",
        ["#F2F2F2", "#F0E1DD", color],
    )

def _compute_scores(umap, disease_labels, obs_names, out_h5):
    labels = pd.Series(disease_labels).astype("string").fillna("Unknown").to_numpy(dtype=str)
    present = set(labels).difference({"Unknown"})
    diseases = [x for x in DISEASE_ORDER if x in present] + sorted(present.difference(DISEASE_ORDER))
    disease_to_i = {d: i for i, d in enumerate(diseases)}
    codes = np.array([disease_to_i.get(x, -1) for x in labels], dtype=np.int16)
    valid_codes = codes[codes >= 0]
    global_counts = np.bincount(valid_codes, minlength=len(diseases)).astype(np.float64)
    global_p = global_counts / global_counts.sum()

    if out_h5.exists():
        out_h5.unlink()

    tree = cKDTree(umap)
    alpha = 0.5 / float(K_NEIGHBORS)
    eps = 1e-12
    chunks = (min(CHUNK_SIZE, umap.shape[0]), len(diseases))

    with h5py.File(out_h5, "w") as f:
        f.attrs["score_definition"] = (
            "For each cell, k nearest neighbors in X_umap are used to compute local disease fractions. "
            "log2_enrichment = log2((local_fraction + 0.5/k)/(global_fraction + 0.5/k)); "
            "association_score = local_fraction * max(log2_enrichment, 0). "
            "jsd_contribution stores the per-disease component of Jensen-Shannon divergence between "
            "local and global disease distributions."
        )
        f.attrs["umap_key"] = UMAP_KEY
        f.attrs["disease_column"] = PLOT_COL
        f.attrs["k_neighbors"] = K_NEIGHBORS
        f.create_dataset("disease", data=np.array(diseases, dtype="S"))
        f.create_dataset("global_count", data=global_counts.astype(np.int64))
        f.create_dataset("global_fraction", data=global_p.astype(np.float32))
        f.create_dataset("obs_name", data=np.array(obs_names.astype(str).to_numpy(), dtype="S"), compression="gzip")
        f.create_dataset("disease_label", data=np.array(labels, dtype="S"), compression="gzip")

        shape = (umap.shape[0], len(diseases))
        frac_ds = f.create_dataset("local_fraction", shape=shape, dtype="float16", compression="gzip", chunks=chunks)
        enrich_ds = f.create_dataset("log2_enrichment", shape=shape, dtype="float16", compression="gzip", chunks=chunks)
        assoc_ds = f.create_dataset("association_score", shape=shape, dtype="float16", compression="gzip", chunks=chunks)
        jsd_ds = f.create_dataset("jsd_contribution", shape=shape, dtype="float16", compression="gzip", chunks=chunks)

        max_score = np.zeros(umap.shape[0], dtype=np.float32)
        max_idx = np.zeros(umap.shape[0], dtype=np.int16)

        for start in range(0, umap.shape[0], CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, umap.shape[0])
            _, idx = tree.query(umap[start:end], k=K_NEIGHBORS, workers=-1)
            neigh_codes = codes[idx]

            counts = np.zeros((end - start, len(diseases)), dtype=np.float32)
            for di in range(len(diseases)):
                counts[:, di] = (neigh_codes == di).sum(axis=1)
            frac = counts / float(K_NEIGHBORS)

            enrich = np.log2((frac + alpha + eps) / (global_p[None, :] + alpha + eps))
            assoc = frac * np.maximum(enrich, 0.0)

            mix = 0.5 * (frac + global_p[None, :])
            p_term = np.where(frac > 0, frac * np.log2((frac + eps) / (mix + eps)), 0.0)
            q_term = np.where(global_p[None, :] > 0, global_p[None, :] * np.log2((global_p[None, :] + eps) / (mix + eps)), 0.0)
            jsd = 0.5 * (p_term + q_term)

            frac_ds[start:end, :] = frac.astype(np.float16)
            enrich_ds[start:end, :] = enrich.astype(np.float16)
            assoc_ds[start:end, :] = assoc.astype(np.float16)
            jsd_ds[start:end, :] = jsd.astype(np.float16)
            max_idx[start:end] = np.argmax(assoc, axis=1).astype(np.int16)
            max_score[start:end] = np.max(assoc, axis=1).astype(np.float32)
            print(f"computed local disease association for {end}/{umap.shape[0]} cells", flush=True)

        f.create_dataset("max_association_index", data=max_idx)
        f.create_dataset("max_association_score", data=max_score.astype(np.float32), compression="gzip")

    global_df = pd.DataFrame(
        {
            "disease": diseases,
            "global_count": global_counts.astype(int),
            "global_fraction": global_p,
        }
    )
    return diseases, global_df

def _plot_one_disease(ax, umap, score, disease, add_colorbar=True):
    order = np.argsort(score)
    score_plot = score[order]
    vmax = np.nanpercentile(score, 99.7)
    if not np.isfinite(vmax) or vmax <= 0:
        max_val = float(np.nanmax(score)) if np.isfinite(np.nanmax(score)) else 0.0
        vmax = max_val if max_val > 0 else 1.0

    sc = ax.scatter(
        umap[order, 0],
        umap[order, 1],
        s=POINT_SIZE,
        c=score_plot,
        cmap=_disease_cmap(disease),
        vmin=0,
        vmax=vmax,
        alpha=1.0,
        linewidths=0,
        antialiaseds=False,
        rasterized=True,
    )
    ax.set_facecolor((1, 1, 1, 0))
    _square_axis(ax, umap)
    ax.set_title(disease, fontsize=9.0, pad=1.8)

    if add_colorbar:
        cbar = ax.figure.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.020, pad=0.030, aspect=60)
        cbar.set_label("Local disease association score", fontsize=6.5)
        cbar.ax.tick_params(labelsize=5.5, pad=1)
        cbar.outline.set_linewidth(0.4)
    return sc

def _plot_multipage_umaps(umap, score_h5, diseases):
    out_pdf = OUT_PREFIX.with_name(OUT_PREFIX.name + "_umaps_multipage.pdf")
    with h5py.File(score_h5, "r") as f, PdfPages(out_pdf) as pdf:
        score_ds = f["association_score"]
        all_diseases = [x.decode() for x in f["disease"][:]]
        for disease in [d for d in diseases if d != "Normal"]:
            di = all_diseases.index(disease)
            score = np.asarray(score_ds[:, di], dtype=np.float32)
            fig, ax = plt.subplots(figsize=(5.2, 5.2))
            fig.patch.set_alpha(0)
            _plot_one_disease(ax, umap, score, disease, add_colorbar=True)
            fig.subplots_adjust(left=0.01, right=0.99, top=0.965, bottom=0.065)
            pdf.savefig(fig, dpi=300, transparent=True)
            plt.close(fig)
            print(f"added {disease} to {out_pdf}", flush=True)
    return out_pdf

def _plot_grid_umaps(umap, score_h5, diseases):
    plot_diseases = [d for d in diseases if d != "Normal"]
    ncols = 6
    nrows = int(np.ceil(len(plot_diseases) / ncols))
    out_pdf = OUT_PREFIX.with_name(OUT_PREFIX.name + "_umaps_grid.pdf")
    fig, axes = plt.subplots(nrows, ncols, figsize=(17.5, 3.05 * nrows))
    fig.patch.set_alpha(0)
    axes = np.asarray(axes).reshape(-1)
    with h5py.File(score_h5, "r") as f:
        score_ds = f["association_score"]
        all_diseases = [x.decode() for x in f["disease"][:]]
        for ax, disease in zip(axes, plot_diseases):
            di = all_diseases.index(disease)
            score = np.asarray(score_ds[:, di], dtype=np.float32)
            _plot_one_disease(ax, umap, score, disease, add_colorbar=False)
        for ax in axes[len(plot_diseases):]:
            ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.985, bottom=0.015, wspace=0.02, hspace=0.06)
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    return out_pdf

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    obs, umap = _read_h5ad_obs_and_umap(
        H5AD_PATH,
        [
            DISEASE_COL,
            DISEASE_SUB_COL,
            DATASET_COL,
            "tissue",
            "celltype_level1",
            "celltype_level2",
            "celltype_level3",
            "celltype_level4",
            "Annotated",
        ],
        UMAP_KEY,
    )
    obs = _add_updated_disease_plot(obs)
    keep = _filter_cells(obs)
    obs = obs.loc[keep].copy()
    umap = umap[keep]
    disease = obs[PLOT_COL].astype("string").astype(str).to_numpy()

    score_h5 = OUT_PREFIX.with_name(OUT_PREFIX.name + "_scores.h5")
    diseases, global_df = _compute_scores(umap, disease, obs.index, score_h5)
    global_tsv = OUT_PREFIX.with_name(OUT_PREFIX.name + "_global_disease_fractions.tsv")
    global_df.to_csv(global_tsv, sep="\t", index=False)

    with h5py.File(score_h5, "r") as f:
        disease_names = [x.decode() for x in f["disease"][:]]
        max_idx = f["max_association_index"][:]
        max_disease = np.array([disease_names[i] for i in max_idx], dtype=object)
        max_score = f["max_association_score"][:]
    max_score_tsv = OUT_PREFIX.with_name(OUT_PREFIX.name + "_max_score_per_cell.tsv.gz")
    pd.DataFrame(
        {
            "obs_name": obs.index.astype(str).to_numpy(),
            "disease_plot": disease,
            "max_disease_association": max_disease,
            "max_disease_association_score": max_score,
        }
    ).to_csv(max_score_tsv, sep="\t", index=False, compression="gzip")

    multipage_pdf = _plot_multipage_umaps(umap, score_h5, diseases)
    grid_pdf = _plot_grid_umaps(umap, score_h5, diseases)

    disease_counts = obs[PLOT_COL].astype(str).value_counts().reindex(diseases).fillna(0).astype(int)
    counts_tsv = OUT_PREFIX.with_name(OUT_PREFIX.name + "_disease_counts.tsv")
    disease_counts.rename_axis("disease").reset_index(name="n_cells").to_csv(counts_tsv, sep="\t", index=False)

    pd.DataFrame(
        [
            {
                "input_h5ad": str(H5AD_PATH),
                "umap_key": UMAP_KEY,
                "disease_col_raw": DISEASE_COL,
                "disease_col_plot": PLOT_COL,
                "k_neighbors": K_NEIGHBORS,
                "n_cells": int(len(obs)),
                "n_disease_categories_including_normal": int(len(diseases)),
                "score_h5": str(score_h5),
                "global_disease_fractions": str(global_tsv),
                "max_score_per_cell": str(max_score_tsv),
                "disease_counts": str(counts_tsv),
                "multipage_umap_pdf": str(multipage_pdf),
                "grid_umap_pdf": str(grid_pdf),
                "font_requested": "Arial",
                "font_fallback_if_arial_missing": "Liberation Sans, DejaVu Sans",
                "healthy_ref_rule": "Disease labels matching sleep apnea or laryngitis/glottitis regex are mapped to Normal.",
                "oscc_datasets": ",".join(sorted(hnscc_subtype_map.OSCC_DATASETS)),
                "opscc_datasets": ",".join(sorted(hnscc_subtype_map.OPSCC_DATASETS)),
                "excluded_disease_labels": "Benign papillomatosis",
            }
        ]
    ).to_csv(OUT_PREFIX.with_name(OUT_PREFIX.name + "_manifest.tsv"), sep="\t", index=False)

if __name__ == "__main__":
    main()
