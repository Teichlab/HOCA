#!/usr/bin/env python
"""ED Fig. 4a: how specific each cell state is to a tissue.

Scores every state by how enriched it is among its k=80 nearest neighbours in the
healthy UMAP, relative to the tissue's share of the atlas, then draws the grid.
"""

import os
from pathlib import Path
import re
import h5py
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


HOCA_DATA = os.environ.get("HOCA_DATA", "data")
mpl.use("Agg")
for _font_path in [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
]:
    if Path(_font_path).exists():
        font_manager.fontManager.addfont(_font_path)
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "Liberation Sans"
mpl.rcParams["font.sans-serif"] = ["Liberation Sans", "Arial", "DejaVu Sans"]
H5AD_PATH = Path(f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad")
OUTDIR = Path(f"{HOCA_DATA}/h5ad/healthy_subset/figures")
UMAP_KEY = "X_umap"
TISSUE_COL = "tissue"
K_NEIGHBORS = 80
CHUNK_SIZE = 75000
POINT_SIZE = 0.13
COLOR_SATURATION_PERCENTILE = 99.7
OUT_PREFIX = OUTDIR / "healthy_ref_local_tissue_specificity"
TISSUE_RENAME = {
    "Palatine Tonsil": "Tonsil",
}
TISSUE_ORDER = [
    "Gingival Mucosa",
    "Periodontium",
    "Buccal Mucosa",
    "Labial Mucosa",
    "Tongue",
    "Papillae",
    "Hard Palate",
    "Soft Palate",
    "Oropharynx",
    "Hypopharynx",
    "Tonsil",
    "Dental Pulp",
    "Apical Papilla",
    "Dental Follicle",
    "Parotid Gland",
    "Submandibular Gland",
    "Labial Minor Salivary Gland",
    "Lingual Minor Salivary Gland",
]
TISSUE_COLORS = {
    "Gingival Mucosa": "#9E5C52",
    "Periodontium": "#B7845A",
    "Buccal Mucosa": "#C8846A",
    "Labial Mucosa": "#D49A7A",
    "Tongue": "#9B7A4A",
    "Papillae": "#B9A05A",
    "Hard Palate": "#8B9E62",
    "Soft Palate": "#A8B978",
    "Oropharynx": "#6D8FA8",
    "Hypopharynx": "#56788F",
    "Tonsil": "#6B68A8",
    "Dental Pulp": "#50A4A5",
    "Apical Papilla": "#6BAF8A",
    "Dental Follicle": "#8BBF68",
    "Parotid Gland": "#5A8F5C",
    "Submandibular Gland": "#7AA75C",
    "Labial Minor Salivary Gland": "#9BBE71",
    "Lingual Minor Salivary Gland": "#AFA45A",
}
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
def _prepare_tissue(obs):
    tissue = obs[TISSUE_COL].astype("string").str.strip()
    tissue = tissue.replace(TISSUE_RENAME)
    tissue = tissue.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "NA": pd.NA})
    return tissue
def _filter_cells(obs):
    keep = obs[TISSUE_COL].notna().to_numpy()
    bad_pattern = r"(?i)LowQ|Doublet|Doub|Unknown|\bUnk\b"
    for col in ["celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"]:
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
def _compute_scores(umap, tissue_labels, obs_names, out_h5):
    labels = pd.Series(tissue_labels).astype("string").fillna("Unknown").to_numpy(dtype=str)
    present = set(labels).difference({"Unknown"})
    tissues = [x for x in TISSUE_ORDER if x in present] + sorted(present.difference(TISSUE_ORDER))
    tissue_to_i = {t: i for i, t in enumerate(tissues)}
    codes = np.array([tissue_to_i.get(x, -1) for x in labels], dtype=np.int16)
    global_counts = np.bincount(codes[codes >= 0], minlength=len(tissues)).astype(np.float64)
    global_p = global_counts / global_counts.sum()

    if out_h5.exists():
        out_h5.unlink()

    tree = cKDTree(umap)
    # Half-cell pseudocount, keeps the log2 ratio finite.
    alpha = 0.5 / float(K_NEIGHBORS)
    eps = 1e-12
    chunks = (min(CHUNK_SIZE, umap.shape[0]), len(tissues))

    with h5py.File(out_h5, "w") as f:
        f.attrs["score_definition"] = (
            "For each cell, k nearest neighbors in X_umap are used to compute local tissue fractions. "
            "log2_enrichment = log2((local_fraction + 0.5/k)/(global_fraction + 0.5/k)); "
            "specificity_score = local_fraction * max(log2_enrichment, 0)."
        )
        f.attrs["umap_key"] = UMAP_KEY
        f.attrs["tissue_column"] = TISSUE_COL
        f.attrs["k_neighbors"] = K_NEIGHBORS
        f.create_dataset("tissue", data=np.array(tissues, dtype="S"))
        f.create_dataset("global_count", data=global_counts.astype(np.int64))
        f.create_dataset("global_fraction", data=global_p.astype(np.float32))
        f.create_dataset("obs_name", data=np.array(obs_names.astype(str).to_numpy(), dtype="S"), compression="gzip")
        f.create_dataset("tissue_label", data=np.array(labels, dtype="S"), compression="gzip")

        shape = (umap.shape[0], len(tissues))
        frac_ds = f.create_dataset("local_fraction", shape=shape, dtype="float16", compression="gzip", chunks=chunks)
        enrich_ds = f.create_dataset("log2_enrichment", shape=shape, dtype="float16", compression="gzip", chunks=chunks)
        score_ds = f.create_dataset("specificity_score", shape=shape, dtype="float16", compression="gzip", chunks=chunks)
        max_score = np.zeros(umap.shape[0], dtype=np.float32)
        max_idx = np.zeros(umap.shape[0], dtype=np.int16)

        for start in range(0, umap.shape[0], CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, umap.shape[0])
            _, idx = tree.query(umap[start:end], k=K_NEIGHBORS, workers=-1)
            neigh_codes = codes[idx]
            counts = np.zeros((end - start, len(tissues)), dtype=np.float32)
            for ti in range(len(tissues)):
                counts[:, ti] = (neigh_codes == ti).sum(axis=1)
            frac = counts / float(K_NEIGHBORS)
            enrich = np.log2((frac + alpha + eps) / (global_p[None, :] + alpha + eps))
            score = frac * np.maximum(enrich, 0.0)

            frac_ds[start:end, :] = frac.astype(np.float16)
            enrich_ds[start:end, :] = enrich.astype(np.float16)
            score_ds[start:end, :] = score.astype(np.float16)
            max_idx[start:end] = np.argmax(score, axis=1).astype(np.int16)
            max_score[start:end] = np.max(score, axis=1).astype(np.float32)
            print(f"computed healthy tissue specificity for {end}/{umap.shape[0]} cells", flush=True)

        f.create_dataset("max_tissue_index", data=max_idx)
        f.create_dataset("max_specificity_score", data=max_score.astype(np.float32), compression="gzip")

    global_df = pd.DataFrame(
        {"tissue": tissues, "global_count": global_counts.astype(int), "global_fraction": global_p}
    )
    return tissues, global_df


GAMMA = 0.45
POSITIVE_SCORE_VMAX_PERCENTILE = 98.8
RASTER_DPI = 1200
TITLE_FONT = 10.8
BAR_LABEL_FONT = 8.5
BAR_TICK_FONT = 7.5
OUT_PDF = OUT_PREFIX.with_name(OUT_PREFIX.name + "_umap_grid.pdf")
def visible_cmap(tissue):
    color = TISSUE_COLORS.get(tissue, "#B33A3A")
    rgb = np.array(mcolors.to_rgb(color))
    mid = mcolors.to_hex(0.48 * rgb + 0.52 * np.array([1.0, 1.0, 1.0]))
    return mcolors.LinearSegmentedColormap.from_list(
        f"{_safe_name(tissue)}_specificity",
        ["#F0F0F0", mid, color],
    )
def plot_one(ax, umap, score, tissue):
    order = np.argsort(score)
    positive = score[np.isfinite(score) & (score > 0)]
    if positive.size:
        vmax = float(np.nanpercentile(positive, POSITIVE_SCORE_VMAX_PERCENTILE))
    else:
        vmax = 1.0

    norm = mcolors.PowerNorm(gamma=GAMMA, vmin=0, vmax=vmax)
    ax.scatter(
        umap[order, 0],
        umap[order, 1],
        s=POINT_SIZE,
        c=score[order],
        cmap=visible_cmap(tissue),
        norm=norm,
        alpha=1.0,
        linewidths=0,
        antialiaseds=False,
        rasterized=True,
    )
    ax.set_facecolor((1, 1, 1, 0))
    _square_axis(ax, umap)
    ax.set_title(tissue, fontsize=TITLE_FONT, pad=2.2)
def main():
    obs, umap = _read_h5ad_obs_and_umap(
        H5AD_PATH,
        [TISSUE_COL, "celltype_level1", "celltype_level2", "celltype_level3", "celltype_level4"],
        UMAP_KEY,
    )
    obs = obs.copy()
    obs[TISSUE_COL] = _prepare_tissue(obs)
    keep = _filter_cells(obs)
    obs = obs[keep]
    umap = umap[keep]

    score_h5 = OUT_PREFIX.with_name(OUT_PREFIX.name + "_scores.h5")
    if not score_h5.exists():
        _compute_scores(umap, obs[TISSUE_COL].to_numpy(), obs.index, score_h5)

    with h5py.File(score_h5, "r") as f:
        tissues = [x.decode() for x in f["tissue"][:]]

    ncols = 6
    nrows = int(np.ceil(len(tissues) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(17.5, 3.12 * nrows + 0.48))
    fig.patch.set_alpha(0)
    axes = np.asarray(axes).reshape(-1)

    with h5py.File(score_h5, "r") as f:
        score_ds = f["specificity_score"]
        for ax, tissue in zip(axes, tissues):
            ti = tissues.index(tissue)
            score = np.asarray(score_ds[:, ti], dtype=np.float32)
            plot_one(ax, umap, score, tissue)
        for ax in axes[len(tissues):]:
            ax.axis("off")

    # Qualitative low-high bar shared across panels.
    bar_cmap = mcolors.LinearSegmentedColormap.from_list(
        "generic_low_high_specificity_bar",
        ["#F2F2F2", "#BDBDBD", "#4D4D4D"],
    )
    cax = fig.add_axes([0.36, 0.024, 0.28, 0.016])
    sm = mpl.cm.ScalarMappable(norm=mcolors.Normalize(vmin=0, vmax=1), cmap=bar_cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(
        "Local tissue specificity score",
        fontsize=BAR_LABEL_FONT,
        labelpad=1.8,
    )
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.ax.tick_params(labelsize=BAR_TICK_FONT, pad=1)
    cbar.outline.set_linewidth(0.5)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.972, bottom=0.068, wspace=0.02, hspace=0.075)
    fig.savefig(OUT_PDF, dpi=RASTER_DPI, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(OUT_PDF)
if __name__ == "__main__":
    main()
