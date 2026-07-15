import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "DejaVu Sans"

H5AD_PATH = Path(f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad")
OUTDIR = Path(f"{HOCA_DATA}/h5ad/healthy_subset/figures")
OUT_PREFIX = OUTDIR / "healthy_ref_local_metadata_association_tissue_study_adjusted"

TISSUE_COL = "tissue"
SEX_COL = "sample_sex"
SAMPLE_COL = "sample_batch"
STUDY_COL = "study"
DATASET_COL = "dataset_name"
UMAP_KEY = "X_umap"
CONNECTIVITIES_KEY = "connectivities"
# Donor sex is a binary variable; cells with unreported sex are left NA for the
# sex terms and the sex analysis runs on the sex-annotated subgraph.
SEX_CATEGORIES = ["female", "male"]

def _local_category_distribution(connectivities, category_values, categories):
    category_values = pd.Series(category_values, dtype="string")
    cat_to_idx = {cat: i for i, cat in enumerate(categories)}
    codes = category_values.map(cat_to_idx).to_numpy()
    if np.any(pd.isna(codes)):
        missing = sorted(category_values[pd.isna(codes)].dropna().unique().tolist())
        raise ValueError(f"Unexpected category values: {missing}")
    codes = codes.astype(np.int64)

    n = len(codes)
    onehot = np.zeros((n, len(categories)), dtype=np.float32)
    onehot[np.arange(n), codes] = 1.0

    w = connectivities.tocsr().astype(np.float32)
    neighbor_counts = w.dot(onehot)
    local_counts = neighbor_counts + onehot
    local_total = np.asarray(w.sum(axis=1)).ravel().astype(np.float32) + 1.0
    p = local_counts / local_total[:, None]
    return category_values.index, p

def _rowwise_jsd(p, q):
    p64 = p.astype(np.float64, copy=False)
    q64 = np.asarray(q, dtype=np.float64)
    if q64.ndim == 1:
        q64 = np.broadcast_to(q64[None, :], p64.shape)
    m = 0.5 * (p64 + q64)

    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.where(p64 > 0, p64 * np.log(p64 / m), 0.0).sum(axis=1)
        kl_qm = np.where(q64 > 0, q64 * np.log(q64 / m), 0.0).sum(axis=1)
    jsd = 0.5 * (kl_pm + kl_qm)
    return jsd

def _local_jsd_scores(connectivities, category_values, categories):
    """Per-cell local metadata association score from a weighted neighbor graph.

    For each cell, this compares its local neighbor category distribution against
    the global category distribution with Jensen-Shannon divergence.
    """
    index, p = _local_category_distribution(connectivities, category_values, categories)
    category_values = pd.Series(category_values, dtype="string")
    q = category_values.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=np.float64)
    q = q / q.sum()
    jsd = _rowwise_jsd(p, q)
    jsd_norm = jsd / np.log(2)

    p64 = p.astype(np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = np.where(p64 > 0, -p64 * np.log(p64), 0.0).sum(axis=1)
    entropy_norm = entropy / np.log(len(categories)) if len(categories) > 1 else np.zeros_like(entropy)
    purity = p64.max(axis=1)
    dominant = np.array(categories, dtype=object)[p64.argmax(axis=1)]

    return pd.DataFrame(
        {
            "local_jsd": jsd,
            "local_jsd_norm": jsd_norm,
            "local_entropy_norm": entropy_norm,
            "local_purity": purity,
            "local_dominant_category": dominant,
        },
        index=index,
    )

def _sample_balanced_sex_probability_by_context(sample, context, sex, context_categories, sex_categories):
    sample_df = pd.DataFrame(
        {
            "sample": pd.Series(sample, dtype="string").to_numpy(),
            "context": pd.Series(context, dtype="string").to_numpy(),
            "sex": pd.Series(sex, dtype="string").str.lower().to_numpy(),
        }
    )
    # Each donor sample contributes once per context.
    sample_df = sample_df[sample_df["sex"].isin(sex_categories)].drop_duplicates(["sample", "context", "sex"])
    sample_counts = pd.crosstab(sample_df["context"], sample_df["sex"])
    sample_counts = sample_counts.reindex(index=context_categories, columns=sex_categories, fill_value=0)
    # Haldane-Anscombe 0.5 pseudocount.
    sample_counts = sample_counts.astype(float) + 0.5
    return sample_counts.div(sample_counts.sum(axis=1), axis=0)

def _plot_umap_score(umap, score, out_prefix, title, cbar_label, cmap="magma", point_size=2.0):
    finite = np.isfinite(score)
    vmax = np.nanpercentile(score[finite], 99.5) if finite.any() else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0

    rng = np.random.default_rng(17)
    order = rng.permutation(len(score))

    fig, ax = plt.subplots(figsize=(13.5, 13.5))
    ax.scatter(
        umap[order, 0],
        umap[order, 1],
        s=point_size,
        c=score[order],
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        alpha=0.88,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(title, fontsize=18, fontweight="semibold", pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")

    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin=0, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.012)
    cbar.set_label(cbar_label, fontsize=13)
    cbar.ax.tick_params(labelsize=11)

    fig.subplots_adjust(left=0.01, right=0.94, top=0.96, bottom=0.01)
    fig.savefig(out_prefix.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".png"), dpi=240, bbox_inches="tight")
    plt.close(fig)

def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(H5AD_PATH, backed="r")
    try:
        for key in [TISSUE_COL, SEX_COL, SAMPLE_COL, STUDY_COL, DATASET_COL]:
            if key not in adata.obs:
                raise ValueError(f"Missing obs column: {key}")
        if UMAP_KEY not in adata.obsm:
            raise ValueError(f"Missing obsm key: {UMAP_KEY}")
        if CONNECTIVITIES_KEY not in adata.obsp:
            raise ValueError(f"Missing obsp key: {CONNECTIVITIES_KEY}")

        neighbors_params = dict(adata.uns.get("neighbors", {}).get("params", {}))

        obs_names = adata.obs_names.to_numpy()
        tissue_all = adata.obs[TISSUE_COL].astype("string")
        sex_all = adata.obs[SEX_COL].astype("string").str.lower()
        sample_all = adata.obs[SAMPLE_COL].astype("string")
        study_all = adata.obs[STUDY_COL].astype("string")
        dataset_all = adata.obs[DATASET_COL].astype("string")
        keep_tissue = tissue_all.notna()
        keep_idx = np.where(keep_tissue.to_numpy())[0]

        tissue = tissue_all.iloc[keep_idx].astype(str)
        sex = sex_all.iloc[keep_idx].astype("string")
        sample = sample_all.iloc[keep_idx].astype(str)
        study = study_all.iloc[keep_idx].astype(str)
        dataset = dataset_all.iloc[keep_idx].astype(str)
        umap = np.asarray(adata.obsm[UMAP_KEY])[keep_idx, :]
        conn = adata.obsp[CONNECTIVITIES_KEY][keep_idx, :][:, keep_idx]
    finally:
        adata.file.close()

    if not sparse.issparse(conn):
        conn = sparse.csr_matrix(conn)
    conn = conn.tocsr()

    tissue_categories = tissue.value_counts().index.tolist()
    tissue_scores = _local_jsd_scores(conn, tissue, tissue_categories)
    tissue_scores = tissue_scores.rename(
        columns={
            "local_jsd": "local_tissue_jsd",
            "local_jsd_norm": "local_tissue_jsd_norm",
            "local_entropy_norm": "local_tissue_entropy_norm",
            "local_purity": "local_tissue_purity",
            "local_dominant_category": "local_dominant_tissue",
        }
    )

    score_df = pd.DataFrame(
        {
            "obs_name": obs_names[keep_idx],
            "sample_batch": sample.to_numpy(),
            "study": study.to_numpy(),
            "dataset_name": dataset.to_numpy(),
            "tissue": tissue.to_numpy(),
            "sample_sex": sex.to_numpy(),
        },
        index=tissue.index,
    )
    score_df = pd.concat([score_df, tissue_scores], axis=1)

    sex_valid = sex.isin(SEX_CATEGORIES).to_numpy()
    sex_scores = _local_jsd_scores(
        conn[sex_valid, :][:, sex_valid],
        sex.iloc[np.where(sex_valid)[0]].astype(str),
        SEX_CATEGORIES,
    ).rename(
        columns={
            "local_jsd": "local_sex_jsd",
            "local_jsd_norm": "local_sex_jsd_norm",
            "local_entropy_norm": "local_sex_entropy_norm",
            "local_purity": "local_sex_purity",
            "local_dominant_category": "local_dominant_sex",
        }
    )
    for col in sex_scores.columns:
        if sex_scores[col].dtype == object:
            score_df[col] = pd.Series(pd.NA, index=score_df.index, dtype="string")
        else:
            score_df[col] = np.nan
    score_df.loc[sex_scores.index, sex_scores.columns] = sex_scores

    sex_conn = conn[sex_valid, :][:, sex_valid]
    sex_tissue = tissue.iloc[np.where(sex_valid)[0]].astype(str)
    sex_sample = sample.iloc[np.where(sex_valid)[0]].astype(str)
    sex_study = study.iloc[np.where(sex_valid)[0]].astype(str)
    sex_values = sex.iloc[np.where(sex_valid)[0]].astype(str)
    _, local_tissue_dist_for_sex = _local_category_distribution(sex_conn, sex_tissue, tissue_categories)
    _, local_sex_dist = _local_category_distribution(sex_conn, sex_values, SEX_CATEGORIES)
    sex_prob_by_tissue = _sample_balanced_sex_probability_by_context(
        sex_sample,
        sex_tissue,
        sex_values,
        tissue_categories,
        SEX_CATEGORIES,
    )
    expected_local_sex_dist = local_tissue_dist_for_sex @ sex_prob_by_tissue.loc[tissue_categories, SEX_CATEGORIES].to_numpy()
    tissue_adjusted_sex_jsd = _rowwise_jsd(local_sex_dist, expected_local_sex_dist)
    tissue_adjusted_sex_jsd_norm = tissue_adjusted_sex_jsd / np.log(2)
    valid_index = sex.iloc[np.where(sex_valid)[0]].index
    score_df["local_sex_tissue_adjusted_jsd"] = np.nan
    score_df["local_sex_tissue_adjusted_jsd_norm"] = np.nan
    score_df.loc[valid_index, "local_sex_tissue_adjusted_jsd"] = tissue_adjusted_sex_jsd
    score_df.loc[valid_index, "local_sex_tissue_adjusted_jsd_norm"] = tissue_adjusted_sex_jsd_norm

    sex_tissue_study = sex_tissue.astype(str) + " || " + sex_study.astype(str)
    tissue_study_categories = sex_tissue_study.value_counts().index.tolist()
    _, local_tissue_study_dist_for_sex = _local_category_distribution(
        sex_conn,
        sex_tissue_study,
        tissue_study_categories,
    )
    sex_prob_by_tissue_study = _sample_balanced_sex_probability_by_context(
        sex_sample,
        sex_tissue_study,
        sex_values,
        tissue_study_categories,
        SEX_CATEGORIES,
    )
    expected_local_sex_dist_tissue_study = (
        local_tissue_study_dist_for_sex
        @ sex_prob_by_tissue_study.loc[tissue_study_categories, SEX_CATEGORIES].to_numpy()
    )
    tissue_study_adjusted_sex_jsd = _rowwise_jsd(local_sex_dist, expected_local_sex_dist_tissue_study)
    tissue_study_adjusted_sex_jsd_norm = tissue_study_adjusted_sex_jsd / np.log(2)
    score_df["local_sex_tissue_study_adjusted_jsd"] = np.nan
    score_df["local_sex_tissue_study_adjusted_jsd_norm"] = np.nan
    score_df.loc[valid_index, "local_sex_tissue_study_adjusted_jsd"] = tissue_study_adjusted_sex_jsd
    score_df.loc[valid_index, "local_sex_tissue_study_adjusted_jsd_norm"] = tissue_study_adjusted_sex_jsd_norm

    score_df["local_metadata_association_score"] = np.nanmax(
        score_df[["local_tissue_jsd_norm", "local_sex_tissue_study_adjusted_jsd_norm"]].to_numpy(dtype=float),
        axis=1,
    )

    score_path = OUT_PREFIX.with_name(OUT_PREFIX.name + "_scores.tsv.gz")
    score_df.to_csv(score_path, sep="\t", index=False, compression="gzip")

    _plot_umap_score(
        umap,
        score_df["local_tissue_jsd_norm"].to_numpy(dtype=float),
        OUT_PREFIX.with_name(OUT_PREFIX.name + "_umap_tissue_jsd_norm"),
        "Local tissue association",
        "local JSD vs global tissue distribution",
        cmap="magma",
    )
    _plot_umap_score(
        umap,
        score_df["local_sex_jsd_norm"].to_numpy(dtype=float),
        OUT_PREFIX.with_name(OUT_PREFIX.name + "_umap_sex_jsd_norm"),
        "Local sex association, unadjusted",
        "local JSD vs global sex distribution",
        cmap="viridis",
    )
    _plot_umap_score(
        umap,
        score_df["local_sex_tissue_adjusted_jsd_norm"].to_numpy(dtype=float),
        OUT_PREFIX.with_name(OUT_PREFIX.name + "_umap_sex_tissue_adjusted_jsd_norm"),
        "Local sex association, tissue-adjusted",
        "local JSD vs tissue-expected sex distribution",
        cmap="viridis",
    )
    _plot_umap_score(
        umap,
        score_df["local_sex_tissue_study_adjusted_jsd_norm"].to_numpy(dtype=float),
        OUT_PREFIX.with_name(OUT_PREFIX.name + "_umap_sex_tissue_study_adjusted_jsd_norm"),
        "Local sex association, tissue+study-adjusted",
        "local JSD vs tissue+study expected sex distribution",
        cmap="viridis",
    )
    _plot_umap_score(
        umap,
        score_df["local_metadata_association_score"].to_numpy(dtype=float),
        OUT_PREFIX.with_name(OUT_PREFIX.name + "_umap_metadata_association_score"),
        "Local metadata association",
        "max(tissue JSD, tissue+study-adjusted sex JSD)",
        cmap="inferno",
    )

    neighbors_params_str = ", ".join(f"{k}={neighbors_params[k]}" for k in sorted(neighbors_params))

    summary = pd.DataFrame(
        [
            {
                "n_cells_scored": len(score_df),
                "n_tissue_categories": len(tissue_categories),
                "sex_categories_used": ",".join(SEX_CATEGORIES),
                "neighbor_graph": CONNECTIVITIES_KEY,
                "neighbor_graph_source": f"adata.uns['neighbors']; {neighbors_params_str}" if neighbors_params_str else "adata.uns['neighbors']; params unrecorded",
                "score_definition": "per-cell weighted local neighbor category distribution compared with global distribution by Jensen-Shannon divergence",
                "tissue_adjusted_sex_score": "local sex distribution compared with expected sex distribution from local tissue mixture and sample-balanced P(sex|tissue); each sample contributes once per tissue-sex category; Haldane 0.5 pseudocount",
                "tissue_study_adjusted_sex_score": "local sex distribution compared with expected sex distribution from local tissue+study mixture and sample-balanced P(sex|tissue,study); each sample contributes once per tissue-study-sex category; Haldane 0.5 pseudocount",
                "normalization": "JSD divided by log(2)",
            }
        ]
    )
    summary_path = OUT_PREFIX.with_name(OUT_PREFIX.name + "_manifest.tsv")
    summary.to_csv(summary_path, sep="\t", index=False)

    print(f"wrote {score_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {OUT_PREFIX.with_name(OUT_PREFIX.name + '_umap_tissue_jsd_norm.pdf')}")
    print(f"wrote {OUT_PREFIX.with_name(OUT_PREFIX.name + '_umap_sex_jsd_norm.pdf')}")
    print(f"wrote {OUT_PREFIX.with_name(OUT_PREFIX.name + '_umap_sex_tissue_adjusted_jsd_norm.pdf')}")
    print(f"wrote {OUT_PREFIX.with_name(OUT_PREFIX.name + '_umap_sex_tissue_study_adjusted_jsd_norm.pdf')}")
    print(f"wrote {OUT_PREFIX.with_name(OUT_PREFIX.name + '_umap_metadata_association_score.pdf')}")
    print(f"n_cells_scored: {len(score_df)}")

if __name__ == "__main__":
    main()
