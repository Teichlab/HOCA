#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — split the normal / disease raw atlas into per-lineage subsets by tissue.
# ----------------------------------------------------------------------

import gc

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
from scipy.sparse import issparse, csr_matrix

os.chdir(f"{HOCA_DATA}/h5ad/")

LINEAGE_COL = "Lineage1"
TISSUE_COL = "tissue"

gland_tissues = {
    "Parotid Gland",
    "Labial Minor Salivary Gland",
    "Submandibular Gland",
    "Lingual Minor Salivary Gland",
    "Soft Palate Minor Salivary Gland",
}

dental_mes_tissues = {
    "Dental Pulp",
    "Apical Papilla",
}


def check_all_batches_integer(
    adata,
    batch_col="sample_batch",
    cells_per_batch=300,
    atol=1e-8,
    random_state=0,
):
    rng = np.random.default_rng(random_state)

    if batch_col not in adata.obs.columns:
        raise ValueError(f"{batch_col} not in adata.obs")

    batches = adata.obs[batch_col].astype(str)
    unique_batches = batches.unique()

    results = []

    for b in unique_batches:
        idx = np.flatnonzero(batches.values == b)

        if len(idx) > cells_per_batch:
            idx = rng.choice(idx, size=cells_per_batch, replace=False)

        X_sub = adata.X[idx]

        if sp.issparse(X_sub):
            vals = X_sub.data
        else:
            vals = np.asarray(X_sub).ravel()

        if vals.size == 0:
            is_int_like = True
        else:
            is_int_like = np.all(np.isclose(vals, np.round(vals), atol=atol))

        results.append({
            "sample_batch": b,
            "n_cells_checked": len(idx),
            "n_values_checked": vals.size,
            "integer_like": bool(is_int_like),
        })

    return pd.DataFrame(results).sort_values("sample_batch").reset_index(drop=True)


def sanitize_obs_for_h5ad(obs_df):
    obs = obs_df.copy()

    for col in obs.columns:
        s = obs[col]

        if pd.api.types.is_string_dtype(s.dtype):
            obs[col] = s.astype(object)

        elif str(s.dtype) == "boolean":
            if s.isna().any():
                obs[col] = s.astype(object)
            else:
                obs[col] = s.to_numpy(dtype=bool)

        elif str(s.dtype).startswith("Int"):
            if s.isna().any():
                obs[col] = s.astype(float)
            else:
                obs[col] = s.astype(np.int64)

    return obs


def save_subset_X_only(parent_adata, mask, outfile, compression="lzf"):
    mask = pd.Series(mask, index=parent_adata.obs_names).fillna(False).to_numpy(dtype=bool)

    n_cells = int(mask.sum())
    print(f"Saving {os.path.basename(outfile)} ... n_cells = {n_cells}")

    if n_cells == 0:
        print(f"  Skip: no cells matched for {outfile}")
        return

    v = parent_adata[mask, :]

    X = v.X
    if not issparse(X):
        X = csr_matrix(X)
    else:
        X = X.tocsr()

    obs = sanitize_obs_for_h5ad(v.obs)
    var = v.var.copy()

    mini = ad.AnnData(X=X, obs=obs, var=var)
    mini.strings_to_categoricals()
    mini.write_h5ad(outfile, compression=compression)

    del v, X, obs, var, mini
    gc.collect()


def split_by_lineage(in_file, outdir, prefix):
    adata = sc.read_h5ad(in_file)
    os.makedirs(outdir, exist_ok=True)

    for col in [LINEAGE_COL, TISSUE_COL]:
        if col not in adata.obs.columns:
            raise KeyError(f"Column '{col}' not found in adata.obs")

    res_all = check_all_batches_integer(adata)
    print(res_all)
    print("\nNon-integer-like batches:")
    print(res_all.loc[~res_all["integer_like"], "sample_batch"].tolist())

    # All subsets exclude tissue == unknown / NA / empty string
    tissue_raw = adata.obs[TISSUE_COL]
    tissue_str = tissue_raw.astype(str).str.strip()
    mask_known_tissue = (
        tissue_raw.notna() &
        tissue_str.ne("") &
        tissue_str.str.lower().ne("unknown")
    )
    mask_known_tissue = pd.Series(
        mask_known_tissue, index=adata.obs_names
    ).fillna(False).to_numpy(dtype=bool)

    mask_gland_tissue = tissue_str.isin(gland_tissues).to_numpy(dtype=bool)
    mask_dental_mes_tissue = tissue_str.isin(dental_mes_tissues).to_numpy(dtype=bool)

    lineage = adata.obs[LINEAGE_COL].astype(str)

    def lin(name):
        return mask_known_tissue & lineage.eq(name).to_numpy(dtype=bool)

    mask_epi = lin("Epithelium")
    mask_mes = lin("Mesenchyme")

    subsets = {
        "T": lin("T"),
        "B": lin("B"),
        "Myeloid": lin("Myeloid"),
        "Gland_epithelium": mask_epi & mask_gland_tissue,
        "Other_epithelium": mask_epi & (~mask_gland_tissue),
        "Dental_mesenchyme": mask_mes & mask_dental_mes_tissue,
        "Other_mesenchyme": mask_mes & (~mask_dental_mes_tissue),
        "Neural": lin("Neural"),
        "Endothelium": lin("Endothelium"),
        "Mural": lin("Mural"),
        "Muscle": lin("Muscle"),
    }

    for name, mask in subsets.items():
        print(f"{prefix}{name}:", int(mask.sum()))

    for name, mask in subsets.items():
        save_subset_X_only(adata, mask, os.path.join(outdir, f"{prefix}{name}.h5ad"))

    print("Done.")

    del adata
    gc.collect()


split_by_lineage("HOCA_normal_raw.h5ad", "healthy_subset", "Healthy_")
split_by_lineage("HOCA_disease_raw.h5ad", "disease_subset", "Disease_")
