#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — merge per-lineage raw h5ads, transfer r1 labels/lineage, split into normal / disease.
# ----------------------------------------------------------------------

import gc

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
from anndata.experimental import concat_on_disk

base_dir = f"{HOCA_DATA}/h5ad/"

files = [
    "HOCA_B.h5ad",
    "HOCA_non_gland_epithelium.h5ad",
    "HOCA_Myeloid.h5ad",
    "HOCA_dental_fibroblast.h5ad",
    "HOCA_Non_dental_mesenchyme.h5ad",
    "HOCA_endothelium.h5ad",
    "HOCA_T.h5ad",
    "HOCA_gland_epithelium.h5ad",
    "HOCA_neural.h5ad",
    "HOCA_mural.h5ad",
    "HOCA_muscle.h5ad",
]

in_files = [os.path.join(base_dir, f) for f in files]
out_file = os.path.join(base_dir, "HOCA_merged_raw_counts.h5ad")

concat_on_disk(
    in_files=in_files,
    out_file=out_file,
    axis=0,
    join="outer",
)

print("saved to:", out_file)

adata_raw  = sc.read_h5ad(f"{HOCA_DATA}/h5ad/HOCA_merged_raw_counts.h5ad")

adata  = sc.read_h5ad(f"{HOCA_DATA}/h5ad/HOCA_all_raw.h5ad")

# First confirm indices are unique
print("adata obs unique:", adata.obs_names.is_unique)
print("adata_raw obs unique:", adata_raw.obs_names.is_unique)

# Confirm celltype_lineage is present in adata
if "celltype_lineage" not in adata.obs.columns:
    raise ValueError("celltype_lineage not in adata.obs")

# Default everything to LowQ first
adata_raw.obs["celltype_lineage"] = "LowQ"

# Find cells shared by both
common_cells = adata_raw.obs_names.intersection(adata.obs_names)
print("matched cells:", len(common_cells))
print("unmatched cells in adata_raw:", adata_raw.n_obs - len(common_cells))

# Assign celltype_lineage of matched cells from adata to adata_raw
# matched cells without an r1 annotation stay LowQ
r1_src = adata.obs.loc[common_cells, "celltype_lineage"]
adata_raw.obs.loc[common_cells, "celltype_lineage"] = np.where(
    r1_src.isna(), "LowQ", r1_src.astype(str).values
)

adata_raw.obs["celltype_lineage"] = adata_raw.obs["celltype_lineage"].astype("category")

# Check the result
print(adata_raw.obs["celltype_lineage"].value_counts(dropna=False).head(20))

os.chdir(f"{HOCA_DATA}/Datahub/")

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

res_all = check_all_batches_integer(
    adata_raw,
    batch_col="sample_batch",
    cells_per_batch=300,
    random_state=0
)

print(res_all)
print("\nNon-integer-like batches:")
print(res_all.loc[~res_all["integer_like"], "sample_batch"].tolist())

# First convert X to standard CSR
if sp.issparse(adata_raw.X):
    adata_raw.X = adata_raw.X.tocsr()
    adata_raw.X.indices = adata_raw.X.indices.astype(np.int64, copy=False)
    adata_raw.X.indptr = adata_raw.X.indptr.astype(np.int64, copy=False)

print("Cell count per celltype_lineage:")
print(adata_raw.obs["celltype_lineage"].value_counts(dropna=False).to_string())

if "Lineage1" not in adata.obs.columns:
    raise ValueError("Lineage1 not in adata.obs")

# Transfer Lineage1 from the annotated object; unmatched cells stay missing
adata_raw.obs["Lineage1"] = pd.NA

# Find shared cells
common_cells = adata_raw.obs_names.intersection(adata.obs_names)
print("matched cells:", len(common_cells))
print("unmatched cells in adata_raw:", adata_raw.n_obs - len(common_cells))

# Assign values, leaving cells without a lineage missing
lin_src = adata.obs.loc[common_cells, "Lineage1"]
adata_raw.obs.loc[common_cells, "Lineage1"] = lin_src.astype(str).where(lin_src.notna()).values

adata_raw.obs["Lineage1"] = adata_raw.obs["Lineage1"].astype("category")

adata_raw.write_h5ad(f"{HOCA_DATA}/h5ad/HOCA_merged_raw_counts.h5ad")

del adata

gc.collect()

# 1. Define mask first
mask_keep = ~adata_raw.obs["celltype_lineage"].isin(["LowQ"])
mask_normal = mask_keep & adata_raw.obs["Disease_level4"].eq("Normal")
mask_other = mask_keep & adata_raw.obs["Disease_level4"].ne("Normal")

# 2. Slice two subsets directly from adata_raw
adata_normal = adata_raw[mask_normal]
adata_other = adata_raw[mask_other]

# 3. Check the result
print("kept cells:", mask_keep.sum())
print("adata_normal:", adata_normal.shape)
print("adata_other:", adata_other.shape)

print("\nDisease_level4 categories in adata_normal:")
print(adata_raw.obs.loc[mask_normal, "Disease_level4"].value_counts(dropna=False).to_string())

print("\nDisease_level4 categories in adata_other:")
print(adata_raw.obs.loc[mask_other, "Disease_level4"].value_counts(dropna=False).to_string())

os.chdir(f"{HOCA_DATA}/h5ad/")

adata_normal.write_h5ad("HOCA_normal_raw.h5ad")
adata_other.write_h5ad("HOCA_disease_raw.h5ad")
