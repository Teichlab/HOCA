#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — atlas construction (raw -> scVI -> lineage re-integration -> reference).
# ----------------------------------------------------------------------

import gc

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
import scvi

scvi.settings.seed = 0

os.chdir(f"{HOCA_DATA}/Datahub/")

adata = sc.read_h5ad('HOCA_all_merged_raw.h5ad')

# Keep only Disease_level5 == 'Normal'
mask = adata.obs["Disease_level5"].astype(str) == "Normal"
adata = adata[mask, :].copy()

gc.collect()

print(adata)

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
    adata,
    batch_col="sample_batch",
    cells_per_batch=100,
    random_state=0
)

print(res_all)
print("\nNon-integer-like batches:")
print(res_all.loc[~res_all["integer_like"], "sample_batch"].tolist())

del adata.raw

gc.collect()

# First convert X to standard CSR
if sp.issparse(adata.X):
    adata.X = adata.X.tocsr()
    adata.X.indices = adata.X.indices.astype(np.int64, copy=False)
    adata.X.indptr = adata.X.indptr.astype(np.int64, copy=False)

adata.layers['counts'] = adata.X.copy()

ribo_genes = pd.read_table(
    os.path.join(os.environ.get("HOCA_PKG", "."), "resources", "KEGG_RIBOSOME.txt"),
    header=None,
)
adata.var['mt'] = adata.var_names.str.startswith('MT-')  # annotate the group of mitochondrial genes as 'mt'
adata.var['ribo'] = adata.var_names.isin(ribo_genes[0].values)
sc.pp.calculate_qc_metrics(adata, qc_vars=['mt', 'ribo'], percent_top=None, log1p=False, inplace=True)

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

cell_cycle_genes = [x.strip() for x in open(os.path.join(os.environ.get("HOCA_PKG", "."), "resources", "regev_lab_cell_cycle_genes.txt"))]
s_genes = cell_cycle_genes[:43]
g2m_genes = cell_cycle_genes[43:]
sc.tl.score_genes_cell_cycle(adata, s_genes=s_genes, g2m_genes=g2m_genes)

gc.collect()

sc.pp.highly_variable_genes(
    adata,
    flavor="seurat_v3",
    batch_key="sample_batch",layer = 'counts',
    n_top_genes=7500,span=0.95,   
    subset=False
)

# Subset to HVGs
train_adata = adata[:, adata.var['highly_variable']].copy()

# Set up the data for the scVI model
scvi.model.SCVI.setup_anndata(train_adata,layer = 'counts', batch_key='sample_batch',
                              continuous_covariate_keys=['G2M_score','S_score'])

# Define model parameters
arches_params = {
    "use_layer_norm": "both",
    "use_batch_norm": "both",
    "encode_covariates": True,
    "dropout_rate": 0.1,
    "n_layers": 1,
}

# Initialize and train the model
vae = scvi.model.SCVI(train_adata, n_latent=50, gene_likelihood="nb", **arches_params)
vae.train(
    early_stopping=True,
    train_size=0.9,
    early_stopping_patience=45,
    max_epochs=1000, 
    batch_size=9192, 
    limit_train_batches=20
)

# Get the latent representation and store it in adata
adata.obsm['X_scVI'] = vae.get_latent_representation()

train_adata.obsm['X_scVI'] = vae.get_latent_representation()

# Save the model without embedding anndata into the model directory
vae.save("healthy_HOCA_raw_scvi_model", overwrite=True, save_anndata=False)

# Separately compress and save the HVG reference used for training
train_adata.write_h5ad("healthy_HOCA_raw_train_7500hvg.h5ad")

# Compute the neighbor graph
print("knn graph")
sc.pp.neighbors(adata, use_rep='X_scVI', n_neighbors=30)
# Compute UMAP

print("UMAP")
sc.tl.umap(adata, min_dist=0.00001)

adata.write_h5ad("healthy_HOCA_raw_7500hvg.h5ad")

sample_col = "sample_batch"
sex_col = "sex_ontology_term"

# human sex marker genes
female_genes = ["XIST"]
male_genes = ["RPS4Y1", "DDX3Y", "EIF1AY", "KDM5D", "UTY"]

female_genes = [g for g in female_genes if g in adata.var_names]
male_genes = [g for g in male_genes if g in adata.var_names]

print("female genes found:", female_genes)
print("male genes found:", male_genes)

def get_expr_matrix(adata, genes):
    X = adata[:, genes].X
    if sp.issparse(X):
        X = X.toarray()
    return X

sample_ids = adata.obs[sample_col].astype(str).values
unique_samples = pd.unique(sample_ids)

# expression matrix
X_f = get_expr_matrix(adata, female_genes) if len(female_genes) > 0 else None
X_m = get_expr_matrix(adata, male_genes) if len(male_genes) > 0 else None

# Clean up existing sex information
sex_series = adata.obs[sex_col].astype("string").str.strip().str.lower()
sex_series = sex_series.replace({
    "na": pd.NA,
    "nan": pd.NA,
    "none": pd.NA,
    "": pd.NA
})

# treat unknown as "no usable label"
sex_series = sex_series.where(sex_series.isin(["male", "female"]), pd.NA)

obs_sample_str = adata.obs[sample_col].astype(str)

# First aggregate the existing sex label for each sample
sample_existing_sex = {}
for sid in unique_samples:
    vals = sex_series[obs_sample_str == sid].dropna().unique()

    if len(vals) == 1:
        sample_existing_sex[sid] = vals[0]
    elif len(vals) > 1:
        # the same sample has both male and female
        sample_existing_sex[sid] = "unknown"
    else:
        sample_existing_sex[sid] = pd.NA

rows = []
for sid in unique_samples:
    idx = np.where(sample_ids == sid)[0]

    row = {
        "sample_batch": sid,
        "n_cells": len(idx),
        "metadata_sex": sample_existing_sex.get(sid, pd.NA)
    }

    # XIST
    if X_f is not None and X_f.shape[1] > 0:
        xf = X_f[idx, :]
        row["xist_mean"] = xf.mean()
        row["xist_pos_rate"] = (xf > 0).any(axis=1).mean()
    else:
        row["xist_mean"] = np.nan
        row["xist_pos_rate"] = np.nan

    # Y genes
    if X_m is not None and X_m.shape[1] > 0:
        xm = X_m[idx, :]
        row["y_mean"] = xm.mean()
        row["y_pos_rate"] = (xm > 0).any(axis=1).mean()
    else:
        row["y_mean"] = np.nan
        row["y_pos_rate"] = np.nan

    rows.append(row)

sample_sex_df = pd.DataFrame(rows)

def infer_sample_sex(row):
    if pd.notna(row["xist_mean"]) and pd.notna(row["y_mean"]):
        if row["xist_mean"] > 0.2 and row["y_mean"] < 0.05:
            return "female"
        elif row["y_mean"] > 0.05 and row["xist_mean"] < 0.2:
            return "male"
        else:
            return "unknown"
    return "unknown"

sample_sex_df["expr_inferred_sex"] = sample_sex_df.apply(infer_sample_sex, axis=1)

# Final sex: prefer metadata; otherwise fall back to expression inference
def get_final_sex(row):
    if pd.notna(row["metadata_sex"]) and row["metadata_sex"] in ["male", "female"]:
        return row["metadata_sex"]
    return row["expr_inferred_sex"]

def get_final_method(row):
    if pd.notna(row["metadata_sex"]) and row["metadata_sex"] in ["male", "female"]:
        return "metadata"
    return "expression_inference"

sample_sex_df["sample_sex"] = sample_sex_df.apply(get_final_sex, axis=1)
sample_sex_df["sample_sex_method"] = sample_sex_df.apply(get_final_method, axis=1)

# Write back to adata.obs
sex_map = dict(zip(sample_sex_df["sample_batch"], sample_sex_df["sample_sex"]))
method_map = dict(zip(sample_sex_df["sample_batch"], sample_sex_df["sample_sex_method"]))

adata.obs["sample_sex"] = adata.obs[sample_col].astype(str).map(sex_map)
adata.obs["sample_sex_method"] = adata.obs[sample_col].astype(str).map(method_map)

# Leiden clustering
run_clustering = True
if run_clustering:
    list_leiden_res = [0.01]
    print("Leiden clustering")
    for leiden_res in list_leiden_res:
        print(leiden_res)
        sc.tl.leiden(adata, resolution=leiden_res, key_added='lev1_'+str(leiden_res).replace(".", "_"))

sc.tl.leiden(adata,resolution=0.1,restrict_to=('lev1_0_01',['0']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['1']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['2']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,4']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,4,1']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,5']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,7']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,7,1']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,7,3']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,9']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['1,1']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['1,5']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['1,12']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['2,3']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['2,3,0']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['2,8']),key_added='level1')

rename_dict = {
    "0,0": "B",
        "0,1": "T",
        "0,2": "T",
        "0,3": "B",
        "0,4,0": "B",
         "0,4,1,0": "B",
    "0,4,1,1": "B",
    "0,4,1,2": "B",
    "0,4,2": "Endothelium",
        "0,5,0": "B",
    "0,5,1": "T",
    "0,5,2": "B",
        "0,6": "T",
    "0,7,0": "B",
    "0,7,1,0": "B",


    "0,7,2": "B",

    "0,8": "T",
    "0,9,1": "T",
    "0,9,2": "T",
    "0,9,0": "B",

    "1,0": "Epithelium",
    "1,1,0": "Myeloid",
    "1,1,1": "Myeloid",
    "1,1,2": "Myeloid",
    "1,1,3": "Myeloid",
    "1,1,4": "Myeloid",
    "1,1,5": "Myeloid",

    "1,2": "Epithelium",
    "1,3": "Epithelium",
    "1,5,0": "Epithelium",
    "1,5,1": "Epithelium",
    "1,5,2": "Epithelium",
    "1,6": "Myeloid",
    "1,7": "Epithelium",
    "1,8": "Epithelium",
    "1,9": "Epithelium",
    "1,10": "Myeloid",
    "1,11": "Myeloid",

    "1,12,0": "Myeloid",
    "1,12,1": "Myeloid",
    "1,12,2": "Mesenchyme",
    "1,12,3": "Epithelium",
    "1,13": "Myeloid",
    "1,14": "Epithelium",
    "1,15": "Mesenchyme",
    "1,16": "Epithelium",
    "1,17": "Epithelium",

    "2,0": "Endothelium",
    "2,1": "Mesenchyme",
    "2,2": "Mesenchyme",

    "2,3,0,0": "Mural",
    "2,3,0,1": "Mesenchyme",
    "2,3,0,2": "Mural",
    "2,3,0,3": "Mural",
    "2,3,1": "Mural",

    "2,4": "Mesenchyme",
    "2,5": "Neural",
    "2,6": "Endothelium",
    "2,7": "Neural",
    "2,8,0": "Mesenchyme",
    "2,8,1": "Mesenchyme",
    "2,8,2": "Neural",
    "2,9": "Mesenchyme",
    "2,10": "Mesenchyme",
    "2,12": "Endothelium",
    "2,13": "Endothelium",

}

# Apply the mapping to assign the new cell type names to the subcluster labels
adata.obs['celltype_level1'] = adata.obs['level1'].replace(rename_dict)

import anndata as ad
from scipy.sparse import issparse, csr_matrix

# =========================
# 0. Output directory
# =========================
outdir = "subsets_h5ad"
os.makedirs(outdir, exist_ok=True)

# =========================
# 1. Define main groups
# =========================
main_groups = [
    "B",
    "T",
    "Myeloid",
    "Epithelium",
    "Mesenchyme",
    "Neural",
    "Endothelium",
    "Mural",
]

# object, not "string": the nullable string dtype fails to write to h5ad
adata.obs["celltype_level1_merged"] = adata.obs["celltype_level1"].astype(object)

# Everything outside the eight main lineages forms the residual rare group. It is
# annotated in stage 02, where it resolves into skeletal muscle, satellite cells and
# non-myelinating Schwann cells.
mask_rare = (
    adata.obs["celltype_level1_merged"].isna() |
    ~adata.obs["celltype_level1_merged"].isin(main_groups)
)
mask_rare = pd.Series(mask_rare, index=adata.obs_names).fillna(False).to_numpy(dtype=bool)
adata.obs.loc[mask_rare, "celltype_level1_merged"] = "Rare"

adata.obs["celltype_level1_merged"] = adata.obs["celltype_level1_merged"].astype(object)

# =========================
# 3. Safe column access
# =========================
def safe_isin(obs_df, col, values):
    if col in obs_df.columns:
        return obs_df[col].isin(values)
    else:
        return pd.Series(False, index=obs_df.index)

# =========================
# 4. Clean incompatible dtypes in obs before writing the file
# Goal:
# - Keep all obs
# - But convert nullable string / pandas extension types to dtypes more stable for h5ad
# =========================
def sanitize_obs_for_h5ad(obs_df):
    obs = obs_df.copy()

    for col in obs.columns:
        s = obs[col]

        # pandas nullable string / StringDtype -> object
        if pd.api.types.is_string_dtype(s.dtype):
            obs[col] = s.astype(object)

        # pandas nullable boolean -> bool/object
        elif str(s.dtype) == "boolean":
            # cannot convert directly to bool when there are missing values; keep missing and convert to object
            if s.isna().any():
                obs[col] = s.astype(object)
            else:
                obs[col] = s.to_numpy(dtype=bool)

        # pandas nullable integer -> float or object
        elif str(s.dtype).startswith("Int"):
            if s.isna().any():
                obs[col] = s.astype(float)
            else:
                obs[col] = s.astype(np.int64)

        # category can be kept as is; the rest generally needs no change

    return obs

# =========================
# 5. Save function
# Only save:
# - X = counts
# - obs = keep all
# - var = keep
# Do not save:
# - layers / obsm / varm / obsp / varp / uns / raw
# =========================
def save_subset_counts_only(parent_adata, mask, outfile, counts_key="counts", compression="lzf"):
    mask = pd.Series(mask, index=parent_adata.obs_names).fillna(False).to_numpy(dtype=bool)

    n_cells = int(mask.sum())
    print(f"Saving {os.path.basename(outfile)} ... n_cells = {n_cells}")

    if n_cells == 0:
        print(f"  Skip: no cells matched for {outfile}")
        return

    v = parent_adata[mask, :]

    if counts_key not in v.layers.keys():
        raise KeyError(f"Layer '{counts_key}' not found in adata.layers")

    X = v.layers[counts_key]
    if not issparse(X):
        X = csr_matrix(X)
    else:
        X = X.tocsr()

    obs = sanitize_obs_for_h5ad(v.obs)
    var = v.var.copy()

    mini = ad.AnnData(X=X, obs=obs, var=var)

    # Extra safety: convert object/string to category before writing to help stable output and save space
    mini.strings_to_categoricals()

    mini.write_h5ad(outfile, compression=compression)

    del v, X, obs, var, mini
    gc.collect()

# =========================
# 6. Per-group masks
# =========================
mask_B = adata.obs["celltype_level1_merged"] == "B"
mask_T = adata.obs["celltype_level1_merged"] == "T"
mask_mye = adata.obs["celltype_level1_merged"] == "Myeloid"
mask_neu = adata.obs["celltype_level1_merged"] == "Neural"
mask_endo = adata.obs["celltype_level1_merged"] == "Endothelium"
mask_mural = adata.obs["celltype_level1_merged"] == "Mural"

# =========================
# 7. Epithelium split
# compatible with tier3 / tier_3
# =========================
mask_epi = adata.obs["celltype_level1_merged"] == "Epithelium"

tier3_col = None
for c in ["tier3", "tier_3"]:
    if c in adata.obs.columns:
        tier3_col = c
        break

mask_tier3_gland = safe_isin(adata.obs, tier3_col, ["Salivary Glands"]) if tier3_col else pd.Series(False, index=adata.obs.index)

mask_gland_epi = mask_epi & mask_tier3_gland
mask_other_epi = mask_epi & (~mask_gland_epi)

# =========================
# 8. Mesenchyme split
# compatible with tier5 / tier_5
# =========================
mask_mes = adata.obs["celltype_level1_merged"] == "Mesenchyme"

tier5_col = None
for c in ["tier5", "tier_5"]:
    if c in adata.obs.columns:
        tier5_col = c
        break

if tier5_col:
    mask_dental_mes = mask_mes & (adata.obs[tier5_col] == "Dental Pulp")
    mask_other_mes = mask_mes & (adata.obs[tier5_col] != "Dental Pulp")
else:
    mask_dental_mes = pd.Series(False, index=adata.obs.index)
    mask_other_mes = mask_mes.copy()

# =========================
# 9. Save one by one
# =========================
save_subset_counts_only(adata, mask_B,          os.path.join(outdir, "B.h5ad"))
save_subset_counts_only(adata, mask_T,          os.path.join(outdir, "T.h5ad"))
save_subset_counts_only(adata, mask_mye,        os.path.join(outdir, "Myeloid.h5ad"))
save_subset_counts_only(adata, mask_gland_epi,  os.path.join(outdir, "gland_epi.h5ad"))
save_subset_counts_only(adata, mask_other_epi,  os.path.join(outdir, "other_epi.h5ad"))
save_subset_counts_only(adata, mask_dental_mes, os.path.join(outdir, "dental_mes.h5ad"))
save_subset_counts_only(adata, mask_other_mes,  os.path.join(outdir, "other_mes.h5ad"))
save_subset_counts_only(adata, mask_neu,        os.path.join(outdir, "Neural.h5ad"))
save_subset_counts_only(adata, mask_endo,       os.path.join(outdir, "Endothelium.h5ad"))
save_subset_counts_only(adata, mask_mural,      os.path.join(outdir, "Mural.h5ad"))
save_subset_counts_only(adata, mask_rare,       os.path.join(outdir, "Rare.h5ad"))

print("Done.")

adata.write_h5ad("healthy_HOCA_raw_7500hvg_lineage.h5ad")

adata.write_h5ad(
    "HOCA_healthy_core_merge.h5ad",
    compression="gzip" ,      # or "lzf"
    compression_opts=2           # gzip level 0-9 (optional; larger number = smaller file but slower)
)
