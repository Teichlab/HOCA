#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — All (healthy + disease) raw QC + scVI filter + lineage split prior to disease projection.

import gc

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scvi
scvi.settings.seed = 0
import scipy.sparse as sp
from scipy.sparse import issparse, csr_matrix

os.chdir(f"{HOCA_DATA}/Datahub/")

adata = sc.read_h5ad('HOCA_all_raw.h5ad')

del adata.raw

print(type(adata.X))
print(adata.X.dtype)

# Convert X to standard CSR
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

print("adata obs unique:", adata.obs_names.is_unique)
print("adata var unique:", adata.var_names.is_unique)

print("adata duplicated obs:", adata.obs_names.duplicated().sum())
print("adata duplicated var:", adata.var_names.duplicated().sum())

dup_mask = adata.obs_names.duplicated(keep=False)

dup_df = adata.obs.loc[dup_mask, ["sample_batch"]].copy()
dup_df["obs_name"] = adata.obs_names[dup_mask]

# By obs_name, see which sample_batch values it appears in
dup_summary = (
    dup_df.groupby("obs_name")["sample_batch"]
    .agg(["count", lambda x: list(pd.unique(x))])
    .rename(columns={"<lambda_0>": "sample_batches"})
    .sort_values("count", ascending=False)
)

print(dup_summary.head(20))

adata.obs_names = adata.obs["sample_batch"].astype(str) + "_" + adata.obs_names.astype(str)
adata.obs_names_make_unique()

sc.pp.highly_variable_genes(
    adata,
    flavor="seurat_v3",
    batch_key="sample_batch",
    layer="counts",
    n_top_genes=7500,span=0.95,
    subset=False
)

adata.X = adata.layers['counts'].copy()

del adata.layers['counts']

gc.collect()

adata.write_h5ad("HOCA_all_merged_raw.h5ad")

# Subset to HVGs
train_adata = adata[:, adata.var['highly_variable']].copy()

# Set up the data for the scVI model
scvi.model.SCVI.setup_anndata(train_adata, batch_key='sample_batch',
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
    max_epochs=3000,
    batch_size=9192,
    limit_train_batches=20
)

# Get the latent representation and store it in adata
adata.obsm['X_scVI'] = vae.get_latent_representation()

train_adata.obsm['X_scVI'] = vae.get_latent_representation()

# Save the model without packing anndata into the model directory
vae.save("all_HOCA_raw_scvi_model", overwrite=True, save_anndata=False)

# Separately compress and save the HVG reference used for training
train_adata.write_h5ad("all_HOCA_raw_train_7500hvg.h5ad")

pd.Series(train_adata.var_names).to_csv(
    "HOCA_all_genes.txt",
    index=False,
    header=False
)

# Compute the neighbor graph
print("knn graph")
sc.pp.neighbors(adata, use_rep='X_scVI', n_neighbors=30)
# Compute UMAP

print("UMAP")
sc.tl.umap(adata, min_dist=0.00001)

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
        # the same sample contains both male and female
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

    row["sex_score"] = row["y_mean"] - row["xist_mean"]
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

# Final sex: prefer metadata, fall back to expression inference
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

adata.write_h5ad("all_HOCA_raw_7500hvg.h5ad")

sc.tl.leiden(adata,resolution=0.1,restrict_to=('lev1_0_01',['0']),key_added='level1')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('level1',['0,0']),key_added='leiden_split')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split',['0,1']),key_added='leiden_split2')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split2',['0,1,1']),key_added='leiden_split3')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split3',['0,1,2']),key_added='leiden_split4')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split4',['0,1,1,0']),key_added='leiden_split5')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split5',['0,13']),key_added='leiden_split6')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split6',['0,3']),key_added='leiden_split7')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split7',['0,5']),key_added='leiden_split8')

sc.tl.leiden(adata,resolution=0.1,restrict_to=('leiden_split8',['0,5,0']),key_added='leiden_split9')


print(adata.obs["celltype_level4"].value_counts())


rename_dict = {
       "0,0,0": "T",
    "0,0,1": "T",
    "0,10": "T",
    "0,11": "T",

    "0,9": "Muscle",
    "0,3,3": "Muscle",

    "3": "Muscle",

    "4": "Muscle",
    "5": "Muscle",
    "6": "Muscle",

    "7": "Muscle",
    "0,12": "Muscle",
    "9": "Muscle",
    "10": "Muscle",
    "11": "Muscle",
    "12": "Muscle",
    "0,1,6": "Muscle",

    "13": "Muscle",
    "0,14": "Muscle",
    "0,15": "Muscle",
    "0,1,8": "Muscle",
    "14": "Muscle",
    "0,13,1": "Muscle",
    "0,13,2": "Muscle",
    "0,16": "Muscle",
    "0,1,7": "Muscle",
    "0,13,0": "Muscle",
    "0,0,2": "Muscle",
    "0,17": "Muscle",
    "0,13,3": "Muscle",
    "0,1,1,0,2": "Muscle",
    "0,1,1,0,3": "Muscle",
    "0,5,6": "Muscle",
    "0,5,7": "Muscle",
    "0,5,8": "Muscle",

    "0,2": "B",
    "0,5,1": "B",
    "0,5,2": "B",
    "0,5,3": "B",
    "0,5,4": "B",
    "0,5,5": "B",
    "0,5,9": "B",
    "0,5,0,0": "B",
    "0,5,0,2": "B",

     "0,1,0": "Epithelium",
     "0,6": "Epithelium",
     "0,1,3": "Epithelium",
     "0,1,4": "Epithelium",
     "0,1,5": "Epithelium",
     "0,1,1,1": "Epithelium",
     "0,1,1,0,0": "Epithelium",
    "0,1,1,0,4": "Epithelium",
    "0,1,1,3": "Epithelium",

    "0,3,0": "Mesenchyme",
    "0,3,1": "Mesenchyme",
    "0,3,2": "Mesenchyme",
    "8": "Mesenchyme",
        "0,3,4": "Mesenchyme",
    "0,3,6": "Mesenchyme",

    "1": "Endothelium",

    "0,4": "Myeloid",
    "0,8": "Myeloid",
    "0,1,2,3": "Myeloid",
    "0,1,1,0,1": "Myeloid",
    "0,5,0,1": "Myeloid",
     "0,3,5": "Muscle",

    "0,7": "Mural",

    "2": "Neural",

    "0,1,2,0": "LowQ",
    "0,1,1,2": "LowQ",
    "0,1,2,2": "LowQ",
    "0,1,2,1": "LowQ"

    }

adata.obs['Lineage1'] = adata.obs['leiden_split9'].astype(str).map(rename_dict).fillna('Unassigned')

adata.obs['level1'] = adata.obs['leiden_split9'].copy()

cols_to_drop = [col for col in adata.obs.columns if col.startswith('leiden_split')]
adata.obs = adata.obs.drop(columns=cols_to_drop)

# =========================
# 0. Output directory
# =========================
outdir = "subsets_h5ad"
os.makedirs(outdir, exist_ok=True)

# =========================
# 1. Basic settings
# =========================
lineage_col = "Lineage1"
tissue_col = "tissue"

# =========================
# 2. Check required columns
# =========================
for col in [lineage_col, tissue_col]:
    if col not in adata.obs.columns:
        raise KeyError(f"Column '{col}' not found in adata.obs")

# =========================
# 3. Unified tissue handling
# All subsets exclude tissue == unknown / null / empty string
# =========================
tissue_raw = adata.obs[tissue_col]
tissue_str = tissue_raw.astype(str).str.strip()
tissue_lower = tissue_str.str.lower()

mask_known_tissue = (
    tissue_raw.notna() &
    tissue_str.ne("") &
    tissue_lower.ne("unknown")
)
mask_known_tissue = pd.Series(
    mask_known_tissue, index=adata.obs_names
).fillna(False).to_numpy(dtype=bool)

# =========================
# 4. Define tissue groups
# =========================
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

mask_gland_tissue = tissue_str.isin(gland_tissues).to_numpy(dtype=bool)
mask_dental_mes_tissue = tissue_str.isin(dental_mes_tissues).to_numpy(dtype=bool)

# =========================
# 5. Clean obs dtype
# =========================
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

# =========================
# 6. Save function
# Save adata.X directly as counts
# =========================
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

# =========================
# 7. Masks for each population
# =========================
lineage = adata.obs[lineage_col].astype(str)

mask_T     = mask_known_tissue & lineage.eq("T").to_numpy(dtype=bool)
mask_B     = mask_known_tissue & lineage.eq("B").to_numpy(dtype=bool)
mask_mye   = mask_known_tissue & lineage.eq("Myeloid").to_numpy(dtype=bool)
mask_lowq  = mask_known_tissue & lineage.eq("LowQ").to_numpy(dtype=bool)
mask_neu   = mask_known_tissue & lineage.eq("Neural").to_numpy(dtype=bool)
mask_endo  = mask_known_tissue & lineage.eq("Endothelium").to_numpy(dtype=bool)
mask_mural = mask_known_tissue & lineage.eq("Mural").to_numpy(dtype=bool)
mask_muscle  = mask_known_tissue & lineage.eq("Muscle").to_numpy(dtype=bool)

# Split epithelium
mask_epi = mask_known_tissue & lineage.eq("Epithelium").to_numpy(dtype=bool)
mask_gland_epi = mask_epi & mask_gland_tissue
mask_other_epi = mask_epi & (~mask_gland_tissue)

# Split mesenchyme
mask_mes = mask_known_tissue & lineage.eq("Mesenchyme").to_numpy(dtype=bool)
mask_dental_mes = mask_mes & mask_dental_mes_tissue
mask_other_mes = mask_mes & (~mask_dental_mes_tissue)

# =========================
# 8. Check counts first
# =========================
print("T:", mask_T.sum())
print("B:", mask_B.sum())
print("Myeloid:", mask_mye.sum())
print("LowQ:", mask_lowq.sum())
print("gland_epithelium:", mask_gland_epi.sum())
print("other_epithelium:", mask_other_epi.sum())
print("dental_mesenchyme:", mask_dental_mes.sum())
print("other_mesenchyme:", mask_other_mes.sum())
print("Neural:", mask_neu.sum())
print("Endothelium:", mask_endo.sum())
print("Mural:", mask_mural.sum())
print("Muscle:", mask_muscle.sum())

# =========================
# 9. Save
# =========================
save_subset_X_only(adata, mask_T,          os.path.join(outdir, "T.h5ad"))
save_subset_X_only(adata, mask_B,          os.path.join(outdir, "B.h5ad"))
save_subset_X_only(adata, mask_mye,        os.path.join(outdir, "Myeloid.h5ad"))
save_subset_X_only(adata, mask_lowq,       os.path.join(outdir, "LowQ.h5ad"))
save_subset_X_only(adata, mask_gland_epi,  os.path.join(outdir, "Gland_epithelium.h5ad"))
save_subset_X_only(adata, mask_other_epi,  os.path.join(outdir, "Other_epithelium.h5ad"))
save_subset_X_only(adata, mask_dental_mes, os.path.join(outdir, "Dental_mesenchyme.h5ad"))
save_subset_X_only(adata, mask_other_mes,  os.path.join(outdir, "Other_mesenchyme.h5ad"))
save_subset_X_only(adata, mask_neu,        os.path.join(outdir, "Neural.h5ad"))
save_subset_X_only(adata, mask_endo,       os.path.join(outdir, "Endothelium.h5ad"))
save_subset_X_only(adata, mask_mural,      os.path.join(outdir, "Mural.h5ad"))
save_subset_X_only(adata, mask_muscle,     os.path.join(outdir, "Muscle.h5ad"))

print("Done.")


adata.write_h5ad("all_HOCA_raw_7500hvg_lineage.h5ad")


