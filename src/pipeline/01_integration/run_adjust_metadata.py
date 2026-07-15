#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")
HOCA_SOURCE = os.environ.get("HOCA_SOURCE", "data/source_datasets")

# HOCA — atlas construction (raw -> scVI -> lineage re-integration -> reference).
# ----------------------------------------------------------------------


import pandas as pd
import scanpy as sc

import numpy as np

import scipy.sparse as sp

def is_integer_matrix(X, tol=1e-8):
    if sp.issparse(X):
        vals = X.data
    else:
        vals = np.asarray(X)
    return np.all(np.abs(vals - np.round(vals)) < tol)

DATA = f"{HOCA_DATA}/Datahub"


def qc_h5ad(study):
    """scAutoQC output for one study, written by stage 00."""
    return f"{DATA}/{study}/scAutoQC_results/{study}_scAutoQC_merged_filtered.h5ad"


def source_h5ad(name):
    """Source AnnData as downloaded from its accession."""
    return f"{HOCA_SOURCE}/{name}.h5ad"


def clean_id(s):
    s = s.astype("string").str.strip().str.upper()
    s = s.replace({
        "": pd.NA,
        "NA": pd.NA,
        "NAN": pd.NA,
        "<NA>": pd.NA,
        "NONE": pd.NA,
        "NULL": pd.NA,
    })
    return s


os.chdir(DATA)

adata = sc.read_h5ad('HOCA_all_raw.h5ad')

print(is_integer_matrix(adata.X))

# 1. read sample-level metadata
tier1 = pd.read_csv(f"{DATA}/tier1_metadata.csv")

adata_PV = sc.read_h5ad(source_h5ad("HRA003753"))

# 2. sample-level metadata for HRA003753
pv_meta = tier1[tier1["Accession number"] == "HRA003753"].copy()

# 3. extract sample from orig.ident: PV01Tissue -> PV01
adata_PV.obs["sample_id"] = (
    adata_PV.obs["orig.ident"]
    .str.replace("Tissue", "", regex=False)
)

# 4. merge sample-level info onto each cell
adata_PV.obs = (
    adata_PV.obs
    .reset_index()
    .merge(pv_meta, on="sample_id", how="left")
    .set_index("index")
)

adata_PV.obs.index.name = None

adata_PV.obs['sample_id_raw'] = adata_PV.obs['library_id_repository'].copy()

def stochastic_round_sparse(X, random_state=0):
    rng = np.random.default_rng(random_state)
    X = X.copy().tocsr()

    vals = X.data
    flo = np.floor(vals)
    frac = vals - flo
    X.data = flo + (rng.random(len(vals)) < frac)

    # convert to integer type
    X.data = X.data.astype(np.int32)
    X.eliminate_zeros()
    return X

adata_PV.X = stochastic_round_sparse(adata_PV.X, random_state=42)

adata_MMP = sc.read_h5ad(source_h5ad("HRA010197"))

adata_MMP.obs['sample_id_raw'] = adata_MMP.obs['orig.ident'].copy()

adata_MMP.obs["sample_id_raw"] = adata_MMP.obs["sample_id_raw"].replace({
    "MMP01Tissue": "HRS1542791",
    "MMP02Tissue": "HRS1542793",
    "MMP03Tissue": "HRS1542795",
    "MMP04Tissue": "HRS1542796",
    "Healthy01Tissue": "HC01",
    "Healthy02Tissue": "HC02"
})

adata_MMP.X = stochastic_round_sparse(adata_MMP.X, random_state=42)

print(adata_MMP.X)

adata_OSF = sc.read_h5ad(source_h5ad("HRA004340"))

adata_OSF.obs['sample_id_raw'] = adata_OSF.obs['sample_origin'].copy()

adata_OLK = sc.read_h5ad(qc_h5ad("HRA010961"))

adata_HNSCC = sc.read_h5ad(qc_h5ad("HRA001006_output"))

adata_PI = sc.read_h5ad(qc_h5ad("implantitis"))

import re
import glob
import anndata as ad

# =========================
# 1. paths
# =========================
# directory of the raw h5ad files
input_dir = f"{HOCA_SOURCE}/disease_sctk/h5ad_qc"

output_dir = f"{HOCA_DATA}/Datahub"
os.makedirs(output_dir, exist_ok=True)

out_file = os.path.join(output_dir, "cohort2_merge.h5ad")
summary_file = os.path.join(output_dir, "cohort2_merge_summary.csv")

# =========================
# 2. find h5ad files
# =========================
h5ad_files = sorted(glob.glob(os.path.join(input_dir, "*.h5ad")))
print(f"Found {len(h5ad_files)} h5ad files")

# =========================
# 3. helper
# =========================
def extract_sample_id_raw(filepath):
    """
    extract GSMxxx or ERSxxx from the filename
    e.g.:
    ERS6955089_qc.h5ad -> ERS6955089
    GSM4998457_qc.h5ad -> GSM4998457
    """
    fname = os.path.basename(filepath)
    m = re.search(r"(GSM\d+|ERS\d+)", fname)
    if m:
        return m.group(1)
    else:
        return fname.replace(".h5ad", "")

# =========================
# 4. read and annotate
# =========================
adata_dict = {}
summary_rows = []

for f in h5ad_files:
    fname = os.path.basename(f)
    sample_id_raw = extract_sample_id_raw(f)

    # skip samples starting with ERS
    if str(sample_id_raw).startswith("ERS"):
        print(f"Skipping ERS sample: {fname}")
        continue

    print(f"Reading: {fname} -> sample_id_raw={sample_id_raw}")
    adata = sc.read_h5ad(f)

    # add sample info
    adata.obs["sample_id_raw"] = str(sample_id_raw)
    adata.obs["source_file"] = fname
    adata.obs["barcode"] = adata.obs_names.astype(str)

    # use the full filename as key to avoid overwriting
    adata_dict[fname.replace(".h5ad", "")] = adata

    summary_rows.append({
        "file": fname,
        "sample_id_raw": sample_id_raw,
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars
    })

# =========================
# 5. merge
# =========================
if len(adata_dict) == 0:
    raise ValueError("No non-ERS h5ad files found to merge.")

adata_merged = ad.concat(
    adata_dict,
    join="outer",
    merge="same",
    label="source_name",
    index_unique="-"
)

adata_merged.obs["sample_id_raw"] = adata_merged.obs["sample_id_raw"].astype(str)
adata_merged.obs["source_file"] = adata_merged.obs["source_file"].astype(str)
adata_merged.obs["barcode"] = adata_merged.obs["barcode"].astype(str)
adata_merged.obs["source_name"] = adata_merged.obs["source_name"].astype(str)

# =========================
# 6. save
# =========================
adata_merged.write(
    out_file
)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(summary_file, index=False)

print(f"[OK] merged h5ad saved to: {out_file}")
print(f"[OK] summary saved to: {summary_file}")
print(adata_merged)

del adata_merged.obsm

adata_merged.obs = adata_merged.obs[["sample_id_raw"]].copy()
print(adata_merged)

# read metadata
meta = pd.read_excel(
    f"{HOCA_DATA}/Datahub/HOCA_all_metadata.xlsx",
    sheet_name="unified_metadata"
)


# 1. clean meta
meta["sample_id_raw_clean"] = clean_id(meta["sample_id_raw"])
meta["sample_batch_clean"] = clean_id(meta["sample_batch"])

# 2. clean adata_merged
adata_merged.obs["sample_id_raw_clean"] = clean_id(adata_merged.obs["sample_id_raw"])

# 3A. sample_id_raw -> sample_batch
raw_pairs = (
    meta[["sample_id_raw_clean", "sample_batch_clean"]]
    .dropna()
    .drop_duplicates()
)

raw_n = raw_pairs.groupby("sample_id_raw_clean")["sample_batch_clean"].nunique()
raw_unique_keys = raw_n[raw_n == 1].index

raw_to_batch = (
    raw_pairs[raw_pairs["sample_id_raw_clean"].isin(raw_unique_keys)]
    .set_index("sample_id_raw_clean")["sample_batch_clean"]
    .to_dict()
)

# 3B. sample_batch -> sample_batch
batch_to_batch = {
    x: x for x in meta["sample_batch_clean"].dropna().drop_duplicates()
}

# 4. two-step match
adata_merged.obs["sample_batch"] = adata_merged.obs["sample_id_raw_clean"].map(raw_to_batch)
adata_merged.obs["match_source"] = pd.NA

mask1 = adata_merged.obs["sample_batch"].notna()
adata_merged.obs.loc[mask1, "match_source"] = "matched_by_sample_id_raw"

mask2 = adata_merged.obs["sample_batch"].isna()
adata_merged.obs.loc[mask2, "sample_batch"] = (
    adata_merged.obs.loc[mask2, "sample_id_raw_clean"].map(batch_to_batch)
)

mask2_success = (
    adata_merged.obs["sample_batch"].notna()
    & adata_merged.obs["match_source"].isna()
)
adata_merged.obs.loc[mask2_success, "match_source"] = "matched_by_sample_batch"


print("total n cells:", adata_merged.n_obs)
print(
    "n cells matched by sample_id_raw:",
    (adata_merged.obs["match_source"] == "matched_by_sample_id_raw").sum()
)
print(
    "n cells matched by sample_batch:",
    (adata_merged.obs["match_source"] == "matched_by_sample_batch").sum()
)
print("total matched n cells:", adata_merged.obs["sample_batch"].notna().sum())
print("unmatched n cells:", adata_merged.obs["sample_batch"].isna().sum())


# 1. first check how many will be removed
print("n cells before removal:", adata_merged.n_obs)
print("unmatched n cells:", adata_merged.obs["sample_batch"].isna().sum())


# 2. remove unmatched cells
adata_merged = adata_merged[adata_merged.obs["sample_batch"].notna()].copy()

print("n cells after removal:", adata_merged.n_obs)


# 4. convert sample_batch to a plain string for stability
adata_merged.obs["sample_batch"] = (
    adata_merged.obs["sample_batch"]
    .astype("object")
    .where(adata_merged.obs["sample_batch"].notna(), "")
    .astype(str)
)

# 5. save
adata_merged.write(out_file)
print(f"saved to: {out_file}")

adata = adata_PI.concatenate(
    adata_HNSCC,
    adata_OLK,
    adata_OSF,
    adata_MMP,
    adata_PV,
    join="outer"
)

print(is_integer_matrix(adata.X))

# =========================
# 1. obs: keep only sample_id_raw
# =========================
keep_obs = ["sample_id_raw"]
keep_obs = [x for x in keep_obs if x in adata.obs.columns]

if "sample_id_raw" not in keep_obs:
    raise ValueError("sample_id_raw not found in adata.obs")

adata.obs = adata.obs[keep_obs].copy()

# convert all to string to avoid type errors when writing h5ad
for col in adata.obs.columns:
    adata.obs[col] = adata.obs[col].astype(str)

# =========================
# 2. var: keep only one set of basic annotation columns (optional but recommended)
# =========================
preferred_var_map = {
    "gene_ids": [c for c in adata.var.columns if c == "gene_ids" or c.startswith("gene_ids-")],
    "feature_types": [c for c in adata.var.columns if c == "feature_types" or c.startswith("feature_types-")],
    "genome": [c for c in adata.var.columns if c == "genome" or c.startswith("genome-")],
    "mito": [c for c in adata.var.columns if c == "mito" or c.startswith("mito-")],
    "ribo": [c for c in adata.var.columns if c == "ribo" or c.startswith("ribo-")],
    "hb": [c for c in adata.var.columns if c == "hb" or c.startswith("hb-")],
}

new_var = adata.var.copy()
var_keep = []

for new_name, candidates in preferred_var_map.items():
    if len(candidates) > 0:
        chosen = candidates[0]
        if chosen != new_name:
            new_var[new_name] = new_var[chosen]
        var_keep.append(new_name)

if len(var_keep) > 0:
    adata.var = new_var[var_keep].copy()
else:
    adata.var = adata.var.iloc[:, 0:0].copy()

for col in adata.var.columns:
    if adata.var[col].dtype == "O":
        adata.var[col] = adata.var[col].astype(str)

# =========================
# 3. remove intermediate results to reduce file size
# =========================
adata.uns = {}
adata.obsm = {}
adata.varm = {}
adata.obsp = {}
adata.varp = {}

print(adata)

meta = pd.read_excel(
    f"{HOCA_DATA}/Datahub/HOCA_all_metadata.xlsx",
    sheet_name="unified_metadata"
)


# clean
meta["sample_id_raw"] = clean_id(meta["sample_id_raw"])
meta["sample_batch"] = clean_id(meta["sample_batch"])
adata.obs["sample_id_raw_clean"] = clean_id(adata.obs["sample_id_raw"])

# build the mapping directly
sample_to_batch = (
    meta[["sample_id_raw", "sample_batch"]]
    .dropna()
    .drop_duplicates()
    .set_index("sample_id_raw")["sample_batch"]
    .to_dict()
)

# match
adata.obs["sample_batch"] = adata.obs["sample_id_raw_clean"].map(sample_to_batch)


print(adata.obs["sample_id_raw"].drop_duplicates().sort_values().tolist()[:200])

adata_King = sc.read_h5ad(source_h5ad("King2021-disease"))

adata_Jenkins_disease  = sc.read_h5ad(source_h5ad("Jenkins2025-disease"))

adata_Jenkins_normal  = sc.read_h5ad(source_h5ad("Jenkins2025-normal"))

print(adata_King.var)
print(adata_Jenkins_disease.var)
print(adata_Jenkins_normal.var)

for source in [adata_King, adata_Jenkins_disease, adata_Jenkins_normal]:
    old_names = source.var_names.astype(str)
    gene_name = source.var["gene_name"]

    new_names = old_names.to_series(index=source.var.index)
    valid = gene_name.notna() & (~gene_name.astype(str).isin(["", "nan", "None"]))
    new_names.loc[valid] = gene_name.loc[valid].astype(str)

    source.var["ensembl_id"] = old_names
    source.var_names = new_names.values
    source.var_names_make_unique()

adata_disease = sc.read_h5ad(source_h5ad("HOCA_disease_and_normal_raw"))

print(adata_disease.var)

# These studies are read from their curated release below.
SUPERSEDED_STUDIES = [
    "King_et_al__-_Tonsil_-_E-MTAB-9005",
    "GarethThomas",
]

mask = adata_disease.obs["study_id_raw"].isin(SUPERSEDED_STUDIES)

print("n cells to replace:", mask.sum())
print("shape before:", adata_disease.shape)

adata_disease = adata_disease[~mask].copy()

print("shape after:", adata_disease.shape)

adata_King.X = adata_King.layers['desouped_counts']

adata_Jenkins_disease.X = adata_Jenkins_disease.raw.X.copy()

adata_Jenkins_normal.X = adata_Jenkins_normal.raw.X.copy()

adata_disease = ad.concat(
    [adata_disease, adata_King, adata_Jenkins_disease, adata_Jenkins_normal],
    axis=0,
    join="outer",
    merge="same",
    index_unique=None,
)

del adata_disease.raw

print(adata_disease.obs['sample_id_raw'].value_counts().to_string())

print(adata_disease.obs['library_id_repository'].value_counts().to_string())

from scipy import sparse

if sparse.issparse(adata_disease.X):
    is_integer_X = np.all(np.isclose(adata_disease.X.data, np.round(adata_disease.X.data)))
else:
    is_integer_X = np.all(np.isclose(adata_disease.X, np.round(adata_disease.X)))

print(is_integer_X)

X = adata_disease.X

if sparse.issparse(X):
    non_integer_mask = ~np.isclose(X.data, np.round(X.data))
    print("number of non-integer nonzero values:", non_integer_mask.sum())
    print("first 20 non-integer values:", X.data[non_integer_mask][:20])

del adata_disease.layers
del adata_disease.obsm

import mygene

# 1. get the var index
var_names = pd.Index(adata_disease.var_names.astype(str))

# 2. split into ENSG and existing symbols
var_names_nover = var_names.str.replace(r"\.\d+$", "", regex=True)
mask_ensg = var_names_nover.str.startswith("ENSG")

ensg_ids = pd.Index(var_names_nover[mask_ensg]).unique()
existing_symbols = set(var_names[~mask_ensg])

print("n ENSG:", len(ensg_ids))
print("n existing symbols:", len(existing_symbols))

# 3. ENSG -> symbol
mg = mygene.MyGeneInfo()
res = mg.querymany(
    ensg_ids.tolist(),
    scopes="ensembl.gene",
    fields="symbol",
    species="human",
    as_dataframe=True,
    returnall=False,
    verbose=False,
)

# 4. assemble the mapping table
mapping = (
    res.reset_index()[["query", "symbol"]]
    .dropna()
    .drop_duplicates(subset=["query"], keep="first")
)

ensg_to_symbol = dict(zip(mapping["query"], mapping["symbol"]))

mapped_symbols = pd.Series(ensg_ids, index=ensg_ids).map(ensg_to_symbol)

# 5. check for name collisions with existing symbols
collision_mask = mapped_symbols.notna() & mapped_symbols.isin(existing_symbols)
unmapped_mask = mapped_symbols.isna()

print("n ENSG mappable to symbol:", mapped_symbols.notna().sum())
print("n collisions with existing symbols after mapping:", collision_mask.sum())
print("n unmappable:", unmapped_mask.sum())

# ===== 1) basic info =====
var_names = pd.Index(adata_disease.var_names.astype(str))
var_names_nover = var_names.str.replace(r"\.\d+$", "", regex=True)
mask_ensg = var_names_nover.str.startswith("ENSG")

# map each ENSG
ensg_series = pd.Series(var_names_nover[mask_ensg], index=np.where(mask_ensg)[0])
mapped_for_ensg = ensg_series.map(ensg_to_symbol)

print("n original ENSG:", mask_ensg.sum())
print("n mappable ENSG:", mapped_for_ensg.notna().sum())
print("n unmappable ENSG:", mapped_for_ensg.isna().sum())

# ===== 2) build new gene names; remove ENSG that cannot be mapped =====
new_names = var_names.to_numpy(dtype=object)
new_names[np.where(mask_ensg)[0]] = mapped_for_ensg.values

keep_mask = np.ones(len(var_names), dtype=bool)
keep_mask[np.where(mask_ensg)[0]] = mapped_for_ensg.notna().values

# if memory is tight, use inplace subset
adata_disease._inplace_subset_var(keep_mask)
adata_disease.var_names = pd.Index(new_names[keep_mask]).astype(str)

print("n var after removing unmappable ENSG:", adata_disease.n_vars)

# ===== 3) check for duplicate names =====
dup_mask = adata_disease.var_names.duplicated(keep=False)
print("n duplicate var:", dup_mask.sum())
print("n duplicate gene symbols:", adata_disease.var_names[dup_mask].nunique())

# optional: check which names are duplicated
dup_df = pd.DataFrame(index=adata_disease.var_names)
dup_df = dup_df[dup_df.index.duplicated(keep=False)]
print("some duplicate symbols:")
print(pd.Index(dup_df.index).unique()[:20])

# ===== 4) merge and sum duplicate gene symbols =====
# suitable for a raw count sparse matrix
names = pd.Index(adata_disease.var_names.astype(str))
codes, unique_names = pd.factorize(names, sort=False)

if len(unique_names) == len(names):
    print("no duplicates, no merge needed.")
else:
    X = adata_disease.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    else:
        X = X.tocsr()

    # one-hot mapping matrix from old var to new unique var
    G = sparse.csr_matrix(
        (np.ones(len(codes), dtype=np.int8), (np.arange(len(codes)), codes)),
        shape=(len(codes), len(unique_names))
    )

    X_new = X @ G

    # if there are layers, merge them too
    layers_new = {}
    for k, layer in adata_disease.layers.items():
        if not sparse.issparse(layer):
            layer = sparse.csr_matrix(layer)
        else:
            layer = layer.tocsr()
        layers_new[k] = layer @ G

    adata_disease = ad.AnnData(
        X=X_new,
        obs=adata_disease.obs.copy(),
        var=pd.DataFrame(index=pd.Index(unique_names, dtype=str)),
        obsm=adata_disease.obsm.copy(),
        obsp=adata_disease.obsp.copy(),
        uns=adata_disease.uns.copy(),
        layers=layers_new
    )

    print("shape after merging duplicates:", adata_disease.shape)

adata_disease.obs = adata_disease.obs.loc[:, ["sample_id_raw"]].copy()

# 3. save
out_file = f"{HOCA_DATA}/Datahub/adata_disease_normal_raw.h5ad"
adata_disease.write(out_file, compression="gzip", compression_opts=2)

adata_disease_healthy = sc.read_h5ad(f"{HOCA_DATA}/Datahub/adata_disease_normal_raw.h5ad")

import gc

# =====================
# 0. read only the necessary metadata columns
# =====================
meta_file = f"{HOCA_DATA}/Datahub/HOCA_all_metadata.xlsx"

meta = pd.read_excel(
    meta_file,
    sheet_name="unified_metadata",
    usecols=["sample_id_raw", "sample_batch"]
)


# =====================
# 1. clean metadata
# =====================
meta["sample_id_raw_clean"] = clean_id(meta["sample_id_raw"])
meta["sample_batch_clean"] = clean_id(meta["sample_batch"])

# keep only non-null and unique pairs
raw_pairs = (
    meta[["sample_id_raw_clean", "sample_batch_clean"]]
    .dropna()
    .drop_duplicates()
)

# find sample_id_raw that map uniquely
raw_n = raw_pairs.groupby("sample_id_raw_clean")["sample_batch_clean"].nunique()
raw_unique_keys = raw_n[raw_n == 1].index

# sample_id_raw_clean -> sample_batch_clean
raw_to_batch = (
    raw_pairs[raw_pairs["sample_id_raw_clean"].isin(raw_unique_keys)]
    .set_index("sample_id_raw_clean")["sample_batch_clean"]
    .to_dict()
)

# set of valid sample_batch_clean values
valid_batch_ids = set(meta["sample_batch_clean"].dropna().unique())

# free large metadata-related objects
del meta, raw_pairs, raw_n, raw_unique_keys
gc.collect()

# =====================
# 2. clean adata sample_id_raw
# =====================
adata_disease_healthy.obs["sample_id_raw_clean"] = clean_id(
    adata_disease_healthy.obs["sample_id_raw"]
)

# =====================
# 3. two-step match, do not overwrite the original sample_batch yet
# =====================
# Step 1: map by sample_id_raw
mapped_batch = adata_disease_healthy.obs["sample_id_raw_clean"].map(raw_to_batch)

# Step 2: for those unmatched in step 1, treat sample_id_raw_clean as sample_batch itself
mask_unmatched = mapped_batch.isna()
mapped_batch.loc[mask_unmatched] = (
    adata_disease_healthy.obs.loc[mask_unmatched, "sample_id_raw_clean"]
    .where(adata_disease_healthy.obs.loc[mask_unmatched, "sample_id_raw_clean"].isin(valid_batch_ids))
)

# write to a new column
adata_disease_healthy.obs["sample_batch_mapped"] = mapped_batch

# =====================
# 4. count and export unmatched "sample" details (deduplicated by sample_id_raw_clean)
# =====================
unmatched_mask = adata_disease_healthy.obs["sample_batch_mapped"].isna()


# =====================
# 5. remove unmatched cells
# =====================
n_before = adata_disease_healthy.n_obs
n_unmatched = int(unmatched_mask.sum())

adata_disease_healthy = adata_disease_healthy[~unmatched_mask].copy()

# overwrite sample_batch with the mapped result
adata_disease_healthy.obs["sample_batch"] = adata_disease_healthy.obs["sample_batch_mapped"]

# drop the intermediate column if no longer needed
adata_disease_healthy.obs.drop(columns=["sample_batch_mapped"], inplace=True)

n_after = adata_disease_healthy.n_obs

print("n cells before removal:", n_before)
print("n unmatched cells removed:", n_unmatched)
print("n cells after removal:", n_after)

# =====================
# 6. clean up memory
# =====================
del raw_to_batch, valid_batch_ids, mapped_batch, unmatched_mask
gc.collect()

adata = adata[adata.obs["sample_batch"].notna()].copy()

out_file = f"{HOCA_DATA}/Datahub/added_disease_raw.h5ad"


adata.write(
    out_file

)

print(f"saved to: {out_file}")

meta = pd.read_excel(
    f"{HOCA_DATA}/Datahub/HOCA_all_metadata.xlsx",
    sheet_name="unified_metadata"
)


# 1. clean meta
meta["sample_id_raw_clean"] = clean_id(meta["sample_id_raw"])
meta["sample_batch_clean"] = clean_id(meta["sample_batch"])

# 2. clean adata_disease_healthy sample_id_raw
adata_disease_healthy.obs["sample_id_raw_clean"] = clean_id(
    adata_disease_healthy.obs["sample_id_raw"]
)

# 3A. sample_id_raw -> sample_batch
raw_pairs = (
    meta[["sample_id_raw_clean", "sample_batch_clean"]]
    .dropna()
    .drop_duplicates()
)

raw_n = raw_pairs.groupby("sample_id_raw_clean")["sample_batch_clean"].nunique()
raw_unique_keys = raw_n[raw_n == 1].index

raw_to_batch = (
    raw_pairs[raw_pairs["sample_id_raw_clean"].isin(raw_unique_keys)]
    .set_index("sample_id_raw_clean")["sample_batch_clean"]
    .to_dict()
)

# 3B. sample_batch -> sample_batch
batch_to_batch = {
    x: x for x in meta["sample_batch_clean"].dropna().drop_duplicates()
}

# 4. two-step match
adata_disease_healthy.obs["sample_batch"] = (
    adata_disease_healthy.obs["sample_id_raw_clean"].map(raw_to_batch)
)
adata_disease_healthy.obs["match_source"] = pd.NA

mask1 = adata_disease_healthy.obs["sample_batch"].notna()
adata_disease_healthy.obs.loc[mask1, "match_source"] = "matched_by_sample_id_raw"

mask2 = adata_disease_healthy.obs["sample_batch"].isna()
adata_disease_healthy.obs.loc[mask2, "sample_batch"] = (
    adata_disease_healthy.obs.loc[mask2, "sample_id_raw_clean"].map(batch_to_batch)
)

mask2_success = (
    adata_disease_healthy.obs["sample_batch"].notna()
    & adata_disease_healthy.obs["match_source"].isna()
)
adata_disease_healthy.obs.loc[mask2_success, "match_source"] = "matched_by_sample_batch"


# 7. summary
print("total n cells:", adata_disease_healthy.n_obs)
print(
    "n cells matched by sample_id_raw:",
    (adata_disease_healthy.obs["match_source"] == "matched_by_sample_id_raw").sum()
)
print(
    "n cells matched by sample_batch:",
    (adata_disease_healthy.obs["match_source"] == "matched_by_sample_batch").sum()
)
print("total matched n cells:", adata_disease_healthy.obs["sample_batch"].notna().sum())
print("unmatched n cells:", adata_disease_healthy.obs["sample_batch"].isna().sum())

adata_cohort1 = sc.read_h5ad(f"{HOCA_DATA}/Datahub/added_disease_raw.h5ad")

adata_cohort2 = sc.read_h5ad(f"{HOCA_DATA}/Datahub/cohort2_merge.h5ad")

adata_healthy = sc.read_h5ad(f"{HOCA_DATA}/Datahub/adata_healthy_raw.h5ad")

print(is_integer_matrix(adata_healthy.X))

del adata_healthy.raw
del adata_cohort2.raw
del adata_cohort1.raw
del adata_disease_healthy.raw

gc.collect()

del adata_healthy.layers

meta = pd.read_excel(
    f"{HOCA_DATA}/Datahub/HOCA_all_metadata.xlsx",
    sheet_name="unified_metadata"
)


# 0. fix the library column in metadata
lib_meta_col = "library_id_repository"
print("column in metadata used for library matching:", lib_meta_col)

# 1. clean meta
meta["sample_id_raw_clean"] = clean_id(meta["sample_id_raw"])
meta["sample_batch_clean"] = clean_id(meta["sample_batch"])
meta["library_meta_clean"] = clean_id(meta[lib_meta_col])

# 2. clean adata_healthy
adata_healthy.obs["sample_id_raw_clean"] = clean_id(adata_healthy.obs["sample_id_raw"])

if "library_deposit_id" in adata_healthy.obs.columns:
    adata_healthy.obs["library_deposit_id_clean"] = clean_id(
        adata_healthy.obs["library_deposit_id"]
    )
else:
    adata_healthy.obs["library_deposit_id_clean"] = pd.Series(
        pd.NA, index=adata_healthy.obs.index, dtype="string"
    )

# 3A. sample_id_raw -> sample_batch
raw_pairs = (
    meta[["sample_id_raw_clean", "sample_batch_clean"]]
    .dropna()
    .drop_duplicates()
)

raw_n = raw_pairs.groupby("sample_id_raw_clean")["sample_batch_clean"].nunique()
raw_unique_keys = raw_n[raw_n == 1].index

raw_to_batch = (
    raw_pairs[raw_pairs["sample_id_raw_clean"].isin(raw_unique_keys)]
    .set_index("sample_id_raw_clean")["sample_batch_clean"]
    .to_dict()
)

# 3B. sample_batch -> sample_batch
batch_to_batch = {
    x: x for x in meta["sample_batch_clean"].dropna().drop_duplicates()
}

# 3C. library_id_repository -> sample_batch
lib_pairs = (
    meta[["library_meta_clean", "sample_batch_clean"]]
    .dropna()
    .drop_duplicates()
)

lib_n = lib_pairs.groupby("library_meta_clean")["sample_batch_clean"].nunique()
lib_unique_keys = lib_n[lib_n == 1].index

lib_to_batch = (
    lib_pairs[lib_pairs["library_meta_clean"].isin(lib_unique_keys)]
    .set_index("library_meta_clean")["sample_batch_clean"]
    .to_dict()
)

# 4. three-step match
adata_healthy.obs["sample_batch"] = (
    adata_healthy.obs["sample_id_raw_clean"].map(raw_to_batch)
)
adata_healthy.obs["match_source"] = pd.NA

# step 1 success
mask1 = adata_healthy.obs["sample_batch"].notna()
adata_healthy.obs.loc[mask1, "match_source"] = "matched_by_sample_id_raw"

# Step 2: sample_id_raw -> sample_batch
mask2 = adata_healthy.obs["sample_batch"].isna()
adata_healthy.obs.loc[mask2, "sample_batch"] = (
    adata_healthy.obs.loc[mask2, "sample_id_raw_clean"].map(batch_to_batch)
)

mask2_success = (
    adata_healthy.obs["sample_batch"].notna()
    & adata_healthy.obs["match_source"].isna()
)
adata_healthy.obs.loc[mask2_success, "match_source"] = "matched_by_sample_batch"

# Step 3: library_deposit_id -> library_id_repository -> sample_batch
mask3 = adata_healthy.obs["sample_batch"].isna()
adata_healthy.obs.loc[mask3, "sample_batch"] = (
    adata_healthy.obs.loc[mask3, "library_deposit_id_clean"].map(lib_to_batch)
)

mask3_success = (
    adata_healthy.obs["sample_batch"].notna()
    & adata_healthy.obs["match_source"].isna()
)
adata_healthy.obs.loc[mask3_success, "match_source"] = "matched_by_library_id_repository"


# 7. summary
print("total n cells:", adata_healthy.n_obs)
print(
    "n cells matched by sample_id_raw:",
    (adata_healthy.obs["match_source"] == "matched_by_sample_id_raw").sum()
)
print(
    "n cells matched by sample_batch:",
    (adata_healthy.obs["match_source"] == "matched_by_sample_batch").sum()
)
print(
    "n cells matched by library_id_repository:",
    (adata_healthy.obs["match_source"] == "matched_by_library_id_repository").sum()
)
print("total matched n cells:", adata_healthy.obs["sample_batch"].notna().sum())
print("unmatched n cells:", adata_healthy.obs["sample_batch"].isna().sum())

print("\nunmatched reason counts:")


want_cols = [
    "sample_id_raw",
    "sample_batch",
    "celltype_level1",
    "celltype_level2",
    "celltype_level3",
    "celltype_level4",
]

keep_obs_cols = [c for c in want_cols if c in adata_healthy.obs.columns]
print("columns actually retained:", keep_obs_cols)

adata_healthy.obs = adata_healthy.obs[keep_obs_cols].copy()

out_file = f"{HOCA_DATA}/Datahub/adata_healthy_raw.h5ad"
adata_healthy.write(out_file)

print(f"saved to: {out_file}")
print(adata_healthy)

from anndata.experimental import concat_on_disk

# =====================
# 0. paths
# =====================
meta_file = f"{HOCA_DATA}/Datahub/HOCA_all_metadata.xlsx"

tmp_dir = f"{HOCA_DATA}/Datahub/priority_merge"
os.makedirs(tmp_dir, exist_ok=True)

healthy_meta_cleaned = os.path.join(tmp_dir, "adata_healthy_meta_cleaned.h5ad")
cohort1_meta_cleaned = os.path.join(tmp_dir, "adata_cohort1_meta_cleaned.h5ad")
cohort2_meta_cleaned = os.path.join(tmp_dir, "adata_cohort2_meta_cleaned.h5ad")
disease_meta_cleaned = os.path.join(tmp_dir, "adata_disease_healthy_meta_cleaned.h5ad")

priority_dir = os.path.join(tmp_dir, "priority_filtered")
os.makedirs(priority_dir, exist_ok=True)

healthy_keep_file = os.path.join(priority_dir, "healthy_keep.h5ad")
cohort1_keep_file = os.path.join(priority_dir, "cohort1_keep.h5ad")
cohort2_keep_file = os.path.join(priority_dir, "cohort2_keep.h5ad")
disease_keep_file = os.path.join(priority_dir, "disease_keep.h5ad")

out_file = f"{HOCA_DATA}/Datahub/HOCA_all_merged_raw.h5ad"

# =====================
# 1. read meta
# =====================
meta = pd.read_excel(meta_file, sheet_name="unified_metadata")


meta["sample_batch_clean"] = clean_id(meta["sample_batch"])
meta_unique = meta.drop_duplicates(subset="sample_batch_clean", keep="first").copy()
meta_unique = meta_unique.set_index("sample_batch_clean", drop=False)

lineage_cols = [
    "celltype_level1",
    "celltype_level2",
    "celltype_level3",
    "celltype_level4",
]

# =====================
# 2. each object: merge meta + clean + write to disk
# =====================
def merge_meta_and_clean_to_file(adata, dataset_name, out_path):
    print(f"\n===== {dataset_name} =====")
    print("before processing:", adata.shape)

    obs = adata.obs

    # A. prepare sample_batch_clean
    obs["sample_batch_clean"] = clean_id(obs["sample_batch"])

    # B. map meta info column by column to avoid a large merge
    existing_cols = set(obs.columns)
    meta_cols_to_add = [c for c in meta_unique.columns if c not in existing_cols]

    for col in meta_cols_to_add:
        obs[col] = obs["sample_batch_clean"].map(meta_unique[col])

    # C. rename Disease_level5
    if "Disease_level5" in obs.columns:
        disease = obs["Disease_level5"].astype("string").str.strip()
        disease = disease.replace({
            "normal": "Normal",
            "sleep apnea": "Normal",
            "obstructive sleep apnoea": "Normal",
            "obstructive sleep apnea syndrome": "Normal",
            "tonsil removed during surgery for superficial squamous carcinoma of the laryngeal vocal cord": "cancer adjacent tonsil",
            "tonsil removed during surgery for benign squamous pharyngeal papillomatosis": "cancer adjacent tonsil",
        })
        obs["Disease_level5"] = disease
    else:
        disease = pd.Series("", index=obs.index, dtype="string")
        obs["Disease_level5"] = disease

    # D. normalize string/object columns before writing to avoid anndata nullable string errors
    for col in adata.obs.columns:
        if str(adata.obs[col].dtype) in ["string", "object"]:
            adata.obs[col] = (
                adata.obs[col]
                .astype("object")
                .where(adata.obs[col].notna(), "")
                .astype(str)
            )

    # E. write to disk
    adata.write(out_path)
    print(f"written: {out_path}")

    del adata, obs, disease
    gc.collect()

# process and write to disk one by one
merge_meta_and_clean_to_file(adata_healthy, "adata_healthy", healthy_meta_cleaned)
del adata_healthy
gc.collect()

merge_meta_and_clean_to_file(adata_cohort1, "adata_cohort1", cohort1_meta_cleaned)
del adata_cohort1
gc.collect()

merge_meta_and_clean_to_file(adata_cohort2, "adata_cohort2", cohort2_meta_cleaned)
del adata_cohort2
gc.collect()

merge_meta_and_clean_to_file(adata_disease_healthy, "adata_disease_healthy", disease_meta_cleaned)
del adata_disease_healthy
gc.collect()

# =====================
# 3. read the sample_batch set of each cleaned file
# =====================
def get_sample_batches(h5ad_file):
    x = ad.read_h5ad(h5ad_file, backed="r")
    batches = set(pd.Series(x.obs["sample_batch"]).dropna().unique())
    x.file.close()
    del x
    gc.collect()
    return batches

healthy_samples = get_sample_batches(healthy_meta_cleaned)
cohort1_samples = get_sample_batches(cohort1_meta_cleaned)
cohort2_samples = get_sample_batches(cohort2_meta_cleaned)
disease_samples = get_sample_batches(disease_meta_cleaned)

keep_healthy = healthy_samples
keep_cohort1 = cohort1_samples - keep_healthy
keep_cohort2 = cohort2_samples - (keep_healthy | keep_cohort1)
keep_disease = disease_samples - (keep_healthy | keep_cohort1 | keep_cohort2)

drop_cohort1 = cohort1_samples & keep_healthy
drop_cohort2 = cohort2_samples & (keep_healthy | keep_cohort1)
drop_disease = disease_samples & (keep_healthy | keep_cohort1 | keep_cohort2)

print("\n===== sample_batch priority deduplication =====")
print("adata_healthy retained sample_batch count:", len(keep_healthy))
print("adata_cohort1 retained sample_batch count:", len(keep_cohort1), "dropped:", len(drop_cohort1))
print("adata_cohort2 retained sample_batch count:", len(keep_cohort2), "dropped:", len(drop_cohort2))
print("adata_disease_healthy retained sample_batch count:", len(keep_disease), "dropped:", len(drop_disease))

# export the dropped sample_batch
drop_cohort1_df = pd.DataFrame({
    "dataset_source": "adata_cohort1",
    "sample_batch": sorted(drop_cohort1),
    "covered_by": "adata_healthy",
})

drop_cohort2_df = pd.DataFrame({
    "dataset_source": "adata_cohort2",
    "sample_batch": sorted(drop_cohort2),
})
drop_cohort2_df["covered_by"] = drop_cohort2_df["sample_batch"].map(
    lambda x: "adata_healthy" if x in keep_healthy else "adata_cohort1"
)

drop_disease_df = pd.DataFrame({
    "dataset_source": "adata_disease_healthy",
    "sample_batch": sorted(drop_disease),
})
drop_disease_df["covered_by"] = drop_disease_df["sample_batch"].map(
    lambda x: (
        "adata_healthy" if x in keep_healthy
        else ("adata_cohort1" if x in keep_cohort1 else "adata_cohort2")
    )
)

dropped_summary = pd.concat(
    [drop_cohort1_df, drop_cohort2_df, drop_disease_df],
    ignore_index=True
)

dropped_csv = os.path.join(priority_dir, "dropped_sample_batches_by_priority.csv")
dropped_summary.to_csv(dropped_csv, index=False)
print("exported:", dropped_csv)

# =====================
# 4. filter again by priority and write to disk
# =====================
def write_priority_subset(in_file, keep_batches, out_file, source_name):
    x = ad.read_h5ad(in_file)
    mask = x.obs["sample_batch"].isin(keep_batches).to_numpy()
    x = x[mask].copy()

    # keep lineage only for healthy, fill empty columns for the rest
    if source_name == "adata_healthy":
        for col in lineage_cols:
            if col not in x.obs.columns:
                x.obs[col] = ""
            else:
                x.obs[col] = (
                    x.obs[col]
                    .astype("object")
                    .where(x.obs[col].notna(), "")
                    .astype(str)
                )
    else:
        for col in lineage_cols:
            x.obs[col] = ""

    x.obs["dataset_source"] = source_name

    # convert all string/object columns to plain strings
    for col in x.obs.columns:
        if str(x.obs[col].dtype) in ["string", "object"]:
            x.obs[col] = (
                x.obs[col]
                .astype("object")
                .where(x.obs[col].notna(), "")
                .astype(str)
            )

    x.write(out_file)
    print(f"{source_name}: wrote {x.n_obs} cells -> {out_file}")

    del x
    gc.collect()

write_priority_subset(healthy_meta_cleaned, keep_healthy, healthy_keep_file, "adata_healthy")
write_priority_subset(cohort1_meta_cleaned, keep_cohort1, cohort1_keep_file, "adata_cohort1")
write_priority_subset(cohort2_meta_cleaned, keep_cohort2, cohort2_keep_file, "adata_cohort2")
write_priority_subset(disease_meta_cleaned, keep_disease, disease_keep_file, "adata_disease_healthy")

# =====================
# 5. merge on disk
# =====================
concat_on_disk(
    {
        "adata_healthy": healthy_keep_file,
        "adata_cohort1": cohort1_keep_file,
        "adata_cohort2": cohort2_keep_file,
        "adata_disease_healthy": disease_keep_file,
    },
    out_file=out_file,
    join="inner",
    max_loaded_elems=20_000_000,
)

print(f"\nsaved to: {out_file}")


os.chdir(f"{HOCA_DATA}/h5ad/")
