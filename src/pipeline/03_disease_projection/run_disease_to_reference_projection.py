#!/usr/bin/env python
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")

# HOCA — scArches/scANVI disease query -> healthy reference projection; builds joint object.

import gc
import re
import json
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scvi
scvi.settings.seed = 0
import anndata as ad
import scipy.sparse as sp
from scipy.sparse import issparse, csr_matrix
from anndata.experimental import concat_on_disk
from sklearn.neighbors import NearestNeighbors


print("scvi-tools:", scvi.__version__)
print("scanpy:", sc.__version__)


base_dir = f"{HOCA_DATA}/h5ad/"

files = [
    "Joint_T_annotated.h5ad",
    "Joint_B_annotated.h5ad",
    "Joint_myeloid_annotated.h5ad",
    "Joint_malignant_epi_annotated.h5ad",
    "Joint_non_malignant_epi_annotated.h5ad",
    "Joint_pulp_fib_annotated.h5ad",
    "Joint_mural_annotated.h5ad",
    "Joint_muscle_annotated.h5ad",
    "Joint_neural_annotated.h5ad",
    "Joint_non_pulp_fib_annotated.h5ad",
    "Joint_gland_epi_annotated.h5ad",
    "Joint_endo_annotated.h5ad",
]

adatas = {}

for f in files:
    path = os.path.join(base_dir, f)
    key = f.replace(".h5ad", "")

    print(f"Reading: {path}")
    adatas[key] = sc.read_h5ad(path)
    print(adatas[key])

adata = ad.concat(
    adatas,
    axis=0,
    join="outer",
    merge="same",
    uns_merge="same",
    label=None,          # do not add extra source information
    index_unique=None,   # keep original obs_names
)

print("Combined adata:")
print(adata)

print("\nobs columns:")
print(adata.obs.columns.tolist())

print("\nvar shape:")
print(adata.var.shape)

print("\nvar columns:")
print(adata.var.columns.tolist())

out_dir = f"{HOCA_DATA}/h5ad/"

healthy_out = os.path.join(out_dir, "Joint_all_lineages_Healthy_annotated.h5ad")
disease_out = os.path.join(out_dir, "Joint_all_lineages_Disease_annotated.h5ad")

# =========================
# 1. Check source distribution
# =========================
print(adata)
print(adata.obs["source"].value_counts(dropna=False))

# =========================
# 2. Build mask
# =========================
source = adata.obs["source"].astype(str)

healthy_mask = source.eq("Healthy")
disease_mask = source.eq("Disease")

print("Healthy cells:", healthy_mask.sum())
print("Disease cells:", disease_mask.sum())
print("Other cells:", (~(healthy_mask | disease_mask)).sum())

# =========================
# 3. If old files exist, remove them first
# =========================
for p in [healthy_out, disease_out]:
    if os.path.exists(p):
        os.remove(p)
        print("Removed existing:", p)

# =========================
# 4. Generate one subset at a time, delete after saving, to save memory
# =========================

print("\nSaving Healthy subset...")
adata_healthy = adata[healthy_mask.values, :].copy()

# Remove unused categories
for col in adata_healthy.obs.columns:
    if hasattr(adata_healthy.obs[col], "cat"):
        adata_healthy.obs[col] = adata_healthy.obs[col].cat.remove_unused_categories()

adata_healthy.write_h5ad(
    healthy_out,
    compression="gzip"
)

print("Saved Healthy to:", healthy_out)
print(adata_healthy)

del adata_healthy
gc.collect()

print("\nSaving Disease subset...")
adata_disease = adata[disease_mask.values, :].copy()

# Remove unused categories
for col in adata_disease.obs.columns:
    if hasattr(adata_disease.obs[col], "cat"):
        adata_disease.obs[col] = adata_disease.obs[col].cat.remove_unused_categories()

adata_disease.write_h5ad(
    disease_out,
    compression="gzip"
)

print("Saved Disease to:", disease_out)
print(adata_disease)

del adata_disease
gc.collect()

print("\nDone.")

# =============================
# 0. User settings
# =============================
MODEL_DIR = f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA_raw_scvi_model"
REF_HVG_PATH = f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA_raw_train_7500hvg.h5ad"
FULL_REF_PATH = f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA.h5ad"
FULL_QUERY_PATH = f"{HOCA_DATA}/h5ad/Joint_all_lineages_Disease_annotated.h5ad"

SCANVI_SAVE_DIR = f"{HOCA_DATA}/h5ad/healthy_subset/healthy_HOCA_scanvi_C3"
QUERY_OUT_PATH = f"{HOCA_DATA}/h5ad/HOCA_disease_projected_fullgene.h5ad"

LABEL_KEY = "celltype_level3"
COUNTS_LAYER = "counts"
BATCH_KEY = "sample_batch"
CONT_KEYS = ["G2M_score", "S_score"]

# training / prediction
TRAIN_BATCH_SIZE = 9192
PRED_BATCH_SIZE = 9192
SCVI_QUERY_EPOCHS = 100
SCANVI_QUERY_EPOCHS = 10
SCANVI_REF_EPOCHS = 20

# kNN / visualization
KNN_K = 50
PLOT_REF_MAX_PER_CLASS = None
UMAP_N_NEIGHBORS = 20
UMAP_MIN_DIST = 0.3

# =============================
# 1. Small helpers
# =============================
def release_gpu_cache():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

def compute_entropy_from_probs(prob_df):
    arr = prob_df.to_numpy(dtype=float)
    return -(arr * np.log(arr + 1e-12)).sum(axis=1) / np.log(arr.shape[1])

def weighted_knn_transfer(ref_lat, qry_lat, ref_labels, ref_umap=None, k=50):
    unique_labels = np.array(sorted(pd.unique(ref_labels)))
    label_to_idx = {x: i for i, x in enumerate(unique_labels)}
    ref_label_idx = np.array([label_to_idx[x] for x in ref_labels], dtype=np.int32)

    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(ref_lat)
    dists, neigh_idx = nn.kneighbors(qry_lat)

    sigma = np.median(dists)
    sigma = max(float(sigma), 1e-6)
    weights = np.exp(-(dists ** 2) / (2 * sigma ** 2))

    proba = np.zeros((qry_lat.shape[0], len(unique_labels)), dtype=np.float32)
    row_idx = np.arange(qry_lat.shape[0])

    for j in range(k):
        neigh_label_idx = ref_label_idx[neigh_idx[:, j]]
        np.add.at(proba, (row_idx, neigh_label_idx), weights[:, j])

    proba /= proba.sum(axis=1, keepdims=True)

    best_idx = proba.argmax(axis=1)
    best_prob = proba.max(axis=1)

    pred = unique_labels[best_idx]
    uncertainty = 1.0 - best_prob

    qry_umap = None
    if ref_umap is not None:
        coords = np.zeros((qry_lat.shape[0], 2), dtype=float)
        wsum = weights.sum(axis=1, keepdims=True)
        for j in range(k):
            coords += weights[:, [j]] * ref_umap[neigh_idx[:, j]]
        qry_umap = coords / wsum

    return pred, best_prob, uncertainty, qry_umap

def stratified_subsample_indices(obs_df, group_key, max_per_class=3000, seed=0):
    rng = np.random.default_rng(seed)
    keep = []
    for ct, idx in obs_df.groupby(group_key).groups.items():
        idx = np.asarray(list(idx))
        n = len(idx) if max_per_class is None else min(len(idx), max_per_class)
        if len(idx) <= n:
            keep.extend(idx.tolist())
        else:
            keep.extend(rng.choice(idx, size=n, replace=False).tolist())
    keep_set = set(keep)
    return [i for i in obs_df.index if i in keep_set]

# =============================
# 2. Load reference objects
# =============================
adata_ref_hvg = sc.read_h5ad(REF_HVG_PATH)
adata_ref_full = sc.read_h5ad(FULL_REF_PATH)

# align full ref to hvg ref
adata_ref_full = adata_ref_full[adata_ref_hvg.obs_names].copy()

# overwrite obs from full ref so metadata / fixed UMAP are preserved
adata_ref_hvg.obs = adata_ref_full.obs.copy()
if "X_umap" in adata_ref_full.obsm:
    adata_ref_hvg.obsm["X_umap"] = adata_ref_full.obsm["X_umap"].copy()

# load pretrained SCVI reference
vae_ref = scvi.model.SCVI.load(MODEL_DIR, adata=adata_ref_hvg)

# prepare labels for scANVI
adata_ref_hvg.obs[LABEL_KEY] = adata_ref_hvg.obs[LABEL_KEY].astype("category")
if "Unknown" not in adata_ref_hvg.obs[LABEL_KEY].cat.categories:
    adata_ref_hvg.obs[LABEL_KEY] = adata_ref_hvg.obs[LABEL_KEY].cat.add_categories(["Unknown"])

print("Reference HVG shape:", adata_ref_hvg.shape)
print("Reference full shape:", adata_ref_full.shape)
print(adata_ref_hvg.obs[LABEL_KEY].value_counts().head())

# =============================
# 3. Train or load scANVI reference
# =============================
if os.path.exists(SCANVI_SAVE_DIR) and os.path.exists(os.path.join(SCANVI_SAVE_DIR, "model.pt")):
    scanvi_ref = scvi.model.SCANVI.load(SCANVI_SAVE_DIR, adata=adata_ref_hvg)
    print("Loaded existing scANVI reference.")
else:
    scanvi_ref = scvi.model.SCANVI.from_scvi_model(
        vae_ref,
        labels_key=LABEL_KEY,
        unlabeled_category="Unknown",
    )
    scanvi_ref.train(
        max_epochs=SCANVI_REF_EPOCHS,
        n_samples_per_label=1000,
        train_size=0.9,
        batch_size=TRAIN_BATCH_SIZE,
    )
    os.makedirs(SCANVI_SAVE_DIR, exist_ok=True)
    scanvi_ref.save(SCANVI_SAVE_DIR, overwrite=True)
    print("Trained and saved new scANVI reference.")

pred_ref = scanvi_ref.predict(adata_ref_hvg, batch_size=PRED_BATCH_SIZE)
probs_ref = scanvi_ref.predict(adata_ref_hvg, soft=True, batch_size=PRED_BATCH_SIZE)
if not isinstance(probs_ref, pd.DataFrame):
    probs_ref = pd.DataFrame(
        np.asarray(probs_ref),
        index=adata_ref_hvg.obs_names,
        columns=list(adata_ref_hvg.obs[LABEL_KEY].cat.categories),
    )
adata_ref_hvg.obs["scanvi_pred_re"] = pred_ref
adata_ref_hvg.obs["scanvi_maxprob_re"] = probs_ref.max(axis=1).values

release_gpu_cache()

# =============================
# 4. Load and filter full-gene disease query
# =============================
adata_q_full = sc.read_h5ad(FULL_QUERY_PATH)
print("Full query shape:", adata_q_full.shape)

# make sure counts layer exists
if COUNTS_LAYER not in adata_q_full.layers:
    adata_q_full.layers[COUNTS_LAYER] = adata_q_full.X.copy()

# make sure label key exists for scANVI query registration
adata_q_full.obs[LABEL_KEY] = "Unknown"
adata_q_full.obs[LABEL_KEY] = pd.Categorical(
    adata_q_full.obs[LABEL_KEY],
    categories=adata_ref_hvg.obs[LABEL_KEY].cat.categories
)

# create model-compatible HVG query
ref_var_names = adata_ref_hvg.var_names
adata_q_hvg = adata_q_full[:, ref_var_names].copy()
print("Query HVG shape:", adata_q_hvg.shape)

required_obs = [BATCH_KEY] + CONT_KEYS
missing = [x for x in required_obs if x not in adata_q_hvg.obs.columns]
print("Missing obs fields:", missing)
print("Has counts layer:", COUNTS_LAYER in adata_q_hvg.layers)

gc.collect()

# =============================
# 5. Full-query SCVI mapping + full-query scANVI annotation
# =============================
# SCVI backbone mapping
scvi.model.SCVI.prepare_query_anndata(adata_q_hvg, vae_ref)
vae_q = scvi.model.SCVI.load_query_data(adata_q_hvg, vae_ref)
vae_q.train(
    max_epochs=SCVI_QUERY_EPOCHS,
    batch_size=TRAIN_BATCH_SIZE,
    plan_kwargs={"weight_decay": 0.0},
    check_val_every_n_epoch=10,
)

adata_q_hvg.obsm["X_scVI"] = vae_q.get_latent_representation()
adata_q_full.obsm["X_scVI"] = adata_q_hvg.obsm["X_scVI"].copy()

# scANVI annotation-only query
scvi.model.SCANVI.prepare_query_anndata(adata_q_hvg, scanvi_ref)
scanvi_q = scvi.model.SCANVI.load_query_data(
    adata_q_hvg,
    scanvi_ref,
    freeze_classifier=True,
)
scanvi_q.train(
    max_epochs=SCANVI_QUERY_EPOCHS,
    batch_size=TRAIN_BATCH_SIZE,
    plan_kwargs={"weight_decay": 0.0},
    check_val_every_n_epoch=10,
)

pred_q = scanvi_q.predict(adata_q_hvg, batch_size=PRED_BATCH_SIZE)
probs_q = scanvi_q.predict(adata_q_hvg, soft=True, batch_size=PRED_BATCH_SIZE)
if not isinstance(probs_q, pd.DataFrame):
    probs_q = pd.DataFrame(
        np.asarray(probs_q),
        index=adata_q_hvg.obs_names,
        columns=list(adata_ref_hvg.obs[LABEL_KEY].cat.categories),
    )

adata_q_full.obs["scanvi_pred"] = np.asarray(pred_q)
adata_q_full.obs["scanvi_maxprob"] = probs_q.max(axis=1).values
adata_q_full.obs["scanvi_entropy"] = compute_entropy_from_probs(probs_q)

# reference latent
adata_ref_hvg.obsm["X_scVI"] = vae_ref.get_latent_representation()

print("Query X_scVI:", adata_q_full.obsm["X_scVI"].shape)
print("Ref X_scVI:", adata_ref_hvg.obsm["X_scVI"].shape)

release_gpu_cache()
gc.collect()

# =============================
# 6. Weighted kNN uncertainty + fixed healthy UMAP projection
# =============================
ref_lat = adata_ref_hvg.obsm["X_scVI"]
qry_lat = adata_q_full.obsm["X_scVI"]
ref_labels = adata_ref_hvg.obs[LABEL_KEY].astype(str).values
ref_umap = adata_ref_hvg.obsm["X_umap"] if "X_umap" in adata_ref_hvg.obsm else None

knn_pred, knn_maxprob, knn_uncertainty, qry_umap_fixed = weighted_knn_transfer(
    ref_lat=ref_lat,
    qry_lat=qry_lat,
    ref_labels=ref_labels,
    ref_umap=ref_umap,
    k=KNN_K
)

adata_q_full.obs["knn_pred"] = knn_pred
adata_q_full.obs["knn_maxprob"] = knn_maxprob
adata_q_full.obs["knn_uncertainty"] = knn_uncertainty

adata_q_full.obs["unknown_score"] = np.maximum(
    adata_q_full.obs["knn_uncertainty"].astype(float).values,
    1.0 - adata_q_full.obs["scanvi_maxprob"].astype(float).values,
)

adata_q_full.obs["final_pred"] = adata_q_full.obs["knn_pred"].astype(str)
unknown_mask = (
    (adata_q_full.obs["knn_uncertainty"].astype(float) > 0.30)
    | (adata_q_full.obs["scanvi_maxprob"].astype(float) < 0.50)
)
adata_q_full.obs.loc[unknown_mask, "final_pred"] = "Unknown"
adata_q_full.obs["is_unknown"] = unknown_mask.to_numpy(dtype=bool)
adata_q_full.obs[LABEL_KEY] = adata_q_full.obs["final_pred"].astype(str)

if qry_umap_fixed is not None:
    adata_q_full.obsm["X_umap_fixed"] = qry_umap_fixed

release_gpu_cache()
gc.collect()

# =============================
# 7. Joint UMAP embedding (reference + query)
# =============================
keep_ref = stratified_subsample_indices(
    adata_ref_hvg.obs[[LABEL_KEY]],
    group_key=LABEL_KEY,
    max_per_class=PLOT_REF_MAX_PER_CLASS,
    seed=0,
)

ref_plot = ad.AnnData(
    X=sp.csr_matrix((len(keep_ref), 1)),
    obs=adata_ref_hvg[keep_ref].obs[[LABEL_KEY]].copy(),
)
ref_plot.obs["source"] = "Healthy_re"
ref_plot.obs["final_pred"] = ref_plot.obs[LABEL_KEY].astype(str).values
ref_plot.obs["unknown_score"] = 0.0
ref_plot.obs["knn_uncertainty"] = 0.0
ref_plot.obs["scanvi_maxprob"] = 1.0
ref_plot.obsm["X_scVI"] = adata_ref_hvg[keep_ref].obsm["X_scVI"].copy()

qry_plot = ad.AnnData(
    X=sp.csr_matrix((adata_q_full.n_obs, 1)),
    obs=adata_q_full.obs[["final_pred", "unknown_score", "knn_uncertainty", "scanvi_maxprob"]].copy(),
)
qry_plot.obs["source"] = "Disease_query"
qry_plot.obsm["X_scVI"] = adata_q_full.obsm["X_scVI"].copy()

adata_joint = ad.concat([ref_plot, qry_plot], join="outer", merge="same")
sc.pp.neighbors(adata_joint, use_rep="X_scVI", n_neighbors=UMAP_N_NEIGHBORS)
sc.tl.umap(adata_joint, min_dist=UMAP_MIN_DIST)

release_gpu_cache()
gc.collect()

# =============================
# 9. Save outputs
# =============================
adata_q_full.write_h5ad(QUERY_OUT_PATH)
print("Saved:", QUERY_OUT_PATH)

# =============================
# 10. Save all key outputs
# =============================
SAVE_ROOT = f"{HOCA_DATA}/reference_mapping_outputs"
SAVE_DIR = os.path.join(SAVE_ROOT, "disease_projection")

os.makedirs(SAVE_DIR, exist_ok=True)
print("Saving to:", SAVE_DIR)

# =============================
# Helper functions
# =============================
def save_h5ad_if_exists(var_name, file_name):
    if var_name in globals():
        try:
            obj = globals()[var_name]
            out = os.path.join(SAVE_DIR, file_name)
            obj.write_h5ad(out)
            print(f"[saved h5ad] {var_name} -> {out}")
        except Exception as e:
            print(f"[failed h5ad] {var_name}: {e}")
        gc.collect()

def save_model_if_exists(var_name, dir_name, save_anndata=False, overwrite=True):
    if var_name in globals():
        try:
            model = globals()[var_name]
            out = os.path.join(SAVE_DIR, dir_name)
            model.save(out, save_anndata=save_anndata, overwrite=overwrite)
            print(f"[saved model] {var_name} -> {out}")
        except Exception as e:
            print(f"[failed model] {var_name}: {e}")
        gc.collect()

def save_history_if_exists(model_var_name, prefix):
    if model_var_name not in globals():
        return
    try:
        model = globals()[model_var_name]
        hist = getattr(model, "history", None)
        if hist is None:
            print(f"[skip history] {model_var_name}: no history")
            return

        if isinstance(hist, dict):
            for k, v in hist.items():
                out = os.path.join(SAVE_DIR, f"{prefix}_{k}.csv")
                try:
                    if isinstance(v, pd.DataFrame):
                        v.to_csv(out, index=True)
                    elif isinstance(v, pd.Series):
                        v.to_csv(out, index=True)
                    else:
                        pd.DataFrame(v).to_csv(out, index=True)
                    print(f"[saved history] {model_var_name}.{k} -> {out}")
                except Exception as e:
                    print(f"[failed history] {model_var_name}.{k}: {e}")
        else:
            out = os.path.join(SAVE_DIR, f"{prefix}_history.csv")
            if isinstance(hist, pd.DataFrame):
                hist.to_csv(out, index=True)
            elif isinstance(hist, pd.Series):
                hist.to_csv(out, index=True)
            else:
                pd.DataFrame(hist).to_csv(out, index=True)
            print(f"[saved history] {model_var_name} -> {out}")
    except Exception as e:
        print(f"[failed history] {model_var_name}: {e}")
    gc.collect()

def save_obs_table_if_exists(adata_var_name, cols, file_name):
    if adata_var_name in globals():
        try:
            adata_obj = globals()[adata_var_name]
            valid_cols = [c for c in cols if c in adata_obj.obs.columns]
            out = os.path.join(SAVE_DIR, file_name)
            adata_obj.obs[valid_cols].to_csv(out, index=True)
            print(f"[saved obs table] {adata_var_name}.obs -> {out}")
        except Exception as e:
            print(f"[failed obs table] {adata_var_name}: {e}")
        gc.collect()

def save_embedding_if_exists(adata_var_name, obsm_key, file_name, columns=None):
    if adata_var_name in globals():
        try:
            adata_obj = globals()[adata_var_name]
            if obsm_key in adata_obj.obsm:
                arr = adata_obj.obsm[obsm_key]
                if columns is None:
                    columns = [f"{obsm_key}_{i}" for i in range(arr.shape[1])]
                df = pd.DataFrame(arr, index=adata_obj.obs_names, columns=columns)
                out = os.path.join(SAVE_DIR, file_name)
                df.to_csv(out, index=True)
                print(f"[saved embedding] {adata_var_name}.{obsm_key} -> {out}")
        except Exception as e:
            print(f"[failed embedding] {adata_var_name}.{obsm_key}: {e}")
        gc.collect()

# =============================
# 1. Save key AnnData objects
# =============================
# disease query
save_h5ad_if_exists("adata_q_full", "disease_query_full_with_results.h5ad")
save_h5ad_if_exists("adata_q_hvg",  "disease_query_hvg_with_results.h5ad")

# healthy reference
save_h5ad_if_exists("adata_ref_hvg",  "healthy_reference_hvg_with_results.h5ad")
save_h5ad_if_exists("adata_ref_full", "healthy_reference_full_with_results.h5ad")

# joint visualization objects
save_h5ad_if_exists("adata_joint",     "joint_umap_full.h5ad")
save_h5ad_if_exists("adata_joint_sub", "joint_umap_subsampled.h5ad")

gc.collect()

# =============================
# 2. Save models
# =============================
# pretrained / updated SCVI reference
save_model_if_exists("vae_ref",    "scvi_reference_model", save_anndata=False)

# trained scANVI reference
save_model_if_exists("scanvi_ref", "scanvi_reference_model", save_anndata=False)

# query models
save_model_if_exists("vae_q",      "scvi_query_model", save_anndata=False)
save_model_if_exists("scanvi_q",   "scanvi_query_model", save_anndata=False)

gc.collect()

# =============================
# 3. Save training histories
# =============================
save_history_if_exists("vae_ref",    "scvi_reference")
save_history_if_exists("scanvi_ref", "scanvi_reference")
save_history_if_exists("vae_q",      "scvi_query")
save_history_if_exists("scanvi_q",   "scanvi_query")

gc.collect()

# =============================
# 4. Save key obs result tables
# =============================
save_obs_table_if_exists(
    "adata_q_full",
    [
        "sample_batch", "Disease_level4", "tissue", "differentiation",
        "scanvi_pred", "scanvi_maxprob", "scanvi_entropy",
        "knn_pred", "knn_maxprob", "knn_uncertainty",
        "unknown_score", "final_pred", "is_unknown"
    ],
    "disease_query_obs_results.csv"
)

# Use LABEL_KEY if it exists
ref_cols = ["scanvi_pred_re", "scanvi_maxprob_re", "scanvi_entropy_re"]
if "LABEL_KEY" in globals():
    ref_cols = [LABEL_KEY] + ref_cols

save_obs_table_if_exists(
    "adata_ref_hvg",
    ref_cols,
    "healthy_reference_obs_results.csv"
)

gc.collect()

# =============================
# 6. Save embeddings
# =============================
save_embedding_if_exists(
    "adata_q_full",
    "X_scVI",
    "disease_query_X_scVI.csv"
)

save_embedding_if_exists(
    "adata_q_full",
    "X_umap_fixed",
    "disease_query_X_umap_fixed.csv",
    columns=["UMAP1", "UMAP2"]
)

save_embedding_if_exists(
    "adata_ref_hvg",
    "X_scVI",
    "healthy_reference_X_scVI.csv"
)

save_embedding_if_exists(
    "adata_ref_hvg",
    "X_umap",
    "healthy_reference_X_umap.csv",
    columns=["UMAP1", "UMAP2"]
)

if "adata_joint" in globals() and "X_umap" in adata_joint.obsm:
    save_embedding_if_exists(
        "adata_joint",
        "X_umap",
        "joint_umap_coordinates.csv",
        columns=["UMAP1", "UMAP2"]
    )


gc.collect()

# =============================
# 7. Save run parameters / metadata
# =============================
params = {
    "save_dir": SAVE_DIR,
    "label_key": globals().get("LABEL_KEY", None),
    "counts_layer": globals().get("COUNTS_LAYER", None),
    "batch_key": globals().get("BATCH_KEY", None),
    "continuous_keys": globals().get("CONT_KEYS", None),
    "k_for_knn": globals().get("KNN_K", None),
    "model_dir": globals().get("MODEL_DIR", None),
    "full_ref_path": globals().get("FULL_REF_PATH", None),
    "full_query_path": globals().get("FULL_QUERY_PATH", None),
    "query_out_path": globals().get("QUERY_OUT_PATH", None),
    "scvi_query_epochs": globals().get("SCVI_QUERY_EPOCHS", None),
    "scanvi_query_epochs": globals().get("SCANVI_QUERY_EPOCHS", None),
    "scanvi_ref_epochs": globals().get("SCANVI_REF_EPOCHS", None),
    "umap_n_neighbors": globals().get("UMAP_N_NEIGHBORS", None),
    "umap_min_dist": globals().get("UMAP_MIN_DIST", None),
}

try:
    out = os.path.join(SAVE_DIR, "run_parameters.json")
    with open(out, "w") as f:
        json.dump(params, f, indent=2, ensure_ascii=False)
    print(f"[saved json] -> {out}")
except Exception as e:
    print(f"[failed json] run parameters: {e}")

gc.collect()

# =============================
# 8. Save one simple summary txt
# =============================
summary_lines = []
summary_lines.append(f"Save directory: {SAVE_DIR}")

if "adata_q_full" in globals():
    summary_lines.append(f"adata_q_full shape: {adata_q_full.shape}")
if "adata_q_hvg" in globals():
    summary_lines.append(f"adata_q_hvg shape: {adata_q_hvg.shape}")
if "adata_ref_hvg" in globals():
    summary_lines.append(f"adata_ref_hvg shape: {adata_ref_hvg.shape}")
if "adata_joint" in globals():
    summary_lines.append(f"adata_joint shape: {adata_joint.shape}")

try:
    out = os.path.join(SAVE_DIR, "save_summary.txt")
    with open(out, "w") as f:
        f.write("\n".join(summary_lines))
    print(f"[saved txt] -> {out}")
except Exception as e:
    print(f"[failed txt] summary: {e}")

gc.collect()

print("\nAll available outputs have been saved.")
print("Final save directory:", SAVE_DIR)

adata_ref_full  = sc.read_h5ad(f"{HOCA_DATA}/reference_mapping_outputs/disease_projection/healthy_reference_full_with_results.h5ad")

adata_q_full  = sc.read_h5ad(f"{HOCA_DATA}/reference_mapping_outputs/disease_projection/disease_query_full_with_results.h5ad")


base_dir = f"{HOCA_DATA}/reference_mapping_outputs/disease_projection"

ref_path = f"{base_dir}/healthy_reference_full_with_results.h5ad"
qry_path = f"{base_dir}/disease_query_full_with_results.h5ad"

adata_ref = sc.read_h5ad(ref_path, backed="r")
adata_q = sc.read_h5ad(qry_path, backed="r")

same_var_order = np.array_equal(
    adata_ref.var_names.astype(str).to_numpy(),
    adata_q.var_names.astype(str).to_numpy()
)

print("same var_names and same order:", same_var_order)
print("ref n_vars:", adata_ref.n_vars)
print("query n_vars:", adata_q.n_vars)

adata_ref.file.close()
adata_q.file.close()

base_dir = f"{HOCA_DATA}/reference_mapping_outputs/disease_projection"

ref_path = f"{base_dir}/healthy_reference_full_with_results.h5ad"
qry_path = f"{base_dir}/disease_query_full_with_results.h5ad"

out_full_outer = f"{base_dir}/adata_joint_full_outer.h5ad"

if os.path.exists(out_full_outer):
    os.remove(out_full_outer)

print("Creating full outer joint AnnData on disk...")

concat_on_disk(
    in_files=[ref_path, qry_path],
    out_file=out_full_outer,
    axis=0,
    join="outer",
    label="mapping_group",
    keys=["healthy_reference", "disease_query"],
    index_unique=None,
    merge=None,
    uns_merge="first",
    fill_value=0,
    pairwise=False,
    max_loaded_elems=50_000_000,
)

print("Saved full outer joint object:")
print(out_full_outer)

gc.collect()

adata_ref = sc.read_h5ad(ref_path, backed="r")
adata_out = sc.read_h5ad(out_full_outer, backed="r")

same_var_order = np.array_equal(
    adata_ref.var_names.astype(str).to_numpy(),
    adata_out.var_names.astype(str).to_numpy()
)

print("same ref/output var_names order:", same_var_order)

adata_ref.file.close()
adata_out.file.close()

if not same_var_order:
    raise ValueError("Output file var_names order differs from reference; cannot directly copy /var.")

with h5py.File(ref_path, "r") as src, h5py.File(out_full_outer, "r+") as dst:
    if "var" in dst:
        del dst["var"]
    src.copy(src["var"], dst, name="var")

print("Copied /var from reference to full outer file.")

light_path = f"{base_dir}/joint_umap_full.h5ad"

adata_light = sc.read_h5ad(light_path, backed="r")
adata_out = sc.read_h5ad(out_full_outer, backed="r")

print("light:", adata_light.shape)
print("full outer:", adata_out.shape)

same_obs_order = np.array_equal(
    adata_light.obs_names.astype(str).to_numpy(),
    adata_out.obs_names.astype(str).to_numpy()
)

print("same obs_names order:", same_obs_order)

print("light obsm:", list(adata_light.obsm.keys()))
print("light obsp:", list(adata_light.obsp.keys()))
print("light neighbor uns keys:", [k for k in adata_light.uns.keys() if "neighbor" in k.lower()])

adata_light.file.close()
adata_out.file.close()

if not same_obs_order:
    raise ValueError(
        "obs_names order differs between the light joint file and the full outer file.\n"
        "X_umap can be reordered by obs_names, but connectivities/distances cannot simply be copied.\n"
        "First confirm whether the light file was generated in the same ref + query order."
    )

def copy_h5_item(src_file, dst_file, src_path, dst_path):
    with h5py.File(src_file, "r") as src, h5py.File(dst_file, "r+") as dst:
        if src_path not in src:
            print(f"Skip missing source path: {src_path}")
            return

        if dst_path in dst:
            del dst[dst_path]

        parent = os.path.dirname(dst_path)
        if parent != "/" and parent not in dst:
            dst.create_group(parent)

        src.copy(src[src_path], dst, name=dst_path)
        print(f"Copied {src_path} -> {dst_path}")

# 1. copy joint UMAP
copy_h5_item(
    src_file=light_path,
    dst_file=out_full_outer,
    src_path="/obsm/X_umap",
    dst_path="/obsm/X_umap",
)

# 2. copy neighbor graphs
with h5py.File(light_path, "r") as src:
    light_obsp_keys = list(src["obsp"].keys()) if "obsp" in src else []
    light_uns_keys = list(src["uns"].keys()) if "uns" in src else []

print("light obsp keys:", light_obsp_keys)

for key in light_obsp_keys:
    if ("connectiv" in key.lower()) or ("distance" in key.lower()):
        copy_h5_item(
            src_file=light_path,
            dst_file=out_full_outer,
            src_path=f"/obsp/{key}",
            dst_path=f"/obsp/{key}",
        )

# 3. copy neighbors metadata
for key in light_uns_keys:
    if "neighbor" in key.lower():
        copy_h5_item(
            src_file=light_path,
            dst_file=out_full_outer,
            src_path=f"/uns/{key}",
            dst_path=f"/uns/{key}",
        )

print("Finished copying existing joint UMAP and neighbors into full outer AnnData.")
print(out_full_outer)

adata_joint_full = sc.read_h5ad(out_full_outer, backed="r")

print(adata_joint_full)
print("obs columns example:", list(adata_joint_full.obs.columns[:30]))
print("var columns:", list(adata_joint_full.var.columns))
print("obsm:", list(adata_joint_full.obsm.keys()))
print("obsp:", list(adata_joint_full.obsp.keys()))
print("neighbor uns keys:", [k for k in adata_joint_full.uns.keys() if "neighbor" in k.lower()])

adata_joint_full.file.close()

# =============================
# Optional: create full merged joint AnnData
# =============================
if "adata_ref_full" in globals() and "adata_q_full" in globals():
    # Add a source column to both
    adata_ref_full.obs["source"] = "Healthy"
    adata_q_full.obs["source"] = "Disease"

    # Query-only result columns are added as empty columns on the reference side
    # so they stay unambiguous after the concat
    for col in ["scanvi_pred", "scanvi_maxprob", "scanvi_entropy",
                "knn_pred", "knn_maxprob", "knn_uncertainty",
                "unknown_score", "final_pred", "is_unknown"]:
        if col not in adata_ref_full.obs.columns:
            adata_ref_full.obs[col] = pd.NA

    # Merge the full-gene objects
    adata_joint_full = ad.concat(
        [adata_ref_full, adata_q_full],
        join="outer",
        merge="same",
        label=None,
        index_unique=None
    )

    print("Created full merged joint object:", adata_joint_full.shape)
    gc.collect()

adata_joint_full.obsm["X_scVI"] = np.vstack([
    adata_ref_full.obsm["X_scVI"],
    adata_q_full.obsm["X_scVI"]
])

print("X_scVI in obsm?", "X_scVI" in adata_joint_full.obsm)

if "X_scVI" in adata_joint_full.obsm:
    x = adata_joint_full.obsm["X_scVI"]
    print("X_scVI shape:", x.shape)
    print("n_obs:", adata_joint_full.n_obs)
    print("n_latent:", x.shape[1])

    # 1) Whether the number of rows matches the number of cells
    print("All cells have a row?", x.shape[0] == adata_joint_full.n_obs)

    # 2) Whether there are any NaN / inf
    print("Any NaN?", np.isnan(x).any())
    print("Any inf?", np.isinf(x).any())

    # 3) Which cells are problematic
    bad_mask = np.isnan(x).any(axis=1) | np.isinf(x).any(axis=1)
    print("Number of bad cells:", bad_mask.sum())

    if bad_mask.sum() > 0:
        print("Bad cell names (first 20):")
        print(adata_joint_full.obs_names[bad_mask][:20].tolist())

x = adata_joint_full.obsm["X_scVI"]

healthy_mask = adata_joint_full.obs["source"] == "Healthy"
disease_mask = adata_joint_full.obs["source"] == "Disease"

print("Healthy rows:", healthy_mask.sum())
print("Disease rows:", disease_mask.sum())

print("Healthy X_scVI rows:", x[healthy_mask].shape[0])
print("Disease X_scVI rows:", x[disease_mask].shape[0])

print("Healthy any NaN?", np.isnan(x[healthy_mask]).any())
print("Disease any NaN?", np.isnan(x[disease_mask]).any())

sc.pp.neighbors(adata_joint_full, use_rep="X_scVI", n_neighbors=UMAP_N_NEIGHBORS)

sc.tl.umap(adata_joint_full, min_dist=UMAP_MIN_DIST)

SAVE_DIR = f"{HOCA_DATA}/reference_mapping_outputs/disease_projection"

Q_FULL_PATH   = f"{SAVE_DIR}/disease_query_full_with_results.h5ad"
REF_FULL_PATH = f"{SAVE_DIR}/healthy_reference_full_with_results.h5ad"

adata_q_full   = sc.read_h5ad(Q_FULL_PATH)
adata_ref_full = sc.read_h5ad(REF_FULL_PATH)

print("adata_q_full:", adata_q_full)
print("adata_ref_full:", adata_ref_full)

print("adata_q_full obsm keys:", list(adata_q_full.obsm.keys()))
print("adata_ref_full obsm keys:", list(adata_ref_full.obsm.keys()))

adata_ref_full.obsm['X_umap_fixed'] = adata_ref_full.obsm['X_umap'].copy()

# =============================
# Full joint plotting object + Leiden + UMAP
# Uses all reference + query cells, but keeps only obs and X_scVI to stay light
# =============================
SAVE_DIR = f"{HOCA_DATA}/reference_mapping_outputs/disease_projection"

adata_ref_full.obs["source"] = "Healthy"
adata_q_full.obs["source"] = "Disease"

print("adata_q_full:", adata_q_full.shape)
print("adata_ref_full:", adata_ref_full.shape)
print("adata_q_full obsm:", list(adata_q_full.obsm.keys()))
print("adata_ref_full obsm:", list(adata_ref_full.obsm.keys()))

if "X_scVI" not in adata_q_full.obsm:
    raise ValueError("adata_q_full.obsm['X_scVI'] does not exist.")
if "X_scVI" not in adata_ref_full.obsm:
    raise ValueError("adata_ref_full.obsm['X_scVI'] does not exist.")

# =============================
# 1. Set label key (main cell-type label column of the healthy reference)
# =============================
if "LABEL_KEY" not in globals():
    LABEL_KEY = "celltype_level3"
print("Using LABEL_KEY =", LABEL_KEY)

if LABEL_KEY not in adata_ref_full.obs.columns:
    raise ValueError(f"{LABEL_KEY} is not in adata_ref_full.obs.columns; please set it to the correct label column.")

# =============================
# 2. Build full reference plotting object
# =============================
ref_obs_cols = [LABEL_KEY]
adata_ref_plot_full = ad.AnnData(
    X=np.zeros((adata_ref_full.n_obs, 1), dtype=np.float32),
    obs=adata_ref_full.obs[ref_obs_cols].copy()
)
adata_ref_plot_full.obsm["X_scVI"] = adata_ref_full.obsm["X_scVI"].copy()
adata_ref_plot_full.obs["source"] = "Healthy_re"

# To match the query plotting fields, add these columns to ref
adata_ref_plot_full.obs["final_pred"] = adata_ref_plot_full.obs[LABEL_KEY].astype(str)
adata_ref_plot_full.obs["unknown_score"] = 0.0
adata_ref_plot_full.obs["knn_uncertainty"] = 0.0
adata_ref_plot_full.obs["scanvi_maxprob"] = 1.0
adata_ref_plot_full.obs["leiden_scvi_joint_full"] = "re"

# =============================
# 3. Build full query plotting object
# =============================
qry_needed_cols = [
    "final_pred",
    "unknown_score",
    "knn_uncertainty",
    "scanvi_maxprob",
]

qry_existing_cols = [c for c in qry_needed_cols if c in adata_q_full.obs.columns]
print("Query columns found:", qry_existing_cols)

adata_q_plot_full = ad.AnnData(
    X=np.zeros((adata_q_full.n_obs, 1), dtype=np.float32),
    obs=adata_q_full.obs[qry_existing_cols].copy()
)
adata_q_plot_full.obsm["X_scVI"] = adata_q_full.obsm["X_scVI"].copy()
adata_q_plot_full.obs["source"] = "Disease_query"

# Fill missing columns with default values to avoid plotting errors later
for c in qry_needed_cols:
    if c not in adata_q_plot_full.obs.columns:
        if c == "final_pred":
            adata_q_plot_full.obs[c] = "NA"
        elif c in ["unknown_score", "knn_uncertainty"]:
            adata_q_plot_full.obs[c] = np.nan
        elif c == "scanvi_maxprob":
            adata_q_plot_full.obs[c] = np.nan

# =============================
# 4. Concat full plotting object
# =============================
adata_joint_full_plot = ad.concat(
    [adata_ref_plot_full, adata_q_plot_full],
    join="outer",
    merge="same",
    label=None,
    index_unique=None
)

print("adata_joint_full_plot:", adata_joint_full_plot.shape)

# Ensure X_scVI is the full one
adata_joint_full_plot.obsm["X_scVI"] = np.vstack([
    adata_ref_plot_full.obsm["X_scVI"],
    adata_q_plot_full.obsm["X_scVI"]
])

# =============================
# 5. Neighbors / Leiden / UMAP on full cells
# =============================
UMAP_N_NEIGHBORS = 20
UMAP_MIN_DIST = 0.3
LEIDEN_RESOLUTION = 0.5

sc.pp.neighbors(
    adata_joint_full_plot,
    use_rep="X_scVI",
    n_neighbors=UMAP_N_NEIGHBORS
)

sc.tl.leiden(
    adata_joint_full_plot,
    resolution=LEIDEN_RESOLUTION,
    key_added="leiden_scvi_joint_full"
)

sc.tl.umap(
    adata_joint_full_plot,
    min_dist=UMAP_MIN_DIST
)

print("UMAP + Leiden finished.")
print(adata_joint_full_plot)

# =============================
# 6. Save full plotting object
# =============================
JOINT_FULL_PLOT_PATH = os.path.join(
    SAVE_DIR,
    "joint_full_projection.h5ad"
)
adata_joint_full_plot.write_h5ad(JOINT_FULL_PLOT_PATH)
print("saved:", JOINT_FULL_PLOT_PATH)

# =============================
# 7. Export coordinates + obs
# =============================
df_joint_full_plot = adata_joint_full_plot.obs.copy()
df_joint_full_plot["UMAP1"] = adata_joint_full_plot.obsm["X_umap"][:, 0]
df_joint_full_plot["UMAP2"] = adata_joint_full_plot.obsm["X_umap"][:, 1]

OUT_CSV = os.path.join(
    SAVE_DIR,
    "joint_full_plot_with_leiden_umap.csv"
)
df_joint_full_plot.to_csv(OUT_CSV)
print("saved:", OUT_CSV)

gc.collect()

adata_joint_full_plot.obs["is_query"] = (adata_joint_full_plot.obs["source"] == "Disease_query").astype(str)

obs_joint_old = adata_joint_full_plot.obs.copy()

# 1) Take the union of all obs from the two full objects
obs_full_all = pd.concat(
    [adata_ref_full.obs.copy(), adata_q_full.obs.copy()],
    axis=0,
    join="outer"
)

# If worried about duplicate obs_names, keep the first occurrence
obs_full_all = obs_full_all.loc[~obs_full_all.index.duplicated(keep="first")]

# 2) Reorder to match the cell order of adata_joint_full_plot
obs_full_all = obs_full_all.reindex(adata_joint_full_plot.obs_names)

# 3) Replace directly with the full obs
adata_joint_full_plot.obs = obs_full_all.copy()

# 4) Add back derived columns that were in joint but not in the full objects
#    for example source, leiden_scvi_joint_full, is_query
for col in obs_joint_old.columns:
    if col not in adata_joint_full_plot.obs.columns:
        adata_joint_full_plot.obs[col] = obs_joint_old[col]
    else:
        # For existing columns, only fill NaN positions with the old values
        adata_joint_full_plot.obs[col] = adata_joint_full_plot.obs[col].where(
            ~adata_joint_full_plot.obs[col].isna(),
            obs_joint_old[col]
        )

print(adata_joint_full_plot)
print("n_obs columns:", len(adata_joint_full_plot.obs.columns))

# =============================
# 1) Rebuild the complete joint using the full objects already in memory
#    keep genes / X / layers / obs
# =============================
adata_joint_full = ad.concat(
    [adata_ref_full, adata_q_full],
    axis=0,
    join="outer",          # union of genes
    merge="same",
    index_unique=None,
    fill_value=0
)

print(adata_joint_full)
print("n_obs:", adata_joint_full.n_obs)
print("n_vars:", adata_joint_full.n_vars)
print("obs cols:", len(adata_joint_full.obs.columns))
print("layers:", list(adata_joint_full.layers.keys()))
print("obsm:", list(adata_joint_full.obsm.keys()))

# =============================
# 2) Add the results already in adata_joint_full_plot back into the full joint
# =============================

# Align the order first
obs_plot = adata_joint_full_plot.obs.reindex(adata_joint_full.obs_names)

# Add the derived columns from the plotting object back into the full joint
for col in ["source", "final_pred", "unknown_score", "knn_uncertainty",
            "scanvi_maxprob", "leiden_scvi_joint_full", "is_query"]:
    if col in obs_plot.columns:
        adata_joint_full.obs[col] = obs_plot[col]

# Add back X_scVI
if "X_scVI" in adata_joint_full_plot.obsm:
    adata_joint_full.obsm["X_scVI"] = adata_joint_full_plot.obsm["X_scVI"]

# Add back X_umap
if "X_umap" in adata_joint_full_plot.obsm:
    adata_joint_full.obsm["X_umap"] = adata_joint_full_plot.obsm["X_umap"]

print(adata_joint_full)
print("layers:", list(adata_joint_full.layers.keys()))
print("obsm:", list(adata_joint_full.obsm.keys()))

print(adata_joint_full.var_names[:10])
print("Number of genes:", adata_joint_full.n_vars)
print("Layers:", list(adata_joint_full.layers.keys()))

for layer_name in adata_joint_full.layers.keys():
    print(layer_name, adata_joint_full.layers[layer_name].shape)

print(adata_joint_full.n_obs, adata_joint_full_plot.n_obs)
print(np.array_equal(adata_joint_full.obs_names, adata_joint_full_plot.obs_names))

# Add the precomputed graph directly back into the full object
adata_joint_full.uns["neighbors"] = adata_joint_full_plot.uns["neighbors"].copy()

if "connectivities" in adata_joint_full_plot.obsp:
    adata_joint_full.obsp["connectivities"] = adata_joint_full_plot.obsp["connectivities"].copy()

if "distances" in adata_joint_full_plot.obsp:
    adata_joint_full.obsp["distances"] = adata_joint_full_plot.obsp["distances"].copy()

print("neighbors copied back to adata_joint_full")
print("uns keys:", list(adata_joint_full.uns.keys()))
print("obsp keys:", list(adata_joint_full.obsp.keys()))

sc.tl.leiden(adata_joint_full,resolution=0.1,restrict_to=('leiden_scvi_joint_full',['12']),key_added='leiden_full_r1')

sc.tl.leiden(adata_joint_full,resolution=0.1,restrict_to=('leiden_full_r1',['22']),key_added='leiden_full_r1')

sc.tl.leiden(adata_joint_full,resolution=0.1,restrict_to=('leiden_full_r1',['1']),key_added='leiden_full_r1')

sc.tl.leiden(adata_joint_full,resolution=0.1,restrict_to=('leiden_full_r1',['9']),key_added='leiden_full_r1')

sc.tl.leiden(adata_joint_full,resolution=0.1,restrict_to=('leiden_full_r1',['24']),key_added='leiden_full_r1')

sc.tl.leiden(adata_joint_full,resolution=0.1,restrict_to=('leiden_full_r1',['24,2']),key_added='leiden_full_r1')

adata_joint_full.X = adata_joint_full.layers['counts'].copy()

sc.pp.normalize_total(adata_joint_full, target_sum=1e4)

sc.pp.log1p(adata_joint_full)


rename_dict = {
    "0": "B",
    "1,0": "T",
    "1,1": "T",
    "1,2": "T",
    "1,3": "T",
    "2": "T",
    "3": "Mesenchyme",
    "4": "Myeloid",
    "5": "Endothelium",
    "6": "T",
    "7": "B",
    "8": "Epithelium",
    "9,0": "B",
    "9,1": "B",
    "9,2": "B",
    "10": "Epithelium",
    "11": "Epithelium",
    "12,0": "LowQ",
    "12,1": "LowQ",
    "12,2": "LowQ",
    "12,3": "LowQ",
    "12,4": "LowQ",
    "12,5": "LowQ",
    "13": "Mesenchyme",
    "14": "Mural",
    "15": "Epithelium",
    "16": "Epithelium",
    "17": "Epithelium",
    "18": "Myeloid",
    "19": "Myeloid",
    "20": "Epithelium",
    "21": "Endothelium",
    "22,0": "Myeloid",
    "22,1": "Myeloid",
    "22,2": "Myeloid",
    "22,3": "Myeloid",
    "23": "Neural",
    "24,0": "LowQ",
    "24,1": "LowQ",
    "24,2,0": "T",
    "24,2,1": "T",
    "25": "Myeloid",
    "26": "Neural",
    "27": "Epithelium",
    "28": "LowQ",
    "29": "Muscle",
    "30": "Mesenchyme",
    "31": "LowQ",
    "32": "Epithelium",
    "33": "T",
    "34": "Muscle",
    "35": "Neural",
    "36": "LowQ",
    "37": "Mesenchyme",
    "38": "B",
    "39": "LowQ",
    "40": "Mesenchyme",

}

adata_joint_full.obs['Full_Lineage1'] = adata_joint_full.obs['leiden_full_r1'].astype(str).map(rename_dict).fillna('Unassigned')

rename_dict = {
    "0": "B",
    "1,0": "T",
    "1,1": "T",
    "1,2": "T",
    "1,3": "T",
    "2": "T",
    "3": "Non_Pulp_Mesenchyme",
    "4": "Myeloid",
    "5": "Endothelium",
    "6": "T",
    "7": "B",
    "8": "Non_Gland_Epithelium",
    "9,0": "B",
    "9,1": "B",
    "9,2": "B",
    "10": "Gland_Epithelium",
    "11": "Non_Gland_Epithelium",
    "12,0": "LowQ",
    "12,1": "LowQ",
    "12,2": "LowQ",
    "12,3": "LowQ",
    "12,4": "LowQ",
    "12,5": "LowQ",
    "13": "Pulp_Mesenchyme",
    "14": "Mural",
    "15": "Non_Gland_Epithelium",
    "16": "Gland_Epithelium",
    "17": "Gland_Epithelium",
    "18": "Myeloid",
    "19": "Myeloid",
    "20": "Gland_Epithelium",
    "21": "Endothelium",
    "22,0": "Myeloid",
    "22,1": "Myeloid",
    "22,2": "Myeloid",
    "22,3": "Myeloid",
    "23": "Neural",
    "24,0": "LowQ",
    "24,1": "LowQ",
    "24,2,0": "T",
    "24,2,1": "T",
    "25": "Myeloid",
    "26": "Neural",
    "27": "Non_Gland_Epithelium",
    "28": "LowQ",
    "29": "Muscle",
    "30": "Pulp_Mesenchyme",
    "31": "LowQ",
    "32": "Gland_Epithelium",
    "33": "T",
    "34": "Muscle",
    "35": "Neural",
    "36": "LowQ",
    "37": "Pulp_Mesenchyme",
    "38": "B",
    "39": "LowQ",
    "40": "Pulp_Mesenchyme",

}

adata_joint_full.obs['Full_Lineage2'] = adata_joint_full.obs['leiden_full_r1'].astype(str).map(rename_dict).fillna('Unassigned')


print("Full_Lineage1 categories/counts:")
print(adata_joint_full.obs["Full_Lineage1"].astype(str).value_counts())

print("layers:", list(adata_joint_full.layers.keys()))

# =========================
# 0. Output directory
# =========================
outdir = f"{HOCA_DATA}/h5ad/joint_full_subset"
os.makedirs(outdir, exist_ok=True)
print("Saving to:", outdir)

# =========================
# 1. Basic settings
# =========================
adata = adata_joint_full
lineage_col = "Full_Lineage1"
tissue_col = "tissue"

# Choose what to save into the subset object's X
# "current_X"    -> keep the current adata.X (e.g. lognorm / working matrix)
# "counts_layer" -> write the counts layer into the subset object's X
X_SOURCE = "current_X"
COUNTS_LAYER = "counts"

# If you only want to split Disease_query, change it to "Disease_query"
# If you want to split the whole joint, keep it None
SOURCE_FILTER = None

# Whether to force X into sparse CSR (usually True, saves space)
FORCE_SPARSE_X = False

# Whether to keep raw
KEEP_RAW = True

# =========================
# 2. Check required columns
# =========================
for col in [lineage_col, tissue_col]:
    if col not in adata.obs.columns:
        raise KeyError(f"Column '{col}' not found in adata.obs")

if SOURCE_FILTER is not None and "source" not in adata.obs.columns:
    raise KeyError("SOURCE_FILTER was set, but 'source' not found in adata.obs")

# =========================
# 3. Unified tissue handling
# All subsets exclude tissue == unknown / NaN / empty string
# =========================
base_mask = np.ones(adata.n_obs, dtype=bool)
if SOURCE_FILTER is not None:
    base_mask &= adata.obs["source"].astype(str).eq(SOURCE_FILTER).to_numpy(dtype=bool)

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

mask_known_tissue &= base_mask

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
# 5. Clean obs / var dtype (to prevent h5ad write errors)
# =========================
def sanitize_df_for_h5ad(df):
    df = df.copy()

    for col in df.columns:
        s = df[col]

        if pd.api.types.is_string_dtype(s.dtype):
            df[col] = s.astype(object)

        elif str(s.dtype) == "boolean":
            if s.isna().any():
                df[col] = s.astype(object)
            else:
                df[col] = s.to_numpy(dtype=bool)

        elif str(s.dtype).startswith("Int"):
            if s.isna().any():
                df[col] = s.astype(float)
            else:
                df[col] = s.astype(np.int64)

    return df

def ensure_csr(x):
    if x is None:
        return None
    if issparse(x):
        return x.tocsr()
    return csr_matrix(x)

# =========================
# 6. Save function
# =========================
def save_subset_keep_all(parent_adata, mask, outfile,
                         x_source="current_X",
                         counts_layer="counts",
                         compression="gzip",
                         force_sparse_X=False,
                         keep_raw=True):
    mask = pd.Series(mask, index=parent_adata.obs_names).fillna(False).to_numpy(dtype=bool)

    n_cells = int(mask.sum())
    print(f"Saving {os.path.basename(outfile)} ... n_cells = {n_cells}")

    if n_cells == 0:
        print(f"  Skip: no cells matched for {outfile}")
        return

    # Key: fully preserve the original object structure
    mini = parent_adata[mask, :].copy()

    # Clean obs / var
    mini.obs = sanitize_df_for_h5ad(mini.obs)
    mini.var = sanitize_df_for_h5ad(mini.var)

    if not keep_raw:
        mini.raw = None

    # Decide what to save into X according to the requirement
    if x_source == "counts_layer":
        if counts_layer not in mini.layers:
            raise KeyError(
                f"counts_layer={counts_layer!r} not found in subset layers. "
                f"Available: {list(mini.layers.keys())}"
            )
        X_new = mini.layers[counts_layer].copy()
        mini.X = ensure_csr(X_new) if force_sparse_X else X_new

    elif x_source == "current_X":
        if force_sparse_X:
            mini.X = ensure_csr(mini.X)

    else:
        raise ValueError("x_source must be 'current_X' or 'counts_layer'")

    mini.strings_to_categoricals()
    mini.write_h5ad(outfile, compression=compression)

    del mini
    gc.collect()

# =========================
# 7. Masks for each population
# =========================
lineage = adata.obs[lineage_col].astype(str)

mask_T      = mask_known_tissue & lineage.eq("T").to_numpy(dtype=bool)
mask_B      = mask_known_tissue & lineage.eq("B").to_numpy(dtype=bool)
mask_mye    = mask_known_tissue & lineage.eq("Myeloid").to_numpy(dtype=bool)
mask_neu    = mask_known_tissue & lineage.eq("Neural").to_numpy(dtype=bool)
mask_endo   = mask_known_tissue & lineage.eq("Endothelium").to_numpy(dtype=bool)
mask_mural  = mask_known_tissue & lineage.eq("Mural").to_numpy(dtype=bool)
mask_muscle = mask_known_tissue & lineage.eq("Muscle").to_numpy(dtype=bool)
mask_lowq   = mask_known_tissue & lineage.eq("LowQ").to_numpy(dtype=bool)
mask_unas   = mask_known_tissue & lineage.eq("Unassigned").to_numpy(dtype=bool)

# Epithelium split
mask_epi = mask_known_tissue & lineage.eq("Epithelium").to_numpy(dtype=bool)
mask_gland_epi = mask_epi & mask_gland_tissue
mask_other_epi = mask_epi & (~mask_gland_tissue)

# Mesenchyme split
mask_mes = mask_known_tissue & lineage.eq("Mesenchyme").to_numpy(dtype=bool)
mask_dental_mes = mask_mes & mask_dental_mes_tissue
mask_other_mes = mask_mes & (~mask_dental_mes_tissue)

# =========================
# 8. First check the counts
# =========================
print("T:", mask_T.sum())
print("B:", mask_B.sum())
print("Myeloid:", mask_mye.sum())
print("Joint_gland_epithelium:", mask_gland_epi.sum())
print("Joint_other_epithelium:", mask_other_epi.sum())
print("Joint_dental_mesenchyme:", mask_dental_mes.sum())
print("Joint_other_mesenchyme:", mask_other_mes.sum())
print("Neural:", mask_neu.sum())
print("Endothelium:", mask_endo.sum())
print("Mural:", mask_mural.sum())
print("Muscle:", mask_muscle.sum())
print("LowQ:", mask_lowq.sum())
print("Unassigned:", mask_unas.sum())

# =========================
# 9. Save
# =========================
RUN_SAVE = True

if RUN_SAVE:
    save_subset_keep_all(adata, mask_T,          os.path.join(outdir, "Joint_T.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_B,          os.path.join(outdir, "Joint_B.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_mye,        os.path.join(outdir, "Joint_Myeloid.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_gland_epi,  os.path.join(outdir, "Joint_Gland_epithelium.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_other_epi,  os.path.join(outdir, "Joint_Other_epithelium.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_dental_mes, os.path.join(outdir, "Joint_Dental_mesenchyme.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_other_mes,  os.path.join(outdir, "Joint_Other_mesenchyme.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_neu,        os.path.join(outdir, "Joint_Neural.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_endo,       os.path.join(outdir, "Joint_Endothelium.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_mural,      os.path.join(outdir, "Joint_Mural.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_muscle,     os.path.join(outdir, "Joint_Muscle.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    save_subset_keep_all(adata, mask_lowq,       os.path.join(outdir, "Joint_LowQ.h5ad"),
                         x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                         force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)


    if mask_unas.sum() > 0:
        save_subset_keep_all(adata, mask_unas, os.path.join(outdir, "Joint_Unassigned.h5ad"),
                             x_source=X_SOURCE, counts_layer=COUNTS_LAYER,
                             force_sparse_X=FORCE_SPARSE_X, keep_raw=KEEP_RAW)

    print("Done.")
else:
    print("\nRUN_SAVE is False. Check the counts first, then set it to True if everything looks fine.")

# =========================
# 0. Output directory
# =========================
outdir = f"{HOCA_DATA}/h5ad/joint_full_subset_by_Full_Lineage2"
os.makedirs(outdir, exist_ok=True)
print("Saving to:", outdir)

# =========================
# 1. Basic settings
# =========================
adata = adata_joint_full
group_col = "Full_Lineage2"

# Choose what to save into the subset object's X
# "current_X"    -> keep the current adata.X
# "counts_layer" -> write the counts layer into the subset object's X
X_SOURCE = "current_X"
COUNTS_LAYER = "counts"

# If you only want to split a certain source, change it to e.g. "Disease_query"
# Keep None for no restriction
SOURCE_FILTER = None

# Whether to force X into sparse CSR
FORCE_SPARSE_X = False

# Whether to keep raw
KEEP_RAW = False

# Whether to skip some groups
SKIP_GROUPS = {None, "", "nan", "NaN"}

# =========================
# 2. Check required columns
# =========================
if group_col not in adata.obs.columns:
    raise KeyError(f"Column '{group_col}' not found in adata.obs")

if SOURCE_FILTER is not None and "source" not in adata.obs.columns:
    raise KeyError("SOURCE_FILTER was set, but 'source' not found in adata.obs")

# =========================
# 3. Base mask
# =========================
base_mask = np.ones(adata.n_obs, dtype=bool)
if SOURCE_FILTER is not None:
    base_mask &= adata.obs["source"].astype(str).eq(SOURCE_FILTER).to_numpy(dtype=bool)

# =========================
# 4. Clean obs / var dtype (to prevent h5ad write errors)
# =========================


def safe_filename(x):
    """Convert the group name into a filename-safe form"""
    x = str(x).strip()
    x = re.sub(r"[ /\\:;|,]+", "_", x)
    x = re.sub(r"[^A-Za-z0-9_.+-]", "_", x)
    x = re.sub(r"_+", "_", x)
    return x.strip("_")

# =========================
# 5. Save function
# =========================

# =========================
# 6. Auto-split by Full_Lineage2
# =========================
group_series = adata.obs[group_col].astype(str).str.strip()

all_groups = sorted(group_series[base_mask].unique().tolist())

print("\nGroups found:")
for g in all_groups:
    print(g)

# =========================
# 7. Save each group
# =========================
RUN_SAVE = True

if RUN_SAVE:
    for grp in all_groups:
        if grp in SKIP_GROUPS:
            print(f"Skip invalid group: {grp}")
            continue

        mask_grp = base_mask & group_series.eq(grp).to_numpy(dtype=bool)

        if mask_grp.sum() == 0:
            print(f"Skip {grp}: no cells")
            continue

        fname = f"Joint_{safe_filename(grp)}.h5ad"
        outfile = os.path.join(outdir, fname)

        save_subset_keep_all(
            adata,
            mask_grp,
            outfile,
            x_source=X_SOURCE,
            counts_layer=COUNTS_LAYER,
            force_sparse_X=FORCE_SPARSE_X,
            keep_raw=KEEP_RAW,
        )

    print("Done.")
else:
    print("RUN_SAVE is False. Check the groups first, then set it to True if everything looks fine.")


SAVE_DIR = f"{HOCA_DATA}/reference_mapping_outputs/Disease_scANVI_healthy_joint_full"

os.makedirs(SAVE_DIR, exist_ok=True)

OUT_PATH = os.path.join(
    SAVE_DIR,
    "joint_full_all_features_all_obs.h5ad"
)

adata_joint_full.write_h5ad(OUT_PATH)

print("saved to:", OUT_PATH)

OUT_PATH = os.path.join(
    SAVE_DIR,
    "joint_full_all_features_all_obs_zip.h5ad"
)

adata_joint_full.write_h5ad(OUT_PATH,compression= 'gzip')
