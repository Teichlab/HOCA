from __future__ import annotations
import os
HOCA_DATA = os.environ.get("HOCA_DATA", "data")


import json
from pathlib import Path

import anndata as ad
import harmonypy as hm
import numpy as np
import pandas as pd
import scanorama
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize

PI_H5AD = Path(f"{HOCA_DATA}/scGPT/PI_annotated.h5ad")
PUBLIC_EMB = Path(f"{HOCA_DATA}/scGPT/reports/pi_scvi_benchmark/pi_public_scgpt_human_embeddings.npy")
PUBLIC_OBS = Path(f"{HOCA_DATA}/scGPT/reports/pi_scvi_benchmark/pi_public_scgpt_human_obs.csv")
ORAL_EMB = Path(f"{HOCA_DATA}/scGPT/reports/oral_scgpt_cap_gradient/embeddings/pi_joint_c4cap5000_supervised_l4_public_e3.npy")
ORAL_OBS = Path(f"{HOCA_DATA}/scGPT/reports/oral_scgpt_cap_gradient/embeddings/pi_joint_c4cap5000_supervised_l4_public_e3_obs.csv")
# The oral adaptation by continued pre-training only, without the level-4 classification head.
ORAL_UNSUP_EMB = Path(f"{HOCA_DATA}/scGPT/reports/oral_adapted_scgpt/pig_pi_joint_c4cap1000_oral_adapted_embeddings.npy")
ORAL_UNSUP_OBS = Path(f"{HOCA_DATA}/scGPT/reports/oral_adapted_scgpt/pig_pi_joint_c4cap1000_oral_adapted_obs.csv")
PRED_CSV = Path(f"{HOCA_DATA}/scGPT/reports/celltypist_joint_atlas_pi/PI_celltypist_joint_level3_level4_predictions.csv")
OUTDIR = Path(f"{HOCA_DATA}/scGPT/reports/pi_embedding_method_benchmark")
EMB_DIR = OUTDIR / "embeddings"

N_HVG = 3000
N_COMPONENTS = 50
RANDOM_STATE = 20260521

def standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = StandardScaler().fit_transform(x).astype(np.float32)
    return x

def load_external_embedding(emb_path: Path, obs_path: Path, common_names: list[str]) -> np.ndarray:
    x = np.load(emb_path).astype(np.float32, copy=False)
    obs = pd.read_csv(obs_path, dtype={"obs_name": str})
    order = obs.reset_index().set_index("obs_name").loc[common_names]["index"].to_numpy()
    return x[order].astype(np.float32, copy=False)

def write_embedding(name: str, x: np.ndarray) -> None:
    path = EMB_DIR / f"{name}.npy"
    np.save(path, x.astype(np.float32, copy=False))
    print(path, x.shape, flush=True)

def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED_CSV, usecols=["obs_name", "celltypist_joint_level3_pred", "celltypist_joint_level4_pred"], dtype={"obs_name": str})
    pred = pred.drop_duplicates("obs_name").set_index("obs_name")

    backed = sc.read_h5ad(PI_H5AD, backed="r")
    hv = backed.var.copy()
    if "highly_variable_rank" in hv.columns:
        hv = hv[hv["highly_variable"].astype(bool)].sort_values("highly_variable_rank").head(N_HVG)
    elif "highly_variable" in hv.columns:
        hv = hv[hv["highly_variable"].astype(bool)].head(N_HVG)
    else:
        raise ValueError("No highly_variable columns found in PI h5ad")
    hvg_names = hv.index.astype(str).tolist()
    print(f"Selected {len(hvg_names)} HVGs", flush=True)
    adata = backed[:, hvg_names].to_memory()
    backed.file.close()
    adata.obs_names = adata.obs_names.astype(str)

    # Align all inputs to common cells.
    public_obs = pd.read_csv(PUBLIC_OBS, dtype={"obs_name": str})
    oral_obs = pd.read_csv(ORAL_OBS, dtype={"obs_name": str})
    common = pd.Index(adata.obs_names.astype(str))
    common = common.intersection(pd.Index(public_obs["obs_name"].astype(str)))
    common = common.intersection(pd.Index(oral_obs["obs_name"].astype(str)))
    oral_unsup_obs = pd.read_csv(ORAL_UNSUP_OBS, dtype={"obs_name": str})
    common = common.intersection(pd.Index(oral_unsup_obs["obs_name"].astype(str)))
    common = common.intersection(pd.Index(pred.index.astype(str)))
    common_names = common.tolist()
    adata = adata[common_names].copy()
    pred = pred.loc[common_names]
    print(f"Aligned cells: {adata.n_obs}", flush=True)

    obs = adata.obs[["sample_id", "condition", "large_celltype", "fined_celltype"]].copy()
    obs.insert(0, "obs_name", adata.obs_names.astype(str))
    obs = pd.concat([obs.reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    obs.to_csv(OUTDIR / "benchmark_obs.csv", index=False)
    pd.DataFrame({"gene": hvg_names}).to_csv(OUTDIR / "benchmark_hvg3000.tsv", sep="\t", index=False)

    # Seurat RPCA runs in R and needs raw counts on the same HVGs, in the same cell order.
    # NormalizeData(LogNormalize) downstream assumes counts, so export the counts layer, not X.
    from scipy import io as sio

    seurat_dir = OUTDIR / "seurat_input"
    seurat_dir.mkdir(parents=True, exist_ok=True)
    if "counts" not in adata.layers:
        raise ValueError("no 'counts' layer on the PI object; Seurat RPCA needs raw counts")
    counts = adata.layers["counts"]
    counts = counts if sparse.issparse(counts) else sparse.csr_matrix(counts)
    sio.mmwrite(str(seurat_dir / "counts_hvg3000_genes_by_cells.mtx"), counts.T.astype(np.float32))
    pd.DataFrame({"gene": hvg_names}).to_csv(seurat_dir / "genes.tsv", sep="\t", index=False)
    pd.DataFrame({"obs_name": adata.obs_names.astype(str)}).to_csv(seurat_dir / "cells.tsv", sep="\t", index=False)
    obs.to_csv(seurat_dir / "metadata.csv", index=False)

    # Existing embeddings.
    write_embedding("scVI", standardize(np.asarray(adata.obsm["X_scVI"], dtype=np.float32)))
    write_embedding("public_scGPT", normalize(load_external_embedding(PUBLIC_EMB, PUBLIC_OBS, common_names), norm="l2").astype(np.float32))
    write_embedding("oral_adapted_scGPT", normalize(load_external_embedding(ORAL_EMB, ORAL_OBS, common_names), norm="l2").astype(np.float32))
    write_embedding("oral_scGPT_unsupervised", normalize(load_external_embedding(ORAL_UNSUP_EMB, ORAL_UNSUP_OBS, common_names), norm="l2").astype(np.float32))

    # PCA on log-normalized HVG expression. X is already log-normalized in this PI h5ad.
    x = adata.X
    if not sparse.issparse(x):
        x = sparse.csr_matrix(x)
    x = x.astype(np.float32)
    print("Fitting PCA/TruncatedSVD", flush=True)
    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
    x_pca = svd.fit_transform(x).astype(np.float32)
    x_pca = standardize(x_pca)
    write_embedding("PCA_HVG", x_pca)

    print("Running Harmony on PCA", flush=True)
    meta = obs[["sample_id"]].copy()
    ho = hm.run_harmony(x_pca, meta, "sample_id", max_iter_harmony=20, random_state=RANDOM_STATE, verbose=True)
    x_harmony = np.asarray(ho.Z_corr, dtype=np.float32)
    if x_harmony.shape[0] != adata.n_obs and x_harmony.shape[1] == adata.n_obs:
        x_harmony = x_harmony.T
    if x_harmony.shape[0] != adata.n_obs:
        raise ValueError(f"Unexpected Harmony shape {x_harmony.shape}; expected {adata.n_obs} rows")
    x_harmony = standardize(x_harmony)
    write_embedding("Harmony_PCA", x_harmony)

    print("Running Scanorama", flush=True)
    sample_ids = obs["sample_id"].astype(str).to_numpy()
    datasets = []
    genes_list = []
    row_index = []
    for sample_id in sorted(pd.unique(sample_ids)):
        idx = np.flatnonzero(sample_ids == sample_id)
        row_index.append(idx)
        datasets.append(x[idx])
        genes_list.append(hvg_names)
        print(f"  {sample_id}: {len(idx)} cells", flush=True)
    integrated, _ = scanorama.integrate(
        datasets,
        genes_list,
        batch_size=5000,
        verbose=1,
        dimred=N_COMPONENTS,
        approx=True,
        knn=20,
        seed=RANDOM_STATE,
    )
    x_scanorama = np.zeros((adata.n_obs, N_COMPONENTS), dtype=np.float32)
    for idx, arr in zip(row_index, integrated, strict=True):
        x_scanorama[idx] = np.asarray(arr, dtype=np.float32)
    x_scanorama = standardize(x_scanorama)
    write_embedding("Scanorama", x_scanorama)

    seurat_tsv = EMB_DIR / "Seurat_RPCA_embedding.tsv"
    if not seurat_tsv.exists():
        raise FileNotFoundError(f"{seurat_tsv} — run compute/run_pi_seurat_rpca_integration.R first")
    seurat = pd.read_csv(seurat_tsv, sep="\t", dtype={"obs_name": str}).set_index("obs_name")
    x_seurat = standardize(seurat.loc[common_names].to_numpy(dtype=np.float32))
    write_embedding("Seurat_RPCA", x_seurat)

    # BBKNN returns a graph over the PCA space rather than a latent embedding, so it is scored
    # on the graph-based neighbourhood metrics only.
    print("Running BBKNN graph", flush=True)
    bb = ad.AnnData(X=x, obs=obs.set_index("obs_name").copy())
    bb.obsm["X_pca"] = x_pca
    import bbknn

    bbknn.bbknn(bb, batch_key="sample_id", use_rep="X_pca", neighbors_within_batch=3, n_pcs=N_COMPONENTS)
    sc.tl.umap(bb, random_state=RANDOM_STATE)
    sparse.save_npz(EMB_DIR / "BBKNN_connectivities.npz", bb.obsp["connectivities"].tocsr())
    sparse.save_npz(EMB_DIR / "BBKNN_distances.npz", bb.obsp["distances"].tocsr())
    write_embedding("BBKNN_UMAP", np.asarray(bb.obsm["X_umap"], dtype=np.float32))

    metadata = {
        "n_cells": int(adata.n_obs),
        "n_hvg": int(len(hvg_names)),
        "n_components": int(N_COMPONENTS),
        "methods": [
            "PCA_HVG",
            "Harmony_PCA",
            "Scanorama",
            "scVI",
            "public_scGPT",
            "oral_scGPT_unsupervised",
            "oral_adapted_scGPT",
            "BBKNN graph/UMAP",
        ],
        "notes": {
            "PCA_HVG": "TruncatedSVD on log-normalized HVG expression; standardized components.",
            "Harmony_PCA": "Harmony correction of PCA_HVG using sample_id.",
            "Scanorama": "Scanorama integrated low-dimensional representation using sample_id splits.",
            "BBKNN": "Graph-based batch balanced kNN on PCA_HVG; not a latent embedding. UMAP saved for visualization only.",
        },
    }
    (OUTDIR / "embedding_build_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(OUTDIR / "embedding_build_metadata.json", flush=True)

if __name__ == "__main__":
    main()
